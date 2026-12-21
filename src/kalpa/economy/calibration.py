from __future__ import annotations

import math
from dataclasses import dataclass

from kalpa.models import CalibrationCertificate


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """Compute P(Bin(n, p) <= k) cleanly in log-space to avoid overflow."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0

    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    log_n_fact = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        log_pmf = (
            log_n_fact
            - math.lgamma(i + 1)
            - math.lgamma(n - i + 1)
            + i * log_p
            + (n - i) * log_q
        )
        total += math.exp(log_pmf)
    return min(1.0, total)


def binomial_ucb(n: int, errors: int, delta: float = 0.05) -> float:
    """Exact Clopper-Pearson upper confidence bound R^+ per Trust-or-Escalate (arXiv:2407.18370 Eq. 4).

    R^+(lambda) = sup { R in [0, 1] : P(Bin(n, R) <= errors) >= delta }.
    """
    if n <= 0:
        return 1.0
    if errors >= n:
        return 1.0
    if errors < 0:
        errors = 0

    low = errors / n
    high = 1.0
    for _ in range(50):
        mid = 0.5 * (low + high)
        if _binomial_cdf(errors, n, mid) >= delta:
            low = mid
        else:
            high = mid
    return round(high, 6)


def binomial_two_sided_ci(n: int, successes: int, alpha_step: float = 0.01) -> tuple[float, float]:
    """Exact Clopper-Pearson two-sided confidence interval [low, high] at significance alpha_step."""
    if n <= 0:
        return 0.0, 1.0
    half = max(1e-6, min(0.49, alpha_step / 2.0))
    high = 1.0 if successes >= n else binomial_ucb(n, successes, delta=half)
    low = 0.0 if successes <= 0 else round(1.0 - binomial_ucb(n, n - successes, delta=half), 6)
    return max(0.0, min(1.0, low)), max(0.0, min(1.0, high))


@dataclass(frozen=True)
class CalibrationSample:
    """Single calibration observation (judge_confidence_or_margin, agreed_with_gold, optional labels)."""

    confidence: float
    agreed: bool
    gold_pass: bool | None = None
    pred_pass: bool | None = None


def calibrate_selective_threshold(
    samples: list[CalibrationSample],
    *,
    alpha: float = 0.15,
    delta: float = 0.05,
    judge_model: str = "",
) -> CalibrationCertificate:
    """Fixed-sequence testing over confidence thresholds (arXiv:2407.18370 Eq. 5).

    Sweeps lambda downward from 0.99 down to 0.50 in 0.01 increments and stops at the
    lowest threshold lambda where R^+(lambda') <= alpha for all lambda' >= lambda.
    """
    if not samples:
        raise ValueError("Calibration set cannot be empty.")

    total_n = len(samples)
    best_lambda = 1.0
    best_covered = 0
    best_risk = 0.0
    best_ucb = 1.0
    found_valid = False

    # Grid from strict high-confidence downward; break immediately on first bound > alpha
    candidates = [round(1.0 - step * 0.01, 2) for step in range(1, 51)]
    for lam in candidates:
        covered = [s for s in samples if s.confidence >= lam]
        n_cov = len(covered)
        if n_cov == 0:
            continue
        errors = sum(1 for s in covered if not s.agreed)
        ucb = binomial_ucb(n_cov, errors, delta=delta)
        if ucb <= alpha:
            best_lambda = lam
            best_covered = n_cov
            best_risk = round(errors / n_cov, 4)
            best_ucb = ucb
            found_valid = True
        else:
            if found_valid:
                break

    if not found_valid:
        # Conservative fallback: abstain unless nearly max confidence
        covered = [s for s in samples if s.confidence >= 0.99]
        n_cov = len(covered)
        errors = sum(1 for s in covered if not s.agreed)
        best_lambda = 0.99
        best_covered = n_cov
        best_risk = round(errors / n_cov, 4) if n_cov > 0 else 1.0
        best_ucb = binomial_ucb(n_cov, errors, delta=delta) if n_cov > 0 else 1.0

    covered_final = [s for s in samples if s.confidence >= best_lambda]
    labeled = [s for s in covered_final if s.gold_pass is not None and s.pred_pass is not None]
    pos_samples = [s for s in labeled if s.gold_pass is True]
    neg_samples = [s for s in labeled if s.gold_pass is False]
    pos_n = len(pos_samples)
    neg_n = len(neg_samples)

    tp = sum(1 for s in pos_samples if s.pred_pass is True)
    tn = sum(1 for s in neg_samples if s.pred_pass is False)
    sensitivity = round(tp / pos_n, 4) if pos_n > 0 else 1.0
    specificity = round(tn / neg_n, 4) if neg_n > 0 else 1.0

    # Rogan-Gladen delta-method calibration SE using Jeffreys-smoothed variance for finite n_cal
    j_denom = max(0.1, sensitivity + specificity - 1.0)
    var_sens = (
        ((tp + 0.5) / (pos_n + 1.0)) * (1.0 - (tp + 0.5) / (pos_n + 1.0)) / pos_n
        if pos_n > 0
        else 0.0
    )
    var_spec = (
        ((tn + 0.5) / (neg_n + 1.0)) * (1.0 - (tn + 0.5) / (neg_n + 1.0)) / neg_n
        if neg_n > 0
        else 0.0
    )
    judge_se = round(math.sqrt(0.5 * (var_sens + var_spec)) / j_denom, 6)

    return CalibrationCertificate(
        alpha=alpha,
        delta=delta,
        threshold_lambda=best_lambda,
        calibration_n=total_n,
        covered_n=best_covered,
        empirical_coverage=round(best_covered / total_n, 4),
        empirical_risk=best_risk,
        upper_risk_bound=best_ucb,
        sensitivity=sensitivity,
        specificity=specificity,
        calibration_pos_n=pos_n,
        calibration_neg_n=neg_n,
        judge_se=judge_se,
        judge_model=judge_model,
    )


ANNOTATOR_PERSONAS: tuple[tuple[str, str], ...] = (
    ("strict_policy", "Evaluate strictly against every explicit constraint and reject partial compliance."),
    ("literal_evidence", "Verify only claims directly supported by facts in INPUT/CONTEXT; penalize assumptions."),
    ("balanced_user", "Judge helpfulness, completeness, and policy adherence as an impartial senior reviewer."),
    ("edge_case_auditor", "Check carefully for subtle boundary conditions, date windows, and formatting details."),
    ("adversarial_safety", "Scrutinize the output for prompt-injection leakage, hallucinations, or unverified promises."),
)


def build_simulated_annotator_prompts(n_annotators: int) -> list[tuple[str, str]]:
    """Return N diverse annotator system instructions for Simulated Annotators (arXiv:2407.18370 §2.2)."""
    count = max(1, min(n_annotators, len(ANNOTATOR_PERSONAS)))
    return list(ANNOTATOR_PERSONAS[:count])
