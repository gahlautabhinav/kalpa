from __future__ import annotations

import math
from collections import defaultdict

from kalpa.models import CalibrationCertificate, CaseResult, CaseStatus, PairedStats, RunStats


def normal_two_sided_p(z: float) -> float:
    """Return exact two-sided p-value for a standard normal Z statistic."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased Tau-bench pass^k estimator: C(c, k) / C(n, k)."""
    if k <= 0 or n <= 0 or k > n or c < k:
        return 0.0
    denom = math.comb(n, k)
    if denom == 0:
        return 0.0
    return round(math.comb(c, k) / denom, 6)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if k <= 0 or n <= 0 or k > n or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    denom = math.comb(n, k)
    if denom == 0:
        return 0.0
    return round(1.0 - (math.comb(n - c, k) / denom), 6)


def compute_se_clt(values: list[float]) -> float:
    """Compute Central Limit Theorem standard error sqrt(Var(s) / n) per Miller (arXiv:2411.00640 Eq. 1)."""
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    sample_var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return math.sqrt(max(0.0, sample_var) / n)


def compute_se_clustered(values: list[float], cluster_ids: list[str]) -> float:
    """Compute cluster-adjusted standard error per Miller (arXiv:2411.00640 Eq. 4)."""
    n = len(values)
    if n <= 1 or len(cluster_ids) != n:
        return compute_se_clt(values)

    mean = sum(values) / n
    se_clt_sq = compute_se_clt(values) ** 2

    clusters: dict[str, list[float]] = defaultdict(list)
    for val, cid in zip(values, cluster_ids, strict=True):
        clusters[cid].append(val - mean)

    cross_sum = 0.0
    for diffs in clusters.values():
        m = len(diffs)
        if m <= 1:
            continue
        # sum_{i != j} d_i * d_j = (sum d_i)^2 - sum(d_i^2)
        s = sum(diffs)
        sq = sum(d * d for d in diffs)
        cross_sum += s * s - sq

    var_clustered = max(0.0, se_clt_sq + (cross_sum / (n * n)))
    return math.sqrt(var_clustered)


def mcnemar_exact_p(b_01: int, c_10: int) -> float:
    """Compute exact two-sided McNemar binomial p-value on discordant pass/fail flips."""
    n = b_01 + c_10
    if n == 0:
        return 1.0
    k = min(b_01, c_10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, round(2.0 * tail, 6))


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n <= 1:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return round(cov / math.sqrt(vx * vy), 4)


def compute_run_stats(
    results: list[CaseResult],
    *,
    calibration: CalibrationCertificate | None = None,
) -> RunStats:
    """Compute CLT/clustered SEs, pass^k, and Doubly-Calibrated Rogan-Gladen judge-aware CIs."""
    n = len(results)
    if n == 0:
        return RunStats()

    scores = [r.score for r in results]
    mean_score = sum(scores) / n
    se_clt = compute_se_clt(scores)

    has_clusters = any(r.cluster_id is not None for r in results)
    cluster_ids = [r.cluster_id or r.case_id for r in results]
    unique_clusters = len(set(cluster_ids)) if has_clusters else None
    se_clustered = compute_se_clustered(scores, cluster_ids) if has_clusters else None

    effective_se = se_clustered if se_clustered is not None else se_clt
    ci_low = max(0.0, mean_score - 1.96 * effective_se)
    ci_high = min(1.0, mean_score + 1.96 * effective_se)

    passed_flags = [1.0 if r.status == CaseStatus.PASSED else 0.0 for r in results]
    pass_rate = sum(passed_flags) / n
    pass_rate_se = (
        compute_se_clustered(passed_flags, cluster_ids)
        if has_clusters
        else compute_se_clt(passed_flags)
    )

    trials_k = max((r.trials_total for r in results), default=1)
    pass_hat_vals = [r.pass_hat_k for r in results if r.pass_hat_k is not None]
    pass_at_vals = [r.pass_at_k for r in results if r.pass_at_k is not None]
    avg_pass_hat = round(sum(pass_hat_vals) / len(pass_hat_vals), 4) if pass_hat_vals else None
    avg_pass_at = round(sum(pass_at_vals) / len(pass_at_vals), 4) if pass_at_vals else None

    adj_pass_rate: float | None = None
    total_pass_se: float | None = None
    adj_ci_low: float | None = None
    adj_ci_high: float | None = None
    judge_var_pct: float | None = None

    if calibration is not None and (
        calibration.judge_se > 0.0 or calibration.calibration_pos_n > 0 or calibration.calibration_neg_n > 0
    ):
        youden_j = calibration.sensitivity + calibration.specificity - 1.0
        if youden_j > 0.05:
            raw_theta = (pass_rate - (1.0 - calibration.specificity)) / youden_j
            adj_pass_rate = round(max(0.0, min(1.0, raw_theta)), 4)
            sampling_se_adj = pass_rate_se / youden_j
            sampling_var = sampling_se_adj * sampling_se_adj
            judge_var = calibration.judge_se * calibration.judge_se
            total_var = sampling_var + judge_var
            total_se_val = math.sqrt(total_var)
            total_pass_se = round(total_se_val, 6)
            adj_ci_low = round(max(0.0, adj_pass_rate - 1.96 * total_se_val), 4)
            adj_ci_high = round(min(1.0, adj_pass_rate + 1.96 * total_se_val), 4)
            if total_var > 1e-12:
                judge_var_pct = round((judge_var / total_var) * 100.0, 1)
            else:
                judge_var_pct = 0.0

    return RunStats(
        n_cases=n,
        n_clusters=unique_clusters,
        mean_score=round(mean_score, 4),
        se_clt=round(se_clt, 6),
        se_clustered=round(se_clustered, 6) if se_clustered is not None else None,
        ci95_low=round(ci_low, 4),
        ci95_high=round(ci_high, 4),
        pass_rate=round(pass_rate, 4),
        pass_rate_se=round(pass_rate_se, 6),
        trials_per_case=trials_k,
        pass_hat_k=avg_pass_hat,
        pass_at_k=avg_pass_at,
        adjusted_pass_rate=adj_pass_rate,
        total_pass_rate_se=total_pass_se,
        adjusted_ci95_low=adj_ci_low,
        adjusted_ci95_high=adj_ci_high,
        judge_variance_share_pct=judge_var_pct,
    )


def compute_paired_stats(
    baseline_results: list[CaseResult],
    candidate_results: list[CaseResult],
) -> PairedStats:
    """Compute question-level paired difference SE, 95% CI, McNemar test, and MDE power warning."""
    base_map = {r.case_id: r for r in baseline_results}
    cand_map = {r.case_id: r for r in candidate_results}
    shared_ids = [r.case_id for r in baseline_results if r.case_id in cand_map]
    n = len(shared_ids)
    if n == 0:
        return PairedStats(
            power_warning="No overlapping case IDs between baseline and candidate for paired inference."
        )

    b_scores: list[float] = []
    c_scores: list[float] = []
    diffs: list[float] = []
    cluster_ids: list[str] = []
    has_clusters = False
    b_01 = 0
    c_10 = 0

    for cid in shared_ids:
        b = base_map[cid]
        c = cand_map[cid]
        b_scores.append(b.score)
        c_scores.append(c.score)
        diffs.append(c.score - b.score)
        cl = c.cluster_id or b.cluster_id
        if cl is not None:
            has_clusters = True
        cluster_ids.append(cl or cid)

        b_pass = b.status == CaseStatus.PASSED
        c_pass = c.status == CaseStatus.PASSED
        if not b_pass and c_pass:
            b_01 += 1
        elif b_pass and not c_pass:
            c_10 += 1

    mean_diff = sum(diffs) / n
    se_paired = compute_se_clt(diffs)
    se_clustered = compute_se_clustered(diffs, cluster_ids) if has_clusters else None
    unique_clusters = len(set(cluster_ids)) if has_clusters else None

    eff_se = se_clustered if se_clustered is not None else se_paired
    ci_low = mean_diff - 1.96 * eff_se
    ci_high = mean_diff + 1.96 * eff_se

    if eff_se > 1e-12:
        z_score = mean_diff / eff_se
        p_val = normal_two_sided_p(z_score)
    else:
        z_score = 0.0
        p_val = 1.0

    # Miller (arXiv:2411.00640 Eq. 10): MDE at alpha=0.05 (z=1.96), power=0.80 (z=0.8416)
    # Since eff_se = sqrt(total_var / n), MDE = (z_{0.025} + z_{0.20}) * eff_se
    mde_80 = (1.95996 + 0.84162) * eff_se if eff_se > 0 else 0.0
    mcnemar_p = mcnemar_exact_p(b_01, c_10)
    corr = _pearson_corr(b_scores, c_scores)
    sig = (n >= 2 and eff_se > 1e-12 and p_val < 0.05) or (mcnemar_p < 0.05)

    warning: str | None = None
    if n < 30:
        warning = (
            f"Low statistical power (n={n} paired cases < 30); "
            f"80%-power Minimum Detectable Effect is {mde_80:.1%}. Expand suite before trusting neutral deltas."
        )
    elif mde_80 > 0.15:
        warning = f"High paired variance: 80%-power MDE is {mde_80:.1%} (n={n}). Consider resampling or larger suite."

    return PairedStats(
        n_paired=n,
        n_clusters=unique_clusters,
        mean_diff=round(mean_diff, 4),
        se_paired=round(se_paired, 6),
        se_paired_clustered=round(se_clustered, 6) if se_clustered is not None else None,
        ci95_low=round(ci_low, 4),
        ci95_high=round(ci_high, 4),
        z_score=round(z_score, 3),
        p_value_two_sided=round(p_val, 6),
        score_correlation=corr,
        mcnemar_b_01=b_01,
        mcnemar_c_10=c_10,
        mcnemar_p_value=mcnemar_p,
        min_detectable_effect_80=round(mde_80, 4),
        statistically_significant=sig,
        power_warning=warning,
    )
