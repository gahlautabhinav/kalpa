from __future__ import annotations

from kalpa.config import GateConfig
from kalpa.diff.statistics import compute_paired_stats
from kalpa.models import (
    AssertionDiff,
    CaseDiff,
    CaseDiffStatus,
    CaseResult,
    CaseStatus,
    EvalRun,
    RunDiff,
)


def _diff_assertions(
    base_case: CaseResult | None,
    cand_case: CaseResult | None,
) -> list[AssertionDiff]:
    base_map = {a.name: a for a in (base_case.assertions if base_case else [])}
    cand_map = {a.name: a for a in (cand_case.assertions if cand_case else [])}
    ordered_names = list(base_map.keys()) + [k for k in cand_map.keys() if k not in base_map]

    diffs: list[AssertionDiff] = []
    for name in ordered_names:
        b = base_map.get(name)
        c = cand_map.get(name)
        diffs.append(
            AssertionDiff(
                name=name,
                baseline_passed=b.passed if b else None,
                candidate_passed=c.passed if c else None,
                baseline_score=b.score if b else None,
                candidate_score=c.score if c else None,
                tier_baseline=b.tier_used if b else None,
                tier_candidate=c.tier_used if c else None,
            )
        )
    return diffs


def diff_runs(
    baseline: EvalRun,
    candidate: EvalRun,
    *,
    gate_config: GateConfig | None = None,
) -> RunDiff:
    """Compare every case between baseline and candidate runs and evaluate CI gate thresholds."""
    gate = gate_config or GateConfig()
    base_by_id = {r.case_id: r for r in baseline.results}
    cand_by_id = {r.case_id: r for r in candidate.results}

    ordered_ids = list(base_by_id.keys()) + [cid for cid in cand_by_id.keys() if cid not in base_by_id]

    case_diffs: list[CaseDiff] = []
    regressions_count = 0
    improvements_count = 0

    for cid in ordered_ids:
        b = base_by_id.get(cid)
        c = cand_by_id.get(cid)

        if b is None and c is not None:
            case_diffs.append(
                CaseDiff(
                    case_id=cid,
                    test_name=c.test_name,
                    status=CaseDiffStatus.ADDED,
                    candidate_score=c.score,
                    score_delta=c.score,
                    candidate_passed=c.status == CaseStatus.PASSED,
                    candidate_output=c.output,
                    candidate_spans=c.spans,
                    assertion_diffs=_diff_assertions(None, c),
                    latency_delta_ms=c.duration_ms,
                    credits_delta=c.actual_credits,
                )
            )
            continue

        if b is not None and c is None:
            case_diffs.append(
                CaseDiff(
                    case_id=cid,
                    test_name=b.test_name,
                    status=CaseDiffStatus.REMOVED,
                    baseline_score=b.score,
                    score_delta=-b.score,
                    baseline_passed=b.status == CaseStatus.PASSED,
                    baseline_output=b.output,
                    baseline_spans=b.spans,
                    assertion_diffs=_diff_assertions(b, None),
                    latency_delta_ms=-b.duration_ms,
                    credits_delta=-b.actual_credits,
                )
            )
            continue

        assert b is not None and c is not None
        b_passed = b.status == CaseStatus.PASSED
        c_passed = c.status == CaseStatus.PASSED
        score_delta = round(c.score - b.score, 4)

        if b_passed and not c_passed:
            diff_status = CaseDiffStatus.NEW_FAIL
            regressions_count += 1
        elif not b_passed and c_passed:
            diff_status = CaseDiffStatus.NEW_PASS
            improvements_count += 1
        elif score_delta <= -0.05:
            diff_status = CaseDiffStatus.REGRESSED
            regressions_count += 1
        elif score_delta >= 0.05:
            diff_status = CaseDiffStatus.IMPROVED
            improvements_count += 1
        else:
            diff_status = CaseDiffStatus.UNCHANGED

        case_diffs.append(
            CaseDiff(
                case_id=cid,
                test_name=c.test_name,
                status=diff_status,
                baseline_score=b.score,
                candidate_score=c.score,
                score_delta=score_delta,
                baseline_passed=b_passed,
                candidate_passed=c_passed,
                baseline_output=b.output,
                candidate_output=c.output,
                baseline_spans=b.spans,
                candidate_spans=c.spans,
                assertion_diffs=_diff_assertions(b, c),
                latency_delta_ms=round(c.duration_ms - b.duration_ms, 2),
                credits_delta=round(c.actual_credits - b.actual_credits, 6),
            )
        )

    pass_rate_base = round(baseline.pass_rate, 4)
    pass_rate_cand = round(candidate.pass_rate, 4)
    avg_base = round(baseline.avg_score, 4)
    avg_cand = round(candidate.avg_score, 4)
    paired_stats = compute_paired_stats(baseline.results, candidate.results)

    gate_failures: list[str] = []
    if regressions_count > gate.max_regressions:
        gate_failures.append(
            f"Regressions count {regressions_count} exceeded max_regressions={gate.max_regressions}."
        )
    if pass_rate_cand < gate.min_pass_rate:
        gate_failures.append(
            f"Candidate pass rate {pass_rate_cand:.1%} is below min_pass_rate={gate.min_pass_rate:.1%}."
        )
    score_drop = round(avg_base - avg_cand, 4)
    if score_drop > gate.max_score_drop:
        if gate.require_statistical_significance and paired_stats.n_paired >= 2:
            if paired_stats.statistically_significant:
                gate_failures.append(
                    f"Statistically significant score drop {score_drop:.3f} (p={paired_stats.p_value_two_sided:.4f}) "
                    f"exceeded max_score_drop={gate.max_score_drop:.3f}."
                )
        else:
            gate_failures.append(
                f"Average score dropped by {score_drop:.3f}, exceeding max_score_drop={gate.max_score_drop:.3f}."
            )

    if gate.min_pass_hat_k is not None and candidate.stats and candidate.stats.pass_hat_k is not None:
        if candidate.stats.pass_hat_k < gate.min_pass_hat_k:
            gate_failures.append(
                f"Candidate pass^{candidate.stats.trials_per_case} ({candidate.stats.pass_hat_k:.1%}) "
                f"is below min_pass_hat_k={gate.min_pass_hat_k:.1%}."
            )

    return RunDiff(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_model=baseline.model,
        candidate_model=candidate.model,
        case_diffs=case_diffs,
        pass_rate_baseline=pass_rate_base,
        pass_rate_candidate=pass_rate_cand,
        avg_score_baseline=avg_base,
        avg_score_candidate=avg_cand,
        regressions_count=regressions_count,
        improvements_count=improvements_count,
        paired_stats=paired_stats,
        gate_passed=len(gate_failures) == 0,
        gate_failures=gate_failures,
    )
