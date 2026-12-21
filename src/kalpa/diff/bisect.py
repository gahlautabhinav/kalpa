from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path

from kalpa.config import KalpaConfig
from kalpa.core.runner import EvalRunner
from kalpa.models import BisectStep, CaseResult, CaseStatus, EvalRun, SpanBisectResult, TraceSpan
from kalpa.storage.database import KalpaDatabase


def _first_structural_divergence(
    base_spans: list[TraceSpan],
    cand_spans: list[TraceSpan],
) -> tuple[int | None, str]:
    """Identify the first ordinal span whose outputs or error status diverge structurally."""
    limit = min(len(base_spans), len(cand_spans))
    for idx in range(limit):
        b = base_spans[idx]
        c = cand_spans[idx]
        b_out = json.dumps(b.outputs, sort_keys=True, default=str)
        c_out = json.dumps(c.outputs, sort_keys=True, default=str)
        if b.name != c.name or b.status != c.status or b_out != c_out:
            return idx, (
                f"Span #{idx} ('{c.name}', kind={c.kind.value}) diverged structurally from baseline '{b.name}'."
            )
    if len(base_spans) != len(cand_spans):
        idx = limit
        return idx, (
            f"Span count diverged at #{idx}: baseline has {len(base_spans)} spans vs candidate {len(cand_spans)}."
        )
    return None, "No structural span output divergence detected."


async def bisect_spans_with_probe(
    *,
    baseline_case: CaseResult,
    candidate_case: CaseResult,
    baseline_run_id: str,
    candidate_run_id: str,
    probe_fn: Callable[[int], Awaitable[tuple[bool, float]]],
) -> SpanBisectResult:
    """Binary search over baseline span prefixes [0..M] to isolate the exact causal regression span."""
    base_spans = baseline_case.spans
    cand_spans = candidate_case.spans
    m = len(base_spans)

    if m == 0:
        idx, summary = _first_structural_divergence(base_spans, cand_spans)
        return SpanBisectResult(
            case_id=candidate_case.case_id,
            baseline_run_id=baseline_run_id,
            candidate_run_id=candidate_run_id,
            total_baseline_spans=len(base_spans),
            total_candidate_spans=len(cand_spans),
            replay_calls=0,
            causally_verified=False,
            culprit_span_index=idx,
            divergence_summary=summary,
        )

    steps: list[BisectStep] = []
    # Check boundaries: k=0 (pure candidate) and k=m (all baseline spans spliced)
    pass_0, score_0 = await probe_fn(0)
    steps.append(BisectStep(spliced_prefix=0, passed=pass_0, score=score_0, target_span_name="(none)"))

    pass_m, score_m = await probe_fn(m)
    steps.append(
        BisectStep(
            spliced_prefix=m,
            passed=pass_m,
            score=score_m,
            target_span_name=base_spans[m - 1].name,
        )
    )

    if pass_0 or not pass_m:
        idx, summary = _first_structural_divergence(base_spans, cand_spans)
        b_sp = base_spans[idx] if idx is not None and idx < len(base_spans) else None
        c_sp = cand_spans[idx] if idx is not None and idx < len(cand_spans) else None
        return SpanBisectResult(
            case_id=candidate_case.case_id,
            baseline_run_id=baseline_run_id,
            candidate_run_id=candidate_run_id,
            total_baseline_spans=m,
            total_candidate_spans=len(cand_spans),
            replay_calls=len(steps),
            causally_verified=False,
            culprit_span_index=idx,
            culprit_span_name=c_sp.name if c_sp else (b_sp.name if b_sp else None),
            culprit_kind=c_sp.kind.value if c_sp else (b_sp.kind.value if b_sp else None),
            baseline_span_output=b_sp.outputs if b_sp else None,
            candidate_span_output=c_sp.outputs if c_sp else None,
            divergence_summary=(
                f"Non-monotonic splice boundary (k=0 passed={pass_0}, k={m} passed={pass_m}); "
                + summary
            ),
            steps=steps,
        )

    # Monotonic binary search invariant: lo is FAIL (0..lo), hi is PASS (0..hi)
    lo = 0
    hi = m
    while hi - lo > 1:
        mid = (lo + hi) // 2
        passed, score = await probe_fn(mid)
        steps.append(
            BisectStep(
                spliced_prefix=mid,
                passed=passed,
                score=score,
                target_span_name=base_spans[mid - 1].name,
            )
        )
        if passed:
            hi = mid
        else:
            lo = mid

    # Switching step index (hi - 1) from baseline -> candidate turns PASS -> FAIL
    culprit_idx = hi - 1
    b_culprit = base_spans[culprit_idx] if culprit_idx < len(base_spans) else None
    c_culprit = cand_spans[culprit_idx] if culprit_idx < len(cand_spans) else None
    c_name = c_culprit.name if c_culprit else (b_culprit.name if b_culprit else f"span_{culprit_idx}")
    c_kind = c_culprit.kind.value if c_culprit else (b_culprit.kind.value if b_culprit else "custom")

    return SpanBisectResult(
        case_id=candidate_case.case_id,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        total_baseline_spans=m,
        total_candidate_spans=len(cand_spans),
        replay_calls=len(steps),
        causally_verified=True,
        culprit_span_index=culprit_idx,
        culprit_span_name=c_name,
        culprit_kind=c_kind,
        baseline_span_output=b_culprit.outputs if b_culprit else None,
        candidate_span_output=c_culprit.outputs if c_culprit else None,
        divergence_summary=(
            f"Causally isolated regression in {len(steps)} probes: span #{culprit_idx} "
            f"('{c_name}', kind={c_kind}) flipped outcome FAIL -> PASS when restored from baseline."
        ),
        steps=steps,
    )


async def bisect_runs_case(
    *,
    baseline_run: EvalRun,
    candidate_run: EvalRun,
    case_id: str,
    target_path: Path | None = None,
    config: KalpaConfig | None = None,
    db: KalpaDatabase | None = None,
) -> SpanBisectResult:
    """Perform counterfactual span bisection between baseline_run and candidate_run for one case."""
    base_case = next((r for r in baseline_run.results if r.case_id == case_id), None)
    cand_case = next((r for r in candidate_run.results if r.case_id == case_id), None)
    if base_case is None:
        raise KeyError(f"Case '{case_id}' not found in baseline run '{baseline_run.run_id}'.")
    if cand_case is None:
        raise KeyError(f"Case '{case_id}' not found in candidate run '{candidate_run.run_id}'.")

    resolved_target = target_path or Path(candidate_run.suite_path)
    if not resolved_target.exists():
        idx, summary = _first_structural_divergence(base_case.spans, cand_case.spans)
        b_sp = base_case.spans[idx] if idx is not None and idx < len(base_case.spans) else None
        c_sp = cand_case.spans[idx] if idx is not None and idx < len(cand_case.spans) else None
        return SpanBisectResult(
            case_id=case_id,
            baseline_run_id=baseline_run.run_id,
            candidate_run_id=candidate_run.run_id,
            total_baseline_spans=len(base_case.spans),
            total_candidate_spans=len(cand_case.spans),
            replay_calls=0,
            causally_verified=False,
            culprit_span_index=idx,
            culprit_span_name=c_sp.name if c_sp else (b_sp.name if b_sp else None),
            culprit_kind=c_sp.kind.value if c_sp else (b_sp.kind.value if b_sp else None),
            baseline_span_output=b_sp.outputs if b_sp else None,
            candidate_span_output=c_sp.outputs if c_sp else None,
            divergence_summary=f"Structural span diff (suite file unavailable for live replay): {summary}",
        )

    runner = EvalRunner(config=config, db=db)

    async def _probe(prefix_k: int) -> tuple[bool, float]:
        overrides = {i: base_case.spans[i] for i in range(prefix_k) if i < len(base_case.spans)}
        res = await runner.replay_case_with_overrides(
            resolved_target,
            case_id=case_id,
            model_override=candidate_run.model,
            span_overrides=overrides,
        )
        return res.status == CaseStatus.PASSED, res.score

    return await bisect_spans_with_probe(
        baseline_case=base_case,
        candidate_case=cand_case,
        baseline_run_id=baseline_run.run_id,
        candidate_run_id=candidate_run.run_id,
        probe_fn=_probe,
    )
