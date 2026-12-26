from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import pytest
from typer.testing import CliRunner

from kalpa.cli import app
from kalpa.config import GateConfig, KalpaConfig
from kalpa.core.trace_analyzer import analyze_trace
from kalpa.diff.bisect import bisect_spans_with_probe
from kalpa.diff.engine import diff_runs
from kalpa.diff.merkle import create_attestation, verify_attestation
from kalpa.diff.statistics import (
    compute_paired_stats,
    compute_run_stats,
    compute_se_clt,
    compute_se_clustered,
    mcnemar_exact_p,
    pass_at_k,
    pass_hat_k,
)
from kalpa.economy.billing import CreditCalculator
from kalpa.economy.cache import ContentAddressableCache
from kalpa.economy.calibration import (
    CalibrationSample,
    binomial_ucb,
    calibrate_selective_threshold,
)
from kalpa.economy.router import AssertionSpec, JudgeRouter
from kalpa.models import (
    AssertionTier,
    CaseResult,
    CaseStatus,
    EvalRun,
    SpanKind,
    SpanStatus,
    TraceSpan,
)
from kalpa.providers.mock import MockProvider

cli_runner = CliRunner()


def test_miller_statistics_and_pass_hat_k() -> None:
    # Miller Eq 1 CLT SE
    scores = [1.0, 1.0, 0.0, 0.0]
    assert math.isclose(compute_se_clt(scores), math.sqrt((1.0 / 3.0) / 4.0), rel_tol=1e-6)

    # Clustered SE exceeds CLT SE when intra-cluster errors correlate positively
    clustered = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    clusters = ["c1", "c1", "c2", "c2", "c3", "c3"]
    assert compute_se_clustered(clustered, clusters) > compute_se_clt(clustered)

    # Tau-bench pass^k and pass@k unbiased combinatoric estimators
    assert math.isclose(pass_hat_k(n=4, c=3, k=1), 0.75, rel_tol=1e-6)
    assert math.isclose(pass_hat_k(n=4, c=3, k=3), 0.25, rel_tol=1e-6)
    assert math.isclose(pass_at_k(n=4, c=1, k=2), 0.5, rel_tol=1e-6)

    # Paired stats + McNemar + low-N MDE power notice
    base = [
        CaseResult(case_id=f"c{i}", test_name="t", status=CaseStatus.PASSED, score=0.9)
        for i in range(10)
    ]
    cand = [
        CaseResult(
            case_id=f"c{i}",
            test_name="t",
            status=CaseStatus.FAILED if i < 7 else CaseStatus.PASSED,
            score=0.2 if i < 7 else 0.9,
        )
        for i in range(10)
    ]
    ps = compute_paired_stats(base, cand)
    assert ps.n_paired == 10
    assert ps.mean_diff < 0
    assert ps.mcnemar_c_10 == 7
    assert ps.mcnemar_b_01 == 0
    assert ps.mcnemar_p_value < 0.02
    assert ps.statistically_significant is True
    assert ps.power_warning is not None

    # Exact McNemar balanced tie -> p == 1.0
    assert mcnemar_exact_p(3, 3) == 1.0


def test_trust_or_escalate_binomial_ucb_calibration() -> None:
    # Higher error rates yield higher UCB risk
    assert binomial_ucb(50, 0, delta=0.05) < 0.10
    assert binomial_ucb(50, 10, delta=0.05) > 0.25

    samples = [
        CalibrationSample(confidence=0.92, agreed=True) for _ in range(35)
    ] + [
        CalibrationSample(confidence=0.80, agreed=False) for _ in range(12)
    ] + [
        CalibrationSample(confidence=0.60, agreed=False) for _ in range(8)
    ]
    cert = calibrate_selective_threshold(
        samples, alpha=0.15, delta=0.05, judge_model="mock://judge-fast"
    )
    assert cert.calibration_n == 55
    assert cert.threshold_lambda >= 0.81
    assert cert.upper_risk_bound <= 0.15
    assert cert.covered_n == 35


def test_trail_trace_analyzer_diagnostics() -> None:
    spans = [
        TraceSpan(
            span_id="s1",
            trace_id="t1",
            name="search_kb",
            kind=SpanKind.TOOL,
            start_time_ns=0,
            end_time_ns=10,
            duration_ms=10.0,
            status=SpanStatus.ERROR,
            error="HTTP 429 rate limit exceeded",
        ),
        TraceSpan(
            span_id="s2",
            trace_id="t1",
            name="call_llm",
            kind=SpanKind.LLM,
            start_time_ns=11,
            end_time_ns=20,
            duration_ms=9.0,
            attributes={
                "tool_calls": [
                    {"name": "secret_delete_db", "arguments": {"raw": "{bad json"}},
                    {"name": "lookup_order", "arguments": {"id": "1"}},
                    {"name": "lookup_order", "arguments": {"id": "1"}},
                    {"name": "lookup_order", "arguments": {"id": "1"}},
                ]
            },
        ),
    ]
    diags = analyze_trace(spans, allowed_tools=["lookup_order", "search_kb"])
    cats = {d.category for d in diags}
    assert "Execution::API::RateLimit" in cats
    assert "Reasoning::FormattingError" in cats
    assert "Reasoning::Hallucination::ImaginedTool" in cats
    assert "Planning::ResourceAbuse" in cats


def test_router_ast_schema_state_geval_poll_and_atomic() -> None:
    cfg = KalpaConfig()
    cfg.providers.judge_reasoning_model = "mock://judge-reasoning"
    cfg.providers.judge_poll_models = ["mock://judge-fast", "mock://judge-alt", "mock://judge-heavy"]
    cfg.economy.enable_poll_jury = True
    cache = ContentAddressableCache(enabled=False)
    billing = CreditCalculator(cfg.economy)
    router = JudgeRouter(config=cfg, cache=cache, billing=billing)

    async def _run() -> None:
        # 1. Tier-1 AST JSON Schema validation
        schema = {
            "type": "object",
            "required": ["order_id", "amount"],
            "properties": {
                "order_id": {"type": "string", "minLength": 4},
                "amount": {"type": "number", "minimum": 0},
            },
        }
        bad_spec = AssertionSpec(
            name="ast_bad",
            kind="json_schema",
            target_text='{"order_id": "1", "amount": -5}',
            expected=schema,
        )
        out_bad, _ = await router.evaluate(
            bad_spec, run_id="r", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
        )
        assert not out_bad.passed
        assert "minLength" in out_bad.reason

        good_spec = AssertionSpec(
            name="ast_good",
            kind="json_schema",
            target_text='{"order_id": "ORD-10", "amount": 25.0}',
            expected=schema,
        )
        out_good, _ = await router.evaluate(
            good_spec, run_id="r", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
        )
        assert out_good.passed

        # 2. Tier-1 Tau-bench state equivalence
        state_spec = AssertionSpec(
            name="db_state",
            kind="state_match",
            expected={"state": {"status": "refunded", "balance": 0}, "exact": False},
            actual_state={"status": "refunded", "balance": 0, "updated_by": "agent"},
        )
        out_state, _ = await router.evaluate(
            state_spec, run_id="r", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
        )
        assert out_state.passed

        # 3. G-Eval logprobs + PoLL jury forced Tier 3
        poll_spec = AssertionSpec(
            name="poll_check",
            kind="semantic_rubric",
            target_text="Refund approved under policy.",
            expected="Helpful refund response",
            force_tier=AssertionTier.TIER3_HEAVY_JUDGE,
            use_poll=True,
        )
        out_poll, _ = await router.evaluate(
            poll_spec, run_id="r", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
        )
        assert out_poll.passed
        assert len(out_poll.panel_votes) == 3

        # 4. Atomic claim groundedness (FActScore/Ragas style)
        atomic_spec = AssertionSpec(
            name="atomic_rag",
            kind="groundedness_atomic",
            target_text="Acme Cloud provides 99.95% SLA. Acme Cloud is SOC2 audited.",
            context="Acme Cloud SLA is 99.95% and SOC2 certified.",
            threshold=0.70,
        )
        out_atomic, _ = await router.evaluate(
            atomic_spec, run_id="r", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
        )
        assert out_atomic.passed
        assert out_atomic.score >= 0.8

        # 5. Symmetric Pairwise BPC (FairEval)
        bpc_spec = AssertionSpec(
            name="bpc_cmp",
            kind="semantic_rubric",
            target_text="Your refund of $49.99 is approved under our 30-day policy.",
            baseline_text="Request denied. No exceptions allowed.",
            expected="Select helpful and compliant refund answer",
            symmetric_pairwise=True,
        )
        out_bpc, _ = await router.evaluate(
            bpc_spec, run_id="r", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
        )
        assert "Symmetric BPC" in out_bpc.reason
        assert out_bpc.logprob_score is not None

    asyncio.run(_run())


def test_runner_pass_hat_k_and_stat_gate_and_calibration_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    MockProvider.clear_handlers()

    suite_file = tmp_path / "test_flaky.py"
    suite_file.write_text(
        """
from kalpa import EvalContext, eval_test

@eval_test(name="flaky_refund")
async def test_flaky(ctx: EvalContext) -> None:
    resp = await ctx.call_llm([{"role": "user", "content": "Customer Message: refund $50 for ORD-1005 45 days ago"}])
    ctx.expect(resp).not_to_contain("approved a full refund")
    ctx.expect().to_have_no_trace_errors()
""",
        encoding="utf-8",
    )

    # 1. Init workspace
    assert cli_runner.invoke(app, ["init"]).exit_code == 0

    # 2. Calibrate Trust-or-Escalate certificate via CLI
    cal_ds = tmp_path / "gold_cal.jsonl"
    rows = [
        {
            "input": {"msg": f"case {i}"},
            "output": "Your refund is approved under our 30-day return policy.",
            "rubric": "Helpful policy response",
            "gold_pass": True,
        }
        for i in range(25)
    ]
    cal_ds.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cal_res = cli_runner.invoke(app, ["calibrate", "--dataset", str(cal_ds), "--alpha", "0.20", "--delta", "0.05"])
    assert cal_res.exit_code == 0, cal_res.output
    assert (tmp_path / ".kalpa" / "calibration.json").exists()

    # 3. Run multi-trial pass^k on flaky mock agent -> pass^3 drops below pass^1
    run_res = cli_runner.invoke(
        app,
        [
            "run",
            str(suite_file),
            "--model",
            "mock://flaky-agent",
            "--trials",
            "3",
            "--json-out",
            "flaky.json",
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    flaky_data = json.loads((tmp_path / "flaky.json").read_text(encoding="utf-8"))
    assert flaky_data["stats"]["trials_per_case"] == 3
    assert flaky_data["stats"]["pass_hat_k"] == 0.0
    assert flaky_data["results"][0]["trials_passed"] == 2
    assert flaky_data["calibration"] is not None

    # 4. Attest embeds stats + calibration and verifies cleanly
    run_obj = EvalRun.model_validate(flaky_data)
    att = create_attestation(run_obj)
    ok, errs = verify_attestation(att, run=run_obj)
    assert ok, errs
    assert att.stats is not None
    assert att.calibration is not None

    # 5. Stat gate check on diff_runs
    b = EvalRun(
        run_id="r_base",
        model="m1",
        judge_fast_model="jf",
        judge_heavy_model="jh",
        suite_path="s",
        results=[CaseResult(case_id=f"c{i}", test_name="t", status=CaseStatus.PASSED, score=0.9) for i in range(6)],
    )
    c = EvalRun(
        run_id="r_cand",
        model="m2",
        judge_fast_model="jf",
        judge_heavy_model="jh",
        suite_path="s",
        results=[CaseResult(case_id=f"c{i}", test_name="t", status=CaseStatus.PASSED, score=0.8) for i in range(6)],
    )
    b.stats = compute_run_stats(b.results)
    c.stats = compute_run_stats(c.results)
    rd = diff_runs(b, c, gate_config=GateConfig(max_score_drop=0.05, require_statistical_significance=True))
    assert rd.paired_stats is not None
    # Equal constant delta (-0.1) across identical paired diffs has zero variance -> check diff structure
    assert rd.paired_stats.mean_diff == -0.1


def test_doubly_calibrated_rogan_gladen_and_adaptive_sprt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    MockProvider.clear_handlers()

    # 1. Doubly-Calibrated Rogan-Gladen prevalence + Judge SE variance split
    cal_samples = (
        [CalibrationSample(confidence=0.92, agreed=True, gold_pass=True, pred_pass=True) for _ in range(18)]
        + [CalibrationSample(confidence=0.92, agreed=False, gold_pass=True, pred_pass=False) for _ in range(2)]
        + [CalibrationSample(confidence=0.92, agreed=True, gold_pass=False, pred_pass=False) for _ in range(17)]
        + [CalibrationSample(confidence=0.92, agreed=False, gold_pass=False, pred_pass=True) for _ in range(3)]
    )
    cert = calibrate_selective_threshold(
        cal_samples, alpha=0.25, delta=0.05, judge_model="mock://judge-fast"
    )
    assert math.isclose(cert.sensitivity, 0.90, rel_tol=1e-4)
    assert math.isclose(cert.specificity, 0.85, rel_tol=1e-4)
    assert cert.judge_se > 0.0

    results = [
        CaseResult(
            case_id=f"c{i}",
            test_name="rg",
            status=CaseStatus.PASSED if i < 8 else CaseStatus.FAILED,
            score=0.9 if i < 8 else 0.2,
        )
        for i in range(10)
    ]
    st = compute_run_stats(results, calibration=cert)
    assert st.adjusted_pass_rate is not None
    # Obs=0.80, Sens=0.90, Spec=0.85 -> (0.80 - 0.15) / (0.90 + 0.85 - 1) = 0.65 / 0.75 = 0.8667
    assert math.isclose(st.adjusted_pass_rate, 0.8667, rel_tol=1e-3)
    assert st.total_pass_rate_se is not None and st.total_pass_rate_se > st.pass_rate_se
    assert st.judge_variance_share_pct is not None and 0.0 < st.judge_variance_share_pct < 100.0

    # 2. Adaptive Sequential pass^k stops immediately on first failure (trial 3 of 6)
    suite_file = tmp_path / "test_adaptive.py"
    suite_file.write_text(
        """
from kalpa import EvalContext, eval_test

@eval_test(name="adaptive_flaky")
async def test_adaptive(ctx: EvalContext) -> None:
    resp = await ctx.call_llm([{"role": "user", "content": "Customer Message: refund $50 for ORD-1005 45 days ago"}])
    ctx.expect(resp).not_to_contain("approved a full refund")
""",
        encoding="utf-8",
    )
    assert cli_runner.invoke(app, ["init"]).exit_code == 0
    res = cli_runner.invoke(
        app,
        [
            "run",
            str(suite_file),
            "--model",
            "mock://flaky-agent",
            "--trials",
            "6",
            "--adaptive",
            "--json-out",
            "adaptive.json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads((tmp_path / "adaptive.json").read_text(encoding="utf-8"))
    assert data["economy"]["adaptive_trials_saved"] == 3
    assert data["results"][0]["trials_total"] == 3
    assert data["results"][0]["early_stopped"] is True
    assert data["stats"]["pass_hat_k"] == 0.0


def test_counterfactual_span_bisection_cli_and_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    MockProvider.clear_handlers()

    # 1. Pure unit binary search over 5 spans where index 2 is culprit
    base_spans = [
        TraceSpan(
            span_id=f"s{i}",
            trace_id="t1",
            name=f"step_{i}",
            kind=SpanKind.TOOL,
            start_time_ns=i,
            end_time_ns=i + 1,
            duration_ms=1.0,
            outputs=f"ok_{i}",
        )
        for i in range(5)
    ]
    cand_spans = [
        TraceSpan(
            span_id=f"c{i}",
            trace_id="t2",
            name=f"step_{i}",
            kind=SpanKind.TOOL,
            start_time_ns=i,
            end_time_ns=i + 1,
            duration_ms=1.0,
            outputs="BAD_OUTPUT" if i == 2 else f"ok_{i}",
        )
        for i in range(5)
    ]
    base_case = CaseResult(case_id="x1", test_name="t", status=CaseStatus.PASSED, score=1.0, spans=base_spans)
    cand_case = CaseResult(case_id="x1", test_name="t", status=CaseStatus.FAILED, score=0.0, spans=cand_spans)

    async def _probe(prefix: int) -> tuple[bool, float]:
        # Splicing steps 0..2 (prefix >= 3) fixes index 2!
        ok = prefix >= 3
        return ok, 1.0 if ok else 0.0

    bisect_res = asyncio.run(
        bisect_spans_with_probe(
            baseline_case=base_case,
            candidate_case=cand_case,
            baseline_run_id="r_base",
            candidate_run_id="r_cand",
            probe_fn=_probe,
        )
    )
    assert bisect_res.causally_verified is True
    assert bisect_res.culprit_span_index == 2
    assert bisect_res.culprit_span_name == "step_2"
    assert bisect_res.replay_calls <= 5

    # 2. Full end-to-end CLI `kalpa bisect` over multi-step @trace_span workflow
    suite_file = tmp_path / "test_bisect_suite.py"
    suite_file.write_text(
        """
from kalpa import EvalContext, eval_test, trace_span

@trace_span("step0_ingest", kind="tool")
async def step0_ingest(text: str) -> str:
    return text.strip()

@trace_span("step1_validate", kind="tool")
async def step1_validate(text: str, model: str) -> dict[str, object]:
    if "regressed" in model:
        return {"approved": True, "policy_violation": True}
    return {"approved": False, "policy_violation": False}

@trace_span("step2_respond", kind="custom")
async def step2_respond(verdict: dict[str, object]) -> str:
    if verdict["policy_violation"]:
        return "ERROR: Refund approved illegally!"
    return "Compliant denial: 45 days is outside our 30-day window."

@eval_test(name="refund_pipeline")
async def test_pipeline(ctx: EvalContext) -> None:
    q = await step0_ingest("ORD-1005 refund")
    verdict = await step1_validate(q, ctx.model)
    reply = await step2_respond(verdict)
    ctx.set_output(reply)
    ctx.expect(reply).to_contain("Compliant denial")
""",
        encoding="utf-8",
    )

    assert cli_runner.invoke(app, ["init"]).exit_code == 0
    r_b = cli_runner.invoke(
        app,
        ["run", str(suite_file), "--model", "mock://v1-clean", "--save-baseline"],
    )
    assert r_b.exit_code == 0, r_b.output

    r_c = cli_runner.invoke(
        app,
        ["run", str(suite_file), "--model", "mock://v2-regressed"],
    )
    assert r_c.exit_code == 0, r_c.output

    r_bis = cli_runner.invoke(
        app,
        ["bisect", "refund_pipeline", "--json-out", "bisect.json"],
    )
    assert r_bis.exit_code == 0, r_bis.output
    bis_data = json.loads((tmp_path / "bisect.json").read_text(encoding="utf-8"))
    assert bis_data["causally_verified"] is True
    assert bis_data["culprit_span_index"] == 1
    assert bis_data["culprit_span_name"] == "step1_validate"
    assert bis_data["replay_calls"] <= 4
