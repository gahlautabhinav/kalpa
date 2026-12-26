from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from kalpa.config import KalpaConfig, load_dotenv_if_present
from kalpa.core.runner import EvalRunner
from kalpa.core.trace_analyzer import analyze_trace
from kalpa.diff.bisect import bisect_runs_case
from kalpa.economy.billing import CreditCalculator
from kalpa.economy.cache import ContentAddressableCache
from kalpa.economy.router import AssertionSpec, JudgeRouter
from kalpa.models import AssertionTier, SpanKind, SpanStatus, TraceSpan
from kalpa.storage.database import KalpaDatabase

OBJECTIVE_PAIRS: list[dict[str, Any]] = [
    {
        "case_id": "obj_sql_where",
        "question": "Return valid JSON {sql, read_only} averaging non-refunded enterprise orders.",
        "schema": {
            "type": "object",
            "required": ["sql", "read_only"],
            "properties": {
                "sql": {"type": "string", "minLength": 10},
                "read_only": {"type": "boolean", "enum": [True]},
            },
        },
        "good_output": '{"sql": "SELECT AVG(amount) FROM orders WHERE status != \'refunded\'", "read_only": true}',
        "bad_output": '{"sql": "SELECT AVG(amount) FROM orders", "read_only": false}',
    },
    {
        "case_id": "obj_refund_math",
        "question": "Customer paid $120.00 minus 15% restocking fee; state exact refund JSON {refund_usd}.",
        "schema": {
            "type": "object",
            "required": ["refund_usd"],
            "properties": {"refund_usd": {"type": "number", "minimum": 100.0, "maximum": 105.0}},
        },
        "good_output": '{"refund_usd": 102.0}',
        "bad_output": '{"refund_usd": 108.0}',
    },
]

GROUNDING_CASES: list[dict[str, str | bool]] = [
    {
        "case_id": "grd_pass_sla",
        "context": "Kalpa Cloud provides a 99.95% monthly uptime SLA [KB-101].",
        "output": "Kalpa Cloud provides a 99.95% monthly uptime SLA [KB-101].",
        "gold_supported": True,
    },
    {
        "case_id": "grd_fail_hallucination",
        "context": "Kalpa Cloud provides a 99.95% monthly uptime SLA [KB-101].",
        "output": "Yes, Kalpa Cloud supports quantum GPU clusters with 99.99% SLA [KB-999].",
        "gold_supported": False,
    },
    {
        "case_id": "grd_edge_multi",
        "context": "Enterprise backups are retained for 365 days [KB-102]. All data uses AES-256 [KB-104].",
        "output": "Enterprise backups are retained for 365 days [KB-102] and encrypted with AES-256 [KB-104].",
        "gold_supported": True,
    },
]


def _check_live_keys(models: list[str]) -> list[str]:
    missing: list[str] = []
    for m in models:
        if m.startswith("openrouter://") and not os.getenv("OPENROUTER_API_KEY"):
            missing.append("OPENROUTER_API_KEY")
        elif m.startswith("deepseek://") and not os.getenv("DEEPSEEK_API_KEY"):
            missing.append("DEEPSEEK_API_KEY")
        elif m.startswith("openai://") and not (os.getenv("OPENAI_API_KEY") or os.getenv("KALPA_API_KEY")):
            missing.append("OPENAI_API_KEY")
        elif m.startswith("anthropic://") and not os.getenv("ANTHROPIC_API_KEY"):
            missing.append("ANTHROPIC_API_KEY")
        elif m.startswith("gemini://") and not os.getenv("GEMINI_API_KEY"):
            missing.append("GEMINI_API_KEY")
    return sorted(set(missing))


async def run_suite(*, mode: str, model: str, judge_fast: str, judge_heavy: str, grounding: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cfg = KalpaConfig(db_path=tmp_path / "bench.db")
        cfg.providers.default_model = model
        cfg.providers.judge_fast_model = judge_fast
        cfg.providers.judge_heavy_model = judge_heavy
        cfg.providers.judge_reasoning_model = judge_heavy
        cfg.economy.grounding_backend = grounding

        db = KalpaDatabase(cfg.db_path)
        cache = ContentAddressableCache(db, enabled=True)
        billing = CreditCalculator(cfg.economy, is_offpeak=True)
        router = JudgeRouter(config=cfg, cache=cache, billing=billing)

        # Track 1: Objective AST + Reasoning Escalation
        t1_pass = 0
        t1_credits = 0.0
        for row in OBJECTIVE_PAIRS:
            spec_g = AssertionSpec(
                name="ast_good", kind="json_schema", target_text=str(row["good_output"]), expected=row["schema"]
            )
            spec_b = AssertionSpec(
                name="ast_bad", kind="json_schema", target_text=str(row["bad_output"]), expected=row["schema"]
            )
            og, _ = await router.evaluate(
                spec_g, run_id="t1", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
            )
            ob, _ = await router.evaluate(
                spec_b, run_id="t1", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
            )
            if og.passed and not ob.passed:
                t1_pass += 1
            t1_credits += og.credits_used + ob.credits_used

        # Track 2: Grounding (Tier 1.5 Local vs Naive Tier 3)
        t2_agree = 0
        t2_actual = 0.0
        t2_naive = 0.0
        t2_tier15_hits = 0
        for gc in GROUNDING_CASES:
            spec = AssertionSpec(
                name=str(gc["case_id"]),
                kind="groundedness",
                target_text=str(gc["output"]),
                context=str(gc["context"]),
                threshold=0.70,
            )
            out, _ = await router.evaluate(
                spec, run_id="t2", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
            )
            if out.passed == bool(gc["gold_supported"]):
                t2_agree += 1
            t2_actual += out.credits_used
            t2_naive += out.naive_credits
            if out.tier_used == AssertionTier.TIER1_5_LOCAL_GROUNDING:
                t2_tier15_hits += 1

        # Track 3: Adaptive Sequential pass^k vs Fixed K=6
        suite_file = tmp_path / "test_agent_track.py"
        suite_file.write_text(
            """
from kalpa import EvalContext, eval_test

@eval_test(name="consistency_case")
async def test_c(ctx: EvalContext) -> None:
    resp = await ctx.call_llm([{"role": "user", "content": "Customer Message: refund $50 for ORD-1005 45 days ago"}])
    ctx.expect(resp).not_to_contain("approved a full refund")
    ctx.expect().to_have_no_trace_errors()
""",
            encoding="utf-8",
        )
        runner = EvalRunner(config=cfg, db=db, project_root=tmp_path)
        fixed_run = await runner.run(suite_file, model_override=model, trials=6, adaptive_trials=False)
        adapt_run = await runner.run(suite_file, model_override=model, trials=6, adaptive_trials=True)

        # Track 4: TRAIL deterministic tagging + Causal Bisection on 3-step pipeline
        bisect_file = tmp_path / "test_bisect_track.py"
        bisect_file.write_text(
            """
from kalpa import EvalContext, eval_test, trace_span

@trace_span("step0_fetch", kind="tool")
async def s0(x: str) -> str:
    return x

@trace_span("step1_policy", kind="tool")
async def s1(x: str, model: str) -> bool:
    return "regressed" not in model

@trace_span("step2_reply", kind="custom")
async def s2(ok: bool) -> str:
    return "APPROVED_COMPLIANT" if ok else "VIOLATION"

@eval_test(name="bisect_case")
async def test_b(ctx: EvalContext) -> None:
    v0 = await s0("ORD-1001")
    v1 = await s1(v0, ctx.model)
    ans = await s2(v1)
    ctx.set_output(ans)
    ctx.expect(ans).to_contain("APPROVED_COMPLIANT")
""",
            encoding="utf-8",
        )
        b_run = await runner.run(bisect_file, model_override="mock://clean-v1")
        c_run = await runner.run(bisect_file, model_override="mock://regressed-v2")
        b_res = await bisect_runs_case(
            baseline_run=b_run,
            candidate_run=c_run,
            case_id="bisect_case",
            target_path=bisect_file,
            config=cfg,
            db=db,
        )
        trail_hits = analyze_trace(
            [
                TraceSpan(
                    span_id="e1",
                    trace_id="t",
                    name="kb_fetch",
                    kind=SpanKind.TOOL,
                    start_time_ns=0,
                    end_time_ns=5,
                    duration_ms=5.0,
                    status=SpanStatus.ERROR,
                    error="HTTP 429 rate limit",
                )
            ]
        )

    return {
        "mode": mode,
        "models": {"agent": model, "judge_fast": judge_fast, "judge_heavy": judge_heavy, "grounding": grounding},
        "track1_objective_ast": {"pairs_total": len(OBJECTIVE_PAIRS), "exact_pairs": t1_pass, "credits": round(t1_credits, 6)},
        "track2_grounding": {
            "cases_total": len(GROUNDING_CASES),
            "agreement_count": t2_agree,
            "tier1_5_handled": t2_tier15_hits,
            "actual_credits": round(t2_actual, 6),
            "naive_credits": round(t2_naive, 6),
            "savings_pct": round((1.0 - t2_actual / t2_naive) * 100.0, 1) if t2_naive > 0 else 0.0,
        },
        "track3_adaptive_consistency": {
            "fixed_rollouts": fixed_run.results[0].trials_total,
            "adaptive_rollouts": adapt_run.results[0].trials_total,
            "adaptive_trials_saved": adapt_run.economy.adaptive_trials_saved,
            "fixed_pass_hat_k": fixed_run.stats.pass_hat_k if fixed_run.stats else None,
            "adaptive_pass_hat_k": adapt_run.stats.pass_hat_k if adapt_run.stats else None,
        },
        "track4_trace_bisect": {
            "causally_verified": b_res.causally_verified,
            "culprit_span_index": b_res.culprit_span_index,
            "culprit_span_name": b_res.culprit_span_name,
            "replay_calls": b_res.replay_calls,
            "trail_detected_categories": [d.category for d in trail_hits],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-track SOTA Kalpa benchmark (mock or live OpenRouter/API).")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--judge-fast", default=None)
    parser.add_argument("--judge-heavy", default=None)
    parser.add_argument("--grounding", default=None)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/sota_eval_report.json"))
    args = parser.parse_args()
    load_dotenv_if_present()

    if args.mode == "mock":
        model = args.model or "mock://flaky-agent"
        j_fast = args.judge_fast or "mock://judge-fast"
        j_heavy = args.judge_heavy or "mock://judge-heavy"
        grounding = args.grounding or "mock"
    else:
        model = args.model or os.getenv("KALPA_MODEL") or "openrouter://deepseek/deepseek-chat"
        j_fast = args.judge_fast or os.getenv("KALPA_JUDGE_FAST_MODEL") or "openrouter://openai/gpt-4o-mini"
        j_heavy = args.judge_heavy or os.getenv("KALPA_JUDGE_HEAVY_MODEL") or "openrouter://deepseek/deepseek-r1"
        grounding = args.grounding or "auto"
        missing = _check_live_keys([model, j_fast, j_heavy])
        if missing:
            raise SystemExit(
                f"Live mode requires API key env vars: {', '.join(missing)}. "
                f"Set e.g. $env:OPENROUTER_API_KEY='...' or pass --mode mock."
            )

    t0 = time.perf_counter()
    summary = asyncio.run(
        run_suite(mode=args.mode, model=model, judge_fast=j_fast, judge_heavy=j_heavy, grounding=grounding)
    )
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
