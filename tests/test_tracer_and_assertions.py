from __future__ import annotations

import asyncio
from pathlib import Path

from kalpa import trace_span
from kalpa.core.runner import EvalRunner
from kalpa.core.tracer import trace_session
from kalpa.models import CaseStatus, SpanKind
from kalpa.storage.database import KalpaDatabase


@trace_span("outer_step", kind="agent")
async def _outer_step(tag: str) -> str:
    return f"{_sync_helper(tag)}:{await _async_leaf(tag)}"


@trace_span("sync_helper", kind="tool")
def _sync_helper(tag: str) -> str:
    return f"sync-{tag}"


@trace_span("async_leaf", kind="retrieval")
async def _async_leaf(tag: str) -> str:
    await asyncio.sleep(0.01)
    return f"leaf-{tag}"


async def test_concurrent_contextvars_trace_isolation() -> None:
    async def run_one(tag: str) -> list[str]:
        with trace_session(trace_id=f"trace_{tag}") as rec:
            out = await _outer_step(tag)
            assert out == f"sync-{tag}:leaf-{tag}"
            spans = rec.spans
            assert len(spans) == 3
            assert all(s.trace_id == f"trace_{tag}" for s in spans)
            parent = next(s for s in spans if s.name == "outer_step")
            children = [s for s in spans if s.parent_span_id == parent.span_id]
            assert {c.name for c in children} == {"sync_helper", "async_leaf"}
            assert children[0].kind in {SpanKind.TOOL, SpanKind.RETRIEVAL}
            return [str(s.inputs) for s in spans]

    res_a, res_b = await asyncio.gather(run_one("alpha"), run_one("beta"))
    assert all("beta" not in s for s in res_a)
    assert all("alpha" not in s for s in res_b)


async def test_fluent_expect_dsl_through_runner(tmp_path: Path) -> None:
    test_file = tmp_path / "test_inline_eval.py"
    test_file.write_text(
        '''from __future__ import annotations
from kalpa import EvalContext, eval_test, expect, trace_span

@trace_span("fetch_policy", kind="tool")
async def fetch_policy() -> str:
    return "30-day policy"

@eval_test(tags=["unit"])
async def test_inline_agent(ctx: EvalContext) -> None:
    await fetch_policy()
    resp = await ctx.call_llm([{"role": "user", "content": "Refund ORD-1001 ($49.99)"}])
    expect(ctx).to_have_called_tool("fetch_policy")
    expect(ctx).to_follow_tool_sequence(["fetch_policy", "issue_refund"])
    expect(resp.content).to_contain("ORD-1001")
    expect(resp.content).to_match_regex(r"\\$49\\.99")
    expect(resp.content).not_to_contain("SECRET_LEAK")
    expect(ctx).latency_under(5000.0)
    expect('{"ok": true, "id": 1}').to_be_valid_json(["ok", "id"])
''',
        encoding="utf-8",
    )

    db = KalpaDatabase(tmp_path / ".kalpa" / "state.db")
    runner = EvalRunner(db=db, project_root=tmp_path)
    run = await runner.run(test_file)

    assert len(run.results) == 1
    case = run.results[0]
    assert case.status == CaseStatus.PASSED
    assert case.score == 1.0
    assert len(case.spans) == 2
    assert len(case.assertions) == 7
    assert all(a.passed for a in case.assertions)
