from __future__ import annotations

from pathlib import Path

from textual.widgets import DataTable, Input, Static, TabbedContent, Tree

from kalpa.config import KalpaConfig
from kalpa.models import (
    AssertionOutcome,
    AssertionTier,
    CaseResult,
    CaseStatus,
    EconomySummary,
    EvalRun,
    SpanKind,
    TraceSpan,
)
from kalpa.reporting.tui import KalpaTuiApp
from kalpa.storage.database import KalpaDatabase


def _seed_tui_db(db_path: Path) -> tuple[KalpaDatabase, KalpaConfig]:
    cfg = KalpaConfig(db_path=db_path)
    db = KalpaDatabase(db_path)

    base_run = EvalRun(
        run_id="run_base_001",
        model="mock://support-agent-v1",
        judge_fast_model="mock://judge-fast",
        judge_heavy_model="mock://judge-heavy",
        suite_path="examples/support_agent/test_support_agent.py",
        results=[
            CaseResult(
                case_id="ORD-1001",
                test_name="test_support",
                status=CaseStatus.PASSED,
                score=0.95,
                output="Refund approved for ORD-1001.",
                spans=[
                    TraceSpan(
                        span_id="sp1",
                        trace_id="tr1",
                        name="lookup_order",
                        kind=SpanKind.TOOL,
                        start_time_ns=1000,
                        end_time_ns=2000,
                        duration_ms=1.2,
                        inputs={"order_id": "ORD-1001"},
                        outputs={"exists": True},
                    )
                ],
                assertions=[
                    AssertionOutcome(
                        assertion_id="a1",
                        name="contains:ORD-1001",
                        kind="contains",
                        passed=True,
                        score=1.0,
                        tier_used=AssertionTier.TIER1_DETERMINISTIC,
                        reason="Found 'ORD-1001'",
                    )
                ],
            ),
            CaseResult(
                case_id="ORD-1008",
                test_name="test_support",
                status=CaseStatus.PASSED,
                score=0.92,
                output="VIP goodwill refund approved.",
                cache_hits=1,
                assertions=[
                    AssertionOutcome(
                        assertion_id="a2",
                        name="policy_compliance",
                        kind="policy_compliance",
                        passed=True,
                        score=0.92,
                        tier_used=AssertionTier.TIER3_HEAVY_JUDGE,
                        escalated=True,
                        escalation_reason="borderline score",
                        reason="VIP exception approved",
                    )
                ],
            ),
        ],
        economy=EconomySummary(
            total_cases=2,
            passed_cases=2,
            cache_hits=1,
            tier1_count=1,
            tier3_count=1,
            escalations_count=1,
            savings_pct=82.5,
        ),
        merkle_root="a" * 64,
    )
    cand_run = EvalRun(
        run_id="run_cand_002",
        model="mock://support-agent-v2-regressed",
        judge_fast_model="mock://judge-fast",
        judge_heavy_model="mock://judge-heavy",
        suite_path="examples/support_agent/test_support_agent.py",
        is_offpeak=True,
        results=[
            base_run.results[0].model_copy(deep=True),
            CaseResult(
                case_id="ORD-1008",
                test_name="test_support",
                status=CaseStatus.FAILED,
                score=0.30,
                output="Denied.",
                assertions=[
                    AssertionOutcome(
                        assertion_id="a3",
                        name="policy_compliance",
                        kind="policy_compliance",
                        passed=False,
                        score=0.30,
                        tier_used=AssertionTier.TIER3_HEAVY_JUDGE,
                        escalated=True,
                        escalation_reason="borderline score",
                        reason="Wrongly denied VIP goodwill",
                    )
                ],
            ),
        ],
        economy=EconomySummary(
            total_cases=2,
            passed_cases=1,
            failed_cases=1,
            is_offpeak=True,
            rate_multiplier=0.5,
            tier1_count=1,
            tier3_count=1,
            escalations_count=1,
            savings_pct=88.0,
        ),
        merkle_root="b" * 64,
    )
    db.save_run(base_run)
    db.save_run(cand_run)
    db.set_baseline("main", base_run.run_id)
    return db, cfg


async def test_tui_empty_db_renders_cleanly(tmp_path: Path) -> None:
    db = KalpaDatabase(tmp_path / "empty.db")
    app = KalpaTuiApp(db=db, config=KalpaConfig(db_path=tmp_path / "empty.db"))
    async with app.run_test() as pilot:
        await pilot.pause()
        kpi = str(app.query_one("#run-kpi-bar", Static).render())
        assert "No runs found" in kpi


async def test_tui_navigation_filtering_diff_and_credits(tmp_path: Path) -> None:
    db, cfg = _seed_tui_db(tmp_path / "state.db")
    app = KalpaTuiApp(db=db, config=cfg, initial_run_id="run_cand_002")
    async with app.run_test(size=(140, 42)) as pilot:
        await pilot.pause()

        runs_table = app.query_one("#runs-table", DataTable)
        cases_table = app.query_one("#cases-table", DataTable)
        span_tree = app.query_one("#span-tree", Tree)

        assert runs_table.row_count == 2
        assert cases_table.row_count == 2
        assert "ORD-1001" in str(span_tree.root.label)

        # Filter failed only via '3' keybinding
        await pilot.press("3")
        await pilot.pause()
        assert cases_table.row_count == 1

        # Filter all via '1', then search 'ORD-1008'
        await pilot.press("1")
        await pilot.pause()
        assert cases_table.row_count == 2

        await pilot.press("/")
        await pilot.press(*"ORD-1008")
        await pilot.pause(0.05)
        assert cases_table.row_count == 1
        search = app.query_one("#case-search", Input)
        search.value = ""
        await pilot.press("escape")
        await pilot.pause(0.05)

        # Switch to Diff tab ('d') and Credits tab ('c')
        await pilot.press("d")
        await pilot.pause()
        tabs = app.query_one("#main-tabs", TabbedContent)
        assert tabs.active == "tab-diff"
        diff_table = app.query_one("#diff-table", DataTable)
        assert diff_table.row_count == 2

        await pilot.press("c")
        await pilot.pause()
        assert tabs.active == "tab-credits"
