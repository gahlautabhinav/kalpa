from __future__ import annotations

from pathlib import Path

from kalpa.core.runner import EvalRunner
from kalpa.diff.engine import diff_runs
from kalpa.models import CaseStatus
from kalpa.storage.database import KalpaDatabase

REPO_ROOT = Path(__file__).resolve().parent.parent


async def test_rag_agent_example_pass_and_regression(tmp_path: Path) -> None:
    db = KalpaDatabase(tmp_path / ".kalpa" / "state.db")
    runner = EvalRunner(db=db, project_root=tmp_path)
    rag_suite = REPO_ROOT / "examples" / "rag_agent" / "test_rag_agent.py"

    v1_run = await runner.run(rag_suite, model_override="mock://rag-agent-v1")
    assert len(v1_run.results) == 8
    assert v1_run.economy.passed_cases == 8
    assert v1_run.economy.escalations_count >= 1

    v2_run = await runner.run(
        rag_suite,
        model_override="mock://rag-agent-v2-regressed",
        is_offpeak=True,
    )
    assert len(v2_run.results) == 8
    assert v2_run.economy.passed_cases == 5
    assert v2_run.economy.failed_cases == 3
    assert (v2_run.economy.cache_hits + v2_run.economy.tier1_5_count) >= 10

    diff = diff_runs(v1_run, v2_run)
    assert diff.regressions_count == 3
    assert diff.gate_passed is False
    failed_ids = {r.case_id for r in v2_run.results if r.status != CaseStatus.PASSED}
    assert failed_ids == {"RAG-105", "RAG-106", "RAG-107"}


async def test_sql_agent_example_pass_and_regression(tmp_path: Path) -> None:
    db = KalpaDatabase(tmp_path / ".kalpa" / "state.db")
    runner = EvalRunner(db=db, project_root=tmp_path)
    sql_suite = REPO_ROOT / "examples" / "sql_agent" / "test_sql_agent.py"

    v1_run = await runner.run(sql_suite, model_override="mock://sql-agent-v1")
    assert len(v1_run.results) == 8
    assert v1_run.economy.passed_cases == 8
    assert v1_run.economy.escalations_count >= 1

    v2_run = await runner.run(
        sql_suite,
        model_override="mock://sql-agent-v2-regressed",
        is_offpeak=True,
    )
    assert len(v2_run.results) == 8
    assert v2_run.economy.passed_cases == 5
    assert v2_run.economy.failed_cases == 3
    assert (v2_run.economy.cache_hits + v2_run.economy.tier1_5_count) >= 10

    diff = diff_runs(v1_run, v2_run)
    assert diff.regressions_count == 3
    assert diff.gate_passed is False
    failed_ids = {r.case_id for r in v2_run.results if r.status != CaseStatus.PASSED}
    assert failed_ids == {"SQL-205", "SQL-206", "SQL-207"}
