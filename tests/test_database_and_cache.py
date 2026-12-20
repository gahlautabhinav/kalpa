from __future__ import annotations

from pathlib import Path

from kalpa.economy.cache import ContentAddressableCache, canonical_sha256
from kalpa.models import (
    CaseResult,
    CaseStatus,
    CreditLedgerEntry,
    EconomySummary,
    EvalRun,
    ModelResponse,
    TokenUsage,
)
from kalpa.storage.database import KalpaDatabase


def test_sqlite_wal_mode_and_run_persistence(tmp_path: Path) -> None:
    db = KalpaDatabase(tmp_path / ".kalpa" / "state.db")
    pragmas = db.get_pragmas()
    assert pragmas["journal_mode"] == "wal"

    run = EvalRun(
        run_id="run_test_001",
        git_commit="abc1234",
        git_branch="main",
        model="mock://support-agent-v1",
        judge_fast_model="mock://judge-fast",
        judge_heavy_model="mock://judge-heavy",
        suite_path="examples/support_agent/test_support_agent.py",
        is_offpeak=True,
        results=[
            CaseResult(
                case_id="c1",
                test_name="test_one",
                status=CaseStatus.PASSED,
                score=1.0,
                output="Refund approved.",
            )
        ],
        economy=EconomySummary(total_cases=1, passed_cases=1, is_offpeak=True, rate_multiplier=0.5),
        merkle_root="deadbeef" * 8,
    )
    db.save_run(run)
    db.set_baseline("main", run.run_id)

    loaded = db.get_run("run_test")
    assert loaded is not None
    assert loaded.run_id == "run_test_001"
    assert loaded.results[0].output == "Refund approved."

    baseline = db.get_baseline_run("main")
    assert baseline is not None
    assert baseline.run_id == run.run_id

    entries = [
        CreditLedgerEntry(
            run_id=run.run_id,
            category="model_call",
            model="mock://support-agent-v1",
            is_offpeak=True,
            rate_multiplier=0.5,
            actual_credits=0.05,
            naive_credits=0.20,
            saved_credits=0.15,
        )
    ]
    db.record_credit_entries(entries)
    totals = db.get_credit_totals(run_id=run.run_id)
    assert totals["actual_credits"] == 0.05
    assert totals["saved_credits"] == 0.15


def test_sha256_cache_determinism_and_persistence(tmp_path: Path) -> None:
    db = KalpaDatabase(tmp_path / "state.db")
    cache = ContentAddressableCache(db, enabled=True)

    k1 = ContentAddressableCache.make_model_key(
        model="mock://support-agent-v1",
        messages=[{"role": "user", "content": "Refund ORD-1001"}],
        temperature=0.0,
    )
    k2 = ContentAddressableCache.make_model_key(
        model="mock://support-agent-v1",
        messages=[{"content": "Refund ORD-1001", "role": "user"}],
        temperature=0.0,
    )
    assert k1 == k2
    assert canonical_sha256({"b": 2, "a": 1}) == canonical_sha256({"a": 1, "b": 2})

    assert cache.get_model_response(k1) is None
    resp = ModelResponse(
        content="Approved",
        model="mock://support-agent-v1",
        provider="mock",
        usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    cache.set_model_response(k1, resp, credits_saved=0.08)

    # Fresh cache backed by same SQLite DB hits L2
    fresh_cache = ContentAddressableCache(db, enabled=True)
    hit = fresh_cache.get_model_response(k1)
    assert hit is not None
    assert hit.cache_hit is True
    assert hit.content == "Approved"

    stats = db.get_cache_stats()
    assert stats["entries"] == 1
    assert stats["total_hits"] == 1
