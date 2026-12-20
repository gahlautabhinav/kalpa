from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_benchmark import run_benchmark_suite  # noqa: E402


async def test_four_strategy_benchmark_savings_and_agreement(tmp_path: Path) -> None:
    out_dir = tmp_path / "bench_out"
    reports = await run_benchmark_suite(
        total_cases=20,
        repeat_ratio=0.60,
        mode="mock",
        agent_model="mock://support-agent-v1",
        judge_fast="mock://judge-fast",
        judge_heavy="mock://judge-heavy",
        naive_judge="mock://judge-heavy",
        concurrency=8,
        out_dir=out_dir,
    )

    assert len(reports) == 4
    rep_a, rep_b, rep_c, rep_d = reports

    # Monotonic cost reduction across strategies A -> B -> C -> D
    assert rep_a.actual_credits > rep_b.actual_credits
    assert rep_b.actual_credits > rep_c.actual_credits
    assert rep_c.actual_credits > rep_d.actual_credits

    # Cold tiered savings + warm cache + off-peak full savings
    assert rep_b.savings_vs_naive_pct >= 50.0
    assert rep_d.savings_vs_naive_pct >= 80.0
    assert rep_d.cache_hits > 0
    assert rep_d.agreement_vs_naive_pct == 100.0

    summary_file = out_dir / "benchmark_summary.json"
    md_file = out_dir / "benchmark_report.md"
    assert summary_file.exists()
    assert md_file.exists()
    parsed = json.loads(summary_file.read_text(encoding="utf-8"))
    assert len(parsed["strategies"]) == 4
