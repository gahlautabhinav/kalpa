from __future__ import annotations

from kalpa.models import CaseDiffStatus, EvalRun, RunDiff


def generate_pr_markdown(diff: RunDiff, candidate_run: EvalRun | None = None) -> str:
    """Generate a zero-truncation GitHub PR Markdown regression & unit-economics report."""
    gate_badge = "PASSED" if diff.gate_passed else "FAILED"
    gate_icon = "✅" if diff.gate_passed else "❌"

    lines: list[str] = [
        f"## {gate_icon} Kalpa Evaluation Gate: **{gate_badge}**",
        "",
        f"- **Baseline:** `{diff.baseline_run_id}` (`{diff.baseline_model}`)",
        f"- **Candidate:** `{diff.candidate_run_id}` (`{diff.candidate_model}`)",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| :--- | ---: | ---: | ---: |",
        (
            f"| Pass Rate | {diff.pass_rate_baseline:.1%} | {diff.pass_rate_candidate:.1%} | "
            f"{(diff.pass_rate_candidate - diff.pass_rate_baseline):+.1%} |"
        ),
        (
            f"| Avg Score | {diff.avg_score_baseline:.3f} | {diff.avg_score_candidate:.3f} | "
            f"{(diff.avg_score_candidate - diff.avg_score_baseline):+.3f} |"
        ),
        f"| Regressions | - | **{diff.regressions_count}** | - |",
        f"| Improvements | - | **{diff.improvements_count}** | - |",
        "",
    ]

    if diff.gate_failures:
        lines.append("### Gate Violations")
        for failure in diff.gate_failures:
            lines.append(f"- ❌ {failure}")
        lines.append("")

    if candidate_run is not None:
        econ = candidate_run.economy
        schedule = "Off-Peak (0.5x)" if econ.is_offpeak else "Peak (1.0x)"
        lines.extend(
            [
                "### DeepSeek Unit Economics & Savings",
                "",
                "| Metric | Value |",
                "| :--- | :--- |",
                f"| Schedule | {schedule} |",
                f"| SHA-256 Cache Hit Rate | {econ.cache_hit_rate:.1f}% ({econ.cache_hits} hits / {econ.cache_misses} misses) |",
                f"| 3-Tier Judge Routing | T1: {econ.tier1_count} · T2: {econ.tier2_count} · T3: {econ.tier3_count} ({econ.escalations_count} escalated) |",
                f"| Actual vs Naive Credits | {econ.actual_credits:.4f} vs {econ.naive_credits:.4f} |",
                f"| **Total Cost Savings** | **{econ.saved_credits:.4f} credits ({econ.savings_pct:.1f}%)** |",
                "",
            ]
        )

    lines.extend(
        [
            f"### All Test Cases ({len(diff.case_diffs)} total — Zero Truncation)",
            "",
            "| Case ID | Status | Baseline Score | Candidate Score | Delta | Spans | Credits Delta |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for cd in diff.case_diffs:
        b_score = f"{cd.baseline_score:.3f}" if cd.baseline_score is not None else "-"
        c_score = f"{cd.candidate_score:.3f}" if cd.candidate_score is not None else "-"
        lines.append(
            f"| `{cd.case_id}` | `{cd.status.value}` | {b_score} | {c_score} | "
            f"{cd.score_delta:+.3f} | {len(cd.baseline_spans)} -> {len(cd.candidate_spans)} | "
            f"{cd.credits_delta:+.4f} |"
        )

    failed_or_regressed = [
        cd
        for cd in diff.case_diffs
        if cd.status in {CaseDiffStatus.NEW_FAIL, CaseDiffStatus.REGRESSED}
        or cd.candidate_passed is False
    ]
    if failed_or_regressed:
        lines.extend(["", "### Regression & Failure Diagnostics", ""])
        for cd in failed_or_regressed:
            lines.append("<details>")
            lines.append(
                f"<summary><strong>{cd.case_id}</strong> — <code>{cd.status.value}</code> "
                f"(score {cd.baseline_score} -> {cd.candidate_score})</summary>"
            )
            lines.append("")
            lines.append("**Assertions:**")
            for ad in cd.assertion_diffs:
                lines.append(
                    f"- `{ad.name}`: baseline={ad.baseline_passed} ({ad.baseline_score}) -> "
                    f"candidate={ad.candidate_passed} ({ad.candidate_score})"
                )
            lines.append("")
            lines.append("**Candidate Spans:**")
            for sp in cd.candidate_spans:
                lines.append(f"- `[{sp.kind.value}]` {sp.name} ({sp.duration_ms:.1f}ms)")
            lines.append("")
            lines.append("**Baseline Output:**")
            lines.append(f"```text\n{cd.baseline_output}\n```")
            lines.append("**Candidate Output:**")
            lines.append(f"```text\n{cd.candidate_output}\n```")
            lines.append("</details>")
            lines.append("")

    if candidate_run is not None:
        lines.extend(
            [
                "---",
                f"Merkle Attestation Root: `{candidate_run.merkle_root}`",
            ]
        )

    return "\n".join(lines)
