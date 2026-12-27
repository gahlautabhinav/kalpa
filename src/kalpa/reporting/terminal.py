from __future__ import annotations

from typing import Any

from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from kalpa.models import (
    AssertionTier,
    CaseDiffStatus,
    CaseStatus,
    CreditLedgerEntry,
    EvalRun,
    RunDiff,
    TraceSpan,
)


def _format_tiers(tiers: list[AssertionTier]) -> str:
    if not tiers:
        return "-"
    labels: list[str] = []
    for t in tiers:
        if t == AssertionTier.TIER1_DETERMINISTIC:
            labels.append("T1")
        elif t == AssertionTier.TIER1_5_LOCAL_GROUNDING:
            labels.append("T1.5")
        elif t == AssertionTier.TIER2_FAST_JUDGE:
            labels.append("T2")
        else:
            labels.append("T3")
    return ",".join(sorted(set(labels)))


def _format_span_tree_lines(spans: list[TraceSpan]) -> list[str]:
    if not spans:
        return ["(no spans recorded)"]
    by_parent: dict[str | None, list[TraceSpan]] = {}
    span_ids = {s.span_id for s in spans}
    for s in spans:
        parent = s.parent_span_id if s.parent_span_id in span_ids else None
        by_parent.setdefault(parent, []).append(s)

    lines: list[str] = []

    def _walk(parent_id: str | None, depth: int) -> None:
        for sp in by_parent.get(parent_id, []):
            indent = "  " * depth
            tok = f" | {sp.token_usage.total_tokens} tok" if sp.token_usage else ""
            cache_tag = " [CACHED]" if sp.attributes.get("cache_hit") else ""
            err_tag = f" [ERR: {sp.error}]" if sp.error else ""
            lines.append(
                f"{indent}- [{sp.kind.value}] {sp.name} ({sp.duration_ms:.1f}ms{tok}){cache_tag}{err_tag}"
            )
            _walk(sp.span_id, depth + 1)

    _walk(None, 0)
    return lines


def render_run_report(run: EvalRun, *, console: Console | None = None) -> None:
    """Render full evaluation results, every span, and unit-economics breakdown to terminal."""
    out = console or Console()
    econ = run.economy
    rate_label = "OFF-PEAK (0.5x)" if econ.is_offpeak else "PEAK (1.0x)"

    header = Text()
    header.append(f"Run ID: {run.run_id}   ", style="bold cyan")
    header.append(f"Model: {run.model}   ", style="bold white")
    header.append(f"Schedule: {rate_label}\n", style="bold green" if econ.is_offpeak else "yellow")
    header.append(f"Git: {run.git_branch}@{run.git_commit}", style="dim")
    if run.git_dirty:
        header.append(" (dirty)", style="yellow")
    header.append(f"   Merkle Root: {run.merkle_root}", style="dim")
    out.print(Panel(header, title="Kalpa Evaluation Run", border_style="cyan"))

    # DeepSeek Unit-Economics Panel
    econ_table = Table(title="DeepSeek Unit-Economics & Savings Breakdown", show_header=True)
    econ_table.add_column("Metric", style="bold")
    econ_table.add_column("Value", justify="right")
    econ_table.add_column("Details", style="dim")
    econ_table.add_row(
        "Pass Rate / Avg Score",
        f"{run.pass_rate:.1%} ({econ.passed_cases}/{econ.total_cases})",
        f"avg_score={run.avg_score:.3f}, failed={econ.failed_cases}, uncertain={econ.uncertain_cases}, errors={econ.error_cases}",
    )
    if run.stats is not None:
        se_val = run.stats.se_clustered if run.stats.se_clustered is not None else run.stats.se_clt
        se_tag = f"clustered ({run.stats.n_clusters} clusters)" if run.stats.se_clustered is not None else "CLT"
        ci_details = f"95% CI [{run.stats.ci95_low:.3f}, {run.stats.ci95_high:.3f}] ({se_tag} SE={se_val:.4f})"
        if run.stats.pass_hat_k is not None and run.stats.trials_per_case > 1:
            ci_details += f" | pass^{run.stats.trials_per_case}={run.stats.pass_hat_k:.1%}"
        econ_table.add_row("Statistical Precision", f"±{1.96 * se_val:.3f}", ci_details)
        if run.stats.adjusted_pass_rate is not None and run.stats.adjusted_ci95_low is not None:
            share_j = run.stats.judge_variance_share_pct or 0.0
            share_s = round(max(0.0, 100.0 - share_j), 1)
            econ_table.add_row(
                "Doubly-Calibrated Pass",
                f"{run.stats.adjusted_pass_rate:.1%}",
                f"95% CI [{run.stats.adjusted_ci95_low:.1%}, {run.stats.adjusted_ci95_high:.1%}] "
                f"(var: {share_s:.1f}% sampling / {share_j:.1f}% judge)",
            )
    if econ.adaptive_trials_saved > 0:
        econ_table.add_row(
            "Adaptive SPRT Savings",
            f"{econ.adaptive_trials_saved} rollouts skipped",
            "Early-stopped multi-trial cases",
        )
    if run.calibration is not None:
        cal = run.calibration
        econ_table.add_row(
            "Conformal Calibration",
            f"λ≥{cal.threshold_lambda:.2f}",
            f"1-α={1.0 - cal.alpha:.0%} (δ={cal.delta:.2f}, UCB={cal.upper_risk_bound:.3f}, cov={cal.empirical_coverage:.1%})",
        )
    econ_table.add_row(
        "SHA-256 Cache Hits",
        f"{econ.cache_hits} ({econ.cache_hit_rate:.1f}%)",
        f"misses={econ.cache_misses}",
    )
    econ_table.add_row(
        "Tier Judge Routing",
        f"T1:{econ.tier1_count} | T1.5:{econ.tier1_5_count} | T2:{econ.tier2_count} | T3:{econ.tier3_count}",
        f"escalations={econ.escalations_count}",
    )
    econ_table.add_row(
        "Billing Multiplier",
        f"{econ.rate_multiplier:.2f}x",
        rate_label,
    )
    econ_table.add_row(
        "Actual vs Naive Credits",
        f"{econ.actual_credits:.4f} vs {econ.naive_credits:.4f}",
        "Naive = uncached Tier-3 Peak",
    )
    econ_table.add_row(
        "Total Credits Saved",
        f"[bold green]{econ.saved_credits:.4f} ({econ.savings_pct:.1f}%)[/bold green]",
        "Combined cache + tiering + off-peak savings",
    )
    out.print(econ_table)

    # Zero-truncation full case table
    cases_table = Table(
        title=f"All Evaluation Cases ({len(run.results)} total)",
        show_lines=False,
        expand=True,
    )
    cases_table.add_column("Case ID", style="cyan", no_wrap=True)
    cases_table.add_column("Status", no_wrap=True)
    cases_table.add_column("Score", justify="right", no_wrap=True)
    cases_table.add_column("Tiers", no_wrap=True)
    cases_table.add_column("Spans", justify="right", no_wrap=True)
    cases_table.add_column("Cache", justify="right", no_wrap=True)
    cases_table.add_column("Credits", justify="right", no_wrap=True)
    cases_table.add_column("Time", justify="right", no_wrap=True)

    for res in run.results:
        if res.status == CaseStatus.PASSED:
            status_str = "[bold green]PASS[/bold green]"
        elif res.status == CaseStatus.UNCERTAIN:
            status_str = "[bold yellow]UNCERTAIN[/bold yellow]"
        elif res.status == CaseStatus.FAILED:
            status_str = "[bold red]FAIL[/bold red]"
        else:
            status_str = "[bold magenta]ERROR[/bold magenta]"

        tiers_str = _format_tiers([a.tier_used for a in res.assertions])
        if any(a.escalated for a in res.assertions):
            tiers_str += " [yellow](esc)[/yellow]"

        cases_table.add_row(
            res.case_id,
            status_str,
            f"{res.score:.3f}",
            tiers_str,
            str(len(res.spans)),
            str(res.cache_hits),
            f"{res.actual_credits:.4f}",
            f"{res.duration_ms:.1f}ms",
        )
    out.print(cases_table)

    # Zero-truncation full span trace tree across every case
    traces_table = Table(
        title=f"Full Execution Traces ({len(run.results)} cases — Zero Truncation)",
        show_lines=True,
        expand=True,
    )
    traces_table.add_column("Case ID", style="cyan", width=12, no_wrap=True)
    traces_table.add_column("Span Tree (every span rendered)", overflow="fold")
    for res in run.results:
        traces_table.add_row(res.case_id, "\n".join(_format_span_tree_lines(res.spans)))
    out.print(traces_table)

    # Detailed failure/escalation diagnostics (all failing or escalated cases)
    for res in run.results:
        failed_asserts = [a for a in res.assertions if not a.passed]
        if res.status != CaseStatus.PASSED or failed_asserts or res.error or res.trace_diagnostics:
            diag = Text()
            if res.error:
                diag.append(f"Error: {res.error}\n", style="bold red")
            for td in res.trace_diagnostics:
                diag.append(
                    f"[TRAIL:{td.branch}/{td.category}] ({td.severity}) {td.span_name}: {td.detail}\n",
                    style="yellow",
                )
            for a in res.assertions:
                if a.passed:
                    badge, style = "[PASS]", "green"
                elif a.status == "uncertain":
                    badge, style = "[UNCERTAIN]", "yellow"
                else:
                    badge, style = "[FAIL]", "red"
                esc = f" (escalated: {a.escalation_reason})" if a.escalated else ""
                diag.append(
                    f"{badge} {a.name} [{a.tier_used.value}{esc}] score={a.score:.2f} -> {a.reason}\n",
                    style=style,
                )
            diag.append(f"\nOutput:\n{res.output}", style="white")
            out.print(Panel(diag, title=f"Diagnostics: {res.case_id}", border_style="red"))


def render_diff_report(diff: RunDiff, *, console: Console | None = None) -> None:
    """Render full case-by-case baseline vs candidate diff and side-by-side failure panels."""
    out = console or Console()
    gate_style = "green" if diff.gate_passed else "red"
    gate_label = "GATE PASSED" if diff.gate_passed else "GATE FAILED"

    summary = Text()
    summary.append(f"{gate_label}\n", style=f"bold {gate_style}")
    summary.append(
        f"Baseline:  {diff.baseline_run_id} ({diff.baseline_model}) | "
        f"Pass: {diff.pass_rate_baseline:.1%} | Avg Score: {diff.avg_score_baseline:.3f}\n"
    )
    summary.append(
        f"Candidate: {diff.candidate_run_id} ({diff.candidate_model}) | "
        f"Pass: {diff.pass_rate_candidate:.1%} | Avg Score: {diff.avg_score_candidate:.3f}\n"
    )
    summary.append(
        f"Regressions: {diff.regressions_count} | Improvements: {diff.improvements_count}"
    )
    if diff.paired_stats is not None and diff.paired_stats.n_paired > 0:
        ps = diff.paired_stats
        summary.append(
            f"\nPaired Δ: {ps.mean_diff:+.3f} 95% CI [{ps.ci95_low:+.3f}, {ps.ci95_high:+.3f}] | "
            f"p={ps.p_value_two_sided:.4f} | McNemar p={ps.mcnemar_p_value:.4f}"
        )
        if ps.power_warning:
            summary.append(f"\n[Power Notice] {ps.power_warning}", style="yellow")
    if diff.gate_failures:
        summary.append("\nGate Violations:\n", style="bold red")
        for gf in diff.gate_failures:
            summary.append(f"  - {gf}\n", style="red")
    out.print(Panel(summary, title="Kalpa Regression Diff", border_style=gate_style))

    # Zero-truncation CaseDiff table
    table = Table(title=f"Case-by-Case Diff ({len(diff.case_diffs)} cases)", show_lines=True)
    table.add_column("Case ID", style="cyan", no_wrap=True)
    table.add_column("Diff Status", no_wrap=True)
    table.add_column("Base Score", justify="right", no_wrap=True)
    table.add_column("Cand Score", justify="right", no_wrap=True)
    table.add_column("Delta", justify="right", no_wrap=True)
    table.add_column("Spans (Base -> Cand)", justify="right", no_wrap=True)
    table.add_column("Credits Delta", justify="right", no_wrap=True)

    for cd in diff.case_diffs:
        if cd.status in {CaseDiffStatus.NEW_FAIL, CaseDiffStatus.REGRESSED}:
            st = f"[bold red]{cd.status.value.upper()}[/bold red]"
        elif cd.status in {CaseDiffStatus.NEW_PASS, CaseDiffStatus.IMPROVED}:
            st = f"[bold green]{cd.status.value.upper()}[/bold green]"
        elif cd.status in {CaseDiffStatus.ADDED, CaseDiffStatus.REMOVED}:
            st = f"[yellow]{cd.status.value.upper()}[/yellow]"
        else:
            st = f"[dim]{cd.status.value}[/dim]"

        b_score = f"{cd.baseline_score:.3f}" if cd.baseline_score is not None else "-"
        c_score = f"{cd.candidate_score:.3f}" if cd.candidate_score is not None else "-"
        delta_style = "red" if cd.score_delta < 0 else ("green" if cd.score_delta > 0 else "dim")

        table.add_row(
            cd.case_id,
            st,
            b_score,
            c_score,
            f"[{delta_style}]{cd.score_delta:+.3f}[/{delta_style}]",
            f"{len(cd.baseline_spans)} -> {len(cd.candidate_spans)}",
            f"{cd.credits_delta:+.4f}",
        )
    out.print(table)

    # Side-by-side failure & regression diffs (every regressed or failed case)
    for cd in diff.case_diffs:
        if cd.status in {CaseDiffStatus.NEW_FAIL, CaseDiffStatus.REGRESSED} or (
            cd.candidate_passed is False
        ):
            base_text = (
                f"Score: {cd.baseline_score}\n"
                f"Output:\n{cd.baseline_output}\n\n"
                f"Spans:\n" + "\n".join(_format_span_tree_lines(cd.baseline_spans))
            )
            cand_text = (
                f"Score: {cd.candidate_score}\n"
                f"Output:\n{cd.candidate_output}\n\n"
                f"Spans:\n" + "\n".join(_format_span_tree_lines(cd.candidate_spans))
            )
            cols = Columns(
                [
                    Panel(base_text, title=f"Baseline ({cd.case_id})", border_style="green"),
                    Panel(cand_text, title=f"Candidate ({cd.case_id})", border_style="red"),
                ],
                equal=True,
                expand=True,
            )
            out.print(cols)


def render_credits_report(
    entries: list[CreditLedgerEntry],
    totals: dict[str, float],
    cache_stats: dict[str, Any],
    *,
    console: Console | None = None,
) -> None:
    """Render unit-economics totals, cache efficiency, and credit ledger entries."""
    out = console or Console()

    summary = Table(title="Kalpa Credit & Efficiency Ledger Summary")
    summary.add_column("Metric", style="bold")
    summary.add_column("Value", justify="right")
    summary.add_row("Total Actual Credits", f"{totals['actual_credits']:.4f}")
    summary.add_row("Naive Baseline Credits (Tier-3 Peak)", f"{totals['naive_credits']:.4f}")
    summary.add_row(
        "Cumulative Credits Saved",
        f"[bold green]{totals['saved_credits']:.4f} ({totals['savings_pct']:.1f}%)[/bold green]",
    )
    summary.add_row("SQLite KV Cache Entries", str(cache_stats["entries"]))
    summary.add_row("SQLite KV Cache Hits", str(cache_stats["total_hits"]))
    summary.add_row("Tokens Saved via Cache", str(cache_stats["total_tokens_saved"]))
    out.print(summary)

    ledger = Table(title=f"Ledger Entries ({len(entries)} shown)", show_lines=False, expand=True)
    ledger.add_column("Run ID", style="cyan", no_wrap=True)
    ledger.add_column("Category", no_wrap=True)
    ledger.add_column("Model", min_width=16, ratio=2, overflow="fold")
    ledger.add_column("Rate", justify="right", no_wrap=True)
    ledger.add_column("Actual", justify="right", no_wrap=True)
    ledger.add_column("Naive", justify="right", no_wrap=True)
    ledger.add_column("Saved", justify="right", style="green", no_wrap=True)

    for e in entries:
        rate = "0.5x" if e.is_offpeak else f"{e.rate_multiplier:.1f}x"
        ledger.add_row(
            e.run_id,
            e.category,
            e.model,
            rate,
            f"{e.actual_credits:.4f}",
            f"{e.naive_credits:.4f}",
            f"{e.saved_credits:.4f}",
        )
    out.print(ledger)
