from __future__ import annotations

import json
from typing import Any

from rich.markup import escape
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Static,
    TabbedContent,
    TabPane,
    Tree,
)
from textual.widgets.tree import TreeNode

from kalpa.config import KalpaConfig, load_config
from kalpa.diff.engine import diff_runs
from kalpa.models import (
    AssertionTier,
    CaseResult,
    CaseStatus,
    EvalRun,
    TraceSpan,
)
from kalpa.storage.database import KalpaDatabase


def _short_tiers(case: CaseResult) -> str:
    labels: set[str] = set()
    for a in case.assertions:
        if a.tier_used == AssertionTier.TIER1_DETERMINISTIC:
            labels.add("T1")
        elif a.tier_used == AssertionTier.TIER2_FAST_JUDGE:
            labels.add("T2")
        else:
            labels.add("T3")
    if not labels:
        return "-"
    suffix = " (esc)" if any(a.escalated for a in case.assertions) else ""
    return ",".join(sorted(labels)) + suffix


class KalpaTuiApp(App[None]):
    """Keyboard-driven interactive terminal UI for browsing Kalpa runs, spans, diffs, and credits."""

    TITLE = "Kalpa Telemetry TUI"
    SUB_TITLE = "Local-First LLM & Agent Evaluation Explorer"

    CSS = """
    Screen {
        background: #0b1020;
        color: #e6ecf8;
    }
    #main-tabs {
        height: 1fr;
    }
    #inspector-layout {
        height: 1fr;
    }
    #runs-pane {
        width: 38;
        border: solid #263357;
        padding: 0 1;
        background: #10172b;
    }
    #runs-title, #cases-title, #spans-title, #details-title {
        text-style: bold;
        color: #38bdf8;
        padding: 0 1;
        height: 1;
    }
    #runs-table {
        height: 1fr;
    }
    #work-pane {
        width: 1fr;
        padding: 0 1;
    }
    #run-kpi-bar {
        background: #131a2e;
        border: solid #263357;
        padding: 0 1;
        height: 3;
        margin-bottom: 1;
    }
    #filter-bar {
        height: 3;
        margin-bottom: 1;
        align-vertical: middle;
    }
    #filter-bar Button {
        min-width: 10;
        margin-right: 1;
    }
    #case-search {
        width: 1fr;
    }
    #cases-table {
        height: 12;
        border: solid #263357;
        margin-bottom: 1;
    }
    #inspector-split {
        height: 1fr;
    }
    #span-pane {
        width: 1fr;
        border: solid #263357;
        margin-right: 1;
        background: #0d1324;
    }
    #span-tree {
        height: 1fr;
    }
    #details-pane {
        width: 1fr;
        border: solid #263357;
        background: #0d1324;
    }
    #case-details-scroll {
        height: 1fr;
        padding: 0 1;
    }
    #diff-summary, #credits-summary {
        background: #131a2e;
        border: solid #263357;
        padding: 1;
        height: auto;
        margin-bottom: 1;
    }
    #diff-table, #ledger-table {
        height: 1fr;
        border: solid #263357;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("r", "reload_data", "Reload"),
        Binding("1", "set_filter('all')", "All"),
        Binding("2", "set_filter('passed')", "Passed"),
        Binding("3", "set_filter('failed')", "Failed"),
        Binding("4", "set_filter('escalated')", "Escalated"),
        Binding("5", "set_filter('cached')", "Cached"),
        Binding("6", "set_filter('uncertain')", "Uncertain"),
        Binding("/", "focus_search", "Search"),
        Binding("escape", "unfocus_search", "Cases", show=False),
        Binding("i", "switch_tab('tab-inspector')", "Inspector"),
        Binding("d", "switch_tab('tab-diff')", "Diff"),
        Binding("c", "switch_tab('tab-credits')", "Credits"),
    ]

    def __init__(
        self,
        *,
        db: KalpaDatabase,
        config: KalpaConfig | None = None,
        initial_run_id: str | None = None,
    ) -> None:
        super().__init__()
        self.db = db
        self.config = config or load_config()
        self.initial_run_id = initial_run_id
        self._runs: list[EvalRun] = []
        self._baseline_run_ids: dict[str, str] = {}
        self._selected_run: EvalRun | None = None
        self._visible_cases: list[CaseResult] = []
        self._filter_mode: str = "all"
        self._search_query: str = ""
        self._suppress_run_events: bool = False

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(id="main-tabs"):
            with TabPane("Inspector [i]", id="tab-inspector"):
                with Horizontal(id="inspector-layout"):
                    with Vertical(id="runs-pane"):
                        yield Static("Evaluation Runs", id="runs-title")
                        yield DataTable(id="runs-table", cursor_type="row")
                    with Vertical(id="work-pane"):
                        yield Static("No run loaded.", id="run-kpi-bar")
                        with Horizontal(id="filter-bar"):
                            yield Button("All [1]", id="btn-all", variant="primary")
                            yield Button("Pass [2]", id="btn-passed")
                            yield Button("Fail [3]", id="btn-failed")
                            yield Button("Esc [4]", id="btn-escalated")
                            yield Button("Cache [5]", id="btn-cached")
                            yield Button("Uncert [6]", id="btn-uncertain")
                            yield Input(placeholder="Filter case ID / output (/)", id="case-search")
                        yield Static("Evaluation Cases (Zero Truncation)", id="cases-title")
                        yield DataTable(id="cases-table", cursor_type="row")
                        with Horizontal(id="inspector-split"):
                            with Vertical(id="span-pane"):
                                yield Static("Trace Span Tree", id="spans-title")
                                yield Tree("Spans", id="span-tree")
                            with Vertical(id="details-pane"):
                                yield Static("Assertions & Output", id="details-title")
                                with VerticalScroll(id="case-details-scroll"):
                                    yield Static("Select a case to inspect.", id="case-details")
            with TabPane("Baseline Diff [d]", id="tab-diff"):
                yield Static("Select a run to compare against baseline.", id="diff-summary")
                yield DataTable(id="diff-table", cursor_type="row")
            with TabPane("Credit Ledger [c]", id="tab-credits"):
                yield Static("Credit summary loading...", id="credits-summary")
                yield DataTable(id="ledger-table", cursor_type="row")
        yield Footer()

    def on_mount(self) -> None:
        runs_table = self.query_one("#runs-table", DataTable)
        runs_table.add_columns("Run", "Model", "Pass", "Saved")

        cases_table = self.query_one("#cases-table", DataTable)
        cases_table.add_columns("Case ID", "Status", "Score", "Tiers", "Spans", "Cache", "Credits", "Time")

        diff_table = self.query_one("#diff-table", DataTable)
        diff_table.add_columns("Case ID", "Status", "Base", "Cand", "Delta", "Spans", "Credits")

        ledger_table = self.query_one("#ledger-table", DataTable)
        ledger_table.add_columns("Run ID", "Category", "Model", "Rate", "Actual", "Naive", "Saved")

        self.action_reload_data()

    def action_reload_data(self) -> None:
        """Reload runs, baselines, and credit ledger from local SQLite storage."""
        self._runs = self.db.list_runs(limit=100)
        baselines = self.db.list_baselines()
        self._baseline_run_ids = {b["run_id"]: b["name"] for b in baselines}

        runs_table = self.query_one("#runs-table", DataTable)
        self._suppress_run_events = True
        try:
            runs_table.clear()
            for r in self._runs:
                tag = (
                    f"*{self._baseline_run_ids[r.run_id]}"
                    if r.run_id in self._baseline_run_ids
                    else ""
                )
                short_id = f"{r.run_id.replace('run_', '')[:8]}{tag}"
                short_model = r.model.split("://", 1)[-1][:14]
                runs_table.add_row(
                    short_id,
                    short_model,
                    f"{r.pass_rate:.0%}",
                    f"{r.economy.savings_pct:.0f}%",
                    key=r.run_id,
                )

            self._refresh_credits_tab()

            if not self._runs:
                self._selected_run = None
                self.query_one("#run-kpi-bar", Static).update(
                    "[yellow]No runs found in SQLite DB. Run 'kalpa run examples/support_agent/test_support_agent.py' first.[/yellow]"
                )
                self.query_one("#cases-table", DataTable).clear()
                self.query_one("#span-tree", Tree).clear()
                self.query_one("#case-details", Static).update("No runs available.")
                return

            target_idx = 0
            target_run = self._runs[0]
            if self.initial_run_id:
                for idx, r in enumerate(self._runs):
                    if r.run_id == self.initial_run_id or r.run_id.startswith(self.initial_run_id):
                        target_run = r
                        target_idx = idx
                        break
            runs_table.move_cursor(row=target_idx)
            self._select_run(target_run)
        finally:
            self._suppress_run_events = False

    def _select_run(self, run: EvalRun) -> None:
        self._selected_run = run
        econ = run.economy
        sched = "OFF-PEAK 0.5x" if econ.is_offpeak else "PEAK 1.0x"
        kpi = (
            f"[bold cyan]{run.run_id}[/bold cyan] | [bold]{escape(run.model)}[/bold] | {sched}\n"
            f"Pass: [bold]{run.pass_rate:.1%}[/bold] ({econ.passed_cases}/{econ.total_cases}; "
            f"fail:{econ.failed_cases} unc:{econ.uncertain_cases} err:{econ.error_cases}) | "
            f"Avg: {run.avg_score:.3f} | Cache: {econ.cache_hits} ({econ.cache_hit_rate:.0f}%) | "
            f"Tiers T1:{econ.tier1_count}/T2:{econ.tier2_count}/T3:{econ.tier3_count} (esc:{econ.escalations_count}) | "
            f"Saved: [bold green]{econ.savings_pct:.1f}%[/bold green] | Merkle: {run.merkle_root[:12]}..."
        )
        self.query_one("#run-kpi-bar", Static).update(kpi)
        self._populate_cases_table()
        self._refresh_diff_tab()

    def _populate_cases_table(self) -> None:
        cases_table = self.query_one("#cases-table", DataTable)
        cases_table.clear()
        self._visible_cases = []

        if self._selected_run is None:
            return

        query = self._search_query.strip().lower()
        for res in self._selected_run.results:
            if not self._matches_filter(res, query):
                continue
            self._visible_cases.append(res)
            status_label = res.status.value.upper()
            cases_table.add_row(
                res.case_id,
                status_label,
                f"{res.score:.3f}",
                _short_tiers(res),
                str(len(res.spans)),
                str(res.cache_hits),
                f"{res.actual_credits:.4f}",
                f"{res.duration_ms:.1f}ms",
                key=res.case_id,
            )

        if self._visible_cases:
            self._inspect_case(self._visible_cases[0])
        else:
            self.query_one("#span-tree", Tree).clear()
            self.query_one("#case-details", Static).update("No cases match the current filter.")

    def _matches_filter(self, res: CaseResult, query: str) -> bool:
        if self._filter_mode == "passed" and res.status != CaseStatus.PASSED:
            return False
        if self._filter_mode == "failed" and res.status not in (CaseStatus.FAILED, CaseStatus.ERROR):
            return False
        if self._filter_mode == "uncertain" and res.status != CaseStatus.UNCERTAIN:
            return False
        if self._filter_mode == "escalated" and not any(a.escalated for a in res.assertions):
            return False
        if self._filter_mode == "cached" and res.cache_hits == 0:
            return False
        if query:
            hay = f"{res.case_id} {res.test_name} {res.output}".lower()
            if query not in hay:
                return False
        return True

    def _inspect_case(self, case: CaseResult) -> None:
        tree = self.query_one("#span-tree", Tree)
        tree.clear()
        tree.root.label = f"{case.case_id} ({len(case.spans)} spans)"
        tree.root.expand()

        nodes_by_span: dict[str, TreeNode[Any]] = {}
        by_parent: dict[str | None, list[TraceSpan]] = {}
        span_ids = {s.span_id for s in case.spans}
        for sp in case.spans:
            parent_key = sp.parent_span_id if sp.parent_span_id in span_ids else None
            by_parent.setdefault(parent_key, []).append(sp)

        def _add_children(parent_key: str | None, parent_node: TreeNode[Any]) -> None:
            for sp in by_parent.get(parent_key, []):
                tok = f" | {sp.token_usage.total_tokens} tok" if sp.token_usage else ""
                cache_tag = " [CACHED]" if sp.attributes.get("cache_hit") else ""
                label = f"[{sp.kind.value}] {escape(sp.name)} ({sp.duration_ms:.1f}ms{tok}){cache_tag}"
                node = parent_node.add(label, expand=True)
                nodes_by_span[sp.span_id] = node
                if sp.inputs:
                    in_str = json.dumps(sp.inputs, ensure_ascii=False, default=str)
                    node.add_leaf(f"in: {escape(in_str)}")
                if sp.outputs is not None:
                    out_str = json.dumps(sp.outputs, ensure_ascii=False, default=str)
                    node.add_leaf(f"out: {escape(out_str)}")
                if sp.error:
                    node.add_leaf(f"[red]err: {escape(sp.error)}[/red]")
                _add_children(sp.span_id, node)

        _add_children(None, tree.root)

        lines: list[str] = [
            f"[bold cyan]{escape(case.case_id)}[/bold cyan] ({escape(case.test_name)})",
            f"Status: [bold]{case.status.value.upper()}[/bold] | Score: {case.score:.3f} | Credits: {case.actual_credits:.4f} (naive {case.naive_credits:.4f})",
            "",
            "[bold]Assertions:[/bold]",
        ]
        for a in case.assertions:
            badge = (
                "[green]PASS[/green]"
                if a.passed
                else ("[yellow]UNCERTAIN[/yellow]" if a.status == "uncertain" else "[red]FAIL[/red]")
            )
            esc = f" (escalated: {escape(a.escalation_reason or '')})" if a.escalated else ""
            cache_txt = " [CACHED]" if a.cache_hit else ""
            lines.append(
                f"  {badge} {escape(a.name)} [{a.tier_used.value}{esc}{cache_txt}] "
                f"score={a.score:.2f} — {escape(a.reason)}"
            )
        if case.error:
            lines.extend(["", f"[bold red]Error:[/bold red] {escape(case.error)}"])
        lines.extend(["", "[bold]Agent Output:[/bold]", escape(case.output)])
        self.query_one("#case-details", Static).update("\n".join(lines))

    def _refresh_diff_tab(self) -> None:
        diff_summary = self.query_one("#diff-summary", Static)
        diff_table = self.query_one("#diff-table", DataTable)
        diff_table.clear()

        if self._selected_run is None:
            diff_summary.update("No candidate run selected.")
            return

        baseline = self.db.get_baseline_run(self.config.default_baseline)
        if baseline is None and len(self._runs) > 1:
            for r in self._runs:
                if r.run_id != self._selected_run.run_id:
                    baseline = r
                    break

        if baseline is None:
            diff_summary.update(
                "No baseline run found. Run with '--save-baseline' or 'kalpa baseline set <run_id>'."
            )
            return

        run_diff = diff_runs(baseline, self._selected_run, gate_config=self.config.gate)
        gate_txt = "[bold green]GATE PASSED[/bold green]" if run_diff.gate_passed else "[bold red]GATE FAILED[/bold red]"
        summary_lines = [
            f"{gate_txt} | Baseline: {run_diff.baseline_run_id} ({escape(run_diff.baseline_model)}) -> Candidate: {run_diff.candidate_run_id} ({escape(run_diff.candidate_model)})",
            f"Pass Rate: {run_diff.pass_rate_baseline:.1%} -> {run_diff.pass_rate_candidate:.1%} | Avg Score: {run_diff.avg_score_baseline:.3f} -> {run_diff.avg_score_candidate:.3f} | Regressions: {run_diff.regressions_count} | Improvements: {run_diff.improvements_count}",
        ]
        if run_diff.gate_failures:
            summary_lines.append("Violations: " + " ; ".join(escape(f) for f in run_diff.gate_failures))
        diff_summary.update("\n".join(summary_lines))

        for cd in run_diff.case_diffs:
            b_sc = f"{cd.baseline_score:.3f}" if cd.baseline_score is not None else "-"
            c_sc = f"{cd.candidate_score:.3f}" if cd.candidate_score is not None else "-"
            diff_table.add_row(
                cd.case_id,
                cd.status.value.upper(),
                b_sc,
                c_sc,
                f"{cd.score_delta:+.3f}",
                f"{len(cd.baseline_spans)} -> {len(cd.candidate_spans)}",
                f"{cd.credits_delta:+.4f}",
                key=cd.case_id,
            )

    def _refresh_credits_tab(self) -> None:
        totals = self.db.get_credit_totals()
        cache_stats = self.db.get_cache_stats()
        entries = self.db.get_credit_ledger(limit=200)

        self.query_one("#credits-summary", Static).update(
            f"Actual Credits: [bold]{totals['actual_credits']:.4f}[/bold] | "
            f"Naive Tier-3 Peak: {totals['naive_credits']:.4f} | "
            f"Cumulative Saved: [bold green]{totals['saved_credits']:.4f} ({totals['savings_pct']:.1f}%)[/bold green]\n"
            f"SQLite KV Cache: {cache_stats['entries']} entries · {cache_stats['total_hits']} hits · "
            f"{cache_stats['total_tokens_saved']} tokens saved"
        )

        ledger_table = self.query_one("#ledger-table", DataTable)
        ledger_table.clear()
        for e in entries:
            rate = "0.5x" if e.is_offpeak else f"{e.rate_multiplier:.1f}x"
            ledger_table.add_row(
                e.run_id,
                e.category,
                e.model,
                rate,
                f"{e.actual_credits:.4f}",
                f"{e.naive_credits:.4f}",
                f"{e.saved_credits:.4f}",
            )

    # --- Interactive Actions & Event Handlers ---

    def action_set_filter(self, mode: str) -> None:
        self._filter_mode = mode
        btn_map = {
            "all": "#btn-all",
            "passed": "#btn-passed",
            "failed": "#btn-failed",
            "escalated": "#btn-escalated",
            "cached": "#btn-cached",
            "uncertain": "#btn-uncertain",
        }
        for key, selector in btn_map.items():
            btn = self.query_one(selector, Button)
            btn.variant = "primary" if key == mode else "default"
        self._populate_cases_table()

    def action_focus_search(self) -> None:
        self.query_one("#case-search", Input).focus()

    def action_unfocus_search(self) -> None:
        self.query_one("#cases-table", DataTable).focus()

    def action_switch_tab(self, tab_id: str) -> None:
        tabs = self.query_one("#main-tabs", TabbedContent)
        tabs.active = tab_id

    @on(Button.Pressed, "#btn-all")
    def _on_btn_all(self) -> None:
        self.action_set_filter("all")

    @on(Button.Pressed, "#btn-passed")
    def _on_btn_passed(self) -> None:
        self.action_set_filter("passed")

    @on(Button.Pressed, "#btn-failed")
    def _on_btn_failed(self) -> None:
        self.action_set_filter("failed")

    @on(Button.Pressed, "#btn-escalated")
    def _on_btn_escalated(self) -> None:
        self.action_set_filter("escalated")

    @on(Button.Pressed, "#btn-cached")
    def _on_btn_cached(self) -> None:
        self.action_set_filter("cached")

    @on(Button.Pressed, "#btn-uncertain")
    def _on_btn_uncertain(self) -> None:
        self.action_set_filter("uncertain")

    @on(Input.Changed, "#case-search")
    def _on_search_changed(self, event: Input.Changed) -> None:
        self._search_query = event.value
        self._populate_cases_table()

    @on(DataTable.RowHighlighted, "#runs-table")
    @on(DataTable.RowSelected, "#runs-table")
    def _on_run_row_changed(self, event: DataTable.RowHighlighted | DataTable.RowSelected) -> None:
        if self._suppress_run_events:
            return
        run_id = str(event.row_key.value) if event.row_key.value is not None else ""
        for r in self._runs:
            if r.run_id == run_id:
                if self._selected_run is None or self._selected_run.run_id != r.run_id:
                    self._select_run(r)
                break

    @on(DataTable.RowHighlighted, "#cases-table")
    @on(DataTable.RowSelected, "#cases-table")
    def _on_case_row_changed(self, event: DataTable.RowHighlighted | DataTable.RowSelected) -> None:
        case_id = str(event.row_key.value) if event.row_key.value is not None else ""
        for c in self._visible_cases:
            if c.case_id == case_id:
                self._inspect_case(c)
                break


def launch_tui(
    *,
    db: KalpaDatabase,
    config: KalpaConfig | None = None,
    run_id: str | None = None,
) -> None:
    """Launch the interactive Textual TUI for browsing Kalpa runs and trace spans."""
    app = KalpaTuiApp(db=db, config=config, initial_run_id=run_id)
    app.run()
