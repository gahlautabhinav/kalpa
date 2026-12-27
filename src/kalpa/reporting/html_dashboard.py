from __future__ import annotations

import html
import json

from kalpa.models import AssertionTier, CaseStatus, EvalRun, RunDiff, TraceSpan


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _build_span_depth_map(spans: list[TraceSpan]) -> list[tuple[TraceSpan, int]]:
    by_parent: dict[str | None, list[TraceSpan]] = {}
    ids = {s.span_id for s in spans}
    for s in spans:
        parent = s.parent_span_id if s.parent_span_id in ids else None
        by_parent.setdefault(parent, []).append(s)

    ordered: list[tuple[TraceSpan, int]] = []

    def _walk(parent_id: str | None, depth: int) -> None:
        for sp in by_parent.get(parent_id, []):
            ordered.append((sp, depth))
            _walk(sp.span_id, depth + 1)

    _walk(None, 0)
    return ordered


def generate_html_dashboard(run: EvalRun, diff: RunDiff | None = None) -> str:
    """Generate a single-file, zero-truncation interactive HTML telemetry dashboard."""
    econ = run.economy
    total_asserts = max(1, econ.tier1_count + econ.tier1_5_count + econ.tier2_count + econ.tier3_count)
    t1_pct = round((econ.tier1_count + econ.tier1_5_count) / total_asserts * 100.0, 1)
    t2_pct = round(econ.tier2_count / total_asserts * 100.0, 1)
    t3_pct = round(econ.tier3_count / total_asserts * 100.0, 1)

    case_cards_html: list[str] = []
    for res in run.results:
        tiers = sorted({a.tier_used.value for a in res.assertions})
        has_escalation = any(a.escalated for a in res.assertions)
        status_cls = f"status-{res.status.value}"
        badge_label = res.status.value.upper()

        # Render EVERY single trace span (zero truncation)
        span_rows: list[str] = []
        max_span_ms = max((s.duration_ms for s in res.spans), default=1.0) or 1.0
        for sp, depth in _build_span_depth_map(res.spans):
            width_pct = max(4.0, min(100.0, (sp.duration_ms / max_span_ms) * 100.0))
            tok_info = (
                f"{sp.token_usage.total_tokens} tok" if sp.token_usage else "-"
            )
            cache_pill = (
                '<span class="pill pill-cache">CACHED</span>'
                if sp.attributes.get("cache_hit")
                else ""
            )
            err_pill = (
                f'<span class="pill pill-fail">{_esc(sp.error)}</span>'
                if sp.error
                else ""
            )
            span_rows.append(
                f"""
                <div class="span-row" style="padding-left: {12 + depth * 22}px">
                  <div class="span-meta">
                    <span class="span-kind kind-{_esc(sp.kind.value)}">{_esc(sp.kind.value)}</span>
                    <span class="span-name">{_esc(sp.name)}</span>
                    {cache_pill}{err_pill}
                  </div>
                  <div class="span-bar-wrap">
                    <div class="span-bar" style="width: {width_pct:.1f}%"></div>
                  </div>
                  <div class="span-stats">{sp.duration_ms:.2f} ms · {tok_info}</div>
                  <details class="span-io">
                    <summary>Inputs / Outputs</summary>
                    <pre>Inputs: {_esc(json.dumps(sp.inputs, indent=2, default=str))}
Outputs: {_esc(json.dumps(sp.outputs, indent=2, default=str))}</pre>
                  </details>
                </div>
                """
            )

        assertion_rows: list[str] = []
        for a in res.assertions:
            tier_short = (
                "T1 Deterministic"
                if a.tier_used == AssertionTier.TIER1_DETERMINISTIC
                else (
                    "T1.5 Local Grounding"
                    if a.tier_used == AssertionTier.TIER1_5_LOCAL_GROUNDING
                    else ("T2 Fast Judge" if a.tier_used == AssertionTier.TIER2_FAST_JUDGE else "T3 Heavy Judge")
                )
            )
            a_cls = "pill-pass" if a.passed else ("pill-esc" if a.status == "uncertain" else "pill-fail")
            a_lbl = "PASS" if a.passed else ("UNCERTAIN" if a.status == "uncertain" else "FAIL")
            esc_html = (
                f'<span class="pill pill-esc">ESCALATED: {_esc(a.escalation_reason)}</span>'
                if a.escalated
                else ""
            )
            cache_html = (
                '<span class="pill pill-cache">CACHE HIT</span>' if a.cache_hit else ""
            )
            assertion_rows.append(
                f"""
                <tr>
                  <td><strong>{_esc(a.name)}</strong></td>
                  <td><span class="pill {a_cls}">{a_lbl}</span></td>
                  <td>{a.score:.3f}</td>
                  <td><span class="pill pill-tier">{_esc(tier_short)}</span> {esc_html} {cache_html}</td>
                  <td>{a.credits_used:.4f} <span class="muted">(naive {a.naive_credits:.4f})</span></td>
                  <td>{_esc(a.reason)}</td>
                </tr>
                """
            )

        tier_attr = " ".join(tiers)
        trail_pills = " ".join(
            f"<span class='pill pill-esc'>TRAIL: {_esc(td.category)}</span>"
            for td in res.trace_diagnostics[:4]
        )
        trail_banner = (
            "<div class='section-label'>TRAIL Span Diagnostics</div><ul>"
            + "".join(
                f"<li><code>{_esc(td.category)}</code> ({_esc(td.severity)}) on <strong>{_esc(td.span_name)}</strong>: {_esc(td.detail)}</li>"
                for td in res.trace_diagnostics
            )
            + "</ul>"
            if res.trace_diagnostics
            else ""
        )
        case_cards_html.append(
            f"""
            <article class="case-card {status_cls}"
                     data-status="{_esc(res.status.value)}"
                     data-tiers="{_esc(tier_attr)}"
                     data-cache="{1 if res.cache_hits > 0 else 0}"
                     data-escalated="{1 if has_escalation else 0}"
                     data-search="{_esc((res.case_id + ' ' + res.test_name + ' ' + res.output).lower())}">
              <div class="case-header" onclick="toggleCase(this)">
                <div class="case-title">
                  <span class="pill {"pill-pass" if res.status == CaseStatus.PASSED else ("pill-esc" if res.status == CaseStatus.UNCERTAIN else "pill-fail")}">{badge_label}</span>
                  <strong>{_esc(res.case_id)}</strong>
                  <span class="muted">{_esc(res.test_name)}</span>
                  {"<span class='pill pill-esc'>ESCALATED</span>" if has_escalation else ""}
                  {f"<span class='pill pill-cache'>{res.cache_hits} CACHE</span>" if res.cache_hits else ""}
                  {trail_pills}
                </div>
                <div class="case-metrics">
                  <span>Score: <strong>{res.score:.3f}</strong></span>
                  {f"<span>pass^{res.trials_total}: <strong>{res.pass_hat_k:.0%}</strong></span>" if res.trials_total > 1 and res.pass_hat_k is not None else ""}
                  <span>Spans: <strong>{len(res.spans)}</strong></span>
                  <span>Credits: <strong>{res.actual_credits:.4f}</strong></span>
                  <span>{res.duration_ms:.1f} ms</span>
                </div>
              </div>
              <div class="case-body">
                {trail_banner}
                <div class="section-label">Agent Output</div>
                <pre class="output-box">{_esc(res.output or (res.error or ""))}</pre>

                <div class="section-label">Assertions ({len(res.assertions)})</div>
                <table class="mini-table">
                  <thead>
                    <tr>
                      <th>Assertion</th><th>Result</th><th>Score</th><th>Tier &amp; Escalation</th><th>Credits</th><th>Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {''.join(assertion_rows)}
                  </tbody>
                </table>

                <div class="section-label">Trace Span Waterfall ({len(res.spans)} spans)</div>
                <div class="span-list">
                  {''.join(span_rows) if span_rows else '<div class="muted">No spans recorded.</div>'}
                </div>
              </div>
            </article>
            """
        )

    diff_section_html = ""
    if diff is not None:
        diff_rows: list[str] = []
        for cd in diff.case_diffs:
            diff_rows.append(
                f"""
                <tr>
                  <td><code>{_esc(cd.case_id)}</code></td>
                  <td><span class="pill">{_esc(cd.status.value.upper())}</span></td>
                  <td>{f"{cd.baseline_score:.3f}" if cd.baseline_score is not None else "-"}</td>
                  <td>{f"{cd.candidate_score:.3f}" if cd.candidate_score is not None else "-"}</td>
                  <td>{cd.score_delta:+.3f}</td>
                  <td>{len(cd.baseline_spans)} -> {len(cd.candidate_spans)}</td>
                  <td>{cd.credits_delta:+.4f}</td>
                </tr>
                """
            )
        paired_html = ""
        if diff.paired_stats is not None and diff.paired_stats.n_paired > 0:
            ps = diff.paired_stats
            paired_html = (
                f"<p class='muted'>Paired Δ: <strong>{ps.mean_diff:+.3f}</strong> · "
                f"95% CI [{ps.ci95_low:+.3f}, {ps.ci95_high:+.3f}] · "
                f"p={ps.p_value_two_sided:.4f} · McNemar p={ps.mcnemar_p_value:.4f}"
                + (f" · ⚠️ {_esc(ps.power_warning)}" if ps.power_warning else "")
                + "</p>"
            )
        diff_section_html = f"""
        <section class="panel">
          <h2>Baseline vs Candidate Regression Diff ({_esc(diff.baseline_run_id)} -> {_esc(diff.candidate_run_id)})</h2>
          <p>Gate Verdict: <strong class="{"ok-text" if diff.gate_passed else "bad-text"}">{"PASSED" if diff.gate_passed else "FAILED"}</strong> ·
          Regressions: <strong>{diff.regressions_count}</strong> · Improvements: <strong>{diff.improvements_count}</strong></p>
          {paired_html}
          <table class="mini-table">
            <thead>
              <tr><th>Case ID</th><th>Status</th><th>Base Score</th><th>Cand Score</th><th>Delta</th><th>Spans</th><th>Credits Delta</th></tr>
            </thead>
            <tbody>{''.join(diff_rows)}</tbody>
          </table>
        </section>
        """

    schedule_label = "OFF-PEAK (0.5x)" if econ.is_offpeak else "PEAK (1.0x)"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Kalpa Telemetry Dashboard — {_esc(run.run_id)}</title>
  <style>
    :root {{
      --bg: #0b1020;
      --surface: #131a2e;
      --surface-2: #19233d;
      --border: #263357;
      --text: #e6ecf8;
      --muted: #93a4c8;
      --accent: #38bdf8;
      --green: #22c55e;
      --red: #ef4444;
      --amber: #f59e0b;
      --purple: #a78bfa;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      line-height: 1.5;
    }}
    .container {{ max-width: 1320px; margin: 0 auto; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      margin-bottom: 20px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{ margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; }}
    .meta-strip {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; }}
    .merkle-badge {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.78rem;
      color: var(--accent);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-val {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; }}
    .kpi-sub {{ color: var(--muted); font-size: 0.8rem; margin-top: 2px; }}
    .ok-text {{ color: var(--green); }}
    .bad-text {{ color: var(--red); }}
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 20px;
    }}
    .tier-bar {{
      display: flex;
      height: 16px;
      border-radius: 8px;
      overflow: hidden;
      background: var(--surface-2);
      margin: 10px 0;
    }}
    .t1 {{ background: var(--green); }}
    .t2 {{ background: var(--accent); }}
    .t3 {{ background: var(--purple); }}
    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin-bottom: 16px;
    }}
    .filter-btn {{
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 12px;
      cursor: pointer;
      font-size: 0.85rem;
    }}
    .filter-btn.active {{ background: var(--accent); color: #06101f; font-weight: 600; border-color: var(--accent); }}
    .search-box {{
      margin-left: auto;
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 12px;
      min-width: 240px;
    }}
    .case-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      margin-bottom: 12px;
      overflow: hidden;
    }}
    .case-card.status-failed, .case-card.status-error {{ border-left: 4px solid var(--red); }}
    .case-card.status-passed {{ border-left: 4px solid var(--green); }}
    .case-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      padding: 12px 16px;
      cursor: pointer;
      background: var(--surface-2);
    }}
    .case-title, .case-metrics {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 0.9rem; }}
    .case-body {{ padding: 14px 16px; }}
    .section-label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 12px 0 6px; }}
    .output-box {{
      background: #080c18;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px 12px;
      white-space: pre-wrap;
      font-size: 0.86rem;
      margin: 0;
    }}
    .mini-table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    .mini-table th, .mini-table td {{ border-bottom: 1px solid var(--border); padding: 8px; text-align: left; vertical-align: top; }}
    .mini-table th {{ color: var(--muted); font-weight: 600; }}
    .pill {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 600;
      background: var(--surface-2);
      border: 1px solid var(--border);
    }}
    .pill-pass {{ background: rgba(34,197,94,0.16); color: #86efac; border-color: rgba(34,197,94,0.4); }}
    .pill-fail {{ background: rgba(239,68,68,0.16); color: #fca5a5; border-color: rgba(239,68,68,0.4); }}
    .pill-esc {{ background: rgba(245,158,11,0.18); color: #fcd34d; border-color: rgba(245,158,11,0.4); }}
    .pill-cache {{ background: rgba(56,189,248,0.15); color: #7dd3fc; border-color: rgba(56,189,248,0.4); }}
    .pill-tier {{ background: rgba(167,139,250,0.16); color: #ddd6fe; border-color: rgba(167,139,250,0.35); }}
    .span-list {{ display: flex; flex-direction: column; gap: 6px; }}
    .span-row {{
      background: #0d1324;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 12px;
      display: grid;
      grid-template-columns: 1.5fr 1fr auto;
      gap: 10px;
      align-items: center;
    }}
    .span-kind {{ font-size: 0.72rem; text-transform: uppercase; font-weight: 700; color: var(--accent); margin-right: 6px; }}
    .span-bar-wrap {{ background: var(--surface-2); height: 8px; border-radius: 4px; overflow: hidden; }}
    .span-bar {{ height: 100%; background: linear-gradient(90deg, var(--accent), var(--purple)); }}
    .span-stats {{ font-size: 0.78rem; color: var(--muted); white-space: nowrap; }}
    .span-io {{ grid-column: 1 / -1; font-size: 0.78rem; color: var(--muted); }}
    .span-io pre {{ background: #080c18; padding: 8px; border-radius: 6px; overflow-x: auto; color: var(--text); }}
    .muted {{ color: var(--muted); }}
    .collapsed .case-body {{ display: none; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Kalpa Evaluation Telemetry</h1>
        <div class="meta-strip">
          Run: <strong>{_esc(run.run_id)}</strong> ·
          Model: <strong>{_esc(run.model)}</strong> ·
          Git: <code>{_esc(run.git_branch)}@{_esc(run.git_commit)}</code> ·
          Schedule: <strong>{_esc(schedule_label)}</strong>
        </div>
      </div>
      <div class="merkle-badge">Merkle Root: {_esc(run.merkle_root)}</div>
    </header>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Pass Rate</div>
        <div class="kpi-val {"ok-text" if run.pass_rate >= 0.8 else "bad-text"}">{run.pass_rate:.1%}</div>
        <div class="kpi-sub">{econ.passed_cases} passed / {econ.failed_cases} failed / {econ.uncertain_cases} uncertain / {econ.error_cases} errors{f" · Adj {run.stats.adjusted_pass_rate:.1%} [{run.stats.adjusted_ci95_low:.0%}-{run.stats.adjusted_ci95_high:.0%}]" if (run.stats and run.stats.adjusted_pass_rate is not None) else ""}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Average Score</div>
        <div class="kpi-val">{run.avg_score:.3f}</div>
        <div class="kpi-sub">{f"95% CI [{run.stats.ci95_low:.3f}, {run.stats.ci95_high:.3f}]" if run.stats else f"{econ.total_cases} total cases (zero truncation)"}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Cost Savings</div>
        <div class="kpi-val ok-text">{econ.savings_pct:.1f}%</div>
        <div class="kpi-sub">{econ.actual_credits:.4f} actual vs {econ.naive_credits:.4f} naive credits</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">SHA-256 Cache Hit Rate</div>
        <div class="kpi-val">{econ.cache_hit_rate:.1f}%</div>
        <div class="kpi-sub">{econ.cache_hits} hits / {econ.cache_misses} misses</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Tier Escalations</div>
        <div class="kpi-val">{econ.escalations_count}</div>
        <div class="kpi-sub">T1: {econ.tier1_count} · T1.5: {econ.tier1_5_count} · T2: {econ.tier2_count} · T3: {econ.tier3_count}{f" · {econ.adaptive_trials_saved} SPRT saved" if econ.adaptive_trials_saved else ""}</div>
      </div>
    </section>

    <section class="panel">
      <div class="kpi-label">3-Tier Judge Escalation Distribution</div>
      <div class="tier-bar">
        <div class="t1" style="width: {t1_pct}%" title="Tier 1 Deterministic: {t1_pct}%"></div>
        <div class="t2" style="width: {t2_pct}%" title="Tier 2 Fast Judge: {t2_pct}%"></div>
        <div class="t3" style="width: {t3_pct}%" title="Tier 3 Heavy Judge: {t3_pct}%"></div>
      </div>
      <div class="muted" style="font-size: 0.82rem;">
        Tier 1 Deterministic: {econ.tier1_count} ({t1_pct}%) ·
        Tier 2 Fast Judge: {econ.tier2_count} ({t2_pct}%) ·
        Tier 3 Heavy Judge: {econ.tier3_count} ({t3_pct}%) ·
        Rate Multiplier: {econ.rate_multiplier:.2f}x
      </div>
    </section>

    {diff_section_html}

    <div class="toolbar">
      <button class="filter-btn active" onclick="setFilter('all', this)">All ({len(run.results)})</button>
      <button class="filter-btn" onclick="setFilter('passed', this)">Passed ({econ.passed_cases})</button>
      <button class="filter-btn" onclick="setFilter('failed', this)">Failed ({econ.failed_cases + econ.error_cases})</button>
      <button class="filter-btn" onclick="setFilter('uncertain', this)">Uncertain ({econ.uncertain_cases})</button>
      <button class="filter-btn" onclick="setFilter('escalated', this)">Escalated</button>
      <button class="filter-btn" onclick="setFilter('cache', this)">Cache Hit</button>
      <button class="filter-btn" onclick="setFilter('tier3', this)">Tier 3</button>
      <input class="search-box" type="search" placeholder="Filter by case ID, output, test..." oninput="setSearch(this.value)" />
    </div>

    <section id="cases-container">
      {''.join(case_cards_html)}
    </section>
  </div>

  <script>
    let currentFilter = 'all';
    let currentSearch = '';

    function toggleCase(headerEl) {{
      headerEl.parentElement.classList.toggle('collapsed');
    }}

    function setFilter(filter, btn) {{
      currentFilter = filter;
      document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      applyFilters();
    }}

    function setSearch(val) {{
      currentSearch = (val || '').toLowerCase();
      applyFilters();
    }}

    function applyFilters() {{
      document.querySelectorAll('.case-card').forEach(card => {{
        const st = card.dataset.status;
        const tiers = card.dataset.tiers || '';
        const cached = card.dataset.cache === '1';
        const esc = card.dataset.escalated === '1';
        const hay = card.dataset.search || '';

        let matchFilter = true;
        if (currentFilter === 'passed') matchFilter = st === 'passed';
        else if (currentFilter === 'failed') matchFilter = st === 'failed' || st === 'error';
        else if (currentFilter === 'uncertain') matchFilter = st === 'uncertain';
        else if (currentFilter === 'escalated') matchFilter = esc;
        else if (currentFilter === 'cache') matchFilter = cached;
        else if (currentFilter === 'tier3') matchFilter = tiers.includes('tier3_heavy_judge');

        const matchSearch = !currentSearch || hay.includes(currentSearch);
        card.style.display = (matchFilter && matchSearch) ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""
