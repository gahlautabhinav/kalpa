from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from kalpa.compliance.vault import (
    check_calibration_drift,
    export_compliance_report,
    generate_signing_keypair,
    load_calibration_history,
    resolve_signing_key_bytes,
    save_calibration_history,
    sign_attestation,
    verify_attestation_signature,
)
from kalpa.config import DEFAULT_TOML_TEMPLATE, KalpaConfig, load_config
from kalpa.core.runner import EvalRunner
from kalpa.diff.bisect import bisect_runs_case
from kalpa.diff.engine import diff_runs
from kalpa.diff.merkle import create_attestation, verify_attestation
from kalpa.economy.billing import CreditCalculator
from kalpa.economy.cache import ContentAddressableCache
from kalpa.economy.calibration import CalibrationSample, calibrate_selective_threshold
from kalpa.economy.router import AssertionSpec, JudgeRouter
from kalpa.models import CaseStatus, EvalRun, RunAttestation
from kalpa.reporting.html_dashboard import generate_html_dashboard
from kalpa.reporting.pr_comment import generate_pr_markdown
from kalpa.reporting.terminal import (
    render_credits_report,
    render_diff_report,
    render_run_report,
)
from kalpa.reporting.tui import launch_tui
from kalpa.storage.database import KalpaDatabase

app = typer.Typer(
    name="kalpa",
    help="Deterministic evaluation & regression gates for non-deterministic AI.",
    no_args_is_help=True,
)
baseline_app = typer.Typer(help="Manage named baseline runs in local SQLite storage.")
compliance_app = typer.Typer(
    help="Enterprise compliance vault: keygen, signed attestations, calibration drift, audit export."
)
app.add_typer(baseline_app, name="baseline")
app.add_typer(compliance_app, name="compliance")

console = Console()


def _resolve_db(config: KalpaConfig | None = None) -> tuple[KalpaConfig, KalpaDatabase]:
    cfg = config or load_config()
    return cfg, KalpaDatabase(cfg.db_path)


def _resolve_run(db: KalpaDatabase, ref: str | None, *, default_baseline: str = "main") -> EvalRun:
    if ref is None:
        run = db.get_latest_run()
        if run is None:
            raise typer.BadParameter("No evaluation runs found. Run 'kalpa run' first.")
        return run
    baseline_run = db.get_baseline_run(ref)
    if baseline_run is not None:
        return baseline_run
    run = db.get_run(ref)
    if run is None:
        raise typer.BadParameter(f"Run or baseline '{ref}' not found.")
    return run


@app.command()
def init(
    force: Annotated[bool, typer.Option("--force", help="Overwrite existing kalpa.toml.")] = False,
    with_config: Annotated[
        bool, typer.Option("--with-config/--no-config", help="Write starter kalpa.toml.")
    ] = True,
) -> None:
    """Initialize local .kalpa/ SQLite WAL workspace and optional kalpa.toml."""
    cwd = Path.cwd()
    kalpa_dir = cwd / ".kalpa"
    kalpa_dir.mkdir(parents=True, exist_ok=True)
    db_path = kalpa_dir / "state.db"
    db = KalpaDatabase(db_path)
    pragmas = db.get_pragmas()

    toml_path = cwd / "kalpa.toml"
    wrote_toml = False
    if with_config and (not toml_path.exists() or force):
        toml_path.write_text(DEFAULT_TOML_TEMPLATE, encoding="utf-8")
        wrote_toml = True

    console.print(
        Panel(
            f"Workspace initialized at [cyan]{kalpa_dir}[/cyan]\n"
            f"SQLite DB: [cyan]{db_path}[/cyan] (journal_mode={pragmas['journal_mode']})\n"
            f"Config: {'wrote kalpa.toml' if wrote_toml else 'kept existing / skipped'}",
            title="Kalpa Initialized",
            border_style="green",
        )
    )


@app.command()
def run(
    target: Annotated[
        Path,
        typer.Argument(help="Test file or directory containing @eval_test suites."),
    ] = Path("."),
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Override candidate model URI.")
    ] = None,
    judge_fast: Annotated[
        str | None, typer.Option("--judge-fast", help="Override Tier 2 fast judge model.")
    ] = None,
    judge_heavy: Annotated[
        str | None, typer.Option("--judge-heavy", help="Override Tier 3 heavy judge model.")
    ] = None,
    offpeak: Annotated[
        bool | None,
        typer.Option("--offpeak/--peak", help="Force off-peak (0.5x) or peak (1.0x) rate."),
    ] = None,
    cache: Annotated[
        bool,
        typer.Option("--cache/--no-cache", help="Enable or bypass SHA-256 content cache."),
    ] = True,
    grounding_backend: Annotated[
        str | None,
        typer.Option("--grounding-backend", help="Tier-1.5 local grounding backend: auto|transformers|mock|off."),
    ] = None,
    concurrency: Annotated[
        int | None, typer.Option("--concurrency", "-c", help="Max concurrent eval cases.")
    ] = None,
    tag: Annotated[
        list[str] | None, typer.Option("--tag", "-t", help="Filter cases by tag.")
    ] = None,
    trials: Annotated[
        int, typer.Option("--trials", "-k", help="Run k i.i.d. trials per case to measure pass^k.")
    ] = 1,
    adaptive: Annotated[
        bool,
        typer.Option(
            "--adaptive/--no-adaptive",
            help="Use anytime-valid early stopping across trials to save 50-75% multi-trial rollouts.",
        ),
    ] = False,
    target_reliability: Annotated[
        float | None,
        typer.Option("--target-reliability", help="Target reliability threshold for adaptive sequential stopping."),
    ] = None,
    temp: Annotated[
        float | None, typer.Option("--temp", help="Override case LLM sampling temperature.")
    ] = None,
    save_baseline: Annotated[
        bool, typer.Option("--save-baseline", help="Bind this run as a named baseline.")
    ] = False,
    baseline_name: Annotated[
        str, typer.Option("--baseline-name", help="Baseline name when --save-baseline is set.")
    ] = "main",
    html: Annotated[
        Path | None, typer.Option("--html", help="Write self-contained HTML dashboard.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write full EvalRun JSON file.")
    ] = None,
    strict: Annotated[
        bool, typer.Option("--strict", help="Exit with code 1 if any test case fails or errors.")
    ] = False,
) -> None:
    """Discover and execute @eval_test suites with tracing, caching, and 3-tier judging."""
    cfg, db = _resolve_db()
    if grounding_backend is not None:
        cfg.economy.grounding_backend = grounding_backend
    runner = EvalRunner(config=cfg, db=db)

    try:
        eval_run = asyncio.run(
            runner.run(
                target,
                model_override=model,
                judge_fast_override=judge_fast,
                judge_heavy_override=judge_heavy,
                is_offpeak=offpeak,
                cache_enabled=cache,
                concurrency=concurrency,
                tags=tag,
                trials=trials,
                adaptive_trials=adaptive,
                target_reliability=target_reliability,
                case_temperature=temp,
            )
        )
    except Exception as exc:
        console.print(f"[bold red]Error running evaluations:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    render_run_report(eval_run, console=console)

    if save_baseline:
        db.set_baseline(baseline_name, eval_run.run_id)
        console.print(
            f"[green]Saved baseline '[bold]{baseline_name}[/bold]' -> {eval_run.run_id}[/green]"
        )

    if html is not None:
        html.write_text(generate_html_dashboard(eval_run), encoding="utf-8")
        console.print(f"[cyan]HTML dashboard written to {html}[/cyan]")

    if json_out is not None:
        json_out.write_text(eval_run.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[cyan]Run JSON written to {json_out}[/cyan]")

    if strict and any(r.status != CaseStatus.PASSED for r in eval_run.results):
        raise typer.Exit(code=1)


@baseline_app.command("set")
def baseline_set(
    run_id: Annotated[str, typer.Argument(help="Run ID (or unique prefix) to set as baseline.")],
    name: Annotated[str, typer.Option("--name", "-n", help="Baseline name.")] = "main",
) -> None:
    """Bind a named baseline to an existing run ID."""
    _cfg, db = _resolve_db()
    run_obj = db.get_run(run_id)
    if run_obj is None:
        console.print(f"[red]Run '{run_id}' not found.[/red]")
        raise typer.Exit(code=1)
    db.set_baseline(name, run_obj.run_id)
    console.print(f"[green]Baseline '{name}' bound to {run_obj.run_id} ({run_obj.model}).[/green]")


@baseline_app.command("show")
def baseline_show(
    name: Annotated[str, typer.Option("--name", "-n", help="Baseline name.")] = "main",
) -> None:
    """Show the run currently bound to a named baseline."""
    _cfg, db = _resolve_db()
    run_obj = db.get_baseline_run(name)
    if run_obj is None:
        console.print(f"[yellow]No baseline named '{name}' is set.[/yellow]")
        raise typer.Exit(code=1)
    console.print(
        f"Baseline [bold]{name}[/bold]: {run_obj.run_id} | model={run_obj.model} | "
        f"pass_rate={run_obj.pass_rate:.1%} | merkle={run_obj.merkle_root[:16]}..."
    )


@baseline_app.command("list")
def baseline_list() -> None:
    """List all named baselines."""
    _cfg, db = _resolve_db()
    rows = db.list_baselines()
    if not rows:
        console.print("[yellow]No baselines configured yet.[/yellow]")
        return
    table = Table(title="Configured Baselines")
    table.add_column("Name", style="cyan")
    table.add_column("Run ID")
    table.add_column("Model")
    table.add_column("Branch")
    table.add_column("Updated At", style="dim")
    for row in rows:
        table.add_row(
            row["name"], row["run_id"], row["model"], row["git_branch"], row["updated_at"]
        )
    console.print(table)


@app.command()
def diff(
    baseline_ref: Annotated[
        str | None,
        typer.Argument(help="Baseline name or run ID (defaults to configured baseline 'main')."),
    ] = None,
    candidate_ref: Annotated[
        str | None,
        typer.Argument(help="Candidate run ID (defaults to latest run)."),
    ] = None,
    ci: Annotated[
        bool, typer.Option("--ci", help="Exit with code 1 if the CI quality gate fails.")
    ] = False,
    stat_gate: Annotated[
        bool,
        typer.Option(
            "--stat-gate",
            help="Require statistical significance (Miller p < 0.05) before failing on score drop.",
        ),
    ] = False,
    markdown: Annotated[
        Path | None, typer.Option("--markdown", help="Write GitHub PR Markdown report to path.")
    ] = None,
    html: Annotated[
        Path | None, typer.Option("--html", help="Write interactive HTML diff dashboard to path.")
    ] = None,
) -> None:
    """Compare baseline vs. candidate runs case-by-case and enforce CI regression gates."""
    cfg, db = _resolve_db()
    base_key = baseline_ref or cfg.default_baseline
    base_run = db.get_baseline_run(base_key) or db.get_run(base_key)
    if base_run is None:
        console.print(
            f"[red]Baseline '{base_key}' not found. Run with --save-baseline first.[/red]"
        )
        raise typer.Exit(code=1)

    cand_run = _resolve_run(db, candidate_ref)
    if stat_gate:
        cfg.gate.require_statistical_significance = True
    run_diff = diff_runs(base_run, cand_run, gate_config=cfg.gate)
    render_diff_report(run_diff, console=console)

    if markdown is not None:
        md_content = generate_pr_markdown(run_diff, candidate_run=cand_run)
        markdown.write_text(md_content, encoding="utf-8")
        console.print(f"[cyan]PR Markdown report written to {markdown}[/cyan]")

    if html is not None:
        html.write_text(generate_html_dashboard(cand_run, diff=run_diff), encoding="utf-8")
        console.print(f"[cyan]HTML diff dashboard written to {html}[/cyan]")

    if ci and not run_diff.gate_passed:
        raise typer.Exit(code=1)


@app.command()
def credits(
    run_id: Annotated[
        str | None, typer.Option("--run-id", help="Filter ledger entries by run ID.")
    ] = None,
    limit: Annotated[
        int, typer.Option("--limit", "-n", help="Maximum ledger entries to display.")
    ] = 100,
) -> None:
    """Display Peak vs. Off-Peak credit usage, cache hits, and unit-economics savings."""
    _cfg, db = _resolve_db()
    resolved_id: str | None = None
    if run_id is not None:
        run_obj = db.get_run(run_id)
        resolved_id = run_obj.run_id if run_obj else run_id
    entries = db.get_credit_ledger(run_id=resolved_id, limit=limit)
    totals = db.get_credit_totals(run_id=resolved_id)
    cache_stats = db.get_cache_stats()
    render_credits_report(entries, totals, cache_stats, console=console)


@app.command()
def attest(
    run_id: Annotated[
        str | None, typer.Argument(help="Run ID to attest (defaults to latest run).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write RunAttestation JSON file.")
    ] = None,
    verify: Annotated[
        Path | None, typer.Option("--verify", "-v", help="Verify an existing RunAttestation JSON.")
    ] = None,
    sign: Annotated[
        bool, typer.Option("--sign", help="Attach HMAC-SHA256 or Ed25519 signature envelope.")
    ] = False,
    alg: Annotated[
        str, typer.Option("--alg", help="Signing algorithm when --sign is set (hmac-sha256|ed25519).")
    ] = "hmac-sha256",
    key_file: Annotated[
        Path | None, typer.Option("--key-file", "-k", help="Signing private key / public verify key file.")
    ] = None,
    verify_sig: Annotated[
        bool, typer.Option("--verify-sig", help="Also cryptographically verify signature on --verify.")
    ] = False,
) -> None:
    """Generate, sign, or cryptographically verify a SHA-256 Merkle run attestation."""
    cfg, db = _resolve_db()
    vault_keys_dir = cfg.db_path.parent / "keys"

    if verify is not None:
        if not verify.exists():
            console.print(f"[red]Attestation file not found: {verify}[/red]")
            raise typer.Exit(code=1)
        attestation = RunAttestation.model_validate_json(verify.read_text(encoding="utf-8"))
        stored_run = db.get_run(attestation.run_id)
        ok, errors = verify_attestation(attestation, run=stored_run)
        sig_msg = "unsigned"
        if verify_sig or attestation.signature is not None and key_file is not None:
            try:
                k_bytes = resolve_signing_key_bytes(
                    key_file,
                    default_dir=vault_keys_dir,
                    algorithm=attestation.signature.algorithm if attestation.signature else None,
                    public=True,
                )
                s_ok, sig_msg = verify_attestation_signature(attestation, key_bytes=k_bytes)
                if not s_ok:
                    ok = False
                    errors.append(sig_msg)
            except Exception as exc:
                ok = False
                errors.append(f"Signature check error: {exc}")

        if ok:
            console.print(
                Panel(
                    f"[bold green]ATTESTATION VERIFIED[/bold green]\n"
                    f"Run ID: {attestation.run_id}\n"
                    f"Merkle Root: {attestation.merkle_root}\n"
                    f"Leaves Verified: {attestation.leaf_count} (all inclusion proofs valid)\n"
                    f"Run DB Cross-Check: {'matched stored run' if stored_run else 'standalone proof verified'}\n"
                    f"Signature: {sig_msg}",
                    title="Merkle Verification",
                    border_style="green",
                )
            )
            return
        console.print(
            Panel(
                "[bold red]ATTESTATION VERIFICATION FAILED[/bold red]\n"
                + "\n".join(f"- {err}" for err in errors),
                title="Merkle Verification Failed",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    target_run = _resolve_run(db, run_id)
    attestation = create_attestation(target_run)
    if sign:
        k_bytes = resolve_signing_key_bytes(
            key_file, default_dir=vault_keys_dir, algorithm=alg, public=False
        )
        attestation = sign_attestation(
            attestation,
            key_bytes=k_bytes,
            algorithm=alg,
            key_id=cfg.compliance.key_id,
        )
    att_id = f"att_{uuid.uuid4().hex[:12]}"
    db.save_attestation(att_id, attestation)

    out_path = out or Path("kalpa-attestation.json")
    out_path.write_text(attestation.model_dump_json(indent=2), encoding="utf-8")

    sig_line = (
        f"Signature: {attestation.signature.algorithm} ({attestation.signature.key_id})\n"
        if attestation.signature
        else "Signature: unsigned (pass --sign to authenticate)\n"
    )
    console.print(
        Panel(
            f"[bold green]Merkle Attestation Generated[/bold green]\n"
            f"Run ID: {attestation.run_id}\n"
            f"Merkle Root: {attestation.merkle_root}\n"
            f"Manifest SHA-256: {attestation.manifest_sha256}\n"
            + sig_line
            + f"Leaves & Proofs: {attestation.leaf_count}\n"
            f"Saved To: {out_path}",
            title="Kalpa Attestation",
            border_style="cyan",
        )
    )


@app.command()
def report(
    run_id: Annotated[
        str | None, typer.Argument(help="Run ID to render (defaults to latest run).")
    ] = None,
    diff_baseline: Annotated[
        str | None,
        typer.Option("--diff-baseline", help="Optional baseline name/run ID to embed diff."),
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Output HTML file path.")
    ] = Path("kalpa-dashboard.html"),
) -> None:
    """Generate a single-file interactive HTML telemetry dashboard for any run."""
    _cfg, db = _resolve_db()
    target_run = _resolve_run(db, run_id)
    run_diff = None
    if diff_baseline is not None:
        base_run = _resolve_run(db, diff_baseline)
        run_diff = diff_runs(base_run, target_run)
    html_str = generate_html_dashboard(target_run, diff=run_diff)
    out.write_text(html_str, encoding="utf-8")
    console.print(f"[green]Interactive HTML dashboard written to {out}[/green]")


@app.command()
def tui(
    run_id: Annotated[
        str | None, typer.Argument(help="Optional run ID to preselect in the TUI.")
    ] = None,
) -> None:
    """Launch an interactive keyboard-driven TUI to browse runs, spans, diffs, and credits."""
    cfg, db = _resolve_db()
    launch_tui(db=db, config=cfg, run_id=run_id)


@app.command()
def calibrate(
    dataset: Annotated[
        Path,
        typer.Option("--dataset", "-d", help="JSONL file with {input, output, rubric, gold_pass}."),
    ],
    alpha: Annotated[
        float, typer.Option("--alpha", help="Target disagreement risk tolerance alpha (1-alpha min agreement).")
    ] = 0.15,
    delta: Annotated[
        float, typer.Option("--delta", help="Confidence failure bound delta (1-delta guarantee).")
    ] = 0.05,
    judge_model: Annotated[
        str | None, typer.Option("--judge-model", help="Judge model to calibrate (defaults to judge_fast_model).")
    ] = None,
    save: Annotated[
        bool, typer.Option("--save/--no-save", help="Persist certificate to .kalpa/calibration.json.")
    ] = True,
) -> None:
    """Calibrate Trust-or-Escalate (arXiv:2407.18370) selective threshold on gold labels."""
    import json

    if not dataset.exists():
        console.print(f"[red]Calibration dataset not found: {dataset}[/red]")
        raise typer.Exit(code=1)

    cfg, db = _resolve_db()
    target_judge = judge_model or cfg.providers.judge_fast_model
    cache = ContentAddressableCache(db, enabled=cfg.economy.cache_enabled)
    billing = CreditCalculator(cfg.economy)
    router = JudgeRouter(config=cfg, cache=cache, billing=billing)

    rows = [
        json.loads(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    async def _score_all() -> list[CalibrationSample]:
        samples: list[CalibrationSample] = []
        for idx, row in enumerate(rows):
            rubric = str(row.get("rubric") or row.get("expected") or "Evaluate correctness and policy compliance.")
            out_txt = str(row.get("output") or "")
            ctx_txt = str(row.get("context") or "")
            gold_pass = bool(row.get("gold_pass", True))
            threshold = float(row.get("threshold", 0.70))
            spec = AssertionSpec(
                name=f"cal_{idx}",
                kind=str(row.get("kind", "semantic_rubric")),
                target_text=out_txt,
                expected=rubric,
                context=ctx_txt,
                threshold=threshold,
                case_input=row.get("input"),
            )
            sc, conf, *_rest = await router._invoke_judge_model(
                judge_model=target_judge, spec=spec, case_output=out_txt, run_id="calibrate"
            )
            pred_pass = sc >= threshold
            # Confidence margin: use judge confidence weighted by score certainty
            cert_conf = round(max(conf, min(1.0, 0.5 + abs(sc - threshold))), 4)
            samples.append(
                CalibrationSample(
                    confidence=cert_conf,
                    agreed=(pred_pass == gold_pass),
                    gold_pass=gold_pass,
                    pred_pass=pred_pass,
                )
            )
        return samples

    samples = asyncio.run(_score_all())
    cert = calibrate_selective_threshold(
        samples, alpha=alpha, delta=delta, judge_model=target_judge
    )
    if save:
        cal_path = cfg.db_path.parent / "calibration.json"
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        cal_path.write_text(cert.model_dump_json(indent=2), encoding="utf-8")
        save_calibration_history(cfg.db_path.parent / "vault", cert)

    console.print(
        Panel(
            f"[bold green]Calibration Certificate Computed[/bold green]\n"
            f"Judge: {cert.judge_model} | N={cert.calibration_n} | Covered={cert.covered_n} ({cert.empirical_coverage:.1%})\n"
            f"Threshold λ*: [bold cyan]{cert.threshold_lambda:.2f}[/bold cyan] | "
            f"Guarantee: P(agree ≥ {1.0 - cert.alpha:.0%}) ≥ {1.0 - cert.delta:.0%}\n"
            f"Empirical Risk: {cert.empirical_risk:.3f} | Exact Binomial UCB R+: {cert.upper_risk_bound:.4f}\n"
            f"Rogan-Gladen Sens={cert.sensitivity:.3f} · Spec={cert.specificity:.3f} · Judge SE={cert.judge_se:.4f}",
            title="Kalpa Trust-or-Escalate Calibration",
            border_style="cyan",
        )
    )


@app.command()
def bisect(
    case_id: Annotated[str, typer.Argument(help="Regressed or failed case ID to pinpoint.")],
    baseline_ref: Annotated[
        str | None, typer.Option("--baseline", "-b", help="Baseline name or run ID.")
    ] = None,
    candidate_ref: Annotated[
        str | None, typer.Option("--candidate", "-c", help="Candidate run ID (defaults to latest run).")
    ] = None,
    target: Annotated[
        Path | None, typer.Option("--target", "-t", help="Optional @eval_test file override for counterfactual replay.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write SpanBisectResult JSON file.")
    ] = None,
) -> None:
    """Counterfactually bisect baseline vs candidate trace spans to isolate causal regression step."""
    cfg, db = _resolve_db()
    base_key = baseline_ref or cfg.default_baseline
    base_run = db.get_baseline_run(base_key) or db.get_run(base_key)
    if base_run is None:
        console.print(f"[red]Baseline '{base_key}' not found.[/red]")
        raise typer.Exit(code=1)

    cand_run = _resolve_run(db, candidate_ref)
    result = asyncio.run(
        bisect_runs_case(
            baseline_run=base_run,
            candidate_run=cand_run,
            case_id=case_id,
            target_path=target,
            config=cfg,
            db=db,
        )
    )
    if json_out is not None:
        json_out.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    mode = "[bold green]CAUSALLY VERIFIED[/bold green]" if result.causally_verified else "[yellow]STRUCTURAL DIFF[/yellow]"
    console.print(
        Panel(
            f"Status: {mode} | Case: [cyan]{result.case_id}[/cyan] | Replay Probes: {result.replay_calls}\n"
            f"Culprit Span: [bold red]#{result.culprit_span_index} {result.culprit_span_name}[/bold red] "
            f"(kind={result.culprit_kind})\n"
            f"Summary: {result.divergence_summary}\n\n"
            f"[green]Baseline Span Output:[/green] {result.baseline_span_output}\n"
            f"[red]Candidate Span Output:[/red] {result.candidate_span_output}",
            title="Kalpa Counterfactual Span Bisection",
            border_style="cyan",
        )
    )


@compliance_app.command("keygen")
def compliance_keygen(
    alg: Annotated[
        str, typer.Option("--alg", help="Key algorithm: hmac-sha256 or ed25519.")
    ] = "hmac-sha256",
    key_id: Annotated[str, typer.Option("--key-id", help="Key identifier string.")] = "kalpa-org-default",
    out_dir: Annotated[
        Path | None, typer.Option("--out-dir", help="Output key directory (defaults to .kalpa/keys).")
    ] = None,
) -> None:
    """Generate cryptographic signing keys for enterprise attestation signing."""
    cfg, _db = _resolve_db()
    target_dir = out_dir or (cfg.db_path.parent / "keys")
    priv_path, pub_path = generate_signing_keypair(target_dir, algorithm=alg, key_id=key_id)
    msg = f"Algorithm: {alg}\nPrivate / Secret Key: [cyan]{priv_path}[/cyan]"
    if pub_path is not None:
        msg += f"\nPublic Verify Key: [green]{pub_path}[/green]"
    console.print(Panel(msg, title="Kalpa Signing Key Generated", border_style="green"))


@compliance_app.command("drift")
def compliance_drift(
    judge_model: Annotated[
        str | None, typer.Option("--judge-model", help="Optional judge model filter.")
    ] = None,
) -> None:
    """Check org calibration vault history for judge Sensitivity/Specificity drift."""
    cfg, _db = _resolve_db()
    vault_dir = cfg.db_path.parent / "vault"
    history = load_calibration_history(vault_dir, judge_model=judge_model)
    if not history:
        console.print("[yellow]No calibration records found in vault. Run 'kalpa calibrate' first.[/yellow]")
        raise typer.Exit(code=1)
    latest = history[-1]
    alert = check_calibration_drift(
        vault_dir,
        latest,
        max_sens_drop=cfg.compliance.max_sensitivity_drop,
        max_spec_drop=cfg.compliance.max_specificity_drop,
    )
    style = "red" if alert.drifted else "green"
    console.print(
        Panel(
            f"Judge: [cyan]{alert.judge_model}[/cyan] (records={len(history)})\n"
            f"Baseline Sens/Spec: {alert.baseline_sensitivity:.3f} / {alert.baseline_specificity:.3f}\n"
            f"Current  Sens/Spec: {alert.current_sensitivity:.3f} / {alert.current_specificity:.3f}\n"
            f"Status: [bold {style}]{alert.reason}[/bold {style}]",
            title="Kalpa Judge Calibration Drift Monitor",
            border_style=style,
        )
    )
    if alert.drifted:
        raise typer.Exit(code=1)


@compliance_app.command("export")
def compliance_export(
    run_id: Annotated[str | None, typer.Argument(help="Run ID to export (defaults to latest run).")] = None,
    attestation_file: Annotated[
        Path | None, typer.Option("--attestation", "-a", help="Optional existing signed RunAttestation JSON.")
    ] = None,
    key_file: Annotated[
        Path | None, typer.Option("--key-file", "-k", help="Optional verification key for signature check.")
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Output compliance HTML dossier path.")
    ] = Path("kalpa-compliance-audit.html"),
) -> None:
    """Export zero-truncation HTML audit dossiers (evidence packages to support internal review or third-party audits; does not establish or certify EU AI Act or SOC2 compliance)."""
    cfg, db = _resolve_db()
    target_run = _resolve_run(db, run_id)
    if attestation_file is not None and attestation_file.exists():
        att = RunAttestation.model_validate_json(attestation_file.read_text(encoding="utf-8"))
    else:
        att = create_attestation(target_run)

    sig_verified: bool | None = None
    sig_msg = "Unsigned attestation"
    if att.signature is not None:
        try:
            k_bytes = resolve_signing_key_bytes(
                key_file,
                default_dir=cfg.db_path.parent / "keys",
                algorithm=att.signature.algorithm,
                public=True,
            )
            sig_verified, sig_msg = verify_attestation_signature(att, key_bytes=k_bytes)
        except Exception as exc:
            sig_verified = False
            sig_msg = f"Signed ({att.signature.algorithm}), key unavailable: {exc}"

    html_doc = export_compliance_report(
        run=target_run,
        attestation=att,
        sig_verified=sig_verified,
        sig_message=sig_msg,
    )
    out.write_text(html_doc, encoding="utf-8")
    console.print(f"[green]Compliance audit dossier written to {out}[/green]")
