from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from kalpa.cli import app
from kalpa.compliance.vault import (
    check_calibration_drift,
    export_compliance_report,
    generate_signing_keypair,
    save_calibration_history,
    sign_attestation,
    verify_attestation_signature,
)
from kalpa.config import KalpaConfig
from kalpa.diff.merkle import create_attestation, verify_attestation
from kalpa.economy.billing import CreditCalculator
from kalpa.economy.cache import ContentAddressableCache
from kalpa.economy.grounding import (
    GroundingScore,
    clear_grounding_backends,
    register_grounding_backend,
)
from kalpa.economy.router import AssertionSpec, JudgeRouter
from kalpa.models import AssertionTier, CalibrationCertificate, CaseResult, CaseStatus, EvalRun

cli_runner = CliRunner()


class _FakeMiniCheckBackend:
    def score_entailment(self, claim: str, context: str) -> GroundingScore:
        if "uncertainty_trigger" in claim:
            return GroundingScore(
                score=0.55,
                confidence=0.60,
                backend="fake_minicheck",
                model_name="fake-minicheck",
                reason="Uncertain claim",
            )
        return GroundingScore(
            score=0.95,
            confidence=0.96,
            backend="fake_minicheck",
            model_name="fake-minicheck",
            reason="Grounded locally",
        )


async def test_tier1_5_local_grounding_routing_and_escalation() -> None:
    clear_grounding_backends()
    register_grounding_backend("fake_mc", _FakeMiniCheckBackend())
    try:
        cfg = KalpaConfig()
        cfg.economy.grounding_backend = "fake_mc"
        cache = ContentAddressableCache(enabled=False)
        billing = CreditCalculator(cfg.economy)
        router = JudgeRouter(config=cfg, cache=cache, billing=billing)

        # 1. Decisive local grounding stays at Tier 1.5 with $0 API cost
        spec_ok = AssertionSpec(
            name="grd_ok",
            kind="groundedness",
            target_text="Acme Cloud SLA is 99.95%.",
            context="Acme Cloud provides 99.95% SLA.",
            threshold=0.70,
        )
        out_ok, entries_ok = await router.evaluate(
            spec_ok, run_id="r1", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
        )
        assert out_ok.passed is True
        assert out_ok.tier_used == AssertionTier.TIER1_5_LOCAL_GROUNDING
        assert out_ok.credits_used == 0.0
        assert entries_ok[0].category == "tier1_5_grounding"

        # 2. Uncertain local grounding escalates cleanly to Tier 2 Fast Judge
        spec_unc = AssertionSpec(
            name="grd_esc",
            kind="groundedness",
            target_text="uncertainty_trigger SLA claim.",
            context="Acme Cloud provides 99.95% SLA.",
            threshold=0.70,
        )
        out_unc, _ = await router.evaluate(
            spec_unc, run_id="r1", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0
        )
        assert out_unc.tier_used == AssertionTier.TIER2_FAST_JUDGE
        assert out_unc.escalated is True
        assert out_unc.escalation_reason is not None and "Tier-1.5" in out_unc.escalation_reason
    finally:
        clear_grounding_backends()


def test_compliance_vault_signing_drift_and_cli_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli_runner.invoke(app, ["init"]).exit_code == 0

    # 1. Unit signing & tamper detection via HMAC-SHA256
    key_path, pub_path = generate_signing_keypair(tmp_path / ".kalpa" / "keys", algorithm="hmac-sha256")
    assert key_path.exists() and pub_path is None

    run = EvalRun(
        run_id="run_vault_01",
        model="mock://support-agent-v1",
        judge_fast_model="mock://judge-fast",
        judge_heavy_model="mock://judge-heavy",
        suite_path="suite.py",
        results=[CaseResult(case_id="c1", test_name="t1", status=CaseStatus.PASSED, score=0.95)],
    )
    att = create_attestation(run)
    key_bytes = hashlib.sha256(b"test-org-secret").digest()
    signed = sign_attestation(att, key_bytes=key_bytes, algorithm="hmac-sha256", key_id="org-k1")
    assert signed.signature is not None

    ok_sig, msg_sig = verify_attestation_signature(signed, key_bytes=key_bytes)
    assert ok_sig, msg_sig

    # Tampered manifest invalidates both Merkle manifest hash and HMAC signature
    tampered = signed.model_copy(update={"manifest_sha256": "0" * 64})
    ok_tamp, _ = verify_attestation_signature(tampered, key_bytes=key_bytes)
    assert not ok_tamp

    # 2. Drift monitoring across calibration history
    vault_dir = tmp_path / ".kalpa" / "vault"
    base_cert = CalibrationCertificate(
        judge_model="mock://judge-fast", sensitivity=0.92, specificity=0.88, calibration_n=100
    )
    save_calibration_history(vault_dir, base_cert)
    curr_cert = CalibrationCertificate(
        judge_model="mock://judge-fast", sensitivity=0.82, specificity=0.87, calibration_n=100
    )
    save_calibration_history(vault_dir, curr_cert)
    alert = check_calibration_drift(vault_dir, curr_cert, max_sens_drop=0.05, max_spec_drop=0.05)
    assert alert.drifted is True
    assert alert.sensitivity_delta == -0.1

    # 3. Export compliance HTML dossier
    report_html = export_compliance_report(
        run=run, attestation=signed, sig_verified=True, sig_message="Valid HMAC"
    )
    assert "Kalpa Cryptographic AI Compliance Audit Dossier" in report_html
    assert "c1" in report_html

    # 4. Full CLI E2E: compliance keygen -> run --grounding-backend mock -> attest --sign -> verify --verify-sig -> export -> drift
    suite_file = tmp_path / "test_rag_grd.py"
    suite_file.write_text(
        """
from kalpa import EvalContext, eval_test

@eval_test(name="grd_e2e")
async def test_g(ctx: EvalContext) -> None:
    ctx.set_output("Acme Cloud provides a 99.95% monthly uptime SLA [KB-101].")
    ctx.expect().to_be_grounded_in("Acme Cloud provides a 99.95% monthly uptime SLA [KB-101].")
""",
        encoding="utf-8",
    )
    kg_res = cli_runner.invoke(app, ["compliance", "keygen"])
    assert kg_res.exit_code == 0, kg_res.output

    run_res = cli_runner.invoke(
        app,
        ["run", str(suite_file), "--grounding-backend", "mock", "--json-out", "grd.json"],
    )
    assert run_res.exit_code == 0, run_res.output
    grd_data = json.loads((tmp_path / "grd.json").read_text(encoding="utf-8"))
    assert grd_data["economy"]["tier1_5_count"] == 1

    att_res = cli_runner.invoke(app, ["attest", "--sign", "--out", "signed-att.json"])
    assert att_res.exit_code == 0, att_res.output

    ver_res = cli_runner.invoke(app, ["attest", "--verify", "signed-att.json", "--verify-sig"])
    assert ver_res.exit_code == 0, ver_res.output

    exp_res = cli_runner.invoke(
        app,
        ["compliance", "export", "--attestation", "signed-att.json", "--out", "audit.html"],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert (tmp_path / "audit.html").exists()

    # Drift command fails cleanly (exit code 1) when historical drift threshold is exceeded
    drift_res = cli_runner.invoke(app, ["compliance", "drift"])
    assert drift_res.exit_code == 1
    assert "DRIFT ALERT" in drift_res.output
    assert verify_attestation(signed, run=run)[0]


def test_load_config_reads_dotenv_without_overriding_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_config reads .env automatically while letting explicit env vars win."""
    from kalpa.config import load_config

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("KALPA_MODEL", raising=False)
    monkeypatch.setenv("KALPA_JUDGE_FAST_MODEL", "openrouter://explicit/judge-override")

    (tmp_path / ".env").write_text(
        (
            "# comment line\n"
            'OPENROUTER_API_KEY="or-test-key-123"\n'
            "export KALPA_MODEL=openrouter://nvidia/nemotron-3.5-lightning:free # inline comment\n"
            "KALPA_JUDGE_FAST_MODEL=openrouter://should-not-override\n"
            "EMPTY_PLACEHOLDER=\n"
        ),
        encoding="utf-8",
    )

    cfg = load_config(project_root=tmp_path)
    assert os.environ["OPENROUTER_API_KEY"] == "or-test-key-123"
    assert cfg.providers.default_model == "openrouter://nvidia/nemotron-3.5-lightning:free"
    assert cfg.providers.judge_fast_model == "openrouter://explicit/judge-override"
    assert "EMPTY_PLACEHOLDER" not in os.environ


def test_ed25519_auto_key_discovery_cli_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ed25519 keys generated by `compliance keygen --alg ed25519` auto-resolve during attest/verify/export."""
    import importlib.util

    if importlib.util.find_spec("cryptography") is None:
        pytest.skip("cryptography optional extra not installed")

    cli_runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    assert cli_runner.invoke(app, ["init"]).exit_code == 0
    suite_file = tmp_path / "test_ed.py"
    suite_file.write_text(
        """
from kalpa import EvalContext, eval_test

@eval_test(name="ed_case")
async def test_e(ctx: EvalContext) -> None:
    ctx.set_output("OK")
    ctx.expect().to_contain("OK")
""",
        encoding="utf-8",
    )
    assert cli_runner.invoke(app, ["compliance", "keygen", "--alg", "ed25519"]).exit_code == 0
    assert cli_runner.invoke(app, ["run", str(suite_file)]).exit_code == 0

    att_res = cli_runner.invoke(app, ["attest", "--sign", "--alg", "ed25519", "--out", "att.json"])
    assert att_res.exit_code == 0, att_res.output
    ver_res = cli_runner.invoke(app, ["attest", "--verify", "att.json", "--verify-sig"])
    assert ver_res.exit_code == 0, ver_res.output
    assert "Valid Ed25519 signature" in ver_res.output

    exp_res = cli_runner.invoke(
        app, ["compliance", "export", "--attestation", "att.json", "--out", "ed-audit.html"]
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "Valid Ed25519 signature" in (tmp_path / "ed-audit.html").read_text(encoding="utf-8")
