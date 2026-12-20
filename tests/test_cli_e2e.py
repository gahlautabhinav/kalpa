from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from kalpa.cli import app

runner = CliRunner()

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_DIR = REPO_ROOT / "examples" / "support_agent"


def test_full_offline_cli_e2e_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Copy example support_agent into isolated temp workspace
    work_example = tmp_path / "examples" / "support_agent"
    shutil.copytree(EXAMPLE_DIR, work_example)
    monkeypatch.chdir(tmp_path)

    # 1. kalpa init
    res_init = runner.invoke(app, ["init"])
    assert res_init.exit_code == 0, res_init.output
    assert (tmp_path / ".kalpa" / "state.db").exists()
    assert (tmp_path / "kalpa.toml").exists()

    # 2. kalpa run baseline (v1) -> all 12 cases pass
    res_v1 = runner.invoke(
        app,
        [
            "run",
            str(work_example / "test_support_agent.py"),
            "--model",
            "mock://support-agent-v1",
            "--save-baseline",
            "--strict",
            "--json-out",
            "v1.json",
        ],
    )
    assert res_v1.exit_code == 0, res_v1.output
    v1_data = json.loads((tmp_path / "v1.json").read_text(encoding="utf-8"))
    assert len(v1_data["results"]) == 12
    assert v1_data["economy"]["passed_cases"] == 12
    assert v1_data["economy"]["escalations_count"] >= 1

    # 3. kalpa run candidate (v2-regressed) with off-peak 0.5x + HTML dashboard
    res_v2 = runner.invoke(
        app,
        [
            "run",
            str(work_example / "test_support_agent.py"),
            "--model",
            "mock://support-agent-v2-regressed",
            "--offpeak",
            "--html",
            "dashboard.html",
            "--json-out",
            "v2.json",
        ],
    )
    assert res_v2.exit_code == 0, res_v2.output
    v2_data = json.loads((tmp_path / "v2.json").read_text(encoding="utf-8"))
    assert v2_data["economy"]["passed_cases"] == 9
    assert v2_data["economy"]["failed_cases"] == 3
    assert v2_data["economy"]["cache_hits"] >= 18
    assert v2_data["economy"]["is_offpeak"] is True

    # Verify zero truncation in HTML dashboard: all 12 case IDs & span names present
    html_text = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    for idx in range(1, 13):
        assert f"ORD-{1000 + idx}" in html_text
    assert "lookup_order" in html_text
    assert "check_refund_policy" in html_text
    assert "generate_refund_response" in html_text

    # 4. kalpa diff --ci -> must fail with exit_code == 1 due to regressions
    res_diff = runner.invoke(
        app,
        ["diff", "--ci", "--markdown", "pr.md", "--html", "diff.html"],
    )
    assert res_diff.exit_code == 1, res_diff.output
    pr_md = (tmp_path / "pr.md").read_text(encoding="utf-8")
    assert "FAILED" in pr_md
    for idx in range(1, 13):
        assert f"ORD-{1000 + idx}" in pr_md

    # 5. kalpa credits
    res_credits = runner.invoke(app, ["credits"])
    assert res_credits.exit_code == 0, res_credits.output
    assert "Cumulative Credits Saved" in res_credits.output

    # 6. kalpa attest & --verify
    res_att = runner.invoke(app, ["attest", "--out", "attestation.json"])
    assert res_att.exit_code == 0, res_att.output
    res_ver = runner.invoke(app, ["attest", "--verify", "attestation.json"])
    assert res_ver.exit_code == 0, res_ver.output
    assert "ATTESTATION VERIFIED" in res_ver.output

    # 7. kalpa report
    res_rep = runner.invoke(app, ["report", "--diff-baseline", "main", "--out", "rep.html"])
    assert res_rep.exit_code == 0, res_rep.output
    assert (tmp_path / "rep.html").exists()
