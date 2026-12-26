from __future__ import annotations

import base64
import hashlib
import hmac
import html
import importlib.util
import json
import os
import secrets
from pathlib import Path
from typing import Literal

from kalpa.diff.merkle import verify_attestation
from kalpa.models import (
    CalibrationCertificate,
    DriftAlert,
    EvalRun,
    RunAttestation,
    SignatureEnvelope,
)


def _has_cryptography() -> bool:
    return importlib.util.find_spec("cryptography") is not None


def generate_signing_keypair(
    out_dir: Path,
    *,
    algorithm: str = "hmac-sha256",
    key_id: str = "kalpa-org-default",
) -> tuple[Path, Path | None]:
    """Generate a symmetric HMAC key or asymmetric Ed25519 PEM keypair for attestation signing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if algorithm == "hmac-sha256":
        key_path = out_dir / f"{key_id}.hmac.key"
        key_bytes = secrets.token_bytes(32)
        key_path.write_text(base64.b64encode(key_bytes).decode("ascii"), encoding="utf-8")
        return key_path, None

    if algorithm == "ed25519":
        if not _has_cryptography():
            raise RuntimeError(
                "Ed25519 signing requires optional dependency 'cryptography'. "
                "Install with: pip install kalpa-eval[compliance]"
            )
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )

        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        priv_path = out_dir / f"{key_id}.ed25519.pem"
        pub_path = out_dir / f"{key_id}.ed25519.pub.pem"
        priv_path.write_bytes(
            priv.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        pub_path.write_bytes(
            pub.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )
        return priv_path, pub_path

    raise ValueError(f"Unsupported signing algorithm '{algorithm}'. Choose hmac-sha256 or ed25519.")


def resolve_signing_key_bytes(
    key_file: Path | None = None,
    *,
    default_dir: Path | None = None,
    algorithm: str | None = None,
    public: bool = False,
) -> bytes:
    """Resolve raw signing/verification key bytes from file, env KALPA_SIGNING_KEY, or default vault key."""
    if key_file is not None:
        raw_txt = key_file.read_text(encoding="utf-8").strip()
        if raw_txt.startswith("-----BEGIN"):
            return raw_txt.encode("utf-8")
        return base64.b64decode(raw_txt)

    if env_key := os.getenv("KALPA_SIGNING_KEY"):
        return hashlib.sha256(env_key.encode("utf-8")).digest()

    if default_dir is not None:
        alg_norm = algorithm.lower() if algorithm else None
        if alg_norm in {None, "hmac-sha256"}:
            for candidate in sorted(default_dir.glob("*.hmac.key")):
                return base64.b64decode(candidate.read_text(encoding="utf-8").strip())
        if alg_norm in {None, "ed25519"}:
            pattern = "*.ed25519.pub.pem" if public else "*.ed25519.pem"
            for candidate in sorted(default_dir.glob(pattern)):
                return candidate.read_text(encoding="utf-8").strip().encode("utf-8")

    raise RuntimeError(
        "No signing key found. Run 'kalpa compliance keygen' or pass --key-file / set KALPA_SIGNING_KEY."
    )


def sign_attestation(
    attestation: RunAttestation,
    *,
    key_bytes: bytes,
    algorithm: str = "hmac-sha256",
    key_id: str = "kalpa-org-default",
    subject: str = "kalpa-ci",
) -> RunAttestation:
    """Attach a cryptographic SignatureEnvelope over attestation.manifest_sha256."""
    payload = attestation.manifest_sha256.encode("utf-8")
    if algorithm == "hmac-sha256":
        alg_lit: Literal["hmac-sha256", "ed25519"] = "hmac-sha256"
        sig = hmac.new(key_bytes, payload, hashlib.sha256).digest()
        sig_b64 = base64.b64encode(sig).decode("ascii")
    elif algorithm == "ed25519":
        alg_lit = "ed25519"
        if not _has_cryptography():
            raise RuntimeError(
                "Ed25519 signing requires 'cryptography' (pip install kalpa-eval[compliance])."
            )
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )

        priv = serialization.load_pem_private_key(key_bytes, password=None)
        if not isinstance(priv, Ed25519PrivateKey):
            raise TypeError("Expected Ed25519 private key PEM.")
        sig_b64 = base64.b64encode(priv.sign(payload)).decode("ascii")
    else:
        raise ValueError(f"Unsupported signing algorithm '{algorithm}'.")

    return attestation.model_copy(
        update={
            "signature": SignatureEnvelope(
                algorithm=alg_lit,
                key_id=key_id,
                signature_b64=sig_b64,
                signed_payload_sha256=attestation.manifest_sha256,
                signer_subject=subject,
            )
        }
    )


def verify_attestation_signature(
    attestation: RunAttestation,
    *,
    key_bytes: bytes,
) -> tuple[bool, str]:
    """Verify cryptographic SignatureEnvelope over attestation.manifest_sha256."""
    if attestation.signature is None:
        return False, "Attestation has no cryptographic signature."
    sig_env = attestation.signature
    if sig_env.signed_payload_sha256 != attestation.manifest_sha256:
        return False, "Signed payload SHA-256 does not match attestation manifest_sha256."

    payload = attestation.manifest_sha256.encode("utf-8")
    sig_raw = base64.b64decode(sig_env.signature_b64)

    if sig_env.algorithm == "hmac-sha256":
        expected = hmac.new(key_bytes, payload, hashlib.sha256).digest()
        if hmac.compare_digest(expected, sig_raw):
            return True, f"Valid HMAC-SHA256 signature (key_id={sig_env.key_id})"
        return False, "HMAC-SHA256 signature verification failed."

    if sig_env.algorithm == "ed25519":
        if not _has_cryptography():
            return False, "Ed25519 verification requires 'cryptography' (pip install kalpa-eval[compliance])."
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PublicKey,
        )

        pub = serialization.load_pem_public_key(key_bytes)
        if not isinstance(pub, Ed25519PublicKey):
            return False, "Expected Ed25519 public key PEM."
        try:
            pub.verify(sig_raw, payload)
            return True, f"Valid Ed25519 signature (key_id={sig_env.key_id})"
        except Exception as exc:
            return False, f"Ed25519 verification failed: {exc}"

    return False, f"Unsupported signature algorithm: {sig_env.algorithm}"


def save_calibration_history(vault_dir: Path, cert: CalibrationCertificate) -> Path:
    """Append a CalibrationCertificate to the org vault calibration registry JSONL."""
    vault_dir.mkdir(parents=True, exist_ok=True)
    hist_path = vault_dir / "calibration_history.jsonl"
    with hist_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(cert.model_dump(mode="json"), separators=(",", ":")) + "\n")
    return hist_path


def load_calibration_history(
    vault_dir: Path, *, judge_model: str | None = None
) -> list[CalibrationCertificate]:
    """Load recorded calibration certificates from vault history."""
    hist_path = vault_dir / "calibration_history.jsonl"
    if not hist_path.exists():
        return []
    certs: list[CalibrationCertificate] = []
    for line in hist_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cert = CalibrationCertificate.model_validate_json(line)
        if judge_model is None or cert.judge_model == judge_model:
            certs.append(cert)
    return certs


def check_calibration_drift(
    vault_dir: Path,
    current: CalibrationCertificate,
    *,
    max_sens_drop: float = 0.05,
    max_spec_drop: float = 0.05,
) -> DriftAlert:
    """Compare current calibration Sensitivity/Specificity against earliest baseline in vault."""
    history = load_calibration_history(vault_dir, judge_model=current.judge_model)
    baseline = history[0] if history else current
    sens_delta = round(current.sensitivity - baseline.sensitivity, 4)
    spec_delta = round(current.specificity - baseline.specificity, 4)
    drifted = (-sens_delta > max_sens_drop) or (-spec_delta > max_spec_drop)
    if drifted:
        reason = (
            f"DRIFT ALERT for {current.judge_model}: "
            f"Sens delta {sens_delta:+.3f} (limit -{max_sens_drop:.3f}), "
            f"Spec delta {spec_delta:+.3f} (limit -{max_spec_drop:.3f})."
        )
    else:
        reason = f"Judge calibration stable (Sens delta {sens_delta:+.3f}, Spec delta {spec_delta:+.3f})."
    return DriftAlert(
        judge_model=current.judge_model,
        baseline_sensitivity=baseline.sensitivity,
        current_sensitivity=current.sensitivity,
        sensitivity_delta=sens_delta,
        baseline_specificity=baseline.specificity,
        current_specificity=current.specificity,
        specificity_delta=spec_delta,
        drifted=drifted,
        reason=reason,
    )


def export_compliance_report(
    *,
    run: EvalRun,
    attestation: RunAttestation,
    sig_verified: bool | None = None,
    sig_message: str = "Not verified",
) -> str:
    """Generate a zero-truncation cryptographic evidence HTML audit dossier (supports internal/external audits; does not establish or certify EU AI Act or SOC2 compliance)."""
    merkle_ok, merkle_errs = verify_attestation(attestation, run=run)
    econ = run.economy
    stats = run.stats or attestation.stats
    cal = run.calibration or attestation.calibration

    stats_html = "<p>No statistical summary recorded.</p>"
    if stats is not None:
        adj_str = (
            f"{stats.adjusted_pass_rate:.1%} (95% CI [{stats.adjusted_ci95_low:.1%}, {stats.adjusted_ci95_high:.1%}], "
            f"Judge Var Share={stats.judge_variance_share_pct}%)"
            if stats.adjusted_pass_rate is not None
            else "N/A (uncalibrated)"
        )
        stats_html = f"""
        <ul>
          <li><strong>Sample Size / Clusters:</strong> {stats.n_cases} cases ({stats.n_clusters or stats.n_cases} independent units)</li>
          <li><strong>Observed Score &amp; Miller 95% CI:</strong> {stats.mean_score:.4f} [{stats.ci95_low:.4f}, {stats.ci95_high:.4f}]</li>
          <li><strong>Doubly-Calibrated Pass Rate (Rogan-Gladen):</strong> {adj_str}</li>
          <li><strong>Agent Multi-Trial Reliability (pass^{stats.trials_per_case}):</strong> {f'{stats.pass_hat_k:.1%}' if stats.pass_hat_k is not None else 'single-trial'}</li>
        </ul>
        """

    cal_html = "<p>No Trust-or-Escalate conformal certificate attached.</p>"
    if cal is not None:
        cal_html = f"""
        <ul>
          <li><strong>Judge Model:</strong> <code>{html.escape(cal.judge_model)}</code></li>
          <li><strong>Agreement Guarantee:</strong> P(agree &ge; {1.0 - cal.alpha:.0%}) &ge; {1.0 - cal.delta:.0%} at threshold &lambda;*={cal.threshold_lambda:.2f}</li>
          <li><strong>Calibration N / Coverage / Binomial UCB R+:</strong> {cal.calibration_n} / {cal.empirical_coverage:.1%} / {cal.upper_risk_bound:.4f}</li>
          <li><strong>Rogan-Gladen Confusion Rates:</strong> Sensitivity={cal.sensitivity:.3f}, Specificity={cal.specificity:.3f}, Judge SE={cal.judge_se:.4f}</li>
        </ul>
        """

    sig_badge = (
        f"<span class='ok'>{html.escape(sig_message)}</span>"
        if sig_verified
        else f"<span class='warn'>{html.escape(sig_message)}</span>"
    )

    case_rows = "\n".join(
        f"<tr><td><code>{html.escape(r.case_id)}</code></td>"
        f"<td>{html.escape(r.status.value.upper())}</td>"
        f"<td>{r.score:.3f}</td>"
        f"<td>{len(r.trace_diagnostics)}</td>"
        f"<td><code>{html.escape(attestation.leaf_hashes.get(r.case_id, '-')[:16])}...</code></td></tr>"
        for r in run.results
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Kalpa Compliance Audit Dossier — {html.escape(run.run_id)}</title>
  <style>
    body {{ font-family: Georgia, serif; max-width: 960px; margin: 28px auto; color: #111; line-height: 1.45; }}
    h1 {{ border-bottom: 2px solid #0ea5e9; padding-bottom: 8px; }}
    h2 {{ margin-top: 20px; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; }}
    .box {{ background: #f8fafc; border: 1px solid #cbd5e1; padding: 12px 16px; border-radius: 6px; }}
    .ok {{ color: #15803d; font-weight: bold; }}
    .warn {{ color: #b45309; font-weight: bold; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.9rem; }}
    th, td {{ border-bottom: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
    th {{ background: #f1f5f9; }}
  </style>
</head>
<body>
  <h1>Kalpa Cryptographic AI Compliance Audit Dossier</h1>
  <div class="box">
    <p><strong>Run ID:</strong> <code>{html.escape(run.run_id)}</code> | <strong>Model:</strong> <code>{html.escape(run.model)}</code> | <strong>Git:</strong> <code>{html.escape(run.git_branch)}@{html.escape(run.git_commit)}</code></p>
    <p><strong>Merkle Root:</strong> <code>{html.escape(attestation.merkle_root)}</code> (<span class="{'ok' if merkle_ok else 'warn'}">{'VERIFIED' if merkle_ok else '; '.join(merkle_errs)}</span>)</p>
    <p><strong>Manifest SHA-256:</strong> <code>{html.escape(attestation.manifest_sha256)}</code></p>
    <p><strong>Cryptographic Signature:</strong> {sig_badge}</p>
  </div>
  <h2>1. Statistical Validity &amp; Reliability Certificate</h2>
  {stats_html}
  <h2>2. Conformal Judge Agreement &amp; Calibration</h2>
  {cal_html}
  <h2>3. Unit-Economics Audit Ledger</h2>
  <p>Tiers: T1={econ.tier1_count}, T1.5={econ.tier1_5_count}, T2={econ.tier2_count}, T3={econ.tier3_count} |
     Cache Hits={econ.cache_hits} ({econ.cache_hit_rate:.1f}%) | Actual Credits={econ.actual_credits:.4f} vs Naive={econ.naive_credits:.4f} ({econ.savings_pct:.1f}% saved)</p>
  <h2>4. Zero-Truncation Attested Case Leaves ({len(run.results)} total)</h2>
  <table>
    <thead><tr><th>Case ID</th><th>Status</th><th>Score</th><th>TRAIL Alerts</th><th>Leaf SHA-256</th></tr></thead>
    <tbody>{case_rows}</tbody>
  </table>
</body>
</html>
"""
