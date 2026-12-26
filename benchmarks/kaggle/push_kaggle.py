"""Push and retrieve Kalpa's Kaggle T4 GPU benchmark (modeled after PixGuard's Kaggle runner).

Uses the isolated Kaggle CLI at ~/.kaggle-cli/Scripts/kaggle.exe and the token stored
in ~/.kaggle/access_token (or kaggle.json). Never prints or logs secret tokens.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_SLUG = "kalpa-eval-bundle"
KERNEL_SLUG = "kalpa-eval-gpu-benchmark"
POLL_INTERVAL_S = 30
MAX_WAIT_S = 3600


def _kaggle_cli() -> str:
    return str(Path(os.environ.get("KALPA_KAGGLE_CLI", "~/.kaggle-cli/Scripts/kaggle.exe")).expanduser())


def _scrub(text: str) -> str:
    return re.sub(r"KGAT_[A-Za-z0-9_]+", "KGAT_***", text)


def _k(*args: str, check: bool = True, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [_kaggle_cli(), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(cwd) if cwd else None,
    )
    proc.stdout = proc.stdout or ""
    proc.stderr = proc.stderr or ""
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"kaggle {' '.join(args[:2])} failed:\n{_scrub(proc.stdout + proc.stderr)[-1500:]}"
        )
    return proc


def _username() -> str:
    res = _k("config", "view")
    match = re.search(r"username\W+(\S+)", res.stdout)
    if not match:
        raise RuntimeError("Could not parse Kaggle username from `kaggle config view`.")
    return match.group(1)


def _push_bundle(user: str) -> None:
    import zipfile

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        bundle_zip = stage / "kalpa_bundle.zip"
        with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(REPO_ROOT / "pyproject.toml", "pyproject.toml")
            zf.write(REPO_ROOT / "README.md", "README.md")
            for src_file in sorted((REPO_ROOT / "src").rglob("*")):
                if src_file.is_file() and "__pycache__" not in src_file.parts:
                    zf.write(src_file, str(src_file.relative_to(REPO_ROOT)).replace("\\", "/"))

        meta = {
            "title": "kalpa-eval source bundle",
            "id": f"{user}/{DATASET_SLUG}",
            "isPrivate": True,
            "licenses": [{"name": "other"}],
        }
        (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        exists = _k("datasets", "status", f"{user}/{DATASET_SLUG}", check=False).returncode == 0
        if exists:
            print(f"[kaggle] Updating dataset {user}/{DATASET_SLUG}...", flush=True)
            _k(
                "datasets",
                "version",
                "-p",
                str(stage),
                "-m",
                "kalpa-eval v0.3 zip bundle",
            )
        else:
            print(f"[kaggle] Creating private dataset {user}/{DATASET_SLUG}...", flush=True)
            _k("datasets", "create", "-p", str(stage))

        # Brief wait for Kaggle dataset propagation on newly created/updated versions
        time.sleep(20)


def _push_and_wait_kernel(user: str, out_dir: Path, *, fetch_only: bool = False) -> None:
    kernel_id = f"{user}/{KERNEL_SLUG}"
    if not fetch_only:
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp)
            shutil.copy2(Path(__file__).with_name("run_kalpa_gpu.py"), kdir / "run_kalpa_gpu.py")
            kmeta = {
                "id": kernel_id,
                "title": "kalpa-eval GPU Benchmark",
                "code_file": "run_kalpa_gpu.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [f"{user}/{DATASET_SLUG}"],
                "competition_sources": [],
                "kernel_sources": [],
            }
            (kdir / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2), encoding="utf-8")
            print(f"[kaggle] Pushing GPU script kernel {kernel_id}...", flush=True)
            res = _k("kernels", "push", "-p", str(kdir))
            print(_scrub(res.stdout.strip()), flush=True)
            time.sleep(10)

    t0 = time.time()
    seen_active = fetch_only
    while time.time() - t0 < MAX_WAIT_S:
        res = _k("kernels", "status", kernel_id, check=False)
        status_txt = _scrub((res.stdout + res.stderr).strip())
        upper = status_txt.upper()
        print(f"[kaggle] status ({time.time() - t0:.0f}s): {status_txt}", flush=True)
        if "QUEUED" in upper or "RUNNING" in upper:
            seen_active = True
        elif seen_active or (time.time() - t0 > 90):
            if "COMPLETE" in upper:
                break
            if "ERROR" in upper or "CANCEL" in upper:
                out_dir.mkdir(parents=True, exist_ok=True)
                _k("kernels", "output", kernel_id, "-p", str(out_dir), check=False)
                raise RuntimeError(f"Kaggle kernel failed: {status_txt} (logs downloaded to {out_dir})")
        time.sleep(POLL_INTERVAL_S)

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[kaggle] Downloading kernel outputs to {out_dir}...", flush=True)
    _k("kernels", "output", kernel_id, "-p", str(out_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Push and run Kalpa GPU benchmark on Kaggle.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks" / "results" / "kaggle")
    parser.add_argument("--fetch", action="store_true", help="Only poll & fetch outputs from latest run.")
    args = parser.parse_args()

    user = _username()
    if not args.fetch:
        _push_bundle(user)
    _push_and_wait_kernel(user, args.out_dir, fetch_only=args.fetch)
    print(f"[kaggle] Done! Artifacts saved in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
