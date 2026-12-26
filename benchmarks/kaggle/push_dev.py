"""Push and fetch the Dev-only public benchmark kernel on Kaggle GPU T4 x2 (`NvidiaTeslaT4`)."""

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
KERNEL_SLUG = "kalpa-public-dev-bench"
POLL_S = 30
MAX_WAIT_S = 4 * 3600


def _cli() -> str:
    return str(Path(os.environ.get("KALPA_KAGGLE_CLI", "~/.kaggle-cli/Scripts/kaggle.exe")).expanduser())


def _scrub(s: str) -> str:
    return re.sub(r"KGAT_[A-Za-z0-9_]+", "KGAT_***", s)


def _k(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    r = subprocess.run([_cli(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    r.stdout, r.stderr = r.stdout or "", r.stderr or ""
    if check and r.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args[:2])} failed:\n{_scrub(r.stdout + r.stderr)[-1500:]}")
    return r


def _username() -> str:
    m = re.search(r"username\W+(\S+)", _k("config", "view").stdout)
    if not m:
        raise RuntimeError("Could not parse Kaggle username.")
    return m.group(1)


def _build_kaggle_runner_script(src_code: str, track: str = "both") -> str:
    body = src_code.replace("from __future__ import annotations\n", "")
    bootstrap = (
        '"""Kaggle GPU T4 x2 Dev runner (generated from benchmarks/public_benchmark.py)."""\n'
        "from __future__ import annotations\n\n"
        "import importlib.util, subprocess, sys\n"
        f"if '--track' not in sys.argv and {track!r} != 'both':\n"
        f"    sys.argv.extend(['--track', {track!r}])\n"
        "for pkg, pip_name in (('datasets', 'datasets'), ('bitsandbytes', 'bitsandbytes'), ('accelerate', 'accelerate'), ('openai', 'openai')):\n"
        "    if importlib.util.find_spec(pkg) is None:\n"
        "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pip_name])\n"
        "if importlib.util.find_spec('minicheck') is None:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', "
        "'git+https://github.com/Liyan06/MiniCheck.git@main'])\n"
        "import nltk\n"
        "try:\n"
        "    nltk.data.find('tokenizers/punkt_tab')\n"
        "except LookupError:\n"
        "    nltk.download('punkt_tab', quiet=True)\n"
        "    nltk.download('punkt', quiet=True)\n"
    )
    return bootstrap + "\n" + body


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dev-only JudgeBench/RAGTruth on Kaggle T4 x2.")
    parser.add_argument("--track", choices=["both", "judgebench", "ragtruth"], default="both")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks" / "results" / "public_dev")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()

    user = _username()
    kernel_id = f"{user}/{KERNEL_SLUG}"
    if not args.fetch:
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp)
            raw_src = (REPO_ROOT / "benchmarks" / "public_benchmark.py").read_text(encoding="utf-8")
            (kdir / "run_dev_bench.py").write_text(
                _build_kaggle_runner_script(raw_src, track=args.track), encoding="utf-8"
            )
            meta = {
                "id": kernel_id,
                "title": KERNEL_SLUG,
                "code_file": "run_dev_bench.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": [],
                "competition_sources": [],
                "kernel_sources": [],
            }
            (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"[kaggle] Pushing {kernel_id} (GPU T4 x2)...", flush=True)
            res = _k("kernels", "push", "-p", str(kdir))
            print(_scrub(res.stdout.strip()), flush=True)
            time.sleep(10)

    t0 = time.time()
    seen_active = args.fetch
    while time.time() - t0 < MAX_WAIT_S:
        res = _k("kernels", "status", kernel_id, check=False)
        txt = _scrub((res.stdout + res.stderr).strip())
        up = txt.upper()
        print(f"[kaggle] status ({time.time() - t0:.0f}s): {txt}", flush=True)
        if "QUEUED" in up or "RUNNING" in up:
            seen_active = True
        elif seen_active or (time.time() - t0 > 90):
            if "COMPLETE" in up:
                break
            if "ERROR" in up or "CANCEL" in up:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                _k("kernels", "output", kernel_id, "-p", str(args.out_dir), check=False)
                raise RuntimeError(f"Kaggle Dev kernel failed: {txt}")
        time.sleep(POLL_S)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_dir.exists():
        shutil.copy2(REPO_ROOT / "benchmarks" / "PROTOCOL.md", args.out_dir / "PROTOCOL.md")
    _k("kernels", "output", kernel_id, "-p", str(args.out_dir))
    print(f"[kaggle] Downloaded Dev artifacts to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
