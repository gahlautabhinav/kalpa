"""Rebuild all public Dev benchmark tables & statistics directly from sanitized per-item rows.

Reads ONLY text-free per-item JSONL files under ``benchmarks/data/`` (never touches test splits
or any raw prompt/context/response text) and prints verified Markdown tables + summary metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.public_benchmark import balanced_accuracy, cluster_bootstrap_metric  # noqa: E402

FORBIDDEN_TEXT_FIELDS = {"question", "context", "prompt", "response", "response_a", "response_b", "raw"}


def _load_sanitized_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        bad = FORBIDDEN_TEXT_FIELDS.intersection(obj.keys())
        if bad:
            raise ValueError(f"{path} contains forbidden dataset text keys: {sorted(bad)}")
        rows.append(obj)
    return rows


def _fmt_ci(ci: tuple[float, float, float]) -> str:
    return f"{ci[0] * 100:.2f}% [{ci[1] * 100:.2f}%, {ci[2] * 100:.2f}%]"


def summarize_judgebench(rows: list[dict[str, Any]], *, is_v2: bool) -> dict[str, Any]:
    """Compute JudgeBench Dev metrics, symmetry bias, parse failures, and threshold sweeps."""
    clusters_sm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    clusters_lg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    clusters_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        clusters_sm[r["question_cluster"]].append(r)
        clusters_lg[r["question_cluster"]].append(r)
        clusters_pair[r["question_cluster"]].append(r)

    lg_both = cluster_bootstrap_metric(clusters_lg, lambda rs: sum(1 for x in rs if x["large_both_correct"]) / len(rs))
    lg_ab = cluster_bootstrap_metric(clusters_lg, lambda rs: sum(1 for x in rs if x["large_ab_correct"]) / len(rs))
    lg_ba = cluster_bootstrap_metric(clusters_lg, lambda rs: sum(1 for x in rs if x["large_ba_correct"]) / len(rs))
    sm_both = cluster_bootstrap_metric(clusters_sm, lambda rs: sum(1 for x in rs if x["small_both_correct"]) / len(rs))
    sm_ab = cluster_bootstrap_metric(clusters_sm, lambda rs: sum(1 for x in rs if x["small_ab_correct"]) / len(rs))
    sm_ba = cluster_bootstrap_metric(clusters_sm, lambda rs: sum(1 for x in rs if x["small_ba_correct"]) / len(rs))
    diff_ls = cluster_bootstrap_metric(
        clusters_pair,
        lambda rs: (
            sum(1 for x in rs if x["large_both_correct"]) / len(rs)
            - sum(1 for x in rs if x["small_both_correct"]) / len(rs)
        ),
    )

    s_sec = sum(float(r["small_gpu_seconds"]) for r in rows)
    l_sec = sum(float(r["large_gpu_seconds"]) for r in rows)
    budget_75 = 0.75 * l_sec

    sweep: list[dict[str, Any]] = []
    for thr in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        n_esc = sum(1 for r in rows if float(r["small_min_logit_conf"]) < thr)
        n_ok = sum(
            1
            for r in rows
            if (r["large_both_correct"] if float(r["small_min_logit_conf"]) < thr else r["small_both_correct"])
        )
        k_sec = sum(
            float(r["small_gpu_seconds"])
            + (float(r["large_gpu_seconds"]) if float(r["small_min_logit_conf"]) < thr else 0.0)
            for r in rows
        )
        sweep.append(
            {
                "thr": thr,
                "n_ok": n_ok,
                "acc": round(n_ok / len(rows), 4),
                "n_esc": n_esc,
                "r": round(n_esc / len(rows), 4),
                "elapsed_sec": round(k_sec, 2),
                "pct_large": round(100.0 * k_sec / l_sec, 1) if l_sec > 0 else 0.0,
                "under_75pct": k_sec <= budget_75,
            }
        )

    gate1_pass = lg_both[1] > 0.25
    gate2_pass = diff_ls[0] > 0.0 and diff_ls[2] > 0.0
    gate_status = "PASS" if (gate1_pass and gate2_pass) else ("STOP_BELOW_CHANCE" if not gate1_pass else "STOP_ESCALATION_USELESS")

    sm_pos_same = sum(
        1 for r in rows if r["small_ab_winner"] is not None and r["small_ab_winner"] == r["small_ba_winner"]
    )
    lg_pos_same = sum(
        1 for r in rows if r["large_ab_winner"] is not None and r["large_ab_winner"] == r["large_ba_winner"]
    )

    sm_in_tok = sum(int(r["small_ab_prompt_tokens"]) + int(r["small_ba_prompt_tokens"]) for r in rows)
    sm_out_tok = sum(int(r["small_ab_completion_tokens"]) + int(r["small_ba_completion_tokens"]) for r in rows)
    lg_in_tok = sum(int(r["large_ab_prompt_tokens"]) + int(r["large_ba_prompt_tokens"]) for r in rows)
    lg_out_tok = sum(int(r["large_ab_completion_tokens"]) + int(r["large_ba_completion_tokens"]) for r in rows)
    max_in_tok = max(
        max(int(r["small_ab_prompt_tokens"]), int(r["small_ba_prompt_tokens"])) for r in rows
    )

    return {
        "n_pairs": len(rows),
        "n_clusters": len(clusters_lg),
        "gate_status": gate_status,
        "large_both_count": sum(1 for r in rows if r["large_both_correct"]),
        "large_ab_count": sum(1 for r in rows if r["large_ab_correct"]),
        "large_ba_count": sum(1 for r in rows if r["large_ba_correct"]),
        "small_both_count": sum(1 for r in rows if r["small_both_correct"]),
        "small_ab_count": sum(1 for r in rows if r["small_ab_correct"]),
        "small_ba_count": sum(1 for r in rows if r["small_ba_correct"]),
        "large_both_ci": lg_both,
        "large_ab_ci": lg_ab,
        "large_ba_ci": lg_ba,
        "small_both_ci": sm_both,
        "small_ab_ci": sm_ab,
        "small_ba_ci": sm_ba,
        "large_minus_small_ci": diff_ls,
        "small_ab_counts": dict(Counter(r["small_ab_winner"] for r in rows)),
        "small_ba_counts": dict(Counter(r["small_ba_winner"] for r in rows)),
        "large_ab_counts": dict(Counter(r["large_ab_winner"] for r in rows)),
        "large_ba_counts": dict(Counter(r["large_ba_winner"] for r in rows)),
        "small_same_position_picks": sm_pos_same,
        "large_same_position_picks": lg_pos_same,
        "small_parse_failures": sum(1 for r in rows if r["small_ab_winner"] is None) + sum(1 for r in rows if r["small_ba_winner"] is None),
        "large_parse_failures": sum(1 for r in rows if r["large_ab_winner"] is None) + sum(1 for r in rows if r["large_ba_winner"] is None),
        "small_elapsed_sec": round(s_sec, 2),
        "large_elapsed_sec": round(l_sec, 2),
        "budget_75pct_sec": round(budget_75, 2),
        "small_sec_per_pair": round(s_sec / len(rows), 3),
        "large_sec_per_pair": round(l_sec / len(rows), 3),
        "small_comp_tok_per_sec": round(sm_out_tok / s_sec, 2),
        "small_tot_tok_per_sec": round((sm_in_tok + sm_out_tok) / s_sec, 2),
        "large_comp_tok_per_sec": round(lg_out_tok / l_sec, 2),
        "large_tot_tok_per_sec": round((lg_in_tok + lg_out_tok) / l_sec, 2),
        "max_prompt_tokens": max_in_tok,
        "small_verdict_tok_found": (
            sum(int(bool(r.get("small_ab_verdict_token_found"))) + int(bool(r.get("small_ba_verdict_token_found"))) for r in rows)
            if is_v2
            else None
        ),
        "large_verdict_tok_found": (
            sum(int(bool(r.get("large_ab_verdict_token_found"))) + int(bool(r.get("large_ba_verdict_token_found"))) for r in rows)
            if is_v2
            else None
        ),
        "sweep": sweep,
    }


def summarize_ragtruth(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute RAGTruth Dev metrics, CIs, robustness/sensitivity, and verified fault counts."""
    clean = [r for r in rows if r["quality"] == "good"]
    c_clean: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in clean:
        c_clean[r["source_id"]].append(r)

    def _bal(pred_key: str) -> tuple[float, float, float]:
        return cluster_bootstrap_metric(
            c_clean,
            lambda rs: balanced_accuracy([x["supported_primary"] for x in rs], [bool(x[pred_key]) for x in rs]),
        )

    deb_rows = [
        {**r, "deberta_pred": float(r["deberta_score"]) >= 0.5} for r in clean
    ]
    c_deb: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in deb_rows:
        c_deb[r["source_id"]].append(r)

    deb_bal = cluster_bootstrap_metric(
        c_deb,
        lambda rs: balanced_accuracy([x["supported_primary"] for x in rs], [bool(x["deberta_pred"]) for x in rs]),
    )
    mc_bal = _bal("minicheck_pred")
    sm_bal = _bal("small_pred")
    lg_bal = _bal("large_pred")
    diff_ls = cluster_bootstrap_metric(
        c_clean,
        lambda rs: (
            balanced_accuracy([x["supported_primary"] for x in rs], [bool(x["large_pred"]) for x in rs])
            - balanced_accuracy([x["supported_primary"] for x in rs], [bool(x["small_pred"]) for x in rs])
        ),
    )

    neg = [r for r in clean if not r["supported_primary"]]
    pos = [r for r in clean if r["supported_primary"]]

    all_bal_lg = round(
        balanced_accuracy([r["supported_primary"] for r in rows], [bool(r["large_pred"]) for r in rows]), 4
    )
    impl_bal_lg = round(
        balanced_accuracy([r["supported_implicit_ok"] for r in clean], [bool(r["large_pred"]) for r in clean]), 4
    )

    return {
        "total_rows": len(rows),
        "clean_rows": len(clean),
        "n_docs": len(c_clean),
        "clean_supported_pos": len(pos),
        "clean_unsupported_neg": len(neg),
        "quality_counts": dict(Counter(r["quality"] for r in rows)),
        "implicit_true_only_count": sum(1 for r in rows if r["has_implicit_true_only"]),
        "gate_status": "STOP_BELOW_CHANCE" if lg_bal[1] <= 0.55 else "PASS",
        "large_bal_ci": lg_bal,
        "small_bal_ci": sm_bal,
        "large_minus_small_ci": diff_ls,
        "minicheck_bal_ci": mc_bal,
        "deberta_bal_ci": deb_bal,
        "large_unsupported_caught": sum(1 for r in neg if not r["large_pred"]),
        "large_supported_kept": sum(1 for r in pos if r["large_pred"]),
        "minicheck_unsupported_caught": sum(1 for r in neg if not r["minicheck_pred"]),
        "deberta_unsupported_caught": sum(1 for r in neg if float(r["deberta_score"]) < 0.5),
        "robustness_large_all_quality": all_bal_lg,
        "sensitivity_large_implicit_ok": impl_bal_lg,
        "logit_conf_050_count": (
            sum(1 for r in rows if r["small_logit_conf"] == 0.5)
            + sum(1 for r in rows if r["large_logit_conf"] == 0.5)
        ),
        "full_source_repeat_all": sum(1 for r in rows if r["has_full_source_repeat"]),
        "full_source_repeat_clean": sum(1 for r in clean if r["has_full_source_repeat"]),
        "partial_source_repeat_all": sum(1 for r in rows if r["has_partial_source_repeat"]),
        "partial_source_repeat_clean": sum(1 for r in clean if r["has_partial_source_repeat"]),
        "prompts_over_3584": sum(1 for r in rows if int(r["qwen_prompt_tokens"]) > 3584),
        "max_qwen_prompt_tokens": max(int(r["qwen_prompt_tokens"]) for r in rows),
        "elapsed_sec": {
            "deberta": round(sum(float(r["deberta_gpu_seconds"]) for r in clean), 2),
            "minicheck": round(sum(float(r["minicheck_gpu_seconds"]) for r in clean), 2),
            "small_3b": round(sum(float(r["small_gpu_seconds"]) for r in clean), 2),
            "large_7b": round(sum(float(r["large_gpu_seconds"]) for r in clean), 2),
        },
        "sec_per_item": {
            "deberta": round(sum(float(r["deberta_gpu_seconds"]) for r in clean) / len(clean), 3),
            "minicheck": round(sum(float(r["minicheck_gpu_seconds"]) for r in clean) / len(clean), 3),
            "small_3b": round(sum(float(r["small_gpu_seconds"]) for r in clean) / len(clean), 3),
            "large_7b": round(sum(float(r["large_gpu_seconds"]) for r in clean) / len(clean), 3),
        },
    }


def rebuild_all(data_dir: Path) -> dict[str, Any]:
    """Load sanitized JSONL files and recompute all Dev track tables."""
    jb1 = _load_sanitized_jsonl(data_dir / "judgebench_dev_run1_rows.jsonl")
    jb2 = _load_sanitized_jsonl(data_dir / "judgebench_dev_v2_rows.jsonl")
    rt1 = _load_sanitized_jsonl(data_dir / "ragtruth_dev_rows.jsonl")
    return {
        "judgebench_dev_run1_superseded": summarize_judgebench(jb1, is_v2=False),
        "judgebench_dev_v2": summarize_judgebench(jb2, is_v2=True),
        "ragtruth_dev_run1": summarize_ragtruth(rt1),
    }


def render_markdown_tables(summary: dict[str, Any]) -> str:
    """Render concise verification tables from the rebuilt summary dictionary."""
    jb1 = summary["judgebench_dev_run1_superseded"]
    jb2 = summary["judgebench_dev_v2"]
    rt = summary["ragtruth_dev_run1"]
    lines = [
        "### Track A — JudgeBench Dev (120 pairs / 90 clusters)",
        "",
        "| Run | Model | Both-Order Acc (Count, 95% CI) | `(A,B)` Order | `(B,A)` Order | Parse Fails | Elapsed s (`s/pair`) | Gate |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |",
        f"| Run 1 (Superseded) | `Qwen2.5-7B-Instruct` | `{jb1['large_both_count']}/{jb1['n_pairs']}` ({_fmt_ci(jb1['large_both_ci'])}) | {_fmt_ci(jb1['large_ab_ci'])} | {_fmt_ci(jb1['large_ba_ci'])} | `{jb1['large_parse_failures']}/240` | `{jb1['large_elapsed_sec']}s` (`{jb1['large_sec_per_pair']}s`) | `PASS` (superseded) |",
        f"| Run 1 (Superseded) | `Qwen2.5-3B-Instruct` | `{jb1['small_both_count']}/{jb1['n_pairs']}` ({_fmt_ci(jb1['small_both_ci'])}) | {_fmt_ci(jb1['small_ab_ci'])} | {_fmt_ci(jb1['small_ba_ci'])} | `{jb1['small_parse_failures']}/240` | `{jb1['small_elapsed_sec']}s` (`{jb1['small_sec_per_pair']}s`) | `>75%` budget |",
        f"| **Run 2 (v2 Final)** | `Qwen2.5-7B-Instruct` | **`{jb2['large_both_count']}/{jb2['n_pairs']}` ({_fmt_ci(jb2['large_both_ci'])})** | `{jb2['large_ab_count']}/{jb2['n_pairs']}` ({_fmt_ci(jb2['large_ab_ci'])}) | `{jb2['large_ba_count']}/{jb2['n_pairs']}` ({_fmt_ci(jb2['large_ba_ci'])}) | `{jb2['large_parse_failures']}/240` | `{jb2['large_elapsed_sec']}s` (`{jb2['large_sec_per_pair']}s`) | **`{jb2['gate_status']}`** |",
        f"| **Run 2 (v2 Final)** | `Qwen2.5-3B-Instruct` | `{jb2['small_both_count']}/{jb2['n_pairs']}` ({_fmt_ci(jb2['small_both_ci'])}) | `{jb2['small_ab_count']}/{jb2['n_pairs']}` ({_fmt_ci(jb2['small_ab_ci'])}) | `{jb2['small_ba_count']}/{jb2['n_pairs']}` ({_fmt_ci(jb2['small_ba_ci'])}) | `{jb2['small_parse_failures']}/240` | `{jb2['small_elapsed_sec']}s` (`{jb2['small_sec_per_pair']}s`) | Same pos: `{jb2['small_same_position_picks']}/120` |",
        "",
        "### Track B — RAGTruth Dev (36 docs / 213 clean rows, 216 total)",
        "",
        "| Model | Bal Acc (95% Cluster CI) | Unsupported Caught (`n=93`) | Elapsed s (`s/item`) | Gate |",
        "| :--- | :--- | ---: | ---: | :--- |",
        f"| **`Qwen2.5-7B-Instruct`** | **`{_fmt_ci(rt['large_bal_ci'])}`** | `{rt['large_unsupported_caught']}/93` | `{rt['elapsed_sec']['large_7b']}s` (`{rt['sec_per_item']['large_7b']}s`) | **`{rt['gate_status']}`** |",
        f"| `Qwen2.5-3B-Instruct` | {_fmt_ci(rt['small_bal_ci'])} | — | `{rt['elapsed_sec']['small_3b']}s` (`{rt['sec_per_item']['small_3b']}s`) | Ref (`Large-Small = {_fmt_ci(rt['large_minus_small_ci'])}`) |",
        f"| `MiniCheck-Flan-T5-Large` | {_fmt_ci(rt['minicheck_bal_ci'])} | `{rt['minicheck_unsupported_caught']}/93` | `{rt['elapsed_sec']['minicheck']}s` (`{rt['sec_per_item']['minicheck']}s`) | Standalone reference |",
        f"| `DeBERTa-v3-small` | {_fmt_ci(rt['deberta_bal_ci'])} | `{rt['deberta_unsupported_caught']}/93` | `{rt['elapsed_sec']['deberta']}s` (`{rt['sec_per_item']['deberta']}s`) | Standalone reference |",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild Dev benchmark tables from sanitized per-item rows.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "benchmarks" / "data")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    summary = rebuild_all(args.data_dir)
    print(render_markdown_tables(summary))
    print("\n--- Rebuilt JSON Summary ---")
    print(json.dumps(summary, indent=2))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
