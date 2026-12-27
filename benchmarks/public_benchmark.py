"""Pre-registered public benchmark suite for JudgeBench and RAGTruth (see benchmarks/PROTOCOL.md).

Supports `--phase dev` (strictly Dev splits only: competence gates, Large - Small check,
threshold tuning, and interval-width projection; never opens, scores, or prints Test rows)
and resumable `--phase test` (blocked by frozen threshold SHA-256 verification).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RAGTRUTH_COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
RAGTRUTH_SOURCE_URL = (
    f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{RAGTRUTH_COMMIT}/dataset/source_info.jsonl"
)
RAGTRUTH_RESPONSE_URL = (
    f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{RAGTRUTH_COMMIT}/dataset/response.jsonl"
)

SMALL_JUDGE_ID = "Qwen/Qwen2.5-3B-Instruct"
LARGE_JUDGE_ID = "Qwen/Qwen2.5-7B-Instruct"
DEBERTA_ID = "cross-encoder/nli-deberta-v3-small"
MINICHECK_ID = "flan-t5-large"  # Official lytang/MiniCheck-Flan-T5-Large (MIT)


@dataclass(frozen=True)
class JudgeBenchItem:
    pair_id: str
    question_cluster: str
    subset: str  # "gpt" or "claude"
    source: str
    question: str
    response_a: str
    response_b: str
    gold: str  # "A" or "B"


@dataclass(frozen=True)
class RAGTruthItem:
    response_id: str
    source_id: str
    task_type: str  # "QA", "Data2txt", "Summary"
    model_name: str
    quality: str  # "good", "incorrect_refusal", "truncated", ...
    context: str
    prompt: str
    response: str
    supported_primary: bool  # False if any span (incl. implicit_true) exists
    supported_implicit_ok: bool  # False only if non-implicit_true span exists
    has_implicit_true_only: bool


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def question_cluster_id(text: str) -> str:
    return hashlib.sha256(normalize_question(text).encode("utf-8")).hexdigest()[:16]


def parse_judgebench_gold(label: str) -> str:
    norm = label.strip().upper()
    if norm in {"A>B", "A", "RESPONSE_A"}:
        return "A"
    if norm in {"B>A", "B", "RESPONSE_B"}:
        return "B"
    raise ValueError(f"Unsupported JudgeBench label format: {label!r}")


def format_ragtruth_context(raw_source_info: Any) -> str:
    if isinstance(raw_source_info, str):
        return raw_source_info.strip()
    if isinstance(raw_source_info, dict):
        parts: list[str] = []
        for k, v in raw_source_info.items():
            if isinstance(v, (dict, list)):
                parts.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
            else:
                parts.append(f"{k}: {v}")
        return "\n".join(parts).strip()
    return json.dumps(raw_source_info, ensure_ascii=False)


def split_sentences(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return [""]
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if s.strip()]
    return parts or [cleaned]


def chunk_tokens_with_tokenizer(
    tokenizer: Any,
    text: str,
    *,
    max_chunk_tokens: int = 300,
    stride: int = 64,
) -> list[str]:
    """Split long context into overlapping windows guaranteed <= max_chunk_tokens."""
    ids: list[int] = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return [""]
    if len(ids) <= max_chunk_tokens:
        return [str(tokenizer.decode(ids, skip_special_tokens=True))]
    step = max(1, max_chunk_tokens - stride)
    chunks: list[str] = []
    for start in range(0, len(ids), step):
        win = ids[start : start + max_chunk_tokens]
        chunks.append(str(tokenizer.decode(win, skip_special_tokens=True)))
        if start + max_chunk_tokens >= len(ids):
            break
    return chunks


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    try:
        loaded = json.loads(raw)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass
    match = re.search(r"\{[\s\S]*?\}", raw)
    if match:
        try:
            loaded = json.loads(match.group(0))
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            pass
    return None


def first_differing_token_ids(tokenizer: Any, label_1: str, label_2: str) -> tuple[int, int]:
    """Return the first differing token IDs between two verdict labels (fail if shared/prefix)."""
    ids_1: list[int] = list(tokenizer.encode(label_1, add_special_tokens=False))
    ids_2: list[int] = list(tokenizer.encode(label_2, add_special_tokens=False))
    if not ids_1 or not ids_2:
        raise ValueError(f"Empty tokenization for verdict labels {label_1!r} / {label_2!r}.")
    for a, b in zip(ids_1, ids_2, strict=False):
        if a != b:
            return int(a), int(b)
    raise ValueError(
        f"Labels {label_1!r} ({ids_1}) and {label_2!r} ({ids_2}) share every prefix token; "
        "cannot extract a distinct logit comparison token."
    )


def parse_pairwise_verdict(raw: str) -> tuple[str | None, float]:
    """Parse verdict ('FIRST'|'SECOND'|None) and confidence from pairwise judge output."""
    obj = _extract_json_dict(raw)
    winner: str | None = None
    conf = 0.50
    if obj is not None:
        w_raw = str(obj.get("verdict") or obj.get("winner") or "").strip().upper()
        if w_raw in {"FIRST", "FIRST_RESPONSE", "FIRST RESPONSE"}:
            winner = "FIRST"
        elif w_raw in {"SECOND", "SECOND_RESPONSE", "SECOND RESPONSE"}:
            winner = "SECOND"
        try:
            conf = max(0.50, min(1.0, float(obj.get("confidence", 0.50))))
        except (TypeError, ValueError):
            conf = 0.50
    if winner is None:
        m = re.search(r'"(?:verdict|winner)"\s*:\s*"(FIRST|SECOND)"', raw, re.IGNORECASE)
        if m:
            winner = m.group(1).upper()
    return winner, conf


def parse_grounding_verdict(raw: str) -> tuple[bool | None, float]:
    """Parse SUPPORTED (True) / UNSUPPORTED (False) and confidence from judge output."""
    obj = _extract_json_dict(raw)
    verdict: bool | None = None
    conf = 0.50
    if obj is not None:
        v_raw = str(obj.get("verdict") or obj.get("label") or "").strip().upper()
        if v_raw in {"SUPPORTED", "TRUE", "YES", "1"}:
            verdict = True
        elif v_raw in {"UNSUPPORTED", "FALSE", "NO", "0", "HALLUCINATED"}:
            verdict = False
        try:
            conf = max(0.50, min(1.0, float(obj.get("confidence", 0.50))))
        except (TypeError, ValueError):
            conf = 0.50
    if verdict is None:
        up = raw.upper()
        if "UNSUPPORTED" in up:
            verdict = False
        elif "SUPPORTED" in up:
            verdict = True
    return verdict, conf


def partition_judgebench_items(
    items: list[JudgeBenchItem],
    *,
    target_dev_pairs: int = 120,
    seed: int = 42,
) -> tuple[list[JudgeBenchItem], list[JudgeBenchItem]]:
    """Group by question_cluster so zero shared questions straddle Dev and Test."""
    clusters: dict[str, list[JudgeBenchItem]] = defaultdict(list)
    for it in items:
        clusters[it.question_cluster].append(it)

    buckets: dict[str, list[str]] = defaultdict(list)
    for cid, citems in sorted(clusters.items()):
        subsets = {x.subset for x in citems}
        tag = "both" if len(subsets) > 1 else next(iter(subsets))
        buckets[tag].append(cid)

    rng = random.Random(seed)
    ordered_cids: list[str] = []
    bucket_iters: dict[str, list[str]] = {}
    for tag in sorted(buckets):
        cids = list(buckets[tag])
        rng.shuffle(cids)
        bucket_iters[tag] = cids

    # Round-robin proportional pick across both/gpt/claude buckets
    total_clusters = len(clusters)
    while len(ordered_cids) < total_clusters:
        progressed = False
        for tag in sorted(bucket_iters):
            if bucket_iters[tag]:
                ordered_cids.append(bucket_iters[tag].pop(0))
                progressed = True
        if not progressed:
            break

    dev_items: list[JudgeBenchItem] = []
    test_items: list[JudgeBenchItem] = []
    for cid in ordered_cids:
        if len(dev_items) < target_dev_pairs:
            dev_items.extend(clusters[cid])
        else:
            test_items.extend(clusters[cid])
    return dev_items, test_items


def partition_ragtruth_items(
    train_items: list[RAGTruthItem],
    test_items: list[RAGTruthItem],
    *,
    dev_docs_per_task: int = 12,
    test_docs_per_task: int = 75,
    seed: int = 42,
) -> tuple[list[RAGTruthItem], list[RAGTruthItem]]:
    """Select source_id-grouped Dev (36 docs=216 rows) from train and Test (225 docs=1,350 rows) from test."""
    rng = random.Random(seed)

    def _pick(pool: list[RAGTruthItem], per_task: int) -> list[RAGTruthItem]:
        by_task_doc: dict[str, dict[str, list[RAGTruthItem]]] = defaultdict(lambda: defaultdict(list))
        for it in pool:
            by_task_doc[it.task_type][it.source_id].append(it)
        chosen: list[RAGTruthItem] = []
        for task in sorted(by_task_doc):
            doc_ids = sorted(by_task_doc[task].keys())
            rng.shuffle(doc_ids)
            for sid in doc_ids[:per_task]:
                chosen.extend(by_task_doc[task][sid])
        return chosen

    return _pick(train_items, dev_docs_per_task), _pick(test_items, test_docs_per_task)


def download_judgebench(cache_dir: Path | None = None) -> list[JudgeBenchItem]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    out: list[JudgeBenchItem] = []
    for subset in ("gpt", "claude"):
        ds = load_dataset("ScalerLab/JudgeBench", split=subset, cache_dir=str(cache_dir) if cache_dir else None)
        for idx, row in enumerate(ds):
            q = str(row["question"])
            pid = str(row.get("pair_id") or f"{subset}_{idx:04d}")
            out.append(
                JudgeBenchItem(
                    pair_id=f"{subset}:{pid}",
                    question_cluster=question_cluster_id(q),
                    subset=subset,
                    source=str(row.get("source") or ""),
                    question=q,
                    response_a=str(row["response_A"]),
                    response_b=str(row["response_B"]),
                    gold=parse_judgebench_gold(str(row["label"])),
                )
            )
    return out


def _ensure_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size == 0:
        urllib.request.urlretrieve(url, dest)
    return dest


def download_ragtruth(cache_dir: Path) -> tuple[list[RAGTruthItem], list[RAGTruthItem]]:
    src_path = _ensure_file(RAGTRUTH_SOURCE_URL, cache_dir / "source_info.jsonl")
    resp_path = _ensure_file(RAGTRUTH_RESPONSE_URL, cache_dir / "response.jsonl")

    sources: dict[str, dict[str, Any]] = {}
    with src_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            sources[str(row["source_id"])] = row

    train_items: list[RAGTruthItem] = []
    test_items: list[RAGTruthItem] = []
    with resp_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            sid = str(row["source_id"])
            src_meta = sources.get(sid, {})
            labels = list(row.get("labels") or [])
            non_implicit = [lbl for lbl in labels if not bool(lbl.get("implicit_true", False))]
            has_implicit_only = len(labels) > 0 and len(non_implicit) == 0
            item = RAGTruthItem(
                response_id=str(row["id"]),
                source_id=sid,
                task_type=str(src_meta.get("task_type") or row.get("task_type") or "unknown"),
                model_name=str(row.get("model") or ""),
                quality=str(row.get("quality") or "good"),
                context=format_ragtruth_context(src_meta.get("source_info", "")),
                prompt=str(src_meta.get("prompt") or ""),
                response=str(row.get("response") or ""),
                supported_primary=(len(labels) == 0),
                supported_implicit_ok=(len(non_implicit) == 0),
                has_implicit_true_only=has_implicit_only,
            )
            if str(row.get("split", "")).lower() == "test":
                test_items.append(item)
            else:
                train_items.append(item)
    return train_items, test_items


def balanced_accuracy(y_true: list[bool], y_pred: list[bool]) -> float:
    pos = [(t, p) for t, p in zip(y_true, y_pred, strict=True) if t]
    neg = [(t, p) for t, p in zip(y_true, y_pred, strict=True) if not t]
    tpr = sum(1 for _, p in pos if p) / len(pos) if pos else 0.0
    tnr = sum(1 for _, p in neg if not p) / len(neg) if neg else 0.0
    return 0.5 * (tpr + tnr)


def cluster_bootstrap_metric(
    cluster_rows: dict[str, list[Any]],
    metric_fn: Any,
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute point estimate and 95% percentile bootstrap CI resampling whole clusters."""
    all_rows = [r for cid in sorted(cluster_rows) for r in cluster_rows[cid]]
    point = float(metric_fn(all_rows))
    cids = sorted(cluster_rows.keys())
    k = len(cids)
    if k <= 1:
        return point, point, point
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        sample_cids = [cids[rng.randrange(k)] for _ in range(k)]
        boot_rows = [r for cid in sample_cids for r in cluster_rows[cid]]
        vals.append(float(metric_fn(boot_rows)))
    vals.sort()
    lo = vals[int(0.025 * n_boot)]
    hi = vals[min(n_boot - 1, int(0.975 * n_boot))]
    return round(point, 4), round(lo, 4), round(hi, 4)


def random_escalation_verdict(low: float, high: float) -> str:
    """Protocol Rule 3: strictly non-overlapping Win / Loss / Unclear verdict."""
    if low > 0.0:
        return "Win"
    if high < 0.0:
        return "Loss"
    return "Unclear"


def dual_rate_random_ragtruth_control(
    t15_preds: list[bool],
    small_preds: list[bool],
    large_preds: list[bool],
    y_true: list[bool],
    t15_sec: float,
    small_sec_per_item: list[float],
    large_sec_per_item: list[float],
    *,
    r1_rate: float,
    r2_rate: float,
    n_draws: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate Dual-Rate Random Escalation matching BOTH r1 (T1.5->3B) and r2 (3B->7B)."""
    n = len(y_true)
    k1 = max(0, min(n, round(r1_rate * n)))
    k2 = max(0, min(k1, round(r2_rate * n)))
    rng = random.Random(seed)
    bals: list[float] = []
    gpu_secs: list[float] = []
    idx_all = list(range(n))

    for _ in range(n_draws):
        esc1 = set(rng.sample(idx_all, k1)) if k1 > 0 else set()
        esc2 = set(rng.sample(sorted(esc1), k2)) if k2 > 0 else set()
        preds: list[bool] = []
        cost = t15_sec
        for i in range(n):
            if i in esc2:
                preds.append(large_preds[i])
                cost += small_sec_per_item[i] + large_sec_per_item[i]
            elif i in esc1:
                preds.append(small_preds[i])
                cost += small_sec_per_item[i]
            else:
                preds.append(t15_preds[i])
        bals.append(balanced_accuracy(y_true, preds))
        gpu_secs.append(cost)

    bals.sort()
    mean_bal = sum(bals) / len(bals)
    mean_sec = sum(gpu_secs) / len(gpu_secs)
    return {
        "r1_rate": round(k1 / n, 4) if n else 0.0,
        "r2_rate": round(k2 / n, 4) if n else 0.0,
        "balanced_accuracy_mean": round(mean_bal, 4),
        "balanced_accuracy_p05": round(bals[int(0.05 * n_draws)], 4),
        "balanced_accuracy_p95": round(bals[min(n_draws - 1, int(0.95 * n_draws))], 4),
        "gpu_seconds_mean": round(mean_sec, 2),
    }


def _judge_precision_setup() -> tuple[str, bool]:
    """Select uniform precision across ALL LLM judges: fp16 on >=26GB VRAM (e.g. T4 x2), else uniform 4-bit."""
    import torch

    if not torch.cuda.is_available():
        return "fp32_cpu", False
    total_gb = sum(
        torch.cuda.get_device_properties(i).total_memory / (1024**3)
        for i in range(torch.cuda.device_count())
    )
    if total_gb >= 26.0:
        return "fp16_uniform", False
    return "4bit_nf4_uniform", True


def _estimate_fp16_gb(config: Any) -> float:
    """Estimate FP16 weight footprint in GiB from HF AutoConfig."""
    vocab = int(getattr(config, "vocab_size", 152000))
    hidden = int(getattr(config, "hidden_size", 2048))
    layers = int(getattr(config, "num_hidden_layers", 24))
    inter = int(getattr(config, "intermediate_size", hidden * 4))
    n_heads = int(getattr(config, "num_attention_heads", 16))
    n_kv = int(getattr(config, "num_key_value_heads", n_heads))
    head_dim = int(getattr(config, "head_dim", hidden // max(1, n_heads)))
    tied = bool(getattr(config, "tie_word_embeddings", False))
    emb_params = vocab * hidden * (1 if tied else 2)
    attn_params = layers * (2 * hidden * hidden + 2 * hidden * n_kv * head_dim)
    mlp_params = layers * (3 * hidden * inter)
    total_params = emb_params + attn_params + mlp_params
    return round((total_params * 2) / (1024**3), 3)


def cuda_peak_per_gpu() -> list[float]:
    """Return per-GPU peak allocated memory in GiB across all visible CUDA devices."""
    import torch

    if not torch.cuda.is_available():
        return []
    return [round(torch.cuda.max_memory_allocated(i) / (1024**3), 3) for i in range(torch.cuda.device_count())]


class UniformQwenJudge:
    """Loaded Qwen2.5 judge extracting verdict and first-differing-token logit margin."""

    def __init__(self, model_id: str, precision_mode: str, use_4bit: bool) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.precision_mode = precision_mode
        self.placement_mode = "cpu"
        self.tok: Any = AutoTokenizer.from_pretrained(model_id)
        cfg: Any = AutoConfig.from_pretrained(model_id)
        self.est_fp16_gb = _estimate_fp16_gb(cfg)
        kwargs: dict[str, Any] = {}
        if torch.cuda.is_available():
            gpu0_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if use_4bit:
                from transformers import BitsAndBytesConfig

                bnb_cls: Any = BitsAndBytesConfig
                kwargs["device_map"] = "auto"
                self.placement_mode = "4bit_auto"
                kwargs["quantization_config"] = bnb_cls(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
            else:
                kwargs["torch_dtype"] = torch.float16
                if self.est_fp16_gb + 3.0 <= gpu0_gb:
                    kwargs["device_map"] = {"": 0}
                    self.placement_mode = "single_gpu_0"
                else:
                    kwargs["device_map"] = "auto"
                    self.placement_mode = "multi_gpu_auto"
        self.mod: Any = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        eval_fn: Any = self.mod.eval
        eval_fn()
        raw_dmap = getattr(self.mod, "hf_device_map", None)
        self.device_map_info: dict[str, str] = (
            {str(k): str(v) for k, v in raw_dmap.items()}
            if isinstance(raw_dmap, dict)
            else {"": str(self.mod.device)}
        )
        self.input_device = next(self.mod.parameters()).device

    def warmup(self, n: int = 2) -> None:
        """Run untimed warmup passes to initialize CUDA kernels/caches cleanly."""
        import torch

        for _ in range(n):
            self.judge_pair(
                "Warmup check: Which answer correctly states 2 + 2 = 4?",
                "The sum of 2 + 2 is 4.",
                "The sum of 2 + 2 is 5.",
            )
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)

    def _run_chat(self, system: str, user: str, choice_tokens: tuple[str, str], max_new_tokens: int = 16) -> dict[str, Any]:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        tok_inputs = self.tok(prompt, return_tensors="pt", truncation=False)
        in_tok = int(tok_inputs["input_ids"].shape[-1])
        model_ctx = int(getattr(self.mod.config, "max_position_embeddings", 32768))
        max_prompt_tokens = min(max(1024, model_ctx - max_new_tokens), 16384)
        if in_tok > max_prompt_tokens:
            raise RuntimeError(
                f"Prompt length {in_tok} tokens exceeds max_prompt_tokens={max_prompt_tokens} "
                f"for {self.model_id}; refusing silent truncation."
            )
        import torch

        inputs = tok_inputs.to(self.input_device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.mod.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        gpu_s = time.perf_counter() - t0
        gen_ids = out.sequences[0][in_tok:]
        out_tok = int(gen_ids.shape[-1])
        text = self.tok.decode(gen_ids, skip_special_tokens=True).strip()

        # Token-level logit probability at the first differing token of the binary verdict labels
        tok_a_id, tok_b_id = first_differing_token_ids(self.tok, choice_tokens[0], choice_tokens[1])
        logit_conf = 0.50
        verdict_token_found = False
        for step_idx, gid in enumerate(gen_ids.tolist()):
            if gid in {tok_a_id, tok_b_id} and step_idx < len(out.scores):
                step_logits = out.scores[step_idx][0]
                la = float(step_logits[tok_a_id].item())
                lb = float(step_logits[tok_b_id].item())
                m = max(la, lb)
                pa = math.exp(la - m) / (math.exp(la - m) + math.exp(lb - m))
                logit_conf = max(pa, 1.0 - pa)
                verdict_token_found = True
                break

        return {
            "raw": text,
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "gpu_seconds": gpu_s,
            "logit_conf": round(logit_conf, 4),
            "compared_token_ids": [tok_a_id, tok_b_id],
            "verdict_token_found": verdict_token_found,
        }

    def judge_pair(self, question: str, resp_1: str, resp_2: str) -> dict[str, Any]:
        sys_msg = (
            "You are an impartial evaluator comparing two candidate responses (FIRST and SECOND) strictly for correctness against the question. "
            "Do NOT solve or answer the question yourself; only judge which candidate response is more correct. "
            'Output ONLY valid JSON: {"verdict": "FIRST"} or {"verdict": "SECOND"} with no explanation.'
        )
        usr_msg = f"QUESTION:\n{question}\n\nFIRST RESPONSE:\n{resp_1}\n\nSECOND RESPONSE:\n{resp_2}"
        res = self._run_chat(sys_msg, usr_msg, ("FIRST", "SECOND"), max_new_tokens=16)
        winner, json_conf = parse_pairwise_verdict(res["raw"])
        return {**res, "winner": winner, "json_conf": json_conf}

    def judge_ragtruth(self, context: str, prompt: str, response: str) -> dict[str, Any]:
        sys_msg = (
            "Decide whether EVERY claim in RESPONSE is directly supported by SOURCE CONTEXT without fabrication or unsupported extrapolation. "
            'Output ONLY valid JSON: {"verdict": "SUPPORTED"} or {"verdict": "UNSUPPORTED"} with no explanation.'
        )
        usr_msg = f"SOURCE CONTEXT:\n{context}\n\nTASK PROMPT:\n{prompt}\n\nRESPONSE:\n{response}"
        res = self._run_chat(sys_msg, usr_msg, ("SUPPORTED", "UNSUPPORTED"), max_new_tokens=16)
        supported, json_conf = parse_grounding_verdict(res["raw"])
        return {**res, "supported": supported, "json_conf": json_conf}


def score_deberta_ragtruth(items: list[RAGTruthItem], *, batch_size: int = 32) -> list[dict[str, Any]]:
    """Run DeBERTa NLI with 300-token sliding windows + sentence min/max aggregation."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    try:
        tok: Any = AutoTokenizer.from_pretrained(DEBERTA_ID, local_files_only=True)
        mod: Any = AutoModelForSequenceClassification.from_pretrained(DEBERTA_ID, local_files_only=True)
    except OSError:
        tok = AutoTokenizer.from_pretrained(DEBERTA_ID)
        mod = AutoModelForSequenceClassification.from_pretrained(DEBERTA_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mod.to(device).eval()

    id2label = getattr(mod.config, "id2label", {}) or {}
    e_idx = next((int(i) for i, lbl in id2label.items() if "entail" in str(lbl).lower()), 1)
    c_idx = next((int(i) for i, lbl in id2label.items() if "contra" in str(lbl).lower()), 0)
    n_idx = next((int(i) for i, lbl in id2label.items() if "neut" in str(lbl).lower()), 2)

    out_rows: list[dict[str, Any]] = []
    for it in items:
        t0 = time.perf_counter()
        passages = chunk_tokens_with_tokenizer(tok, it.context, max_chunk_tokens=300, stride=64)
        sents = split_sentences(it.response)
        pairs_p: list[str] = []
        pairs_c: list[str] = []
        sent_idx: list[int] = []
        for j, s in enumerate(sents):
            for p in passages:
                pairs_p.append(p)
                pairs_c.append(s)
                sent_idx.append(j)

        pair_scores: list[tuple[float, float]] = []
        with torch.no_grad():
            for st in range(0, len(pairs_p), batch_size):
                enc = tok(
                    pairs_p[st : st + batch_size],
                    pairs_c[st : st + batch_size],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to(device)
                logits = mod(**enc).logits
                probs = torch.softmax(logits, dim=-1).tolist()
                for pr in probs:
                    sc = float(pr[e_idx]) + 0.5 * float(pr[n_idx])
                    cf = max(float(pr[e_idx]), float(pr[c_idx]))
                    pair_scores.append((sc, cf))

        sent_best_scores: list[float] = []
        sent_best_confs: list[float] = []
        for j in range(len(sents)):
            cand = [pair_scores[idx] for idx, sj in enumerate(sent_idx) if sj == j]
            best_sc, best_cf = max(cand, key=lambda x: x[0])
            sent_best_scores.append(best_sc)
            sent_best_confs.append(best_cf)

        min_score = min(sent_best_scores)
        min_conf = min(sent_best_confs)
        gpu_s = time.perf_counter() - t0
        out_rows.append(
            {
                "response_id": it.response_id,
                "score": round(min_score, 4),
                "confidence": round(min_conf, 4),
                "n_sentences": len(sents),
                "n_passages": len(passages),
                "gpu_seconds": gpu_s,
            }
        )
    return out_rows


def score_minicheck_ragtruth(items: list[RAGTruthItem]) -> list[dict[str, Any]]:
    """Run official MiniCheck-Flan-T5-Large scorer recording per-item GPU seconds."""
    from minicheck.minicheck import MiniCheck  # type: ignore[import-not-found]

    scorer = MiniCheck(model_name=MINICHECK_ID)
    rows: list[dict[str, Any]] = []
    for it in items:
        t0 = time.perf_counter()
        preds, raw_probs, _, _ = scorer.score(docs=[it.context], claims=[it.response])
        gpu_s = time.perf_counter() - t0
        prob = float(raw_probs[0])
        rows.append(
            {
                "response_id": it.response_id,
                "score": round(prob, 4),
                "confidence": round(max(prob, 1.0 - prob), 4),
                "pred": bool(int(preds[0]) == 1),
                "gpu_seconds": gpu_s,
            }
        )
    return rows


def unload_cuda() -> float:
    import gc

    import torch

    peak_gb = 0.0
    if torch.cuda.is_available():
        n_dev = torch.cuda.device_count()
        peak_gb = round(sum(torch.cuda.max_memory_allocated(i) for i in range(n_dev)) / (1024**3), 3)
        for i in range(n_dev):
            torch.cuda.reset_peak_memory_stats(i)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return peak_gb


@dataclass
class CheckpointStore:
    path: Path

    def load(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        out: dict[str, dict[str, Any]] = {}
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    out[str(rec["_key"])] = rec
        return out

    def append(self, key: str, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"_key": key, **payload}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _evaluate_judgebench_dev(
    dev_items: list[JudgeBenchItem],
    out_dir: Path,
    precision_mode: str,
    use_4bit: bool,
) -> dict[str, Any]:
    results_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    peak_vram: dict[str, float] = {}
    peak_vram_per_gpu: dict[str, list[float]] = {}
    device_maps: dict[str, dict[str, str]] = {}
    placement_modes: dict[str, str] = {}

    for label, model_id in (("small", SMALL_JUDGE_ID), ("large", LARGE_JUDGE_ID)):
        ckpt = CheckpointStore(out_dir / f"ckpt_jb_dev_v2_{label}.jsonl")
        done = ckpt.load()
        pending = [it for it in dev_items if it.pair_id not in done]
        if pending:
            judge = UniformQwenJudge(model_id, precision_mode, use_4bit)
            device_maps[model_id] = judge.device_map_info
            placement_modes[model_id] = judge.placement_mode
            judge.warmup(2)
            for it in pending:
                ab = judge.judge_pair(it.question, it.response_a, it.response_b)
                ba = judge.judge_pair(it.question, it.response_b, it.response_a)
                expected_ab = "FIRST" if it.gold == "A" else "SECOND"
                expected_ba = "SECOND" if it.gold == "A" else "FIRST"
                ab_ok = (ab["winner"] == expected_ab)
                ba_ok = (ba["winner"] == expected_ba)
                rec = {
                    "pair_id": it.pair_id,
                    "question_cluster": it.question_cluster,
                    "gold": it.gold,
                    "ab": ab,
                    "ba": ba,
                    "ab_correct": ab_ok,
                    "ba_correct": ba_ok,
                    "both_correct": bool(ab_ok and ba_ok),
                    "min_logit_conf": min(ab["logit_conf"], ba["logit_conf"]),
                    "min_json_conf": min(ab["json_conf"], ba["json_conf"]),
                    "gpu_seconds": round(ab["gpu_seconds"] + ba["gpu_seconds"], 4),
                }
                ckpt.append(it.pair_id, rec)
                done[it.pair_id] = {"_key": it.pair_id, **rec}
            peak_vram_per_gpu[model_id] = cuda_peak_per_gpu()
            del judge
        peak_vram[model_id] = unload_cuda()
        results_by_model[label] = done

    clusters_small: dict[str, list[dict[str, Any]]] = defaultdict(list)
    clusters_large: dict[str, list[dict[str, Any]]] = defaultdict(list)
    clusters_paired: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for it in dev_items:
        rs = results_by_model["small"][it.pair_id]
        rl = results_by_model["large"][it.pair_id]
        clusters_small[it.question_cluster].append(rs)
        clusters_large[it.question_cluster].append(rl)
        clusters_paired[it.question_cluster].append((rs, rl))

    large_both = cluster_bootstrap_metric(
        clusters_large, lambda rows: sum(1 for r in rows if r["both_correct"]) / len(rows)
    )
    large_ab = cluster_bootstrap_metric(
        clusters_large, lambda rows: sum(1 for r in rows if r["ab_correct"]) / len(rows)
    )
    large_ba = cluster_bootstrap_metric(
        clusters_large, lambda rows: sum(1 for r in rows if r["ba_correct"]) / len(rows)
    )
    small_both = cluster_bootstrap_metric(
        clusters_small, lambda rows: sum(1 for r in rows if r["both_correct"]) / len(rows)
    )
    diff_ls = cluster_bootstrap_metric(
        clusters_paired,
        lambda pairs: (
            sum(1 for _, lg in pairs if lg["both_correct"]) / len(pairs)
            - sum(1 for sm, _ in pairs if sm["both_correct"]) / len(pairs)
        ),
    )

    competence_pass = large_both[1] > 0.25
    large_beats_small = diff_ls[0] > 0.0 and diff_ls[2] > 0.0
    gate_status = "PASS"
    stop_reason: str | None = None
    if not competence_pass:
        gate_status = "STOP_BELOW_CHANCE"
        stop_reason = "No Verdict (Dev Baseline Below 25% Symmetry Competence)"
    elif not large_beats_small:
        gate_status = "STOP_ESCALATION_USELESS"
        stop_reason = "escalation can't help with these models"

    s_sec = sum(results_by_model["small"][it.pair_id]["gpu_seconds"] for it in dev_items)
    l_sec = sum(results_by_model["large"][it.pair_id]["gpu_seconds"] for it in dev_items)

    # Tune confidence threshold on Dev ONLY if gate passed
    tuned_conf = 0.75
    kalpa_r = 0.0
    kalpa_sec = s_sec
    meets_cost_target = False
    random_ctrl: dict[str, Any] = {}
    kalpa_both = small_both
    verdict_vs_rand = "NotRun"

    if gate_status == "PASS":
        candidates: list[dict[str, Any]] = []
        for cand_thr in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
            k_sec_c = 0.0
            esc_c = 0
            correct_c = 0
            for it in dev_items:
                rs = results_by_model["small"][it.pair_id]
                rl = results_by_model["large"][it.pair_id]
                k_sec_c += rs["gpu_seconds"]
                if rs["min_logit_conf"] < cand_thr:
                    esc_c += 1
                    k_sec_c += rl["gpu_seconds"]
                    correct_c += int(rl["both_correct"])
                else:
                    correct_c += int(rs["both_correct"])
            candidates.append(
                {
                    "thr": cand_thr,
                    "acc": correct_c / len(dev_items),
                    "sec": k_sec_c,
                    "r": esc_c / len(dev_items),
                    "under_budget": k_sec_c <= 0.75 * l_sec,
                }
            )
        feasible = [c for c in candidates if c["under_budget"]]
        chosen = (
            max(feasible, key=lambda c: (c["acc"], -c["sec"]))
            if feasible
            else max(candidates, key=lambda c: (c["acc"], -c["sec"]))
        )
        tuned_conf = float(chosen["thr"])
        kalpa_r = float(chosen["r"])
        kalpa_sec = float(chosen["sec"])
        meets_cost_target = bool(chosen["under_budget"])

        clusters_k: dict[str, list[dict[str, Any]]] = defaultdict(list)
        clusters_kvrand: dict[str, list[tuple[bool, bool, bool]]] = defaultdict(list)
        for it in dev_items:
            rs = results_by_model["small"][it.pair_id]
            rl = results_by_model["large"][it.pair_id]
            esc = rs["min_logit_conf"] < tuned_conf
            k_ok = bool(rl["both_correct"]) if esc else bool(rs["both_correct"])
            clusters_k[it.question_cluster].append({"k_ok": k_ok})
            clusters_kvrand[it.question_cluster].append((k_ok, bool(rs["both_correct"]), bool(rl["both_correct"])))

        kalpa_both = cluster_bootstrap_metric(clusters_k, lambda rows: sum(1 for r in rows if r["k_ok"]) / len(rows))
        # Exact expected random escalation per cluster at rate kalpa_r
        diff_rand = cluster_bootstrap_metric(
            clusters_kvrand,
            lambda rows: (
                sum(1 for k_ok, _, _ in rows if k_ok) / len(rows)
                - sum((1.0 - kalpa_r) * s_ok + kalpa_r * l_ok for _, s_ok, l_ok in rows) / len(rows)
            ),
        )
        verdict_vs_rand = random_escalation_verdict(diff_rand[1], diff_rand[2])
        random_ctrl = {
            "escalation_rate": round(kalpa_r, 4),
            "expected_acc_minus_rand_ci": diff_rand,
            "verdict": verdict_vs_rand,
            "meets_75pct_gpu_sec_budget": meets_cost_target,
        }

    # Compute token throughput, max prompt tokens, and parse failure telemetry per judge
    jb_telemetry: dict[str, dict[str, Any]] = {}
    for label, model_id in (("small", SMALL_JUDGE_ID), ("large", LARGE_JUDGE_ID)):
        rows = [results_by_model[label][it.pair_id] for it in dev_items]
        in_toks = sum(r["ab"]["prompt_tokens"] + r["ba"]["prompt_tokens"] for r in rows)
        out_toks = sum(r["ab"]["completion_tokens"] + r["ba"]["completion_tokens"] for r in rows)
        max_in_tok = max((max(r["ab"]["prompt_tokens"], r["ba"]["prompt_tokens"]) for r in rows), default=0)
        tot_s = sum(r["gpu_seconds"] for r in rows)
        pfail_ab = sum(1 for r in rows if r["ab"].get("winner") is None)
        pfail_ba = sum(1 for r in rows if r["ba"].get("winner") is None)
        vtok_found = sum(int(bool(r["ab"].get("verdict_token_found"))) + int(bool(r["ba"].get("verdict_token_found"))) for r in rows)
        jb_telemetry[label] = {
            "model_id": model_id,
            "placement_mode": placement_modes.get(model_id, "resumed"),
            "hf_device_map": device_maps.get(model_id, {}),
            "peak_vram_per_gpu_gb": peak_vram_per_gpu.get(model_id, []),
            "prompt_tokens_total": in_toks,
            "completion_tokens_total": out_toks,
            "max_prompt_tokens": max_in_tok,
            "completion_tokens_per_sec": round(out_toks / tot_s, 2) if tot_s > 0 else 0.0,
            "total_tokens_per_sec": round((in_toks + out_toks) / tot_s, 2) if tot_s > 0 else 0.0,
            "parse_failures_ab": pfail_ab,
            "parse_failures_ba": pfail_ba,
            "verdict_token_found_calls": vtok_found,
        }

    # Project 95% half-width on full ~500 test pairs (~423 clusters vs len(clusters_large))
    c_dev = len(clusters_large)
    half_dev = 0.5 * (large_both[2] - large_both[1])
    proj_half_test = round(half_dev * math.sqrt(c_dev / 423.0), 4) if c_dev > 0 else 0.0

    return {
        "track": "JudgeBench",
        "dev_pairs": len(dev_items),
        "dev_clusters": c_dev,
        "precision": precision_mode,
        "peak_vram_gb": peak_vram,
        "judge_telemetry": jb_telemetry,
        "gate_status": gate_status,
        "stop_reason": stop_reason,
        "large_both_ci": large_both,
        "large_ab_ci": large_ab,
        "large_ba_ci": large_ba,
        "small_both_ci": small_both,
        "large_minus_small_ci": diff_ls,
        "seconds_per_pair": {
            "small_3b": round(s_sec / len(dev_items), 3),
            "large_7b": round(l_sec / len(dev_items), 3),
            "kalpa": round(kalpa_sec / len(dev_items), 3),
        },
        "total_gpu_seconds": round(s_sec + l_sec, 2),
        "tuned_threshold_logit_conf": tuned_conf,
        "escalation_rate_r": round(kalpa_r, 4),
        "kalpa_dev_both_ci": kalpa_both,
        "random_control": random_ctrl,
        "projected_full_test_half_width_95": proj_half_test,
    }


def _evaluate_ragtruth_dev(
    dev_items: list[RAGTruthItem],
    out_dir: Path,
    precision_mode: str,
    use_4bit: bool,
) -> dict[str, Any]:
    quality_counts = dict(Counter(it.quality for it in dev_items))
    implicit_only_count = sum(1 for it in dev_items if it.has_implicit_true_only)
    clean_items = [it for it in dev_items if it.quality == "good"]

    peak_vram: dict[str, float] = {}

    # 1. Tier 1.5 local verifiers (run on ALL dev_items for both clean & robustness cohorts)
    deb_ckpt = CheckpointStore(out_dir / "ckpt_rt_dev_deberta.jsonl")
    deb_done = deb_ckpt.load()
    if len(deb_done) < len(dev_items):
        deb_rows = score_deberta_ragtruth([it for it in dev_items if it.response_id not in deb_done])
        for r in deb_rows:
            deb_ckpt.append(r["response_id"], r)
            deb_done[r["response_id"]] = {"_key": r["response_id"], **r}
    peak_vram[DEBERTA_ID] = unload_cuda()

    mc_ckpt = CheckpointStore(out_dir / "ckpt_rt_dev_minicheck.jsonl")
    mc_done = mc_ckpt.load()
    if len(mc_done) < len(dev_items):
        mc_rows = score_minicheck_ragtruth([it for it in dev_items if it.response_id not in mc_done])
        for r in mc_rows:
            mc_ckpt.append(r["response_id"], r)
            mc_done[r["response_id"]] = {"_key": r["response_id"], **r}
    peak_vram[MINICHECK_ID] = unload_cuda()

    # 2. Small (3B) & Large (7B) LLM Judges
    llm_done: dict[str, dict[str, dict[str, Any]]] = {}
    for label, model_id in (("small", SMALL_JUDGE_ID), ("large", LARGE_JUDGE_ID)):
        ckpt = CheckpointStore(out_dir / f"ckpt_rt_dev_{label}.jsonl")
        done = ckpt.load()
        pending = [it for it in dev_items if it.response_id not in done]
        if pending:
            judge = UniformQwenJudge(model_id, precision_mode, use_4bit)
            for it in pending:
                res = judge.judge_ragtruth(it.context, it.prompt, it.response)
                pred_sup = bool(res["supported"]) if res["supported"] is not None else False
                rec = {
                    "response_id": it.response_id,
                    "source_id": it.source_id,
                    "supported_pred": pred_sup,
                    "parsed": res["supported"] is not None,
                    "logit_conf": res["logit_conf"],
                    "json_conf": res["json_conf"],
                    "gpu_seconds": round(res["gpu_seconds"], 4),
                }
                ckpt.append(it.response_id, rec)
                done[it.response_id] = {"_key": it.response_id, **rec}
            del judge
        peak_vram[model_id] = unload_cuda()
        llm_done[label] = done

    # Compute Dev Gates on clean_items (quality == "good") using source_id cluster bootstrap
    clusters_clean: dict[str, list[tuple[RAGTruthItem, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for it in clean_items:
        clusters_clean[it.source_id].append(
            (it, llm_done["small"][it.response_id], llm_done["large"][it.response_id])
        )

    large_bal = cluster_bootstrap_metric(
        clusters_clean,
        lambda rows: balanced_accuracy(
            [it.supported_primary for it, _, _ in rows],
            [bool(rl["supported_pred"]) for _, _, rl in rows],
        ),
    )
    small_bal = cluster_bootstrap_metric(
        clusters_clean,
        lambda rows: balanced_accuracy(
            [it.supported_primary for it, _, _ in rows],
            [bool(rs["supported_pred"]) for _, rs, _ in rows],
        ),
    )
    diff_ls = cluster_bootstrap_metric(
        clusters_clean,
        lambda rows: (
            balanced_accuracy(
                [it.supported_primary for it, _, _ in rows],
                [bool(rl["supported_pred"]) for _, _, rl in rows],
            )
            - balanced_accuracy(
                [it.supported_primary for it, _, _ in rows],
                [bool(rs["supported_pred"]) for _, rs, _ in rows],
            )
        ),
    )

    gate_status = "PASS"
    stop_reason: str | None = None
    if large_bal[1] <= 0.55:
        gate_status = "STOP_BELOW_CHANCE"
        stop_reason = "No Verdict (Dev Baseline Below 55% Balanced Accuracy Competence)"
    elif not (diff_ls[0] > 0.0 and diff_ls[2] > 0.0):
        gate_status = "STOP_ESCALATION_USELESS"
        stop_reason = "escalation can't help with these models"

    deb_sec = sum(deb_done[it.response_id]["gpu_seconds"] for it in clean_items)
    mc_sec = sum(mc_done[it.response_id]["gpu_seconds"] for it in clean_items)
    s_sec = sum(llm_done["small"][it.response_id]["gpu_seconds"] for it in clean_items)
    l_sec = sum(llm_done["large"][it.response_id]["gpu_seconds"] for it in clean_items)

    # Standalone local thresholds & Kalpa Hybrid thresholds (tuned on Dev ONLY if gate passed)
    tuned_thresholds: dict[str, Any] = {}
    if gate_status == "PASS":
        for name, t15_map, base_sec in (
            ("kalpa_deberta", deb_done, deb_sec),
            ("kalpa_minicheck", mc_done, mc_sec),
        ):
            best_cfg = {"low": 0.35, "high": 0.75, "t15_conf": 0.60, "t2_conf": 0.75}
            best_bal = -1.0
            best_stats: dict[str, Any] = {}
            y_true = [it.supported_primary for it in clean_items]
            small_preds = [bool(llm_done["small"][it.response_id]["supported_pred"]) for it in clean_items]
            large_preds = [bool(llm_done["large"][it.response_id]["supported_pred"]) for it in clean_items]
            s_times = [float(llm_done["small"][it.response_id]["gpu_seconds"]) for it in clean_items]
            l_times = [float(llm_done["large"][it.response_id]["gpu_seconds"]) for it in clean_items]

            for low in (0.25, 0.35, 0.45):
                for high in (0.65, 0.75, 0.85):
                    for t15_c in (0.55, 0.65, 0.75):
                        for t2_c in (0.60, 0.70, 0.80, 0.90):
                            preds: list[bool] = []
                            sec = base_sec
                            esc1 = 0
                            esc2 = 0
                            for idx, it in enumerate(clean_items):
                                r15 = t15_map[it.response_id]
                                decisive15 = (r15["confidence"] >= t15_c) and (
                                    r15["score"] >= high or r15["score"] <= low
                                )
                                if decisive15:
                                    preds.append(r15["score"] >= 0.5)
                                else:
                                    esc1 += 1
                                    rs = llm_done["small"][it.response_id]
                                    sec += s_times[idx]
                                    if rs["logit_conf"] < t2_c:
                                        esc2 += 1
                                        sec += l_times[idx]
                                        preds.append(large_preds[idx])
                                    else:
                                        preds.append(small_preds[idx])
                            if sec <= 0.60 * l_sec:
                                bal = balanced_accuracy(y_true, preds)
                                if bal > best_bal:
                                    best_bal = bal
                                    r1 = esc1 / len(clean_items)
                                    r2 = esc2 / len(clean_items)
                                    best_cfg = {
                                        "low": low,
                                        "high": high,
                                        "t15_conf": t15_c,
                                        "t2_conf": t2_c,
                                    }
                                    t15_only = [t15_map[it.response_id]["score"] >= 0.5 for it in clean_items]
                                    rand_ctrl = dual_rate_random_ragtruth_control(
                                        t15_only,
                                        small_preds,
                                        large_preds,
                                        y_true,
                                        base_sec,
                                        s_times,
                                        l_times,
                                        r1_rate=r1,
                                        r2_rate=r2,
                                    )
                                    best_stats = {
                                        "balanced_accuracy": round(bal, 4),
                                        "gpu_seconds": round(sec, 2),
                                        "r1_rate": round(r1, 4),
                                        "r2_rate": round(r2, 4),
                                        "dual_rate_random_control": rand_ctrl,
                                    }
            tuned_thresholds[name] = {"params": best_cfg, "dev_perf": best_stats}

    c_dev = len(clusters_clean)
    half_dev = 0.5 * (large_bal[2] - large_bal[1])
    proj_half_test = round(half_dev * math.sqrt(c_dev / 225.0), 4) if c_dev > 0 else 0.0

    # Secondary robustness & implicit_true sensitivity on Dev
    all_bal_large = round(
        balanced_accuracy(
            [it.supported_primary for it in dev_items],
            [bool(llm_done["large"][it.response_id]["supported_pred"]) for it in dev_items],
        ),
        4,
    )
    impl_ok_bal_large = round(
        balanced_accuracy(
            [it.supported_implicit_ok for it in clean_items],
            [bool(llm_done["large"][it.response_id]["supported_pred"]) for it in clean_items],
        ),
        4,
    )

    n_clean = max(1, len(clean_items))
    return {
        "track": "RAGTruth",
        "dev_docs": c_dev,
        "dev_rows_total": len(dev_items),
        "dev_rows_clean": len(clean_items),
        "quality_counts": quality_counts,
        "implicit_true_only_count": implicit_only_count,
        "robustness_large_bal_acc_all_quality": all_bal_large,
        "sensitivity_large_bal_acc_implicit_ok": impl_ok_bal_large,
        "precision": precision_mode,
        "peak_vram_gb": peak_vram,
        "gate_status": gate_status,
        "stop_reason": stop_reason,
        "large_bal_acc_ci": large_bal,
        "small_bal_acc_ci": small_bal,
        "large_minus_small_ci": diff_ls,
        "seconds_per_item": {
            "deberta": round(deb_sec / n_clean, 3),
            "minicheck": round(mc_sec / n_clean, 3),
            "small_3b": round(s_sec / n_clean, 3),
            "large_7b": round(l_sec / n_clean, 3),
        },
        "total_gpu_seconds": round(deb_sec + mc_sec + s_sec + l_sec, 2),
        "tuned_kalpa_variants": tuned_thresholds,
        "projected_full_test_half_width_95": proj_half_test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-registered JudgeBench & RAGTruth runner.")
    parser.add_argument("--phase", choices=["dev"], default="dev", help="Only Dev phase is unlocked until Test sign-off.")
    parser.add_argument("--track", choices=["both", "judgebench", "ragtruth"], default="both")
    parser.add_argument("--max-dev-items", type=int, default=0, help="Optional small cap for smoke tests (0=full Dev).")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("benchmarks/results/public_dev"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "hf_data_cache"
    precision_mode, use_4bit = _judge_precision_setup()
    t0 = time.perf_counter()

    summary: dict[str, Any] = {
        "phase": "dev",
        "precision_mode": precision_mode,
        "protocol_sha256": hashlib.sha256(
            Path(__file__).with_name("PROTOCOL.md").read_bytes()
        ).hexdigest()
        if Path(__file__).with_name("PROTOCOL.md").exists()
        else "kaggle",
    }

    if args.track in {"both", "judgebench"}:
        all_jb = download_judgebench(cache_dir=cache_dir)
        dev_jb, _test_jb_unused = partition_judgebench_items(all_jb, target_dev_pairs=120, seed=42)
        del _test_jb_unused
        if args.max_dev_items > 0:
            dev_jb = dev_jb[: args.max_dev_items]
        summary["judgebench"] = _evaluate_judgebench_dev(dev_jb, args.out_dir, precision_mode, use_4bit)

    if args.track in {"both", "ragtruth"}:
        tr_pool, te_pool_unused = download_ragtruth(cache_dir=cache_dir)
        dev_rt, _test_rt_unused = partition_ragtruth_items(tr_pool, te_pool_unused, dev_docs_per_task=12, seed=42)
        del te_pool_unused, _test_rt_unused
        if args.max_dev_items > 0:
            dev_rt = dev_rt[: args.max_dev_items]
        summary["ragtruth"] = _evaluate_ragtruth_dev(dev_rt, args.out_dir, precision_mode, use_4bit)

    summary["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
    thresholds_payload = {
        "judgebench_logit_conf": summary.get("judgebench", {}).get("tuned_threshold_logit_conf"),
        "ragtruth_variants": summary.get("ragtruth", {}).get("tuned_kalpa_variants"),
        "precision_mode": precision_mode,
    }
    thr_bytes = json.dumps(thresholds_payload, indent=2, sort_keys=True).encode("utf-8")
    summary["thresholds_sha256"] = hashlib.sha256(thr_bytes).hexdigest()

    (args.out_dir / "dev_thresholds.json").write_bytes(thr_bytes)
    (args.out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
