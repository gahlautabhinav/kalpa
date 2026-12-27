# Public Human/Gold-Labeled Benchmark Results (Dev Splits Only)

> **Bottom Line:** **On these two public sets, with Qwen2.5 3B and 7B giving verdict-only answers, we found no evidence that cheap-first judging keeps accuracy.**

Under the pre-registered rules in [`benchmarks/PROTOCOL.md`](PROTOCOL.md), **both** Track A (`JudgeBench` Dev) and Track B (`RAGTruth` Dev) hit the pre-specified Dev Competence Gate stop (`STOP_BELOW_CHANCE`). **Neither test split was opened, scored, or printed.** No judge models were swapped to chase a pass, and no further runs will be launched under this protocol.

All tables and counts below can be reproduced offline from the text-free sanitized per-item records under [`benchmarks/data/`](data/) by running:

```powershell
.venv\Scripts\python.exe benchmarks/rebuild_results.py
```

---

## Hardware, Precision & Cost Measure

- **Hardware:** Private Kaggle `NvidiaTeslaT4` (`T4 x2`, `14.74 GiB` usable per GPU), uniform `torch.float16` across both LLM judges (`fp16_uniform`).
- **GPU Placement:** In JudgeBench v2, `Qwen/Qwen2.5-3B-Instruct` ran on a single GPU (`cuda:0`, peak `7.407 GB`), while `Qwen/Qwen2.5-7B-Instruct` was split across both T4 GPUs via `device_map="auto"` (`9.858 GB` on GPU 0 + `9.832 GB` on GPU 1 = `19.690 GB`). Two untimed warmup calls ran before timing.
- **Cost Measure (Pre-Registered):** Wall-clock **elapsed seconds** of judge inference (`elapsed_seconds`, not multiplied by GPU count), comparing Kalpa against a **`<= 75%` of `Large 7B` elapsed seconds** ceiling on JudgeBench.

---

## Track A — JudgeBench Dev (`120` pairs, `90` unique question clusters, `seed = 42`)

### Summary Across Both Dev Runs

| Run | Model | Both-Order Acc (Count, 95% Cluster CI) | `(A, B)` Order (95% CI) | `(B, A)` Order (95% CI) | Parse Failures | Elapsed Sec (`s/pair`) | Gate Status |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| Run 1 (`55a8a91`, **Superseded**) | `Qwen/Qwen2.5-7B-Instruct` | `44/120` (`36.67%`, `[27.87%, 45.53%]`) | `70/120` (`58.33%`, `[49.59%, 66.95%]`) | `72/120` (`60.00%`, `[51.64%, 68.03%]`) | `1/240` | `1306.16s` (`10.885s`) | `PASS` (superseded by harness faults) |
| Run 1 (`55a8a91`, **Superseded**) | `Qwen/Qwen2.5-3B-Instruct` | `24/120` (`20.00%`, `[12.82%, 27.97%]`) | `58/120` (`48.33%`, `[38.71%, 58.12%]`) | `50/120` (`41.67%`, `[32.50%, 51.26%]`) | `47/240` (`22` AB + `25` BA) | `1060.14s` (`8.835s`) | Failed `<=75%` elapsed budget (`r=0.80` -> `17.593 s/pair`) |
| **Run 2 (`dev_v2`, Final)** | **`Qwen/Qwen2.5-7B-Instruct`** | **`35/120` (`29.17%`, `[20.97%, 37.39%]`)** | `68/120` (`56.67%`, `[47.46%, 65.83%]`) | `69/120` (`57.50%`, `[48.78%, 66.12%]`) | `6/240` (`3` AB + `3` BA) | `495.02s` (`4.125s`) | **`STOP_BELOW_CHANCE`** (lower CI `20.97% <= 25%`) |
| **Run 2 (`dev_v2`, Final)** | **`Qwen/Qwen2.5-3B-Instruct`** | `4/120` (`3.33%`, `[0.81%, 6.78%]`) | `56/120` (`46.67%`, `[37.07%, 56.41%]`) | `57/120` (`47.50%`, `[38.33%, 56.78%]`) | `18/240` (`10` AB + `8` BA) | `278.33s` (`2.319s`) | `Large - Small = +25.83 pp` (`[+17.07, +34.48]`) |

### Dev v2 Symmetry Breakdown, Throughput & Hypothetical `<= 75%` Sweep

- **Gate 1 (`Large` both-order lower 95% CI > `25%`):** **FAILED** (`20.97% <= 25.00%`). Single-order accuracies were `56.67%` (`[47.46%, 65.83%]`) and `57.50%` (`[48.78%, 66.12%]`) against `50%` chance.
- **Gate 2 (`Large - Small > 0` on point & upper bound):** `+25.83 pp` (`95% CI [+17.07 pp, +34.48 pp]`), passing the difference check; stopped anyway because `Large` failed Gate 1.
- **Observed position counts (cause not tested):** In `dev_v2`, `3B` selected `SECOND` on `105/120` AB calls and `105/120` BA calls (`FIRST`: `5` AB / `7` BA), selecting the same position in both orders on `103/120` (`85.8%`) pairs (`7B`: `62/120` same position; `SECOND` `68/120` AB, `62/120` BA). Why this position bias occurred was not tested experimentally.
- **Token throughput & truncation check:** `max_prompt_tokens = 3,172` (`0` prompts hit the `16,384` fail-fast cap); `3B` ran at `6.97` completion `tok/s` (`1,080.48` total `tok/s`), `7B` at `3.89` completion `tok/s` (`607.49` total `tok/s`). First-differing verdict tokens were extracted on `222/240` (`3B`) and `234/240` (`7B`) calls.
- **Hypothetical `<= 75%` elapsed-second sweep (not enacted due to Gate 1 stop; target `<= 371.26s`):**

| Threshold (`min_logit_conf < thr`) | Escalated Pairs `r` | Both-Order Acc (Count) | Elapsed Sec (`%` of `7B`) | Under `75%` Budget? |
| :---: | :---: | :---: | :---: | :---: |
| `0.55` | `12/120` (`10.0%`) | `7/120` (`5.83%`) | `323.49s` (`65.3%`) | Yes |
| `0.75` | `19/120` (`15.8%`) | `5/120` (`4.17%`) | `344.95s` (`69.7%`) | Yes |
| `0.80`–`0.90` | `24–26/120` (`20.0%–21.7%`) | `8/120` (`6.67%`) | `360.34s–366.18s` (`72.8%–74.0%`) | Yes |
| `0.95` | `29/120` (`24.2%`) | `8/120` (`6.67%`) | `383.22s` (`77.4%`) | No |

---

## Track B — RAGTruth Dev (`36` docs / `216` total rows, `213` clean rows)

Track B was halted after Run 1 (`STOP_BELOW_CHANCE`) per `PROTOCOL.md` with no second run and no judge swap.

| Method | Clean `n=213` Bal Acc (95% Doc-Cluster CI) | Unsupported Caught (`n=93`) | Supported Kept (`n=120`) | Elapsed Sec (`s/item`) | Gate / Role |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`Qwen/Qwen2.5-7B-Instruct`** | **`55.09%` (`[50.72%, 60.00%]`)** | `18/93` | `109/120` | `1219.61s` (`5.726s`) | **`STOP_BELOW_CHANCE`** (lower CI `50.72% <= 55%`) |
| `Qwen/Qwen2.5-3B-Instruct` | `54.23%` (`[47.07%, 61.57%]`) | — | — | `1031.39s` (`4.842s`) | `Large - Small = +0.86 pp` (`[-7.65, +9.95]`) |
| `MiniCheck-Flan-T5-Large` | `69.66%` (`[62.46%, 75.90%]`) | `73/93` | — | `102.28s` (`0.480s`) | Standalone local verifier reference |
| `DeBERTa-v3-small` (`300`-tok window) | `55.67%` (`[50.34%, 61.36%]`) | `71/93` | — | `77.74s` (`0.365s`) | Standalone local NLI reference |

- **Quality & label sensitivity (`Large 7B`):** `quality` counts across the `216` Dev rows were `good = 213`, `incorrect_refusal = 3`, `truncated = 0`, with `7` `implicit_true`-only rows. Robustness check including `incorrect_refusal` (`n=216`): **`53.99%`**. Sensitivity check treating `implicit_true`-only spans as supported (`n=213`): **`55.16%`**.

---

## Verified Harness Faults Audited & Fixed

1. **RAGTruth `logit_conf == 0.50` in all `432/432` LLM judge calls (Run 1):** Under Qwen2.5's BPE tokenizer, `SUPPORTED` encodes to `[50, 61140]` (`["S", "UPPORTED"]`) and `UNSUPPORTED` encodes to `[88673, 61140]` (`["UNS", "UPPORTED"]`). Indexing `[-1]` compared token `61140` against itself. Fixed via `first_differing_token_ids` and guarded by real-tokenizer unit tests (`tests/test_public_benchmark_dev.py`).
2. **RAGTruth source-context repetition in prompts (Run 1):** Concatenating `context` alongside RAGTruth's `prompt` repeated the full source in **`72/216`** (`72/213` clean) Dev prompts and produced partial overlaps (`context[:200]` or `context[-150:]`) in **`174/216`** (`171/213` clean) Dev prompts. Checked with the real Qwen2.5 tokenizer: **`0/216`** prompts exceeded `3,584` tokens (`max = 3,207` tokens with chat generation header), so **zero** rows were truncated on the right.
3. **JudgeBench `A/B` label clash (Run 1):** Using `RESPONSE A` / `RESPONSE B` clashed with MMLU-Pro answer options `A–J`, contributing `47/240` unparsed option-letter outputs in `3B` (`22` AB + `25` BA) and `1/240` in `7B`. Replaced with `FIRST RESPONSE` / `SECOND RESPONSE` + anti-answering instruction in `dev_v2`.

---

## What These Results Do Not Show

- **No held-out Test claims:** Both `JudgeBench` and `RAGTruth` test splits stayed closed and untouched; Dev stops imply nothing positive about held-out Test performance.
- **No Chain-of-Thought or larger-model verdict:** Both judges ran under strict verdict-only (`max_new_tokens = 16` in `v2`) instructions with `Qwen2.5-3B-Instruct` and `Qwen2.5-7B-Instruct`. Results do not show how CoT reasoning prompts, `32B+`/frontier APIs, or non-LLM verifiers like `MiniCheck` in a dedicated grounding pipeline perform on full tests.
- **Causal mechanism of position bias untested:** While `3B` strongly favored `SECOND` (`105/120` in both orders in `dev_v2`), no controlled ablation isolated verdict-only framing vs. model capacity vs. prompt format as the cause.
- **No generalization from synthetic `mock://` runs:** Reproducible `mock://` and 30-case Kaggle pilot numbers in [`README.md`](../README.md) reflect synthetic or small-template workloads under modeled credit assumptions, not accuracy on public human/gold datasets.

---

## Committed Reproducibility Artifacts

- [`benchmarks/rebuild_results.py`](rebuild_results.py) — deterministic script reconstructing every count, CI, and table above.
- [`benchmarks/data/judgebench_dev_run1_rows.jsonl`](data/judgebench_dev_run1_rows.jsonl) — `120` sanitized per-item records from Run 1 (no dataset text).
- [`benchmarks/data/judgebench_dev_v2_rows.jsonl`](data/judgebench_dev_v2_rows.jsonl) — `120` sanitized per-item records from Run 2 (no dataset text).
- [`benchmarks/data/ragtruth_dev_rows.jsonl`](data/ragtruth_dev_rows.jsonl) — `216` sanitized per-item records from RAGTruth Dev Run 1 (no dataset text).
