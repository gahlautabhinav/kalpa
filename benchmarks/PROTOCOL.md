# Pre-Registered Public Benchmark Protocol (`JudgeBench` & `RAGTruth`)

**Status:** Pre-registered before running test splits (amended & committed on `main` prior to execution)  
**Date:** 2026-12-26

---

## 1. Datasets, Licenses, Access Rules & Leakage-Free Splits

### Track A — Objective & Reasoning Judging: `ScalerLab/JudgeBench` (`arXiv:2410.12784`)
- **License & Access:** **MIT License**; public, un-gated via `datasets.load_dataset("ScalerLab/JudgeBench")` (`gpt`: `350` pairs from GPT-4o; `claude`: `270` pairs from Claude-3.5-Sonnet; **`620` total pairs** across **`528` unique questions**, with **`91` questions appearing in both `gpt` and `claude`**).
- **Ground Truth Terminology:** Preference pairs are mostly checkable against verifiable correctness criteria; throughout all reports we call these **gold labels** (not "human labels").
- **Question-Cluster Split (Zero Leakage Across Subsets):** Group pairs by canonical normalized question hash (`sha256(normalized_question)`) so every occurrence of the `91` shared questions stays inside the same cluster. Shuffle clusters deterministically (`seed=42`, stratified by subset membership `gpt_only` / `claude_only` / `both` and task category):
  - **Dev Split:** `~105` question clusters targeting **`~120` pairs** (used strictly for the Dev competence gates, `Large - Small` check, and escalation threshold tuning).
  - **Held-Out Test Split:** Remaining `~423` question clusters (**`~500` pairs**, meeting `>= 500` target; untouched until thresholds and protocol are frozen).

### Track B — Factual Grounding: `ParticleMedia/RAGTruth` (`arXiv:2401.00396`)
- **License & Access:** **MIT License**; public, un-gated (`github.com/ParticleMedia/RAGTruth`, `response.jsonl` + `source_info.jsonl`: official `train` `15,090` responses; official `test` **`450` unique `source_id` documents × `6` responses = `2,700` responses** across `QA`, `Data2txt`, `Summary`, with **zero `source_id` overlap between `train` and `test`**).
- *(Note on `LLM-AggreFact`, `arXiv:2404.10774`: Licensed `cc-by-nd-4.0`, gated on HuggingFace requiring manual terms acceptance + `HF_TOKEN`, evaluation-only / no derivatives. Excluded here in favor of permissive un-gated MIT `RAGTruth` unless explicitly added later.)*
- **Source-Clustered Split (Keeping All 6 Responses Together):**
  - **Dev Split:** **`36` unique `source_id` documents (`12` per task × `6` responses = `216` responses)** sampled deterministically (`seed=42`) from official **`train`**.
  - **Held-Out Test Split:** **`225` unique `source_id` documents (`75` QA, `75` Data2txt, `75` Summarization × `6` responses = `1,350` responses)** sampled deterministically (`seed=42`) from official **`test`**. Every `source_id` keeps all `6` responses intact in the same split.
  - **Session Resumability:** Test runners checkpoint per-`source_id` results atomically to JSONL and support `--resume` + `--shard-index / --num-shards` so the `1,350`-response Test run can span multiple Kaggle GPU sessions cleanly without data loss.

---

## 2. Explicit Edge-Case, Input-Limit & Precision Rules (Fixed Prior to Run)

1. **JudgeBench Pairwise `(A, B)` vs. `(B, A)` Order Rules:**
   - Every pair is evaluated in **both orders**: `(A, B)` and `(B, A)`.
   - Both passes must agree cleanly on the same candidate matching the gold label to score **Both-Right (`1`)**; if `(A, B)` and `(B, A)` disagree (position flip) or either output fails JSON/verdict parsing, the item scores **Wrong (`0`)**.
   - **Chance baseline = `25%`** when requiring both orders right (`0.50 × 0.50`). We also report **each single order separately** (`(A, B)` accuracy and `(B, A)` accuracy, where chance is **`50%`**).
   - Every pairwise method (`Small Judge Only`, `Large Judge Only`, `Kalpa Tier-2`, `Kalpa Tier-3`) executes the identical 2-pass symmetry protocol so measured GPU-seconds reflect true inference cost fairly.

2. **RAGTruth `quality`, `implicit_true`, `incorrect_refusal` & `truncated` Handling:**
   - **`quality` (`incorrect_refusal`, `truncated`):** Do **not** silently drop rows — record exact counts of `quality != "good"` (`incorrect_refusal`, `truncated`) per split. Primary benchmark scores the **`quality == "good"`** clean cohort, and a secondary robustness breakdown logs results including `truncated` and `incorrect_refusal` rows so filtering never hides failures.
   - **`implicit_true` spans:** Spans marked `implicit_true` are factually true statements unsupported by the source context. Primary RAG context-faithfulness scores any response containing hallucinated or `implicit_true` spans as **`unsupported` (`0`)**; a logged secondary sensitivity analysis checks `implicit_true`-only rows treated as `supported`.

3. **DeBERTa Long-Document Sentence Splitting (`cross-encoder/nli-deberta-v3-small`):**
   - `nli-deberta-v3-small` has a `512`-token limit; truncating whole RAGTruth source documents + full answers would drop evidence silently.
   - Both standalone `DeBERTa Only` and `Kalpa Tier 1.5` execute the **identical** decomposition pipeline (included inside their measured GPU-seconds):
     1. Split candidate response into sentences $s_1, \dots, s_m$.
     2. Split source document(s) into overlapping token windows $p_1, \dots, p_r$ ($\le 300$ tokens/chunk, stride $64$ tokens so `len(tokens(p_k)) + len(tokens(s_j)) <= 480 < 512`).
     3. For each sentence $s_j$, compute 3-way NLI (`entail + 0.5*neutral`) against all passages, taking $v_j = \max_k \text{score}(p_k, s_j)$ and confidence $c_j = \max(\text{entail}_{k^*}, \text{contra}_{k^*})$ at $k^* = \arg\max_k$.
     4. Aggregate response support via $V = \min_j v_j$ (worst-supported sentence governs faithfulness). Kalpa Tier 1.5 escalates to Tier 2 (`3B`) whenever any sentence falls inside the uncertain band or `min_j c_j < confidence_threshold` or triggers abstention markers.

4. **Model Precision & Kaggle Hardware Fit (Uniform Precision Across Every Judge):**
   - Small Judge: `Qwen/Qwen2.5-3B-Instruct` (`Apache-2.0`)
   - Large Judge: `Qwen/Qwen2.5-7B-Instruct` (`Apache-2.0`)
   - DeBERTa Baseline / Tier 1.5: `cross-encoder/nli-deberta-v3-small` (`MIT`)
   - MiniCheck Baseline / Tier 1.5: `lytang/MiniCheck-Flan-T5-Large` (`MIT`)
   - **Precision Equality Rule:** One 16 GB T4 cannot hold `Qwen2.5-7B-Instruct` + KV cache safely at `fp16`. We run either **Kaggle `T4 x2` (`32 GB` VRAM) in uniform `torch.float16`** across **every** judge (`3B` and `7B`), or — if Kaggle allocates single `16 GB T4` — **uniform 4-bit NF4 (`bitsandbytes`) across every judge** (`3B` and `7B` both loaded in identical 4-bit precision, never mixing `fp16` `3B` with `4-bit` `7B`). Measured peak GPU memory (GB) and precision mode are logged alongside runtime.

---

## 3. Methods Compared & Dual-Rate Controls

All main tables enforce **cold SHA-256 cache (`0%` hits), unique test items, and Peak `1.0x` accounting** (no synthetic repeats and no assumed `0.5x` off-peak discount in main results).

### Track A — `JudgeBench` (`~500` Held-Out Test Pairs)
1. **Small Judge Only:** `Qwen2.5-3B-Instruct` on all test pairs.
2. **Large Judge Only:** `Qwen2.5-7B-Instruct` on all test pairs.
3. **Random Escalation (Matched Rate $r$):** Evaluates `Qwen2.5-3B-Instruct` on all pairs and escalates a uniformly random fraction $r$ (matching Kalpa's test-set escalation rate $r$) to `Qwen2.5-7B-Instruct` (exact analytical expectation + `1,000` seeded random draws + matched GPU-seconds).
4. **Kalpa Tiered Router:** `Qwen2.5-3B-Instruct` → Dev-tuned confidence/borderline escalation → `Qwen2.5-7B-Instruct`.

### Track B — `RAGTruth` (`225` `source_id` Clusters = `1,350` Test Responses)
1. **Small Judge Only:** `Qwen2.5-3B-Instruct`
2. **Large Judge Only:** `Qwen2.5-7B-Instruct`
3. **DeBERTa Only:** `cross-encoder/nli-deberta-v3-small` (Dev-tuned threshold)
4. **MiniCheck Only:** `lytang/MiniCheck-Flan-T5-Large` (Dev-tuned threshold)
5. **Kalpa + DeBERTa Tier 1.5:** `DeBERTa` → `Qwen2.5-3B` → `Qwen2.5-7B`
6. **Kalpa + MiniCheck Tier 1.5:** `MiniCheck-Flan-T5-Large` → `Qwen2.5-3B` → `Qwen2.5-7B`
7. **Dual-Rate Random Escalation Controls (One per Kalpa Variant):**
   Because Kalpa escalates **twice** on RAGTruth (Tier 1.5 → `3B` at rate $r_1$, and `3B` → `7B` at rate $r_2$), each Kalpa variant (`Kalpa+DeBERTa` and `Kalpa+MiniCheck`) is paired against its **own** Random Escalation control matching **both** rates simultaneously:
   - Run the corresponding Tier-1.5 verifier (`DeBERTa` or `MiniCheck`) on all items,
   - Escalate a uniformly random fraction **$r_1$** of items (independent of Tier-1.5 score) to `Qwen2.5-3B-Instruct`, and
   - From that `3B`-routed subset, escalate a uniformly random conditional fraction **$r_{2|1} = N_{3\to 7} / N_{1.5\to 3}$** (exact total fraction **$r_2$**) to `Qwen2.5-7B-Instruct`.

### Primary Cost, Accuracy & Uncertainty Measures
- **Primary Cost:** **Measured wall-clock GPU seconds** on identical Kaggle hardware after one-time model warmup (including sentence splitting and tokenization overhead inside each method's timer). Modeled Peak `1.0x` Kalpa credits are printed beside GPU-seconds as a secondary metric.
- **Accuracy & Clustered Intervals:**
  - Track A: Gold-label both-order accuracy + per-order `(A,B)` and `(B,A)` accuracies, with **95% cluster-bootstrap CIs** resampling question clusters (`B = 5,000`).
  - Track B: **Balanced Accuracy** (plus raw accuracy and Macro-F1), with **95% cluster-bootstrap CIs resampling whole `source_id` clusters (`B = 5,000`)** — never naive item-level Wilson or McNemar.

---

## 4. Dev Gates & Pre-Registered Win / Unclear / Loss Rules

### Step 0 — Mandatory Two-Part Dev Gate (Executed Before Running Test)
1. **Large-Judge Competence Above Chance:**
   - Track A (`JudgeBench` Dev `~120` pairs): lower bound of the 95% cluster-bootstrap CI for `Large Judge Only` both-order accuracy must sit **strictly above `25%`** (and single-order `(A, B)`, `(B, A)` accuracies reported against `50%` chance).
   - Track B (`RAGTruth` Dev `36` `source_id` = `216` rows): lower bound of the 95% cluster-bootstrap CI for `Large Judge Only` Balanced Accuracy must sit **strictly above `55%`**.
   - If `Large Judge Only` fails this check on a track, stop that track as `No Verdict (Dev Baseline Below Competence)` and do not run its test split.
2. **Large Must Beat Small (`Large - Small > 0`):**
   - On Dev for **both** Track A and Track B, compute **`Large - Small`** (difference in accuracy / Balanced Accuracy plus its 95% cluster-bootstrap CI).
   - **Stop Rule:** If `Large` is not strictly better than `Small` (`Large - Small <= 0` on point estimate, or 95% upper bound `<= 0`), stop that track immediately and record **`"escalation can't help with these models"`** without running the test split.

### Step 1 — Pre-Specified Test Decision Rules (`[L, U] = 95% CI of Method_Kalpa - Baseline`)

1. **Routing Selectivity vs. Matched Random Escalation (Track A & Dual-Rate Track B):**
   - **Win:** **`L > 0`**
   - **Loss:** **`U < 0`**
   - **Unclear:** **`L <= 0 <= U`**
2. **Large-Judge Non-Inferiority & GPU-Second Reduction:**
   - Margins fixed prior to run: $\delta_A = 2.0\text{ pp}$ (`JudgeBench` accuracy), $\delta_B = 2.5\text{ pp}$ (`RAGTruth` Balanced Accuracy); minimum GPU-second cost reductions: $\ge 25\%$ on JudgeBench (`GPU_s_Kalpa <= 0.75 * GPU_s_7B`), $\ge 40\%$ on RAGTruth (`GPU_s_Kalpa <= 0.60 * GPU_s_7B`).
   - **Win / Pass:** `L >= -delta` **AND** GPU-second target met.
   - **Loss:** `U < -delta` **OR** GPU-second target missed.
   - **Unclear:** `L < -delta <= U` (even if GPU-second target is met).
3. **Comparison vs. Standalone Local Verifiers (`DeBERTa Only`, `MiniCheck Only` on RAGTruth):**
   - If a Kalpa hybrid tier consumes **more GPU-seconds** than a standalone local verifier (`DeBERTa Only` or `MiniCheck Only`), Kalpa must achieve **`L > 0`** (`Win`) on paired Balanced Accuracy difference over that verifier; `U < 0` counts as **`Loss`**, and `L <= 0 <= U` counts as **`Unclear`**.

### Commitment to Transparency
Dev thresholds and their SHA-256 config hash are committed on `main` **before** running any test split. Every test prediction, GPU timing log, and all Win / Unclear / Loss verdicts will be published regardless of outcome.

---

## Amendment 1 (2026-12-27) — Dev Run 1 Fault Audit, RAGTruth Stop, & JudgeBench Rerun Specification

### 1. Outcome & Fault Audit of Dev Run 1 (`55a8a91`)

1. **Track B (`RAGTruth` Dev) — STOPPED (Unchanged Rules):**
   - Clean Dev pool (`n = 213` across `36` source documents; `120` supported, `93` unsupported; `3` `incorrect_refusal` rows excluded from primary score and reported in robustness `53.99%`; `7` `implicit_true`-only rows checked in sensitivity `55.16%`):
     - `Large Judge Only (Qwen2.5-7B-Instruct)`: Balanced Accuracy **`55.09%`** (`95% CI [50.72%, 60.00%]`), catching `18/93` unsupported responses and `109/120` supported responses at `5.726 s/item`. Fails the pre-registered Dev Competence Gate (`lower CI > 55%`) -> **`STOP_BELOW_CHANCE`**.
     - `Small Judge Only (Qwen2.5-3B-Instruct)`: Balanced Accuracy **`54.23%`** (`95% CI [47.07%, 61.57%]`), `4.842 s/item`; `Large - Small = +0.86 pp` (`95% CI [-7.65, +9.95]`).
     - Local verifiers (for reference only; track stopped): `MiniCheck-Flan-T5-Large` **`69.66%`** (`[62.46%, 75.90%]`, caught `73/93` unsupported, `0.480 s/item`); `DeBERTa-v3-small` **`55.67%`** (`[50.34%, 61.36%]`, `0.365 s/item`).
   - **Verified Harness Faults on RAGTruth Dev Checkpoint (no judge swap performed; track remains STOPPED):**
     - `logit_conf == 0.50` on all **`432/432`** judge calls (`216/216` Small, `216/216` Large). Under `Qwen2.5`'s BPE tokenizer, `SUPPORTED` encodes to `[50, 61140]` (`["S", "UPPORTED"]`) and `UNSUPPORTED` encodes to `[88673, 61140]` (`["UNS", "UPPORTED"]`); indexing `[-1]` compared shared suffix token `61140` against itself.
     - Full source context appeared twice inside **`72/216`** (`72/213` clean) Dev prompts; under a looser partial-overlap check (`context[:200] in prompt or context[-150:] in prompt`), **`174/216`** (`171/213` clean) Dev prompts contained repeated or truncated source text. Measured with the real `Qwen/Qwen2.5-3B-Instruct` tokenizer, **`0/216`** prompts (`0/213` clean; max length **`3,202`** tokens) exceeded the `3,584`-token cap, so **zero rows** were silently truncated on the right. This does not change the RAGTruth stop decision.

2. **Track A (`JudgeBench` Dev Run 1) — SUPERSEDED:**
   - Run 1 results (`n = 120` pairs, `90` clusters; faulty harness): `Large` both-order `44/120` = **`36.67%`** (`[27.87%, 45.53%]`, `(A,B)` `58.33%`, `(B,A)` `60.00%`); `Small` both-order `24/120` = **`20.00%`** (`[12.82%, 27.97%]`); `Large - Small = +16.67 pp` (`[+4.76, +28.33]`); `Small` emitted unparsed multiple-choice option letters (`E`, `C`, etc.) in **`47/240`** calls (`22` AB + `25` BA), `Large` in **`1/240`** calls; best Dev threshold `logit_conf < 0.95` routed `r = 80.0%` at `17.593 s/pair` vs `10.885 s/pair` (`> 75%` budget).
   - Commit `55a8a91` (`benchmarks/dev_thresholds.json`, `thresholds_sha256: 9c154de...`) is formally **marked `SUPERSEDED`**.

### 2. Fixed Harness & Single Allowed JudgeBench Dev Rerun

Only **Track A (`JudgeBench` Dev, `120` pairs / `90` clusters, `seed = 42`)** is permitted **one** Dev rerun, keeping the **same models** (`Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`), **same gates** (`Large` both-order lower 95% CI `> 25%`; and `Large - Small` gate stopping only if `Large - Small <= 0` on point estimate or 95% upper bound `<= 0` — the 95% lower bound is reported for information only, not as a gate), **same `<= 75%` elapsed-second budget**, and **same Test margin (`delta_A = 2.0 pp`)**:

1. **Non-clashing labels (`FIRST` / `SECOND`):** Prompts label candidates `FIRST RESPONSE` and `SECOND RESPONSE` instead of `A` / `B` (preventing collisions with MMLU-Pro options `A–J`) and explicitly instruct the judge not to solve or answer the underlying question itself.
2. **First differing verdict token (`first_differing_token_ids`):** Logit margin is extracted at the verdict's **first differing token** (`FIRST` -> `[67792]` vs `SECOND` -> `[98204]`; and fixed for `SUPPORTED` `[50]` vs `UNSUPPORTED` `[88673]`), guarded by an automated test with the real Qwen2.5 tokenizer that fails if any label pair shares the compared token.
3. **Verdict-only output (`max_new_tokens = 16`):** Both `3B` and `7B` output strictly `{"verdict": "FIRST"}` or `{"verdict": "SECOND"}` with no written reasoning or prose confidence.
4. **Uniform fp16 + explicit GPU placement + elapsed-second cost + warmup + throughput logging:** Both models load in uniform `torch.float16`: the `3B` judge runs on a **single GPU** (`cuda:0` via `device_map={"": 0}`, fitting inside one T4), while the `7B` judge is **split across two T4 GPUs** (`device_map="auto"`). Measured cost for the `<= 75%` threshold and all tables is **elapsed wall-clock seconds** of the judge calls (`elapsed_seconds`, **not** `elapsed_seconds * num_gpus`); this elapsed-second cost measure stays fixed and will not be switched after seeing results. Both judges execute 2 untimed warmup calls prior to timing and log `hf_device_map`, per-GPU peak VRAM, prompt/completion tokens, and `tokens/sec`.
5. **Fail fast on truncation:** `truncation=True` is removed; any prompt exceeding `max_prompt_tokens` (`min(max_position_embeddings - 16, 16384)`) raises `RuntimeError` immediately.

**One-Rerun Stop Rule:** If any Dev gate fails OR no confidence threshold meets `<= 75%` GPU-seconds on this rerun, JudgeBench stops immediately and the Dev outcome is published as-is. If gates pass and budget is met, new Dev thresholds and their SHA-256 are frozen for user sign-off prior to any Test evaluation.
