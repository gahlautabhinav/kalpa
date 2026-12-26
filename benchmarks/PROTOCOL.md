# Pre-Registered Public Benchmark Protocol (`JudgeBench` & `RAGTruth`)

**Status:** Pre-registered before running test splits (committed on `main` prior to execution)  
**Date:** 2026-12-26

---

## 1. Datasets, Licenses, Access Rules & Leakage-Free Splits

### Track A — Objective & Reasoning Judging: `ScalerLab/JudgeBench` (`arXiv:2410.12784`)
- **License & Access:** **MIT License**; public, un-gated via `datasets.load_dataset("ScalerLab/JudgeBench")` (`gpt`: `350` pairs from GPT-4o; `claude`: `270` pairs from Claude-3.5-Sonnet; `620` total pairs).
- **Ground Truth Terminology:** Preference pairs are mostly checkable against verifiable correctness criteria; throughout all reports we call these **gold labels** (not "human labels").
- **Question Grouping & Dev/Test Split:** Before splitting, group pairs by canonical normalized question hash (`sha256(normalized_question)`) so any repeated or shared prompt across `gpt` and `claude` stays inside the same cluster and never spans Dev and Test. Using deterministic `seed=42` stratified by subset (`gpt`/`claude`) and task category (`knowledge`, `reasoning`, `math`, `coding`):
  - **Dev Split:** `120` pairs (used strictly for escalation threshold tuning and the pre-test competence check).
  - **Held-Out Test Split:** **`500` pairs** (meets `>= 500` target; evaluated once after thresholds are frozen).

### Track B — Factual Grounding: `ParticleMedia/RAGTruth` (`arXiv:2401.00396`)
- **License & Access:** **MIT License**; public, un-gated (`github.com/ParticleMedia/RAGTruth`, `response.jsonl` + `source_info.jsonl`: `15,090` train + `2,700` official test responses across `QA`, `Data2txt`, `Summary`; **6 responses per `source_id`**, human span-level hallucination labels).
- *(Note on `LLM-AggreFact`, `arXiv:2404.10774`: Licensed `cc-by-nd-4.0`, gated on HuggingFace requiring manual terms acceptance + `HF_TOKEN`, evaluation-only / no derivatives. Excluded here in favor of permissive un-gated MIT `RAGTruth` unless explicitly added later.)*
- **Source-Clustered Split (Zero Independence Violation):** Because all 6 LLM responses for a `source_id` share the same source document and prompt, we **split strictly by `source_id`**, keeping all 6 responses for each `source_id` together (`seed=42`, stratified across `QA`, `Data2txt`, `Summary`):
  - **Dev Split:** `36` unique `source_id` documents (`216` responses — 12 per task) drawn only from official `train`.
  - **Held-Out Test Split:** **`90` unique `source_id` documents (`540` responses — `180` QA, `180` Data2txt, `180` Summarization; `> 500` examples)** drawn only from official `test`.

---

## 2. Explicit Edge-Case, Input-Limit & Precision Rules (Fixed Prior to Run)

1. **JudgeBench Pairwise A/B vs. B/A Order Disagreement:**
   - Every item is evaluated in **both orders**: `(A, B)` and `(B, A)`.
   - Both passes must agree cleanly on the same candidate matching the gold label to count as **Correct (`1`)**; if `(A, B)` and `(B, A)` disagree (position flip) or either output fails JSON/verdict parsing, the item is scored **Wrong (`0`)**.
   - Every pairwise method (`Small Judge Only`, `Large Judge Only`, `Kalpa Tier-2`, `Kalpa Tier-3`) executes the identical 2-pass symmetry protocol so measured GPU-seconds reflect true inference cost fairly.

2. **RAGTruth `quality`, `implicit_true`, `incorrect_refusal` & `truncated` Handling:**
   - **`quality` (`incorrect_refusal`, `truncated`):** Do **not** silently discard rows before logging — track counts of `quality != "good"` (`incorrect_refusal`, `truncated`) explicitly. Primary benchmark reports results on the **`quality == "good"` clean evaluation cohort** (matching standard RAGTruth hallucination detection), **and** reports a secondary robustness row including `truncated` / `incorrect_refusal` rows so filtering never hides failures.
   - **`implicit_true` spans:** Per RAGTruth's annotation spec, `implicit_true` marks statements factually plausible in world knowledge but **ungrounded in the provided context**. For context-faithfulness / RAG grounding evaluation, any response containing hallucinated spans or `implicit_true` spans unsupported by context counts as **`unsupported` (`0`)** in the primary faithfulness label; a secondary sensitivity score treating `implicit_true`-only rows as `supported` is also logged.

3. **DeBERTa Long-Document Sentence Splitting (`cross-encoder/nli-deberta-v3-small`):**
   - Because `nli-deberta-v3-small` has a `512`-token context limit, truncating whole RAGTruth source documents + full answers would drop evidence silently.
   - Both standalone `DeBERTa Only` and `Kalpa Tier 1.5` run the **identical** decomposition pipeline (included inside their measured GPU-seconds):
     1. Split candidate response into sentences $s_1, \dots, s_m$.
     2. Split source document(s) into overlapping token windows $p_1, \dots, p_r$ ($\le 300$ tokens/chunk, stride $64$ tokens so `len(tokens(p_k)) + len(tokens(s_j)) <= 480 < 512`).
     3. For each sentence $s_j$, score NLI (`entail + 0.5*neutral`) against all passages and take $v_j = \max_k \text{score}(p_k, s_j)$ and associated confidence $c_j = \max(\text{entail}_k, \text{contra}_k)$ at $k^* = \arg\max_k$.
     4. Aggregate response support via $V = \min_j v_j$ (worst-supported sentence determines faithfulness). For Kalpa Tier 1.5, escalate to Tier 2 (`3B`) whenever any sentence falls inside the uncertain band or `c < confidence_threshold` or triggers abstention markers.

4. **Model Precision & Kaggle Hardware Fit (Same Precision Across Every Judge):**
   - Small Judge: `Qwen/Qwen2.5-3B-Instruct` (`Apache-2.0`)
   - Large Judge: `Qwen/Qwen2.5-7B-Instruct` (`Apache-2.0`)
   - DeBERTa Baseline / Tier 1.5: `cross-encoder/nli-deberta-v3-small` (`MIT`)
   - MiniCheck Baseline / Tier 1.5: `lytang/MiniCheck-Flan-T5-Large` (`MIT`)
   - **Precision Equality Rule:** One single 16 GB T4 cannot hold `Qwen2.5-7B-Instruct` + KV cache + companion models comfortably in `fp16`. Therefore we target **Kaggle `GPU T4 x2` (`32 GB` VRAM) with uniform `torch.float16`** across **every** judge (`3B` and `7B`), or if `T4 x2` is unavailable / memory-constrained on 4k-token prompts, load **uniform 4-bit NF4 (`bitsandbytes`) for every judge** (`3B` and `7B` both in 4-bit, never mixing `fp16` `3B` with `4-bit` `7B`), verifying Dev VRAM peak `< 85%` in pre-flight.

---

## 3. Methods Compared & Cost Accounting

All main tables enforce **cold SHA-256 cache (`0%` hits), unique unrepeated test items, and Peak `1.0x` accounting** (no synthetic repeats and no assumed `0.5x` off-peak discount in main results; any cache ablation appears only in a separate note).

### Track A — `JudgeBench` (`n = 500` Test Pairs)
1. **Small Judge Only:** `Qwen2.5-3B-Instruct` on all `500` pairs.
2. **Large Judge Only:** `Qwen2.5-7B-Instruct` on all `500` pairs.
3. **Random Escalation (Matched Cost Control):** Runs `Qwen2.5-3B-Instruct` on all `500` pairs and escalates a uniformly random subset of exact fraction $r$ (matching Kalpa's test-set escalation fraction $r$) to `Qwen2.5-7B-Instruct` (exact analytical expectation + `1,000` seeded Monte Carlo masks over observed `3B`/`7B` verdicts + matched GPU-seconds).
4. **Kalpa Tiered Router:** `Qwen2.5-3B-Instruct` → Dev-tuned confidence/borderline escalation → `Qwen2.5-7B-Instruct`.

### Track B — `RAGTruth` (`90` `source_id` Clusters = `540` Test Responses)
1. **Small Judge Only:** `Qwen2.5-3B-Instruct`
2. **Large Judge Only:** `Qwen2.5-7B-Instruct`
3. **DeBERTa Only:** `cross-encoder/nli-deberta-v3-small` (Dev-tuned threshold)
4. **MiniCheck Only:** `lytang/MiniCheck-Flan-T5-Large` (Dev-tuned threshold)
5. **Kalpa + DeBERTa Tier 1.5:** `DeBERTa` → `Qwen2.5-3B` → `Qwen2.5-7B`
6. **Kalpa + MiniCheck Tier 1.5:** `MiniCheck-Flan-T5-Large` → `Qwen2.5-3B` → `Qwen2.5-7B`
7. **Random Escalation Control:** Matched fraction $r$ escalated randomly from standalone Tier 1.5 / `3B` to `7B`.

### Primary Cost & Accuracy Measures
- **Primary Cost:** **Measured wall-clock GPU seconds** on identical Kaggle hardware after one-time model warmup (including sentence splitting / tokenization overhead inside each method's timer). Modeled Peak `1.0x` Kalpa credits are reported alongside as a secondary column.
- **Accuracy & Uncertainty:**
  - Track A: Gold-label accuracy (`k/500`), **95% cluster-bootstrap CIs** over question clusters (`B = 5,000`).
  - Track B: **Balanced Accuracy** (and raw accuracy + Macro-F1), with **95% cluster-bootstrap CIs resampling whole `source_id` clusters (`B = 5,000`)** — never naive item-level Wilson or McNemar.

---

## 4. Dev Competence Gate & Pre-Registered Win / Unclear / Loss Rules

### Step 0 — Mandatory Dev Sanity Gate (Run Before Full Test)
Evaluate `Large Judge Only` (`Qwen2.5-7B-Instruct`) on the Dev split (`120` JudgeBench pairs / `36` RAGTruth `source_id` clusters = `216` rows).
- **Requirement:** Lower bound of the **95% CI** for Dev accuracy (JudgeBench) / Dev Balanced Accuracy (RAGTruth) must sit **strictly above `0.55`** (well above `0.50` random chance).
- **Stop Rule:** If `Large Judge Only` fails this gate on Dev, **abort that track**, record `No Verdict (Dev Baseline Below Competence)`, and **do not run the full test split**.

### Step 1 — Pre-Specified Decision Margins (95% Paired Difference CI `[L, U] = Method_Kalpa - Baseline`)

1. **Routing Selectivity vs. Random Escalation (Track A & Track B):**
   - **Win:** `L > 0` (Kalpa strictly beats random escalation at the same escalation rate $r$).
   - **Loss:** `U <= 0` or point estimate `<= 0` with `U <= +0.5 pp` (`Kalpa` offers zero gain over random escalation).
   - **Unclear:** `L <= 0 < U` (interval straddles `0`; inconclusive).
2. **Large-Judge Non-Inferiority & Compute Reduction:**
   - Margins fixed prior to run: $\delta_A = 2.0\text{ pp}$ (`JudgeBench` accuracy), $\delta_B = 2.5\text{ pp}$ (`RAGTruth` Balanced Accuracy); minimum GPU-second speedup targets: $\ge 25\%$ cost reduction on JudgeBench (`GPU_s_Kalpa <= 0.75 * GPU_s_7B`), $\ge 40\%$ on RAGTruth (`GPU_s_Kalpa <= 0.60 * GPU_s_7B`).
   - **Win / Pass:** `L >= -delta` **AND** GPU-second cost reduction target met.
   - **Loss:** `U < -delta` **OR** GPU-second cost reduction target missed.
   - **Unclear:** `L < -delta <= U` (even if cost target is met; interval leaves >$\delta$ accuracy drop plausible).
3. **Comparison vs. Standalone Local Verifiers (`DeBERTa Only`, `MiniCheck Only` on RAGTruth):**
   - If a Kalpa hybrid tier consumes **more GPU-seconds** than a standalone local verifier (`DeBERTa Only` or `MiniCheck Only`), Kalpa **must** achieve a clear accuracy **Win** (`L > 0` on paired Balanced Accuracy difference) over that verifier; `U <= 0` counts as **Loss** (paying extra GPU time for worse/no better accuracy) and `L <= 0 < U` counts as **Unclear**.

### Commitment to Transparency
Every raw prediction JSONL, exact Dev-locked threshold config + SHA-256 hash, wall-clock GPU timing log, and **all Win / Unclear / Loss verdicts** will be published in the repository regardless of outcome.
