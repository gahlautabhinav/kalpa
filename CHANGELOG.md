# Changelog

All notable changes to `kalpa-eval` are documented in this file.

## [0.3.1] — Prepared (Not Yet Released to PyPI)

### Fixed (Judge Logprobs, Pairwise Symmetry & Cache Integrity)
- **Strict `[0.0, 1.0]` G-Eval score-token logprob extraction (`src/kalpa/economy/router.py`):**
  - Replaced the mismatched `1–5` token scanner in `_compute_geval_logprob_score` (which treated `"score": 0.5` as `1.0` with `1.0` confidence, `"score": 1.0` as `0.0` with `1.0` confidence, and triggered on digits such as `"2"` inside `"evidence"` text).
  - Now isolates ONLY the generated token(s) overlapping the JSON `"score"` numeric value via aligned `tokens` (`ModelResponse.logprob_tokens`) and evaluates probability mass strictly on the prompt's `[0.0, 1.0]` scale. Returns `(None, None)` and skips confidence blending whenever score-value tokens cannot be parsed reliably.
- **Realistic multi-token `MockProvider` logprobs & OpenAI chosen-token tracking (`src/kalpa/providers/mock.py`, `openai_compat.py`, `models.py`):**
  - `OpenAICompatibleProvider` now records the generated token sequence in `ModelResponse.logprob_tokens` alongside `logprobs`.
  - `MockProvider` judge responses now emit full-reply token-by-token `logprobs` and `logprob_tokens` matching `content` rather than a single synthetic `1–5` token dict.
- **Non-clashing pairwise labels & `pos_flip` handling (`src/kalpa/economy/router.py`, `models.py`, `runner.py`, `reporting/`):**
  - Replaced `CANDIDATE A` / `CANDIDATE B` in symmetric pairwise BPC prompts with `FIRST RESPONSE` / `SECOND RESPONSE` plus an explicit instruction not to answer `INPUT` directly.
  - Tier-2 order disagreements (`pos_flip`: score gap `>= 0.25` or opposing pass/fail verdicts) escalate to Tier 3 (`judge_heavy_model`, `judge_reasoning_model`, or symmetric `PoLL` jury comparing both `AB` and `BA` orders across jurors).
  - When Tier 3 (or the symmetric PoLL jury) **also** flips across orders—or when no Tier-3 model is configured—`JudgeRouter` returns explicit `"uncertain"` (`AssertionOutcome.status = "uncertain"`, `passed = False`, `CaseStatus.UNCERTAIN`) with both order scores in `reason`, rather than a normal pass or fail. **Note:** `uncertain` results can now appear with the default settings whenever a Tier-2 and Tier-3 judge both flip across presentation orders on a pairwise comparison.
- **Uncertain totals, filters & CI gates (`models.py`, `runner.py`, `reporting/`, `cli.py`):**
  - Added `EconomySummary.uncertain_cases` (`passed + failed + uncertain + errors == total`), terminal/PR summaries, and `Uncertain` filters in the HTML dashboard and TUI (`[6]`). Confirmed `kalpa run --strict` and `kalpa diff --ci` treat `uncertain` as non-passing.
- **Benchmark truncation check without `torch` (`benchmarks/public_benchmark.py`, `tests/test_public_benchmark_dev.py`):**
  - Delayed `import torch` in `UniformQwenJudge._run_chat` until after the `max_prompt_tokens` guard so CI environments without `torch` installed execute and pass `test_run_chat_refuses_silent_prompt_truncation`.
- **Judge cache key bumped to `v2` (`src/kalpa/economy/cache.py`, `router.py`):**
  - Incremented `ContentAddressableCache.make_judge_key` schema version from `"v": 1` to `"v": 2` and added `prompt_variant` disambiguation so stale `v1` cached verdicts (and reversed symmetric `AB`/`BA` calls) are never reused.

### Saved Calibration File Impact (`kalpa calibrate`)
- **Action recommended for upgrading users:** Saved `.kalpa/calibration.json` certificates and `.kalpa/vault/calibration_history.jsonl` entries created with `kalpa calibrate` in `<= 0.3.0` (`use_logprobs = true`, the default) used judge confidence scores blended with the faulty `1–5` G-Eval logprob parser. Re-run `kalpa calibrate --dataset <gold.jsonl>` on `0.3.1` and archive/rotate older `.kalpa/vault/calibration_history.jsonl` records before running `kalpa compliance drift`. Existing SQLite run schemas remain compatible.

### Documentation & Public Benchmarks
- Published pre-registered Dev-only results in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) alongside sanitized per-item rows ([`benchmarks/data/`](benchmarks/data/)) and [`benchmarks/rebuild_results.py`](benchmarks/rebuild_results.py). Both `JudgeBench` Dev (`v2`) and `RAGTruth` Dev stopped at `STOP_BELOW_CHANCE`; both Test splits stay closed.
- Updated [`README.md`](README.md) with the public Dev benchmark outcome near the top, removed unsubstantiated `"without sacrificing accuracy"` wording, and labeled the `38.3%` pilot figure explicitly as modeled cost on synthetic cases.

## [0.3.0] — 2026-12-26
- Added Tier-1.5 local neural grounding (`cross-encoder/nli-deberta-v3-small`), compliance vault (`Ed25519` / `HMAC-SHA256`), `kalpa bisect`, Trust-or-Escalate calibration, and Rogan-Gladen variance correction.
