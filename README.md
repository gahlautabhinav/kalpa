# `kalpa` — Deterministic Evaluation & Regression Gates for Non-Deterministic AI

`kalpa` is a local-first, Git-native LLM & Agent Evaluation CLI, Python SDK, and single-file interactive HTML telemetry dashboard modeled on **DeepSeek's unit-economics & efficiency playbook**.

## Why `kalpa`?

1. **Zero-Friction Developer Experience:** `pytest`-style async test discovery (`@eval_test`), `contextvars`-isolated multi-step agent tracing (`@trace_span`), fluent assertions (`expect()`), and `git diff`-style case-by-case regression analysis (`kalpa diff`) backed solely by local SQLite WAL (`.kalpa/state.db`). Zero Docker, zero external servers.
2. **Up to ~80% Lower Evaluation Cost (DeepSeek Playbook):**
   - **SHA-256 Content-Addressable Caching:** Deterministic L1 + SQLite `kv_cache` deduplicates identical LLM completions and judge verdicts across runs.
   - **3-Tier Judge Escalation:** `tier1_deterministic` (0 credits) -> `tier2_fast_judge` -> `tier3_heavy_judge` invoked *only* on borderline scores or low judge confidence.
   - **Off-Peak Batch Scheduling (0.5x Credit Rate):** Automatic `16:30–00:30 UTC` off-peak detection (plus `--offpeak` / `--peak` flags) with full Peak vs. Off-Peak savings ledger (`kalpa credits`).
3. **Verifiable Compliance & CI Gates:** Domain-separated SHA-256 Merkle trees and inclusion proofs (`kalpa attest`) verify every run's case results and economy summary haven't been altered.
4. **Zero-Truncation Guarantee:** Terminal reports, PR Markdown reports, and self-contained HTML dashboards render **every single test case and every trace span**—never "top-10" summaries.

---

## 60-Second Offline Quickstart (Zero API Keys)

```bash
# 1. Install kalpa (Python 3.12+)
pip install -e ".[dev]"

# 2. Initialize .kalpa workspace
kalpa init

# 3. Run the 12-case support agent suite with deterministic v1 baseline
kalpa run examples/support_agent/test_support_agent.py \
  --model mock://support-agent-v1 \
  --save-baseline

# 4. Run regressed v2 candidate in off-peak mode (0.5x rate) & generate HTML dashboard
kalpa run examples/support_agent/test_support_agent.py \
  --model mock://support-agent-v2-regressed \
  --offpeak \
  --html kalpa-dashboard.html

# 5. Diff baseline vs candidate & enforce CI regression gate
kalpa diff --ci --markdown kalpa-pr.md

# 6. Inspect DeepSeek unit-economics & credit savings ledger
kalpa credits

# 7. Generate & cryptographically verify a Merkle run attestation
kalpa attest --out kalpa-attestation.json
kalpa attest --verify kalpa-attestation.json
```

---

## Python SDK Usage

```python
from kalpa import EvalContext, eval_test, expect, trace_span

@trace_span("lookup_order", kind="tool")
async def lookup_order(order_id: str) -> dict[str, object]:
    return {"order_id": order_id, "eligible": True, "amount": 49.99}

@eval_test(dataset="cases.jsonl", tags=["refunds"])
async def test_refund_agent(ctx: EvalContext) -> None:
    order = await lookup_order(str(ctx.case.input["order_id"]))
    response = await ctx.call_llm([
        {"role": "system", "content": "You are a helpful refund agent."},
        {"role": "user", "content": str(ctx.case.input["message"])},
    ])

    # Tier 1: Deterministic (0 credits)
    expect(ctx).to_have_called_tool("lookup_order")
    expect(response.content).not_to_contain("API_KEY")

    # Tier 2 -> Tier 3 Escalation on borderline cases
    expect(response.content).to_satisfy_rubric(
        "Politely confirm or deny refund eligibility based on policy.",
        threshold=0.70,
    )
```

---

## Supported Providers

Configure via `--model` or `kalpa.toml`:

| Scheme / Prefix | Provider | Environment Variable |
| :--- | :--- | :--- |
| `mock://...` | Deterministic Offline Mock (`support-agent-v1`, `support-agent-v2-regressed`, `judge-fast`, `judge-heavy`) | None required |
| `deepseek://...` | DeepSeek API (extracts `prompt_cache_hit_tokens`) | `DEEPSEEK_API_KEY` |
| `openai://...` | OpenAI Chat Completions | `OPENAI_API_KEY` |
| `anthropic://...` | Anthropic Messages API | `ANTHROPIC_API_KEY` |
| `gemini://...` | Google Gemini API | `GEMINI_API_KEY` |
| `ollama://...` | Local Ollama (`http://localhost:11434`) | None required |
| `openrouter://...` | OpenRouter API | `OPENROUTER_API_KEY` |

---

## CLI Reference

- `kalpa init [--force]` — Initialize `.kalpa/` and starter `kalpa.toml`
- `kalpa run [TARGET]` — Discover `@eval_test` suites and run with caching, tracing, and 3-tier evaluation
- `kalpa baseline [set <run_id> | show | list]` — Manage named baselines in SQLite
- `kalpa diff [BASELINE] [CANDIDATE] [--ci] [--markdown] [--html]` — Case-by-case regression diff & CI gate
- `kalpa credits [--run-id] [--limit]` — DeepSeek unit-economics & credit savings ledger
- `kalpa attest [RUN_ID] [--out] [--verify]` — Generate or verify SHA-256 Merkle run attestations
- `kalpa report [RUN_ID] [--diff-baseline] [--out]` — Generate single-file interactive HTML dashboard
