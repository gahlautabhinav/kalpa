# `kalpa` — Deterministic Evaluation & Regression Gates for Non-Deterministic AI

`kalpa` is a local-first, Git-native LLM & Agent Evaluation CLI, Python SDK, interactive TUI (`kalpa tui`), and single-file HTML telemetry dashboard modeled on **DeepSeek's unit-economics & efficiency playbook**.

---

## Why `kalpa`?

1. **Zero-Friction Developer Experience:** `pytest`-style async test discovery (`@eval_test`), `contextvars`-isolated multi-step agent tracing (`@trace_span`), fluent assertions (`expect()`), interactive terminal browsing (`kalpa tui`), and `git diff`-style regression analysis (`kalpa diff`) backed solely by local SQLite WAL (`.kalpa/state.db`). Zero Docker, zero external servers.
2. **Up to ~80%+ Lower Evaluation Cost (DeepSeek Playbook):**
   - **SHA-256 Content-Addressable Caching:** Two-tier L1 + SQLite `kv_cache` deduplicates identical LLM completions and semantic judge verdicts across runs.
   - **3-Tier Judge Escalation:** `tier1_deterministic` (0 credits) -> `tier2_fast_judge` -> `tier3_heavy_judge` invoked *only* on borderline scores or low judge confidence.
   - **Off-Peak Batch Scheduling (0.5x Credit Rate):** Automatic `16:30–00:30 UTC` off-peak detection (plus `--offpeak` / `--peak` flags) with full Peak vs. Off-Peak savings tracking (`kalpa credits`).
3. **Verifiable Compliance & CI Gates:** Domain-separated (`0x00` leaf / `0x01` internal) SHA-256 Merkle trees and inclusion proofs (`kalpa attest`) verify every run's case results and economy summary haven't been altered.
4. **Zero-Truncation Guarantee:** Terminal reports, PR Markdown reports, the interactive TUI, and self-contained HTML dashboards render **every single test case and every trace span**—never "top-10" summaries.

---

## Screenshots

### Interactive HTML Telemetry Dashboard (`kalpa report` / `--html`)
![Kalpa HTML Telemetry Dashboard](docs/assets/dashboard.png)

### Interactive Keyboard-Driven Terminal UI (`kalpa tui`)
![Kalpa Interactive TUI](docs/assets/tui.svg)

---

## Architecture

```mermaid
flowchart TB
    CLI["kalpa CLI & TUI (Typer + Rich + Textual)"] --> Runner["core/runner.py (@eval_test + Semaphore Pool)"]
    SDK["kalpa Python SDK (@eval_test, @trace_span, expect)"] --> Runner
    Runner --> Tracer["core/tracer.py (contextvars Span Tree)"]
    Runner --> DSL["core/assertions.py (Fluent expect() Queue)"]
    Runner --> Providers["providers/ (mock:// & httpx Adapters)"]
    Providers --> Cache["economy/cache.py (SHA-256 L1 + SQLite)"]
    DSL --> Router["economy/router.py (Tier 1 -> Tier 2 -> Tier 3)"]
    Router --> Cache
    Router --> Providers
    Router --> Billing["economy/billing.py (Peak 1.0x vs Off-Peak 0.5x)"]
    Providers --> Billing
    Runner --> DB["storage/database.py (SQLite WAL .kalpa/state.db)"]
    Cache --> DB
    Billing --> DB
    DB --> Diff["diff/engine.py & diff/merkle.py"]
    Diff --> Reports["reporting/ (TUI, Terminal, PR Markdown, Single-File HTML)"]
```

### Repository Layout

```text
kalpa/
├── pyproject.toml                       # Hatchling build, dependencies, mypy/ruff/pytest config
├── .github/workflows/kalpa-ci.yml       # CI regression gate, PR Markdown comment & artifact upload
├── docs/assets/                         # Dashboard PNG & TUI SVG screenshots
├── src/kalpa/
│   ├── __init__.py                      # Public SDK exports: eval_test, trace_span, expect, EvalContext
│   ├── __main__.py                      # Enables `python -m kalpa`
│   ├── cli.py                           # Typer CLI commands: init, run, diff, baseline, credits, attest, report, tui
│   ├── config.py                        # Zero-config defaults + optional kalpa.toml parser (tomllib)
│   ├── models.py                        # Strict Pydantic v2 domain models & serialization schemas
│   ├── providers/                       # BaseProvider protocol, async httpx adapters, deterministic mock:// models
│   ├── economy/                         # SHA-256 cache, 3-tier judge router, Peak/Off-Peak credit calculator
│   ├── storage/                         # SQLite WAL schema, migrations, transactions, query helpers
│   ├── core/                            # contextvars span tracer, fluent expect() DSL, async semaphore runner
│   ├── diff/                            # Case-by-case diff engine & domain-separated SHA-256 Merkle proofs
│   └── reporting/                       # Rich terminal reports, Textual TUI, PR Markdown, single-file HTML
├── examples/support_agent/              # 3-step tool-calling refund agent + 12-case JSONL benchmark
└── tests/                               # Database/cache, economy/router, tracer/DSL, diff/Merkle, CLI E2E, TUI tests
```

---

## 60-Second Offline Quickstart (Zero API Keys)

### Windows (PowerShell)

```powershell
# 1. Create Python 3.12+ virtual environment & install
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Initialize .kalpa/state.db (SQLite WAL) and starter kalpa.toml
.venv\Scripts\kalpa.exe init

# 3. Run the 12-case support agent suite with deterministic v1 baseline
.venv\Scripts\kalpa.exe run examples/support_agent/test_support_agent.py `
  --model mock://support-agent-v1 `
  --save-baseline

# 4. Run regressed v2 candidate in off-peak mode (0.5x rate) & generate HTML dashboard
.venv\Scripts\kalpa.exe run examples/support_agent/test_support_agent.py `
  --model mock://support-agent-v2-regressed `
  --offpeak `
  --html kalpa-dashboard.html

# 5. Diff baseline vs candidate & enforce CI regression gate (exits 1 on regression)
.venv\Scripts\kalpa.exe diff --ci --markdown kalpa-pr.md --html kalpa-diff.html

# 6. Inspect DeepSeek unit-economics & credit savings ledger
.venv\Scripts\kalpa.exe credits

# 7. Generate & cryptographically verify a Merkle run attestation
.venv\Scripts\kalpa.exe attest --out kalpa-attestation.json
.venv\Scripts\kalpa.exe attest --verify kalpa-attestation.json

# 8. Launch interactive TUI to browse runs, filter cases, and inspect span trees
.venv\Scripts\kalpa.exe tui
```

### Linux / macOS (Bash)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

kalpa init
kalpa run examples/support_agent/test_support_agent.py \
  --model mock://support-agent-v1 \
  --save-baseline

kalpa run examples/support_agent/test_support_agent.py \
  --model mock://support-agent-v2-regressed \
  --offpeak \
  --html kalpa-dashboard.html

kalpa diff --ci --markdown kalpa-pr.md --html kalpa-diff.html
kalpa credits
kalpa attest --out kalpa-attestation.json
kalpa attest --verify kalpa-attestation.json
kalpa tui
```

> Tip: You can also invoke the CLI via `python -m kalpa` or `uvx kalpa`.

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

    # Tier 1: Deterministic assertions (0 credits)
    expect(ctx).to_have_called_tool("lookup_order")
    expect(response.content).not_to_contain("API_KEY")

    # Tier 2 -> Tier 3 Escalation on borderline / low-confidence cases
    expect(response.content).to_satisfy_rubric(
        "Politely confirm or deny refund eligibility based on policy.",
        threshold=0.70,
    )
```

---

## Configuration Reference (`kalpa.toml`)

`kalpa` runs out-of-the-box with zero config, or reads an optional `kalpa.toml` from your project root:

```toml
db_path = ".kalpa/state.db"
max_concurrency = 8
default_baseline = "main"

[providers]
default_model = "mock://support-agent-v1"
judge_fast_model = "mock://judge-fast"
judge_heavy_model = "mock://judge-heavy"
timeout_seconds = 60.0
max_retries = 3

[economy]
cache_enabled = true
borderline_low = 0.45
borderline_high = 0.75
confidence_threshold = 0.75
offpeak_rate_multiplier = 0.5
offpeak_start_utc = "16:30"
offpeak_end_utc = "00:30"

[gate]
max_regressions = 0
min_pass_rate = 0.80
max_score_drop = 0.05
```

**Environment overrides:** `KALPA_DB_PATH`, `KALPA_MODEL`, `KALPA_JUDGE_FAST_MODEL`, `KALPA_JUDGE_HEAVY_MODEL`, `KALPA_OFFPEAK` (`true`/`false`), `KALPA_CACHE` (`true`/`false`).

---

## Supported Providers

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

## CLI & TUI Reference

- `kalpa init [--force] [--with-config/--no-config]` — Initialize `.kalpa/` SQLite WAL workspace and starter `kalpa.toml`
- `kalpa run [TARGET] [--model] [--judge-fast] [--judge-heavy] [--offpeak/--peak] [--no-cache] [--concurrency] [--tag] [--save-baseline] [--baseline-name] [--html] [--json-out] [--strict]` — Discover and run `@eval_test` suites
- `kalpa baseline [set <run_id> | show | list] [--name]` — Manage named baselines in SQLite
- `kalpa diff [BASELINE] [CANDIDATE] [--ci] [--markdown] [--html]` — Case-by-case regression diff & CI quality gate
- `kalpa credits [--run-id] [--limit]` — DeepSeek unit-economics & credit savings ledger
- `kalpa attest [RUN_ID] [--out] [--verify]` — Generate or cryptographically verify SHA-256 Merkle run attestations
- `kalpa report [RUN_ID] [--diff-baseline] [--out]` — Generate single-file interactive HTML telemetry dashboard
- `kalpa tui [RUN_ID]` — Launch interactive keyboard-driven TUI:
  - `1`–`5`: Filter `All` / `Passed` / `Failed` / `Escalated` / `Cached`
  - `/`: Search cases by ID, test name, or output
  - `i` / `d` / `c`: Switch between **Inspector**, **Baseline Diff**, and **Credit Ledger** tabs
  - `r`: Reload from `.kalpa/state.db` · `q`: Quit

---

## Development, Testing & Publishing

```powershell
# Run strict type-checking, linting, and full test suite
.venv\Scripts\python.exe -m mypy src tests examples
.venv\Scripts\python.exe -m ruff check src tests examples
.venv\Scripts\python.exe -m pytest -v

# Build sdist & wheel for PyPI / uvx distribution
uv build
```

Licensed under the Apache-2.0 License.
