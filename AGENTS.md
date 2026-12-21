# Antigravity Project Memory — `kalpa-eval`

Antigravity automatically reads `AGENTS.md` (the Antigravity equivalent of `CLAUDE.md` / `GEMINI.md`; global rules live in `~/.agents/AI-CORE.md`, project rules in `AGENTS.md` or `.agents/rules/*.md`).

## Quick Orientation
- **Live session handoff:** Read [`HANDOFF.md`](HANDOFF.md) first (keep `<= 15` lines, gitignored).
- **Lab notebook (append-only work log):** [`research/LOG.md`](research/LOG.md) — append one dated entry per session (`Did` / `Saw` / `Changed & why`).
- **Architectural Decisions (ADRs):** [`research/decisions/`](research/decisions/) (`0001+`, copy `TEMPLATE.md`). Record every mathematical rule, benchmark assumption, and design shift BEFORE citing results.
- **Primary papers & Zotero:** [`research/papers/README.md`](research/papers/README.md) (19 downloaded PDFs + `kalpa_eval_papers.bib`).
- **Whitepaper & Figures:** [`research/paper/`](research/paper/).

## Commands & Verification
- **Run tests:** `.venv\Scripts\python.exe -m pytest -v`
- **Strict type-check:** `.venv\Scripts\python.exe -m mypy src tests examples`
- **Lint:** `.venv\Scripts\python.exe -m ruff check src tests examples`
- **Data / plotting scripts:** `py -3.10 <script.py>` (has `matplotlib`, `numpy`, `scipy`, `pypdf`).

## Non-Negotiable Grounding Rules
1. Never present `mock://` offline simulation results as live production LLM results — label mock simulations explicitly.
2. Always include confidence intervals / calibration variance (`Miller` CLT/Clustered + `Rogan-Gladen`) alongside point pass rates.
3. Update `research/LOG.md` and `HANDOFF.md` at the end of every working session; only commit/push when explicitly asked by the user.
