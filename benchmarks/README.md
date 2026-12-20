# Kalpa Benchmark Suite

Reproducible 4-strategy unit-economics and verdict-agreement benchmark comparing:

1. **A. Naive Baseline:** Uncached frontier Tier-3 judge for every check at Peak (`1.0x`) rate.
2. **B. Kalpa Tiered (Cold Cache, Peak `1.0x`):** Tier 1 deterministic checks + Tier 2 fast judge + selective Tier 3 escalation.
3. **C. Kalpa Tiered + SHA-256 Cache (Peak `1.0x`):** Adds L1 + SQLite WAL content-addressable cache across incremental PR runs (`--repeat-ratio 0.60`).
4. **D. Kalpa Full Playbook (Cache + Off-Peak `0.5x`):** Combines tiering, SHA-256 caching, and `0.5x` off-peak batch pricing.

---

## Run Offline (Zero API Keys, 500 Cases)

```powershell
.venv\Scripts\python.exe benchmarks/run_benchmark.py --cases 500 --repeat-ratio 0.60 --mode mock
```

## Run Live Against DeepSeek vs. GPT-4o Baseline

```powershell
$env:DEEPSEEK_API_KEY = "sk-..."
$env:OPENAI_API_KEY = "sk-..."

.venv\Scripts\python.exe benchmarks/run_benchmark.py `
  --cases 100 `
  --repeat-ratio 0.60 `
  --mode live `
  --agent-model deepseek://deepseek-chat `
  --judge-fast deepseek://deepseek-chat `
  --judge-heavy deepseek://deepseek-reasoner `
  --naive-judge openai://gpt-4o
```

Outputs are written to `benchmarks/results/benchmark_summary.json` and `benchmarks/results/benchmark_report.md`.

---

## Observed 500-Case Offline Results (`mock://`, `repeat_ratio=60%`)

| Strategy | T1 / T2 / T3 | Cache Hit Rate | Credits | Est. USD | Savings vs. Naive | Verdict Agreement |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| A. Naive (Uncached Tier-3 Peak) | 0 / 0 / 1000 | 0.0% | 270.0198 | $0.2700 | **0.0%** | 100.0% |
| B. Kalpa Tiered (Cold Cache, Peak 1.0x) | 1000 / 400 / 100 | 0.0% | 84.8098 | $0.0848 | **68.6%** | 100.0% |
| C. Kalpa Tiered + SHA-256 Cache (Peak 1.0x) | 1000 / 400 / 100 | 60.0% | 33.9260 | $0.0339 | **87.4%** | 100.0% |
| D. Kalpa Full Playbook (Cache + Off-Peak 0.5x) | 1000 / 400 / 100 | 60.0% | 16.9630 | $0.0170 | **93.7%** | 100.0% |
