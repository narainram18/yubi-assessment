# yubiprice — High-Precision Bond Pricing Engine

> Yubi Engineering Campus Challenge | Problem 1: High-Precision Bond Pricing Engine

## Quick Start (One-Command Run)

```bash
make run
```

Runs `docker build` and executes the container verification suite (`pytest -m "not oracle_live and not slow"`) plus a quick benchmark (`benchmarks/run_bench.py --quick`) end-to-end in under 3 minutes.

For the full local benchmark suite (`N = 1k..1M`, `>= 5` repeats with median/IQR, cold/warm `cProfile`, and `1M` chunk sweep -> [benchmarks/results/summary.md](benchmarks/results/summary.md)):

```bash
make bench
```

> **Performance scope note:** The vectorized `float64` engine (`fast` / `batch.py`) targets multi-bond portfolios (delivering ~17x–100x+ batch speedups over `Decimal` at `1e-15`–`1e-13` parity). For single-bond (`N = 1`) scalar calls, matrix setup/packing matches or slightly trails the scalar `Decimal` engine rather than speeding it up.

## Architecture Flow

```text
Term Sheet (JSON) + Market Data + config/conventions.yaml
        │
        ▼
  Validation (Pydantic) + Calendar & Schedule Generator
        │
        ├──► Decimal Reference Engine (exact money arithmetic, source of truth)
        │         └──► Yield Solver (Brent + Newton polish) + Risk (Mac/Mod/Conv/DV01)
        │         └──► Curve / Z-Spread + Embedded Optionality (YTW)
        │
        └──► Vectorized NumPy Batch Engine (padded cash-flow matrices, per-row isolation)
                  └──► Elasticity Module (linear/logistic demand, planted-elasticity test)
```

## Development Setup (Windows PowerShell)

```powershell
uv venv --python 3.12 .venv
uv pip sync --python .venv\Scripts\python.exe requirements-dev.lock
make test
```

## Sample Data & Oracles

- [config/calendars/in_holidays.csv](config/calendars/in_holidays.csv) is a **sample** Indian fixed-income holiday calendar (weekends + labelled national holidays), fully data-driven via [config/conventions.yaml](config/conventions.yaml).
- [data/oracle/](data/oracle/) stores QuantLib-generated JSON fixtures (created locally via `scripts/gen_oracle.py`) and Excel/LibreOffice hand-check cases (`excel_check_cases.csv`) so the Docker test suite verifies oracle parity without installing QuantLib in the container.
