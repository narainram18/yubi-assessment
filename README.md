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
- [data/sample/](data/sample/) contains **synthetic seeded** sample fixtures ([sample_bond.json](data/sample/sample_bond.json), [sample_order_book.json](data/sample/sample_order_book.json)) generated with explicit seeds for regression and demo runs.

## Primary-Issue Elasticity Module (`yubiprice.elasticity`)

- Models primary-issue demand as linear $Q(P) = a - bP$ ($a > 0, b > 0$) with local point elasticity $e(P) = -bP/(a - bP)$, proceeds-maximizing price $P^* = a/(2b)$ where $e(P^*) = -1$, target clearing price $P_{\text{clear}} = (a - Q_{\text{target}})/b$, exact & duration-approximated (`dP/dy ≈ -D_mod * P_dirty`) yield equivalents, and deterministic seeded bootstrap 95% CIs.
- Includes a secondary local log-log (`ln Q = alpha + eps * ln P`) constant-elasticity estimator strictly for local sensitivity diagnostics (not revenue maximization, as constant-elasticity curves have no interior optimum).
- **Assumptions & limits:** sample order books are **synthetic**; linear demand is a local approximation bounded strictly by $Q(P) > 0$ ($P < a/b$) and cannot capture sudden institutional cliff demand or regime breaks outside the observed quote range.
- Run demo directly: `python -m yubiprice.elasticity --demo` (also executed automatically inside `make run`).
