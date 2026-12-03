# yubiprice — High-Precision Bond Pricing Engine

> Yubi Engineering Campus Challenge | Problem 1: High-Precision Bond Pricing Engine

## Quick Start (One-Command Run)

```bash
make run
```

*(Phase 0 scaffold in progress. Full Docker pipeline, pricing demos, invariant verification, reduced benchmark, and elasticity demo will run end-to-end under 3 minutes once implemented.)*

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

See [YUBI_PLAN.md](YUBI_PLAN.md) for the complete specification and phase plan.
