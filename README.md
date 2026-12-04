# yubiprice — High-Precision Bond Pricing Engine

> Yubi Engineering Campus Challenge | Problem 1: High-Precision Bond Pricing Engine

## Quick Start (One-Command Run)

```bash
make run
```

Equivalent command without `make`:

```bash
docker build -t yubiprice . && docker run --rm yubiprice
```

Runs `docker build` (non-root container `appuser`, hash-pinned dependencies, zero runtime network access required via `docker run --rm --network none yubiprice`) and executes the curated fast container subset (`pytest -m "container and not oracle_live and not slow"`, `42` tests covering core invariants `I1`–`I11`, `I13`–`I15`, QuantLib/Excel oracle parity, determinism, and elasticity), sample portfolio pricing demo (`python -m yubiprice.cli demo`), reduced benchmark (`benchmarks/run_bench.py --quick`), and elasticity demo (`python -m yubiprice.elasticity --demo`) end-to-end well under 3 minutes.

To run the full local suite (`pytest -m "not slow"`: `127` tests locally with QuantLib, `120 passed + 7 oracle_live skipped` in CI/clean Python without QuantLib) or every test including the `100k` parity stress test (`128` total):

```bash
make test      # all non-slow unit, property, parity, generalization, drill, CLI, API, and smoke tests
make test-all  # everything including 100k slow parity stress
```

For the full local benchmark suite (`N = 1k..1M`, `>= 5` repeats with median/IQR, cold/warm `cProfile`, and `1M` chunk sweep -> [benchmarks/results/summary.md](benchmarks/results/summary.md)):

```bash
make bench
```

> **Performance scope note:** The vectorized `float64` engine (`fast` / `batch.py`) targets multi-bond portfolios (delivering ~`76x`–`112x` price and ~`183x`–`357x` yield warm-batch speedups over `Decimal` at `~8.0e-16`–`1.5e-13` parity). For single-bond (`N = 1`) scalar calls, matrix setup/packing matches or slightly trails the scalar `Decimal` engine (`0.84x` native / `0.97x` Docker on price) rather than speeding it up.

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
- [data/sample/](data/sample/) contains **synthetic seeded / hand-written** sample fixtures ([sample_bond.json](data/sample/sample_bond.json), [sample_portfolio.json](data/sample/sample_portfolio.json), [sample_order_book.json](data/sample/sample_order_book.json), [curve.json](data/sample/curve.json), [callable_bond.json](data/sample/callable_bond.json)) clearly marked synthetic for regression and demo runs.

## CLI, FastAPI Service, and Offline UI

### CLI Examples (`python -m yubiprice.cli` / `make cli`)

```bash
make cli ARGS="demo"
make cli ARGS="price --bond data/sample/sample_bond.json --settlement 2025-04-10 --yield 0.075"
make cli ARGS="yield --bond data/sample/sample_bond.json --settlement 2025-04-10 --price 98.9970"
make cli ARGS="risk --bond data/sample/sample_bond.json --settlement 2025-04-10 --yield 0.075"
make cli ARGS="curve-price --bond data/sample/sample_bond.json --curve data/sample/curve.json --settlement 2025-04-10 --spread 0.005"
make cli ARGS="ytw --bond data/sample/callable_bond.json --settlement 2025-04-10 --price 103.5"
make cli ARGS="batch --input data/sample/sample_portfolio.json"
make cli ARGS="elasticity --demo"
```

### Local API & Offline UI (`make serve` / `make serve-local`)

```bash
# Containerized UI + API bound locally to 127.0.0.1:8000 (Docker binds 0.0.0.0 inside container)
make serve

# Or run natively bound strictly to 127.0.0.1:8000 (local unauthenticated demo service)
make serve-local
```

- **Endpoints:** `GET /` (offline UI [ui/index.html](ui/index.html)), `GET /health`, `GET /sample`, `POST /price`, `POST /yield`, `POST /risk`, `POST /curve-price`, `POST /ytw`, `POST /batch` (bounded, per-row isolation), and `POST /elasticity`. Typed domain failures map to HTTP `422` without `NaN`/`inf`.
- **Offline UI:** Zero external CDNs, fonts, or third-party scripts; loads conventions/samples from `/health` and `/sample`, renders inline SVG Price–Yield and Primary-Issue Demand curves, supports light/dark themes, and escapes all dynamic values safely via `textContent`.

![Valuation Workbench Light Mode](docs/screenshots/ui_pricing.png)
![Primary-Issue Demand Elasticity SVG](docs/screenshots/ui_elasticity.png)
![Dark Mode and Error Isolation](docs/screenshots/ui_dark_error.png)

## Primary-Issue Elasticity Module (`yubiprice.elasticity`)

- Models primary-issue demand as linear $Q(P) = a - bP$ ($a > 0, b > 0$) with local point elasticity $e(P) = -bP/(a - bP)$, proceeds-maximizing price $P^* = a/(2b)$ where $e(P^*) = -1$, target clearing price $P_{\text{clear}} = (a - Q_{\text{target}})/b$, exact & duration-approximated (`dP/dy ≈ -D_mod * P_dirty`) yield equivalents, and deterministic seeded bootstrap 95% CIs.
- Includes a secondary local log-log (`ln Q = alpha + eps * ln P`) constant-elasticity estimator strictly for local sensitivity diagnostics (not revenue maximization, as constant-elasticity curves have no interior optimum).
- **Assumptions & limits:** sample order books are **synthetic**; linear demand is a local approximation bounded strictly by $Q(P) > 0$ ($P < a/b$) and cannot capture sudden institutional cliff demand or regime breaks outside the observed quote range.
- Run demo directly: `python -m yubiprice.elasticity --demo` (also executed automatically inside `make run`).

## Curve Spreads & Embedded Optionality (Decimal Reference Engine)

- **Zero Curve & Z-Spread (`yubiprice.curve`):**
  - Benchmark zero curves ([data/sample/curve.json](data/sample/curve.json) is **SYNTHETIC** sample data) define **continuously compounded** zero rates $r(t)$ on `ACT/365F` year fractions $t$ measured from settlement, with selectable interpolation (`linear_zero` on $r(t)$ or `log_linear_df` on $\ln DF(t) = -r(t) t$). Short-end tenors $0 \le t \le t_0$ hold $r_0$ flat; tenors $t > t_{\max}$ raise `InvalidCurve` unless `allow_flat_extrapolation=True` is explicitly set.
  - Bond present value with continuous Z-spread $s$ is $P_{\text{dirty}}(s) = \sum_k CF_k \, DF(t_k) \, e^{-s t_k}$, inverted cleanly by bracketed pure-`Decimal` Brent + Newton polishing (`z_spread_from_price`). Notice continuous curve/spread compounding differs intentionally from `price_bond`'s periodic YTM ($y = f(e^{(r+s)/f}-1)$ on flat continuous rate $r+s$ under `ACT/365F` + `yearfrac_compounded`).
- **Callable / Putable Bonds & YTW (`yubiprice.optionality`):**
  - `BondTermSheet` accepts optional strictly ordered `call_schedule` and `put_schedule` (`issue_date < date < maturity_date`, positive clean redemption prices).
  - Each future exercise date ($T_e > s$; expired dates $\le s$ are skipped) evaluates truncated cash flows ending at $T_e$ with redemption price (plus short-stub coupon interest if $T_e$ falls mid-period). Issuer calls cap upside so holder Yield-to-Worst satisfies $\text{YTW} = \min(\text{YTM}, \{\text{YTC}_i\}) \le \text{YTM}$, while holder puts are reported per put date and summarized via $\max(\text{YTM}, \{\text{YTP}_j\})$ (`optimal_put_yield`). Reference engine only (`fast`/batch remains unextended for embedded options).

## Changing Conventions Live

All market conventions and calendars live in data ([config/conventions.yaml](config/conventions.yaml) and [config/calendars/in_holidays.csv](config/calendars/in_holidays.csv)) and reload automatically on file modification (or point `YUBIPRICE_CONFIG=/path/to/custom.yaml` to test without editing repo files):

| Live Change Drill | Where to Edit (`config/conventions.yaml` or JSON/CSV) | Exact Key / Line | Verified By |
| :--- | :--- | :--- | :--- |
| Settlement lag `T+1 -> T+2` | [config/conventions.yaml](config/conventions.yaml#L11) | `defaults.settlement_lag_days: 2` | `test_drill_a_settlement_lag_t1_to_t2` |
| Rounding mode & decimals | [config/conventions.yaml](config/conventions.yaml#L16-L18) | `defaults.rounding.price_decimals`, `defaults.rounding.mode` | `test_drill_b_rounding_mode_and_price_decimals` |
| Frequency or day-count | Term-sheet JSON or [config/conventions.yaml](config/conventions.yaml#L7-L10) | `frequency` / `day_count` (or `defaults.{frequency,day_count}`) | `test_drill_c_frequency_and_daycount_term_sheet_and_defaults` |
| Discounting convention | [config/conventions.yaml](config/conventions.yaml#L13) or CLI/API | `defaults.discounting: "yearfrac_compounded"` | `test_drill_d_discounting_mode_street_vs_yearfrac_without_code_edit` |
| Add new holiday to calendar | [config/calendars/in_holidays.csv](config/calendars/in_holidays.csv) (`file` on [line 58](config/conventions.yaml#L58)) | Append `YYYY-MM-DD,Name,IN` row | `test_drill_e_adding_new_holiday_to_calendar_csv` |
| Business-day convention | [config/conventions.yaml](config/conventions.yaml#L8) or term-sheet JSON | `defaults.business_day_convention: "Following"` | `test_drill_f_business_day_convention_change` |

## Stress & Generalization Checks

- High-example property sweeps run without modifying test files via `HYPOTHESIS_PROFILE=stress pytest tests/property` (`max_examples=2000`, selectable per seed with `--hypothesis-seed=<N>`).
