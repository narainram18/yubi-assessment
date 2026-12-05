Submission Header: Problem 1 – High-Precision Bond Pricing Engine
Candidate Name: Narain Ram R M
Institution & Roll Identifier: Vellore Institute of Technology, Chennai | 23BRS1052
GitHub Repository Link: https://github.com/narainram18/yubi-assessment
Target Commit Hash: 190f09e9330cef3f609507336d878c1d991d3d6d (final SHA is the tagged main commit)

1. Problem Definition
Institutional bond pricing demands exact parity across heterogeneous day-count, schedule, and business-day conventions (`30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA`) alongside high-throughput portfolio valuation. Systems must stay deterministic, isolate invalid bonds per row without poisoning batches, reject non-finite inputs, and accept convention updates via configuration without code edits.

2. Solution Approach with Use Case
Mulya pairs a 50-digit pure-`Decimal` reference engine (floats forbidden by AST and runtime checks) with a NumPy `float64` vectorized batch engine (`price_batch`, `yield_batch`). Capabilities span fixed-bullet, zero-coupon, and amortizing bonds under `street_periodic` (`w=YearFrac(s,n)/YearFrac(p,n)`, `AI=Principal*c*YearFrac(p,s)`) and `yearfrac_compounded` discounting, bracketed Brent plus guarded-Newton YTM solving, analytic/bump risk, zero-curve Z-spread, and callable/putable Yield-to-Worst. Primary-issuance use case: linear OLS demand (`Q=a-bP`, `e(P)=-bP/(a-bP)`) on a synthetic seeded order book (`data/sample/`) recovers `a,b` within bootstrap 95% CIs (`R2=0.9231`), locates revenue maximum `P*=104.3364` (`e=-1.0000`), and solves clearing price (`99.5492`) and exact yield (`7.3597%` vs `7.3594%` duration approximation).

3. User Interface Design
A single-file offline workbench (`ui/index.html`, zero external CDN links verified by test) talks to FastAPI endpoints (`/price`, `/yield`, `/risk`, `/curve-price`, `/ytw`, `/batch`, `/elasticity`, `/sample`, `/health`) alongside the `mulya` CLI (`demo`, `elasticity`, `batch`, `price`, `yield`, `risk`, `curve-price`, `ytw`). It provides light/dark modes, SVG price-yield curves, cash-flow tables, synthetic order-book elasticity charts, and HTTP 422 `MulyaError` banners (`docs/screenshots/ui_pricing.png`, `ui_elasticity.png`, `ui_dark_error.png`).

4. System Architecture & Technical Approach
Rules load from `config/conventions.yaml` (`MULYA_CONFIG`, `stat`-mtime cached); six live drills confirm convention edits require zero code changes. Vectorized pricing packs padded matrices with explicit masks and fixed column-order summation for bit-identical determinism (I10), thread-safe term-sheet caching (`13.73x` warm 10k speedup), and memory chunking (`chunk_size`). FastAPI custom JSON rejects `NaN`/`Infinity`. Dependencies use hash-pinned lockfiles (`requirements*.lock`) on digest-pinned non-root `python:3.12.13-slim-bookworm`; clean-room `git clone` builds cold (`--no-cache`) in `50.23s` and runs offline (`--network none`) in `21.53s`.

5. Invariants, Concurrency & Edge Conditions
Hypothesis property tests enforce invariants I1–I14 across 17 tests × 5 seeds × 2,000 examples (`0` failures), backed by dev-only QuantLib 1.44 oracle fixtures (`data/oracle/`, documenting `30/360 US` day-31 and street-discounting divergences) and 3 × 127 flake-free test runs. Native `make test` runs all `127` non-slow tests (`128` with 100k `slow`), while container `make run` executes `42` core invariant tests plus sample demos (`22.11s` warm). Guards isolate post-maturity settlement, zero-exponent `30/360` degeneracy, extrapolation limits, API fuzzing (`0` 500s/`NaN`s), and `BatchRowError`. Concurrent requests match sequential results identically.

6. Empirical Benchmarks & Performance Metrics
Measured on Windows (`i5-11320H`, Python 3.12.13, NumPy 2.5.5, `seed=20261204`) and Linux Docker (`WSL2`, 4 cores):
- **Scalar p50 (Ref vs Fast):** `price_from_yield` `0.4807ms` vs `0.5698ms` (`0.84x` native; `0.97x` Docker); `yield_from_price` `1.9200ms` vs `1.4426ms` (`1.33x` native; `1.47x` Docker).
- **Batch (`N=5,000`):** `price_batch` `111.98x` speedup (`108.45x` Docker), max rel error `8.044e-16`; `yield_batch` `182.78x` (`234.75x` Docker), max rel error `1.454e-13` (`1.477e-13` Docker).
- **Warm 100k:** native `1.5043s` (`66,476.5` bonds/s, `845.65 MiB` traced, `933.23 MiB` RSS; up `4.82x` from `13,787.5`/s pre-cache); chunked peak `92,310.5`/s native (`chunk_size=1000`, `15.71 MiB` traced) and `101,908.8`/s Docker (`chunk_size=5000`).
- **Parity (`1e-12` bound):** `100k` bonds max rel `1.015e-14` (`street_periodic`), `2.472e-14` (`yearfrac_compounded`); 5 unseen 5k seeds `<= 9.148e-15`.

7. Trade-Off Analysis & Scalability Limits
Exact `Decimal` pricing trades ~`112x` batch throughput for arbitrary-precision compliance, while single-bond vectorization trails slightly (`0.84x`) from matrix packing. `cProfile` showed cold `100k` runs spending `93.5%` in validation/schedule setup (`15.79s`, repeated OS path/calendar lookups), cut by thread-safe caching to `20.9%` (`1.34s` warm total). Unchunked `100k` memory (`0.62 GiB` arrays, `933.23 MiB` RSS) drops to `15.71 MiB` traced via `chunk_size=1000`. Cross-OS bit identity stops at C `libm` 1-ULP differences; Yubi production scale needs distributed caches.

8. AI Assistance Audit Log
Developed in Google Antigravity IDE (exact session LLM identifier(s) to be confirmed by candidate). Logged `AI_LOG.md` incidents: (1) ACT/ACT ICMA single-period check failed on `2024-02-28..2024-03-31` (`0.002604` vs QuantLib); fixed with 5-day boundary tolerance. (2) Unscaled float64 yield tolerance (`1e-9`) failed in Linux Docker (`1.16e-8` glibc residual on `F=10,000`); fixed via `max(1.0,target)` scaling. (3) Hardcoded Windows MSVC golden SHA-256 broke under Docker `glibc 2.36`; scoped static hash to `win32` plus intra-OS determinism. (4) 2,000-example fuzz hit a 3-day call yielding `10.78B%`; set `>=30`-day test floor in `I14` generator while preserving solver bounds.
