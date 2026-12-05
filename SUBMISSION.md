Submission Header: Problem 1 – High-Precision Bond Pricing Engine
Candidate Name: Narain Ram R M
Institution & Roll Identifier: Vellore Institute of Technology, Chennai | 23BRS1052
GitHub Repository Link: https://github.com/narainram18/yubi-assessment
Target Commit Hash: 190f09e9330cef3f609507336d878c1d991d3d6d (docs-only commits follow; the submitted SHA is the commit tagged submission-final)

1. Problem Definition
Fixed-income pricing requires exact parity across day-count, schedule, and business-day conventions (`30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA`) plus portfolio throughput under determinism, per-row isolation, non-finite guards, and config-driven updates.

2. Solution Approach with Use Case
Mulya pairs a 50-digit pure-`Decimal` reference engine (no-float AST/runtime checks) with a NumPy `float64` batch engine (`price_batch`, `yield_batch`). It supports fixed-bullet, zero-coupon, and amortizing bonds under `street_periodic` (`w=YearFrac(s,n)/YearFrac(p,n)`, `AI=Principal*c*YearFrac(p,s)`) and `yearfrac_compounded`, Brent/Newton YTM, analytic/bump risk, Z-spread, and Yield-to-Worst. Issuance use case: linear OLS demand (`Q=a-bP`, `e(P)=-bP/(a-bP)`) on a synthetic seeded order book (`data/sample/`) recovers `a,b` inside 95% CIs (`R2=0.9231`), peaks revenue at `P*=104.3364` (`e=-1.0000`), and solves clearing price `99.5492` (exact yield `7.3597%` vs `7.3594%` duration).

3. User Interface Design
A single-file offline workbench (`ui/index.html`, no external URLs, enforced by a test) calls the API for pricing, yield, risk and elasticity. It has light/dark modes, SVG price-yield and demand charts, a cash-flow table and structured HTTP 422 error banners. Curve pricing, YTW and batch are exposed through the API and the CLI (`price`, `yield`, `risk`, `batch`, `curve-price`, `ytw`, `elasticity`, `demo`). Screenshots: `docs/screenshots/`.

4. System Architecture & Technical Approach
Rules load from `config/conventions.yaml` (`MULYA_CONFIG`, mtime-cached); six live drills verify config-only changes. Batch pricing packs masked matrices with fixed column-order summation (I10), cached term sheets (`13.73x` warm 10k speedup), and `chunk_size` memory bounds. FastAPI rejects `NaN`/`Infinity`. Lockfiles (`requirements*.lock`) and digest-pinned non-root `python:3.12.13-slim-bookworm` clean-build cold (`--no-cache`) in `50.23s` and pass offline (`--network none`) in `21.53s`.

5. Invariants, Concurrency & Edge Conditions
Hypothesis, parity, and API-fuzz suites verify I1–I15 (17 property tests × 5 seeds × 2,000 examples, `0` failures), backed by dev-only QuantLib 1.44 oracle checks (`data/oracle/`, noting `30/360 US` day-31 and street-discounting diffs) and 3 × 127 flake-free runs. Native `make test` runs `127` tests (`128` with `slow`); container `make run` runs `42` core tests plus demos (`~22s`). Guards isolate post-maturity, degenerate `30/360`, extrapolation, fuzzing (`0` 500s/`NaN`s), `BatchRowError`, and concurrent calls.

6. Empirical Benchmarks & Performance Metrics
All market data (curve, order books, calendar) is synthetic/sample. Measured on Windows (`i5-11320H`, Python 3.12.13, NumPy 2.5.5, `seed=20261204`) and Linux Docker (`WSL2`, 4 cores):
- **Scalar p50 (Ref vs Fast):** `price_from_yield` `0.4807ms` vs `0.5698ms` (`0.84x` native; `0.97x` Docker); `yield_from_price` `1.9200ms` vs `1.4426ms` (`1.33x` native; `1.47x` Docker).
- **Batch (`N=5,000`):** `price_batch` `111.98x` speedup (`108.45x` Docker), max rel error `8.044e-16`; `yield_batch` `182.78x` (`234.75x` Docker), max rel error `1.454e-13` (`1.477e-13` Docker).
- **Warm 100k:** native `1.5043s` (`66,476.5` bonds/s, `845.65 MiB` traced, `933.23 MiB` RSS; up `4.82x` from `13,787.5`/s before the Phase 8b optimizations); chunked peak `92,310.5`/s native (`chunk_size=1000`, `15.71 MiB` traced) and `101,908.8`/s Docker (`chunk_size=5000`).
- **Parity (`1e-12` bound):** `100k` bonds max rel `1.015e-14` (`street_periodic`), `2.472e-14` (`yearfrac_compounded`); 5 unseen 5k seeds `<= 9.148e-15`.

7. Trade-Off Analysis & Scalability Limits
Exact `Decimal` pricing is about two orders of magnitude slower than the float64 batch engine, and the fast engine is not faster for a single bond (`0.84x` native) because of matrix packing. Profiling at N=100k: cold runs spend `93.5%` in per-row validation and schedule generation (`15.8s`, `~6.3k` bonds/s); the schedule cache and config fixes cut the warm breakdown total to `1.34s` (validation share `20.9%`, `~0.28s`). At 10x (1M bonds) this extrapolates to `~160s` cold, and unchunked padded matrices need `~6.2 GiB`, which `chunk_size` bounds (`15.71 MiB` traced at 100k). Remediation: columnar (Arrow-style) ingest, persisted schedules keyed by term sheet, Numba/Rust kernels, sharding by convention. Bit-identity across OSes stops at `libm` 1-ULP differences.

8. AI Assistance Audit Log
Tools: Google Antigravity (model(s): Gemini Hydrogen 4 (Extra High)) wrote and tested the code from step-by-step prompts; Claude (Anthropic), in a separate chat, was used for planning, prompt writing and reviewing results. Every claim was re-verified by tests. Incidents (`AI_LOG.md`): (1) ACT/ACT ICMA single-period check misclassified a leap-year span (`2024-02-28..2024-03-31`, `0.002604` error vs QuantLib 1.44); replaced exact date-equality heuristic with single-step boundary check preserving stub bounds. (2) A float64 yield tolerance of `1e-9` failed in Linux Docker (residual `1.16e-8` at face 10,000); fixed with a price-scaled tolerance. (3) A hardcoded Windows golden SHA-256 broke under glibc; now scoped per-OS plus intra-OS determinism. (4) A 2,000-example fuzz found a 3-day call implying a `10.78B%` yield; the generator now enforces at least 30 days while the solver still raises `NonConvergence`.
