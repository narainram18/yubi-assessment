**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Narain Ram R M

**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BRS1052

**GitHub Repository Link:** https://github.com/narainram18/yubi-assessment

**Target Commit Hash:** 190f09e9330cef3f609507336d878c1d991d3d6d

_Later commits add only documentation. The submitted commit is tagged `submission-final`._

## 1. Problem Definition

- Price bonds exactly under mixed conventions: six day-counts (`30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA`), schedules and business-day rules.
- Stay deterministic at portfolio scale: one bad bond must not poison a batch, NaN/Infinity must never escape, and convention changes need configuration, not code.

## 2. Solution Approach with Use Case

**User journey:**

1. Enter a term sheet (bullet, zero-coupon, amortizing, optional call/put) and settlement date via UI, CLI or API.
2. Mulya validates it and builds the schedule from `config/conventions.yaml`.
3. Give a yield or price; get clean, dirty, accrued, duration, convexity, DV01.
4. Send many bonds to `/batch`; each row succeeds or returns its own typed error.
5. Optionally price off a zero curve (Z-spread) or get Yield-to-Worst.
6. Issuer use case: fit a synthetic order book `Q=a-bP`. Revenue peaks at `P*=104.3364` (`e=-1`); clearing price `99.5492` implies yield `7.3597%` (duration approximation `7.3594%`); true `a,b` fall inside 95% CIs.

**Decision trade-offs:**

- Exact `Decimal` reference plus fast `float64` batch engine, with parity tests proving agreement.
- Conventions in config, so they can change live.
- Two discounting modes (`street_periodic`, Excel-style; `yearfrac_compounded`, QuantLib-style) because they differ on ACT/360, ACT/365F and 30/360 US day-31.
- Linear demand, since constant elasticity has no revenue maximum.

## 3. User Interface Design

A single-file offline page (`ui/index.html`, no external URLs, test-enforced) offers pricing, yield, risk and elasticity, with light/dark modes, SVG price-yield and demand charts, a cash-flow table and structured error banners. Curve pricing, YTW and batch run via API and CLI.

## 4. System Architecture & Technical Approach

**Formulation:**

- Dirty price `Σ CF_k/(1+y/f)^(w+k)`, `w=YearFrac(s,n)/YearFrac(p,n)`; accrued `=Principal·c·YearFrac(p,s)`; clean = dirty − accrued.
- Yield by bracketed Brent plus Newton polish; analytic duration, convexity, DV01 checked against a ±1bp bump.
- Z-spread `Σ CF·DF(t)·e^(−s·t)`; YTW = min(YTM, call yields).

**Data structures and algorithms:**

- 50-digit `Decimal` reference engine (no-float AST checks).
- Padded, masked NumPy matrices with fixed column-order summation (bit-identical, I10); cached term sheets and `chunk_size` bound time and memory.
- Hash-pinned lockfiles and a digest-pinned non-root image: cold build `50.23s`, offline run `21.53s`.

## 5. Invariants, Concurrency & Edge Conditions

**Invariants:**

- I1–I15 verified by Hypothesis, parity and API-fuzz suites: 17 property tests × 5 seeds × 2,000 examples, `0` failures.
- QuantLib 1.44 cross-checks (`data/oracle/`); known `30/360 US` day-31 and street-discounting differences are asserted.
- `make test` runs `127` tests; `make run` runs `42` core tests plus demos.

**Edge cases tested:** post-maturity settlement, degenerate `30/360` zero exponent, curve extrapolation, malformed/NaN fuzzing (`0` HTTP 500s), per-row `BatchRowError`, concurrent calls matching sequential results.

## 6. Empirical Benchmarks & Performance Metrics

**Environment:** all market data is synthetic/sample. Windows `i5-11320H`, Python 3.12.13, NumPy 2.5.5, `seed=20261204`; Linux Docker (`WSL2`, 4 cores).

- **Scalar p50 (Ref vs Fast):** `price_from_yield` `0.4807ms` vs `0.5698ms` (`0.84x`); `yield_from_price` `1.9200ms` vs `1.4426ms` (`1.33x`).
- **Batch (`N=5,000`):** price `111.98x` (error `8.044e-16`); yield `182.78x` (error `1.454e-13`).
- **Warm 100k:** `66,476.5` bonds/s (`4.82x` over `13,787.5`/s before optimization); Docker chunked peak `101,908.8`/s.
- **Parity (`1e-12` bound):** 100k bonds `<= 2.472e-14`; five unseen 5k seeds `<= 9.148e-15`.

## 7. Trade-Off Analysis & Scalability Limits

**Trade-offs:**

- `Decimal` is about two orders of magnitude slower than batch; for a single bond the fast engine is not faster (`0.84x`) because of packing.
- Cross-OS bit-identity stops at `libm` 1-ULP differences.

**Bottlenecks at 10x:**

- At 100k, cold runs spend `93.5%` in validation and schedule generation (`~6.3k` bonds/s); caching cut the warm total to `1.34s`.
- At 1M: `~160s` cold (linear extrapolation, not measured) and `~6.2 GiB` of unchunked matrices; `chunk_size` bounds memory (`15.71 MiB` at 100k).

**Remediation:** columnar ingest, persisted schedules, Numba/Rust kernels, sharding by convention.

## 8. AI Assistance Audit Log

**Tools:** Google Antigravity (Gemini Hydrogen 4 (Extra High)) wrote and tested the code from prompts; Claude (Anthropic), in a separate chat, helped with planning, prompts and reviewing results.

**Flawed AI output found and fixed (`AI_LOG.md`):**

1. ACT/ACT ICMA misclassified a leap-year span (error `0.002604` vs QuantLib); fixed with a boundary check.
2. A `1e-9` float64 yield tolerance failed in Linux Docker (residual `1.16e-8`); fixed with price-scaled tolerance.
3. A hardcoded Windows SHA-256 broke under glibc; now per-OS plus intra-OS determinism.
4. Fuzzing found a 3-day call implying `10.78B%` yield; generator now enforces 30 days; solver still raises `NonConvergence`.
