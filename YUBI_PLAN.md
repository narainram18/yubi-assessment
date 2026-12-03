# YUBI CHALLENGE: MASTER PLAN FOR ANTIGRAVITY

**Chosen problem:** Problem 1, High-Precision Bond Pricing Engine
**Project name:** `yubiprice`
**Candidate:** Narain Ram R M | VIT Chennai | 23BRS1052
**Deadline:** Sunday 5:00 PM IST (hard cutoff). Internal freeze: **Sunday 2:00 PM IST**.

> How to use this file: put it in the repo root as `PLAN.md`, open the repo in Antigravity, and tell the agent: "Read PLAN.md fully. Follow section 2 (Agent Rules) at all times. Execute one phase at a time from section 9 and stop for my review after each phase."

---

## 1. Why this problem, and why it fits Yubi

### 1.1 What Yubi is (research summary)
- Chennai-based fintech, founded 2020 as CredAvenue by Gaurav Kumar and Vineet Sukumar; rebranded to Yubi in 2022. Started as a unified debt/credit marketplace connecting borrowers (corporates) with lenders and investors.
- Product lines: credit marketplace (YubiLoans, Co.Lend, Flow, Pools), underwriting (Corpository/Accumn), collections (Spocto/YuCollect), and **Yubi Wealth**, a "Wealth OS" for fixed income (bonds, alternatives) with a B2B layer for wealth managers/distributors and a B2C app (Aspero) for first-time debt investors.
- Recently expanded into **Yubi Asset Management** and the **Yubi PoleStar** portfolio management service: credit-native, governance-heavy, "see exactly where your capital sits."
- Their stated engineering culture in this challenge: *deterministic, auditable, invariant-driven, adversarially tested systems*, not toy algorithms.

### 1.2 What that means for the pick
Everything Yubi Wealth sells (bonds, NCDs, debentures, fixed-income portfolios) rests on one primitive: **pricing a bond correctly, every time, at scale.** A pricing engine is the foundation under the marketplace, the wealth app, and the PMS. It is also the problem where "correct" is objectively checkable, which maps directly to the 35% Correctness pillar.

### 1.3 Problem comparison (why not the others)

| # | Problem | Verifiable in 3 min on sample data? | Needs external simulator/data we don't have? | Risk of half-finished | Fit to Yubi | Verdict |
|---|---------|------|------|------|------|------|
| 1 | Bond Pricing Engine | Yes, deterministic | No | Low | Core | **PICK** |
| 2 | Illiquid valuation + uncertainty | Partly | Needs real thin-market data | Medium | High | Backup |
| 3 | Market-making agent | Needs their exchange API/tournament | Yes | High | Medium | Skip |
| 4 | Voice-agent safety | Needs call corpus | Yes (synthetic only) | Medium | Medium | Skip |
| 5 | Autonomous PMS (50 accounts, 2 yrs) | Heavy simulation | Needs market sim | High | High (PoleStar) | Skip (too broad for 3 days) |

Problem 1 gives the best ratio of **provable correctness, testability, quantitative depth, and defensibility**. It is the one a student can fully understand line by line, which matters because 20% of the grade is a live defense.

### 1.4 Differentiator (what makes ours stand out)
1. **Two engines, proven equal:** a slow, authoritative `Decimal` reference engine and a fast vectorized batch engine, with property-based tests proving numerical parity within stated tolerances.
2. **Conventions as data, not code:** day-count, business-day, calendar, frequency, and rounding rules live in a registry/config. No hardcoded term sheets or lookup tables (hardcoding = disqualification).
3. **Price elasticity of demand module** (explicitly in the problem statement) tied to Yubi's real use case: primary-issue order books on a marketplace.
4. **Independent oracles:** results cross-checked against Excel (`PRICE`, `YIELD`, `ACCRINT`, `DURATION`) hand-built fixtures and QuantLib (dev-only dependency).
5. **Honest, reproducible benchmarks** and an AI audit log that is real.

---

## 2. Agent Rules (paste into Antigravity rules / keep active)

1. **Correctness over speed.** Money math in reference engine uses `decimal.Decimal` with explicit context. Never use float for settlement amounts in the reference path.
2. **No hardcoding.** No lookup tables of expected answers, no per-bond special cases, no magic constants outside `config/`. Hidden out-of-sample bonds will be used by evaluators.
3. **Determinism.** No randomness in pricing. Any random generator (data synthesis) takes an explicit seed. Fixed summation order. Same input must give bit-identical output on repeated runs and under batch reordering.
4. **Typed failure, never silent.** Invalid input raises a specific exception from `errors.py` (e.g. `SettlementAfterMaturity`, `NonConvergence`). No `except: pass`. No NaN leaking out.
5. **Pin everything.** Every dependency pinned to an exact version in a lockfile. Docker base image pinned by digest or exact tag.
6. **Tests first for invariants.** Before implementing a module, write its invariant/property tests (Hypothesis). A phase is not done until tests pass.
7. **Small modules.** One responsibility per file, type hints everywhere, docstrings stating the formula and convention used.
8. **Log AI mistakes live.** Whenever you (the agent) produce a bug, wrong assumption, or I correct you, append an entry to `AI_LOG.md` with: what was wrong, how detected, root cause, fix, test added. Do not sanitize it.
9. **Stop after each phase** and show: files changed, tests run, results, open questions.
10. **Do not invent benchmark numbers.** Benchmarks are only reported from actual runs recorded by `make bench`.
11. **Never commit after the freeze tag** `submission-final`.

---

## 3. Scope and priorities

**P0 (must ship, grade-critical)**
- Day-count library, business-day calendars, schedule generator (stubs, EOM)
- Instruments: fixed-coupon bullet, zero-coupon, amortizing (principal schedule)
- Clean/dirty price, accrued interest, price to/from yield (YTM)
- Duration (Macaulay, modified), convexity, DV01
- Reference (Decimal) engine + fast vectorized batch engine + parity tests
- Invariant + edge-case test suite
- Dockerfile, pinned deps, `make run` under 3 minutes, README, SUBMISSION.md, AI_LOG.md

**P1 (should ship)**
- Benchmark curve (G-Sec style) with interpolation, spread-over-curve pricing, Z-spread solver
- Embedded call/put: yield-to-worst, yield-to-call/put
- Price elasticity of demand module
- FastAPI service + minimal web UI
- Benchmark report

**P2 (stretch, only if time remains)**
- Step-up coupons, floaters, XIRR for irregular cash flows
- Numba or Rust acceleration of batch engine
- Ex-coupon / record-date accrued handling variants

---

## 4. Tech stack (and why)

| Layer | Choice | Reason |
|---|---|---|
| Language | Python 3.12 | Fast to build and defend; strong numeric ecosystem |
| Reference math | `decimal` stdlib | Exact, auditable money arithmetic |
| Batch math | NumPy (float64), optional Numba | Vectorized throughput |
| Validation | Pydantic v2 | Strict term-sheet schemas, clear errors |
| API | FastAPI + Uvicorn | Typed, quick, self-documenting |
| UI | Single static HTML + vanilla JS, inline SVG chart (no CDN, works offline in Docker) | Zero extra build step, reproducible |
| Tests | pytest, Hypothesis, pytest-benchmark | Property-based invariants + benchmarks |
| Oracle (dev only) | QuantLib-Python | Independent cross-check, not a runtime dependency |
| Packaging | `pyproject.toml` + `requirements.lock` (runtime) + `requirements-test.lock` (runtime+pytest/hypothesis/benchmark) + `requirements-dev.lock` (adds QuantLib, ruff, mypy; uv with hashes) | Mandate: strict dependency pinning & fast container builds |
| Container | Dockerfile, pinned base image (installs `requirements-test.lock`; runs `pytest` excluding `oracle_live` QuantLib tests) | Mandate: one-command build/run |

Pin exact versions yourself at build time (check current releases, then lock). Do not copy version numbers from this document.

---

## 5. Repository layout (must match Yubi schema)

```
yubi-challenge-bond-pricing/
├── README.md              # architecture flow + ONE run command
├── SUBMISSION.md          # <= 800 words, template in section 11
├── AI_LOG.md              # live log of AI mistakes (feeds SUBMISSION section 8)
├── PLAN.md                # this file
├── Dockerfile
├── Makefile               # run, test, bench, lint, wordcount
├── pyproject.toml
├── requirements.lock      # runtime only
├── requirements-test.lock # runtime + pytest/hypothesis/benchmark (used by Dockerfile / make run)
├── requirements-dev.lock  # dev/test + QuantLib oracle + ruff/mypy
├── config/
│   ├── conventions.yaml   # day-count/BDC/frequency/rounding registry
│   └── calendars/in_holidays.csv
├── data/
│   ├── sample/            # term sheets (JSON), curve, order book
│   └── oracle/            # hand-verified fixtures (Excel-derived)
├── src/yubiprice/
│   ├── errors.py
│   ├── config.py
│   ├── daycount.py
│   ├── calendar.py
│   ├── schedule.py
│   ├── instruments.py     # Pydantic term-sheet models
│   ├── cashflows.py
│   ├── reference/         # Decimal engine (source of truth)
│   │   └── engine.py
│   ├── fast/              # vectorized batch engine
│   │   └── engine.py
│   ├── yield_solver.py
│   ├── risk.py
│   ├── curve.py           # P1
│   ├── optionality.py     # P1 (YTW)
│   ├── elasticity.py      # P1
│   ├── marketdata.py
│   ├── batch.py
│   ├── cli.py
│   └── api.py             # P1
├── ui/index.html          # P1
├── benchmarks/run_bench.py
└── tests/
    ├── unit/
    ├── property/          # Hypothesis invariants
    ├── edge/
    ├── parity/            # reference vs fast vs oracle
    └── conftest.py
```

---

## 6. Mathematical formulation (the part you must be able to defend)

**Notation:** face value `F`, coupon rate `c`, frequency `f` (payments/year), periodic coupon `C = F·c/f`, yield `y` (nominal annual, compounded `f` times), settlement date `s`, previous coupon date `p`, next coupon date `n`, remaining cash flows `CF_k` at dates `t_k`.

1. **Fractional first period:** `w = DaysBetween(s, n) / DaysInPeriod(p, n)` under the chosen convention.
2. **Dirty price:** `P_dirty = Σ_k CF_k / (1 + y/f)^(w + k - 1)`, where `k = 1..N` indexes remaining cash flows.
3. **Accrued interest:** `AI = F · c · YearFrac(p, s)` under the active day-count convention. Note: `AI = C · (1 - w)` holds only for regular coupon periods where `YearFrac(p, s) = (1 - w) / f` (not for irregular stubs or conventions like ACT/365F or ACT/ACT ISDA).
4. **Clean price:** `P_clean = P_dirty - AI`.
5. **Yield from price:** solve `P_dirty(y) - target = 0` using bracketed Brent, Newton-polished, tolerance 1e-12, max iterations bounded, bracket expanding for negative/near-zero yields. Non-convergence raises `NonConvergence` with diagnostics.
6. **Risk:**
   - Macaulay `D = (Σ t_k · PV_k) / P_dirty`
   - Modified `D_mod = D / (1 + y/f)`
   - Convexity analytic, plus DV01 `= -D_mod · P_dirty · 0.0001`
   - Parity check: analytic DV01 vs central-difference bump (±1bp) within tolerance.
7. **Amortizing:** `CF_k = Interest_k + Principal_k`, with `Interest_k = OutstandingPrincipal_{k-1} · c / f`.
8. **Curve pricing (P1):** `P = Σ CF_k · DF(t_k) · exp(-z · t_k)`; solve Z-spread `z` so model price equals market price. `DF` from interpolated G-Sec zero curve (linear on zero rate and log-linear on DF, selectable). Explicitly note: Z-spread uses **continuous compounding** (`exp(-z · t_k)`) over the zero curve, which differs from periodic-compounding YTM (`(1 + y/f)`).
9. **YTW (P1):** compute yield to each exercise date (call/put) and to maturity; `YTW = min` for a premium bond, report the binding date.
10. **Elasticity of demand (P1):**
    - Order book rows `(offered price or yield, quantity)`.
    - Fit linear demand `Q = a - b · P` (with logistic demand `Q = Q_max / (1 + exp(k · (P - P_0)))` as an optional alternative). Report local point elasticity `e(P) = -b · P / (a - b · P)` with bootstrap 95% CI (seeded).
    - Keep log-log regression (`ln Q = α + ε · ln P`) only as a local elasticity estimator around observed quotes.
    - Convert between price and yield via `dP/dy ≈ -D_mod · P`.
    - Proceeds `R(P) = P · Q(P)`; under linear demand, the revenue-maximizing price is where `e(P) = -1` (i.e., `P* = a / (2b)`).
    - Output: highest price / lowest coupon that still clears the target issue size, revenue-maximizing price (`e = -1`), plus sensitivity table.
    - **Disclose clearly** that sample order books are synthetic with a seeded generator, and that the module is validated by recovering a known planted elasticity from noisy data (not by memorizing it).

**Conventions to implement (registry-driven):**
- Day count: `30/360 US (bond basis)`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA`
- Business-day: `Following`, `Modified Following`, `Preceding`, `Unadjusted`
- Frequencies: annual, semi-annual, quarterly, monthly
- Settlement lag configurable (default T+1; verify against each term sheet)
- Rounding: price to 4 dp, consideration to 2 dp, mode configurable (document default; verify market practice)
- Schedule generation backward from maturity, short/long first stub, end-of-month rule

---

## 7. Invariants (the 35% pillar)

Each is a named test in `tests/property/` or `tests/parity/`.

| ID | Invariant |
|----|-----------|
| I1 | Round trip: `yield(price(y)) = y` within 1e-10 |
| I2 | Price strictly decreasing in yield (plain bullet) |
| I3 | Par: on a coupon date with `y = c`, clean price = face |
| I4 | `0 <= AI <= coupon amount of the period containing settlement` (for stubs, that stub's coupon); `AI == 0` on coupon dates |
| I5 | `dirty = clean + AI` exactly (Decimal path) |
| I6 | Sum of scheduled principal = face value |
| I7 | Zero-coupon price = `F / (1 + y/f)^(f·τ)` under the convention |
| I8 | Convexity >= 0 for plain bullets |
| I9 | Analytic DV01 vs bump DV01 agree within tolerance |
| I10 | **Determinism:** repeated runs and shuffled batch order give bit-identical results; golden hash test |
| I11 | **Parity:** reference vs fast engine within declared tolerance on 100k random bonds |
| I12 | **Oracle parity:** matches Excel-derived fixtures and QuantLib within tolerance across all supported conventions |
| I13 | Cash flow dates are never on non-business days under adjusting conventions; strictly increasing |
| I14 | YTW <= YTM for callable premium bonds (and the binding date is reported) |
| I15 | Invalid input always raises a typed error; NaN/inf never reach output |

### Edge and adversarial cases (explicit tests)
- Settlement = coupon date, settlement = maturity, settlement after maturity (error), settlement before issue
- Leap-year spanning periods (29 Feb), EOM schedules (28/29/30/31), 30/360 EOM rules
- Long and short stubs, single remaining cash flow, 30-year bonds
- Zero yield, negative yield, extremely high yield (solver bracket), price near zero
- Zero coupon, tiny coupon, amortizing with uneven principal
- Holidays over month-end, consecutive holiday blocks
- Malformed / contradictory term sheets (maturity before issue, unknown convention, negative face)
- Huge batch with duplicates, empty batch, batch with one bad row (policy: isolate the failure, report per-row, never poison the batch)
- Fuzz: Hypothesis-generated term sheets for 10k+ cases

---

## 8. Performance and benchmarking plan (20% pillar)

**Measure, don't promise.** Report only numbers produced by `make bench`.

- **Scalar latency:** p50 / p95 / p99 per bond, reference vs fast engine
- **Batch throughput:** bonds/sec at N = 1k, 10k, 100k, 1M (price from yield, yield from price, full risk set)
- **Speedup:** fast vs reference, with parity error alongside (speed means nothing without accuracy)
- **Scaling curve:** throughput vs N (find the knee)
- **Schedule cache effect:** with vs without caching of schedules keyed by term-sheet hash + settlement
- **Statistics:** warm-up runs, at least 5 repeats, report median and IQR, fixed seed, single machine
- **Report environment:** CPU model, cores, RAM, OS, Python/NumPy versions, Docker or native, dataset description (synthetic, seed value, convention mix)

**10x scale analysis for SUBMISSION section 7:** find the real bottleneck by profiling (expected: Python-level schedule generation and date arithmetic, not the NumPy math). Remediation: precomputed/cached schedules, columnar (Arrow-style) arrays, Numba/Rust kernels, sharding by instrument, batch size tuning.

---

## 9. Execution phases (give these to Antigravity one at a time)

### Timeline (Dec 3 to Dec 6)
| When | Target |
|---|---|
| Thu (today) | Phases 0 to 3 |
| Fri | Phases 4 to 6 |
| Sat | Phases 7 to 9 |
| Sun morning | Phase 10 + freeze by 2 PM, submit by 4 PM (buffer for upload issues) |

### Phase 0: Scaffold (30 min)
**Prompt:** "Create the repo layout from PLAN.md section 5. Set up pyproject.toml, pinned requirements.lock, Makefile targets (run, test, bench, lint, wordcount), Dockerfile, empty modules with docstrings, errors.py with the typed exceptions, and a CI-style `make test` that currently passes with a smoke test. Stop for review."
**Done when:** `make test` green, `docker build` succeeds.

### Phase 1: Conventions core (day count, calendar, schedule)
**Prompt:** "Implement daycount.py, calendar.py, schedule.py per section 6, driven by config/conventions.yaml. Write the unit and Hypothesis tests first (I4, I13, edge cases around leap years, EOM, stubs). Build fixtures in data/oracle from hand-checked values I will provide or Excel PRICE/ACCRINT results."
**Done when:** all day-count conventions match oracle fixtures.

### Phase 2: Reference engine (Decimal)
**Prompt:** "Implement instruments.py (Pydantic), cashflows.py, reference/engine.py: dirty/clean/accrued for fixed, zero, amortizing bonds. Tests I3, I5, I6, I7. Docstring every formula with the convention."
**Done when:** invariants + oracle parity pass.

### Phase 3: Yield solver and risk
**Prompt:** "Implement yield_solver.py (bracketed Brent + Newton polish, diagnostics, NonConvergence) and risk.py (Macaulay, modified, convexity, DV01). Tests I1, I2, I8, I9 and extreme-yield edge cases."

### Phase 4: Fast batch engine + parity
**Prompt:** "Implement fast/engine.py vectorized with NumPy over padded cash-flow matrices, and batch.py with per-row error isolation. Parity tests I10, I11 against the reference engine on 100k generated bonds. Report max absolute and relative error."

### Phase 5: Curve, Z-spread, optionality (P1)
**Prompt:** "Implement curve.py (linear on zero, log-linear on DF), spread pricing and Z-spread solver, and optionality.py for YTC/YTP/YTW. Tests I14 plus curve consistency (reprice curve instruments to par)."

### Phase 6: Elasticity module (P1)
**Prompt:** "Implement elasticity.py exactly per section 6 item 10, including a seeded synthetic order-book generator in marketdata.py with a planted elasticity. Test that the estimator recovers the planted value within the bootstrap CI, handles degenerate data (constant price, zero quantity) with typed errors, and never memorizes."

### Phase 7: CLI, API, UI (P1)
**Prompt:** "Implement cli.py (batch price a JSON/CSV of term sheets), api.py (FastAPI: /price, /yield, /risk, /batch, /elasticity, /health) and ui/index.html: term-sheet form, cash-flow table, price/yield/risk panel, SVG price-yield curve, SVG demand curve. No CDN. Use the browser to verify the UI works and capture screenshots for the README."

### Phase 8: Benchmarks
**Prompt:** "Implement benchmarks/run_bench.py per section 8. Output a markdown results table and JSON to benchmarks/results/. Do not fabricate numbers. Profile the batch path and report the top 3 bottlenecks."

### Phase 9: Hardening
**Prompt:** "Run the full test suite plus Hypothesis at high example counts. List every failure and flaky behavior. Add missing adversarial tests from PLAN.md section 7. Run a clean-room check: fresh clone, `docker build`, then the single run command, timed. It must finish within 3 minutes."

### Phase 10: Docs and freeze
**Prompt:** "Write README.md (architecture flow + exactly one run command) and draft SUBMISSION.md from the template in section 11 using only real results. Run `make wordcount` (must be <= 780 words). Do not push anything after I say freeze."

---

## 10. One-command run (mandate)

README must contain exactly this near the top:

```
make run
```

`make run` does: docker build (using `requirements-test.lock` without QuantLib), then inside the container runs (a) fast `pytest` invariant subset excluding `oracle_live` tests (checking committed JSON oracle fixtures), (b) pricing demo on `data/sample/`, (c) a reduced benchmark, (d) elasticity demo, then prints a summary table. Total under 3 minutes on a clean machine. Pre-test this on a machine that is not yours (or a fresh clone in a clean folder) before the freeze.

---

## 11. SUBMISSION.md template (800 words max; target about 760)

```
Submission Header: Problem 1 – High-Precision Bond Pricing Engine
Candidate Name: Narain Ram R M
Institution & Roll Identifier: Vellore Institute of Technology, Chennai | 23BRS1052
GitHub Repository Link: <url>
Target Commit Hash: <sha>

1. Problem Definition (~70 words)
   Fixed-income pricing must be exactly reproducible across conventions, scale, and inputs. State the problem as: given term sheet + market data, produce clean/dirty price, accrued, yield, risk, and demand response deterministically.

2. Solution Approach with Use Case (~120 words)
   Numbered user journey: submit term sheet -> schedule generated -> price/yield/risk -> batch mode -> elasticity advice for an issue. Trade-offs: Decimal reference vs float fast path (accuracy vs throughput) and why both exist; conventions-as-config vs code.

3. User Interface Design (~40 words)
   Single page: term-sheet form, cash-flow table, price-yield curve, demand curve. Offline, no CDN.

4. System Architecture & Technical Approach (~130 words)
   Formulas from PLAN section 6 (brief), module map, solver choice (Brent + Newton polish) and why, vectorized padded-matrix batch design, schedule cache.

5. Invariants, Concurrency & Edge Conditions (~130 words)
   List I1-I15 (grouped), determinism guarantee, per-row failure isolation, adversarial cases (leap year, EOM, extreme yields, malformed sheets).

6. Empirical Benchmarks & Performance Metrics (~100 words)
   ONLY real measured numbers: latency percentiles, throughput table, speedup vs reference, max parity error. State CPU/RAM/OS/versions, dataset, seed.

7. Trade-Off Analysis & Scalability Limits (~90 words)
   Space vs speed (schedule cache), flexibility vs compile-time optimization. Actual profiled bottleneck at 10x and the remediation.

8. AI Assistance Audit Log (~80 words)
   Tools used (Antigravity + model names). At least one REAL flawed-logic incident from AI_LOG.md with diagnosis and fix.
```

Enforce with `make wordcount` (fail if over 780).

---

## 12. AI_LOG.md protocol (this section is graded, so keep it honest)

For every AI mistake, append:

```
### YYYY-MM-DD HH:MM  <short title>
- What the AI produced:
- Why it was wrong (root cause):
- How it was detected (test / review / oracle mismatch):
- Fix:
- Regression test added:
```

Things to watch for (do NOT write these up unless they actually happen to you):
- ACT/ACT ISDA across a leap-year boundary (splitting days by year)
- 30/360 end-of-month rules (day 31, February)
- Using `w` incorrectly for the first fractional period, or accrued sign errors
- Newton iteration diverging for negative or near-zero yields
- Float sneaking into the Decimal reference path
- Batch engine padding zeros changing results (masked vs unmasked sums)
- Holiday adjustment applied to the accrual dates when it should only apply to payment dates (convention-dependent)

---

## 13. Live defense preparation (20% pillar)

You must be able to answer these without looking at the code:
1. Derive dirty price with a fractional first period. Why is `AI = F·c·YearFrac(p, s)` and when does `AI = C·(1-w)` hold?
2. Why Brent plus Newton polish rather than pure Newton? What if yield is negative?
3. Why two engines? What exactly bounds the difference between them?
4. How do you guarantee determinism, and what could still break it (float summation order, library versions)?
5. How is ACT/ACT ISDA different from ACT/ACT ICMA? Show a leap-year example.
6. What happens if one bad bond is in a batch of 1M?
7. Where is the bottleneck at 10x, and how would you remove it?
8. What does elasticity mean for a bond order book, and why does revenue peak at `ε = -1`?
9. How does callable bond YTW work, and why is it the minimum for premium bonds?
10. Evaluator changes a constraint live (e.g. switch to quarterly coupons, ACT/360, T+2, new rounding). Show where in config this changes and that no code edit is needed.
11. What is hardcoded? (Answer must be: nothing.)
12. What would you change for production at Yubi scale (caching, observability, audit trail, versioned conventions)?

Practice by changing a convention live in `conventions.yaml` and re-running tests.

---

## 14. Pre-submission checklist

- [ ] Repo name `yubi-challenge-<something>`, structure matches section 5
- [ ] `make run` works from a fresh clone in under 3 minutes
- [ ] All dependencies pinned (lockfile + Docker base image)
- [ ] All invariants I1 to I15 present and passing; failing ones are fixed, not deleted
- [ ] No hardcoded answers; tests use generated and oracle data
- [ ] Benchmarks are from real runs; environment documented
- [ ] SUBMISSION.md <= 800 words, header filled, AI log has at least one genuine incident
- [ ] Repo public (or reviewer access granted)
- [ ] Final commit tagged `submission-final`; copy the full SHA
- [ ] Send coordinator: Name + roll no, "Problem 1 – High-Precision Bond Pricing Engine", repo URL, frozen SHA, before 5:00 PM IST
- [ ] After sending: **no more pushes**

---

## 15. Registration form answers (draft)

| Field | Answer |
|---|---|
| Reg. No. | 23BRS1052 |
| Name | Narain Ram R M |
| Mail ID | (fill in) |
| Mobile No. | (fill in) |
| Assignment GitHub link | (paste repo URL once pushed) |

**Brief about the problem statement:**
Problem 1, High-Precision Bond Pricing Engine. I am building a deterministic, high-throughput fixed-income pricing engine that ingests bond term sheets and market data, generates cash-flow schedules under configurable day-count and business-day conventions, and computes clean and dirty price, accrued interest, yield, duration, convexity and DV01. A Decimal reference engine and a vectorized batch engine are proven numerically equivalent through property-based invariant tests, and a price-elasticity-of-demand module estimates how order-book demand responds to price to recommend issue pricing. Delivered with Docker, pinned dependencies, a one-command run, and a full write-up.
