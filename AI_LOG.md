# AI Assistance Audit Log

This file records genuine AI mistakes, wrong assumptions, bugs, and corrections live as they occur during development.

### 2026-12-03 18:53  ACT/ACT ICMA explicit reference-period check dropped non-EOM single periods
- What the AI produced: In `src/mulya/daycount.py` (`_year_frac_act_act_icma`), an equality check (`ref_end in (_shift_months(ref_start, step_months, ...))` and `ref_start in (_shift_months(ref_end, -step_months, ...))`) tried to decide whether `(ref_start, ref_end)` represented a single coupon period.
- Why it was wrong (root cause): When an explicit reference period such as `2024-02-28` to `2024-03-31` (monthly, 32 days in leap year 2024) was supplied, shifting `2024-03-31` backward by 1 month yielded `2024-02-29 != 2024-02-28`. The equality check misclassified the single period as multi-period and fell back to a notional EOM grid (`2024-02-29..2024-03-31`), returning `1/12` (`0.083333...`) instead of `31/(12*32)` (`0.080729...`).
- How it was detected (test / review / oracle mismatch): Caught immediately by `tests/parity/test_phase1_oracle.py::test_daycount_matches_committed_quantlib_oracle` on `feb29_to_mar31_leap__ACT/ACT ICMA` (error `0.002604 > 1e-12` vs QuantLib `1.44`).
- Fix: Replaced exact date-equality heuristic with single-step boundary tolerance (`_shift_months(ref_start, step_months, eom=True) >= ref_end - timedelta(days=5)`), preserving explicit single-period reference bounds while still routing multi-period long stubs to the notional grid splitter.
- Regression test added: Verified via `feb29_to_mar31_leap__ACT/ACT ICMA` in `tests/parity/test_phase1_oracle.py` and `test_short_and_long_first_stub_schedules_and_accrued` in `tests/edge/test_phase1_edges.py`.

### 2026-12-03 19:07  Assumed 30/360 US matched QuantLib FixedRateBond on non-additive day-31 / Feb-EOM settlements
- What the AI produced: In `tests/parity/test_phase2_oracle.py`, `test_live_quantlib_bullet_price_parity` asserted `< 1e-10` price parity between `mulya` and QuantLib `FixedRateBond.cleanPrice` across all `30/360 US` settlement dates.
- Why it was wrong (root cause): Under `30/360 US`, when settlement `s` is on day 31 (or last day of Feb) and previous coupon `p` has day `< 30`, `YearFrac(p, s) + YearFrac(s, n) != YearFrac(p, n)` (e.g., `279/360 + 82/360 = 361/360 != 1`). Our formula uses `w = YearFrac(s, n) / YearFrac(p, n)` (`82/360`), whereas QuantLib `CashFlows.npv` uses `YearFrac(p, n) - YearFrac(p, s)` (`81/360`), creating a 1-day compounding exponent difference (`~0.0014` on 100 face).
- How it was detected (test / review / oracle mismatch): Caught by Hypothesis live QuantLib oracle test `test_live_quantlib_bullet_price_parity` (`issue=2021-03-22, settlement=2021-12-31, dc='30/360 US'`).
- Fix: Verified `AI` matches QuantLib to `< 1e-10` unconditionally, restricted strict `< 1e-10` QuantLib price parity to additive `(p, s, n)` triples (`YearFrac(p, s) + YearFrac(s, n) == YearFrac(p, n)`), and asserted bounded delta on non-additive `30/360 US` dates while keeping the specified `w = YearFrac(s, n) / YearFrac(p, n)` convention in `reference/engine.py`.
- Regression test added: Updated `test_live_quantlib_bullet_price_parity` in `tests/parity/test_phase2_oracle.py`.

### 2026-12-03 19:57  Hypothesis default 200ms deadline caused flaky cold-import failures under load
- What the AI produced: Property tests in `tests/parity/test_phase1_oracle.py` and `tests/property/test_phase2_invariants.py` relied on Hypothesis's default `200ms` per-example deadline, and a chained PowerShell command committed `ci.yml` even though `make test` returned exit code 1.
- Why it was wrong (root cause): First-example `import QuantLib` (`316ms`) and cold YAML/Decimal cache initialization (`268ms`) exceeded 200ms under Docker/CPU load while subsequent calls took `< 20ms`; additionally, PowerShell newlines continued executing `git commit` after `make test` failed because `$LASTEXITCODE` was not checked.
- How it was detected (test / review / oracle mismatch): Observed `hypothesis.errors.DeadlineExceeded` in `make test` output during Part B verification.
- Fix: Registered a global `mulya` Hypothesis profile with `deadline=None` in `tests/conftest.py` and enforced strict `$LASTEXITCODE` checks before committing.
- Regression test added: Verified full `make test` and `make lint` pass deterministically under cold and warm runs.

### 2026-12-03 20:10  30/360 day-30 to day-31 zero remaining exponent returned silent bogus yield 0.00
- What the AI produced: `yield_from_price` in `src/mulya/yield_solver.py` attempted bracket finding even when all remaining discount exponents were `0`, returning `lo = 0.00` silently on a `30/360` bond settled on the 30th with maturity on the 31st.
- Why it was wrong (root cause): Under `30/360 US` and `30E/360`, both day 30 and day 31 map to `30`, so `YearFrac(2025-03-30, 2025-03-31) == 0`. On the final coupon period, `P_dirty(y) = CF_1 / (1 + y/f)^0 = CF_1` is constant in `y`, making yield mathematically unidentifiable and causing `f(lo) == 0` to trigger an arbitrary root return while Hypothesis `I1`/`I2` failed whenever generated dates hit a 30th-to-31st final day.
- How it was detected (test / review / oracle mismatch): GitHub Actions CI run `47128094977` failed in the Docker container step; reproduced analytically (`issue=2024-10-02, maturity=2025-03-31, settle=2025-03-30, 30E/360`).
- Fix: Added an explicit guard in `yield_from_price` raising `NonConvergence` when `all(exp <= 0 for exp in terms.exponents)`, and guarded `I1`/`I2` Hypothesis property tests with `assume(terms.exponents[-1] > 0)`.
- Regression test added: Added `test_30_360_day30_to_day31_zero_exponent_raises_non_convergence` in `tests/edge/test_phase3_edges.py`.

### 2026-12-04 09:53  Unscaled absolute residual check in float64 batch yield solver failed in Docker on high-face bonds
- What the AI produced: `solve_yield_fast_batch` in `src/mulya/fast/engine.py` checked an unscaled absolute price residual (`final_res > 1e-9`) and exited early on `(hi - lo) <= tol` (`1e-12`).
- Why it was wrong (root cause): For high-face long-tenor bonds (e.g., `F=10,000`, `P_dirty ≈ 22,633`, `dP/dy > 1e5`), `1 ULP` of `float64` price is `~3.6e-12` (`> 1e-12`), and a bracket width of `1e-12` can correspond to a price residual of `1.16e-8` under Linux glibc `libm` rounding. Comparing absolute residual against `1e-9` without normalizing by `max(1.0, target_dirty)` triggered a false `NonConvergence` in Docker Linux while passing on Windows.
- How it was detected (test / review / oracle mismatch): Caught immediately by `make run` (`docker run --rm mulya:latest`) in `test_yield_batch_parity_against_reference_prices`.
- Fix: Switched both convergence criteria and final verification in `solve_yield_fast_batch` to scale-invariant relative checks normalized by `max(1.0, target_dirty)` and `max(1.0, |y|)`, polishing brackets down to `<= 1e-14` relative width.
- Regression test added: Verified across `test_yield_batch_parity_against_reference_prices` (`1,000` mixed high/low-face synthetic bonds) in both local `make test` and Linux `make run`.

### 2026-12-04 12:30  Windows 64-bit ctypes handle truncation zeroed OS Peak RSS in benchmark harness
- What the AI produced: `_process_peak_rss_mib` in `benchmarks/run_bench.py` called `windll.kernel32.GetCurrentProcess()` and `psapi.GetProcessMemoryInfo(...)` without specifying `restype = ctypes.c_void_p` and `argtypes`.
- Why it was wrong (root cause): Without explicit `argtypes`/`restype`, `ctypes` treated the pseudo-handle `-1` returned by `GetCurrentProcess()` as a signed 32-bit `c_int` rather than a pointer-width `HANDLE`, causing `GetProcessMemoryInfo` to return `0` (failure) and falling back silently to `0.00 MiB` across the native Windows benchmark run (while `tracemalloc` Python/NumPy heap peaks and Linux `resource.getrusage` RSS in Docker still recorded accurately).
- How it was detected (test / review / oracle mismatch): Observed `Peak RSS (MiB) = 0.00` in [benchmarks/results/summary.md](benchmarks/results/summary.md) while [benchmarks/results/docker_summary.md](benchmarks/results/docker_summary.md) reported `77.21–1022.68 MiB`.
- Fix: Declared `GetCurrentProcess.restype = ctypes.c_void_p` and `GetProcessMemoryInfo.argtypes` / `.restype` explicitly in `_process_peak_rss_mib`, restoring real Windows `PeakWorkingSetSize` reporting.
- Regression test added: Asserted `process_peak_rss_mib > 0.0` and `tracemalloc_peak_mib > 0.0` in `tests/unit/test_benchmark_smoke.py::test_benchmark_quick_mode_emits_valid_json_and_markdown`.

### 2026-12-04 13:31  Hardcoded Windows IEEE-754 libm SHA-256 hash in regression test failed under Linux Docker
- What the AI produced: `test_batch_preserves_exact_golden_hash_before_and_after_optimization` in `tests/unit/test_fast_and_batch.py` asserted a raw SHA-256 hash (`e498a1de...`) captured on Windows MSVC `libm` across all operating systems.
- Why it was wrong (root cause): Different C math libraries (`msvcrt` on Windows vs `glibc 2.36` on Debian/Linux inside Docker) can differ by 1 ULP on transcendental `exp(-e * log1p(y/f))` operations for some bonds, causing exact IEEE-754 byte hashes to differ across OS platforms even when both engines are bit-identical across repeats, caching, and chunking within each OS and well within `1e-12` parity.
- How it was detected (test / review / oracle mismatch): Caught immediately by Docker `make run` (`docker run --rm mulya:latest`) failing only `test_batch_preserves_exact_golden_hash_before_and_after_optimization` after Windows `make test` and `pytest -m slow` passed.
- Fix: Compared `use_cache=False`, `use_cache=True`, and `chunk_size` hashes dynamically within the running OS across all platforms, while gating the hardcoded `win32` pre-8b SHA-256 regression assertion cleanly to `sys.platform == "win32"`.
- Regression test added: Updated `test_batch_preserves_exact_golden_hash_before_and_after_optimization` in `tests/unit/test_fast_and_batch.py` and verified in both native `make test` and Docker `make run`.

### 2026-12-04 14:16  API JSON error serializer raised TypeError on Decimal values inside MulyaError.context
- What the AI produced: `_SafeJSONResponse.render` in `src/mulya/api.py` called `json.dumps(..., allow_nan=False)` without a `default` converter for `Decimal` objects stored inside `NonConvergence.context`.
- Why it was wrong (root cause): `yield_from_price` passes pure `Decimal` diagnostics (`last_estimate`, `residual`, `bracket`) into `NonConvergence.context`. When `POST /yield` raised `NonConvergence`, `_handle_domain_error` attempted to serialize `exc.context` directly with stdlib `json.dumps`, triggering `TypeError: Object of type Decimal is not JSON serializable` instead of HTTP 422.
- How it was detected (test / review / oracle mismatch): Caught immediately by `tests/unit/test_api.py::test_api_typed_errors_malformed_json_and_nan_rejection` when asserting HTTP 422 on unreachable `target_price=-10`.
- Fix: Added a strict `_json_default` encoder inside `_SafeJSONResponse` converting finite `Decimal` values to strings (and ISO dates) while rejecting non-finite `Decimal` values.
- Regression test added: Verified all `MulyaError` subclasses return clean HTTP 422 JSON in `tests/unit/test_api.py`.

### 2026-12-04 16:52  Hypothesis API fuzz assertion flagged quoted client input `"Infinity"` as JSON NaN/Infinity
- What the AI produced: `tests/property/test_api_invariants.py::test_property_api_fuzzed_payloads_never_500_or_nan` checked `"NaN" not in resp.text and "Infinity" not in resp.text` as raw substrings on HTTP 422 validation error responses.
- Why it was wrong (root cause): When Hypothesis generated a fuzz dictionary containing the valid JSON string `'target_price': 'Infinity'`, Pydantic's `RequestValidationError` payload legitimately quoted `"input":"Infinity"` inside `details.errors`. Naive substring scanning treated quoted error context identically to unquoted RFC-8259 non-finite JSON constants (`NaN`/`Infinity`).
- How it was detected (test / review / oracle mismatch): Caught by Hypothesis during `--durations=25` verification when `st.text()` randomly synthesized `'Infinity'`.
- Fix: Replaced raw substring scanning in `test_api_invariants.py` with `json.loads(resp.text, parse_constant=...)` + recursive `_assert_no_nonfinite_json`, strictly rejecting any unquoted non-finite JSON constant without false-failing on quoted error strings.
- Regression test added: Verified via `tests/property/test_api_invariants.py` and `tests/unit/test_api.py::test_api_typed_errors_malformed_json_and_nan_rejection`.

### 2026-12-04 17:08  I3 par-property generator allowed day 28 under 30/360 US non-leap Feb EOM
- What the AI produced: `tests/property/test_phase2_invariants.py::test_invariant_i3_par_property_on_regular_equal_period_coupons` capped `issue_day` at `28`, assuming day 28 avoided February end-of-month distortion under `30/360 US`.
- Why it was wrong (root cause): In non-leap years (e.g., `2021-02-28` -> `2021-05-28` for `issue=2020-05-28`, quarterly), Feb 28 is the last day of February, so ISDA/US `30/360` sets `d1 = 30` while `d2 = 28`, producing `88/360` instead of `90/360` (`1/f`). Because coupons are unequal across periods, clean price differs slightly from par (`99.999445` vs `100`).
- How it was detected (test / review / oracle mismatch): Caught by Hypothesis in `make test` (`issue=2020-05-28, freq=4, periods=4, dc='30/360 US'`).
- Fix: Tightened `issue_day` upper bound in `test_invariant_i3_par_property_on_regular_equal_period_coupons` from `28` to `27` so generated coupon dates never hit February's last day in either leap or non-leap years.
- Regression test added: Verified full `make test` (`106` non-slow tests) and `pytest -m container` pass across Hypothesis seeds.

### 2026-12-04 18:01  2,000-example Hypothesis stress exposed 3-day deep-discount call implying yield > 10,000
- What the AI produced: `tests/property/test_phase5_optionality.py::test_invariant_i14_ytw_le_ytm_and_binding_consistency` generated independent clean prices `[85, 115]` while allowing settlements within 3 days of a par/discount call (`call=99`, `settle=call-3d`, `price=85`).
- Why it was wrong (root cause): Buying a `99` payout 3 days away (`~0.0083` years) at clean `85.00` implies `(1 + y)^(1/120) ≈ 1.1645`, i.e., an annualized yield `y ≈ 1.078e8` (10.78 billion %), which rightly exceeds `yield_solver`'s `max_yield = 10,000` (1,000,000%) domain guardrail and raised `NonConvergence`.
- How it was detected (test / review / oracle mismatch): Caught immediately by `HYPOTHESIS_PROFILE=stress` (`max_examples=2000`, `--hypothesis-seed=10001`).
- Fix: Kept `yield_solver` bounds and all `I14` assertions unchanged, and constrained future exercise/maturity horizons in `test_invariant_i14_ytw_le_ytm_and_binding_consistency` to `>= 30` days ahead when testing `[85, 115]` independent prices so annualized yields remain inside `[-f, 10,000]`.
- Regression test added: Verified all 17 property tests across 5 Hypothesis seeds at `max_examples=2000`.

### 2026-12-05 09:10  Package & display rename
- Note: Project renamed from yubiprice to mulya in this commit (`Mulya` display name, `MULYA_CONFIG`, `MulyaError`, `src/mulya`).

<!-- Entry template:
### YYYY-MM-DD HH:MM  <short title>
- What the AI produced:
- Why it was wrong (root cause):
- How it was detected (test / review / oracle mismatch):
- Fix:
- Regression test added:
-->
