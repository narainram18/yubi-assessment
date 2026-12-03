# AI Assistance Audit Log

This file records genuine AI mistakes, wrong assumptions, bugs, and corrections live as they occur during development.

### 2026-12-03 18:53  ACT/ACT ICMA explicit reference-period check dropped non-EOM single periods
- What the AI produced: In `src/yubiprice/daycount.py` (`_year_frac_act_act_icma`), an equality check (`ref_end in (_shift_months(ref_start, step_months, ...))` and `ref_start in (_shift_months(ref_end, -step_months, ...))`) tried to decide whether `(ref_start, ref_end)` represented a single coupon period.
- Why it was wrong (root cause): When an explicit reference period such as `2024-02-28` to `2024-03-31` (monthly, 32 days in leap year 2024) was supplied, shifting `2024-03-31` backward by 1 month yielded `2024-02-29 != 2024-02-28`. The equality check misclassified the single period as multi-period and fell back to a notional EOM grid (`2024-02-29..2024-03-31`), returning `1/12` (`0.083333...`) instead of `31/(12*32)` (`0.080729...`).
- How it was detected (test / review / oracle mismatch): Caught immediately by `tests/parity/test_phase1_oracle.py::test_daycount_matches_committed_quantlib_oracle` on `feb29_to_mar31_leap__ACT/ACT ICMA` (error `0.002604 > 1e-12` vs QuantLib `1.44`).
- Fix: Replaced exact date-equality heuristic with single-step boundary tolerance (`_shift_months(ref_start, step_months, eom=True) >= ref_end - timedelta(days=5)`), preserving explicit single-period reference bounds while still routing multi-period long stubs to the notional grid splitter.
- Regression test added: Verified via `feb29_to_mar31_leap__ACT/ACT ICMA` in `tests/parity/test_phase1_oracle.py` and `test_short_and_long_first_stub_schedules_and_accrued` in `tests/edge/test_phase1_edges.py`.

### 2026-12-03 19:07  Assumed 30/360 US matched QuantLib FixedRateBond on non-additive day-31 / Feb-EOM settlements
- What the AI produced: In `tests/parity/test_phase2_oracle.py`, `test_live_quantlib_bullet_price_parity` asserted `< 1e-10` price parity between `yubiprice` and QuantLib `FixedRateBond.cleanPrice` across all `30/360 US` settlement dates.
- Why it was wrong (root cause): Under `30/360 US`, when settlement `s` is on day 31 (or last day of Feb) and previous coupon `p` has day `< 30`, `YearFrac(p, s) + YearFrac(s, n) != YearFrac(p, n)` (e.g., `279/360 + 82/360 = 361/360 != 1`). Our formula uses `w = YearFrac(s, n) / YearFrac(p, n)` (`82/360`), whereas QuantLib `CashFlows.npv` uses `YearFrac(p, n) - YearFrac(p, s)` (`81/360`), creating a 1-day compounding exponent difference (`~0.0014` on 100 face).
- How it was detected (test / review / oracle mismatch): Caught by Hypothesis live QuantLib oracle test `test_live_quantlib_bullet_price_parity` (`issue=2021-03-22, settlement=2021-12-31, dc='30/360 US'`).
- Fix: Verified `AI` matches QuantLib to `< 1e-10` unconditionally, restricted strict `< 1e-10` QuantLib price parity to additive `(p, s, n)` triples (`YearFrac(p, s) + YearFrac(s, n) == YearFrac(p, n)`), and asserted bounded delta on non-additive `30/360 US` dates while keeping the specified `w = YearFrac(s, n) / YearFrac(p, n)` convention in `reference/engine.py`.
- Regression test added: Updated `test_live_quantlib_bullet_price_parity` in `tests/parity/test_phase2_oracle.py`.

### 2026-12-03 19:57  Hypothesis default 200ms deadline caused flaky cold-import failures under load
- What the AI produced: Property tests in `tests/parity/test_phase1_oracle.py` and `tests/property/test_phase2_invariants.py` relied on Hypothesis's default `200ms` per-example deadline, and a chained PowerShell command committed `ci.yml` even though `make test` returned exit code 1.
- Why it was wrong (root cause): First-example `import QuantLib` (`316ms`) and cold YAML/Decimal cache initialization (`268ms`) exceeded 200ms under Docker/CPU load while subsequent calls took `< 20ms`; additionally, PowerShell newlines continued executing `git commit` after `make test` failed because `$LASTEXITCODE` was not checked.
- How it was detected (test / review / oracle mismatch): Observed `hypothesis.errors.DeadlineExceeded` in `make test` output during Part B verification.
- Fix: Registered a global `yubiprice` Hypothesis profile with `deadline=None` in `tests/conftest.py` and enforced strict `$LASTEXITCODE` checks before committing.
- Regression test added: Verified full `make test` and `make lint` pass deterministically under cold and warm runs.

<!-- Entry template:
### YYYY-MM-DD HH:MM  <short title>
- What the AI produced:
- Why it was wrong (root cause):
- How it was detected (test / review / oracle mismatch):
- Fix:
- Regression test added:
-->
