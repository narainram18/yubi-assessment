# AI Assistance Audit Log

This file records genuine AI mistakes, wrong assumptions, bugs, and corrections live as they occur during development (per [YUBI_PLAN.md](YUBI_PLAN.md) Section 12).

### 2026-12-03 18:53  ACT/ACT ICMA explicit reference-period check dropped non-EOM single periods
- What the AI produced: In `src/yubiprice/daycount.py` (`_year_frac_act_act_icma`), an equality check (`ref_end in (_shift_months(ref_start, step_months, ...))` and `ref_start in (_shift_months(ref_end, -step_months, ...))`) tried to decide whether `(ref_start, ref_end)` represented a single coupon period.
- Why it was wrong (root cause): When an explicit reference period such as `2024-02-28` to `2024-03-31` (monthly, 32 days in leap year 2024) was supplied, shifting `2024-03-31` backward by 1 month yielded `2024-02-29 != 2024-02-28`. The equality check misclassified the single period as multi-period and fell back to a notional EOM grid (`2024-02-29..2024-03-31`), returning `1/12` (`0.083333...`) instead of `31/(12*32)` (`0.080729...`).
- How it was detected (test / review / oracle mismatch): Caught immediately by `tests/parity/test_phase1_oracle.py::test_daycount_matches_committed_quantlib_oracle` on `feb29_to_mar31_leap__ACT/ACT ICMA` (error `0.002604 > 1e-12` vs QuantLib `1.44`).
- Fix: Replaced exact date-equality heuristic with single-step boundary tolerance (`_shift_months(ref_start, step_months, eom=True) >= ref_end - timedelta(days=5)`), preserving explicit single-period reference bounds while still routing multi-period long stubs to the notional grid splitter.
- Regression test added: Verified via `feb29_to_mar31_leap__ACT/ACT ICMA` in `tests/parity/test_phase1_oracle.py` and `test_short_and_long_first_stub_schedules_and_accrued` in `tests/edge/test_phase1_edges.py`.

<!-- Entry template:
### YYYY-MM-DD HH:MM  <short title>
- What the AI produced:
- Why it was wrong (root cause):
- How it was detected (test / review / oracle mismatch):
- Fix:
- Regression test added:
-->
