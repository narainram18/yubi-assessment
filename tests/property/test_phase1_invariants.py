"""Hypothesis property-based invariant tests for Phase 1 conventions (I4, I13)."""

from __future__ import annotations

import datetime as dt
import decimal
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubiprice.calendar import load_calendar
from yubiprice.config import load_registry
from yubiprice.daycount import accrued_interest, year_fraction
from yubiprice.schedule import find_settlement_period, generate_schedule

ALL_DAY_COUNTS = (
    "30/360 US",
    "30E/360",
    "ACT/360",
    "ACT/365F",
    "ACT/ACT ISDA",
    "ACT/ACT ICMA",
)
ADJUSTING_BDCS = ("Following", "Modified Following", "Preceding")
FREQUENCIES = (1, 2, 4, 12)


@given(
    start=st.dates(min_value=dt.date(2015, 1, 1), max_value=dt.date(2032, 12, 31)),
    span_days=st.integers(min_value=0, max_value=730),
    split_ratio=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    convention=st.sampled_from(("30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA")),
)
@settings(max_examples=200)
def test_daycount_monotonicity_and_additivity(
    start: dt.date, span_days: int, split_ratio: float, convention: str
) -> None:
    """Year fraction is non-negative, monotonic, and additive for linear day-counts."""
    end = start + dt.timedelta(days=span_days)
    mid = start + dt.timedelta(days=int(span_days * split_ratio))

    yf_total = year_fraction(start, end, convention)
    yf_left = year_fraction(start, mid, convention)
    yf_right = year_fraction(mid, end, convention)

    assert yf_total >= Decimal(0)
    assert yf_left >= Decimal(0)
    assert yf_right >= Decimal(0)
    assert yf_left <= yf_total
    if convention in ("ACT/360", "ACT/365F", "ACT/ACT ISDA"):
        with decimal.localcontext(load_registry().decimal_context()):
            assert abs((yf_left + yf_right) - yf_total) < Decimal("1e-40")


@pytest.mark.container
@given(
    issue=st.dates(min_value=dt.date(2024, 1, 1), max_value=dt.date(2026, 6, 30)),
    months_len=st.integers(min_value=6, max_value=60),
    freq=st.sampled_from(FREQUENCIES),
    bdc=st.sampled_from(ADJUSTING_BDCS),
    stub_type=st.sampled_from(("short_first", "long_first")),
    eom=st.booleans(),
)
@settings(max_examples=150)
def test_invariant_i13_payment_dates_business_days_and_increasing(
    issue: dt.date,
    months_len: int,
    freq: int,
    bdc: str,
    stub_type: str,
    eom: bool,
) -> None:
    """I13: Payment dates are business days under adjusting BDCs and strictly increase."""
    maturity = issue + dt.timedelta(days=months_len * 30)
    if maturity <= issue:
        return
    cal = load_calendar("IN")
    sched = generate_schedule(
        issue,
        maturity,
        frequency=freq,
        bdc=bdc,
        calendar_name="IN",
        eom=eom,
        stub_type=stub_type,  # type: ignore[arg-type]
    )
    assert len(sched) >= 1
    prev_pay: dt.date | None = None
    prev_acc: dt.date | None = None
    for period in sched:
        assert period.accrual_start < period.accrual_end
        if prev_acc is not None:
            assert period.accrual_start == prev_acc
        prev_acc = period.accrual_end

        assert cal.is_business_day(period.payment_date)
        if prev_pay is not None:
            assert period.payment_date > prev_pay
        prev_pay = period.payment_date


@pytest.mark.container
@given(
    issue=st.dates(min_value=dt.date(2023, 1, 1), max_value=dt.date(2025, 12, 31)),
    tenure_days=st.integers(min_value=180, max_value=1825),
    freq=st.sampled_from(FREQUENCIES),
    convention=st.sampled_from(ALL_DAY_COUNTS),
    settle_frac=st.floats(min_value=0.0, max_value=0.999, allow_nan=False, allow_infinity=False),
    coupon_bps=st.integers(min_value=0, max_value=1500),
    stub_type=st.sampled_from(("short_first", "long_first")),
)
@settings(max_examples=200)
def test_invariant_i4_accrued_interest_bounds_and_zero_on_coupon_date(
    issue: dt.date,
    tenure_days: int,
    freq: int,
    convention: str,
    settle_frac: float,
    coupon_bps: int,
    stub_type: str,
) -> None:
    """I4: 0 <= AI <= period coupon (including stub period coupon) and AI == 0 on coupon dates."""
    maturity = issue + dt.timedelta(days=tenure_days)
    face = Decimal("1000")
    coupon_rate = Decimal(coupon_bps) / Decimal("10000")
    sched = generate_schedule(
        issue,
        maturity,
        frequency=freq,
        bdc="Unadjusted",
        calendar_name="NONE",
        stub_type=stub_type,  # type: ignore[arg-type]
    )
    # 1. Check AI == 0 on issue date and every intermediate coupon boundary
    for period in sched:
        ai_on_coupon = accrued_interest(
            face,
            coupon_rate,
            period.accrual_start,
            period.accrual_start,
            convention,
            ref_start=period.ref_start,
            ref_end=period.ref_end,
            frequency=freq,
        )
        assert ai_on_coupon == Decimal(0)

    # 2. Pick a random settlement date inside [issue, maturity)
    offset = int(tenure_days * settle_frac)
    settlement = issue + dt.timedelta(days=offset)
    if settlement >= maturity:
        settlement = maturity - dt.timedelta(days=1)

    _, active = find_settlement_period(sched, settlement)
    period_coupon = (
        face
        * coupon_rate
        * year_fraction(
            active.accrual_start,
            active.accrual_end,
            convention,
            ref_start=active.ref_start,
            ref_end=active.ref_end,
            frequency=freq,
        )
    )
    ai = accrued_interest(
        face,
        coupon_rate,
        active.accrual_start,
        settlement,
        convention,
        ref_start=active.ref_start,
        ref_end=active.ref_end,
        frequency=freq,
    )
    assert Decimal(0) <= ai <= period_coupon + Decimal("1e-25")
