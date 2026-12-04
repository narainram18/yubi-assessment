"""Hypothesis property-based invariant tests for Phase 2 (I3, I5, I6, I7)."""

from __future__ import annotations

import datetime as dt
import decimal
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubiprice.cashflows import generate_cashflows
from yubiprice.config import load_registry
from yubiprice.daycount import year_fraction
from yubiprice.instruments import BondTermSheet, PrincipalPayment
from yubiprice.reference.engine import price_bond
from yubiprice.schedule import add_months, generate_schedule

ALL_DAY_COUNTS = (
    "30/360 US",
    "30E/360",
    "ACT/360",
    "ACT/365F",
    "ACT/ACT ISDA",
    "ACT/ACT ICMA",
)


@pytest.mark.container
@given(
    # I3 (par property) holds strictly when coupon periods are unstubbed and regular with
    # equal per-period fractions 1/f: ACT/ACT ICMA (always 1/f on regular periods), and
    # 30/360 US or 30E/360 when coupon day <= 27 (Feb 28 triggers non-leap Feb EOM in 30/360 US).
    issue_year=st.integers(min_value=2020, max_value=2028),
    issue_month=st.integers(min_value=1, max_value=12),
    issue_day=st.integers(min_value=1, max_value=27),
    periods=st.integers(min_value=1, max_value=16),
    freq=st.sampled_from((1, 2, 4, 12)),
    dc=st.sampled_from(("ACT/ACT ICMA", "30/360 US", "30E/360")),
    coupon_bps=st.integers(min_value=10, max_value=1500),
    face_int=st.integers(min_value=100, max_value=10000),
    cpn_idx=st.integers(min_value=0, max_value=15),
)
@settings(max_examples=150)
def test_invariant_i3_par_property_on_regular_equal_period_coupons(
    issue_year: int,
    issue_month: int,
    issue_day: int,
    periods: int,
    freq: int,
    dc: str,
    coupon_bps: int,
    face_int: int,
    cpn_idx: int,
) -> None:
    """I3: On coupon dates with y == c, clean price == face for regular equal-period conventions."""
    issue = dt.date(issue_year, issue_month, issue_day)
    step_months = 12 // freq
    maturity = add_months(issue, periods * step_months, eom=False)
    rate = Decimal(coupon_bps) / Decimal("10000")
    face = Decimal(face_int)

    bond = BondTermSheet(
        bond_id="PAR-TEST",
        bond_type="fixed_bullet",
        face_value=face,
        coupon_rate=rate,
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=dc,
        business_day_convention="Unadjusted",
        calendar="NONE",
        end_of_month=False,
    )
    settle_period = cpn_idx % periods
    settlement = add_months(issue, settle_period * step_months, eom=False)
    quote = price_bond(bond, settlement, rate)
    assert quote.accrued_interest == Decimal(0)
    assert abs(quote.clean_price - face) < Decimal("1e-35")


@pytest.mark.container
@given(
    bond_type=st.sampled_from(("fixed_bullet", "zero_coupon")),
    issue=st.dates(min_value=dt.date(2022, 1, 1), max_value=dt.date(2025, 12, 31)),
    tenure_days=st.integers(min_value=200, max_value=2000),
    freq=st.sampled_from((1, 2, 4)),
    dc=st.sampled_from(ALL_DAY_COUNTS),
    coupon_bps=st.integers(min_value=0, max_value=1500),
    yield_bps=st.integers(min_value=-200, max_value=2000),
    settle_frac=st.floats(min_value=0.0, max_value=0.99, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200)
def test_invariant_i5_dirty_equals_clean_plus_accrued_exact(
    bond_type: str,
    issue: dt.date,
    tenure_days: int,
    freq: int,
    dc: str,
    coupon_bps: int,
    yield_bps: int,
    settle_frac: float,
) -> None:
    """I5: dirty == clean + AI exactly in the Decimal reference path."""
    maturity = issue + dt.timedelta(days=tenure_days)
    cpn = Decimal(0) if bond_type == "zero_coupon" else Decimal(coupon_bps) / Decimal("10000")
    yld = Decimal(yield_bps) / Decimal("10000")
    bond = BondTermSheet(
        bond_id="I5-TEST",
        bond_type=bond_type,  # type: ignore[arg-type]
        face_value=Decimal("1000"),
        coupon_rate=cpn,
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=dc,
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    offset = int(tenure_days * settle_frac)
    settlement = issue + dt.timedelta(days=offset)
    if settlement >= maturity:
        settlement = maturity - dt.timedelta(days=1)

    quote = price_bond(bond, settlement, yld)
    reg = load_registry()
    with decimal.localcontext(reg.decimal_context()):
        assert quote.dirty_price == quote.clean_price + quote.accrued_interest


@pytest.mark.container
@given(
    weights=st.lists(st.integers(min_value=1, max_value=500), min_size=2, max_size=10),
    freq=st.sampled_from((1, 2, 4)),
)
@settings(max_examples=100)
def test_invariant_i6_sum_of_scheduled_principal_equals_face(
    weights: list[int], freq: int
) -> None:
    """I6: Sum of scheduled principal cash flows equals face value across amortizing schedules."""
    issue = dt.date(2024, 1, 15)
    step_months = 12 // freq
    maturity = add_months(issue, len(weights) * step_months, eom=False)
    sched = generate_schedule(
        issue, maturity, frequency=freq, bdc="Unadjusted", calendar_name="NONE", eom=False
    )
    amounts = [Decimal(w) for w in weights]
    face = sum(amounts, Decimal(0))
    amort = tuple(
        PrincipalPayment(date=period.accrual_end, amount=amt)
        for period, amt in zip(sched, amounts, strict=True)
    )
    bond = BondTermSheet(
        bond_id="I6-AMORT",
        bond_type="amortizing",
        face_value=face,
        coupon_rate=Decimal("0.07"),
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count="ACT/ACT ICMA",
        business_day_convention="Unadjusted",
        calendar="NONE",
        end_of_month=False,
        amortization_schedule=amort,
    )
    cfs = generate_cashflows(bond)
    assert sum((cf.principal for cf in cfs), Decimal(0)) == face


@pytest.mark.container
@given(
    issue=st.dates(min_value=dt.date(2023, 1, 1), max_value=dt.date(2025, 12, 31)),
    tenure_days=st.integers(min_value=60, max_value=3650),
    freq=st.sampled_from((1, 2, 4)),
    dc=st.sampled_from(ALL_DAY_COUNTS),
    yield_bps=st.integers(min_value=-150, max_value=2000),
    settle_frac=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
    face_int=st.integers(min_value=100, max_value=5000),
)
@settings(max_examples=150)
def test_invariant_i7_zero_coupon_closed_form_under_convention(
    issue: dt.date,
    tenure_days: int,
    freq: int,
    dc: str,
    yield_bps: int,
    settle_frac: float,
    face_int: int,
) -> None:
    """I7: Zero-coupon price equals F / (1 + y/f)^(f * tau) under active day-count."""
    maturity = issue + dt.timedelta(days=tenure_days)
    face = Decimal(face_int)
    yld = Decimal(yield_bps) / Decimal("10000")
    bond = BondTermSheet(
        bond_id="I7-ZERO",
        bond_type="zero_coupon",
        face_value=face,
        coupon_rate=Decimal(0),
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=dc,
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    settlement = issue + dt.timedelta(days=int(tenure_days * settle_frac))
    if settlement >= maturity:
        settlement = maturity - dt.timedelta(days=1)

    quote = price_bond(bond, settlement, yld)
    reg = load_registry()
    ctx = reg.decimal_context()
    tau = year_fraction(
        settlement,
        maturity,
        dc,
        ref_end=maturity,
        frequency=freq,
        eom=reg.defaults.end_of_month,
        registry=reg,
    )
    with decimal.localcontext(ctx):
        base = Decimal(1) + yld / Decimal(freq)
        expected = face / ctx.power(base, Decimal(freq) * tau)
    assert quote.accrued_interest == Decimal(0)
    assert quote.dirty_price == quote.clean_price
    assert abs(quote.clean_price - expected) < Decimal("1e-35")
