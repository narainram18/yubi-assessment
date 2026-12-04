"""Hypothesis property-based invariant tests for Phase 3 (I1, I2, I8, I9)."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from yubiprice.instruments import BondTermSheet
from yubiprice.reference.engine import DiscountingMethod, build_pricing_terms, price_bond
from yubiprice.risk import bump_dv01, compute_risk
from yubiprice.yield_solver import yield_from_price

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
    bond_type=st.sampled_from(("fixed_bullet", "zero_coupon")),
    issue=st.dates(min_value=dt.date(2023, 1, 1), max_value=dt.date(2025, 12, 31)),
    tenure_days=st.integers(min_value=180, max_value=2500),
    freq=st.sampled_from((1, 2, 4)),
    dc=st.sampled_from(ALL_DAY_COUNTS),
    discounting=st.sampled_from(("street_periodic", "yearfrac_compounded")),
    coupon_bps=st.integers(min_value=0, max_value=1400),
    yield_bps=st.integers(min_value=-150, max_value=2500),
    settle_frac=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=120)
def test_invariant_i1_yield_price_round_trip(
    bond_type: str,
    issue: dt.date,
    tenure_days: int,
    freq: int,
    dc: str,
    discounting: DiscountingMethod,
    coupon_bps: int,
    yield_bps: int,
    settle_frac: float,
) -> None:
    """I1: yield(price(y)) == y within 1e-10 across conventions and discounting modes."""
    maturity = issue + dt.timedelta(days=tenure_days)
    cpn = Decimal(0) if bond_type == "zero_coupon" else Decimal(coupon_bps) / Decimal("10000")
    yld = Decimal(yield_bps) / Decimal("10000")
    bond = BondTermSheet(
        bond_id="I1-RT",
        bond_type=bond_type,  # type: ignore[arg-type]
        face_value=Decimal("1000"),
        coupon_rate=cpn,
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=dc,
        business_day_convention="Unadjusted",
        calendar="NONE",
        discounting=discounting,
    )
    settlement = issue + dt.timedelta(days=int(tenure_days * settle_frac))
    if settlement >= maturity:
        settlement = maturity - dt.timedelta(days=1)

    terms = build_pricing_terms(bond, settlement)
    # Exclude 30/360 degenerate day-30 -> day-31 zero remaining day-count where P(y) is constant.
    assume(terms.exponents[-1] > Decimal(0))

    quote = price_bond(bond, settlement, yld)
    solved = yield_from_price(bond, settlement, quote.clean_price, price_type="clean")
    assert abs(solved.yield_rate - yld) < Decimal("1e-10")


@pytest.mark.container
@given(
    issue=st.dates(min_value=dt.date(2023, 1, 1), max_value=dt.date(2025, 12, 31)),
    tenure_days=st.integers(min_value=120, max_value=2500),
    freq=st.sampled_from((1, 2, 4)),
    dc=st.sampled_from(ALL_DAY_COUNTS),
    coupon_bps=st.integers(min_value=0, max_value=1400),
    y1_bps=st.integers(min_value=-200, max_value=1500),
    delta_bps=st.integers(min_value=1, max_value=1000),
    settle_frac=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=120)
def test_invariant_i2_price_strictly_decreasing_in_yield(
    issue: dt.date,
    tenure_days: int,
    freq: int,
    dc: str,
    coupon_bps: int,
    y1_bps: int,
    delta_bps: int,
    settle_frac: float,
) -> None:
    """I2: Dirty and clean prices strictly decrease as yield increases for plain bullets."""
    maturity = issue + dt.timedelta(days=tenure_days)
    bond = BondTermSheet(
        bond_id="I2-MONO",
        bond_type="fixed_bullet",
        face_value=Decimal("1000"),
        coupon_rate=Decimal(coupon_bps) / Decimal("10000"),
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

    terms = build_pricing_terms(bond, settlement)
    assume(terms.exponents[-1] > Decimal(0))

    y1 = Decimal(y1_bps) / Decimal("10000")
    y2 = Decimal(y1_bps + delta_bps) / Decimal("10000")
    q1 = price_bond(bond, settlement, y1)
    q2 = price_bond(bond, settlement, y2)
    assert q1.dirty_price > q2.dirty_price
    assert q1.clean_price > q2.clean_price


@pytest.mark.container
@given(
    issue=st.dates(min_value=dt.date(2023, 1, 1), max_value=dt.date(2025, 12, 31)),
    tenure_days=st.integers(min_value=180, max_value=3650),
    freq=st.sampled_from((1, 2, 4)),
    dc=st.sampled_from(ALL_DAY_COUNTS),
    discounting=st.sampled_from(("street_periodic", "yearfrac_compounded")),
    coupon_bps=st.integers(min_value=0, max_value=1400),
    yield_bps=st.integers(min_value=-150, max_value=2000),
    settle_frac=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=120)
def test_invariants_i8_and_i9_convexity_nonnegative_and_dv01_parity(
    issue: dt.date,
    tenure_days: int,
    freq: int,
    dc: str,
    discounting: DiscountingMethod,
    coupon_bps: int,
    yield_bps: int,
    settle_frac: float,
) -> None:
    """I8 & I9: Convexity >= 0 for plain bullets and analytic DV01 agrees with +-1bp bump DV01."""
    maturity = issue + dt.timedelta(days=tenure_days)
    bond = BondTermSheet(
        bond_id="I8-I9",
        bond_type="fixed_bullet",
        face_value=Decimal("1000"),
        coupon_rate=Decimal(coupon_bps) / Decimal("10000"),
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=dc,
        business_day_convention="Unadjusted",
        calendar="NONE",
        discounting=discounting,
    )
    settlement = issue + dt.timedelta(days=int(tenure_days * settle_frac))
    if settlement >= maturity:
        settlement = maturity - dt.timedelta(days=1)

    yld = Decimal(yield_bps) / Decimal("10000")
    rm = compute_risk(bond, settlement, yld)
    assert rm.convexity >= Decimal(0)

    bump = bump_dv01(bond, settlement, yld)
    assert abs(rm.dv01 - bump) < Decimal("1e-3")
