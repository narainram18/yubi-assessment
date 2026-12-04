"""Hypothesis property tests for Phase 5-lite invariants (I14 YTW <= YTM & Z-spread)."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from yubiprice.curve import ZeroCurve, ZeroCurveNode, price_from_curve, z_spread_from_price
from yubiprice.instruments import BondTermSheet, OptionScheduleItem
from yubiprice.optionality import yield_to_worst
from yubiprice.reference.engine import DiscountingMethod, build_pricing_terms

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
    tenure_days=st.integers(min_value=720, max_value=2500),
    freq=st.sampled_from((1, 2, 4)),
    dc=st.sampled_from(ALL_DAY_COUNTS),
    discounting=st.sampled_from(("street_periodic", "yearfrac_compounded")),
    coupon_bps=st.integers(min_value=100, max_value=1400),
    price_cents=st.integers(min_value=8500, max_value=11500),
    call1_bps=st.integers(min_value=9900, max_value=10400),
    call2_bps=st.integers(min_value=9900, max_value=10200),
    settle_frac=st.floats(min_value=0.0, max_value=0.75, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=60)
def test_invariant_i14_ytw_le_ytm_and_binding_consistency(
    tenure_days: int,
    freq: int,
    dc: str,
    discounting: DiscountingMethod,
    coupon_bps: int,
    price_cents: int,
    call1_bps: int,
    call2_bps: int,
    settle_frac: float,
) -> None:
    """I14: Across callable structures and prices, YTW <= YTM and binding metadata matches."""
    issue = dt.date(2025, 1, 15)
    maturity = issue + dt.timedelta(days=tenure_days)
    call1_date = issue + dt.timedelta(days=max(120, tenure_days // 3))
    call2_date = issue + dt.timedelta(days=max(240, (2 * tenure_days) // 3))
    assume(issue < call1_date < call2_date < maturity)

    bond = BondTermSheet(
        bond_id="I14-CALL",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal(coupon_bps) / Decimal("10000"),
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=dc,
        business_day_convention="Unadjusted",
        calendar="NONE",
        discounting=discounting,
        call_schedule=(
            OptionScheduleItem(date=call1_date, price=Decimal(call1_bps) / Decimal("100")),
            OptionScheduleItem(date=call2_date, price=Decimal(call2_bps) / Decimal("100")),
        ),
    )
    settlement = issue + dt.timedelta(days=int(tenure_days * settle_frac))
    assume((maturity - settlement).days >= 30)
    assume(settlement >= call1_date or (call1_date - settlement).days >= 30)
    assume(settlement >= call2_date or (call2_date - settlement).days >= 30)
    terms = build_pricing_terms(bond, settlement)
    assume(terms.exponents[-1] > Decimal(0))

    target_clean = Decimal(price_cents) / Decimal("100")
    res = yield_to_worst(bond, settlement, target_clean, price_type="clean")

    assert res.ytw <= res.ytm
    expected_candidates = [res.ytm] + [q.yield_rate for q in res.call_yields]
    assert res.ytw == min(expected_candidates)

    matching = [
        o
        for o in res.all_outcomes
        if o.exercise_date == res.binding_date and o.exercise_type == res.binding_type
    ]
    assert len(matching) == 1
    assert matching[0].yield_rate == res.ytw


@given(
    r1_bps=st.integers(min_value=200, max_value=900),
    r5_bps=st.integers(min_value=250, max_value=1100),
    spread_bps=st.integers(min_value=-150, max_value=500),
    mode=st.sampled_from(("linear_zero", "log_linear_df")),
    dc=st.sampled_from(("ACT/ACT ICMA", "ACT/365F", "30/360 US")),
)
@settings(max_examples=40)
def test_property_z_spread_round_trip(
    r1_bps: int,
    r5_bps: int,
    spread_bps: int,
    mode: str,
    dc: str,
) -> None:
    """Property: price_from_curve -> z_spread_from_price recovers spread within 1e-10."""
    curve = ZeroCurve(
        curve_id="PROP-CURVE",
        interpolation=mode,  # type: ignore[arg-type]
        nodes=(
            ZeroCurveNode(
                tenor_years=Decimal("0.5"), zero_rate=Decimal(r1_bps) / Decimal("10000")
            ),
            ZeroCurveNode(
                tenor_years=Decimal("2.5"),
                zero_rate=Decimal(r1_bps + r5_bps) / Decimal("20000"),
            ),
            ZeroCurveNode(
                tenor_years=Decimal("5.0"), zero_rate=Decimal(r5_bps) / Decimal("10000")
            ),
        ),
    )
    bond = BondTermSheet(
        bond_id="PROP-Z",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.075"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2029, 7, 15),
        frequency=2,
        day_count=dc,
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    settle = dt.date(2025, 4, 10)
    s = Decimal(spread_bps) / Decimal("10000")
    quote = price_from_curve(bond, settle, curve, spread=s)
    solved = z_spread_from_price(bond, settle, curve, quote.clean_price, price_type="clean")
    assert abs(solved.z_spread - s) < Decimal("1e-10")
