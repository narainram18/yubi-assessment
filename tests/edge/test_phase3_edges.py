"""Adversarial and edge-case tests for Phase 3 yield solver and risk metrics."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from yubiprice.errors import InvalidPriceOrYield, NonConvergence
from yubiprice.instruments import BondTermSheet
from yubiprice.reference.engine import price_bond
from yubiprice.risk import compute_risk
from yubiprice.yield_solver import yield_from_price


def _test_bond(freq: int = 2) -> BondTermSheet:
    return BondTermSheet(
        bond_id="EDGE-3",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.07"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2030, 1, 15),
        frequency=freq,
        day_count="ACT/ACT ICMA",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )


@pytest.mark.parametrize(
    "extreme_yield",
    [
        Decimal("0"),
        Decimal("-0.035"),
        Decimal("-0.50"),
        Decimal("-1.50"),  # near -f = -2.0 for semi-annual
        Decimal("0.50"),
        Decimal("3.00"),   # 300% annual yield
    ],
)
def test_extreme_yield_round_trip(extreme_yield: Decimal) -> None:
    """Yield solver handles negative, zero, near-(-f), and very high yields."""
    bond = _test_bond(freq=2)
    settle = dt.date(2025, 4, 10)
    quote = price_bond(bond, settle, extreme_yield)
    solved = yield_from_price(bond, settle, quote.clean_price, price_type="clean")
    assert abs(solved.yield_rate - extreme_yield) < Decimal("1e-11")


def test_price_near_zero_and_unreachable_prices_and_diagnostics() -> None:
    """Near-zero positive prices solve; unreachable prices raise NonConvergence with diagnostics."""
    bond = _test_bond(freq=2)
    settle = dt.date(2025, 4, 10)

    # Very small positive dirty price (requires high yield, still solvable)
    solved_tiny = yield_from_price(bond, settle, Decimal("0.05"), price_type="dirty")
    re_priced = price_bond(bond, settle, solved_tiny.yield_rate)
    assert abs(re_priced.dirty_price - Decimal("0.05")) < Decimal("1e-10")

    # Unreachable non-positive dirty price -> NonConvergence with structured diagnostics
    with pytest.raises(NonConvergence) as exc_info:
        yield_from_price(bond, settle, Decimal("0"), price_type="dirty")
    assert exc_info.value.iterations is not None
    assert exc_info.value.residual is not None

    with pytest.raises(NonConvergence):
        yield_from_price(bond, settle, Decimal("-10"), price_type="clean")

    # Impossibly tiny positive dirty price exceeding max yield bracket -> NonConvergence
    with pytest.raises(NonConvergence) as exc_hi:
        yield_from_price(bond, settle, Decimal("1e-30"), price_type="dirty")
    assert exc_hi.value.bracket is not None

    # Maturity date has zero future cash flows -> NonConvergence
    with pytest.raises(NonConvergence):
        yield_from_price(bond, bond.maturity_date, Decimal("100"), price_type="dirty")

    # Risk on exact maturity date returns zeros cleanly (no division by zero)
    rm_mat = compute_risk(bond, bond.maturity_date, Decimal("0.07"))
    assert rm_mat.macaulay_duration == Decimal(0)
    assert rm_mat.modified_duration == Decimal(0)
    assert rm_mat.convexity == Decimal(0)
    assert rm_mat.dv01 == Decimal(0)

    with pytest.raises(InvalidPriceOrYield):
        yield_from_price(bond, settle, Decimal("NaN"), price_type="clean")
