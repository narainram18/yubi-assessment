"""Adversarial and edge-case tests for Phase 2 instruments, cashflows, and reference pricing."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from yubiprice.errors import (
    InvalidPriceOrYield,
    InvalidSchedule,
    InvalidTermSheet,
    SettlementAfterMaturity,
    SettlementBeforeIssue,
    UnknownCalendar,
    UnknownConvention,
)
from yubiprice.instruments import BondTermSheet, PrincipalPayment, validate_term_sheet
from yubiprice.reference.engine import price_bond


def _sample_bullet(**overrides: object) -> BondTermSheet:
    base: dict[str, object] = {
        "bond_id": "EDGE-1",
        "bond_type": "fixed_bullet",
        "face_value": Decimal("100"),
        "coupon_rate": Decimal("0.06"),
        "issue_date": dt.date(2025, 1, 15),
        "maturity_date": dt.date(2028, 1, 15),
        "frequency": 2,
        "day_count": "ACT/ACT ICMA",
        "business_day_convention": "Unadjusted",
        "calendar": "NONE",
    }
    base.update(overrides)
    return validate_term_sheet(base)


def test_settlement_before_issue_and_after_maturity_raise_typed_errors() -> None:
    """Settlement outside [issue_date, maturity_date] raises typed exceptions."""
    bond = _sample_bullet()
    with pytest.raises(SettlementBeforeIssue):
        price_bond(bond, dt.date(2025, 1, 14), Decimal("0.06"))
    with pytest.raises(SettlementAfterMaturity):
        price_bond(bond, dt.date(2028, 1, 16), Decimal("0.06"))


def test_malformed_and_contradictory_term_sheets_raise_typed_errors() -> None:
    """Invalid term sheets always raise typed YubiPriceError subclasses (never leaks NaN)."""
    with pytest.raises(InvalidTermSheet):
        validate_term_sheet({"bond_id": "MISSING_FIELDS"})
    with pytest.raises(InvalidTermSheet):
        _sample_bullet(face_value=Decimal("-100"))
    with pytest.raises(InvalidTermSheet):
        _sample_bullet(face_value=Decimal("0"))
    with pytest.raises(InvalidTermSheet):
        _sample_bullet(coupon_rate=Decimal("-0.01"))
    with pytest.raises(InvalidTermSheet):
        _sample_bullet(maturity_date=dt.date(2025, 1, 15))
    with pytest.raises(InvalidTermSheet):
        _sample_bullet(bond_type="zero_coupon", coupon_rate=Decimal("0.05"))
    with pytest.raises(UnknownConvention):
        _sample_bullet(day_count="UNKNOWN_DC")
    with pytest.raises(UnknownConvention):
        _sample_bullet(business_day_convention="BAD_BDC")
    with pytest.raises(UnknownConvention):
        _sample_bullet(frequency=7)
    with pytest.raises(UnknownCalendar):
        _sample_bullet(calendar="ATLANTIS")
    with pytest.raises(InvalidPriceOrYield):
        _sample_bullet(face_value=Decimal("NaN"))
    with pytest.raises(InvalidPriceOrYield):
        price_bond(_sample_bullet(), dt.date(2025, 6, 1), Decimal("Infinity"))
    with pytest.raises(InvalidPriceOrYield):
        price_bond(_sample_bullet(), dt.date(2025, 6, 1), Decimal("-2.0"))


def test_amortizing_schedule_validation_errors() -> None:
    """Amortizing bonds reject missing schedule, wrong sum, or misaligned payment dates."""
    with pytest.raises(InvalidTermSheet):
        _sample_bullet(bond_type="amortizing")
    # Principal sum != face_value
    with pytest.raises(InvalidSchedule):
        _sample_bullet(
            bond_type="amortizing",
            face_value=Decimal("1000"),
            amortization_schedule=(
                PrincipalPayment(date=dt.date(2026, 1, 15), amount=Decimal("400")),
                PrincipalPayment(date=dt.date(2028, 1, 15), amount=Decimal("500")),
            ),
        )
    # Date not matching coupon accrual_end
    with pytest.raises(InvalidSchedule):
        _sample_bullet(
            bond_type="amortizing",
            face_value=Decimal("1000"),
            amortization_schedule=(
                PrincipalPayment(date=dt.date(2026, 2, 1), amount=Decimal("500")),
                PrincipalPayment(date=dt.date(2028, 1, 15), amount=Decimal("500")),
            ),
        )


def test_extreme_30yr_zero_and_negative_yield_and_tiny_coupon() -> None:
    """30-year bond, zero yield, negative yield, and tiny coupon price accurately."""
    bond_30y = _sample_bullet(
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2055, 1, 15),
        coupon_rate=Decimal("0.0001"),
    )
    q_zero = price_bond(bond_30y, dt.date(2025, 1, 15), Decimal("0"))
    expected_zero = Decimal("100") + Decimal(60) * Decimal("100") * Decimal("0.0001") / Decimal(2)
    assert abs(q_zero.clean_price - expected_zero) < Decimal("1e-35")

    q_neg = price_bond(bond_30y, dt.date(2025, 4, 10), Decimal("-0.01"))
    assert q_neg.dirty_price > Decimal("100")
    assert q_neg.dirty_price.is_finite()
