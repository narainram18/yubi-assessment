"""Unit tests for Phase 2 term sheets, cash flows, and Decimal reference engine."""

from __future__ import annotations

import ast
import datetime as dt
import decimal
from decimal import Decimal
from pathlib import Path

import pytest

from yubiprice.cashflows import CashFlow, generate_cashflows
from yubiprice.config import load_registry
from yubiprice.errors import InvalidPriceOrYield
from yubiprice.instruments import BondTermSheet, PrincipalPayment, validate_term_sheet
from yubiprice.reference.engine import PriceQuote, price_bond


@pytest.mark.container
def test_fixed_bullet_cashflows_and_pricing_on_coupon_date() -> None:
    """Settlement on a coupon date gives AI == 0 and dirty == clean."""
    bond = validate_term_sheet(
        {
            "bond_id": "GSEC-2029",
            "bond_type": "fixed_bullet",
            "face_value": "1000",
            "coupon_rate": "0.075",
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "frequency": "SEMI_ANNUAL",
            "day_count": "ACT/ACT ICMA",
            "business_day_convention": "Unadjusted",
            "calendar": "NONE",
        }
    )
    cfs = generate_cashflows(bond)
    assert len(cfs) == 10
    assert all(isinstance(cf, CashFlow) for cf in cfs)
    assert sum((cf.principal for cf in cfs), Decimal(0)) == Decimal("1000")

    quote = price_bond(bond, dt.date(2025, 1, 15), Decimal("0.075"))
    assert isinstance(quote, PriceQuote)
    assert quote.accrued_interest == Decimal(0)
    assert quote.dirty_price == quote.clean_price
    assert abs(quote.clean_price - Decimal("1000")) < Decimal("1e-40")


def test_settlement_on_maturity_and_one_remaining_cashflow() -> None:
    """Settlement on maturity returns 0 future PV; 1 remaining CF discounts correctly."""
    bond = BondTermSheet(
        bond_id="SHORT-1CF",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2026, 1, 15),
        frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    # One remaining cash flow (settled inside final period)
    quote_1cf = price_bond(bond, dt.date(2025, 10, 15), Decimal("0.06"))
    assert len(quote_1cf.remaining_cashflows) == 1
    assert quote_1cf.dirty_price > Decimal("100")
    with decimal.localcontext(load_registry().decimal_context()):
        assert quote_1cf.dirty_price == quote_1cf.clean_price + quote_1cf.accrued_interest

    # Settlement exactly on maturity date
    quote_mat = price_bond(bond, dt.date(2026, 1, 15), Decimal("0.06"))
    assert quote_mat.remaining_cashflows == ()
    assert quote_mat.accrued_interest == Decimal(0)
    assert quote_mat.dirty_price == Decimal(0)
    assert quote_mat.clean_price == Decimal(0)


@pytest.mark.container
def test_amortizing_bond_cashflows_and_pricing() -> None:
    """Amortizing bond computes interest on declining principal and matches manual PV."""
    bond = BondTermSheet(
        bond_id="AMORT-1",
        bond_type="amortizing",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.08"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2026, 7, 15),
        frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="Unadjusted",
        calendar="NONE",
        amortization_schedule=(
            PrincipalPayment(date=dt.date(2025, 7, 15), amount=Decimal("200")),
            PrincipalPayment(date=dt.date(2026, 1, 15), amount=Decimal("300")),
            PrincipalPayment(date=dt.date(2026, 7, 15), amount=Decimal("500")),
        ),
    )
    cfs = generate_cashflows(bond)
    assert [cf.outstanding_before for cf in cfs] == [
        Decimal("1000"),
        Decimal("800"),
        Decimal("500"),
    ]
    assert [cf.interest for cf in cfs] == [Decimal("40"), Decimal("32"), Decimal("20")]
    assert [cf.principal for cf in cfs] == [Decimal("200"), Decimal("300"), Decimal("500")]

    # Settle after first amortization inside period 2 (outstanding = 800)
    quote = price_bond(bond, dt.date(2025, 7, 15), Decimal("0.08"))
    assert len(quote.remaining_cashflows) == 2
    assert quote.accrued_interest == Decimal(0)
    assert abs(quote.clean_price - Decimal("800")) < Decimal("1e-40")


@pytest.mark.container
def test_reference_path_forbids_floats_at_runtime_and_ast(repo_root: Path) -> None:
    """Reference pricing path rejects float arguments and contains no float operations."""
    bond = BondTermSheet(
        bond_id="NOFLOAT",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.07"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2027, 1, 15),
        frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    with pytest.raises(InvalidPriceOrYield):
        price_bond(bond, dt.date(2025, 4, 10), 0.07)  # type: ignore[arg-type]

    # Static AST audit across reference engine, cashflows, and daycount modules
    for rel in (
        "src/yubiprice/reference/engine.py",
        "src/yubiprice/cashflows.py",
        "src/yubiprice/daycount.py",
    ):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                pytest.fail(f"Float literal {node.value!r} found in reference module {rel}")
            if isinstance(node, ast.Name) and node.id == "float":
                pytest.fail(f"Call/reference to `float` found in reference module {rel}")
