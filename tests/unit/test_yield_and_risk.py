"""Unit tests for Phase 3 discounting modes, yield solver, and risk metrics."""

from __future__ import annotations

import ast
import datetime as dt
from decimal import Decimal
from pathlib import Path

import pytest

from yubiprice.config import load_registry
from yubiprice.errors import InvalidPriceOrYield, UnknownConvention
from yubiprice.instruments import BondTermSheet, PrincipalPayment
from yubiprice.reference.engine import price_bond
from yubiprice.risk import RiskMetrics, bump_dv01, compute_risk
from yubiprice.yield_solver import YieldResult, yield_from_price


def _bullet(
    *,
    day_count: str = "ACT/ACT ICMA",
    frequency: int = 2,
    coupon_rate: str = "0.075",
    discounting: str | None = None,
) -> BondTermSheet:
    return BondTermSheet(
        bond_id="U-BOND",
        bond_type="fixed_bullet",
        face_value=Decimal("1000"),
        coupon_rate=Decimal(coupon_rate),
        issue_date=dt.date(2024, 1, 15),
        maturity_date=dt.date(2029, 1, 15),
        frequency=frequency,
        day_count=day_count,
        business_day_convention="Unadjusted",
        calendar="NONE",
        end_of_month=False,
        discounting=discounting,  # type: ignore[arg-type]
    )


def test_discounting_config_option_agreement_and_documented_difference(tmp_path: Path) -> None:
    """Discounting mode defaults to street_periodic and switches live via config or arg."""
    reg = load_registry()
    assert reg.defaults.discounting == "street_periodic"

    # Regular ACT/ACT ICMA: street_periodic and yearfrac_compounded agree identically.
    icma_bond = _bullet(day_count="ACT/ACT ICMA")
    settle = dt.date(2025, 4, 10)
    y = Decimal("0.07")
    q_street = price_bond(icma_bond, settle, y, discounting="street_periodic")
    q_yf = price_bond(icma_bond, settle, y, discounting="yearfrac_compounded")
    assert abs(q_street.clean_price - q_yf.clean_price) < Decimal("1e-35")

    # ACT/365F: methods differ cleanly due to 365-day yearfrac vs periodic coupon grid.
    act365_bond = _bullet(day_count="ACT/365F")
    q_365_street = price_bond(act365_bond, settle, y, discounting="street_periodic")
    q_365_yf = price_bond(act365_bond, settle, y, discounting="yearfrac_compounded")
    assert abs(q_365_street.clean_price - q_365_yf.clean_price) > Decimal("0.01")

    # Live config override switches default without code change.
    cfg = tmp_path / "conventions.yaml"
    cfg_text = (Path(reg.source_path).read_text(encoding="utf-8")).replace(
        'discounting: "street_periodic"',
        'discounting: "yearfrac_compounded"',
    )
    cfg.write_text(cfg_text, encoding="utf-8")
    custom_reg = load_registry(cfg)
    assert custom_reg.defaults.discounting == "yearfrac_compounded"
    q_custom = price_bond(act365_bond, settle, y, registry=custom_reg)
    assert q_custom.clean_price == q_365_yf.clean_price

    with pytest.raises(UnknownConvention):
        price_bond(icma_bond, settle, y, discounting="magic")  # type: ignore[arg-type]


@pytest.mark.container
def test_yield_solver_clean_and_dirty_and_zero_and_amortizing() -> None:
    """Yield solver recovers exact yields for bullet, zero-coupon, and amortizing bonds."""
    settle = dt.date(2025, 4, 10)
    bullet = _bullet()
    target_y = Decimal("0.0825")
    q = price_bond(bullet, settle, target_y)

    res_clean = yield_from_price(bullet, settle, q.clean_price, price_type="clean")
    res_dirty = yield_from_price(bullet, settle, q.dirty_price, price_type="dirty")
    assert isinstance(res_clean, YieldResult)
    assert abs(res_clean.yield_rate - target_y) < Decimal("1e-12")
    assert abs(res_dirty.yield_rate - target_y) < Decimal("1e-12")
    assert res_clean.method == "brent+newton"

    zero = BondTermSheet(
        bond_id="ZERO",
        bond_type="zero_coupon",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0"),
        issue_date=dt.date(2024, 1, 15),
        maturity_date=dt.date(2029, 1, 15),
        frequency=2,
        day_count="ACT/365F",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    qz = price_bond(zero, settle, Decimal("0.064"))
    rz = yield_from_price(zero, settle, qz.clean_price, price_type="clean")
    assert abs(rz.yield_rate - Decimal("0.064")) < Decimal("1e-12")

    amort = BondTermSheet(
        bond_id="AMORT",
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
            PrincipalPayment(date=dt.date(2025, 7, 15), amount=Decimal("250")),
            PrincipalPayment(date=dt.date(2026, 1, 15), amount=Decimal("250")),
            PrincipalPayment(date=dt.date(2026, 7, 15), amount=Decimal("500")),
        ),
    )
    qa = price_bond(amort, dt.date(2025, 4, 10), Decimal("0.091"))
    ra = yield_from_price(amort, dt.date(2025, 4, 10), qa.clean_price, price_type="clean")
    assert abs(ra.yield_rate - Decimal("0.091")) < Decimal("1e-12")


@pytest.mark.container
def test_risk_metrics_and_bump_dv01_parity() -> None:
    """Analytic Macaulay, modified, convexity, and DV01 match bump DV01."""
    bond = _bullet()
    settle = dt.date(2025, 4, 10)
    y = Decimal("0.075")
    rm = compute_risk(bond, settle, y)
    assert isinstance(rm, RiskMetrics)
    assert rm.macaulay_duration > rm.modified_duration > Decimal(0)
    assert rm.convexity > Decimal(0)
    assert rm.dv01 < Decimal(0)

    bump = bump_dv01(bond, settle, y)
    assert abs(rm.dv01 - bump) < Decimal("1e-4")


@pytest.mark.container
def test_phase3_modules_forbid_floats_at_runtime_and_ast(repo_root: Path) -> None:
    """yield_solver.py and risk.py reject float arguments and contain zero float AST nodes."""
    bond = _bullet()
    settle = dt.date(2025, 4, 10)
    with pytest.raises(InvalidPriceOrYield):
        yield_from_price(bond, settle, 100.0)  # type: ignore[arg-type]
    with pytest.raises(InvalidPriceOrYield):
        compute_risk(bond, settle, 0.07)  # type: ignore[arg-type]

    for rel in ("src/yubiprice/yield_solver.py", "src/yubiprice/risk.py"):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                pytest.fail(f"Float literal {node.value!r} found in {rel}")
            if isinstance(node, ast.Name) and node.id == "float":
                pytest.fail(f"Reference to `float` found in {rel}")
