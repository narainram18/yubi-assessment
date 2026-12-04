"""Unit tests for Phase 5-lite continuous zero curve, curve pricing, and Z-spread solver."""

from __future__ import annotations

import ast
import datetime as dt
import decimal
from decimal import Decimal
from pathlib import Path

import pytest

from yubiprice.config import load_registry
from yubiprice.curve import (
    ZeroCurve,
    ZeroCurveNode,
    load_curve,
    price_from_curve,
    z_spread_from_price,
)
from yubiprice.errors import InvalidCurve, InvalidPriceOrYield, NonConvergence
from yubiprice.instruments import BondTermSheet, PrincipalPayment
from yubiprice.reference.engine import price_bond


def _sample_curve() -> ZeroCurve:
    return ZeroCurve(
        curve_id="SYN-TEST",
        source="SYNTHETIC",
        synthetic=True,
        interpolation="linear_zero",
        nodes=(
            ZeroCurveNode(tenor_years=Decimal("0.5"), zero_rate=Decimal("0.064")),
            ZeroCurveNode(tenor_years=Decimal("1.0"), zero_rate=Decimal("0.066")),
            ZeroCurveNode(tenor_years=Decimal("2.0"), zero_rate=Decimal("0.068")),
            ZeroCurveNode(tenor_years=Decimal("5.0"), zero_rate=Decimal("0.072")),
        ),
    )


def _sample_bullet(*, maturity: dt.date = dt.date(2029, 1, 15)) -> BondTermSheet:
    return BondTermSheet(
        bond_id="BULLET-5L",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.075"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=maturity,
        frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )


@pytest.mark.container
def test_curve_nodes_interpolation_monotonicity_and_zero_coupon_exactness(
    repo_root: Path,
) -> None:
    """Nodes match exp(-r*t), DF decreases monotonically, and zero-coupon == F*DF(T)."""
    disk_curve = load_curve(repo_root / "data" / "sample" / "curve.json")
    assert disk_curve.synthetic is True
    assert "SYNTHETIC" in disk_curve.source.upper()
    assert len(disk_curve.nodes) >= 5

    reg = load_registry()
    ctx = reg.decimal_context()
    for mode in ("linear_zero", "log_linear_df"):
        prev_df = Decimal(1)
        for node in disk_curve.nodes:
            df = disk_curve.discount_factor(
                node.tenor_years, interpolation=mode, context=ctx
            )
            with decimal.localcontext(ctx):
                expected = ctx.exp(-node.zero_rate * node.tenor_years)
            assert abs(df - expected) < Decimal("1e-35")
            assert Decimal(0) < df < prev_df
            prev_df = df

        # Midpoint DF lies strictly between endpoint DFs
        mid_df = disk_curve.discount_factor(Decimal("1.5"), interpolation=mode, context=ctx)
        df_1 = disk_curve.discount_factor(Decimal("1.0"), interpolation=mode, context=ctx)
        df_2 = disk_curve.discount_factor(Decimal("2.0"), interpolation=mode, context=ctx)
        assert df_2 < mid_df < df_1

    zero_bond = BondTermSheet(
        bond_id="ZERO-CURVE",
        bond_type="zero_coupon",
        face_value=Decimal("1000"),
        coupon_rate=Decimal(0),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2028, 1, 15),
        frequency=2,
        day_count="ACT/365F",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    settle = dt.date(2026, 1, 15)
    quote = price_from_curve(zero_bond, settle, _sample_curve())
    assert quote.accrued_interest == Decimal(0)
    t_exact = Decimal((dt.date(2028, 1, 15) - settle).days) / Decimal(365)
    expected_df = _sample_curve().discount_factor(t_exact, context=ctx)
    with decimal.localcontext(ctx):
        assert abs(quote.dirty_price - Decimal("1000") * expected_df) < Decimal("1e-35")


@pytest.mark.container
def test_parallel_shift_equals_spread_monotonic_and_flat_curve_parity() -> None:
    """+1bp parallel shift == +1bp spread; price decreases in spread; flat curve == periodic YTM."""
    curve = _sample_curve()
    bond = _sample_bullet()
    settle = dt.date(2025, 4, 10)
    bp = Decimal("0.0001")

    q0 = price_from_curve(bond, settle, curve, spread=Decimal(0))
    q_spread = price_from_curve(bond, settle, curve, spread=bp)
    q_shift = price_from_curve(bond, settle, curve.parallel_shift(bp), spread=Decimal(0))
    assert q_spread.dirty_price < q0.dirty_price
    assert abs(q_spread.dirty_price - q_shift.dirty_price) < Decimal("1e-30")
    assert abs(q_spread.clean_price - q_shift.clean_price) < Decimal("1e-30")

    # Continuous flat rate r + s agrees with periodic y = f*(exp((r+s)/f) - 1) under ACT/365F
    flat_curve = ZeroCurve(
        curve_id="FLAT",
        interpolation="linear_zero",
        nodes=(
            ZeroCurveNode(tenor_years=Decimal("1.0"), zero_rate=Decimal("0.07")),
            ZeroCurveNode(tenor_years=Decimal("10.0"), zero_rate=Decimal("0.07")),
        ),
    )
    act_bond = BondTermSheet(
        bond_id="ACT365-MATCH",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2029, 1, 15),
        frequency=2,
        day_count="ACT/365F",
        business_day_convention="Unadjusted",
        calendar="NONE",
        discounting="yearfrac_compounded",
    )
    s = Decimal("0.0125")
    ctx = load_registry().decimal_context()
    with decimal.localcontext(ctx):
        r_total = Decimal("0.07") + s
        freq = Decimal(2)
        y_equiv = freq * (ctx.exp(r_total / freq) - Decimal(1))

    q_c = price_from_curve(act_bond, settle, flat_curve, spread=s)
    q_p = price_bond(act_bond, settle, y_equiv, discounting="yearfrac_compounded")
    assert abs(q_c.dirty_price - q_p.dirty_price) < Decimal("1e-25")
    assert abs(q_c.clean_price - q_p.clean_price) < Decimal("1e-25")


@pytest.mark.container
def test_z_spread_round_trip_across_modes_and_amortizing() -> None:
    """z_spread_from_price inverts price_from_curve to <1e-12 across bond & curve types."""
    curve = _sample_curve()
    bullet = _sample_bullet()
    amort = BondTermSheet(
        bond_id="AMORT-CURVE",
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
    settle = dt.date(2025, 4, 10)
    for bond in (bullet, amort):
        for mode in ("linear_zero", "log_linear_df"):
            for target_s in (Decimal("-0.0045"), Decimal("0"), Decimal("0.0215")):
                q = price_from_curve(bond, settle, curve, spread=target_s, interpolation=mode)
                solved_clean = z_spread_from_price(
                    bond, settle, curve, q.clean_price, price_type="clean", interpolation=mode
                )
                solved_dirty = z_spread_from_price(
                    bond, settle, curve, q.dirty_price, price_type="dirty", interpolation=mode
                )
                assert abs(solved_clean.z_spread - target_s) < Decimal("1e-12")
                assert abs(solved_dirty.z_spread - target_s) < Decimal("1e-12")


def test_curve_extrapolation_guard_and_validation_errors(tmp_path: Path) -> None:
    """Out-of-range tenors, invalid curves, non-finite/unreachable inputs raise typed errors."""
    curve = _sample_curve()
    long_bond = _sample_bullet(maturity=dt.date(2032, 1, 15))
    settle = dt.date(2025, 4, 10)

    # Beyond 5Y max tenor -> InvalidCurve unless explicitly enabled
    with pytest.raises(InvalidCurve):
        price_from_curve(long_bond, settle, curve, allow_flat_extrapolation=False)

    quoted = price_from_curve(long_bond, settle, curve, allow_flat_extrapolation=True)
    solved = z_spread_from_price(
        long_bond,
        settle,
        curve,
        quoted.clean_price,
        allow_flat_extrapolation=True,
    )
    assert abs(solved.z_spread) < Decimal("1e-12")

    # Malformed curve structures
    with pytest.raises(InvalidCurve):
        ZeroCurve(nodes=())
    with pytest.raises(InvalidCurve):
        ZeroCurve(nodes=(ZeroCurveNode(tenor_years=Decimal("0"), zero_rate=Decimal("0.05")),))
    with pytest.raises(InvalidCurve):
        ZeroCurve(
            nodes=(
                ZeroCurveNode(tenor_years=Decimal("2.0"), zero_rate=Decimal("0.06")),
                ZeroCurveNode(tenor_years=Decimal("1.0"), zero_rate=Decimal("0.05")),
            )
        )
    with pytest.raises(InvalidCurve):
        ZeroCurve(
            day_count="30/360 US",
            nodes=(ZeroCurveNode(tenor_years=Decimal("1.0"), zero_rate=Decimal("0.05")),),
        )
    with pytest.raises(InvalidCurve):
        load_curve(tmp_path / "missing_curve.json")

    # Unreachable target price in Z-spread solver
    bullet = _sample_bullet()
    with pytest.raises(NonConvergence):
        z_spread_from_price(bullet, settle, curve, Decimal("-5"), price_type="dirty")


def test_curve_module_forbids_floats_at_runtime_and_ast(repo_root: Path) -> None:
    """curve.py rejects float arguments at runtime and contains zero float AST nodes."""
    curve = _sample_curve()
    bond = _sample_bullet()
    settle = dt.date(2025, 4, 10)

    with pytest.raises(InvalidPriceOrYield):
        price_from_curve(bond, settle, curve, spread=0.01)  # type: ignore[arg-type]
    with pytest.raises(InvalidPriceOrYield):
        z_spread_from_price(bond, settle, curve, 100.0)  # type: ignore[arg-type]

    rel = "src/yubiprice/curve.py"
    tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"), filename=rel)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            pytest.fail(f"Float literal {node.value!r} found in {rel}")
        if isinstance(node, ast.Name) and node.id == "float":
            pytest.fail(f"Reference to `float` found in {rel}")
