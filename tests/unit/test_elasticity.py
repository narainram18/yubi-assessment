"""Unit and integration tests for primary bond issue demand elasticity (Phase 6)."""

from __future__ import annotations

import datetime as dt
import math
import os
import random
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from yubiprice.elasticity import (
    ElasticityReport,
    OrderBookPoint,
    analyze_order_book,
    fit_linear_demand,
    fit_loglog_elasticity,
    point_elasticity,
    price_to_clear,
    yield_equivalent,
)
from yubiprice.errors import InsufficientMarketData, InvalidPriceOrYield
from yubiprice.instruments import BondTermSheet
from yubiprice.marketdata import generate_loglog_order_book, generate_synthetic_order_book
from yubiprice.reference.engine import price_bond
from yubiprice.risk import compute_risk


def _sample_issue_bond() -> BondTermSheet:
    return BondTermSheet(
        bond_id="IN-CORP-2031",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0725"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2030, 1, 15),
        frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="Modified Following",
        calendar="IN",
    )


@pytest.mark.container
def test_noiseless_linear_recovery_and_revenue_max_at_unit_elasticity() -> None:
    """Noiseless linear quotes recover exact (a, b), P* = a/(2b), and e(P*) == -1."""
    true_a = 1800.0
    true_b = 15.0
    prices = [92.0, 94.0, 96.0, 98.0, 100.0, 102.0, 104.0]
    quantities = [true_a - true_b * p for p in prices]

    fit = fit_linear_demand(prices, quantities)
    assert abs(fit.intercept_a - true_a) < 1e-10
    assert abs(fit.slope_b - true_b) < 1e-10
    assert abs(fit.r_squared - 1.0) < 1e-12

    p_star = fit.revenue_max_price()
    assert abs(p_star - true_a / (2.0 * true_b)) < 1e-10
    assert abs(point_elasticity(fit, p_star) - (-1.0)) < 1e-12

    # Proceeds strictly peak at P*
    r_star = fit.proceeds(p_star)
    assert r_star > fit.proceeds(p_star - 1.0)
    assert r_star > fit.proceeds(p_star + 1.0)

    # Clearing price for Q_target = 300 -> (1800 - 300) / 15 = 100.0
    p_clr = price_to_clear(fit, 300.0)
    assert abs(p_clr - 100.0) < 1e-10
    assert abs(fit.predict(p_clr) - 300.0) < 1e-10


def test_elasticity_monotonically_more_elastic_with_price() -> None:
    """Under linear demand Q = a - bP, elasticity decreases monotonically from 0 toward -inf."""
    fit = fit_linear_demand([90.0, 95.0, 100.0, 105.0], [1100.0, 1000.0, 900.0, 800.0])
    grid = [80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0]
    elasticities = [point_elasticity(fit, p) for p in grid]
    assert all(e < 0.0 for e in elasticities)
    assert all(
        e2 < e1 for e1, e2 in zip(elasticities[:-1], elasticities[1:], strict=True)
    )


@pytest.mark.parametrize("seed", [101, 202, 303, 404, 505])
def test_planted_linear_elasticity_recovery_within_bootstrap_ci(seed: int) -> None:
    """Planted (a, b, P*, e(P_ref)) fall inside deterministic bootstrap 95% CI across seeds."""
    rng = random.Random(seed)
    true_a = rng.uniform(1200.0, 2200.0)
    true_b = rng.uniform(8.0, 18.0)
    p_ref = rng.uniform(96.0, 103.0)
    # Keep demand comfortably positive in [90, 108]
    if true_a - true_b * 108.0 <= 20.0:
        true_a = true_b * 115.0 + 100.0

    book = generate_synthetic_order_book(
        48,
        a=true_a,
        b=true_b,
        price_min=90.0,
        price_max=108.0,
        noise_std=10.0,
        seed=seed,
    )
    report = analyze_order_book(
        book,
        reference_price=p_ref,
        target_size=max(50.0, 0.4 * true_a),
        seed=seed + 999,
        n_bootstrap=800,
    )
    assert isinstance(report, ElasticityReport)
    true_e_ref = -true_b * p_ref / (true_a - true_b * p_ref)
    true_p_star = true_a / (2.0 * true_b)

    assert report.ci_a_95.lower <= true_a <= report.ci_a_95.upper
    assert report.ci_b_95.lower <= true_b <= report.ci_b_95.upper
    p_lo, p_hi = report.ci_revenue_max_price_95.lower, report.ci_revenue_max_price_95.upper
    assert p_lo <= true_p_star <= p_hi
    e_lo, e_hi = report.ci_reference_elasticity_95.lower, report.ci_reference_elasticity_95.upper
    assert e_lo <= true_e_ref <= e_hi


def test_planted_loglog_local_elasticity_and_non_memorization() -> None:
    """Secondary log-log estimator recovers planted eps and responds to changed parameters."""
    pts_a = generate_loglog_order_book(
        45, scale_a=1e7, elasticity_eps=-2.2, log_noise_std=0.015, seed=11
    )
    pts_b = generate_loglog_order_book(
        45, scale_a=1e9, elasticity_eps=-3.6, log_noise_std=0.015, seed=22
    )

    fit_a = fit_loglog_elasticity(
        [p.price for p in pts_a if p.price is not None],
        [p.quantity for p in pts_a],
        seed=11,
        n_bootstrap=600,
    )
    fit_b = fit_loglog_elasticity(
        [p.price for p in pts_b if p.price is not None],
        [p.quantity for p in pts_b],
        seed=22,
        n_bootstrap=600,
    )
    assert fit_a.ci_95 is not None and fit_b.ci_95 is not None
    assert fit_a.ci_95.lower <= -2.2 <= fit_a.ci_95.upper
    assert fit_b.ci_95.lower <= -3.6 <= fit_b.ci_95.upper
    assert abs(fit_a.epsilon - fit_b.epsilon) > 0.8


@pytest.mark.container
def test_bootstrap_determinism_and_row_order_invariance() -> None:
    """Same seed produces bit-identical CI; shuffled rows produce identical OLS parameters."""
    book = list(
        generate_synthetic_order_book(40, a=1600.0, b=12.0, noise_std=6.0, seed=777)
    )
    rep1 = analyze_order_book(book, reference_price=100.0, target_size=350.0, seed=42)
    rep2 = analyze_order_book(book, reference_price=100.0, target_size=350.0, seed=42)
    assert rep1.fit == rep2.fit
    assert rep1.ci_b_95 == rep2.ci_b_95
    assert rep1.ci_reference_elasticity_95 == rep2.ci_reference_elasticity_95

    shuffled = list(reversed(book))
    rep_shuf = analyze_order_book(shuffled, reference_price=100.0, target_size=350.0, seed=42)
    assert abs(rep_shuf.fit.intercept_a - rep1.fit.intercept_a) < 1e-10
    assert abs(rep_shuf.fit.slope_b - rep1.fit.slope_b) < 1e-10
    assert abs(rep_shuf.revenue_max_price - rep1.revenue_max_price) < 1e-10


def test_yield_quoted_book_and_duration_equivalent_roundtrip() -> None:
    """Yield-quoted quotes map via reference engine and agree with dP/dy ~ -D_mod * P."""
    bond = _sample_issue_bond()
    settle = dt.date(2025, 4, 10)
    y_ref = Decimal("0.0725")
    ref_quote = price_bond(bond, settle, y_ref)
    ref_risk = compute_risk(bond, settle, y_ref)

    yield_quotes = [0.065, 0.068, 0.071, 0.074, 0.077, 0.080]
    pts: list[OrderBookPoint] = []
    for idx, y_val in enumerate(yield_quotes):
        pts.append(OrderBookPoint(yield_rate=y_val, quantity=180.0 + idx * 70.0))

    rep = analyze_order_book(
        pts,
        bond=bond,
        settlement_date=settle,
        reference_price=float(ref_quote.clean_price),
        target_size=400.0,
        seed=88,
    )
    assert rep.yield_equivalent is not None
    assert rep.clearing_price is not None

    # Round-trip implied yield back through reference price_bond
    y_eq = rep.yield_equivalent
    repriced = price_bond(bond, settle, Decimal(str(y_eq.implied_yield_exact)))
    assert abs(float(repriced.clean_price) - rep.clearing_price) < 1e-10

    # Local small-shift check for yield_equivalent vs -D_mod * P
    small_target = float(ref_quote.clean_price) - float(ref_risk.modified_duration) * float(
        ref_quote.clean_price
    ) * 0.0010  # ~ +10bp yield shift
    ye_small = yield_equivalent(bond, settle, small_target, ref_yield=y_ref)
    assert abs(ye_small.implied_yield_exact - ye_small.implied_yield_duration_approx) < 5e-5


def test_degenerate_and_infeasible_inputs_raise_typed_errors() -> None:
    """Degenerate books, infeasible targets, Q<=0, and NaN/inf raise typed errors (I15)."""
    with pytest.raises(InsufficientMarketData):
        fit_linear_demand([99.0, 100.0], [100.0, 90.0])  # < 3 points

    with pytest.raises(InsufficientMarketData):
        fit_linear_demand([100.0, 100.0, 100.0], [100.0, 110.0, 120.0])  # constant price

    with pytest.raises(InsufficientMarketData):
        fit_linear_demand([99.0, 99.0, 101.0, 101.0], [120.0, 115.0, 90.0, 85.0])  # < 3 distinct P

    with pytest.raises(InsufficientMarketData):
        fit_linear_demand([98.0, 100.0, 102.0], [0.0, 0.0, 0.0])  # all-zero quantity

    with pytest.raises(InsufficientMarketData):
        fit_linear_demand([98.0, 100.0, 102.0], [100.0, -5.0, 50.0])  # negative quantity

    with pytest.raises(InsufficientMarketData):
        fit_linear_demand([98.0, 100.0, 102.0], [80.0, 100.0, 120.0])  # upward sloping b < 0

    with pytest.raises(InvalidPriceOrYield):
        fit_linear_demand([98.0, float("nan"), 102.0], [120.0, 100.0, 80.0])

    fit = fit_linear_demand([95.0, 100.0, 105.0], [150.0, 100.0, 50.0])  # a=1100, b=10, choke=110
    with pytest.raises(InvalidPriceOrYield):
        point_elasticity(fit, 110.0)  # Q(110) == 0
    with pytest.raises(InvalidPriceOrYield):
        point_elasticity(fit, 115.0)  # Q(115) < 0

    with pytest.raises(InsufficientMarketData):
        price_to_clear(fit, 1200.0)  # exceeds intercept a=1100
    with pytest.raises(InsufficientMarketData):
        price_to_clear(fit, 250.0, min_price=90.0)  # Q(90) = 200 < 250


def test_elasticity_cli_demo_exits_cleanly(repo_root: Path) -> None:
    """Running python -m yubiprice.elasticity --demo emits finite summary and exits 0."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "yubiprice.elasticity", "--demo"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    out = proc.stdout
    assert "Linear Demand" in out
    assert "Revenue-Max Price" in out
    assert "Clearing Price" in out
    assert math.isfinite(float(out.split("a=")[1].split()[0]))
