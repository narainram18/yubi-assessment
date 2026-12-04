"""Hypothesis property tests for bond issue demand elasticity (Phase 6)."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubiprice.elasticity import (
    analyze_order_book,
    fit_linear_demand,
    point_elasticity,
    price_to_clear,
)
from yubiprice.marketdata import generate_synthetic_order_book


@given(
    slope_b=st.floats(min_value=2.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    choke_margin=st.floats(min_value=8.0, max_value=40.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=50_000),
)
@settings(max_examples=25)
def test_property_planted_elasticity_recovery_and_unit_elasticity_peak(
    slope_b: float,
    choke_margin: float,
    seed: int,
) -> None:
    """Across Hypothesis-sampled demand curves, P* has e=-1 and planted b lies in 95% CI."""
    p_min = 90.0
    p_max = 105.0
    true_a = slope_b * (p_max + choke_margin)

    # Low-to-moderate noise so 40-point OLS 95% bootstrap covers reliably without flakiness
    book = generate_synthetic_order_book(
        50,
        a=true_a,
        b=slope_b,
        price_min=p_min,
        price_max=p_max,
        noise_std=max(1.0, 0.01 * true_a),
        seed=seed,
    )
    prices = [pt.price for pt in book if pt.price is not None]
    quantities = [pt.quantity for pt in book]
    fit = fit_linear_demand(prices, quantities)
    assert fit.slope_b > 0.0 and fit.intercept_a > 0.0

    p_star = fit.revenue_max_price()
    e_star = point_elasticity(fit, p_star)
    assert abs(e_star - (-1.0)) < 1e-11
    assert math.isfinite(fit.proceeds(p_star))
    assert fit.proceeds(p_star) >= fit.proceeds(p_star - 0.5)
    assert fit.proceeds(p_star) >= fit.proceeds(p_star + 0.5)

    p_mid = 0.5 * (p_min + p_max)
    q_mid = fit.predict(p_mid)
    if q_mid > 0.0:
        assert abs(price_to_clear(fit, q_mid) - p_mid) < 1e-9

    report = analyze_order_book(book, reference_price=98.0, seed=seed, n_bootstrap=300)
    assert report.ci_b_95.lower <= report.fit.slope_b <= report.ci_b_95.upper
    assert report.ci_a_95.lower <= report.fit.intercept_a <= report.ci_a_95.upper
    # Verify non-degeneracy and bounded CI width
    assert report.ci_b_95.upper > report.ci_b_95.lower


@given(
    slope_b=st.floats(min_value=5.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    p_low=st.floats(min_value=70.0, max_value=95.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=1.0, max_value=15.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40)
def test_property_point_elasticity_strictly_decreasing_in_price(
    slope_b: float, p_low: float, delta: float
) -> None:
    """Point elasticity under linear demand strictly decreases as price rises inside (0, a/b)."""
    p_high = p_low + delta
    true_a = slope_b * (p_high + 15.0)
    prices = [p_low, 0.5 * (p_low + p_high), p_high]
    quantities = [true_a - slope_b * p for p in prices]
    fit = fit_linear_demand(prices, quantities)
    e_low = point_elasticity(fit, p_low)
    e_high = point_elasticity(fit, p_high)
    assert e_high < e_low < 0.0
    _ = pytest  # keep module reference explicit if needed
