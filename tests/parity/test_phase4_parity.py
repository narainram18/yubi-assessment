"""Parity tests comparing fast float64 batch engine vs Decimal reference engine (I11)."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import numpy as np
import pytest

from yubiprice.batch import price_batch, yield_batch
from yubiprice.errors import NonConvergence
from yubiprice.instruments import BondTermSheet
from yubiprice.marketdata import generate_synthetic_bonds
from yubiprice.reference.engine import DiscountingMethod, price_bond
from yubiprice.risk import compute_risk
from yubiprice.yield_solver import yield_from_price


def _check_parity_batch(
    n_bonds: int, seed: int, discounting: DiscountingMethod
) -> dict[str, float]:
    """Compare fast batch vs Decimal reference engine across n_bonds and return stats."""
    cases = generate_synthetic_bonds(n_bonds, seed=seed, include_maturity_edge=True)
    bonds = [c.bond for c in cases]
    settles = [c.settlement_date for c in cases]
    yields_f = [float(c.yield_rate) for c in cases]

    fast_res = price_batch(bonds, settles, yields_f, discounting=discounting)
    assert fast_res.succeeded == n_bonds
    assert fast_res.failed == 0

    ref_dirty = np.empty(n_bonds, dtype=np.float64)
    ref_clean = np.empty(n_bonds, dtype=np.float64)
    ref_ai = np.empty(n_bonds, dtype=np.float64)
    ref_mac = np.empty(n_bonds, dtype=np.float64)
    ref_mod = np.empty(n_bonds, dtype=np.float64)
    ref_conv = np.empty(n_bonds, dtype=np.float64)
    ref_dv01 = np.empty(n_bonds, dtype=np.float64)

    for i, c in enumerate(cases):
        rm = compute_risk(c.bond, c.settlement_date, c.yield_rate, discounting=discounting)
        ref_dirty[i] = float(rm.dirty_price)
        ref_clean[i] = float(rm.clean_price)
        ref_ai[i] = float(rm.dirty_price - rm.clean_price)
        ref_mac[i] = float(rm.macaulay_duration)
        ref_mod[i] = float(rm.modified_duration)
        ref_conv[i] = float(rm.convexity)
        ref_dv01[i] = float(rm.dv01)

    metrics = {
        "dirty": (fast_res.dirty_price, ref_dirty),
        "clean": (fast_res.clean_price, ref_clean),
        "ai": (fast_res.accrued_interest, ref_ai),
        "mac": (fast_res.macaulay_duration, ref_mac),
        "mod": (fast_res.modified_duration, ref_mod),
        "conv": (fast_res.convexity, ref_conv),
        "dv01": (fast_res.dv01, ref_dv01),
    }

    stats: dict[str, float] = {}
    for name, (f_arr, r_arr) in metrics.items():
        abs_err = np.abs(f_arr - r_arr)
        denom = np.maximum(np.abs(r_arr), 1.0)
        rel_err = abs_err / denom
        stats[f"{name}_max_abs"] = float(np.max(abs_err))
        stats[f"{name}_max_rel"] = float(np.max(rel_err))

    # Empirically calibrated from 100k bond parity distribution:
    # Worst-case float64 error across M<=120 terms and exp(-e*log1p(y/f)) is ~2.5e-14 rel
    # (~110 ULPs of float64, bounded by (M + max_e) * eps_mach). Tight 1e-12 rel bound
    # gives ~40x margin over worst observed error while catching any real formula bug.
    for name in ("dirty", "clean", "ai", "mac", "mod", "conv", "dv01"):
        assert stats[f"{name}_max_rel"] < 1e-12, (
            f"{discounting} {name} max_rel={stats[f'{name}_max_rel']:.3e}"
        )
    return stats


@pytest.mark.container
@pytest.mark.parametrize("discounting", ["street_periodic", "yearfrac_compounded"])
def test_invariant_i11_fast_parity_5k_container_subset(discounting: DiscountingMethod) -> None:
    """I11 (container subset): 2.5k per discounting mode (5k total) vs Decimal reference."""
    _check_parity_batch(
        2_500,
        seed=5000 + (0 if discounting == "street_periodic" else 1),
        discounting=discounting,
    )


@pytest.mark.container
def test_fast_matches_reference_on_maturity_and_30_360_degeneracy() -> None:
    """Both engines agree on maturity-date zeros and 30/360 day-30->31 yield error."""
    b_30360 = BondTermSheet(
        bond_id="DEG-3031",
        bond_type="fixed_bullet",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        issue_date=dt.date(2024, 10, 2),
        maturity_date=dt.date(2025, 3, 31),
        frequency=2,
        day_count="30E/360",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    s_30 = dt.date(2025, 3, 30)
    for mode in ("street_periodic", "yearfrac_compounded"):
        ref_q = price_bond(b_30360, s_30, Decimal("0.07"), discounting=mode)
        fast_q = price_batch([b_30360], s_30, [0.07], discounting=mode)
        assert abs(fast_q.dirty_price[0] - float(ref_q.dirty_price)) < 1e-11
        assert abs(fast_q.clean_price[0] - float(ref_q.clean_price)) < 1e-11

        with pytest.raises(NonConvergence):
            yield_from_price(b_30360, s_30, ref_q.clean_price, discounting=mode)
        yb_deg = yield_batch([b_30360], s_30, [float(ref_q.clean_price)], discounting=mode)
        assert yb_deg.failed == 1
        assert yb_deg.errors[0].error_type == "NonConvergence"

        # Maturity date: 0.0 across all pricing/risk metrics; NonConvergence on yield
        ref_mat = compute_risk(b_30360, b_30360.maturity_date, Decimal("0.07"), discounting=mode)
        fast_mat = price_batch([b_30360], b_30360.maturity_date, [0.07], discounting=mode)
        assert fast_mat.dirty_price[0] == float(ref_mat.dirty_price) == 0.0
        assert fast_mat.clean_price[0] == float(ref_mat.clean_price) == 0.0
        assert fast_mat.dv01[0] == float(ref_mat.dv01) == 0.0

        with pytest.raises(NonConvergence):
            yield_from_price(b_30360, b_30360.maturity_date, Decimal("1000"), discounting=mode)
        yb_mat = yield_batch([b_30360], b_30360.maturity_date, [1000.0], discounting=mode)
        assert yb_mat.failed == 1
        assert yb_mat.errors[0].error_type == "NonConvergence"


def test_yield_batch_parity_against_reference_prices() -> None:
    """Vectorized yield_batch matches Decimal price_bond yields across conventions."""
    cases = generate_synthetic_bonds(1_000, seed=2026, include_maturity_edge=False)
    bonds = [c.bond for c in cases]
    settles = [c.settlement_date for c in cases]
    target_prices = [
        float(price_bond(c.bond, c.settlement_date, c.yield_rate).clean_price) for c in cases
    ]
    res = yield_batch(bonds, settles, target_prices, price_type="clean")
    assert res.succeeded == 1_000
    expected_y = np.array([float(c.yield_rate) for c in cases], dtype=np.float64)
    max_err = float(np.max(np.abs(res.yield_rate - expected_y)))
    assert max_err < 1e-10


@pytest.mark.slow
def test_invariant_i11_fast_parity_100k_bonds() -> None:
    """I11 (full 100k stress): Reference vs fast parity across 100,000 random bonds."""
    stats_street = _check_parity_batch(50_000, seed=100_000, discounting="street_periodic")
    stats_yf = _check_parity_batch(50_000, seed=100_001, discounting="yearfrac_compounded")
    print(f"\n[I11 50k street_periodic] {stats_street}")
    print(f"[I11 50k yearfrac_compounded] {stats_yf}")
