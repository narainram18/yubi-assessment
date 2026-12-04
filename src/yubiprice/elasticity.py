"""Primary bond issue price-elasticity of demand module (Phase 6, P1).

Models demand as ``Q(P) = a - b * P`` (``a > 0, b > 0``) for a primary bond
order book (prices quoted per 100 face value):
- Local point elasticity: ``e(P) = -b * P / (a - b * P)`` (defined on ``Q(P) > 0``).
- Proceeds: ``R(P) = P * Q(P) = a * P - b * P^2``.
- Revenue-maximizing price: ``P* = a / (2 * b)``, where ``e(P*) = -1`` exactly.
- Target clearing price: highest ``P_clear = (a - Q_target) / b`` with ``Q(P) >= Q_target``.
- Yield / coupon equivalent: exact reference-engine ``yield_from_price`` alongside
  first-order duration sensitivity ``dP / dy ≈ -D_mod * P_dirty``.
- Seeded bootstrap 95% confidence intervals (no global RNG state).
- Secondary local log-log constant-elasticity estimator (``ln Q = alpha + eps * ln P``),
  explicitly separated from linear proceeds optimization because constant-elasticity
  curves admit no interior revenue maximum.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.errors import InsufficientMarketData, InvalidPriceOrYield
from yubiprice.instruments import BondTermSheet, DiscountingMethod
from yubiprice.reference.engine import price_bond
from yubiprice.risk import compute_risk
from yubiprice.yield_solver import PriceType, yield_from_price


def _check_finite(val: float, name: str) -> float:
    if isinstance(val, bool):
        raise InvalidPriceOrYield(f"{name} cannot be boolean")
    out = float(val)
    if not math.isfinite(out):
        raise InvalidPriceOrYield(f"Non-finite {name}: {val!r}", context={"field": name})
    return out


def _ols_linear_params(
    p: np.ndarray[Any, Any], q: np.ndarray[Any, Any]
) -> tuple[float, float, float]:
    """Return ``(a, b, r2)`` for ``Q = a - b * P`` without validating array size."""
    p_mean = float(np.mean(p))
    q_mean = float(np.mean(q))
    dp = p - p_mean
    dq = q - q_mean
    s_pp = float(np.dot(dp, dp))
    if s_pp <= 1e-15:
        raise InsufficientMarketData("Price variance is too close to zero to fit OLS demand")
    s_pq = float(np.dot(dp, dq))
    b = -s_pq / s_pp
    a = q_mean + b * p_mean
    pred = a - b * p
    ss_res = float(np.sum((q - pred) ** 2))
    ss_tot = float(np.dot(dq, dq))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-15 else 1.0
    return a, b, max(0.0, min(1.0, r2))


def _ols_loglog_params(
    log_p: np.ndarray[Any, Any], log_q: np.ndarray[Any, Any]
) -> tuple[float, float, float]:
    """Return ``(alpha, epsilon, r2)`` for ``ln Q = alpha + epsilon * ln P``."""
    lp_mean = float(np.mean(log_p))
    lq_mean = float(np.mean(log_q))
    dlp = log_p - lp_mean
    dlq = log_q - lq_mean
    s_xx = float(np.dot(dlp, dlp))
    if s_xx <= 1e-15:
        raise InsufficientMarketData("Log-price variance is zero; cannot fit log-log demand")
    s_xy = float(np.dot(dlp, dlq))
    eps = s_xy / s_xx
    alpha = lq_mean - eps * lp_mean
    pred = alpha + eps * log_p
    ss_res = float(np.sum((log_q - pred) ** 2))
    ss_tot = float(np.dot(dlq, dlq))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-15 else 1.0
    return alpha, eps, max(0.0, min(1.0, r2))


class OrderBookPoint(BaseModel):
    """Validated primary-issue order-book row quoted in price (per 100) or yield."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    price: float | None = None
    yield_rate: float | None = None
    quantity: float

    @model_validator(mode="after")
    def _validate_point(self) -> OrderBookPoint:
        q = _check_finite(self.quantity, "quantity")
        if q < 0.0:
            raise InsufficientMarketData(
                f"Order-book quantity must be non-negative, got {q}",
                context={"quantity": q},
            )
        has_p = self.price is not None
        has_y = self.yield_rate is not None
        if has_p == has_y:
            raise InsufficientMarketData(
                "OrderBookPoint requires exactly one of 'price' or 'yield_rate'"
            )
        if self.price is not None:
            p = _check_finite(self.price, "price")
            if p <= 0.0:
                raise InvalidPriceOrYield(
                    f"Order-book price must be strictly positive, got {p}",
                    context={"price": p},
                )
        if self.yield_rate is not None:
            _check_finite(self.yield_rate, "yield_rate")
        return self


class BootstrapCI(BaseModel):
    """Deterministic percentile 95% confidence interval from seeded resampling."""

    model_config = ConfigDict(frozen=True)

    lower: float
    upper: float
    n_valid: int
    n_total: int


class LinearDemandFit(BaseModel):
    """Fitted OLS linear demand curve ``Q(P) = intercept_a - slope_b * P``."""

    model_config = ConfigDict(frozen=True)

    intercept_a: float
    slope_b: float
    r_squared: float
    n_points: int
    price_min: float
    price_max: float
    choke_price: float

    def predict(self, price: float) -> float:
        """Return predicted demand ``Q(P) = a - b * P`` (clipped at domain check if needed)."""
        p = _check_finite(price, "price")
        if p <= 0.0:
            raise InvalidPriceOrYield(f"price must be strictly positive, got {p}")
        return self.intercept_a - self.slope_b * p

    def point_elasticity(self, price: float) -> float:
        """Compute local elasticity ``e(P) = -b * P / (a - b * P)`` where ``Q(P) > 0``."""
        p = _check_finite(price, "price")
        if p <= 0.0:
            raise InvalidPriceOrYield(f"price must be strictly positive, got {p}")
        q_val = self.intercept_a - self.slope_b * p
        if q_val <= 0.0:
            raise InvalidPriceOrYield(
                f"Demand Q(P)={q_val:.6g} <= 0 at price={p}; point elasticity is undefined "
                f"at or above choke price a/b={self.choke_price:.4f}",
                context={"price": p, "predicted_q": q_val, "choke_price": self.choke_price},
            )
        return (-self.slope_b * p) / q_val

    def proceeds(self, price: float) -> float:
        """Compute total proceeds ``R(P) = P * Q(P)``."""
        p = _check_finite(price, "price")
        if p <= 0.0:
            raise InvalidPriceOrYield(f"price must be strictly positive, got {p}")
        return p * (self.intercept_a - self.slope_b * p)

    def revenue_max_price(self) -> float:
        """Return revenue-maximizing price ``P* = a / (2 * b)`` where ``e(P*) == -1``."""
        return self.intercept_a / (2.0 * self.slope_b)

    def price_to_clear(self, target_size: float, *, min_price: float = 0.0) -> float:
        """Return highest price where ``Q(P) >= target_size``, checking feasibility."""
        return price_to_clear(self, target_size, min_price=min_price)


class LogLogElasticityFit(BaseModel):
    """Secondary local constant-elasticity fit ``ln Q = alpha + epsilon * ln P``."""

    model_config = ConfigDict(frozen=True)

    alpha: float
    epsilon: float
    r_squared: float
    n_points: int
    ci_95: BootstrapCI | None = None


class YieldEquivalentResult(BaseModel):
    """Comparison of exact implied yield vs duration-approximated yield shift."""

    model_config = ConfigDict(frozen=True)

    reference_price: float
    reference_yield: float
    target_price: float
    implied_yield_exact: float
    implied_yield_duration_approx: float
    modified_duration: float
    delta_yield_bps_exact: float
    delta_yield_bps_approx: float


class SensitivityRow(BaseModel):
    """Single row of the price / yield / elasticity / proceeds sensitivity grid."""

    model_config = ConfigDict(frozen=True)

    price: float
    predicted_quantity: float
    point_elasticity: float
    proceeds: float
    implied_yield_exact: float | None = None
    implied_yield_duration_approx: float | None = None


class ElasticityReport(BaseModel):
    """Comprehensive primary-issue demand elasticity analysis output."""

    model_config = ConfigDict(frozen=True)

    fit: LinearDemandFit
    revenue_max_price: float
    revenue_max_quantity: float
    revenue_max_proceeds: float
    elasticity_at_revenue_max: float
    reference_price: float
    elasticity_at_reference: float
    target_size: float | None
    clearing_price: float | None
    elasticity_at_clearing: float | None
    yield_equivalent: YieldEquivalentResult | None
    ci_a_95: BootstrapCI
    ci_b_95: BootstrapCI
    ci_revenue_max_price_95: BootstrapCI
    ci_clearing_price_95: BootstrapCI | None
    ci_reference_elasticity_95: BootstrapCI
    loglog_secondary: LogLogElasticityFit
    sensitivity_table: list[SensitivityRow]
    seed: int


def _validate_price_quantity_vectors(
    prices: Sequence[float], quantities: Sequence[float]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    if len(prices) != len(quantities):
        raise InsufficientMarketData(
            f"Length mismatch: {len(prices)} prices vs {len(quantities)} quantities"
        )
    if len(prices) < 3:
        raise InsufficientMarketData(
            f"Need at least 3 order-book points, got {len(prices)}",
            context={"n_points": len(prices)},
        )
    p_vals = [_check_finite(float(x), "price") for x in prices]
    q_vals = [_check_finite(float(y), "quantity") for y in quantities]
    for p_v, q_v in zip(p_vals, q_vals, strict=True):
        if p_v <= 0.0:
            raise InvalidPriceOrYield(f"Prices must be strictly positive, got {p_v}")
        if q_v < 0.0:
            raise InsufficientMarketData(f"Quantities must be non-negative, got {q_v}")
    if len(set(p_vals)) < 3:
        raise InsufficientMarketData(
            "Need at least 3 distinct price levels to estimate demand slope",
            context={"distinct_prices": len(set(p_vals))},
        )
    if sum(q_vals) <= 0.0:
        raise InsufficientMarketData("All quantities are zero; demand curve is unidentifiable")
    return np.asarray(p_vals, dtype=np.float64), np.asarray(q_vals, dtype=np.float64)


def fit_linear_demand(
    prices: Sequence[float],
    quantities: Sequence[float],
) -> LinearDemandFit:
    """Fit ``Q(P) = a - b * P`` by OLS with strict domain & degeneracy guards."""
    p_arr, q_arr = _validate_price_quantity_vectors(prices, quantities)
    a, b, r2 = _ols_linear_params(p_arr, q_arr)
    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0.0 or b <= 0.0:
        raise InsufficientMarketData(
            f"Fitted demand must satisfy a > 0 and b > 0 (downward-sloping); got a={a}, b={b}",
            context={"intercept_a": a, "slope_b": b},
        )
    return LinearDemandFit(
        intercept_a=a,
        slope_b=b,
        r_squared=r2,
        n_points=int(p_arr.size),
        price_min=float(np.min(p_arr)),
        price_max=float(np.max(p_arr)),
        choke_price=a / b,
    )


def point_elasticity(fit: LinearDemandFit, price: float) -> float:
    """Return local price elasticity ``e(P) = -b * P / (a - b * P)``."""
    return fit.point_elasticity(price)


def price_to_clear(
    fit: LinearDemandFit,
    target_size: float,
    *,
    min_price: float = 0.0,
) -> float:
    """Compute highest feasible price where predicted ``Q(P) >= target_size``."""
    target = _check_finite(target_size, "target_size")
    p_floor = _check_finite(min_price, "min_price")
    if p_floor < 0.0:
        raise InvalidPriceOrYield(f"min_price cannot be negative, got {p_floor}")
    if target <= 0.0:
        raise InsufficientMarketData(
            f"target_size must be strictly positive, got {target}",
            context={"target_size": target},
        )
    max_at_floor = fit.intercept_a - fit.slope_b * p_floor
    if target >= fit.intercept_a or target > max_at_floor:
        raise InsufficientMarketData(
            f"target_size={target:.4f} exceeds maximum feasible demand "
            f"{max_at_floor:.4f} at min_price={p_floor:.4f}",
            context={
                "target_size": target,
                "max_demand_at_min_price": max_at_floor,
                "intercept_a": fit.intercept_a,
            },
        )
    return (fit.intercept_a - target) / fit.slope_b


def yield_equivalent(
    bond: BondTermSheet,
    settlement_date: dt.date,
    target_price: float,
    *,
    ref_yield: Decimal | float | None = None,
    ref_price: float | None = None,
    price_type: PriceType = "clean",
    discounting: DiscountingMethod | None = None,
    registry: ConventionRegistry | None = None,
) -> YieldEquivalentResult:
    """Convert a per-100-face price move into exact implied yield & duration approximation."""
    reg = registry if registry is not None else load_registry()
    t_price = _check_finite(target_price, "target_price")
    if t_price <= 0.0:
        raise InvalidPriceOrYield(f"target_price must be positive, got {t_price}")

    scale_to_bond = float(bond.face_value) / 100.0
    scale_to_100 = 100.0 / float(bond.face_value)

    if ref_yield is not None:
        y_ref_f = _check_finite(float(ref_yield), "ref_yield")
        y_ref_dec = (
            Decimal(str(ref_yield))
            if isinstance(ref_yield, Decimal)
            else Decimal(f"{y_ref_f:.15g}")
        )
    elif ref_price is not None:
        p_ref_in = _check_finite(ref_price, "ref_price")
        if p_ref_in <= 0.0:
            raise InvalidPriceOrYield(f"ref_price must be positive, got {p_ref_in}")
        ref_dec_amt = Decimal(f"{p_ref_in * scale_to_bond:.15g}")
        y_ref_dec = yield_from_price(
            bond,
            settlement_date,
            ref_dec_amt,
            price_type=price_type,
            discounting=discounting,
            registry=reg,
        ).yield_rate
        y_ref_f = float(y_ref_dec)
    else:
        y_ref_dec = bond.coupon_rate
        y_ref_f = float(y_ref_dec)

    ref_quote = price_bond(
        bond, settlement_date, y_ref_dec, discounting=discounting, registry=reg
    )
    ref_risk = compute_risk(
        bond, settlement_date, y_ref_dec, discounting=discounting, registry=reg
    )
    p_ref_selected = float(
        ref_quote.clean_price if price_type == "clean" else ref_quote.dirty_price
    ) * scale_to_100
    p_ref_dirty_100 = float(ref_risk.dirty_price) * scale_to_100
    d_mod = float(ref_risk.modified_duration)
    if d_mod <= 0.0 or p_ref_dirty_100 <= 0.0:
        raise InvalidPriceOrYield("Non-positive duration or price prevents yield mapping")

    target_bond_price = Decimal(f"{t_price * scale_to_bond:.15g}")
    y_exact_res = yield_from_price(
        bond,
        settlement_date,
        target_bond_price,
        price_type=price_type,
        discounting=discounting,
        registry=reg,
    )
    y_exact = float(y_exact_res.yield_rate)
    # First-order duration: dP/dy ~ -D_mod * P_dirty => dy ~ -(P - P_ref)/(D_mod * P_dirty)
    delta_y_approx = -(t_price - p_ref_selected) / (d_mod * p_ref_dirty_100)
    y_approx = y_ref_f + delta_y_approx

    return YieldEquivalentResult(
        reference_price=p_ref_selected,
        reference_yield=y_ref_f,
        target_price=t_price,
        implied_yield_exact=y_exact,
        implied_yield_duration_approx=y_approx,
        modified_duration=d_mod,
        delta_yield_bps_exact=(y_exact - y_ref_f) * 10_000.0,
        delta_yield_bps_approx=delta_y_approx * 10_000.0,
    )


def fit_loglog_elasticity(
    prices: Sequence[float],
    quantities: Sequence[float],
    *,
    seed: int | None = None,
    n_bootstrap: int = 1000,
) -> LogLogElasticityFit:
    """Fit local log-log model ``ln Q = alpha + eps * ln P`` as a secondary estimator."""
    p_arr, q_arr = _validate_price_quantity_vectors(prices, quantities)
    pos_mask = (p_arr > 0.0) & (q_arr > 0.0)
    if int(np.sum(pos_mask)) < 3:
        raise InsufficientMarketData("Need at least 3 positive-quantity points for log-log fit")
    p_pos = p_arr[pos_mask]
    q_pos = q_arr[pos_mask]
    if np.unique(p_pos).size < 3:
        raise InsufficientMarketData(
            "Need at least 3 distinct positive-quantity prices for log-log fit"
        )

    log_p = np.log(p_pos)
    log_q = np.log(q_pos)
    alpha, eps, r2 = _ols_loglog_params(log_p, log_q)

    ci: BootstrapCI | None = None
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise InvalidPriceOrYield("seed must be an explicit integer")
        rng = np.random.default_rng(seed)
        eps_samples: list[float] = []
        n_obs = int(log_p.size)
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n_obs, size=n_obs)
            lp_b = log_p[idx]
            if np.ptp(lp_b) <= 1e-15:
                continue
            _, eps_b, _ = _ols_loglog_params(lp_b, log_q[idx])
            eps_samples.append(eps_b)
        if len(eps_samples) < max(20, n_bootstrap // 5):
            raise InsufficientMarketData(
                "Too few non-degenerate bootstrap resamples for log-log CI"
            )
        lo, hi = np.percentile(np.asarray(eps_samples, dtype=np.float64), [2.5, 97.5])
        ci = BootstrapCI(
            lower=float(lo), upper=float(hi), n_valid=len(eps_samples), n_total=n_bootstrap
        )

    return LogLogElasticityFit(
        alpha=alpha,
        epsilon=eps,
        r_squared=r2,
        n_points=int(p_pos.size),
        ci_95=ci,
    )


def _bootstrap_linear(
    p_arr: np.ndarray[Any, Any],
    q_arr: np.ndarray[Any, Any],
    *,
    reference_price: float,
    target_size: float | None,
    min_price: float,
    seed: int,
    n_bootstrap: int,
) -> tuple[BootstrapCI, BootstrapCI, BootstrapCI, BootstrapCI | None, BootstrapCI]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise InvalidPriceOrYield("seed must be an explicit integer")
    if n_bootstrap < 50:
        raise InsufficientMarketData("n_bootstrap must be >= 50")

    rng = np.random.default_rng(seed)
    n = int(p_arr.size)
    a_vals: list[float] = []
    b_vals: list[float] = []
    pstar_vals: list[float] = []
    pclr_vals: list[float] = []
    eref_vals: list[float] = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        pb = p_arr[idx]
        if np.unique(pb).size < 2 or float(np.ptp(pb)) <= 1e-12:
            continue
        qb = q_arr[idx]
        try:
            ab, bb, _ = _ols_linear_params(pb, qb)
        except InsufficientMarketData:
            continue
        if ab <= 0.0 or bb <= 0.0:
            continue
        q_ref = ab - bb * reference_price
        if q_ref <= 0.0:
            continue
        a_vals.append(ab)
        b_vals.append(bb)
        pstar_vals.append(ab / (2.0 * bb))
        eref_vals.append((-bb * reference_price) / q_ref)
        if target_size is not None:
            p_c = (ab - target_size) / bb
            if p_c > min_price and p_c > 0.0:
                pclr_vals.append(p_c)

    min_valid = max(20, n_bootstrap // 5)
    if len(a_vals) < min_valid:
        raise InsufficientMarketData(
            f"Only {len(a_vals)}/{n_bootstrap} bootstrap resamples yielded "
            "valid downward-sloping demand",
            context={"n_valid": len(a_vals), "n_bootstrap": n_bootstrap},
        )

    def _ci(vals: list[float]) -> BootstrapCI:
        lo, hi = np.percentile(np.asarray(vals, dtype=np.float64), [2.5, 97.5])
        return BootstrapCI(
            lower=float(lo), upper=float(hi), n_valid=len(vals), n_total=n_bootstrap
        )

    ci_clr: BootstrapCI | None = None
    if target_size is not None:
        if len(pclr_vals) < min_valid:
            raise InsufficientMarketData(
                "Too few feasible bootstrap resamples cleared target_size for CI estimation"
            )
        ci_clr = _ci(pclr_vals)

    return _ci(a_vals), _ci(b_vals), _ci(pstar_vals), ci_clr, _ci(eref_vals)


def analyze_order_book(
    points: Sequence[OrderBookPoint | Mapping[str, Any]],
    *,
    reference_price: float | None = None,
    target_size: float | None = None,
    min_price: float = 0.0,
    bond: BondTermSheet | None = None,
    settlement_date: dt.date | None = None,
    price_type: PriceType = "clean",
    discounting: DiscountingMethod | None = None,
    seed: int,
    n_bootstrap: int = 1000,
    registry: ConventionRegistry | None = None,
) -> ElasticityReport:
    """Analyze a primary bond issue order book end-to-end with deterministic bootstrap CIs."""
    reg = registry if registry is not None else load_registry()
    parsed = [
        pt if isinstance(pt, OrderBookPoint) else OrderBookPoint.model_validate(dict(pt))
        for pt in points
    ]
    if len(parsed) < 3:
        raise InsufficientMarketData(f"Need at least 3 order-book points, got {len(parsed)}")

    prices: list[float] = []
    quantities: list[float] = []
    scale_to_100 = 100.0 / float(bond.face_value) if bond is not None else 1.0
    for pt in parsed:
        if pt.price is not None:
            prices.append(pt.price)
        else:
            if bond is None or settlement_date is None:
                raise InsufficientMarketData(
                    "Yield-quoted order book requires both bond term sheet and settlement_date"
                )
            assert pt.yield_rate is not None
            quote = price_bond(
                bond,
                settlement_date,
                Decimal(f"{pt.yield_rate:.15g}"),
                discounting=discounting,
                registry=reg,
            )
            px_dec = quote.clean_price if price_type == "clean" else quote.dirty_price
            prices.append(float(px_dec) * scale_to_100)
        quantities.append(pt.quantity)

    p_arr, q_arr = _validate_price_quantity_vectors(prices, quantities)
    fit = fit_linear_demand(prices, quantities)
    p_star = fit.revenue_max_price()
    q_star = fit.predict(p_star)
    r_star = fit.proceeds(p_star)
    e_star = fit.point_elasticity(p_star)

    ref_px = (
        float(np.median(p_arr))
        if reference_price is None
        else _check_finite(reference_price, "reference_price")
    )
    e_ref = fit.point_elasticity(ref_px)

    p_clear: float | None = None
    e_clear: float | None = None
    if target_size is not None:
        p_clear = fit.price_to_clear(target_size, min_price=min_price)
        e_clear = fit.point_elasticity(p_clear)

    y_eq: YieldEquivalentResult | None = None
    if bond is not None and settlement_date is not None:
        target_for_yield = p_clear if p_clear is not None else ref_px
        y_eq = yield_equivalent(
            bond,
            settlement_date,
            target_for_yield,
            ref_price=ref_px,
            price_type=price_type,
            discounting=discounting,
            registry=reg,
        )

    ci_a, ci_b, ci_pstar, ci_pclr, ci_eref = _bootstrap_linear(
        p_arr,
        q_arr,
        reference_price=ref_px,
        target_size=target_size,
        min_price=min_price,
        seed=seed,
        n_bootstrap=n_bootstrap,
    )
    loglog_fit = fit_loglog_elasticity(prices, quantities, seed=seed, n_bootstrap=n_bootstrap)

    lo_grid = max(
        1e-6,
        min(fit.price_min, p_clear if p_clear is not None else fit.price_min, p_star * 0.9),
    )
    hi_grid = min(fit.choke_price * 0.95, max(fit.price_max, p_star * 1.05))
    if hi_grid <= lo_grid:
        hi_grid = min(fit.choke_price * 0.95, fit.price_max)
        lo_grid = min(fit.price_min, hi_grid * 0.9)
    grid_points = sorted(
        {
            round(float(x), 6)
            for x in np.linspace(lo_grid, hi_grid, 7).tolist()
            + [ref_px, p_star]
            + ([p_clear] if p_clear is not None and p_clear < fit.choke_price else [])
        }
    )

    sens_rows: list[SensitivityRow] = []
    for px in grid_points:
        if px <= 0.0 or fit.intercept_a - fit.slope_b * px <= 0.0:
            continue
        row_y_ex: float | None = None
        row_y_ap: float | None = None
        if bond is not None and settlement_date is not None and y_eq is not None:
            ye_row = yield_equivalent(
                bond,
                settlement_date,
                px,
                ref_yield=Decimal(f"{y_eq.reference_yield:.15g}"),
                price_type=price_type,
                discounting=discounting,
                registry=reg,
            )
            row_y_ex = ye_row.implied_yield_exact
            row_y_ap = ye_row.implied_yield_duration_approx
        sens_rows.append(
            SensitivityRow(
                price=px,
                predicted_quantity=fit.predict(px),
                point_elasticity=fit.point_elasticity(px),
                proceeds=fit.proceeds(px),
                implied_yield_exact=row_y_ex,
                implied_yield_duration_approx=row_y_ap,
            )
        )

    return ElasticityReport(
        fit=fit,
        revenue_max_price=p_star,
        revenue_max_quantity=q_star,
        revenue_max_proceeds=r_star,
        elasticity_at_revenue_max=e_star,
        reference_price=ref_px,
        elasticity_at_reference=e_ref,
        target_size=target_size,
        clearing_price=p_clear,
        elasticity_at_clearing=e_clear,
        yield_equivalent=y_eq,
        ci_a_95=ci_a,
        ci_b_95=ci_b,
        ci_revenue_max_price_95=ci_pstar,
        ci_clearing_price_95=ci_pclr,
        ci_reference_elasticity_95=ci_eref,
        loglog_secondary=loglog_fit,
        sensitivity_table=sens_rows,
        seed=seed,
    )


def _run_demo() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    bond_file = repo_root / "data" / "sample" / "sample_bond.json"
    book_file = repo_root / "data" / "sample" / "sample_order_book.json"

    bond = BondTermSheet.model_validate_json(bond_file.read_text(encoding="utf-8"))
    book_payload = json.loads(book_file.read_text(encoding="utf-8"))
    settle = dt.date.fromisoformat(str(book_payload["settlement_date"]))
    target_size = float(book_payload["target_issue_size"])
    ref_price = float(book_payload["reference_price"])
    pts = [OrderBookPoint.model_validate(row) for row in book_payload["orders"]]

    rep = analyze_order_book(
        pts,
        reference_price=ref_price,
        target_size=target_size,
        bond=bond,
        settlement_date=settle,
        seed=20261206,
        n_bootstrap=1000,
    )
    assert rep.yield_equivalent is not None
    print("=== yubiprice Synthetic Primary Issue Elasticity Demo ===")
    print(
        f"Bond: {bond.bond_id} | Settle: {settle.isoformat()} | "
        f"Orders: {rep.fit.n_points} (SYNTHETIC)"
    )
    print(
        f"Linear Demand: Q(P) = a - b*P | a={rep.fit.intercept_a:.3f} "
        f"95% CI [{rep.ci_a_95.lower:.3f}, {rep.ci_a_95.upper:.3f}], "
        f"b={rep.fit.slope_b:.4f} 95% CI [{rep.ci_b_95.lower:.4f}, {rep.ci_b_95.upper:.4f}], "
        f"R2={rep.fit.r_squared:.4f}"
    )
    print(
        f"Reference P={rep.reference_price:.4f} | e(P)={rep.elasticity_at_reference:.4f} "
        f"95% CI [{rep.ci_reference_elasticity_95.lower:.4f}, "
        f"{rep.ci_reference_elasticity_95.upper:.4f}]"
    )
    print(
        f"Revenue-Max Price P*={rep.revenue_max_price:.4f} | "
        f"Q(P*)={rep.revenue_max_quantity:.2f} | "
        f"e(P*)={rep.elasticity_at_revenue_max:.4f} | "
        f"Max Proceeds={rep.revenue_max_proceeds:,.2f}"
    )
    assert rep.clearing_price is not None and rep.elasticity_at_clearing is not None
    print(
        f"Clearing Price (target={target_size:.1f}): P_clear={rep.clearing_price:.4f} | "
        f"Implied Yield={rep.yield_equivalent.implied_yield_exact * 100:.4f}% "
        f"(duration approx={rep.yield_equivalent.implied_yield_duration_approx * 100:.4f}%) | "
        f"e(P_clear)={rep.elasticity_at_clearing:.4f}"
    )
    assert rep.loglog_secondary.ci_95 is not None
    print(
        f"Secondary Log-Log Local Elasticity: eps={rep.loglog_secondary.epsilon:.4f} "
        f"95% CI [{rep.loglog_secondary.ci_95.lower:.4f}, {rep.loglog_secondary.ci_95.upper:.4f}]"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m yubiprice.elasticity --demo``."""
    parser = argparse.ArgumentParser(description="Primary bond issue demand elasticity analyzer.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the seeded synthetic primary-issue order-book demonstration.",
    )
    args = parser.parse_args(argv)
    if args.demo:
        return _run_demo()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
