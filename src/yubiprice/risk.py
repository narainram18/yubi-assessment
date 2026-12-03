"""Pure-Decimal bond interest-rate risk metrics (Phase 3).

Computes analytic Macaulay duration, modified duration, convexity, and DV01,
plus central-difference bump DV01 (``+-1bp``) for invariant verification:

- Macaulay duration:
      ``D_mac = sum(t_k * PV_k) / P_dirty``
- Modified duration:
      ``D_mod = D_mac / (1 + y / f)``
- Analytic convexity:
      ``C = sum(t_k * (t_k + 1 / f) * PV_k) / (P_dirty * (1 + y / f)^2)``
- Analytic DV01 (signed price change for +1bp yield shift):
      ``DV01 = -D_mod * P_dirty * 0.0001``
- Central-difference bump DV01:
      ``(P_dirty(y + bump) - P_dirty(y - bump)) / (2 * bump_bps)``

No ``float`` operations or conversions occur anywhere in this module.
"""

from __future__ import annotations

import datetime as dt
import decimal
from dataclasses import dataclass
from decimal import Decimal

from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.errors import InvalidPriceOrYield
from yubiprice.instruments import BondTermSheet, DiscountingMethod
from yubiprice.reference.engine import (
    build_pricing_terms,
    decimal_power,
    evaluate_dirty_price_and_derivative,
)


@dataclass(frozen=True)
class RiskMetrics:
    """Analytic fixed-income interest-rate risk summary in exact ``Decimal``."""

    bond_id: str
    settlement_date: dt.date
    yield_rate: Decimal
    discounting: DiscountingMethod
    dirty_price: Decimal
    clean_price: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal


def compute_risk(
    bond: BondTermSheet,
    settlement_date: dt.date,
    yield_rate: Decimal,
    *,
    discounting: DiscountingMethod | None = None,
    registry: ConventionRegistry | None = None,
) -> RiskMetrics:
    """Compute analytic Macaulay, modified duration, convexity, and DV01 in ``Decimal``."""
    if not isinstance(yield_rate, Decimal) or not yield_rate.is_finite():
        raise InvalidPriceOrYield(
            "yield_rate must be a finite Decimal in compute_risk (no float allowed)",
            context={"type": type(yield_rate).__name__, "value": repr(yield_rate)},
        )

    reg = registry if registry is not None else load_registry()
    terms = build_pricing_terms(
        bond,
        settlement_date,
        discounting=discounting,
        registry=reg,
    )
    ctx = reg.decimal_context()

    if not terms.remaining_cashflows:
        return RiskMetrics(
            bond_id=terms.bond_id,
            settlement_date=settlement_date,
            yield_rate=yield_rate,
            discounting=terms.discounting,
            dirty_price=Decimal(0),
            clean_price=Decimal(0),
            macaulay_duration=Decimal(0),
            modified_duration=Decimal(0),
            convexity=Decimal(0),
            dv01=Decimal(0),
        )

    freq_dec = Decimal(terms.frequency)
    inv_freq = Decimal(1) / freq_dec

    with decimal.localcontext(ctx):
        base = Decimal(1) + (yield_rate / freq_dec)
        if base <= 0:
            raise InvalidPriceOrYield(
                f"Yield {yield_rate} produces non-positive compounding base {base}",
                context={"yield_rate": str(yield_rate), "frequency": terms.frequency},
            )

        dirty = Decimal(0)
        mac_num = Decimal(0)
        conv_num = Decimal(0)

        for cf, exp_k, t_k in zip(
            terms.remaining_cashflows, terms.exponents, terms.times_years, strict=True
        ):
            pv_k = cf.total / decimal_power(base, exp_k, ctx)
            dirty = dirty + pv_k
            mac_num = mac_num + (t_k * pv_k)
            conv_num = conv_num + (t_k * (t_k + inv_freq) * pv_k)

        clean = dirty - terms.accrued_interest
        dirty = clean + terms.accrued_interest

        d_mac = mac_num / dirty
        d_mod = d_mac / base
        convexity = conv_num / (dirty * base * base)
        dv01 = -d_mod * dirty * Decimal("0.0001")

        return RiskMetrics(
            bond_id=terms.bond_id,
            settlement_date=settlement_date,
            yield_rate=yield_rate,
            discounting=terms.discounting,
            dirty_price=dirty,
            clean_price=clean,
            macaulay_duration=d_mac,
            modified_duration=d_mod,
            convexity=convexity,
            dv01=dv01,
        )


def bump_dv01(
    bond: BondTermSheet,
    settlement_date: dt.date,
    yield_rate: Decimal,
    *,
    bump_bps: Decimal = Decimal("1"),
    discounting: DiscountingMethod | None = None,
    registry: ConventionRegistry | None = None,
) -> Decimal:
    """Compute central-difference bump DV01 over ``+-bump_bps`` in ``Decimal``."""
    if not isinstance(yield_rate, Decimal) or not yield_rate.is_finite():
        raise InvalidPriceOrYield("yield_rate must be a finite Decimal")
    if not isinstance(bump_bps, Decimal) or not bump_bps.is_finite() or bump_bps <= 0:
        raise InvalidPriceOrYield("bump_bps must be a positive finite Decimal")

    reg = registry if registry is not None else load_registry()
    terms = build_pricing_terms(
        bond,
        settlement_date,
        discounting=discounting,
        registry=reg,
    )
    if not terms.remaining_cashflows:
        return Decimal(0)

    ctx = reg.decimal_context()
    with decimal.localcontext(ctx):
        dy = bump_bps * Decimal("0.0001")
        p_up, _ = evaluate_dirty_price_and_derivative(terms, yield_rate + dy, ctx)
        p_dn, _ = evaluate_dirty_price_and_derivative(terms, yield_rate - dy, ctx)
        return (p_up - p_dn) / (Decimal(2) * bump_bps)
