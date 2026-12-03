"""Authoritative Decimal reference bond pricing engine (Phase 2 & Phase 3).

Implements exact arbitrary-precision ``decimal.Decimal`` pricing under the
registry-configured context (default 50 significant digits, zero ``float``
anywhere in the execution path).

Two selectable discounting conventions (configured via ``config/conventions.yaml``,
``BondTermSheet.discounting``, or per-request ``discounting`` parameter):

1. ``street_periodic`` (default; matches Excel ``PRICE``):
   - First-period accrual fraction under the active day-count:
         ``w = YearFrac(s, n) / YearFrac(p, n)``  (with ``w = 1`` on coupon dates)
   - Discount exponents ``e_k = w + k - 1`` (for remaining cash flows ``k = 1..N``)
   - Time in years ``t_k = e_k / f``
   - ``P_dirty = sum_{k=1..N} CF_k / (1 + y / f)^e_k``

2. ``yearfrac_compounded`` (matches QuantLib ``FixedRateBond`` / ``CashFlows.npv``):
   - First period time ``t_1 = YearFrac(p, n) - YearFrac(p, s)``
   - Subsequent periods accumulate ``t_k = t_{k-1} + YearFrac(p_k, n_k)``
   - Discount exponents ``e_k = f * t_k``
   - ``P_dirty = sum_{k=1..N} CF_k / (1 + y / f)^e_k``

For zero-coupon bonds, both conventions evaluate closed-form:
    ``P_dirty = F / (1 + y / f)^(f * YearFrac(s, maturity))``

Accrued interest (general convention):
    ``AI = OutstandingPrincipal_p * c * YearFrac(p, s)``
Clean price:
    ``P_clean = P_dirty - AI``  (maintaining exact ``dirty = clean + AI`` in Decimal)

Fractional exponents ``base ** exp`` are computed using ``ctx.power(base, exp)``
(pure arbitrary-precision ``Decimal`` ``exp(exp * ln(base))`` at configured context
precision). Integer exponents use exact ``Decimal`` integer exponentiation.
"""

from __future__ import annotations

import datetime as dt
import decimal
from dataclasses import dataclass
from decimal import Decimal

from yubiprice.cashflows import CashFlow, generate_cashflows
from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.daycount import accrued_interest, year_fraction
from yubiprice.errors import (
    InvalidPriceOrYield,
    SettlementAfterMaturity,
    SettlementBeforeIssue,
)
from yubiprice.instruments import BondTermSheet
from yubiprice.instruments import DiscountingMethod as DiscountingMethod


@dataclass(frozen=True)
class PricingTerms:
    """Precomputed pure-Decimal schedule exponents and accrued interest at settlement."""

    bond_id: str
    settlement_date: dt.date
    frequency: int
    discounting: DiscountingMethod
    accrued_interest: Decimal
    first_period_fraction: Decimal | None
    exponents: tuple[Decimal, ...]
    times_years: tuple[Decimal, ...]
    remaining_cashflows: tuple[CashFlow, ...]
    registry: ConventionRegistry


@dataclass(frozen=True)
class PriceQuote:
    """Exact Decimal pricing breakdown for a bond at a given settlement and yield."""

    bond_id: str
    settlement_date: dt.date
    yield_rate: Decimal
    discounting: DiscountingMethod
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    first_period_fraction: Decimal | None
    remaining_cashflows: tuple[CashFlow, ...]
    rounded_clean_price: Decimal


def decimal_power(base: Decimal, exponent: Decimal, ctx: decimal.Context) -> Decimal:
    """Compute ``base ** exponent`` in pure ``Decimal`` arithmetic using ``ctx``.

    For exact integer exponents, uses integer exponentiation so no ``ln``/``exp``
    rounding occurs; for fractional exponents, uses ``ctx.power(base, exponent)``
    (pure arbitrary-precision ``Decimal``).
    """
    if exponent == 0:
        return Decimal(1)
    if base <= 0:
        raise InvalidPriceOrYield(
            f"Compounding factor (1 + y/f) must be strictly positive, got {base}",
            context={"base": str(base)},
        )
    integral = exponent.to_integral_value(context=ctx)
    if exponent == integral:
        return ctx.power(base, integral)
    return ctx.power(base, exponent)


def _quantize_price(value: Decimal, reg: ConventionRegistry) -> Decimal:
    """Round price to configured ``rounding.price_decimals`` and rounding mode."""
    quantum = Decimal(1).scaleb(-reg.defaults.rounding.price_decimals)
    return value.quantize(quantum, rounding=reg.defaults.rounding.decimal_mode)


def build_pricing_terms(
    bond: BondTermSheet,
    settlement_date: dt.date,
    *,
    discounting: DiscountingMethod | None = None,
    registry: ConventionRegistry | None = None,
) -> PricingTerms:
    """Build pure-Decimal cash flows, accrued interest, and discount exponents."""
    reg = registry if registry is not None else load_registry()
    bond.validate_with_registry(reg)
    ctx = reg.decimal_context()

    if settlement_date < bond.issue_date:
        raise SettlementBeforeIssue(
            f"Settlement {settlement_date.isoformat()} precedes issue "
            f"{bond.issue_date.isoformat()}",
            context={
                "settlement_date": settlement_date.isoformat(),
                "issue_date": bond.issue_date.isoformat(),
            },
        )
    if settlement_date > bond.maturity_date:
        raise SettlementAfterMaturity(
            f"Settlement {settlement_date.isoformat()} is after maturity "
            f"{bond.maturity_date.isoformat()}",
            context={
                "settlement_date": settlement_date.isoformat(),
                "maturity_date": bond.maturity_date.isoformat(),
            },
        )

    freq = bond.resolved_frequency(reg)
    dc = bond.resolved_day_count(reg)
    eom = bond.resolved_eom(reg)
    disc_method = bond.resolved_discounting(reg, override=discounting)
    freq_dec = Decimal(freq)

    with decimal.localcontext(ctx):
        if settlement_date == bond.maturity_date:
            return PricingTerms(
                bond_id=bond.bond_id,
                settlement_date=settlement_date,
                frequency=freq,
                discounting=disc_method,
                accrued_interest=Decimal(0),
                first_period_fraction=None,
                exponents=(),
                times_years=(),
                remaining_cashflows=(),
                registry=reg,
            )

        all_cfs = generate_cashflows(bond, registry=reg)

        if bond.bond_type == "zero_coupon":
            tau = year_fraction(
                settlement_date,
                bond.maturity_date,
                dc,
                ref_end=bond.maturity_date,
                frequency=freq,
                eom=eom,
                registry=reg,
            )
            exponent = freq_dec * tau
            return PricingTerms(
                bond_id=bond.bond_id,
                settlement_date=settlement_date,
                frequency=freq,
                discounting=disc_method,
                accrued_interest=Decimal(0),
                first_period_fraction=None,
                exponents=(exponent,),
                times_years=(tau,),
                remaining_cashflows=all_cfs,
                registry=reg,
            )

        active_idx: int | None = None
        for idx, cf in enumerate(all_cfs):
            if cf.accrual_start <= settlement_date < cf.accrual_end:
                active_idx = idx
                break
        assert active_idx is not None
        active = all_cfs[active_idx]
        rem_cfs = all_cfs[active_idx:]

        yf_pn = year_fraction(
            active.accrual_start,
            active.accrual_end,
            dc,
            ref_start=active.ref_start,
            ref_end=active.ref_end,
            frequency=freq,
            eom=eom,
            registry=reg,
        )
        if settlement_date == active.accrual_start:
            yf_ps = Decimal(0)
            yf_sn = yf_pn
            ai = Decimal(0)
            w = Decimal(1)
        else:
            yf_ps = year_fraction(
                active.accrual_start,
                settlement_date,
                dc,
                ref_start=active.ref_start,
                ref_end=active.ref_end,
                frequency=freq,
                eom=eom,
                registry=reg,
            )
            yf_sn = year_fraction(
                settlement_date,
                active.accrual_end,
                dc,
                ref_start=active.ref_start,
                ref_end=active.ref_end,
                frequency=freq,
                eom=eom,
                registry=reg,
            )
            ai = accrued_interest(
                active.outstanding_before,
                bond.coupon_rate,
                active.accrual_start,
                settlement_date,
                dc,
                ref_start=active.ref_start,
                ref_end=active.ref_end,
                frequency=freq,
                eom=eom,
                registry=reg,
            )
            w = yf_sn / yf_pn

        exponents: list[Decimal] = []
        times_years: list[Decimal] = []

        if disc_method == "street_periodic":
            for k_offset in range(len(rem_cfs)):
                exp_k = w + Decimal(k_offset)
                exponents.append(exp_k)
                times_years.append(exp_k / freq_dec)
        else:
            # yearfrac_compounded: QuantLib CashFlows.npv cumulative day-count compounding.
            t_cur = yf_pn - yf_ps
            times_years.append(t_cur)
            exponents.append(freq_dec * t_cur)
            for cf in rem_cfs[1:]:
                t_cur = t_cur + year_fraction(
                    cf.accrual_start,
                    cf.accrual_end,
                    dc,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    frequency=freq,
                    eom=eom,
                    registry=reg,
                )
                times_years.append(t_cur)
                exponents.append(freq_dec * t_cur)

        return PricingTerms(
            bond_id=bond.bond_id,
            settlement_date=settlement_date,
            frequency=freq,
            discounting=disc_method,
            accrued_interest=ai,
            first_period_fraction=w,
            exponents=tuple(exponents),
            times_years=tuple(times_years),
            remaining_cashflows=rem_cfs,
            registry=reg,
        )


def evaluate_dirty_price_and_derivative(
    terms: PricingTerms,
    yield_rate: Decimal,
    ctx: decimal.Context,
) -> tuple[Decimal, Decimal]:
    """Evaluate ``(P_dirty(y), dP_dirty/dy)`` for precomputed ``terms`` in ``Decimal``."""
    if not isinstance(yield_rate, Decimal) or not yield_rate.is_finite():
        raise InvalidPriceOrYield(
            f"yield_rate must be a finite Decimal, got {yield_rate!r}",
            context={"yield_rate": repr(yield_rate)},
        )
    if not terms.remaining_cashflows:
        return Decimal(0), Decimal(0)

    freq_dec = Decimal(terms.frequency)
    with decimal.localcontext(ctx):
        base = Decimal(1) + (yield_rate / freq_dec)
        if base <= 0:
            raise InvalidPriceOrYield(
                f"Yield {yield_rate} produces non-positive compounding base {base}",
                context={"yield_rate": str(yield_rate), "frequency": terms.frequency},
            )
        dirty = Decimal(0)
        d_dirty_dy = Decimal(0)
        for cf, exp_k in zip(terms.remaining_cashflows, terms.exponents, strict=True):
            df_k = Decimal(1) / decimal_power(base, exp_k, ctx)
            pv_k = cf.total * df_k
            dirty = dirty + pv_k
            d_dirty_dy = d_dirty_dy - (exp_k * pv_k) / (freq_dec * base)
        return dirty, d_dirty_dy


def price_bond(
    bond: BondTermSheet,
    settlement_date: dt.date,
    yield_rate: Decimal,
    *,
    discounting: DiscountingMethod | None = None,
    registry: ConventionRegistry | None = None,
) -> PriceQuote:
    """Price ``bond`` at ``settlement_date`` and periodic ``yield_rate`` in ``Decimal``."""
    if not isinstance(yield_rate, Decimal) or not yield_rate.is_finite():
        raise InvalidPriceOrYield(
            "yield_rate must be a finite Decimal in the reference engine (no float allowed)",
            context={"type": type(yield_rate).__name__, "value": repr(yield_rate)},
        )

    terms = build_pricing_terms(
        bond,
        settlement_date,
        discounting=discounting,
        registry=registry,
    )
    reg = terms.registry
    ctx = reg.decimal_context()

    with decimal.localcontext(ctx):
        dirty, _ = evaluate_dirty_price_and_derivative(terms, yield_rate, ctx)
        ai = terms.accrued_interest
        clean = dirty - ai
        # Ensure exact I5 identity dirty == clean + AI under finite precision ctx.
        dirty = clean + ai

        return PriceQuote(
            bond_id=terms.bond_id,
            settlement_date=settlement_date,
            yield_rate=yield_rate,
            discounting=terms.discounting,
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=ai,
            first_period_fraction=terms.first_period_fraction,
            remaining_cashflows=terms.remaining_cashflows,
            rounded_clean_price=_quantize_price(clean, reg),
        )
