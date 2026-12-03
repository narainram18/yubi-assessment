"""Authoritative Decimal reference bond pricing engine (Phase 2).

Implements exact arbitrary-precision ``decimal.Decimal`` pricing under the
registry-configured context (default 50 significant digits, zero ``float``
anywhere in the execution path):

1. First-period accrual fraction under the active day-count:
       ``w = YearFrac(s, n) / YearFrac(p, n)``  (with ``w = 1`` on coupon dates)
2. Dirty price (periodic compounding ``f`` times per year):
       ``P_dirty = sum_{k=1..N} CF_k / (1 + y / f)^(w + k - 1)``
   For zero-coupon bonds (closed-form under the active day-count):
       ``P_dirty = F / (1 + y / f)^(f * YearFrac(s, maturity))``
3. Accrued interest (from previous coupon date ``p`` to settlement ``s``):
       ``AI = OutstandingPrincipal_{p} * c * YearFrac(p, s)``
4. Clean price:
       ``P_clean = P_dirty - AI``  (exact ``dirty = clean + AI`` in Decimal)

Fractional exponents ``base ** exp`` are evaluated using ``ctx.power(base, exp)``
(pure Decimal ``exp(exp * ln(base))`` at configured context precision). Integer
exponents use exact ``Decimal`` integer power.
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


@dataclass(frozen=True)
class PriceQuote:
    """Exact Decimal pricing breakdown for a bond at a given settlement and yield."""

    bond_id: str
    settlement_date: dt.date
    yield_rate: Decimal
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    first_period_fraction: Decimal | None
    remaining_cashflows: tuple[CashFlow, ...]
    rounded_clean_price: Decimal


def _decimal_power(base: Decimal, exponent: Decimal, ctx: decimal.Context) -> Decimal:
    """Compute ``base ** exponent`` in pure ``Decimal`` arithmetic using ``ctx``.

    For exact integer exponents, uses ``ctx.power(base, Decimal(int_exp))`` so
    no transcendental ``ln``/``exp`` rounding occurs; for fractional exponents,
    uses ``ctx.power(base, exponent)`` (pure arbitrary-precision ``Decimal``).
    """
    if exponent == 0:
        return Decimal(1)
    if base <= 0:
        raise InvalidPriceOrYield(
            f"Compounding factor (1 + y/f) must be strictly positive, got {base}",
            context={"base": str(base)},
        )
    if exponent == exponent.to_integral_value(context=ctx):
        return ctx.power(base, exponent.to_integral_value(context=ctx))
    return ctx.power(base, exponent)


def _quantize_price(value: Decimal, reg: ConventionRegistry) -> Decimal:
    """Round price to configured ``rounding.price_decimals`` and rounding mode."""
    quantum = Decimal(1).scaleb(-reg.defaults.rounding.price_decimals)
    return value.quantize(quantum, rounding=reg.defaults.rounding.decimal_mode)


def price_bond(
    bond: BondTermSheet,
    settlement_date: dt.date,
    yield_rate: Decimal,
    *,
    registry: ConventionRegistry | None = None,
) -> PriceQuote:
    """Price ``bond`` at ``settlement_date`` and periodic ``yield_rate`` in ``Decimal``."""
    if not isinstance(yield_rate, Decimal):
        raise InvalidPriceOrYield(
            "yield_rate must be a Decimal in the reference engine (no float allowed)",
            context={"type": type(yield_rate).__name__},
        )
    if not yield_rate.is_finite():
        raise InvalidPriceOrYield(
            f"Non-finite yield_rate: {yield_rate!r}",
            context={"yield_rate": repr(yield_rate)},
        )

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
    freq_dec = Decimal(freq)

    with decimal.localcontext(ctx):
        base = Decimal(1) + (yield_rate / freq_dec)
        if base <= 0:
            raise InvalidPriceOrYield(
                f"Yield {yield_rate} produces non-positive periodic compounding factor {base}",
                context={"yield_rate": str(yield_rate), "frequency": freq},
            )

        # On exact maturity date, all scheduled cash flows have matured (ex-redemption PV = 0).
        if settlement_date == bond.maturity_date:
            return PriceQuote(
                bond_id=bond.bond_id,
                settlement_date=settlement_date,
                yield_rate=yield_rate,
                dirty_price=Decimal(0),
                clean_price=Decimal(0),
                accrued_interest=Decimal(0),
                first_period_fraction=None,
                remaining_cashflows=(),
                rounded_clean_price=_quantize_price(Decimal(0), reg),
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
            df = Decimal(1) / _decimal_power(base, exponent, ctx)
            dirty = bond.face_value * df
            ai = Decimal(0)
            clean = dirty
            return PriceQuote(
                bond_id=bond.bond_id,
                settlement_date=settlement_date,
                yield_rate=yield_rate,
                dirty_price=dirty,
                clean_price=clean,
                accrued_interest=ai,
                first_period_fraction=None,
                remaining_cashflows=all_cfs,
                rounded_clean_price=_quantize_price(clean, reg),
            )

        active_idx: int | None = None
        for idx, cf in enumerate(all_cfs):
            if cf.accrual_start <= settlement_date < cf.accrual_end:
                active_idx = idx
                break
        assert active_idx is not None
        active = all_cfs[active_idx]
        rem_cfs = all_cfs[active_idx:]

        if settlement_date == active.accrual_start:
            w = Decimal(1)
            ai = Decimal(0)
        else:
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
            w = yf_sn / yf_pn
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

        dirty = Decimal(0)
        for k_offset, cf in enumerate(rem_cfs):
            exponent = w + Decimal(k_offset)
            pv = cf.total / _decimal_power(base, exponent, ctx)
            dirty = dirty + pv

        clean = dirty - ai
        # Ensure exact I5 identity dirty == clean + AI under finite precision ctx.
        dirty = clean + ai

        return PriceQuote(
            bond_id=bond.bond_id,
            settlement_date=settlement_date,
            yield_rate=yield_rate,
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=ai,
            first_period_fraction=w,
            remaining_cashflows=rem_cfs,
            rounded_clean_price=_quantize_price(clean, reg),
        )
