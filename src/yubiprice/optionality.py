"""Pure-Decimal embedded call/put schedule pricing and Yield-to-Worst solver (Phase 5-lite).

Conventions:
- Future exercise dates ``opt.date > settlement_date`` are evaluated independently by
  truncating scheduled cash flows at ``opt.date`` and redeeming at ``opt.price``
  (plus any short-stub period accrued interest from the immediately preceding coupon boundary
  to ``opt.date`` when an exercise date lies inside a coupon period). Past exercise dates
  ``<= settlement_date`` are skipped as expired.
- **Issuer call vs holder put convention:**
  - Call options belong to the **issuer**, who calls when yields drop below coupon/strike ->
    downside cap for bondholders.
  - Put options belong to the **bondholder**, who puts when yields rise above strike and never
    exercises a disadvantageous put when holding to maturity earns more.
  - Consequently:
      ``YTW = min(YTM, all future YTCs)``  (always satisfying ``YTW <= YTM``),
    while every future ``YTP`` is reported in ``put_yields`` and the holder-optimal
    floor/upside is reported in ``optimal_put_yield = max(YTM, all future YTPs)``.

No ``float`` literals, casts, or operations occur anywhere in this module.
"""

from __future__ import annotations

import datetime as dt
import decimal
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from yubiprice.cashflows import CashFlow, generate_cashflows
from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.daycount import accrued_interest, year_fraction
from yubiprice.errors import (
    InvalidPriceOrYield,
    InvalidSchedule,
    SettlementAfterMaturity,
    SettlementBeforeIssue,
)
from yubiprice.instruments import BondTermSheet, DiscountingMethod
from yubiprice.reference.engine import (
    PriceQuote,
    PricingTerms,
    _quantize_price,
    evaluate_dirty_price_and_derivative,
    price_bond,
)
from yubiprice.yield_solver import PriceType, yield_from_price, yield_from_pricing_terms

ExerciseType = Literal["call", "put", "maturity"]


@dataclass(frozen=True)
class ExerciseYieldOutcome:
    """Solved yield outcome for a single exercise horizon or final maturity."""

    exercise_date: dt.date
    exercise_type: ExerciseType
    redemption_price: Decimal
    yield_rate: Decimal
    iterations: int
    residual: Decimal


@dataclass(frozen=True)
class YieldToWorstResult:
    """Comprehensive YTC / YTP / YTM breakdown and binding Yield-to-Worst summary."""

    bond_id: str
    settlement_date: dt.date
    target_price: Decimal
    price_type: PriceType
    discounting: DiscountingMethod
    ytm: Decimal
    ytw: Decimal
    binding_date: dt.date
    binding_type: ExerciseType
    optimal_put_yield: Decimal
    best_for_holder_date: dt.date
    best_for_holder_type: ExerciseType
    call_yields: tuple[ExerciseYieldOutcome, ...]
    put_yields: tuple[ExerciseYieldOutcome, ...]
    all_outcomes: tuple[ExerciseYieldOutcome, ...]


def _build_exercise_pricing_terms(
    bond: BondTermSheet,
    settlement_date: dt.date,
    exercise_date: dt.date,
    redemption_price: Decimal,
    *,
    discounting: DiscountingMethod | None = None,
    registry: ConventionRegistry | None = None,
) -> PricingTerms:
    """Construct pure-Decimal ``PricingTerms`` truncated at ``exercise_date``."""
    reg = registry if registry is not None else load_registry()
    if settlement_date < bond.issue_date:
        raise SettlementBeforeIssue(
            f"Settlement {settlement_date.isoformat()} is before issue "
            f"{bond.issue_date.isoformat()}"
        )
    if settlement_date > bond.maturity_date:
        raise SettlementAfterMaturity(
            f"Settlement {settlement_date.isoformat()} is after maturity "
            f"{bond.maturity_date.isoformat()}"
        )
    if exercise_date <= settlement_date or exercise_date > bond.maturity_date:
        raise InvalidSchedule(
            f"Exercise date {exercise_date.isoformat()} must satisfy "
            f"settlement < exercise_date <= maturity_date",
            context={
                "settlement_date": settlement_date.isoformat(),
                "exercise_date": exercise_date.isoformat(),
                "maturity_date": bond.maturity_date.isoformat(),
            },
        )
    if (
        not isinstance(redemption_price, Decimal)
        or not redemption_price.is_finite()
        or redemption_price <= 0
    ):
        raise InvalidPriceOrYield(
            f"redemption_price must be a positive finite Decimal, got {redemption_price!r}"
        )

    freq = bond.resolved_frequency(reg)
    dc = bond.resolved_day_count(reg)
    eom = bond.resolved_eom(reg)
    disc_method = bond.resolved_discounting(reg, override=discounting)
    freq_dec = Decimal(freq)
    ctx = reg.decimal_context()

    with decimal.localcontext(ctx):
        if bond.bond_type == "zero_coupon":
            tau = year_fraction(
                settlement_date,
                exercise_date,
                dc,
                ref_end=exercise_date,
                frequency=freq,
                eom=eom,
                registry=reg,
            )
            term_cf = CashFlow(
                period_index=1,
                accrual_start=bond.issue_date,
                accrual_end=exercise_date,
                ref_start=bond.issue_date,
                ref_end=exercise_date,
                payment_date=exercise_date,
                outstanding_before=bond.face_value,
                interest=Decimal(0),
                principal=redemption_price,
                total=redemption_price,
                is_stub=False,
            )
            return PricingTerms(
                bond_id=bond.bond_id,
                settlement_date=settlement_date,
                frequency=freq,
                discounting=disc_method,
                accrued_interest=Decimal(0),
                first_period_fraction=None,
                exponents=(freq_dec * tau,),
                times_years=(tau,),
                remaining_cashflows=(term_cf,),
                registry=reg,
            )

        all_cfs = generate_cashflows(bond, registry=reg)
        active_idx: int | None = None
        for idx, cf in enumerate(all_cfs):
            if cf.accrual_start <= settlement_date < cf.accrual_end:
                active_idx = idx
                break
        assert active_idx is not None
        active = all_cfs[active_idx]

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

        trunc_cfs: list[CashFlow] = []
        mid_period_last = False
        orig_last_end = active.accrual_end
        for cf in all_cfs[active_idx:]:
            if cf.accrual_end < exercise_date:
                trunc_cfs.append(cf)
            elif cf.accrual_end == exercise_date:
                trunc_cfs.append(
                    CashFlow(
                        period_index=cf.period_index,
                        accrual_start=cf.accrual_start,
                        accrual_end=cf.accrual_end,
                        ref_start=cf.ref_start,
                        ref_end=cf.ref_end,
                        payment_date=cf.payment_date,
                        outstanding_before=cf.outstanding_before,
                        interest=cf.interest,
                        principal=redemption_price,
                        total=ctx.add(cf.interest, redemption_price),
                        is_stub=cf.is_stub,
                    )
                )
                break
            else:
                # Exercise falls inside this coupon period (accrual_start < T_e < accrual_end)
                stub_int = accrued_interest(
                    cf.outstanding_before,
                    bond.coupon_rate,
                    cf.accrual_start,
                    exercise_date,
                    dc,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    frequency=freq,
                    eom=eom,
                    registry=reg,
                )
                trunc_cfs.append(
                    CashFlow(
                        period_index=cf.period_index,
                        accrual_start=cf.accrual_start,
                        accrual_end=exercise_date,
                        ref_start=cf.ref_start,
                        ref_end=cf.ref_end,
                        payment_date=exercise_date,
                        outstanding_before=cf.outstanding_before,
                        interest=stub_int,
                        principal=redemption_price,
                        total=ctx.add(stub_int, redemption_price),
                        is_stub=True,
                    )
                )
                mid_period_last = True
                orig_last_end = cf.accrual_end
                break

        exponents: list[Decimal] = []
        times_years: list[Decimal] = []

        if disc_method == "street_periodic":
            for k_offset, tcf in enumerate(trunc_cfs):
                is_last_mid = mid_period_last and k_offset == len(trunc_cfs) - 1
                if is_last_mid:
                    if k_offset == 0:
                        yf_se = year_fraction(
                            settlement_date,
                            exercise_date,
                            dc,
                            ref_start=active.ref_start,
                            ref_end=active.ref_end,
                            frequency=freq,
                            eom=eom,
                            registry=reg,
                        )
                        exp_k = yf_se / yf_pn
                    else:
                        yf_pe = year_fraction(
                            tcf.accrual_start,
                            exercise_date,
                            dc,
                            ref_start=tcf.ref_start,
                            ref_end=tcf.ref_end,
                            frequency=freq,
                            eom=eom,
                            registry=reg,
                        )
                        yf_full = year_fraction(
                            tcf.accrual_start,
                            orig_last_end,
                            dc,
                            ref_start=tcf.ref_start,
                            ref_end=tcf.ref_end,
                            frequency=freq,
                            eom=eom,
                            registry=reg,
                        )
                        exp_k = (w + Decimal(k_offset - 1)) + (yf_pe / yf_full)
                else:
                    exp_k = w + Decimal(k_offset)
                exponents.append(exp_k)
                times_years.append(exp_k / freq_dec)
        else:
            if len(trunc_cfs) == 1 and mid_period_last:
                t_cur = year_fraction(
                    settlement_date,
                    exercise_date,
                    dc,
                    ref_start=active.ref_start,
                    ref_end=active.ref_end,
                    frequency=freq,
                    eom=eom,
                    registry=reg,
                )
                times_years.append(t_cur)
                exponents.append(freq_dec * t_cur)
            else:
                t_cur = yf_pn - yf_ps
                times_years.append(t_cur)
                exponents.append(freq_dec * t_cur)
                for tcf in trunc_cfs[1:]:
                    t_cur = t_cur + year_fraction(
                        tcf.accrual_start,
                        tcf.accrual_end,
                        dc,
                        ref_start=tcf.ref_start,
                        ref_end=tcf.ref_end,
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
            remaining_cashflows=tuple(trunc_cfs),
            registry=reg,
        )


def price_to_exercise_date(
    bond: BondTermSheet,
    settlement_date: dt.date,
    exercise_date: dt.date,
    redemption_price: Decimal,
    yield_rate: Decimal,
    *,
    discounting: DiscountingMethod | None = None,
    registry: ConventionRegistry | None = None,
) -> PriceQuote:
    """Price ``bond`` truncated to ``exercise_date`` with ``redemption_price`` at ``yield_rate``."""
    if not isinstance(yield_rate, Decimal) or not yield_rate.is_finite():
        raise InvalidPriceOrYield(
            "yield_rate must be a finite Decimal (no float allowed)",
            context={"type": type(yield_rate).__name__, "value": repr(yield_rate)},
        )
    if exercise_date == bond.maturity_date and redemption_price == bond.face_value:
        return price_bond(
            bond, settlement_date, yield_rate, discounting=discounting, registry=registry
        )
    reg = registry if registry is not None else load_registry()
    terms = _build_exercise_pricing_terms(
        bond,
        settlement_date,
        exercise_date,
        redemption_price,
        discounting=discounting,
        registry=reg,
    )
    ctx = reg.decimal_context()
    with decimal.localcontext(ctx):
        dirty, _ = evaluate_dirty_price_and_derivative(terms, yield_rate, ctx)
        clean = ctx.subtract(dirty, terms.accrued_interest)
        rounded = _quantize_price(clean, reg)
    return PriceQuote(
        bond_id=terms.bond_id,
        settlement_date=settlement_date,
        yield_rate=yield_rate,
        discounting=terms.discounting,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=terms.accrued_interest,
        first_period_fraction=terms.first_period_fraction,
        remaining_cashflows=terms.remaining_cashflows,
        rounded_clean_price=rounded,
    )


def yield_to_worst(
    bond: BondTermSheet,
    settlement_date: dt.date,
    target_price: Decimal,
    *,
    price_type: PriceType = "clean",
    discounting: DiscountingMethod | None = None,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 120,
    registry: ConventionRegistry | None = None,
) -> YieldToWorstResult:
    """Solve YTM and yields to every future call/put date, returning holder YTW."""
    if not isinstance(target_price, Decimal) or not target_price.is_finite():
        raise InvalidPriceOrYield(
            "target_price must be a finite Decimal in yield_to_worst (no float allowed)",
            context={"type": type(target_price).__name__, "value": repr(target_price)},
        )
    reg = registry if registry is not None else load_registry()
    ctx = reg.decimal_context()

    ytm_res = yield_from_price(
        bond,
        settlement_date,
        target_price,
        price_type=price_type,
        discounting=discounting,
        tol=tol,
        max_iter=max_iter,
        registry=reg,
    )
    mat_outcome = ExerciseYieldOutcome(
        exercise_date=bond.maturity_date,
        exercise_type="maturity",
        redemption_price=bond.face_value,
        yield_rate=ytm_res.yield_rate,
        iterations=ytm_res.iterations,
        residual=ytm_res.residual,
    )

    call_outcomes: list[ExerciseYieldOutcome] = []
    if bond.call_schedule:
        for item in bond.call_schedule:
            if item.date <= settlement_date:
                continue
            terms_c = _build_exercise_pricing_terms(
                bond,
                settlement_date,
                item.date,
                item.price,
                discounting=discounting,
                registry=reg,
            )
            res_c = yield_from_pricing_terms(
                terms_c,
                target_price,
                initial_guess=bond.coupon_rate,
                price_type=price_type,
                tol=tol,
                max_iter=max_iter,
                ctx=ctx,
            )
            call_outcomes.append(
                ExerciseYieldOutcome(
                    exercise_date=item.date,
                    exercise_type="call",
                    redemption_price=item.price,
                    yield_rate=res_c.yield_rate,
                    iterations=res_c.iterations,
                    residual=res_c.residual,
                )
            )

    put_outcomes: list[ExerciseYieldOutcome] = []
    if bond.put_schedule:
        for item in bond.put_schedule:
            if item.date <= settlement_date:
                continue
            terms_p = _build_exercise_pricing_terms(
                bond,
                settlement_date,
                item.date,
                item.price,
                discounting=discounting,
                registry=reg,
            )
            res_p = yield_from_pricing_terms(
                terms_p,
                target_price,
                initial_guess=bond.coupon_rate,
                price_type=price_type,
                tol=tol,
                max_iter=max_iter,
                ctx=ctx,
            )
            put_outcomes.append(
                ExerciseYieldOutcome(
                    exercise_date=item.date,
                    exercise_type="put",
                    redemption_price=item.price,
                    yield_rate=res_p.yield_rate,
                    iterations=res_p.iterations,
                    residual=res_p.residual,
                )
            )

    ytw_candidates = [mat_outcome, *call_outcomes]
    binding_worst = min(ytw_candidates, key=lambda o: (o.yield_rate, o.exercise_date))

    holder_put_candidates = [mat_outcome, *put_outcomes]
    binding_best = max(holder_put_candidates, key=lambda o: (o.yield_rate, o.exercise_date))

    all_outcomes = tuple(
        sorted(
            [mat_outcome, *call_outcomes, *put_outcomes],
            key=lambda o: (o.exercise_date, o.exercise_type),
        )
    )
    return YieldToWorstResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        target_price=target_price,
        price_type=price_type,
        discounting=ytm_res.discounting,
        ytm=ytm_res.yield_rate,
        ytw=binding_worst.yield_rate,
        binding_date=binding_worst.exercise_date,
        binding_type=binding_worst.exercise_type,
        optimal_put_yield=binding_best.yield_rate,
        best_for_holder_date=binding_best.exercise_date,
        best_for_holder_type=binding_best.exercise_type,
        call_yields=tuple(call_outcomes),
        put_yields=tuple(put_outcomes),
        all_outcomes=all_outcomes,
    )
