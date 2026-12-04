"""Deterministic cash-flow generation in exact Decimal arithmetic (Phase 2).

Generates scheduled coupon and principal cash flows:
    ``CF_k = Interest_k + Principal_k``
where for each coupon period ``k``:
    ``Interest_k = OutstandingPrincipal_{k-1} * c * YearFrac(p_k, n_k)``.
No ``float`` operations or conversions are used anywhere in this module.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal

from yubiprice.calendar import load_calendar
from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.daycount import year_fraction
from yubiprice.errors import InvalidSchedule
from yubiprice.instruments import BondTermSheet, validate_amortization_against_schedule
from yubiprice.schedule import generate_schedule


@dataclass(frozen=True)
class CashFlow:
    """Single deterministic bond cash-flow event in exact ``Decimal`` units."""

    period_index: int
    accrual_start: dt.date
    accrual_end: dt.date
    ref_start: dt.date
    ref_end: dt.date
    payment_date: dt.date
    outstanding_before: Decimal
    interest: Decimal
    principal: Decimal
    total: Decimal
    is_stub: bool


def generate_cashflows(
    bond: BondTermSheet,
    *,
    registry: ConventionRegistry | None = None,
) -> tuple[CashFlow, ...]:
    """Generate the full deterministic cash-flow schedule for ``bond``."""
    reg = registry if registry is not None else load_registry()
    bond.validate_with_registry(reg, check_amortization=False)
    ctx = reg.decimal_context()

    freq = bond.resolved_frequency(reg)
    dc = bond.resolved_day_count(reg)
    bdc = bond.resolved_bdc(reg)
    cal_name = bond.resolved_calendar(reg)
    eom = bond.resolved_eom(reg)

    if bond.bond_type == "zero_coupon":
        cal = load_calendar(cal_name, registry=reg)
        pay_date = cal.adjust(bond.maturity_date, bdc)
        return (
            CashFlow(
                period_index=1,
                accrual_start=bond.issue_date,
                accrual_end=bond.maturity_date,
                ref_start=bond.issue_date,
                ref_end=bond.maturity_date,
                payment_date=pay_date,
                outstanding_before=bond.face_value,
                interest=Decimal(0),
                principal=bond.face_value,
                total=bond.face_value,
                is_stub=False,
            ),
        )

    sched = generate_schedule(
        bond.issue_date,
        bond.maturity_date,
        frequency=freq,
        bdc=bdc,
        calendar_name=cal_name,
        eom=eom,
        first_coupon_date=bond.first_coupon_date,
        stub_type=bond.stub_type,
        registry=reg,
    )
    validate_amortization_against_schedule(bond, sched, reg)

    principal_by_date: dict[dt.date, Decimal] = {}
    if bond.bond_type == "amortizing":
        assert bond.amortization_schedule is not None
        for p_item in bond.amortization_schedule:
            principal_by_date[p_item.date] = p_item.amount
    else:
        principal_by_date[sched[-1].accrual_end] = bond.face_value

    outstanding = bond.face_value
    cashflows: list[CashFlow] = []
    total_principal = Decimal(0)

    for period in sched:
        yf = year_fraction(
            period.accrual_start,
            period.accrual_end,
            dc,
            ref_start=period.ref_start,
            ref_end=period.ref_end,
            frequency=freq,
            eom=eom,
            registry=reg,
        )
        interest = ctx.multiply(ctx.multiply(outstanding, bond.coupon_rate), yf)
        principal = principal_by_date.get(period.accrual_end, Decimal(0))
        total = ctx.add(interest, principal)
        cashflows.append(
            CashFlow(
                period_index=period.period_index,
                accrual_start=period.accrual_start,
                accrual_end=period.accrual_end,
                ref_start=period.ref_start,
                ref_end=period.ref_end,
                payment_date=period.payment_date,
                outstanding_before=outstanding,
                interest=interest,
                principal=principal,
                total=total,
                is_stub=period.is_stub,
            )
        )
        outstanding = ctx.subtract(outstanding, principal)
        total_principal = ctx.add(total_principal, principal)

    if total_principal != bond.face_value:
        raise InvalidSchedule(
            f"Total scheduled principal {total_principal} != face_value {bond.face_value}",
            context={"total_principal": str(total_principal), "face_value": str(bond.face_value)},
        )

    return tuple(cashflows)
