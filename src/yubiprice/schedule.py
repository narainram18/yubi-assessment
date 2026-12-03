"""Coupon and principal schedule generator (Phase 1).

Generates backward coupon schedules from maturity with end-of-month (EOM)
preservation, short/long first stubs, unadjusted accrual dates (by default),
and business-day-adjusted payment dates.
"""

from __future__ import annotations

import calendar as stdcal
import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from yubiprice.calendar import BusinessCalendar, load_calendar
from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.errors import (
    InvalidSchedule,
    InvalidTermSheet,
    SettlementAfterMaturity,
    SettlementBeforeIssue,
)

StubType = Literal["none", "short_first", "long_first"]


@dataclass(frozen=True)
class CouponPeriod:
    """Single coupon accrual and payment period."""

    period_index: int
    accrual_start: dt.date
    accrual_end: dt.date
    ref_start: dt.date
    ref_end: dt.date
    payment_date: dt.date
    is_stub: bool
    stub_type: StubType


def is_end_of_month(d: dt.date) -> bool:
    """Return True if ``d`` is the final calendar day of its month."""
    return d.day == stdcal.monthrange(d.year, d.month)[1]


def add_months(d: dt.date, months: int, *, eom: bool = False) -> dt.date:
    """Add ``months`` calendar months to ``d``, preserving EOM when ``eom=True``."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_idx = divmod(total_months, 12)
    month = month_idx + 1
    last_day = stdcal.monthrange(year, month)[1]
    if eom and is_end_of_month(d):
        return dt.date(year, month, last_day)
    return dt.date(year, month, min(d.day, last_day))


def _generate_unadjusted_dates(
    issue_date: dt.date,
    maturity_date: dt.date,
    *,
    step_months: int,
    eom: bool,
    first_coupon_date: dt.date | None,
    stub_type: Literal["short_first", "long_first"],
) -> tuple[list[dt.date], StubType, dt.date, dt.date]:
    """Generate unadjusted schedule boundary dates and first-period ICMA reference."""
    if first_coupon_date is not None:
        if first_coupon_date <= issue_date or first_coupon_date > maturity_date:
            raise InvalidTermSheet(
                "first_coupon_date must satisfy issue_date < first_coupon_date <= maturity_date",
                context={
                    "issue_date": issue_date.isoformat(),
                    "first_coupon_date": first_coupon_date.isoformat(),
                    "maturity_date": maturity_date.isoformat(),
                },
            )
        anchor = maturity_date
        anchor_eom = eom and is_end_of_month(anchor)
        tail: list[dt.date] = [maturity_date]
        k = 1
        while True:
            prev_d = add_months(anchor, -k * step_months, eom=anchor_eom)
            if prev_d <= first_coupon_date:
                break
            tail.append(prev_d)
            k += 1
        if first_coupon_date < tail[-1]:
            tail.append(first_coupon_date)
        tail.reverse()
        dates = [issue_date, *tail]

        first_eom = eom and is_end_of_month(first_coupon_date)
        notional_prev = add_months(first_coupon_date, -step_months, eom=first_eom)
        if issue_date == notional_prev:
            return dates, "none", issue_date, first_coupon_date
        if issue_date > notional_prev:
            return dates, "short_first", notional_prev, first_coupon_date
        # Long first stub: step back until grid encloses issue_date.
        grid_start = notional_prev
        step_k = 2
        while grid_start > issue_date:
            grid_start = add_months(first_coupon_date, -step_k * step_months, eom=first_eom)
            step_k += 1
        return dates, "long_first", grid_start, first_coupon_date

    # Automatic backward stepping from maturity_date.
    anchor_eom = eom and is_end_of_month(maturity_date)
    dates_rev: list[dt.date] = [maturity_date]
    k = 1
    while True:
        prev_d = add_months(maturity_date, -k * step_months, eom=anchor_eom)
        if prev_d <= issue_date:
            break
        dates_rev.append(prev_d)
        k += 1

    # Exact multiple of regular periods.
    if prev_d == issue_date:
        dates_rev.append(issue_date)
        dates = list(reversed(dates_rev))
        return dates, "none", dates[0], dates[1]

    # Single period shorter than one full regular period (short first/only stub).
    if len(dates_rev) == 1:
        return [issue_date, maturity_date], "short_first", prev_d, maturity_date

    if stub_type == "long_first":
        # Merge initial stub fragment with the following regular period.
        merged_first_end = dates_rev[-2]
        dates_rev = dates_rev[:-1]
        dates_rev.append(issue_date)
        dates = list(reversed(dates_rev))
        grid_start = add_months(maturity_date, -k * step_months, eom=anchor_eom)
        return dates, "long_first", grid_start, merged_first_end

    # Short first stub (default).
    dates_rev.append(issue_date)
    dates = list(reversed(dates_rev))
    return dates, "short_first", prev_d, dates[1]


def generate_schedule(
    issue_date: dt.date,
    maturity_date: dt.date,
    *,
    frequency: int | str | None = None,
    bdc: str | None = None,
    calendar_name: str | None = None,
    eom: bool | None = None,
    first_coupon_date: dt.date | None = None,
    stub_type: Literal["short_first", "long_first"] = "short_first",
    adjust_accrual_dates: bool = False,
    registry: ConventionRegistry | None = None,
    calendar: BusinessCalendar | None = None,
) -> tuple[CouponPeriod, ...]:
    """Generate coupon schedule backward from ``maturity_date`` to ``issue_date``."""
    if maturity_date <= issue_date:
        raise InvalidTermSheet(
            f"maturity_date {maturity_date.isoformat()} must exceed "
            f"issue_date {issue_date.isoformat()}",
            context={
                "issue_date": issue_date.isoformat(),
                "maturity_date": maturity_date.isoformat(),
            },
        )
    if stub_type not in ("short_first", "long_first"):
        raise InvalidTermSheet(
            f"Invalid stub_type: {stub_type!r}",
            context={"stub_type": stub_type},
        )

    reg = registry if registry is not None else load_registry()
    freq_val = reg.resolve_frequency(
        frequency if frequency is not None else reg.defaults.frequency
    )
    if 12 % freq_val != 0:
        raise InvalidSchedule(
            f"Coupon frequency {freq_val} does not divide 12 months",
            context={"frequency": freq_val},
        )
    step_months = 12 // freq_val
    bdc_val = reg.require_bdc(bdc if bdc is not None else reg.defaults.business_day_convention)
    use_eom = reg.defaults.end_of_month if eom is None else eom
    cal = calendar if calendar is not None else load_calendar(calendar_name, registry=reg)

    unadj_dates, detected_stub, first_ref_start, first_ref_end = _generate_unadjusted_dates(
        issue_date,
        maturity_date,
        step_months=step_months,
        eom=use_eom,
        first_coupon_date=first_coupon_date,
        stub_type=stub_type,
    )

    periods: list[CouponPeriod] = []
    prev_payment: dt.date | None = None
    for idx in range(len(unadj_dates) - 1):
        raw_start = unadj_dates[idx]
        raw_end = unadj_dates[idx + 1]
        acc_start = cal.adjust(raw_start, bdc_val) if adjust_accrual_dates else raw_start
        acc_end = cal.adjust(raw_end, bdc_val) if adjust_accrual_dates else raw_end
        pay_date = cal.adjust(raw_end, bdc_val)

        if acc_end <= acc_start:
            raise InvalidSchedule(
                "Adjusted accrual period is non-positive",
                context={
                    "period_index": idx + 1,
                    "accrual_start": acc_start.isoformat(),
                    "accrual_end": acc_end.isoformat(),
                },
            )
        if prev_payment is not None and pay_date <= prev_payment:
            raise InvalidSchedule(
                "Payment dates are not strictly increasing after business-day adjustment",
                context={
                    "period_index": idx + 1,
                    "prev_payment": prev_payment.isoformat(),
                    "payment_date": pay_date.isoformat(),
                },
            )
        prev_payment = pay_date

        is_stub_period = idx == 0 and detected_stub != "none"
        ref_s = first_ref_start if idx == 0 else raw_start
        ref_e = first_ref_end if idx == 0 else raw_end
        periods.append(
            CouponPeriod(
                period_index=idx + 1,
                accrual_start=acc_start,
                accrual_end=acc_end,
                ref_start=ref_s,
                ref_end=ref_e,
                payment_date=pay_date,
                is_stub=is_stub_period,
                stub_type=detected_stub if is_stub_period else "none",
            )
        )

    return tuple(periods)


def find_settlement_period(
    schedule: Sequence[CouponPeriod],
    settlement: dt.date,
) -> tuple[int, CouponPeriod]:
    """Locate the coupon period index and period containing ``settlement``."""
    if not schedule:
        raise InvalidSchedule("Cannot resolve settlement against an empty schedule")
    first_start = schedule[0].accrual_start
    last_end = schedule[-1].accrual_end
    if settlement < first_start:
        raise SettlementBeforeIssue(
            f"Settlement {settlement.isoformat()} precedes issue {first_start.isoformat()}",
            context={"settlement": settlement.isoformat(), "issue_date": first_start.isoformat()},
        )
    if settlement > last_end:
        raise SettlementAfterMaturity(
            f"Settlement {settlement.isoformat()} is after maturity {last_end.isoformat()}",
            context={"settlement": settlement.isoformat(), "maturity_date": last_end.isoformat()},
        )
    if settlement == last_end:
        return len(schedule) - 1, schedule[-1]

    for idx, period in enumerate(schedule):
        if period.accrual_start <= settlement < period.accrual_end:
            return idx, period

    raise InvalidSchedule(
        f"Settlement {settlement.isoformat()} did not match any schedule period",
        context={"settlement": settlement.isoformat()},
    )
