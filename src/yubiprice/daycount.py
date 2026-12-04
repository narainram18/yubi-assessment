"""Day-count fraction calculations and accrued interest (Phase 1).

Supports registry-driven conventions:
- ``30/360 US``: ISDA/NASD US 30/360 with February EOM rule
- ``30E/360``: European 30E/360 (Eurobond basis)
- ``ACT/360``: Actual/360
- ``ACT/365F``: Actual/365 Fixed
- ``ACT/ACT ISDA``: Calendar-year split (365 non-leap, 366 leap)
- ``ACT/ACT ICMA``: Frequency-aware coupon-period basis (with notional grid for stubs)

Accrued interest uses exact ``Decimal`` arithmetic:
    ``AI = F * c * YearFrac(p, s)``
"""

from __future__ import annotations

import calendar as stdcal
import datetime as dt
import decimal
from decimal import Decimal

from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.errors import InvalidPriceOrYield, InvalidSchedule


def _is_last_day_of_february(d: dt.date) -> bool:
    return d.month == 2 and d.day == stdcal.monthrange(d.year, 2)[1]


def _is_end_of_month(d: dt.date) -> bool:
    return d.day == stdcal.monthrange(d.year, d.month)[1]


def _shift_months(d: dt.date, months: int, *, eom: bool) -> dt.date:
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_idx = divmod(total_months, 12)
    month = month_idx + 1
    last_day = stdcal.monthrange(year, month)[1]
    if eom and _is_end_of_month(d):
        return dt.date(year, month, last_day)
    return dt.date(year, month, min(d.day, last_day))


def _days_30_360_us(start: dt.date, end: dt.date) -> int:
    """Compute US 30/360 (ISDA/NASD) numerator days matching QuantLib Thirty360.USA."""
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if _is_last_day_of_february(end) and _is_last_day_of_february(start):
        d2 = 30
    if _is_last_day_of_february(start):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _days_30e_360(start: dt.date, end: dt.date) -> int:
    """Compute European 30E/360 numerator days matching QuantLib Thirty360.European."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def day_count_days(
    start: dt.date,
    end: dt.date,
    convention: str,
    *,
    registry: ConventionRegistry | None = None,
) -> int:
    """Return numerator day count between ``start`` and ``end`` under ``convention``."""
    reg = registry if registry is not None else load_registry()
    reg.require_day_count(convention)
    if end < start:
        raise InvalidSchedule(
            f"End date {end.isoformat()} precedes start date {start.isoformat()}",
            context={"start": start.isoformat(), "end": end.isoformat(), "convention": convention},
        )
    if convention == "30/360 US":
        return _days_30_360_us(start, end)
    if convention == "30E/360":
        return _days_30e_360(start, end)
    return (end - start).days


def _year_frac_act_act_isda(start: dt.date, end: dt.date, ctx: decimal.Context) -> Decimal:
    """ACT/ACT ISDA: sum ``days_in_year / (366 if leap else 365)`` across overlapped years."""
    if start.year == end.year:
        denom = Decimal(366 if stdcal.isleap(start.year) else 365)
        return ctx.divide(Decimal((end - start).days), denom)

    total = Decimal(0)
    year_end = dt.date(start.year + 1, 1, 1)
    first_days = Decimal((year_end - start).days)
    first_denom = Decimal(366 if stdcal.isleap(start.year) else 365)
    total = ctx.add(total, ctx.divide(first_days, first_denom))

    for _year in range(start.year + 1, end.year):
        total = ctx.add(total, Decimal(1))

    year_start = dt.date(end.year, 1, 1)
    last_days = Decimal((end - year_start).days)
    last_denom = Decimal(366 if stdcal.isleap(end.year) else 365)
    total = ctx.add(total, ctx.divide(last_days, last_denom))
    return total


def icma_subintervals(
    start: dt.date,
    end: dt.date,
    *,
    ref_start: dt.date | None,
    ref_end: dt.date | None,
    frequency: int,
    eom: bool,
) -> list[tuple[int, int]]:
    """Return ``(sub_days, period_days)`` integer pairs for ACT/ACT ICMA."""
    if 12 % frequency != 0:
        raise InvalidSchedule(
            f"ICMA requires frequency dividing 12 months cleanly; got {frequency}",
            context={"frequency": frequency},
        )
    step_months = 12 // frequency

    # Direct single-period path when explicit single-period reference bounds enclose [start, end].
    if (
        ref_start is not None
        and ref_end is not None
        and ref_start <= start
        and end <= ref_end
    ):
        one_period_forward = _shift_months(ref_start, step_months, eom=True)
        # Allow +/- 5 days around one notional step for unadjusted/adjusted reference spans,
        # while multi-period long stubs (e.g. 9m/12m for semi-annual) fall through to grid split.
        if one_period_forward >= ref_end - dt.timedelta(days=5):
            ref_days = (ref_end - ref_start).days
            if ref_days <= 0:
                raise InvalidSchedule(
                    "Invalid zero-length reference period for ACT/ACT ICMA",
                    context={"ref_start": ref_start.isoformat(), "ref_end": ref_end.isoformat()},
                )
            return [((end - start).days, ref_days)]

    # Multi-period or long-stub notional grid anchored at ref_end (or forward from ref_start/start).
    anchor = ref_end if ref_end is not None else end
    anchor_eom = eom and _is_end_of_month(anchor)

    if ref_end is not None:
        grid: list[dt.date] = [anchor]
        k = 1
        while grid[0] > start:
            grid.insert(0, _shift_months(anchor, -k * step_months, eom=anchor_eom))
            k += 1
        k_fwd = 1
        while grid[-1] < end:
            grid.append(_shift_months(anchor, k_fwd * step_months, eom=anchor_eom))
            k_fwd += 1
    else:
        base = ref_start if ref_start is not None else start
        base_eom = eom and _is_end_of_month(base)
        grid = [base]
        k = 1
        while grid[-1] < end:
            grid.append(_shift_months(base, k * step_months, eom=base_eom))
            k += 1

    pairs: list[tuple[int, int]] = []
    for idx in range(len(grid) - 1):
        p_start = grid[idx]
        p_end = grid[idx + 1]
        sub_start = max(start, p_start)
        sub_end = min(end, p_end)
        if sub_end > sub_start:
            pairs.append(((sub_end - sub_start).days, (p_end - p_start).days))
    return pairs


def _year_frac_act_act_icma(
    start: dt.date,
    end: dt.date,
    *,
    ref_start: dt.date | None,
    ref_end: dt.date | None,
    frequency: int,
    eom: bool,
    ctx: decimal.Context,
) -> Decimal:
    """ACT/ACT ICMA (Rule 251) with notional regular sub-period splitting for stubs."""
    pairs = icma_subintervals(
        start,
        end,
        ref_start=ref_start,
        ref_end=ref_end,
        frequency=frequency,
        eom=eom,
    )
    total = Decimal(0)
    freq_dec = Decimal(frequency)
    for sub_days, period_days in pairs:
        part = ctx.divide(Decimal(sub_days), ctx.multiply(freq_dec, Decimal(period_days)))
        total = ctx.add(total, part)
    return total


def year_fraction(
    start: dt.date,
    end: dt.date,
    convention: str,
    *,
    ref_start: dt.date | None = None,
    ref_end: dt.date | None = None,
    frequency: int | str | None = None,
    eom: bool | None = None,
    registry: ConventionRegistry | None = None,
) -> Decimal:
    """Compute exact ``Decimal`` year fraction from ``start`` to ``end``.

    Formula depends on ``convention`` loaded from ``config/conventions.yaml``.
    """
    reg = registry if registry is not None else load_registry()
    spec = reg.require_day_count(convention)
    ctx = reg.decimal_context()

    if end < start:
        raise InvalidSchedule(
            f"End date {end.isoformat()} precedes start date {start.isoformat()}",
            context={"start": start.isoformat(), "end": end.isoformat(), "convention": convention},
        )
    if end == start:
        return Decimal(0)

    if convention == "30/360 US":
        return ctx.divide(Decimal(_days_30_360_us(start, end)), Decimal(spec.year_basis or 360))
    if convention == "30E/360":
        return ctx.divide(Decimal(_days_30e_360(start, end)), Decimal(spec.year_basis or 360))
    if convention == "ACT/360":
        return ctx.divide(Decimal((end - start).days), Decimal(spec.year_basis or 360))
    if convention == "ACT/365F":
        return ctx.divide(Decimal((end - start).days), Decimal(spec.year_basis or 365))
    if convention == "ACT/ACT ISDA":
        return _year_frac_act_act_isda(start, end, ctx)
    if convention == "ACT/ACT ICMA":
        freq_val = reg.resolve_frequency(
            frequency if frequency is not None else reg.defaults.frequency
        )
        use_eom = reg.defaults.end_of_month if eom is None else eom
        return _year_frac_act_act_icma(
            start,
            end,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=freq_val,
            eom=use_eom,
            ctx=ctx,
        )

    raise InvalidSchedule(
        f"Day-count {convention!r} has no implemented formula",
        context={"convention": convention},
    )


def accrued_interest(
    face_value: Decimal,
    coupon_rate: Decimal,
    prev_coupon: dt.date,
    settlement: dt.date,
    convention: str,
    *,
    ref_start: dt.date | None = None,
    ref_end: dt.date | None = None,
    frequency: int | str | None = None,
    eom: bool | None = None,
    registry: ConventionRegistry | None = None,
) -> Decimal:
    """Compute accrued interest ``AI = F * c * YearFrac(p, s)`` in exact ``Decimal`` math."""
    if not isinstance(face_value, Decimal) or not isinstance(coupon_rate, Decimal):
        raise InvalidPriceOrYield(
            "face_value and coupon_rate must be Decimal in the reference day-count path"
        )
    if not face_value.is_finite() or not coupon_rate.is_finite():
        raise InvalidPriceOrYield("Non-finite face_value or coupon_rate")
    if face_value <= 0:
        raise InvalidPriceOrYield("face_value must be positive")
    if coupon_rate < 0:
        raise InvalidPriceOrYield("coupon_rate cannot be negative")

    reg = registry if registry is not None else load_registry()
    ctx = reg.decimal_context()
    yf = year_fraction(
        prev_coupon,
        settlement,
        convention,
        ref_start=ref_start,
        ref_end=ref_end,
        frequency=frequency,
        eom=eom,
        registry=reg,
    )
    return ctx.multiply(ctx.multiply(face_value, coupon_rate), yf)
