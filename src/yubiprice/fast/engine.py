"""Vectorized float64 NumPy batch pricing engine (Phase 4).

Evaluates padded cash-flow matrices with explicit boolean masks and a strict
left-to-right column accumulation order so that:
1. Padding columns (``mask == False``) are strictly zeroed and cannot alter any
   bond's IEEE-754 ``float64`` result (bit-identical across padding widths ``M``).
2. Repeated runs and shuffled row permutations produce bit-identical outputs per
   bond (no cross-row reduction or non-deterministic pairwise tree reordering).
3. Non-finite inputs or outputs (``NaN``, ``inf``) and domain violations
   (``1 + y/f <= 0``) raise typed ``YubiPriceError`` exceptions immediately.
"""

from __future__ import annotations

import calendar as stdcal
import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from yubiprice.calendar import BusinessCalendar
from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.daycount import day_count_days, icma_subintervals
from yubiprice.errors import (
    InvalidPriceOrYield,
    InvalidSchedule,
    NonConvergence,
    SettlementAfterMaturity,
    SettlementBeforeIssue,
)
from yubiprice.instruments import (
    BondTermSheet,
    DiscountingMethod,
    validate_amortization_against_schedule,
)
from yubiprice.schedule import generate_schedule

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
PriceType = Literal["clean", "dirty"]


@dataclass(frozen=True)
class FastTermData:
    """Precomputed float64 schedule/exponent data for a single bond + settlement."""

    cashflows: tuple[float, ...]
    exponents: tuple[float, ...]
    times_years: tuple[float, ...]
    accrued_interest: float
    frequency: float


@dataclass(frozen=True)
class BatchMatrixInputs:
    """Padded, explicitly masked float64 matrix representation for ``N`` bonds."""

    cashflows: FloatArray
    exponents: FloatArray
    times_years: FloatArray
    mask: BoolArray
    accrued_interest: FloatArray
    frequencies: FloatArray


@dataclass(frozen=True)
class FastBatchResult:
    """Vectorized price and risk outputs in IEEE-754 ``float64``."""

    dirty_price: FloatArray
    clean_price: FloatArray
    accrued_interest: FloatArray
    macaulay_duration: FloatArray
    modified_duration: FloatArray
    convexity: FloatArray
    dv01: FloatArray


def year_fraction_f64(
    start: dt.date,
    end: dt.date,
    convention: str,
    *,
    ref_start: dt.date | None = None,
    ref_end: dt.date | None = None,
    frequency: int | str | None = None,
    eom: bool | None = None,
    registry: ConventionRegistry | None = None,
) -> float:
    """Compute float64 day-count year fraction sharing integer calendar rules."""
    reg = registry if registry is not None else load_registry()
    spec = reg.require_day_count(convention)

    if end < start:
        raise InvalidSchedule(
            f"End date {end.isoformat()} precedes start date {start.isoformat()}",
            context={"start": start.isoformat(), "end": end.isoformat(), "convention": convention},
        )
    if end == start:
        return 0.0

    if convention in ("30/360 US", "30E/360", "ACT/360", "ACT/365F"):
        days = day_count_days(start, end, convention, registry=reg)
        denom = float(spec.year_basis or (365 if convention == "ACT/365F" else 360))
        return float(days) / denom

    if convention == "ACT/ACT ISDA":
        if start.year == end.year:
            denom = 366.0 if stdcal.isleap(start.year) else 365.0
            return float((end - start).days) / denom
        total = float((dt.date(start.year + 1, 1, 1) - start).days) / (
            366.0 if stdcal.isleap(start.year) else 365.0
        )
        total += float(end.year - start.year - 1)
        total += float((end - dt.date(end.year, 1, 1)).days) / (
            366.0 if stdcal.isleap(end.year) else 365.0
        )
        return total

    if convention == "ACT/ACT ICMA":
        freq_val = reg.resolve_frequency(
            frequency if frequency is not None else reg.defaults.frequency
        )
        use_eom = reg.defaults.end_of_month if eom is None else eom
        pairs = icma_subintervals(
            start,
            end,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=freq_val,
            eom=use_eom,
        )
        total = 0.0
        for sub_days, period_days in pairs:
            total += float(sub_days) / float(freq_val * period_days)
        return total

    raise InvalidSchedule(
        f"Day-count {convention!r} has no implemented formula",
        context={"convention": convention},
    )


def build_fast_terms(
    bond: BondTermSheet,
    settlement_date: dt.date,
    *,
    discounting: DiscountingMethod | None = None,
    registry: ConventionRegistry | None = None,
    calendar: BusinessCalendar | None = None,
) -> FastTermData:
    """Build float64 cash flows, accrued interest, and discount exponents for fast pricing."""
    reg = registry if registry is not None else load_registry()
    is_amort_at_maturity = (
        bond.bond_type == "amortizing" and settlement_date == bond.maturity_date
    )
    bond.validate_with_registry(
        reg,
        check_amortization=is_amort_at_maturity,
        calendar=calendar,
    )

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
    freq_f = float(freq)
    dc = bond.resolved_day_count(reg)
    eom = bond.resolved_eom(reg)
    bdc = bond.resolved_bdc(reg)
    cal_name = bond.resolved_calendar(reg)
    disc_method = bond.resolved_discounting(reg, override=discounting)
    face_f = float(bond.face_value)
    cpn_f = float(bond.coupon_rate)

    if settlement_date == bond.maturity_date:
        return FastTermData(
            cashflows=(),
            exponents=(),
            times_years=(),
            accrued_interest=0.0,
            frequency=freq_f,
        )

    if bond.bond_type == "zero_coupon":
        tau = year_fraction_f64(
            settlement_date,
            bond.maturity_date,
            dc,
            ref_end=bond.maturity_date,
            frequency=freq,
            eom=eom,
            registry=reg,
        )
        return FastTermData(
            cashflows=(face_f,),
            exponents=(freq_f * tau,),
            times_years=(tau,),
            accrued_interest=0.0,
            frequency=freq_f,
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
        calendar=calendar,
    )
    validate_amortization_against_schedule(bond, sched, reg)

    principal_by_date: dict[dt.date, float] = {}
    if bond.bond_type == "amortizing":
        assert bond.amortization_schedule is not None
        for p_item in bond.amortization_schedule:
            principal_by_date[p_item.date] = float(p_item.amount)
    else:
        principal_by_date[sched[-1].accrual_end] = face_f

    outstanding = face_f
    active_idx: int | None = None
    active_outstanding = face_f
    cfs_list: list[float] = []
    period_yfs: list[float] = []

    for idx, period in enumerate(sched):
        yf_p = year_fraction_f64(
            period.accrual_start,
            period.accrual_end,
            dc,
            ref_start=period.ref_start,
            ref_end=period.ref_end,
            frequency=freq,
            eom=eom,
            registry=reg,
        )
        principal = principal_by_date.get(period.accrual_end, 0.0)
        if active_idx is None and period.accrual_start <= settlement_date < period.accrual_end:
            active_idx = idx
            active_outstanding = outstanding
        if active_idx is not None:
            interest = outstanding * cpn_f * yf_p
            cfs_list.append(interest + principal)
            period_yfs.append(yf_p)
        outstanding -= principal

    assert active_idx is not None
    active_p = sched[active_idx]
    yf_pn = period_yfs[0]

    if settlement_date == active_p.accrual_start:
        yf_ps = 0.0
        yf_sn = yf_pn
        ai = 0.0
        w = 1.0
    else:
        yf_ps = year_fraction_f64(
            active_p.accrual_start,
            settlement_date,
            dc,
            ref_start=active_p.ref_start,
            ref_end=active_p.ref_end,
            frequency=freq,
            eom=eom,
            registry=reg,
        )
        yf_sn = year_fraction_f64(
            settlement_date,
            active_p.accrual_end,
            dc,
            ref_start=active_p.ref_start,
            ref_end=active_p.ref_end,
            frequency=freq,
            eom=eom,
            registry=reg,
        )
        ai = active_outstanding * cpn_f * yf_ps
        w = yf_sn / yf_pn

    exps_list: list[float] = []
    times_list: list[float] = []
    if disc_method == "street_periodic":
        for k_offset in range(len(cfs_list)):
            exp_k = w + float(k_offset)
            exps_list.append(exp_k)
            times_list.append(exp_k / freq_f)
    else:
        t_cur = yf_pn - yf_ps
        times_list.append(t_cur)
        exps_list.append(freq_f * t_cur)
        for yf_k in period_yfs[1:]:
            t_cur += yf_k
            times_list.append(t_cur)
            exps_list.append(freq_f * t_cur)

    return FastTermData(
        cashflows=tuple(cfs_list),
        exponents=tuple(exps_list),
        times_years=tuple(times_list),
        accrued_interest=ai,
        frequency=freq_f,
    )


def pack_batch_matrices(terms_list: Sequence[FastTermData]) -> BatchMatrixInputs:
    """Pack a sequence of ``FastTermData`` rows into padded, masked ``(N, M)`` matrices."""
    n = len(terms_list)
    if n == 0:
        empty_2d = np.zeros((0, 0), dtype=np.float64)
        empty_1d = np.zeros(0, dtype=np.float64)
        return BatchMatrixInputs(
            cashflows=empty_2d,
            exponents=empty_2d.copy(),
            times_years=empty_2d.copy(),
            mask=np.zeros((0, 0), dtype=np.bool_),
            accrued_interest=empty_1d,
            frequencies=empty_1d.copy(),
        )

    max_len = max(len(t.cashflows) for t in terms_list)
    cf_mat = np.zeros((n, max_len), dtype=np.float64)
    exp_mat = np.zeros((n, max_len), dtype=np.float64)
    t_mat = np.zeros((n, max_len), dtype=np.float64)
    mask_mat = np.zeros((n, max_len), dtype=np.bool_)
    ai_arr = np.empty(n, dtype=np.float64)
    freq_arr = np.empty(n, dtype=np.float64)

    for i, item in enumerate(terms_list):
        k = len(item.cashflows)
        if k > 0:
            cf_mat[i, :k] = item.cashflows
            exp_mat[i, :k] = item.exponents
            t_mat[i, :k] = item.times_years
            mask_mat[i, :k] = True
        ai_arr[i] = item.accrued_interest
        freq_arr[i] = item.frequency

    return BatchMatrixInputs(
        cashflows=cf_mat,
        exponents=exp_mat,
        times_years=t_mat,
        mask=mask_mat,
        accrued_interest=ai_arr,
        frequencies=freq_arr,
    )


def _validate_matrix_inputs(inputs: BatchMatrixInputs, scalars: FloatArray, name: str) -> None:
    if inputs.cashflows.ndim != 2:
        raise InvalidSchedule("cashflows matrix must be 2-dimensional")
    shape = inputs.cashflows.shape
    if (
        inputs.exponents.shape != shape
        or inputs.times_years.shape != shape
        or inputs.mask.shape != shape
    ):
        raise InvalidSchedule("exponents, times_years, and mask must match cashflows shape")
    n = shape[0]
    if (
        inputs.accrued_interest.shape != (n,)
        or inputs.frequencies.shape != (n,)
        or scalars.shape != (n,)
    ):
        raise InvalidPriceOrYield(f"1D array length mismatch for {name}")
    if n == 0:
        return

    if not (
        np.all(np.isfinite(scalars))
        and np.all(np.isfinite(inputs.accrued_interest))
        and np.all(np.isfinite(inputs.frequencies))
        and np.all(inputs.frequencies > 0.0)
    ):
        raise InvalidPriceOrYield("Non-finite or invalid scalar inputs in fast batch engine")

    # Only validate finite values inside active masked slots (padding can safely hold anything).
    if shape[1] > 0:
        m = inputs.mask
        if not (
            np.all(np.isfinite(inputs.cashflows[m]))
            and np.all(np.isfinite(inputs.exponents[m]))
            and np.all(np.isfinite(inputs.times_years[m]))
        ):
            raise InvalidSchedule("Non-finite cash-flow or exponent value inside active mask")


def _eval_pv_sum_fixed_order(
    cf_m: FloatArray,
    exp_m: FloatArray,
    mask: BoolArray,
    y: FloatArray,
    freq: FloatArray,
) -> FloatArray:
    """Evaluate dirty price via fixed left-to-right column summation."""
    n, m_cols = cf_m.shape
    if m_cols == 0:
        return np.zeros(n, dtype=np.float64)
    log_base = np.log1p(y / freq)
    df = np.exp(-exp_m * log_base[:, None])
    pv = np.where(mask, cf_m * df, 0.0)
    acc = np.zeros(n, dtype=np.float64)
    for k in range(m_cols):
        acc += pv[:, k]
    return acc


def price_fast_matrices(inputs: BatchMatrixInputs, yields: FloatArray) -> FastBatchResult:
    """Vectorized float64 pricing and risk computation over padded masked matrices."""
    y = np.asarray(yields, dtype=np.float64)
    _validate_matrix_inputs(inputs, y, "yields")

    n, m_cols = inputs.cashflows.shape
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return FastBatchResult(
            dirty_price=empty,
            clean_price=empty.copy(),
            accrued_interest=empty.copy(),
            macaulay_duration=empty.copy(),
            modified_duration=empty.copy(),
            convexity=empty.copy(),
            dv01=empty.copy(),
        )

    freq = inputs.frequencies
    y_over_f = y / freq
    base = 1.0 + y_over_f
    if not np.all(base > 0.0):
        raise InvalidPriceOrYield(
            "Yield violates compounding domain (1 + y/f > 0)",
            context={"min_base": float(np.min(base))},
        )

    if m_cols == 0:
        zeros = np.zeros(n, dtype=np.float64)
        return FastBatchResult(
            dirty_price=zeros,
            clean_price=zeros.copy(),
            accrued_interest=zeros.copy(),
            macaulay_duration=zeros.copy(),
            modified_duration=zeros.copy(),
            convexity=zeros.copy(),
            dv01=zeros.copy(),
        )

    mask = inputs.mask
    cf_m = np.where(mask, inputs.cashflows, 0.0)
    exp_m = np.where(mask, inputs.exponents, 0.0)
    t_m = np.where(mask, inputs.times_years, 0.0)

    log_base = np.log1p(y_over_f)
    df = np.exp(-exp_m * log_base[:, None])
    pv = np.where(mask, cf_m * df, 0.0)

    dirty = np.zeros(n, dtype=np.float64)
    mac_num = np.zeros(n, dtype=np.float64)
    conv_num = np.zeros(n, dtype=np.float64)
    inv_freq = 1.0 / freq

    # Strict fixed left-to-right column accumulation ensures bit-identical invariance
    # across both padding widths (M) and arbitrary row permutations.
    for k in range(m_cols):
        pv_k = pv[:, k]
        t_k = t_m[:, k]
        dirty += pv_k
        mac_num += t_k * pv_k
        conv_num += t_k * (t_k + inv_freq) * pv_k

    has_cf = np.any(mask, axis=1) & (dirty > 0.0)
    ai = np.where(has_cf, inputs.accrued_interest, 0.0)
    dirty = np.where(has_cf, dirty, 0.0)
    clean = np.where(has_cf, dirty - ai, 0.0)

    safe_dirty = np.where(has_cf, dirty, 1.0)
    mac_dur = np.where(has_cf, mac_num / safe_dirty, 0.0)
    mod_dur = np.where(has_cf, mac_dur / base, 0.0)
    convexity = np.where(has_cf, conv_num / (safe_dirty * base * base), 0.0)
    dv01 = np.where(has_cf, -mod_dur * dirty * 1e-4, 0.0)

    for arr in (dirty, clean, ai, mac_dur, mod_dur, convexity, dv01):
        if not np.all(np.isfinite(arr)):
            raise InvalidPriceOrYield("Non-finite value produced by fast pricing kernel")

    return FastBatchResult(
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=ai,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
    )


def solve_yield_fast_batch(
    inputs: BatchMatrixInputs,
    target_prices: FloatArray,
    *,
    price_type: PriceType = "clean",
    tol: float = 1e-12,
    max_iter: int = 100,
) -> FloatArray:
    """Vectorized safeguarded bracketed Newton-bisection yield solver in ``float64``."""
    targets = np.asarray(target_prices, dtype=np.float64)
    _validate_matrix_inputs(inputs, targets, "target_prices")
    if price_type not in ("clean", "dirty"):
        raise InvalidPriceOrYield(f"price_type must be 'clean' or 'dirty', got {price_type!r}")

    n, m_cols = inputs.cashflows.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if m_cols == 0 or not np.all(np.any(inputs.mask, axis=1)):
        raise NonConvergence("Cannot solve yield on rows with zero remaining cash flows")

    mask = inputs.mask
    cf_m = np.where(mask, inputs.cashflows, 0.0)
    exp_m = np.where(mask, inputs.exponents, 0.0)
    freq = inputs.frequencies

    # Reject zero-exponent degenerate bonds (e.g. 30/360 day-30 -> day-31 final period).
    if not np.all(np.any(exp_m > 0.0, axis=1)):
        raise NonConvergence(
            "Zero discount exponents under active day-count; yield is unidentifiable"
        )

    target_dirty = targets + inputs.accrued_interest if price_type == "clean" else targets.copy()
    if not np.all(target_dirty > 0.0):
        raise NonConvergence("Target dirty price must be strictly positive")

    # Bracket expansion inside (-f, 10000].
    lo = np.maximum(-0.5 * freq, -0.05)
    hi = np.full(n, 0.15, dtype=np.float64)

    for _ in range(70):
        f_lo = _eval_pv_sum_fixed_order(cf_m, exp_m, mask, lo, freq) - target_dirty
        need_lower = f_lo < 0.0
        if not np.any(need_lower):
            break
        lo = np.where(need_lower, 0.5 * (lo - freq), lo)

    f_lo = _eval_pv_sum_fixed_order(cf_m, exp_m, mask, lo, freq) - target_dirty
    if np.any(f_lo < 0.0):
        raise NonConvergence("Failed to bracket negative-yield upper price bound")

    for _ in range(35):
        f_hi = _eval_pv_sum_fixed_order(cf_m, exp_m, mask, hi, freq) - target_dirty
        need_higher = f_hi > 0.0
        if not np.any(need_higher):
            break
        hi = np.where(need_higher, np.minimum(hi * 2.0, 10000.0), hi)

    f_hi = _eval_pv_sum_fixed_order(cf_m, exp_m, mask, hi, freq) - target_dirty
    if np.any(f_hi > 0.0):
        raise NonConvergence("Target dirty price below minimum achievable price at y=10000")

    # Safeguarded Newton + bisection inside [lo, hi] using scale-invariant tolerances.
    # For high-face bonds (e.g. F=10,000, P~50,000), 1 ULP of float64 price is ~7e-12,
    # so price residual checks must scale with max(1.0, target_dirty).
    y = 0.5 * (lo + hi)
    price_scale = np.maximum(1.0, target_dirty)
    tight_y_tol = min(tol * 0.01, 1e-14)
    for _ in range(max_iter):
        y_over_f = y / freq
        base = 1.0 + y_over_f
        log_base = np.log1p(y_over_f)
        pv = np.where(mask, cf_m * np.exp(-exp_m * log_base[:, None]), 0.0)

        p_val = np.zeros(n, dtype=np.float64)
        dp_val = np.zeros(n, dtype=np.float64)
        for k in range(m_cols):
            pv_k = pv[:, k]
            p_val += pv_k
            dp_val -= exp_m[:, k] * pv_k
        dp_val = dp_val / (freq * base)

        f_val = p_val - target_dirty
        lo = np.where(f_val > 0.0, y, lo)
        hi = np.where(f_val < 0.0, y, hi)

        y_scale = np.maximum(1.0, np.abs(y))
        converged = (
            (np.abs(f_val) <= 1e-14 * price_scale)
            | ((hi - lo) <= tight_y_tol * y_scale)
        )
        if np.all(converged):
            break

        safe_dp = np.where(np.abs(dp_val) > 1e-30, dp_val, 1.0)
        y_newton = np.where(np.abs(dp_val) > 1e-30, y - f_val / safe_dp, 0.5 * (lo + hi))
        in_bracket = (y_newton > lo) & (y_newton < hi)
        y_next = np.where(in_bracket, y_newton, 0.5 * (lo + hi))
        step_done = converged | (np.abs(y_next - y) <= tight_y_tol * y_scale)
        y = np.where(step_done | (f_val == 0.0), y, y_next)

        if np.all(step_done | (f_val == 0.0)):
            break

    final_res = np.abs(_eval_pv_sum_fixed_order(cf_m, exp_m, mask, y, freq) - target_dirty)
    rel_res = final_res / price_scale
    rel_bracket = (hi - lo) / np.maximum(1.0, np.abs(y))
    if np.any((rel_res > max(tol * 1e3, 1e-9)) & (rel_bracket > max(tol, 1e-11))) or not np.all(
        np.isfinite(y)
    ):
        raise NonConvergence(
            "Batch yield solver exceeded max iterations without meeting tolerance",
            iterations=max_iter,
            residual=float(np.max(final_res)),
        )
    return y
