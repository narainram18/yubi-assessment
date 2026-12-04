"""Pure-Decimal yield-to-maturity solver (Phase 3).

Solves ``P_dirty(y) - target_dirty = 0`` using:
1. Domain-safe bracket expansion over ``y > -f`` (maintaining ``1 + y/f > 0``)
   to handle negative, near-zero, and very high yields.
2. Bracketed Brent-Dekker root finding in arbitrary-precision ``Decimal`` math.
3. Analytic Newton-Raphson polishing (``y_{n+1} = y_n - f(y_n) / f'(y_n)``)
   guarded within the active sign bracket down to tolerance ``1e-12``.

No ``float`` operations or conversions occur anywhere in this module.
"""

from __future__ import annotations

import datetime as dt
import decimal
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.errors import InvalidPriceOrYield, NonConvergence
from yubiprice.instruments import BondTermSheet, DiscountingMethod
from yubiprice.reference.engine import (
    PricingTerms,
    build_pricing_terms,
    evaluate_dirty_price_and_derivative,
)

PriceType = Literal["clean", "dirty"]


@dataclass(frozen=True)
class YieldResult:
    """Result and solver diagnostics for price-to-yield inversion."""

    bond_id: str
    settlement_date: dt.date
    target_price: Decimal
    price_type: PriceType
    discounting: DiscountingMethod
    yield_rate: Decimal
    iterations: int
    residual: Decimal
    method: str = "brent+newton"


def _eval_objective(
    terms: PricingTerms,
    y: Decimal,
    target_dirty: Decimal,
    ctx: decimal.Context,
) -> tuple[Decimal, Decimal]:
    """Return ``(P_dirty(y) - target_dirty, dP_dirty/dy)``."""
    dirty, deriv = evaluate_dirty_price_and_derivative(terms, y, ctx)
    return ctx.subtract(dirty, target_dirty), deriv


def _find_bracket(
    terms: PricingTerms,
    target_dirty: Decimal,
    initial_guess: Decimal,
    ctx: decimal.Context,
) -> tuple[Decimal, Decimal, Decimal, Decimal, int]:
    """Expand ``[lo, hi]`` inside ``(-f, max_yield]`` until ``f(lo) >= 0 >= f(hi)``."""
    freq_dec = Decimal(terms.frequency)
    two = Decimal(2)
    max_yield = Decimal("10000")
    lo_min_floor = -freq_dec + Decimal("1e-24")

    lo = initial_guess - Decimal("0.05")
    half_neg = -freq_dec / two
    if lo <= -freq_dec:
        lo = half_neg
    hi = initial_guess + Decimal("0.05")
    if hi <= lo:
        hi = lo + Decimal("0.10")

    iters = 0
    f_lo, _ = _eval_objective(terms, lo, target_dirty, ctx)
    iters += 1
    if f_lo == 0:
        return lo, lo, f_lo, f_lo, iters

    f_hi, _ = _eval_objective(terms, hi, target_dirty, ctx)
    iters += 1
    if f_hi == 0:
        return hi, hi, f_hi, f_hi, iters

    # Expand downward toward -f if f(lo) < 0 (very high price / negative yield).
    for _ in range(90):
        if f_lo >= 0:
            break
        next_lo = (lo - freq_dec) / two
        if next_lo <= lo_min_floor or next_lo == lo:
            raise NonConvergence(
                "Target dirty price requires yield too close to compounding singularity -f",
                iterations=iters,
                bracket=(lo, hi),
                last_estimate=lo,
                residual=f_lo,
            )
        lo = next_lo
        f_lo, _ = _eval_objective(terms, lo, target_dirty, ctx)
        iters += 1
        if f_lo == 0:
            return lo, lo, f_lo, f_lo, iters

    if f_lo < 0:
        raise NonConvergence(
            "Failed to bracket upper price bound within negative yield domain (-f, hi]",
            iterations=iters,
            bracket=(lo, hi),
            last_estimate=lo,
            residual=f_lo,
        )

    # Expand upward if f(hi) > 0 (very low price / high yield).
    for _ in range(40):
        if f_hi <= 0:
            break
        if hi >= max_yield:
            raise NonConvergence(
                f"Target dirty price {target_dirty} implies yield > {max_yield}",
                iterations=iters,
                bracket=(lo, hi),
                last_estimate=hi,
                residual=f_hi,
            )
        next_hi = Decimal("0.5") if hi <= Decimal("0.05") else hi * two
        if next_hi > max_yield:
            next_hi = max_yield
        hi = next_hi
        f_hi, _ = _eval_objective(terms, hi, target_dirty, ctx)
        iters += 1
        if f_hi == 0:
            return hi, hi, f_hi, f_hi, iters

    if f_hi > 0:
        raise NonConvergence(
            f"Target dirty price {target_dirty} is below minimum achievable price at y={hi}",
            iterations=iters,
            bracket=(lo, hi),
            last_estimate=hi,
            residual=f_hi,
        )

    return lo, hi, f_lo, f_hi, iters


def solve_brent_newton_decimal(
    eval_fn: Callable[[Decimal], tuple[Decimal, Decimal]],
    *,
    lo: Decimal,
    hi: Decimal,
    f_lo: Decimal,
    f_hi: Decimal,
    init_iters: int,
    tol: Decimal,
    max_iter: int,
    failure_label: str = "Solver",
) -> tuple[Decimal, Decimal, int]:
    """Solve decreasing 1D ``Decimal`` objective using bracketed Brent + Newton polish."""
    two = Decimal(2)
    three = Decimal(3)
    brent_tol = max(tol * Decimal("100"), Decimal("1e-10"))
    a, b = lo, hi
    fa, fb = f_lo, f_hi
    c, fc = a, fa
    d = b - a
    e = d
    iters = init_iters

    for _ in range(max_iter):
        if fb * fc > 0:
            c, fc = a, fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol1 = brent_tol / two
        xm = (c - b) / two
        if abs(xm) <= tol1 or abs(fb) <= Decimal("1e-14"):
            break

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s_val = fb / fa
            if a == c:
                p = two * xm * s_val
                q = Decimal(1) - s_val
            else:
                q_r = fa / fc
                r = fb / fc
                p = s_val * (two * xm * q_r * (q_r - r) - (b - a) * (r - Decimal(1)))
                q = (q_r - Decimal(1)) * (r - Decimal(1)) * (s_val - Decimal(1))
            if p > 0:
                q = -q
            else:
                p = -p
            cond1 = two * p < min(three * xm * q - abs(tol1 * q), abs(e * q))
            if q != 0 and cond1:
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        a, fa = b, fb
        b = b + d if abs(d) > tol1 else (b + tol1 if xm > 0 else b - tol1)
        fb, _ = eval_fn(b)
        iters += 1

    # Re-establish tight sign bracket [lo_p, hi_p] around Brent output for safe Newton polish.
    lo_p = min(b, c)
    hi_p = max(b, c)
    f_lop = fb if lo_p == b else fc
    f_hip = fc if hi_p == c else fb
    if f_lop * f_hip > 0:
        lo_p, hi_p = lo, hi
        f_lop, f_hip = f_lo, f_hi
    if f_lop < 0:
        lo_p, hi_p = hi_p, lo_p
        f_lop, f_hip = f_hip, f_lop

    x_cur = b if abs(fb) <= abs(fc) else c
    f_cur, df_cur = eval_fn(x_cur)
    iters += 1

    polish_tol = min(tol * Decimal("1e-4"), Decimal("1e-16"))
    converged = abs(f_cur) <= polish_tol

    # Stage 2: Guarded Newton-Raphson polish inside [min(lo_p, hi_p), max(lo_p, hi_p)].
    low_bound = min(lo_p, hi_p)
    high_bound = max(lo_p, hi_p)
    while not converged and iters < max_iter:
        if df_cur != 0:
            x_next = x_cur - (f_cur / df_cur)
            if not (low_bound < x_next < high_bound):
                x_next = (low_bound + high_bound) / two
        else:
            x_next = (low_bound + high_bound) / two

        f_next, df_next = eval_fn(x_next)
        iters += 1

        if f_next > 0:
            low_bound = x_next
        elif f_next < 0:
            high_bound = x_next
        else:
            x_cur, f_cur = x_next, f_next
            converged = True
            break

        step_delta = abs(x_next - x_cur)
        x_cur, f_cur, df_cur = x_next, f_next, df_next
        converged = (
            (abs(f_cur) <= polish_tol and step_delta <= polish_tol)
            or (abs(high_bound - low_bound) <= tol and abs(f_cur) <= tol)
        )

    if not converged and abs(f_cur) > tol:
        raise NonConvergence(
            f"{failure_label} failed to converge within {max_iter} iterations",
            iterations=iters,
            bracket=(low_bound, high_bound),
            last_estimate=x_cur,
            residual=f_cur,
        )

    return x_cur, f_cur, iters


def yield_from_pricing_terms(
    terms: PricingTerms,
    target_price: Decimal,
    *,
    initial_guess: Decimal,
    price_type: PriceType = "clean",
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 120,
    ctx: decimal.Context | None = None,
) -> YieldResult:
    """Invert price to periodic yield from precomputed ``PricingTerms`` in ``Decimal``."""
    if not isinstance(target_price, Decimal) or not target_price.is_finite():
        raise InvalidPriceOrYield(
            "target_price must be a finite Decimal in yield_from_price (no float allowed)",
            context={"type": type(target_price).__name__, "value": repr(target_price)},
        )
    if price_type not in ("clean", "dirty"):
        raise InvalidPriceOrYield(
            f"price_type must be 'clean' or 'dirty', got {price_type!r}",
            context={"price_type": price_type},
        )
    if not isinstance(tol, Decimal) or tol <= 0:
        raise InvalidPriceOrYield(f"tol must be a positive Decimal, got {tol!r}")

    active_ctx = ctx if ctx is not None else terms.registry.decimal_context()

    with decimal.localcontext(active_ctx):
        if not terms.remaining_cashflows:
            raise NonConvergence(
                "Cannot solve yield on maturity date with zero remaining cash flows",
                iterations=0,
                residual=target_price,
            )
        if all(exp <= 0 for exp in terms.exponents):
            raise NonConvergence(
                "Discount exponents are all zero under active day-count; yield is unidentifiable",
                iterations=0,
                residual=target_price,
            )

        target_dirty = (
            target_price + terms.accrued_interest if price_type == "clean" else target_price
        )
        if target_dirty <= 0:
            raise NonConvergence(
                f"Target dirty price {target_dirty} is non-positive and unreachable",
                iterations=0,
                residual=target_dirty,
            )

        lo, hi, f_lo, f_hi, iters = _find_bracket(terms, target_dirty, initial_guess, active_ctx)
        if lo == hi or f_lo == 0:
            return YieldResult(
                bond_id=terms.bond_id,
                settlement_date=terms.settlement_date,
                target_price=target_price,
                price_type=price_type,
                discounting=terms.discounting,
                yield_rate=lo,
                iterations=iters,
                residual=f_lo,
            )
        if f_hi == 0:
            return YieldResult(
                bond_id=terms.bond_id,
                settlement_date=terms.settlement_date,
                target_price=target_price,
                price_type=price_type,
                discounting=terms.discounting,
                yield_rate=hi,
                iterations=iters,
                residual=f_hi,
            )

        y_cur, f_cur, total_iters = solve_brent_newton_decimal(
            lambda y_val: _eval_objective(terms, y_val, target_dirty, active_ctx),
            lo=lo,
            hi=hi,
            f_lo=f_lo,
            f_hi=f_hi,
            init_iters=iters,
            tol=tol,
            max_iter=max_iter,
            failure_label="Yield solver",
        )

        return YieldResult(
            bond_id=terms.bond_id,
            settlement_date=terms.settlement_date,
            target_price=target_price,
            price_type=price_type,
            discounting=terms.discounting,
            yield_rate=y_cur,
            iterations=total_iters,
            residual=f_cur,
        )


def yield_from_price(
    bond: BondTermSheet,
    settlement_date: dt.date,
    target_price: Decimal,
    *,
    price_type: PriceType = "clean",
    discounting: DiscountingMethod | None = None,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 120,
    registry: ConventionRegistry | None = None,
) -> YieldResult:
    """Invert price to periodic yield using bracketed Brent + Newton polish in ``Decimal``."""
    if not isinstance(target_price, Decimal) or not target_price.is_finite():
        raise InvalidPriceOrYield(
            "target_price must be a finite Decimal in yield_from_price (no float allowed)",
            context={"type": type(target_price).__name__, "value": repr(target_price)},
        )
    if price_type not in ("clean", "dirty"):
        raise InvalidPriceOrYield(
            f"price_type must be 'clean' or 'dirty', got {price_type!r}",
            context={"price_type": price_type},
        )
    if not isinstance(tol, Decimal) or tol <= 0:
        raise InvalidPriceOrYield(f"tol must be a positive Decimal, got {tol!r}")

    reg = registry if registry is not None else load_registry()
    terms = build_pricing_terms(
        bond,
        settlement_date,
        discounting=discounting,
        registry=reg,
    )
    return yield_from_pricing_terms(
        terms,
        target_price,
        initial_guess=bond.coupon_rate,
        price_type=price_type,
        tol=tol,
        max_iter=max_iter,
        ctx=reg.decimal_context(),
    )
