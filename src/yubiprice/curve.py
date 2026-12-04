"""Pure-Decimal benchmark zero-rate curve, curve pricing, and Z-spread solver (Phase 5-lite).

Conventions:
- Zero rates ``r(t)`` on this benchmark curve are **continuously compounded** on
  ``ACT/365F`` year fractions measured forward from ``settlement_date``:
      ``DF(t) = exp(-r(t) * t)``
- Curve pricing applies a constant **continuously compounded Z-spread** ``s``:
      ``P_dirty(s) = sum_k CF_k * DF(t_k) * exp(-s * t_k)``
  Note the deliberate distinction from ``reference.engine.price_bond``, whose YTM ``y`` uses
  discrete periodic compounding (``f`` times/year). On a flat continuous rate ``r``,
  ``r + s`` matches periodic YTM ``y = f * (exp((r + s) / f) - 1)`` under ``ACT/365F``
  with ``yearfrac_compounded`` discounting.
- Two explicit interpolation modes across positive tenor nodes ``(t_i, r_i)``:
  - ``linear_zero``: piecewise linear interpolation on zero rate ``r(t)``.
  - ``log_linear_df``: piecewise linear interpolation on log discount factor ``ln DF(t) = -r(t)*t``.
- Short end ``0 <= t <= t_0`` uses flat zero rate ``r_0`` (so ``DF(0) = 1`` and ``ln DF``
  connects linearly from ``(0, 0)`` to ``(t_0, -r_0 * t_0)`` under both modes).
- Long end ``t > t_max`` raises ``InvalidCurve`` unless ``allow_flat_extrapolation=True``
  (in which case zero rate extrapolates flat at ``r_max``).

No ``float`` literals, casts, or operations occur anywhere in this module.
"""

from __future__ import annotations

import datetime as dt
import decimal
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.daycount import year_fraction
from yubiprice.errors import InvalidCurve, InvalidPriceOrYield, NonConvergence
from yubiprice.instruments import BondTermSheet, _coerce_decimal
from yubiprice.reference.engine import _quantize_price, build_pricing_terms
from yubiprice.yield_solver import PriceType, solve_brent_newton_decimal

InterpolationMethod = Literal["linear_zero", "log_linear_df"]
_EXP_ARG_CAP = Decimal("500")


def _safe_decimal_exp(arg: Decimal, ctx: decimal.Context) -> Decimal:
    if abs(arg) > _EXP_ARG_CAP:
        raise NonConvergence(
            f"Exponential argument {arg} exceeds safe pure-Decimal domain",
            iterations=0,
            residual=arg,
        )
    val = ctx.exp(arg)
    if not val.is_finite() or val <= 0:
        raise InvalidCurve(f"Computed non-finite or non-positive discount factor for arg {arg}")
    return val


class ZeroCurveNode(BaseModel):
    """Single positive-tenor benchmark continuously compounded zero-rate node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenor_years: Decimal
    zero_rate: Decimal

    @field_validator("tenor_years", mode="before")
    @classmethod
    def _validate_tenor(cls, value: Any) -> Decimal:
        try:
            dec = _coerce_decimal(value, field_name="tenor_years")
        except InvalidPriceOrYield as exc:
            raise InvalidCurve(exc.message, context=exc.context) from exc
        if dec <= 0:
            raise InvalidCurve(
                f"Curve tenor_years must be strictly positive, got {dec}",
                context={"tenor_years": str(dec)},
            )
        return dec

    @field_validator("zero_rate", mode="before")
    @classmethod
    def _validate_rate(cls, value: Any) -> Decimal:
        try:
            return _coerce_decimal(value, field_name="zero_rate")
        except InvalidPriceOrYield as exc:
            raise InvalidCurve(exc.message, context=exc.context) from exc


class ZeroCurve(BaseModel):
    """Validated pure-Decimal benchmark continuously compounded zero-rate curve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    curve_id: str = "SYNTHETIC_CURVE"
    source: str = "SYNTHETIC"
    synthetic: bool = True
    interpolation: InterpolationMethod = "linear_zero"
    day_count: str = "ACT/365F"
    nodes: tuple[ZeroCurveNode, ...]

    @field_validator("interpolation", mode="before")
    @classmethod
    def _validate_interp(cls, value: Any) -> InterpolationMethod:
        if value == "linear_zero":
            return "linear_zero"
        if value == "log_linear_df":
            return "log_linear_df"
        raise InvalidCurve(
            f"Unsupported curve interpolation mode: {value!r}",
            context={"interpolation": repr(value)},
        )

    @field_validator("day_count", mode="before")
    @classmethod
    def _validate_day_count(cls, value: Any) -> str:
        if value != "ACT/365F":
            raise InvalidCurve(
                f"Benchmark zero curve requires day_count='ACT/365F', got {value!r}",
                context={"day_count": repr(value)},
            )
        return "ACT/365F"

    @model_validator(mode="after")
    def _validate_nodes(self) -> ZeroCurve:
        if not self.nodes:
            raise InvalidCurve("ZeroCurve must contain at least one benchmark node")
        prev_t: Decimal | None = None
        ctx = load_registry().decimal_context()
        with decimal.localcontext(ctx):
            for node in self.nodes:
                if prev_t is not None and node.tenor_years <= prev_t:
                    raise InvalidCurve(
                        "ZeroCurve node tenors must be strictly increasing without duplicates",
                        context={
                            "prev_tenor": str(prev_t),
                            "curr_tenor": str(node.tenor_years),
                        },
                    )
                try:
                    df = _safe_decimal_exp(-node.zero_rate * node.tenor_years, ctx)
                except NonConvergence as exc:
                    raise InvalidCurve(
                        f"Node rate/tenor ({node.zero_rate}, {node.tenor_years}) out of DF bounds"
                    ) from exc
                if df <= 0 or not df.is_finite():
                    raise InvalidCurve(
                        "ZeroCurve discount factor must be strictly positive and finite",
                        context={"tenor_years": str(node.tenor_years), "df": str(df)},
                    )
                prev_t = node.tenor_years
        return self

    def discount_factor(
        self,
        tenor_years: Decimal,
        *,
        interpolation: InterpolationMethod | None = None,
        allow_flat_extrapolation: bool = False,
        context: decimal.Context | None = None,
    ) -> Decimal:
        """Compute continuously compounded ``DF(t)`` in pure ``Decimal``."""
        if not isinstance(tenor_years, Decimal) or not tenor_years.is_finite():
            raise InvalidPriceOrYield(
                f"tenor_years must be a finite Decimal, got {tenor_years!r}",
                context={"tenor_years": repr(tenor_years)},
            )
        if tenor_years < 0:
            raise InvalidCurve(
                f"Cannot evaluate curve at negative tenor {tenor_years}",
                context={"tenor_years": str(tenor_years)},
            )
        if tenor_years == 0:
            return Decimal(1)

        mode = interpolation if interpolation is not None else self.interpolation
        if mode not in ("linear_zero", "log_linear_df"):
            raise InvalidCurve(
                f"Unsupported interpolation mode: {mode!r}",
                context={"interpolation": repr(mode)},
            )

        ctx = context if context is not None else load_registry().decimal_context()
        with decimal.localcontext(ctx):
            first = self.nodes[0]
            last = self.nodes[-1]
            if tenor_years <= first.tenor_years:
                return ctx.exp(-first.zero_rate * tenor_years)
            if tenor_years > last.tenor_years:
                if not allow_flat_extrapolation:
                    raise InvalidCurve(
                        f"Tenor {tenor_years} years exceeds max curve node {last.tenor_years} "
                        "with allow_flat_extrapolation=False",
                        context={
                            "tenor_years": str(tenor_years),
                            "max_node_years": str(last.tenor_years),
                        },
                    )
                return ctx.exp(-last.zero_rate * tenor_years)

            # Interior bracket [nodes[i], nodes[i+1]]
            left = first
            right = last
            for idx in range(len(self.nodes) - 1):
                n_lo = self.nodes[idx]
                n_hi = self.nodes[idx + 1]
                if tenor_years == n_lo.tenor_years:
                    return ctx.exp(-n_lo.zero_rate * n_lo.tenor_years)
                if tenor_years == n_hi.tenor_years:
                    return ctx.exp(-n_hi.zero_rate * n_hi.tenor_years)
                if n_lo.tenor_years < tenor_years < n_hi.tenor_years:
                    left, right = n_lo, n_hi
                    break

            span = right.tenor_years - left.tenor_years
            weight = (tenor_years - left.tenor_years) / span
            if mode == "linear_zero":
                r_interp = left.zero_rate + weight * (right.zero_rate - left.zero_rate)
                return ctx.exp(-r_interp * tenor_years)

            ln_df_left = -left.zero_rate * left.tenor_years
            ln_df_right = -right.zero_rate * right.tenor_years
            ln_df_interp = ln_df_left + weight * (ln_df_right - ln_df_left)
            return ctx.exp(ln_df_interp)

    def zero_rate_at(
        self,
        tenor_years: Decimal,
        *,
        interpolation: InterpolationMethod | None = None,
        allow_flat_extrapolation: bool = False,
        context: decimal.Context | None = None,
    ) -> Decimal:
        """Return implied continuously compounded zero rate ``r(t)`` in pure ``Decimal``."""
        if tenor_years == 0:
            return self.nodes[0].zero_rate
        ctx = context if context is not None else load_registry().decimal_context()
        df = self.discount_factor(
            tenor_years,
            interpolation=interpolation,
            allow_flat_extrapolation=allow_flat_extrapolation,
            context=ctx,
        )
        with decimal.localcontext(ctx):
            return -ctx.ln(df) / tenor_years

    def parallel_shift(self, delta: Decimal) -> ZeroCurve:
        """Return a new ``ZeroCurve`` with ``delta`` added to every node zero rate."""
        if not isinstance(delta, Decimal) or not delta.is_finite():
            raise InvalidPriceOrYield(
                f"Parallel shift delta must be a finite Decimal, got {delta!r}",
                context={"delta": repr(delta)},
            )
        shifted_nodes = tuple(
            ZeroCurveNode(tenor_years=n.tenor_years, zero_rate=n.zero_rate + delta)
            for n in self.nodes
        )
        return ZeroCurve(
            curve_id=self.curve_id,
            source=self.source,
            synthetic=self.synthetic,
            interpolation=self.interpolation,
            day_count=self.day_count,
            nodes=shifted_nodes,
        )


def load_curve(path: Path) -> ZeroCurve:
    """Load and validate a ``ZeroCurve`` from JSON on disk."""
    if not path.exists():
        raise InvalidCurve(f"Curve JSON file not found: {path}", context={"path": str(path)})
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InvalidCurve(
            f"Failed to parse curve JSON: {exc}",
            context={"path": str(path)},
        ) from exc
    if not isinstance(raw, dict):
        raise InvalidCurve(
            f"Expected JSON object in curve file {path}",
            context={"path": str(path)},
        )
    try:
        return ZeroCurve.model_validate(raw)
    except ValidationError as exc:
        raise InvalidCurve(
            f"Invalid ZeroCurve specification: {exc}",
            context={"errors": exc.errors()},
        ) from exc


@dataclass(frozen=True)
class CurvePricingTerms:
    """Precomputed base ``CF_k * DF(t_k)`` cash flows and ``ACT/365F`` times ``t_k``."""

    bond_id: str
    settlement_date: dt.date
    curve_id: str
    interpolation: InterpolationMethod
    allow_flat_extrapolation: bool
    accrued_interest: Decimal
    base_pvs: tuple[Decimal, ...]
    times_years: tuple[Decimal, ...]
    registry: ConventionRegistry


@dataclass(frozen=True)
class CurvePriceQuote:
    """Exact Decimal bond price under a benchmark zero curve + continuous Z-spread."""

    bond_id: str
    settlement_date: dt.date
    curve_id: str
    interpolation: InterpolationMethod
    allow_flat_extrapolation: bool
    spread: Decimal
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    rounded_clean_price: Decimal


@dataclass(frozen=True)
class ZSpreadResult:
    """Solved continuous Z-spread and reconstruction diagnostics."""

    bond_id: str
    settlement_date: dt.date
    curve_id: str
    interpolation: InterpolationMethod
    allow_flat_extrapolation: bool
    target_price: Decimal
    price_type: PriceType
    z_spread: Decimal
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    iterations: int
    residual: Decimal
    method: str = "brent+newton"


def build_curve_pricing_terms(
    bond: BondTermSheet,
    settlement_date: dt.date,
    curve: ZeroCurve,
    *,
    interpolation: InterpolationMethod | None = None,
    allow_flat_extrapolation: bool = False,
    registry: ConventionRegistry | None = None,
) -> CurvePricingTerms:
    """Precompute ``ACT/365F`` times ``t_k`` and base discounted flows ``CF_k * DF(t_k)``."""
    reg = registry if registry is not None else load_registry()
    mode: InterpolationMethod = interpolation if interpolation is not None else curve.interpolation
    base_terms = build_pricing_terms(bond, settlement_date, registry=reg)
    ctx = reg.decimal_context()

    base_pvs: list[Decimal] = []
    times: list[Decimal] = []
    with decimal.localcontext(ctx):
        for cf in base_terms.remaining_cashflows:
            if cf.payment_date <= settlement_date:
                t_k = Decimal(0)
            else:
                t_k = year_fraction(
                    settlement_date,
                    cf.payment_date,
                    "ACT/365F",
                    ref_end=cf.payment_date,
                    registry=reg,
                )
            df_k = curve.discount_factor(
                t_k,
                interpolation=mode,
                allow_flat_extrapolation=allow_flat_extrapolation,
                context=ctx,
            )
            base_pvs.append(ctx.multiply(cf.total, df_k))
            times.append(t_k)

    return CurvePricingTerms(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        curve_id=curve.curve_id,
        interpolation=mode,
        allow_flat_extrapolation=allow_flat_extrapolation,
        accrued_interest=base_terms.accrued_interest,
        base_pvs=tuple(base_pvs),
        times_years=tuple(times),
        registry=reg,
    )


def _eval_curve_dirty_and_deriv(
    terms: CurvePricingTerms,
    spread: Decimal,
    ctx: decimal.Context,
) -> tuple[Decimal, Decimal]:
    if not terms.base_pvs:
        return Decimal(0), Decimal(0)
    with decimal.localcontext(ctx):
        dirty = Decimal(0)
        d_dirty_ds = Decimal(0)
        for pv0, t_k in zip(terms.base_pvs, terms.times_years, strict=True):
            df_s = _safe_decimal_exp(-spread * t_k, ctx)
            pv_s = pv0 * df_s
            dirty = dirty + pv_s
            d_dirty_ds = d_dirty_ds - t_k * pv_s
        return dirty, d_dirty_ds


def price_from_curve(
    bond: BondTermSheet,
    settlement_date: dt.date,
    curve: ZeroCurve,
    spread: Decimal = Decimal(0),
    *,
    interpolation: InterpolationMethod | None = None,
    allow_flat_extrapolation: bool = False,
    registry: ConventionRegistry | None = None,
) -> CurvePriceQuote:
    """Price ``bond`` in pure ``Decimal`` from benchmark ``curve`` and continuous Z-spread."""
    if not isinstance(spread, Decimal) or not spread.is_finite():
        raise InvalidPriceOrYield(
            "spread must be a finite Decimal in price_from_curve (no float allowed)",
            context={"type": type(spread).__name__, "value": repr(spread)},
        )
    reg = registry if registry is not None else load_registry()
    terms = build_curve_pricing_terms(
        bond,
        settlement_date,
        curve,
        interpolation=interpolation,
        allow_flat_extrapolation=allow_flat_extrapolation,
        registry=reg,
    )
    ctx = reg.decimal_context()
    with decimal.localcontext(ctx):
        dirty, _ = _eval_curve_dirty_and_deriv(terms, spread, ctx)
        clean = ctx.subtract(dirty, terms.accrued_interest)
        rounded = _quantize_price(clean, reg)
    return CurvePriceQuote(
        bond_id=terms.bond_id,
        settlement_date=settlement_date,
        curve_id=terms.curve_id,
        interpolation=terms.interpolation,
        allow_flat_extrapolation=allow_flat_extrapolation,
        spread=spread,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=terms.accrued_interest,
        rounded_clean_price=rounded,
    )


def _find_zspread_bracket(
    terms: CurvePricingTerms,
    target_dirty: Decimal,
    ctx: decimal.Context,
) -> tuple[Decimal, Decimal, Decimal, Decimal, int]:
    max_t = max(terms.times_years)
    safe_cap = (_EXP_ARG_CAP - Decimal(50)) / max_t
    lo_floor = -safe_cap
    hi_cap = safe_cap
    two = Decimal(2)

    def _obj(s_val: Decimal) -> Decimal:
        p_val, _ = _eval_curve_dirty_and_deriv(terms, s_val, ctx)
        return p_val - target_dirty

    lo = Decimal("-0.05")
    if lo < lo_floor:
        lo = lo_floor
    hi = Decimal("0.05")
    if hi > hi_cap:
        hi = hi_cap

    iters = 0
    f_lo = _obj(lo)
    iters += 1
    if f_lo == 0:
        return lo, lo, f_lo, f_lo, iters
    f_hi = _obj(hi)
    iters += 1
    if f_hi == 0:
        return hi, hi, f_hi, f_hi, iters

    for _ in range(40):
        if f_lo >= 0:
            break
        if lo <= lo_floor:
            break
        next_lo = lo * two if lo < Decimal("-0.05") else Decimal("-0.25")
        if next_lo < lo_floor:
            next_lo = lo_floor
        if next_lo == lo:
            break
        lo = next_lo
        f_lo = _obj(lo)
        iters += 1
        if f_lo == 0:
            return lo, lo, f_lo, f_lo, iters

    if f_lo < 0:
        raise NonConvergence(
            f"Target dirty price {target_dirty} exceeds achievable curve price bound at s={lo}",
            iterations=iters,
            bracket=(lo, hi),
            last_estimate=lo,
            residual=f_lo,
        )

    for _ in range(40):
        if f_hi <= 0:
            break
        if hi >= hi_cap:
            break
        next_hi = hi * two if hi > Decimal("0.05") else Decimal("0.25")
        if next_hi > hi_cap:
            next_hi = hi_cap
        if next_hi == hi:
            break
        hi = next_hi
        f_hi = _obj(hi)
        iters += 1
        if f_hi == 0:
            return hi, hi, f_hi, f_hi, iters

    if f_hi > 0:
        raise NonConvergence(
            f"Target dirty price {target_dirty} is below achievable curve price bound at s={hi}",
            iterations=iters,
            bracket=(lo, hi),
            last_estimate=hi,
            residual=f_hi,
        )

    return lo, hi, f_lo, f_hi, iters


def z_spread_from_price(
    bond: BondTermSheet,
    settlement_date: dt.date,
    curve: ZeroCurve,
    target_price: Decimal,
    *,
    price_type: PriceType = "clean",
    interpolation: InterpolationMethod | None = None,
    allow_flat_extrapolation: bool = False,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 120,
    registry: ConventionRegistry | None = None,
) -> ZSpreadResult:
    """Solve continuous Z-spread ``s`` over ``curve`` from ``target_price`` in pure ``Decimal``."""
    if not isinstance(target_price, Decimal) or not target_price.is_finite():
        raise InvalidPriceOrYield(
            "target_price must be a finite Decimal in z_spread_from_price (no float allowed)",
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
    terms = build_curve_pricing_terms(
        bond,
        settlement_date,
        curve,
        interpolation=interpolation,
        allow_flat_extrapolation=allow_flat_extrapolation,
        registry=reg,
    )
    ctx = reg.decimal_context()

    with decimal.localcontext(ctx):
        if not terms.base_pvs:
            raise NonConvergence(
                "Cannot solve Z-spread on maturity date with zero remaining cash flows",
                iterations=0,
                residual=target_price,
            )
        if all(t <= 0 for t in terms.times_years):
            raise NonConvergence(
                "All remaining payment times are zero; Z-spread is unidentifiable",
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

        lo, hi, f_lo, f_hi, iters = _find_zspread_bracket(terms, target_dirty, ctx)

        if lo == hi or f_lo == 0:
            solved_s, residual, total_iters = lo, f_lo, iters
        elif f_hi == 0:
            solved_s, residual, total_iters = hi, f_hi, iters
        else:

            def _eval_obj(s_val: Decimal) -> tuple[Decimal, Decimal]:
                dirty, deriv = _eval_curve_dirty_and_deriv(terms, s_val, ctx)
                return ctx.subtract(dirty, target_dirty), deriv

            solved_s, residual, total_iters = solve_brent_newton_decimal(
                _eval_obj,
                lo=lo,
                hi=hi,
                f_lo=f_lo,
                f_hi=f_hi,
                init_iters=iters,
                tol=tol,
                max_iter=max_iter,
                failure_label="Z-spread solver",
            )

        dirty_out, _ = _eval_curve_dirty_and_deriv(terms, solved_s, ctx)
        clean_out = ctx.subtract(dirty_out, terms.accrued_interest)
        return ZSpreadResult(
            bond_id=terms.bond_id,
            settlement_date=settlement_date,
            curve_id=terms.curve_id,
            interpolation=terms.interpolation,
            allow_flat_extrapolation=allow_flat_extrapolation,
            target_price=target_price,
            price_type=price_type,
            z_spread=solved_s,
            dirty_price=dirty_out,
            clean_price=clean_out,
            accrued_interest=terms.accrued_interest,
            iterations=total_iters,
            residual=residual,
        )
