"""Local FastAPI valuation, batch, elasticity, and offline UI service (Phase 7).

Security & deployment notes:
- Local unauthenticated demonstration service intended to bind ``127.0.0.1`` by default.
- Enforces bounded batch size (``MAX_BATCH_SIZE``) and payload bytes (``MAX_REQUEST_BYTES``).
- Maps all typed ``YubiPriceError`` domain exceptions to structured HTTP 422 JSON payloads,
  masks unexpected exceptions behind a generic HTTP 500 response, and rejects/forbids
  ``NaN`` or ``inf`` anywhere in requests or serialized responses (Invariant I15).
- Uses thread-safe schedule caching (protected by ``RLock`` inside ``batch._ScheduleCache``).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, ConfigDict, ValidationError

from yubiprice.batch import price_batch
from yubiprice.config import load_registry
from yubiprice.curve import (
    InterpolationMethod,
    ZeroCurve,
    price_from_curve,
    z_spread_from_price,
)
from yubiprice.elasticity import OrderBookPoint, analyze_order_book
from yubiprice.errors import InvalidCurve, InvalidPriceOrYield, InvalidTermSheet, YubiPriceError
from yubiprice.instruments import BondTermSheet, DiscountingMethod
from yubiprice.optionality import yield_to_worst
from yubiprice.reference.engine import decimal_power, price_bond
from yubiprice.risk import compute_risk
from yubiprice.yield_solver import PriceType, yield_from_price

MAX_BATCH_SIZE = 5_000
MAX_REQUEST_BYTES = 4 * 1024 * 1024

_REPO_ROOT = Path(__file__).resolve().parents[2]
_UI_PATH = _REPO_ROOT / "ui" / "index.html"
_SAMPLE_DIR = _REPO_ROOT / "data" / "sample"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ValueError("Non-finite Decimal in response")
        return str(obj)
    if isinstance(obj, (dt.date, dt.datetime)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class _SafeJSONResponse(Response):
    """Strict RFC-8259 JSON response that guarantees NaN/Infinity cannot leak out (I15)."""

    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            default=_json_default,
            separators=(",", ":"),
        ).encode("utf-8")


def _safe_json(payload: Any, status_code: int = 200) -> _SafeJSONResponse:
    try:
        return _SafeJSONResponse(content=payload, status_code=status_code)
    except ValueError:
        return _SafeJSONResponse(
            content={
                "error_type": "InvalidPriceOrYield",
                "code": "NON_FINITE_OUTPUT",
                "message": "Non-finite numeric value blocked from JSON response",
                "detail": "Non-finite numeric value blocked from JSON response",
                "details": {},
            },
            status_code=422,
        )


def _assert_finite_request(obj: Any) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise InvalidPriceOrYield("Non-finite float value rejected")
    if isinstance(obj, dict):
        for val in obj.values():
            _assert_finite_request(val)
    elif isinstance(obj, list):
        for item in obj:
            _assert_finite_request(item)


class PriceRequest(BaseModel):
    """Request payload for ``POST /price`` and ``POST /risk``."""

    model_config = ConfigDict(extra="forbid")

    bond: dict[str, Any]
    settlement_date: dt.date
    yield_rate: Decimal | str | float | int
    discounting: DiscountingMethod | None = None
    include_curve: bool = True


class YieldRequest(BaseModel):
    """Request payload for ``POST /yield``."""

    model_config = ConfigDict(extra="forbid")

    bond: dict[str, Any]
    settlement_date: dt.date
    target_price: Decimal | str | float | int
    price_type: PriceType = "clean"
    discounting: DiscountingMethod | None = None


class BatchItemRequest(BaseModel):
    """Single item in ``POST /batch``."""

    model_config = ConfigDict(extra="forbid")

    bond: dict[str, Any]
    settlement_date: dt.date | str
    yield_rate: Decimal | str | float | int


class BatchRequest(BaseModel):
    """Vectorized batch request bounded by ``MAX_BATCH_SIZE``."""

    model_config = ConfigDict(extra="forbid")

    items: list[dict[str, Any]]
    discounting: DiscountingMethod | None = None
    use_cache: bool = True
    chunk_size: int | None = None


class ElasticityRequest(BaseModel):
    """Primary-issue order-book analysis request."""

    model_config = ConfigDict(extra="forbid")

    orders: list[dict[str, Any]]
    reference_price: float | None = None
    target_size: float | None = None
    min_price: float = 0.0
    bond: dict[str, Any] | None = None
    settlement_date: dt.date | None = None
    price_type: PriceType = "clean"
    discounting: DiscountingMethod | None = None
    seed: int = 20261206
    n_bootstrap: int = 500


class CurvePriceRequest(BaseModel):
    """Request payload for ``POST /curve-price`` (curve pricing or Z-spread solver)."""

    model_config = ConfigDict(extra="forbid")

    bond: dict[str, Any]
    curve: dict[str, Any]
    settlement_date: dt.date
    spread: Decimal | str | float | int | None = None
    target_price: Decimal | str | float | int | None = None
    price_type: PriceType = "clean"
    interpolation: InterpolationMethod | None = None
    allow_flat_extrapolation: bool = False


class YieldToWorstRequest(BaseModel):
    """Request payload for ``POST /ytw`` (callable/putable Yield-to-Worst solver)."""

    model_config = ConfigDict(extra="forbid")

    bond: dict[str, Any]
    settlement_date: dt.date
    target_price: Decimal | str | float | int
    price_type: PriceType = "clean"
    discounting: DiscountingMethod | None = None


app = FastAPI(
    title="yubiprice API",
    version="0.1.0",
    description="Local unauthenticated demonstration API for deterministic bond valuation.",
    default_response_class=_SafeJSONResponse,
)


@app.middleware("http")
async def _limit_request_size_and_nan(request: Request, call_next: Any) -> Response:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_REQUEST_BYTES:
                return _safe_json(
                    {
                        "error_type": "InvalidTermSheet",
                        "code": "REQUEST_TOO_LARGE",
                        "message": f"Request body exceeds {MAX_REQUEST_BYTES} byte limit",
                        "detail": f"Request body exceeds {MAX_REQUEST_BYTES} byte limit",
                        "details": {"max_bytes": MAX_REQUEST_BYTES},
                    },
                    status_code=413,
                )
        except ValueError:
            pass
    return await call_next(request)  # type: ignore[no-any-return]


@app.exception_handler(YubiPriceError)
async def _handle_domain_error(_request: Request, exc: YubiPriceError) -> Response:
    return _safe_json(
        {
            "error_type": type(exc).__name__,
            "code": exc.code,
            "message": exc.message,
            "detail": exc.message,
            "details": exc.context,
        },
        status_code=422,
    )


@app.exception_handler(RequestValidationError)
async def _handle_validation_error(_request: Request, exc: RequestValidationError) -> Response:
    errors_clean = json.loads(json.dumps(exc.errors(), default=str, allow_nan=False))
    return _safe_json(
        {
            "error_type": "InvalidTermSheet",
            "code": "INVALID_REQUEST",
            "message": "Invalid JSON or schema validation error",
            "detail": "Invalid JSON or schema validation error",
            "details": {"errors": errors_clean},
        },
        status_code=422,
    )


@app.exception_handler(Exception)
async def _handle_unexpected_error(_request: Request, _exc: Exception) -> Response:
    return _safe_json(
        {
            "error_type": "InternalError",
            "code": "INTERNAL_ERROR",
            "message": "Internal server error",
            "detail": "Internal server error",
            "details": {},
        },
        status_code=500,
    )


def _to_decimal(val: Any, name: str) -> Decimal:
    if isinstance(val, bool):
        raise InvalidPriceOrYield(f"{name} cannot be boolean")
    if isinstance(val, float) and not math.isfinite(val):
        raise InvalidPriceOrYield(f"Non-finite {name}")
    try:
        dec = val if isinstance(val, Decimal) else Decimal(str(val))
    except Exception as exc:  # noqa: BLE001
        raise InvalidPriceOrYield(f"Invalid numeric {name}: {val!r}") from exc
    if not dec.is_finite():
        raise InvalidPriceOrYield(f"Non-finite {name}")
    return dec


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    """Serve the self-contained offline UI directly from ``ui/index.html``."""
    html = _UI_PATH.read_text(encoding="utf-8")
    return HTMLResponse(content=html, status_code=200)


@app.get("/health")
def health() -> Response:
    """Report service health and active YAML convention registry."""
    reg = load_registry()
    return _safe_json(
        {
            "status": "ok",
            "version": "0.1.0",
            "service_mode": "local_unauthenticated_demo",
            "conventions": {
                "day_counts": list(reg.day_counts.keys()),
                "business_day_conventions": list(reg.business_day_conventions),
                "discounting_methods": list(reg.discounting_methods),
                "frequencies": dict(reg.frequencies),
                "calendars": list(reg.calendars.keys()),
            },
        }
    )


@app.get("/sample")
def sample_fixtures() -> Response:
    """Serve sample bond, portfolio, and order-book fixtures from ``data/sample/``."""
    bond = json.loads((_SAMPLE_DIR / "sample_bond.json").read_text(encoding="utf-8"))
    portfolio = json.loads((_SAMPLE_DIR / "sample_portfolio.json").read_text(encoding="utf-8"))
    order_book = json.loads((_SAMPLE_DIR / "sample_order_book.json").read_text(encoding="utf-8"))
    return _safe_json(
        {
            "sample_bond": bond,
            "sample_portfolio": portfolio,
            "sample_order_book": order_book,
        }
    )


@app.post("/price")
def post_price(req: PriceRequest) -> Response:
    """Price a single bond using the authoritative Decimal reference engine."""
    _assert_finite_request(req.bond)
    reg = load_registry()
    bond = BondTermSheet.model_validate(req.bond)
    yld = _to_decimal(req.yield_rate, "yield_rate")
    quote = price_bond(bond, req.settlement_date, yld, discounting=req.discounting, registry=reg)

    # Also compute Decimal present value per cash flow for clean table display
    from yubiprice.reference.engine import build_pricing_terms

    terms = build_pricing_terms(
        bond, req.settlement_date, discounting=req.discounting, registry=reg
    )
    ctx = reg.decimal_context()
    base = ctx.add(Decimal(1), ctx.divide(yld, Decimal(terms.frequency)))
    cf_rows = []
    for cf, exp in zip(quote.remaining_cashflows, terms.exponents, strict=True):
        df = ctx.divide(Decimal(1), decimal_power(base, exp, ctx))
        pv = ctx.multiply(cf.total, df)
        cf_rows.append(
            {
                "period_index": cf.period_index,
                "accrual_start": cf.accrual_start.isoformat(),
                "accrual_end": cf.accrual_end.isoformat(),
                "payment_date": cf.payment_date.isoformat(),
                "interest": str(cf.interest),
                "principal": str(cf.principal),
                "total": str(cf.total),
                "discount_exponent": str(exp),
                "present_value": str(pv.quantize(Decimal("0.000001"))),
            }
        )

    return _safe_json(
        {
            "bond_id": quote.bond_id,
            "settlement_date": quote.settlement_date.isoformat(),
            "yield_rate": str(quote.yield_rate),
            "discounting": quote.discounting,
            "dirty_price": str(quote.dirty_price),
            "clean_price": str(quote.clean_price),
            "accrued_interest": str(quote.accrued_interest),
            "rounded_clean_price": str(quote.rounded_clean_price),
            "first_period_fraction": (
                None if quote.first_period_fraction is None else str(quote.first_period_fraction)
            ),
            "remaining_cashflows": cf_rows,
        }
    )


@app.post("/yield")
def post_yield(req: YieldRequest) -> Response:
    """Invert clean or dirty price to YTM using the Decimal reference solver."""
    _assert_finite_request(req.bond)
    reg = load_registry()
    bond = BondTermSheet.model_validate(req.bond)
    target = _to_decimal(req.target_price, "target_price")
    res = yield_from_price(
        bond,
        req.settlement_date,
        target,
        price_type=req.price_type,
        discounting=req.discounting,
        registry=reg,
    )
    quote = price_bond(
        bond, req.settlement_date, res.yield_rate, discounting=req.discounting, registry=reg
    )
    return _safe_json(
        {
            "bond_id": res.bond_id,
            "settlement_date": res.settlement_date.isoformat(),
            "target_price": str(res.target_price),
            "price_type": res.price_type,
            "discounting": res.discounting,
            "yield_rate": str(res.yield_rate),
            "iterations": res.iterations,
            "residual": str(res.residual),
            "method": res.method,
            "dirty_price": str(quote.dirty_price),
            "clean_price": str(quote.clean_price),
            "accrued_interest": str(quote.accrued_interest),
        }
    )


@app.post("/risk")
def post_risk(req: PriceRequest) -> Response:
    """Compute exact Decimal duration, convexity, DV01, and optional Price-Yield curve."""
    _assert_finite_request(req.bond)
    reg = load_registry()
    bond = BondTermSheet.model_validate(req.bond)
    yld = _to_decimal(req.yield_rate, "yield_rate")
    rk = compute_risk(bond, req.settlement_date, yld, discounting=req.discounting, registry=reg)

    curve_points: list[dict[str, float]] = []
    if req.include_curve:
        freq = Decimal(bond.resolved_frequency(reg))
        min_y = -freq + Decimal("0.01")
        shifts = [
            Decimal("-0.04"),
            Decimal("-0.03"),
            Decimal("-0.02"),
            Decimal("-0.01"),
            Decimal("0"),
            Decimal("0.01"),
            Decimal("0.02"),
            Decimal("0.03"),
            Decimal("0.04"),
        ]
        for sh in shifts:
            y_pt = max(min_y, yld + sh)
            q_pt = price_bond(
                bond, req.settlement_date, y_pt, discounting=req.discounting, registry=reg
            )
            curve_points.append(
                {
                    "yield_rate": float(y_pt),
                    "clean_price": float(q_pt.clean_price),
                    "dirty_price": float(q_pt.dirty_price),
                }
            )

    return _safe_json(
        {
            "bond_id": rk.bond_id,
            "settlement_date": rk.settlement_date.isoformat(),
            "yield_rate": str(rk.yield_rate),
            "discounting": rk.discounting,
            "dirty_price": str(rk.dirty_price),
            "clean_price": str(rk.clean_price),
            "macaulay_duration": str(rk.macaulay_duration),
            "modified_duration": str(rk.modified_duration),
            "convexity": str(rk.convexity),
            "dv01": str(rk.dv01),
            "curve_points": curve_points,
        }
    )


@app.post("/batch")
def post_batch(req: BatchRequest) -> Response:
    """Price a bounded batch of bonds via vectorized engine with per-row error isolation."""
    _assert_finite_request(req.items)
    if len(req.items) > MAX_BATCH_SIZE:
        raise InvalidTermSheet(
            f"Batch size {len(req.items)} exceeds MAX_BATCH_SIZE={MAX_BATCH_SIZE}",
            context={"n_items": len(req.items), "max_batch_size": MAX_BATCH_SIZE},
        )
    bonds: list[Any] = []
    settles: list[Any] = []
    yields: list[Any] = []
    for item in req.items:
        bonds.append(item.get("bond"))
        settles.append(item.get("settlement_date"))
        yields.append(item.get("yield_rate"))

    res = price_batch(
        bonds,
        settles,
        yields,
        discounting=req.discounting,
        use_cache=req.use_cache,
        chunk_size=req.chunk_size,
    )
    rows: list[dict[str, Any]] = []
    for idx in range(res.total):
        if bool(res.ok_mask[idx]):
            rows.append(
                {
                    "index": idx,
                    "ok": True,
                    "dirty_price": float(res.dirty_price[idx]),
                    "clean_price": float(res.clean_price[idx]),
                    "accrued_interest": float(res.accrued_interest[idx]),
                    "macaulay_duration": float(res.macaulay_duration[idx]),
                    "modified_duration": float(res.modified_duration[idx]),
                    "convexity": float(res.convexity[idx]),
                    "dv01": float(res.dv01[idx]),
                }
            )
        else:
            err = res.errors[idx]
            rows.append(
                {
                    "index": idx,
                    "ok": False,
                    "error": {
                        "bond_id": err.bond_id,
                        "error_type": err.error_type,
                        "code": err.code,
                        "message": err.message,
                    },
                }
            )
    return _safe_json(
        {
            "total": res.total,
            "succeeded": res.succeeded,
            "failed": res.failed,
            "golden_hash": res.golden_hash(),
            "results": rows,
            "errors": {
                str(k): {
                    "index": v.index,
                    "bond_id": v.bond_id,
                    "error_type": v.error_type,
                    "code": v.code,
                    "message": v.message,
                }
                for k, v in res.errors.items()
            },
        }
    )


@app.post("/elasticity")
def post_elasticity(req: ElasticityRequest) -> Response:
    """Analyze primary-issue demand elasticity with seeded bootstrap CIs."""
    _assert_finite_request(req.orders)
    if req.bond is not None:
        _assert_finite_request(req.bond)
    pts = [OrderBookPoint.model_validate(row) for row in req.orders]
    bond = BondTermSheet.model_validate(req.bond) if req.bond is not None else None
    rep = analyze_order_book(
        pts,
        reference_price=req.reference_price,
        target_size=req.target_size,
        min_price=req.min_price,
        bond=bond,
        settlement_date=req.settlement_date,
        price_type=req.price_type,
        discounting=req.discounting,
        seed=req.seed,
        n_bootstrap=req.n_bootstrap,
    )
    return _safe_json(json.loads(rep.model_dump_json()))


@app.post("/curve-price")
def post_curve_price(req: CurvePriceRequest) -> Response:
    """Price a bond from a zero curve + spread or invert clean/dirty price to Z-spread."""
    _assert_finite_request(req.bond)
    _assert_finite_request(req.curve)
    if req.target_price is not None and req.spread is not None:
        raise InvalidPriceOrYield("Provide either target_price or spread, not both")

    reg = load_registry()
    try:
        bond = BondTermSheet.model_validate(req.bond)
    except ValidationError as exc:
        raise InvalidTermSheet(
            f"Invalid bond term sheet: {exc}", context={"errors": exc.errors()}
        ) from exc
    try:
        curve = ZeroCurve.model_validate(req.curve)
    except ValidationError as exc:
        raise InvalidCurve(
            f"Invalid curve specification: {exc}", context={"errors": exc.errors()}
        ) from exc

    if req.target_price is not None:
        target = _to_decimal(req.target_price, "target_price")
        res = z_spread_from_price(
            bond,
            req.settlement_date,
            curve,
            target,
            price_type=req.price_type,
            interpolation=req.interpolation,
            allow_flat_extrapolation=req.allow_flat_extrapolation,
            registry=reg,
        )
        return _safe_json(
            {
                "mode": "z_spread",
                "bond_id": res.bond_id,
                "curve_id": res.curve_id,
                "settlement_date": res.settlement_date.isoformat(),
                "interpolation": res.interpolation,
                "allow_flat_extrapolation": res.allow_flat_extrapolation,
                "target_price": str(res.target_price),
                "price_type": res.price_type,
                "z_spread": str(res.z_spread),
                "dirty_price": str(res.dirty_price),
                "clean_price": str(res.clean_price),
                "accrued_interest": str(res.accrued_interest),
                "iterations": res.iterations,
                "residual": str(res.residual),
                "method": res.method,
            }
        )

    spr = _to_decimal(req.spread, "spread") if req.spread is not None else Decimal(0)
    quote = price_from_curve(
        bond,
        req.settlement_date,
        curve,
        spr,
        interpolation=req.interpolation,
        allow_flat_extrapolation=req.allow_flat_extrapolation,
        registry=reg,
    )
    return _safe_json(
        {
            "mode": "price",
            "bond_id": quote.bond_id,
            "curve_id": quote.curve_id,
            "settlement_date": quote.settlement_date.isoformat(),
            "interpolation": quote.interpolation,
            "allow_flat_extrapolation": quote.allow_flat_extrapolation,
            "spread": str(quote.spread),
            "dirty_price": str(quote.dirty_price),
            "clean_price": str(quote.clean_price),
            "accrued_interest": str(quote.accrued_interest),
            "rounded_clean_price": str(quote.rounded_clean_price),
        }
    )


@app.post("/ytw")
def post_ytw(req: YieldToWorstRequest) -> Response:
    """Solve YTM, YTC/YTP per future exercise date, and holder Yield-to-Worst."""
    _assert_finite_request(req.bond)
    reg = load_registry()
    try:
        bond = BondTermSheet.model_validate(req.bond)
    except ValidationError as exc:
        raise InvalidTermSheet(
            f"Invalid bond term sheet: {exc}", context={"errors": exc.errors()}
        ) from exc
    target = _to_decimal(req.target_price, "target_price")
    res = yield_to_worst(
        bond,
        req.settlement_date,
        target,
        price_type=req.price_type,
        discounting=req.discounting,
        registry=reg,
    )
    return _safe_json(
        {
            "bond_id": res.bond_id,
            "settlement_date": res.settlement_date.isoformat(),
            "target_price": str(res.target_price),
            "price_type": res.price_type,
            "discounting": res.discounting,
            "ytm": str(res.ytm),
            "ytw": str(res.ytw),
            "binding_date": res.binding_date.isoformat(),
            "binding_type": res.binding_type,
            "optimal_put_yield": str(res.optimal_put_yield),
            "best_for_holder_date": res.best_for_holder_date.isoformat(),
            "best_for_holder_type": res.best_for_holder_type,
            "call_yields": [
                {
                    "date": c.exercise_date.isoformat(),
                    "redemption_price": str(c.redemption_price),
                    "yield_rate": str(c.yield_rate),
                    "iterations": c.iterations,
                }
                for c in res.call_yields
            ],
            "put_yields": [
                {
                    "date": p.exercise_date.isoformat(),
                    "redemption_price": str(p.redemption_price),
                    "yield_rate": str(p.yield_rate),
                    "iterations": p.iterations,
                }
                for p in res.put_yields
            ],
        }
    )


def main() -> None:
    """Run local development uvicorn bound strictly to ``127.0.0.1``."""
    uvicorn.run("yubiprice.api:app", host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    main()
