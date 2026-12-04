"""Batch pricing and yield-solving orchestrator with per-row error isolation (Phase 4).

Validates each row independently, isolates invalid or degenerate bonds into
structured ``BatchRowError`` payloads so one bad row never poisons a batch,
provides a deterministic SHA-256-keyed schedule cache (toggleable via
``use_cache`` for benchmarking), and executes valid rows through the vectorized
``float64`` engine in columnar NumPy layout.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np

from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.errors import (
    BatchRowError,
    InvalidPriceOrYield,
    InvalidTermSheet,
    NonConvergence,
    YubiPriceError,
)
from yubiprice.fast.engine import (
    BoolArray,
    FastTermData,
    FloatArray,
    PriceType,
    build_fast_terms,
    pack_batch_matrices,
    price_fast_matrices,
    solve_yield_fast_batch,
)
from yubiprice.instruments import BondTermSheet, DiscountingMethod, validate_term_sheet

_CACHE_MAX_SIZE = 200_000


@dataclass(frozen=True)
class BatchErrorRecord:
    """Structured diagnostic error for a single failed row in a batch."""

    index: int
    bond_id: str
    error_type: str
    code: str
    message: str
    context: dict[str, Any]

    @classmethod
    def from_exception(
        cls, index: int, bond_id: str, exc: YubiPriceError
    ) -> BatchErrorRecord:
        """Create a serializable row error record from a typed ``YubiPriceError``."""
        return cls(
            index=index,
            bond_id=bond_id,
            error_type=type(exc).__name__,
            code=exc.code,
            message=exc.message,
            context=exc.context,
        )


@dataclass(frozen=True)
class BatchPricingResult:
    """Columnar float64 pricing & risk outputs with sparse per-row error map."""

    total: int
    succeeded: int
    failed: int
    ok_mask: BoolArray
    dirty_price: FloatArray
    clean_price: FloatArray
    accrued_interest: FloatArray
    macaulay_duration: FloatArray
    modified_duration: FloatArray
    convexity: FloatArray
    dv01: FloatArray
    errors: dict[int, BatchErrorRecord]

    def golden_hash(self) -> str:
        """Compute deterministic SHA-256 fingerprint over all IEEE-754 output arrays & errors."""
        h = hashlib.sha256()
        h.update(self.ok_mask.tobytes())
        for arr in (
            self.dirty_price,
            self.clean_price,
            self.accrued_interest,
            self.macaulay_duration,
            self.modified_duration,
            self.convexity,
            self.dv01,
        ):
            h.update(arr.tobytes())
        for idx in sorted(self.errors):
            err = self.errors[idx]
            h.update(f"{idx}:{err.error_type}:{err.code}:{err.bond_id}".encode())
        return h.hexdigest()


@dataclass(frozen=True)
class BatchYieldResult:
    """Columnar float64 yield solver outputs with sparse per-row error map."""

    total: int
    succeeded: int
    failed: int
    ok_mask: BoolArray
    yield_rate: FloatArray
    errors: dict[int, BatchErrorRecord]


class _ScheduleCache:
    """Bounded deterministic LRU cache for precomputed ``FastTermData``."""

    def __init__(self, max_size: int = _CACHE_MAX_SIZE) -> None:
        self._max_size = max_size
        self._store: OrderedDict[tuple[str, str, str, str], FastTermData] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[str, str, str, str]) -> FastTermData | None:
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
            self.hits += 1
        else:
            self.misses += 1
        return val

    def put(self, key: tuple[str, str, str, str], val: FastTermData) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = val
        if len(self._store) > self._max_size:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._store)}


_GLOBAL_SCHEDULE_CACHE = _ScheduleCache()


def clear_schedule_cache() -> None:
    """Clear the global schedule cache and reset hit/miss counters."""
    _GLOBAL_SCHEDULE_CACHE.clear()


def get_schedule_cache_stats() -> dict[str, int]:
    """Return ``{'hits': int, 'misses': int, 'size': int}`` for benchmark reporting."""
    return _GLOBAL_SCHEDULE_CACHE.stats()


def term_sheet_hash(bond: BondTermSheet) -> str:
    """Compute a deterministic SHA-256 digest of a validated ``BondTermSheet``."""
    canonical = json.dumps(bond.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _extract_bond_id(raw: BondTermSheet | Mapping[str, Any], index: int) -> str:
    if isinstance(raw, BondTermSheet):
        return raw.bond_id
    if isinstance(raw, Mapping):
        bid = raw.get("bond_id")
        if isinstance(bid, str) and bid:
            return bid
    return f"ROW_{index}"


def _resolve_settlement_item(val: Any) -> dt.date:
    if isinstance(val, dt.datetime):
        return val.date()
    if isinstance(val, dt.date):
        return val
    if isinstance(val, str):
        try:
            return dt.date.fromisoformat(val)
        except ValueError as exc:
            raise InvalidTermSheet(f"Invalid settlement date string: {val!r}") from exc
    raise InvalidTermSheet(f"Invalid settlement date type: {type(val).__name__}")


def _resolve_scalar_f64(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise InvalidPriceOrYield(f"{name} cannot be boolean")
    try:
        if isinstance(val, Decimal):
            if not val.is_finite():
                raise InvalidPriceOrYield(f"Non-finite {name}: {val!r}")
            out = float(val)
        else:
            out = float(val)
    except (TypeError, ValueError) as exc:
        raise InvalidPriceOrYield(f"Invalid numeric {name}: {val!r}") from exc
    if not np.isfinite(out):
        raise InvalidPriceOrYield(f"Non-finite {name}: {val!r}")
    return out


def _get_or_build_terms(
    bond: BondTermSheet,
    settle: dt.date,
    discounting: DiscountingMethod | None,
    reg: ConventionRegistry,
    use_cache: bool,
) -> FastTermData:
    eff_disc = bond.resolved_discounting(reg, override=discounting)
    if not use_cache:
        return build_fast_terms(bond, settle, discounting=eff_disc, registry=reg)
    key = (term_sheet_hash(bond), settle.isoformat(), eff_disc, str(reg.source_path))
    cached = _GLOBAL_SCHEDULE_CACHE.get(key)
    if cached is not None:
        return cached
    terms = build_fast_terms(bond, settle, discounting=eff_disc, registry=reg)
    _GLOBAL_SCHEDULE_CACHE.put(key, terms)
    return terms


def _normalize_batch_inputs(
    term_sheets: Sequence[BondTermSheet | Mapping[str, Any]],
    settlement: dt.date | Sequence[dt.date],
    scalars: Sequence[float | Decimal | str | int] | FloatArray,
    scalar_label: str,
    chunk_size: int | None,
) -> tuple[int, Sequence[dt.date]]:
    """Validate batch lengths, settlement dates, and optional chunk_size."""
    if chunk_size is not None and (isinstance(chunk_size, bool) or chunk_size <= 0):
        raise InvalidTermSheet(
            f"chunk_size must be a positive integer, got {chunk_size!r}",
            context={"chunk_size": chunk_size},
        )
    n = len(term_sheets)
    if len(scalars) != n:
        raise InvalidTermSheet(
            f"Length mismatch: {n} term_sheets vs {len(scalars)} {scalar_label}",
            context={"n_bonds": n, f"n_{scalar_label}": len(scalars)},
        )
    if isinstance(settlement, dt.date):
        return n, [settlement] * n
    if len(settlement) != n:
        raise InvalidTermSheet(
            f"Length mismatch: {n} term_sheets vs {len(settlement)} settlement dates",
            context={"n_bonds": n, "n_settlements": len(settlement)},
        )
    return n, settlement


def price_batch(
    term_sheets: Sequence[BondTermSheet | Mapping[str, Any]],
    settlement: dt.date | Sequence[dt.date],
    yields: Sequence[float | Decimal | str | int] | FloatArray,
    *,
    discounting: DiscountingMethod | None = None,
    use_cache: bool = True,
    chunk_size: int | None = None,
    registry: ConventionRegistry | None = None,
) -> BatchPricingResult:
    """Price a batch of bonds via the vectorized fast engine with per-row error isolation."""
    n, settle_seq = _normalize_batch_inputs(
        term_sheets, settlement, yields, "yields", chunk_size
    )

    if n == 0:
        empty_f = np.zeros(0, dtype=np.float64)
        return BatchPricingResult(
            total=0,
            succeeded=0,
            failed=0,
            ok_mask=np.zeros(0, dtype=np.bool_),
            dirty_price=empty_f,
            clean_price=empty_f.copy(),
            accrued_interest=empty_f.copy(),
            macaulay_duration=empty_f.copy(),
            modified_duration=empty_f.copy(),
            convexity=empty_f.copy(),
            dv01=empty_f.copy(),
            errors={},
        )

    reg = registry if registry is not None else load_registry()
    if discounting is not None:
        reg.require_discounting(discounting)

    ok_mask = np.zeros(n, dtype=np.bool_)
    dirty_out = np.zeros(n, dtype=np.float64)
    clean_out = np.zeros(n, dtype=np.float64)
    ai_out = np.zeros(n, dtype=np.float64)
    mac_out = np.zeros(n, dtype=np.float64)
    mod_out = np.zeros(n, dtype=np.float64)
    conv_out = np.zeros(n, dtype=np.float64)
    dv01_out = np.zeros(n, dtype=np.float64)
    errors: dict[int, BatchErrorRecord] = {}
    succeeded = 0

    step = n if chunk_size is None else chunk_size
    for start in range(0, n, step):
        end = min(start + step, n)
        valid_indices: list[int] = []
        valid_terms: list[FastTermData] = []
        valid_yields: list[float] = []

        for i in range(start, end):
            raw_bond = term_sheets[i]
            bond_id = _extract_bond_id(raw_bond, i)
            try:
                bond = validate_term_sheet(raw_bond, registry=reg)
                settle_d = _resolve_settlement_item(settle_seq[i])
                y_val = _resolve_scalar_f64(yields[i], "yield")
                terms = _get_or_build_terms(bond, settle_d, discounting, reg, use_cache)
                if 1.0 + (y_val / terms.frequency) <= 0.0:
                    raise InvalidPriceOrYield(
                        f"Yield {y_val} violates compounding domain (1 + y/f > 0)",
                        context={"yield": y_val, "frequency": terms.frequency},
                    )
                valid_indices.append(i)
                valid_terms.append(terms)
                valid_yields.append(y_val)
            except YubiPriceError as exc:
                errors[i] = BatchErrorRecord.from_exception(i, bond_id, exc)
            except Exception as exc:  # noqa: BLE001 - isolate unexpected row errors safely
                wrapped = BatchRowError(f"Unexpected error on row {i}: {exc}")
                errors[i] = BatchErrorRecord.from_exception(i, bond_id, wrapped)

        if valid_terms:
            mat = pack_batch_matrices(valid_terms)
            y_arr = np.asarray(valid_yields, dtype=np.float64)
            fast_res = price_fast_matrices(mat, y_arr)
            idx_arr = np.asarray(valid_indices, dtype=np.intp)
            ok_mask[idx_arr] = True
            dirty_out[idx_arr] = fast_res.dirty_price
            clean_out[idx_arr] = fast_res.clean_price
            ai_out[idx_arr] = fast_res.accrued_interest
            mac_out[idx_arr] = fast_res.macaulay_duration
            mod_out[idx_arr] = fast_res.modified_duration
            conv_out[idx_arr] = fast_res.convexity
            dv01_out[idx_arr] = fast_res.dv01
            succeeded += len(valid_indices)

    return BatchPricingResult(
        total=n,
        succeeded=succeeded,
        failed=len(errors),
        ok_mask=ok_mask,
        dirty_price=dirty_out,
        clean_price=clean_out,
        accrued_interest=ai_out,
        macaulay_duration=mac_out,
        modified_duration=mod_out,
        convexity=conv_out,
        dv01=dv01_out,
        errors=errors,
    )


def yield_batch(
    term_sheets: Sequence[BondTermSheet | Mapping[str, Any]],
    settlement: dt.date | Sequence[dt.date],
    target_prices: Sequence[float | Decimal | str | int] | FloatArray,
    *,
    price_type: PriceType = "clean",
    discounting: DiscountingMethod | None = None,
    use_cache: bool = True,
    chunk_size: int | None = None,
    tol: float = 1e-12,
    registry: ConventionRegistry | None = None,
) -> BatchYieldResult:
    """Invert a batch of prices to yields via vectorized safeguarded Newton-bisection."""
    if price_type not in ("clean", "dirty"):
        raise InvalidPriceOrYield(f"price_type must be 'clean' or 'dirty', got {price_type!r}")
    n, settle_seq = _normalize_batch_inputs(
        term_sheets, settlement, target_prices, "target_prices", chunk_size
    )

    if n == 0:
        return BatchYieldResult(
            total=0,
            succeeded=0,
            failed=0,
            ok_mask=np.zeros(0, dtype=np.bool_),
            yield_rate=np.zeros(0, dtype=np.float64),
            errors={},
        )

    reg = registry if registry is not None else load_registry()
    if discounting is not None:
        reg.require_discounting(discounting)

    ok_mask = np.zeros(n, dtype=np.bool_)
    y_out = np.zeros(n, dtype=np.float64)
    errors: dict[int, BatchErrorRecord] = {}
    succeeded = 0

    step = n if chunk_size is None else chunk_size
    for start in range(0, n, step):
        end = min(start + step, n)
        valid_indices: list[int] = []
        valid_terms: list[FastTermData] = []
        valid_targets: list[float] = []

        for i in range(start, end):
            raw_bond = term_sheets[i]
            bond_id = _extract_bond_id(raw_bond, i)
            try:
                bond = validate_term_sheet(raw_bond, registry=reg)
                settle_d = _resolve_settlement_item(settle_seq[i])
                p_val = _resolve_scalar_f64(target_prices[i], "target_price")
                terms = _get_or_build_terms(bond, settle_d, discounting, reg, use_cache)
                if not terms.cashflows:
                    raise NonConvergence(
                        "Cannot solve yield on maturity date with zero remaining cash flows",
                        iterations=0,
                        residual=p_val,
                    )
                if all(e <= 0.0 for e in terms.exponents):
                    raise NonConvergence(
                        "Zero discount exponents under active day-count; yield is unidentifiable",
                        iterations=0,
                        residual=p_val,
                    )
                target_dirty = p_val + terms.accrued_interest if price_type == "clean" else p_val
                if target_dirty <= 0.0:
                    raise NonConvergence(
                        f"Target dirty price {target_dirty} is non-positive and unreachable",
                        iterations=0,
                        residual=target_dirty,
                    )
                valid_indices.append(i)
                valid_terms.append(terms)
                valid_targets.append(p_val)
            except YubiPriceError as exc:
                errors[i] = BatchErrorRecord.from_exception(i, bond_id, exc)
            except Exception as exc:  # noqa: BLE001
                wrapped = BatchRowError(f"Unexpected error on row {i}: {exc}")
                errors[i] = BatchErrorRecord.from_exception(i, bond_id, wrapped)

        if valid_terms:
            mat = pack_batch_matrices(valid_terms)
            p_arr = np.asarray(valid_targets, dtype=np.float64)
            solved = solve_yield_fast_batch(mat, p_arr, price_type=price_type, tol=tol)
            idx_arr = np.asarray(valid_indices, dtype=np.intp)
            ok_mask[idx_arr] = True
            y_out[idx_arr] = solved
            succeeded += len(valid_indices)

    return BatchYieldResult(
        total=n,
        succeeded=succeeded,
        failed=len(errors),
        ok_mask=ok_mask,
        yield_rate=y_out,
        errors=errors,
    )
