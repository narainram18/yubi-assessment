"""Convention registry loader for yubiprice.

Loads day-count, business-day, frequency, calendar, settlement-lag, and
rounding specifications from ``config/conventions.yaml`` so conventions live
in data rather than hardcoded logic.
"""

from __future__ import annotations

import decimal
import itertools
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from yubiprice.errors import UnknownCalendar, UnknownConvention

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "conventions.yaml"
_DEFAULT_CONFIG_RESOLVED = DEFAULT_CONFIG_PATH.resolve()
_REGISTRY_ID_COUNTER = itertools.count(1)


def _next_registry_id() -> int:
    return next(_REGISTRY_ID_COUNTER)

_ROUNDING_MODES: dict[str, str] = {
    "ROUND_HALF_UP": decimal.ROUND_HALF_UP,
    "ROUND_HALF_EVEN": decimal.ROUND_HALF_EVEN,
    "ROUND_HALF_DOWN": decimal.ROUND_HALF_DOWN,
    "ROUND_UP": decimal.ROUND_UP,
    "ROUND_DOWN": decimal.ROUND_DOWN,
    "ROUND_CEILING": decimal.ROUND_CEILING,
    "ROUND_FLOOR": decimal.ROUND_FLOOR,
}


@dataclass(frozen=True)
class RoundingConfig:
    """Rounding precision and Decimal rounding mode for prices and cash amounts."""

    price_decimals: int
    consideration_decimals: int
    mode: str

    @property
    def decimal_mode(self) -> str:
        """Return the ``decimal`` module rounding mode constant."""
        if self.mode not in _ROUNDING_MODES:
            raise UnknownConvention(
                f"Unknown rounding mode: {self.mode!r}",
                context={"mode": self.mode, "supported": sorted(_ROUNDING_MODES)},
            )
        return _ROUNDING_MODES[self.mode]


@dataclass(frozen=True)
class DefaultsConfig:
    """Default market conventions resolved from the registry."""

    day_count: str
    business_day_convention: str
    calendar: str
    frequency: str
    settlement_lag_days: int
    end_of_month: bool
    discounting: str
    decimal_precision: int
    rounding: RoundingConfig


@dataclass(frozen=True)
class DayCountSpec:
    """Day-count convention metadata."""

    name: str
    description: str
    year_basis: int | None


@dataclass(frozen=True)
class CalendarSpec:
    """Holiday calendar metadata and weekend definition."""

    name: str
    file: Path | None
    weekend_days: tuple[int, ...]


@dataclass(frozen=True)
class ConventionRegistry:
    """Immutable convention registry parsed from ``config/conventions.yaml``."""

    source_path: Path
    version: int
    defaults: DefaultsConfig
    day_counts: dict[str, DayCountSpec]
    business_day_conventions: tuple[str, ...]
    discounting_methods: tuple[str, ...]
    frequencies: dict[str, int]
    calendars: dict[str, CalendarSpec]
    instance_id: int = field(default_factory=_next_registry_id, compare=False, repr=False)

    def decimal_context(self) -> decimal.Context:
        """Return an explicit high-precision ``decimal.Context`` for reference math."""
        return decimal.Context(
            prec=self.defaults.decimal_precision,
            rounding=self.defaults.rounding.decimal_mode,
        )

    def require_day_count(self, name: str) -> DayCountSpec:
        """Validate and return a day-count specification, else raise ``UnknownConvention``."""
        spec = self.day_counts.get(name)
        if spec is None:
            raise UnknownConvention(
                f"Unknown day-count convention: {name!r}",
                context={"day_count": name, "supported": sorted(self.day_counts)},
            )
        return spec

    def require_bdc(self, name: str) -> str:
        """Validate a business-day convention name, else raise ``UnknownConvention``."""
        if name not in self.business_day_conventions:
            raise UnknownConvention(
                f"Unknown business-day convention: {name!r}",
                context={"bdc": name, "supported": list(self.business_day_conventions)},
            )
        return name

    def require_discounting(self, name: str) -> str:
        """Validate a discounting method name, else raise ``UnknownConvention``."""
        if name not in self.discounting_methods:
            raise UnknownConvention(
                f"Unknown discounting method: {name!r}",
                context={"discounting": name, "supported": list(self.discounting_methods)},
            )
        return name

    def resolve_frequency(self, freq: str | int) -> int:
        """Resolve a named or integer payment frequency to payments per year."""
        if isinstance(freq, int) and not isinstance(freq, bool):
            if freq in self.frequencies.values():
                return freq
            raise UnknownConvention(
                f"Unsupported coupon frequency: {freq}",
                context={"frequency": freq, "supported": dict(self.frequencies)},
            )
        if isinstance(freq, str):
            key = freq.strip().upper()
            if key in self.frequencies:
                return self.frequencies[key]
        raise UnknownConvention(
            f"Unknown coupon frequency: {freq!r}",
            context={"frequency": freq, "supported": dict(self.frequencies)},
        )

    def require_calendar(self, name: str) -> CalendarSpec:
        """Validate and return a calendar specification, else raise ``UnknownCalendar``."""
        spec = self.calendars.get(name)
        if spec is None:
            raise UnknownCalendar(
                f"Unknown calendar: {name!r}",
                context={"calendar": name, "supported": sorted(self.calendars)},
            )
        return spec

    def require_rounding_mode(self, mode: str) -> str:
        """Validate a rounding mode name and return its ``decimal`` constant."""
        if mode not in _ROUNDING_MODES:
            raise UnknownConvention(
                f"Unknown rounding mode: {mode!r}",
                context={"mode": mode, "supported": sorted(_ROUNDING_MODES)},
            )
        return _ROUNDING_MODES[mode]


def _parse_registry(raw: dict[str, Any], source_path: Path) -> ConventionRegistry:
    base_dir = source_path.parent

    d_raw = raw["defaults"]
    r_raw = d_raw["rounding"]
    rounding = RoundingConfig(
        price_decimals=int(r_raw["price_decimals"]),
        consideration_decimals=int(r_raw["consideration_decimals"]),
        mode=str(r_raw["mode"]),
    )
    # Validate rounding mode eagerly.
    _ = rounding.decimal_mode

    defaults = DefaultsConfig(
        day_count=str(d_raw["day_count"]),
        business_day_convention=str(d_raw["business_day_convention"]),
        calendar=str(d_raw["calendar"]),
        frequency=str(d_raw["frequency"]),
        settlement_lag_days=int(d_raw["settlement_lag_days"]),
        end_of_month=bool(d_raw["end_of_month"]),
        discounting=str(d_raw.get("discounting", "street_periodic")),
        decimal_precision=int(d_raw["decimal_precision"]),
        rounding=rounding,
    )

    day_counts: dict[str, DayCountSpec] = {}
    for name, item in raw["day_counts"].items():
        yb = item.get("year_basis")
        day_counts[str(name)] = DayCountSpec(
            name=str(name),
            description=str(item.get("description", "")),
            year_basis=int(yb) if yb is not None else None,
        )

    bdcs = tuple(str(x) for x in raw["business_day_conventions"])
    discounting_methods = tuple(
        str(x) for x in raw.get("discounting_methods", ["street_periodic", "yearfrac_compounded"])
    )
    frequencies = {str(k).upper(): int(v) for k, v in raw["frequencies"].items()}

    calendars: dict[str, CalendarSpec] = {}
    for name, item in raw["calendars"].items():
        rel_file = item.get("file")
        cal_path = (base_dir / str(rel_file)).resolve() if rel_file else None
        weekend_days = tuple(int(w) for w in item.get("weekend_days", []))
        calendars[str(name)] = CalendarSpec(
            name=str(name),
            file=cal_path,
            weekend_days=weekend_days,
        )

    registry = ConventionRegistry(
        source_path=source_path,
        version=int(raw["version"]),
        defaults=defaults,
        day_counts=day_counts,
        business_day_conventions=bdcs,
        discounting_methods=discounting_methods,
        frequencies=frequencies,
        calendars=calendars,
    )
    # Ensure defaults reference valid registry entries.
    registry.require_day_count(defaults.day_count)
    registry.require_bdc(defaults.business_day_convention)
    registry.require_discounting(defaults.discounting)
    registry.resolve_frequency(defaults.frequency)
    registry.require_calendar(defaults.calendar)
    return registry


@lru_cache(maxsize=8)
def _load_cached(resolved_path: Path, mtime_ns: int) -> ConventionRegistry:
    del mtime_ns
    data = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise UnknownConvention(
            f"Malformed conventions registry at {resolved_path}",
            context={"path": str(resolved_path)},
        )
    return _parse_registry(data, resolved_path)


def load_registry(path: Path | str | None = None) -> ConventionRegistry:
    """Load the convention registry from ``config/conventions.yaml`` or a custom path."""
    if path is None:
        mtime_ns = _DEFAULT_CONFIG_RESOLVED.stat().st_mtime_ns
        return _load_cached(_DEFAULT_CONFIG_RESOLVED, mtime_ns)
    target = Path(path).resolve()
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise UnknownConvention(
            f"Malformed conventions registry at {target}",
            context={"path": str(target)},
        )
    return _parse_registry(data, target)
