"""Business-day calendars and date-adjustment rules (Phase 1).

Loads holiday sets from CSV files configured in ``config/conventions.yaml`` and
implements ``Following``, ``Modified Following``, ``Preceding``, and
``Unadjusted`` conventions.
"""

from __future__ import annotations

import csv
import datetime as dt
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.errors import UnknownCalendar


@dataclass(frozen=True)
class BusinessCalendar:
    """Immutable business-day calendar backed by configured weekends and holiday CSV."""

    name: str
    weekend_days: frozenset[int]
    holidays: frozenset[dt.date]
    registry: ConventionRegistry

    def is_weekend(self, d: dt.date) -> bool:
        """Return True if ``d.weekday()`` is configured as a weekend day."""
        return d.weekday() in self.weekend_days

    def is_holiday(self, d: dt.date) -> bool:
        """Return True if ``d`` appears in the configured holiday table."""
        return d in self.holidays

    def is_business_day(self, d: dt.date) -> bool:
        """Return True if ``d`` is neither a weekend nor a holiday."""
        return not self.is_weekend(d) and not self.is_holiday(d)

    def _step_following(self, d: dt.date) -> dt.date:
        cur = d
        while not self.is_business_day(cur):
            cur += dt.timedelta(days=1)
        return cur

    def _step_preceding(self, d: dt.date) -> dt.date:
        cur = d
        while not self.is_business_day(cur):
            cur -= dt.timedelta(days=1)
        return cur

    def adjust(self, d: dt.date, bdc: str | None = None) -> dt.date:
        """Adjust ``d`` according to the named business-day convention."""
        rule = (
            self.registry.require_bdc(bdc)
            if bdc is not None
            else self.registry.defaults.business_day_convention
        )
        if rule == "Unadjusted":
            return d
        if rule == "Following":
            return self._step_following(d)
        if rule == "Preceding":
            return self._step_preceding(d)
        # Modified Following: roll forward unless crossing month boundary, then roll backward.
        fwd = self._step_following(d)
        if fwd.month != d.month or fwd.year != d.year:
            return self._step_preceding(d)
        return fwd

    def add_business_days(self, d: dt.date, offset: int) -> dt.date:
        """Shift ``d`` by ``offset`` business days (positive, zero, or negative)."""
        if offset == 0:
            return d
        step = 1 if offset > 0 else -1
        remaining = abs(offset)
        cur = d
        while remaining > 0:
            cur += dt.timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def settlement_date(
        self,
        trade_date: dt.date,
        lag_days: int | None = None,
        bdc: str = "Following",
    ) -> dt.date:
        """Compute settlement date from ``trade_date`` using configured settlement lag."""
        lag = self.registry.defaults.settlement_lag_days if lag_days is None else lag_days
        if lag < 0:
            raise ValueError("settlement lag_days must be non-negative")
        base = self.adjust(trade_date, bdc) if lag == 0 else trade_date
        return self.add_business_days(base, lag)


def _read_holidays_csv(path: Path, calendar_name: str) -> frozenset[dt.date]:
    if not path.exists():
        raise UnknownCalendar(
            f"Holiday CSV file not found for calendar {calendar_name!r}: {path}",
            context={"calendar": calendar_name, "path": str(path)},
        )
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    reader = csv.DictReader(lines)
    dates: set[dt.date] = set()
    for row in reader:
        row_cal = (row.get("calendar") or "").strip()
        if not row_cal or row_cal == calendar_name:
            dates.add(dt.date.fromisoformat(row["date"].strip()))
    return frozenset(dates)


@lru_cache(maxsize=16)
def _load_default_calendar(name: str, registry_path: Path) -> BusinessCalendar:
    reg = load_registry(registry_path if registry_path != load_registry().source_path else None)
    spec = reg.require_calendar(name)
    holidays = _read_holidays_csv(spec.file, name) if spec.file is not None else frozenset()
    return BusinessCalendar(
        name=name,
        weekend_days=frozenset(spec.weekend_days),
        holidays=holidays,
        registry=reg,
    )


def load_calendar(
    name: str | None = None,
    *,
    registry: ConventionRegistry | None = None,
) -> BusinessCalendar:
    """Load a ``BusinessCalendar`` registered in ``config/conventions.yaml``."""
    reg = registry if registry is not None else load_registry()
    cal_name = name if name is not None else reg.defaults.calendar
    if registry is None or registry is load_registry():
        return _load_default_calendar(cal_name, reg.source_path)
    spec = reg.require_calendar(cal_name)
    holidays = _read_holidays_csv(spec.file, cal_name) if spec.file is not None else frozenset()
    return BusinessCalendar(
        name=cal_name,
        weekend_days=frozenset(spec.weekend_days),
        holidays=holidays,
        registry=reg,
    )
