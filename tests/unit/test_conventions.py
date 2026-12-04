"""Unit tests for config registry, day-count fractions, calendars, and schedules."""

from __future__ import annotations

import datetime as dt
import decimal
from decimal import Decimal
from pathlib import Path

import pytest

from yubiprice.calendar import load_calendar
from yubiprice.config import load_registry
from yubiprice.daycount import accrued_interest, year_fraction
from yubiprice.errors import (
    InvalidSchedule,
    InvalidTermSheet,
    UnknownCalendar,
    UnknownConvention,
)
from yubiprice.schedule import add_months, generate_schedule


def test_registry_loads_defaults_and_rejects_unknown(tmp_path: Path) -> None:
    """Registry loads conventions.yaml defaults and supports live config overrides."""
    reg = load_registry()
    assert reg.defaults.day_count == "ACT/ACT ICMA"
    assert reg.defaults.settlement_lag_days == 1
    assert reg.resolve_frequency("QUARTERLY") == 4
    assert reg.resolve_frequency(2) == 2

    with pytest.raises(UnknownConvention):
        reg.require_day_count("30/365 MAGIC")
    with pytest.raises(UnknownConvention):
        reg.require_bdc("Nearest")
    with pytest.raises(UnknownConvention):
        reg.resolve_frequency(3)
    with pytest.raises(UnknownCalendar):
        reg.require_calendar("MARS")

    custom_cfg = tmp_path / "conventions.yaml"
    custom_cfg.write_text(
        """
version: 1
defaults:
  day_count: "ACT/360"
  business_day_convention: "Following"
  calendar: "NONE"
  frequency: "QUARTERLY"
  settlement_lag_days: 2
  end_of_month: false
  decimal_precision: 40
  rounding:
    price_decimals: 6
    consideration_decimals: 2
    mode: "ROUND_HALF_EVEN"
day_counts:
  "ACT/360":
    description: "Actual/360"
    year_basis: 360
business_day_conventions:
  - "Following"
frequencies:
  QUARTERLY: 4
calendars:
  NONE:
    file: null
    weekend_days: []
""",
        encoding="utf-8",
    )
    custom_reg = load_registry(custom_cfg)
    assert custom_reg.defaults.day_count == "ACT/360"
    assert custom_reg.defaults.settlement_lag_days == 2
    assert custom_reg.defaults.rounding.price_decimals == 6
    sched = generate_schedule(
        dt.date(2025, 1, 15),
        dt.date(2026, 1, 15),
        registry=custom_reg,
    )
    assert len(sched) == 4


@pytest.mark.container
def test_daycount_returns_exact_decimal_and_rejects_inverted_dates() -> None:
    """Day-count returns Decimal (never float) and rejects end < start."""
    reg = load_registry()
    yf = year_fraction(dt.date(2025, 1, 1), dt.date(2025, 7, 1), "ACT/365F", registry=reg)
    assert isinstance(yf, Decimal)
    with decimal.localcontext(reg.decimal_context()):
        assert yf == Decimal(181) / Decimal(365)

    assert year_fraction(dt.date(2025, 3, 1), dt.date(2025, 3, 1), "ACT/360") == Decimal(0)

    with pytest.raises(InvalidSchedule):
        year_fraction(dt.date(2025, 5, 1), dt.date(2025, 4, 1), "ACT/365F")


@pytest.mark.container
def test_accrued_interest_uses_year_frac_formula() -> None:
    """Accrued interest follows AI = F * c * YearFrac(p, s) under active convention."""
    reg = load_registry()
    # ACT/365F over 90 days on 1000 face, 8% coupon => 1000 * 0.08 * (90/365)
    ai = accrued_interest(
        Decimal("1000"),
        Decimal("0.08"),
        dt.date(2025, 1, 1),
        dt.date(2025, 4, 1),
        "ACT/365F",
        registry=reg,
    )
    with decimal.localcontext(reg.decimal_context()):
        expected = Decimal("1000") * Decimal("0.08") * (Decimal(90) / Decimal(365))
        assert abs(ai - expected) < Decimal("1e-40")


@pytest.mark.container
def test_calendar_business_days_and_settlement_lag() -> None:
    """Calendar detects weekends and sample IN holidays and shifts T+n properly."""
    cal = load_calendar("IN")
    assert not cal.is_business_day(dt.date(2026, 1, 26))  # Republic Day (Mon)
    assert not cal.is_business_day(dt.date(2026, 1, 25))  # Sunday
    assert cal.is_business_day(dt.date(2026, 1, 27))
    # Friday 2025-03-14 is Holi, Sat/Sun follow -> T+1 from Thu 2025-03-13 is Mon 2025-03-17
    assert cal.add_business_days(dt.date(2025, 3, 13), 1) == dt.date(2025, 3, 17)
    assert cal.settlement_date(dt.date(2025, 3, 13)) == dt.date(2025, 3, 17)


def test_schedule_add_months_and_validation() -> None:
    """EOM preservation and invalid term-sheet dates behave cleanly."""
    assert add_months(dt.date(2024, 2, 29), 12, eom=True) == dt.date(2025, 2, 28)
    assert add_months(dt.date(2023, 2, 28), 12, eom=True) == dt.date(2024, 2, 29)
    assert add_months(dt.date(2023, 2, 28), 12, eom=False) == dt.date(2024, 2, 28)

    with pytest.raises(InvalidTermSheet):
        generate_schedule(dt.date(2026, 1, 1), dt.date(2026, 1, 1))
    with pytest.raises(InvalidTermSheet):
        generate_schedule(
            dt.date(2024, 1, 15),
            dt.date(2026, 1, 15),
            first_coupon_date=dt.date(2024, 1, 15),
        )
