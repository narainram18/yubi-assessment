"""Adversarial and edge-case tests for Phase 1 conventions, calendars, and schedules."""

from __future__ import annotations

import datetime as dt
import decimal
from decimal import Decimal

import pytest

from yubiprice.calendar import load_calendar
from yubiprice.config import load_registry
from yubiprice.daycount import accrued_interest, year_fraction
from yubiprice.errors import SettlementAfterMaturity, SettlementBeforeIssue
from yubiprice.schedule import find_settlement_period, generate_schedule


def test_leap_year_2024_boundaries_act_act_isda() -> None:
    """ACT/ACT ISDA splits days accurately across 2024 leap and 2025 non-leap years."""
    reg = load_registry()
    # Full 2024 leap year: 366/366 == 1
    assert year_fraction(dt.date(2024, 1, 1), dt.date(2025, 1, 1), "ACT/ACT ISDA") == Decimal(1)
    # 2024-07-01 to 2025-07-01: 184 days in 2024 (366) + 181 days in 2025 (365)
    with decimal.localcontext(reg.decimal_context()):
        expected = Decimal(184) / Decimal(366) + Decimal(181) / Decimal(365)
        actual = year_fraction(
            dt.date(2024, 7, 1), dt.date(2025, 7, 1), "ACT/ACT ISDA", registry=reg
        )
        assert actual == expected


def test_thirty_360_us_feb_eom_and_day31_rules() -> None:
    """30/360 US matches ISDA/NASD Feb EOM rules while 30E/360 does not roll Feb EOM."""
    reg = load_registry()
    with decimal.localcontext(reg.decimal_context()):
        assert year_fraction(dt.date(2023, 2, 28), dt.date(2023, 3, 31), "30/360 US") == (
            Decimal(30) / Decimal(360)
        )
        assert year_fraction(dt.date(2024, 2, 29), dt.date(2024, 3, 31), "30/360 US") == (
            Decimal(30) / Decimal(360)
        )
        assert year_fraction(dt.date(2024, 2, 28), dt.date(2024, 3, 31), "30/360 US") == (
            Decimal(33) / Decimal(360)
        )
        assert year_fraction(dt.date(2023, 2, 28), dt.date(2023, 3, 31), "30E/360") == (
            Decimal(32) / Decimal(360)
        )


def test_month_end_holiday_modified_following_and_consecutive_block() -> None:
    """Month-end holiday rolls backward under Modified Following; consecutive blocks skipped."""
    cal = load_calendar("IN")
    # 2026-03-31 is Tuesday Mahavir Jayanti on March month-end
    assert cal.adjust(dt.date(2026, 3, 31), "Following") == dt.date(2026, 4, 1)
    assert cal.adjust(dt.date(2026, 3, 31), "Modified Following") == dt.date(2026, 3, 30)
    # 2025-10-21 (Tue) & 2025-10-22 (Wed) consecutive Diwali holidays
    assert cal.adjust(dt.date(2025, 10, 21), "Following") == dt.date(2025, 10, 23)
    assert cal.adjust(dt.date(2025, 10, 22), "Preceding") == dt.date(2025, 10, 20)


def test_short_and_long_first_stub_schedules_and_accrued() -> None:
    """Short/long first stubs build valid ICMA notional grids; long-stub AI can exceed regular C."""
    short_sched = generate_schedule(
        dt.date(2024, 3, 15),
        dt.date(2026, 7, 15),
        frequency=2,
        bdc="Unadjusted",
        calendar_name="NONE",
        stub_type="short_first",
    )
    assert [p.accrual_end for p in short_sched] == [
        dt.date(2024, 7, 15),
        dt.date(2025, 1, 15),
        dt.date(2025, 7, 15),
        dt.date(2026, 1, 15),
        dt.date(2026, 7, 15),
    ]
    assert short_sched[0].is_stub is True
    assert short_sched[0].stub_type == "short_first"
    assert short_sched[0].ref_start == dt.date(2024, 1, 15)
    assert short_sched[0].ref_end == dt.date(2024, 7, 15)

    long_sched = generate_schedule(
        dt.date(2024, 1, 15),
        dt.date(2026, 10, 15),
        frequency=2,
        bdc="Unadjusted",
        calendar_name="NONE",
        stub_type="long_first",
    )
    assert [p.accrual_end for p in long_sched] == [
        dt.date(2024, 10, 15),
        dt.date(2025, 4, 15),
        dt.date(2025, 10, 15),
        dt.date(2026, 4, 15),
        dt.date(2026, 10, 15),
    ]
    assert long_sched[0].is_stub is True
    assert long_sched[0].stub_type == "long_first"

    # Near end of a 9-month long stub, AI exceeds regular 6-month coupon C = 40, but <= stub coupon
    ai_long = accrued_interest(
        Decimal("1000"),
        Decimal("0.08"),
        long_sched[0].accrual_start,
        dt.date(2024, 10, 1),
        "ACT/ACT ICMA",
        ref_start=long_sched[0].ref_start,
        ref_end=long_sched[0].ref_end,
        frequency=2,
    )
    assert ai_long > Decimal("40")


def test_find_settlement_period_boundaries() -> None:
    """Settlement before issue or after maturity raises typed exceptions."""
    sched = generate_schedule(
        dt.date(2024, 1, 15),
        dt.date(2025, 1, 15),
        frequency=2,
        bdc="Unadjusted",
        calendar_name="NONE",
    )
    with pytest.raises(SettlementBeforeIssue):
        find_settlement_period(sched, dt.date(2024, 1, 14))
    with pytest.raises(SettlementAfterMaturity):
        find_settlement_period(sched, dt.date(2025, 1, 16))
    # Exact maturity date maps to final period
    idx, period = find_settlement_period(sched, dt.date(2025, 1, 15))
    assert idx == 1
    assert period.accrual_end == dt.date(2025, 1, 15)
