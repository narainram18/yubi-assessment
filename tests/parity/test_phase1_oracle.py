"""Oracle parity tests for Phase 1 day counts, BDCs, and schedules."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubiprice.calendar import load_calendar
from yubiprice.daycount import year_fraction
from yubiprice.schedule import generate_schedule


def _load_oracle(repo_root: Path) -> dict[str, object]:
    path = repo_root / "data" / "oracle" / "daycount_schedule_oracle.json"
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_daycount_matches_committed_quantlib_oracle(repo_root: Path) -> None:
    """All 68 day-count oracle fixtures match QuantLib within 1e-12."""
    oracle = _load_oracle(repo_root)
    cases = oracle["day_count_cases"]
    assert isinstance(cases, list)
    for case in cases:
        start = dt.date.fromisoformat(case["start"])
        end = dt.date.fromisoformat(case["end"])
        ref_start = (
            dt.date.fromisoformat(case["ref_start"])
            if "ref_start" in case
            else (
                dt.date.fromisoformat(case["first_coupon_date"])
                if "first_coupon_date" in case
                else None
            )
        )
        ref_end = (
            dt.date.fromisoformat(case["ref_end"])
            if "ref_end" in case
            else (
                dt.date.fromisoformat(case["first_coupon_date"])
                if "first_coupon_date" in case
                else None
            )
        )
        # For explicit stub cases generated via schedule, first_coupon_date anchors notional grid
        if "first_coupon_date" in case and "ref_start" not in case:
            ref_start = None
            ref_end = dt.date.fromisoformat(case["first_coupon_date"])

        yf = float(
            year_fraction(
                start,
                end,
                case["convention"],
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=case["frequency"],
            )
        )
        assert abs(yf - case["year_fraction"]) < 1e-12, f"Mismatch on {case['id']}"


def test_bdc_matches_committed_quantlib_oracle(repo_root: Path) -> None:
    """All 28 BDC adjustments against the sample IN calendar match QuantLib."""
    oracle = _load_oracle(repo_root)
    cases = oracle["bdc_cases"]
    assert isinstance(cases, list)
    cal = load_calendar("IN")
    for case in cases:
        d = dt.date.fromisoformat(case["date"])
        adj = cal.adjust(d, case["bdc"])
        assert adj.isoformat() == case["adjusted_date"], f"BDC mismatch on {case}"


def test_schedules_match_committed_quantlib_oracle(repo_root: Path) -> None:
    """All 5 schedule oracle fixtures match QuantLib accrual and payment dates."""
    oracle = _load_oracle(repo_root)
    cases = oracle["schedule_cases"]
    assert isinstance(cases, list)
    for case in cases:
        first_cpn = (
            dt.date.fromisoformat(case["first_coupon_date"])
            if case["first_coupon_date"]
            else None
        )
        sched = generate_schedule(
            dt.date.fromisoformat(case["issue_date"]),
            dt.date.fromisoformat(case["maturity_date"]),
            frequency=case["frequency"],
            bdc=case["bdc"],
            calendar_name=case["calendar"],
            eom=case["eom"],
            first_coupon_date=first_cpn,
        )
        accrual_dates = [sched[0].accrual_start.isoformat()] + [
            p.accrual_end.isoformat() for p in sched
        ]
        payment_dates = [p.payment_date.isoformat() for p in sched]
        assert accrual_dates == case["accrual_dates"], f"Accrual mismatch on {case['id']}"
        assert payment_dates == case["payment_dates"], f"Payment mismatch on {case['id']}"


@pytest.mark.oracle_live
@given(
    start=st.dates(min_value=dt.date(2015, 1, 1), max_value=dt.date(2030, 12, 31)),
    span_days=st.integers(min_value=0, max_value=1500),
    convention=st.sampled_from(("30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA")),
)
@settings(max_examples=100)
def test_live_quantlib_daycount_parity(start: dt.date, span_days: int, convention: str) -> None:
    """Live QuantLib oracle comparison (automatically skipped when QuantLib is absent)."""
    import QuantLib as ql  # type: ignore[import-untyped]

    end = start + dt.timedelta(days=span_days)
    dc_map = {
        "30/360 US": ql.Thirty360(ql.Thirty360.USA),
        "30E/360": ql.Thirty360(ql.Thirty360.European),
        "ACT/360": ql.Actual360(),
        "ACT/365F": ql.Actual365Fixed(),
        "ACT/ACT ISDA": ql.ActualActual(ql.ActualActual.ISDA),
    }
    ql_dc = dc_map[convention]
    ql_yf = ql_dc.yearFraction(
        ql.Date(start.day, start.month, start.year),
        ql.Date(end.day, end.month, end.year),
    )
    ours = float(year_fraction(start, end, convention))
    assert abs(ours - ql_yf) < 1e-12
