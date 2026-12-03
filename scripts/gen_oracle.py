"""Dev-only oracle fixture generator using QuantLib.

Generates committed JSON fixtures in ``data/oracle/daycount_schedule_oracle.json``
and hand-checkable CSV cases in ``data/oracle/excel_check_cases.csv`` so the
Docker test container can verify oracle parity without installing QuantLib.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

import QuantLib as ql  # type: ignore[import-untyped]

REPO_ROOT = Path(__file__).resolve().parent.parent
HOLIDAYS_CSV = REPO_ROOT / "config" / "calendars" / "in_holidays.csv"
ORACLE_DIR = REPO_ROOT / "data" / "oracle"


def _to_ql_date(d: dt.date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _to_iso(d: ql.Date) -> str:
    return dt.date(d.year(), d.month(), d.dayOfMonth()).isoformat()


def _load_sample_in_calendar() -> tuple[ql.BespokeCalendar, list[str]]:
    cal = ql.BespokeCalendar("IN_SAMPLE")
    cal.addWeekend(ql.Saturday)
    cal.addWeekend(ql.Sunday)
    holiday_isos: list[str] = []
    with HOLIDAYS_CSV.open("r", encoding="utf-8", newline="") as f:
        lines = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    for row in reader:
        if row.get("calendar", "").strip() == "IN":
            d = dt.date.fromisoformat(row["date"].strip())
            cal.addHoliday(_to_ql_date(d))
            holiday_isos.append(d.isoformat())
    return cal, sorted(holiday_isos)


def _ql_day_count(name: str, schedule: ql.Schedule | None = None) -> ql.DayCounter:
    if name == "30/360 US":
        return ql.Thirty360(ql.Thirty360.USA)
    if name == "30E/360":
        return ql.Thirty360(ql.Thirty360.European)
    if name == "ACT/360":
        return ql.Actual360()
    if name == "ACT/365F":
        return ql.Actual365Fixed()
    if name == "ACT/ACT ISDA":
        return ql.ActualActual(ql.ActualActual.ISDA)
    if name == "ACT/ACT ICMA":
        if schedule is not None:
            return ql.ActualActual(ql.ActualActual.ISMA, schedule)
        return ql.ActualActual(ql.ActualActual.ISMA)
    raise ValueError(f"Unsupported day count: {name}")


def _ql_bdc(name: str) -> int:
    mapping = {
        "Following": ql.Following,
        "Modified Following": ql.ModifiedFollowing,
        "Preceding": ql.Preceding,
        "Unadjusted": ql.Unadjusted,
    }
    return int(mapping[name])


def _ql_freq(freq: int) -> int:
    mapping = {
        1: ql.Annual,
        2: ql.Semiannual,
        4: ql.Quarterly,
        12: ql.Monthly,
    }
    return int(mapping[freq])


def build_daycount_cases() -> list[dict[str, Any]]:
    """Generate day-count oracle values across all 6 conventions and edge cases."""
    cases: list[dict[str, Any]] = []
    pairs = [
        ("regular_semi", "2025-01-15", "2025-07-15", "2025-01-15", "2025-07-15", 2),
        ("partial_semi", "2025-01-15", "2025-04-10", "2025-01-15", "2025-07-15", 2),
        ("leap_full_year", "2024-01-01", "2025-01-01", "2024-01-01", "2025-01-01", 1),
        ("leap_cross_midyear", "2024-07-01", "2025-07-01", "2024-07-01", "2025-07-01", 1),
        ("feb28_to_mar31_nonleap", "2023-02-28", "2023-03-31", "2023-02-28", "2023-03-31", 12),
        ("feb29_to_mar31_leap", "2024-02-29", "2024-03-31", "2024-02-28", "2024-03-31", 12),
        ("feb28_to_mar31_leap_noneom", "2024-02-28", "2024-03-31", "2024-02-28", "2024-03-31", 12),
        ("jan31_to_feb28_nonleap", "2023-01-31", "2023-02-28", "2023-01-31", "2023-02-28", 12),
        ("jan31_to_feb29_leap", "2024-01-31", "2024-02-29", "2024-01-31", "2024-02-29", 12),
        ("day31_to_day31", "2025-01-31", "2025-07-31", "2025-01-31", "2025-07-31", 2),
        ("zero_length", "2025-06-15", "2025-06-15", "2025-01-15", "2025-07-15", 2),
    ]

    for label, start_s, end_s, ref_s, ref_e, freq in pairs:
        d1 = _to_ql_date(dt.date.fromisoformat(start_s))
        d2 = _to_ql_date(dt.date.fromisoformat(end_s))
        r1 = _to_ql_date(dt.date.fromisoformat(ref_s))
        r2 = _to_ql_date(dt.date.fromisoformat(ref_e))
        for dc_name in (
            "30/360 US",
            "30E/360",
            "ACT/360",
            "ACT/365F",
            "ACT/ACT ISDA",
            "ACT/ACT ICMA",
        ):
            dc = _ql_day_count(dc_name)
            if dc_name == "ACT/ACT ICMA":
                yf = dc.yearFraction(d1, d2, r1, r2)
            else:
                yf = dc.yearFraction(d1, d2)
            cases.append(
                {
                    "id": f"{label}__{dc_name}",
                    "convention": dc_name,
                    "start": start_s,
                    "end": end_s,
                    "ref_start": ref_s,
                    "ref_end": ref_e,
                    "frequency": freq,
                    "year_fraction": float(yf),
                }
            )

    # Explicit ICMA short & long first stub cases via Schedule
    stub_specs = [
        (
            "icma_short_stub",
            "2024-03-15",
            "2025-07-15",
            "2024-07-15",
            "2024-03-15",
            "2024-07-15",
            2,
        ),
        (
            "icma_long_stub",
            "2024-01-15",
            "2025-10-15",
            "2024-10-15",
            "2024-01-15",
            "2024-10-15",
            2,
        ),
    ]
    for label, issue_s, mat_s, first_s, q_s, q_e, freq in stub_specs:
        sched = ql.Schedule(
            _to_ql_date(dt.date.fromisoformat(issue_s)),
            _to_ql_date(dt.date.fromisoformat(mat_s)),
            ql.Period(_ql_freq(freq)),
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            True,
            _to_ql_date(dt.date.fromisoformat(first_s)),
        )
        dc = _ql_day_count("ACT/ACT ICMA", sched)
        yf = dc.yearFraction(
            _to_ql_date(dt.date.fromisoformat(q_s)),
            _to_ql_date(dt.date.fromisoformat(q_e)),
        )
        cases.append(
            {
                "id": f"{label}__ACT/ACT ICMA",
                "convention": "ACT/ACT ICMA",
                "start": q_s,
                "end": q_e,
                "issue_date": issue_s,
                "maturity_date": mat_s,
                "first_coupon_date": first_s,
                "frequency": freq,
                "year_fraction": float(yf),
            }
        )
    return cases


def build_bdc_cases(cal: ql.BespokeCalendar) -> list[dict[str, Any]]:
    """Generate business-day adjustment oracle cases against the sample IN calendar."""
    dates = [
        "2025-01-26",  # Sunday + Republic Day
        "2025-03-14",  # Friday Holi -> weekend follows
        "2025-05-31",  # Saturday month-end -> Modified Following rolls backward
        "2026-03-31",  # Tuesday Mahavir Jayanti on month-end -> Modified Following rolls back
        "2026-08-15",  # Saturday Independence Day
        "2026-10-02",  # Friday Gandhi Jayanti -> Sat/Sun follow
        "2026-10-20",  # Tuesday Dussehra
    ]
    cases: list[dict[str, Any]] = []
    for d_s in dates:
        qd = _to_ql_date(dt.date.fromisoformat(d_s))
        for bdc_name in ("Following", "Modified Following", "Preceding", "Unadjusted"):
            adj = cal.adjust(qd, _ql_bdc(bdc_name))
            cases.append(
                {
                    "date": d_s,
                    "calendar": "IN",
                    "bdc": bdc_name,
                    "adjusted_date": _to_iso(adj),
                }
            )
    return cases


def build_schedule_cases(cal: ql.BespokeCalendar) -> list[dict[str, Any]]:
    """Generate coupon schedule oracle cases (unadjusted accrual vs adjusted payment)."""
    specs = [
        {
            "id": "regular_semi_in",
            "issue_date": "2024-08-15",
            "maturity_date": "2026-08-15",
            "frequency": 2,
            "bdc": "Modified Following",
            "calendar": "IN",
            "eom": True,
            "first_coupon_date": None,
        },
        {
            "id": "eom_feb28_quarterly",
            "issue_date": "2023-02-28",
            "maturity_date": "2025-02-28",
            "frequency": 4,
            "bdc": "Following",
            "calendar": "IN",
            "eom": True,
            "first_coupon_date": None,
        },
        {
            "id": "eom_jan31_monthly",
            "issue_date": "2024-01-31",
            "maturity_date": "2024-07-31",
            "frequency": 12,
            "bdc": "Modified Following",
            "calendar": "NONE",
            "eom": True,
            "first_coupon_date": None,
        },
        {
            "id": "short_first_stub",
            "issue_date": "2024-03-15",
            "maturity_date": "2026-07-15",
            "frequency": 2,
            "bdc": "Modified Following",
            "calendar": "IN",
            "eom": False,
            "first_coupon_date": "2024-07-15",
        },
        {
            "id": "long_first_stub",
            "issue_date": "2024-01-15",
            "maturity_date": "2026-10-15",
            "frequency": 2,
            "bdc": "Following",
            "calendar": "IN",
            "eom": False,
            "first_coupon_date": "2024-10-15",
        },
    ]

    out: list[dict[str, Any]] = []
    for sp in specs:
        used_cal = cal if sp["calendar"] == "IN" else ql.NullCalendar()
        first_qd = (
            _to_ql_date(dt.date.fromisoformat(sp["first_coupon_date"]))
            if sp["first_coupon_date"]
            else ql.Date()
        )
        unadj_sched = ql.Schedule(
            _to_ql_date(dt.date.fromisoformat(sp["issue_date"])),
            _to_ql_date(dt.date.fromisoformat(sp["maturity_date"])),
            ql.Period(_ql_freq(sp["frequency"])),
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            bool(sp["eom"]),
            first_qd,
        )
        accrual_dates = [_to_iso(d) for d in unadj_sched]
        bdc_code = _ql_bdc(sp["bdc"])
        payment_dates = [_to_iso(used_cal.adjust(d, bdc_code)) for d in list(unadj_sched)[1:]]
        out.append(
            {
                **sp,
                "accrual_dates": accrual_dates,
                "payment_dates": payment_dates,
            }
        )
    return out


def build_bond_and_excel_cases() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate regular-bond pricing cases and Excel-checkable CSV rows."""
    excel_specs = [
        (
            "EX01", "2024-01-15", "2025-04-10", "2029-01-15",
            0.075, 0.075, 100.0, 2, 1, "ACT/ACT ICMA",
        ),
        (
            "EX02", "2024-01-15", "2025-04-10", "2029-01-15",
            0.080, 0.065, 100.0, 2, 1, "ACT/ACT ICMA",
        ),
        (
            "EX03", "2024-01-15", "2025-04-10", "2029-01-15",
            0.060, 0.085, 100.0, 2, 1, "ACT/ACT ICMA",
        ),
        (
            "EX04", "2024-06-30", "2025-09-15", "2030-06-30",
            0.072, 0.070, 100.0, 2, 0, "30/360 US",
        ),
        (
            "EX05", "2024-03-01", "2025-06-01", "2028-03-01",
            0.068, 0.074, 100.0, 4, 2, "ACT/360",
        ),
        (
            "EX06", "2024-05-15", "2025-08-20", "2031-05-15",
            0.085, 0.079, 100.0, 1, 3, "ACT/365F",
        ),
        (
            "EX07", "2024-01-31", "2025-05-12", "2027-01-31",
            0.065, 0.060, 100.0, 2, 4, "30E/360",
        ),
        (
            "EX08", "2025-01-15", "2025-01-15", "2030-01-15",
            0.070, 0.070, 100.0, 2, 1, "ACT/ACT ICMA",
        ),
        (
            "EX09", "2024-07-01", "2025-11-18", "2026-07-01",
            0.055, 0.062, 100.0, 2, 3, "ACT/365F",
        ),
        (
            "EX10", "2024-02-29", "2025-04-01", "2034-02-28",
            0.090, 0.075, 100.0, 1, 0, "30/360 US",
        ),
    ]

    bond_json: list[dict[str, Any]] = []
    excel_rows: list[dict[str, Any]] = []

    for cid, iss_s, set_s, mat_s, cpn, yld, redemp, freq, basis, dc_name in excel_specs:
        issue_qd = _to_ql_date(dt.date.fromisoformat(iss_s))
        settle_qd = _to_ql_date(dt.date.fromisoformat(set_s))
        mat_qd = _to_ql_date(dt.date.fromisoformat(mat_s))
        ql.Settings.instance().evaluationDate = settle_qd

        sched = ql.Schedule(
            issue_qd,
            mat_qd,
            ql.Period(_ql_freq(freq)),
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )
        dc = _ql_day_count(dc_name, sched)
        bond = ql.FixedRateBond(0, redemp, sched, [cpn], dc, ql.Unadjusted, redemp, issue_qd)
        ql_freq_enum = _ql_freq(freq)
        clean = bond.cleanPrice(yld, dc, ql.Compounded, ql_freq_enum, settle_qd)
        dirty = bond.dirtyPrice(yld, dc, ql.Compounded, ql_freq_enum, settle_qd)
        accrued = bond.accruedAmount(settle_qd)
        ir = ql.InterestRate(yld, dc, ql.Compounded, ql_freq_enum)
        mac_dur = ql.BondFunctions.duration(bond, ir, ql.Duration.Macaulay, settle_qd)
        mod_dur = ql.BondFunctions.duration(bond, ir, ql.Duration.Modified, settle_qd)
        conv = ql.BondFunctions.convexity(bond, ir, settle_qd)

        entry = {
            "case_id": cid,
            "issue_date": iss_s,
            "settlement_date": set_s,
            "maturity_date": mat_s,
            "coupon_rate": cpn,
            "yield_rate": yld,
            "face_value": redemp,
            "frequency": freq,
            "day_count": dc_name,
            "excel_basis": basis,
            "clean_price": float(clean),
            "dirty_price": float(dirty),
            "accrued_interest": float(accrued),
            "macaulay_duration": float(mac_dur),
            "modified_duration": float(mod_dur),
            "convexity": float(conv),
        }
        bond_json.append(entry)
        excel_rows.append(
            {
                "case_id": cid,
                "issue_date": iss_s,
                "settlement_date": set_s,
                "maturity_date": mat_s,
                "coupon_rate": f"{cpn:.6f}",
                "yield_rate": f"{yld:.6f}",
                "redemption": f"{redemp:.2f}",
                "frequency": freq,
                "excel_basis": basis,
                "day_count": dc_name,
                "ql_accrint": f"{accrued:.8f}",
                "ql_clean_price": f"{clean:.8f}",
                "ql_dirty_price": f"{dirty:.8f}",
                "ql_mac_duration": f"{mac_dur:.8f}",
                "ql_mod_duration": f"{mod_dur:.8f}",
                "excel_verified": "false",
            }
        )

    return bond_json, excel_rows


def main() -> int:
    ORACLE_DIR.mkdir(parents=True, exist_ok=True)
    cal, holidays = _load_sample_in_calendar()
    bond_cases, excel_rows = build_bond_and_excel_cases()

    payload = {
        "metadata": {
            "generator": "scripts/gen_oracle.py",
            "quantlib_version": str(ql.__version__),
            "calendar_source": "config/calendars/in_holidays.csv (SAMPLE DATA)",
            "holidays_loaded": holidays,
            "excel_verified": False,
        },
        "day_count_cases": build_daycount_cases(),
        "bdc_cases": build_bdc_cases(cal),
        "schedule_cases": build_schedule_cases(cal),
        "bond_cases": bond_cases,
    }

    json_path = ORACLE_DIR / "daycount_schedule_oracle.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = ORACLE_DIR / "excel_check_cases.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(excel_rows[0].keys()))
        writer.writeheader()
        writer.writerows(excel_rows)

    print(
        f"Generated {len(payload['day_count_cases'])} day-count cases, "
        f"{len(payload['bdc_cases'])} BDC cases, "
        f"{len(payload['schedule_cases'])} schedule cases, "
        f"{len(payload['bond_cases'])} bond/excel cases."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
