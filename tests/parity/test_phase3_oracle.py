"""Oracle parity tests for Phase 3 risk metrics, discounting modes, and Excel check cases."""

from __future__ import annotations

import csv
import datetime as dt
import json
from decimal import Decimal
from pathlib import Path

import pytest

from yubiprice.instruments import BondTermSheet
from yubiprice.reference.engine import price_bond
from yubiprice.risk import compute_risk
from yubiprice.yield_solver import yield_from_price

pytestmark = pytest.mark.container


def test_risk_matches_committed_quantlib_oracle_under_yearfrac_compounded(repo_root: Path) -> None:
    """All 10 oracle cases match QuantLib price, Mac/Mod duration, and convexity under yearfrac."""
    oracle_path = repo_root / "data" / "oracle" / "daycount_schedule_oracle.json"
    data = json.loads(oracle_path.read_text(encoding="utf-8"))
    for c in data["bond_cases"]:
        bond = BondTermSheet(
            bond_id=str(c["case_id"]),
            bond_type="fixed_bullet",
            face_value=Decimal(str(c["face_value"])),
            coupon_rate=Decimal(str(c["coupon_rate"])),
            issue_date=dt.date.fromisoformat(str(c["issue_date"])),
            maturity_date=dt.date.fromisoformat(str(c["maturity_date"])),
            frequency=int(c["frequency"]),
            day_count=str(c["day_count"]),
            business_day_convention="Unadjusted",
            calendar="NONE",
            end_of_month=False,
            discounting="yearfrac_compounded",
        )
        settle = dt.date.fromisoformat(str(c["settlement_date"]))
        yld = Decimal(str(c["yield_rate"]))
        quote = price_bond(bond, settle, yld)
        rm = compute_risk(bond, settle, yld)

        assert abs(float(quote.clean_price) - float(c["clean_price"])) < 1e-10
        assert abs(float(quote.dirty_price) - float(c["dirty_price"])) < 1e-10
        assert abs(float(rm.macaulay_duration) - float(c["macaulay_duration"])) < 1e-10
        assert abs(float(rm.modified_duration) - float(c["modified_duration"])) < 1e-10
        assert abs(float(rm.convexity) - float(c["convexity"])) < 1e-10


def test_excel_check_cases_csv_round_trip_and_oracle_parity(repo_root: Path) -> None:
    """Verify all 10 cases in data/oracle/excel_check_cases.csv via price->yield->price."""
    csv_path = repo_root / "data" / "oracle" / "excel_check_cases.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10

    for row in rows:
        bond = BondTermSheet(
            bond_id=row["case_id"],
            bond_type="fixed_bullet",
            face_value=Decimal(row["redemption"]),
            coupon_rate=Decimal(row["coupon_rate"]),
            issue_date=dt.date.fromisoformat(row["issue_date"]),
            maturity_date=dt.date.fromisoformat(row["maturity_date"]),
            frequency=int(row["frequency"]),
            day_count=row["day_count"],
            business_day_convention="Unadjusted",
            calendar="NONE",
            end_of_month=False,
        )
        settle = dt.date.fromisoformat(row["settlement_date"])
        expected_y = Decimal(row["yield_rate"])
        ql_clean = Decimal(row["ql_clean_price"])

        # 1. Under yearfrac_compounded, recovering yield from QuantLib clean price matches CSV yield
        solved_ql = yield_from_price(
            bond, settle, ql_clean, price_type="clean", discounting="yearfrac_compounded"
        )
        assert abs(solved_ql.yield_rate - expected_y) < Decimal("1e-8")

        # 2. Under street_periodic, price -> yield -> price round-trips cleanly to < 1e-12
        q_st = price_bond(bond, settle, expected_y, discounting="street_periodic")
        solved_st = yield_from_price(
            bond, settle, q_st.clean_price, price_type="clean", discounting="street_periodic"
        )
        assert abs(solved_st.yield_rate - expected_y) < Decimal("1e-12")
        re_q_st = price_bond(bond, settle, solved_st.yield_rate, discounting="street_periodic")
        assert abs(re_q_st.clean_price - q_st.clean_price) < Decimal("1e-12")
