"""Unit and CLI/API contract tests for Phase 5-lite embedded optionality (callable/putable YTW)."""

from __future__ import annotations

import ast
import datetime as dt
import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from yubiprice.api import app
from yubiprice.curve import load_curve, price_from_curve, z_spread_from_price
from yubiprice.errors import InvalidPriceOrYield, InvalidSchedule, NonConvergence
from yubiprice.instruments import BondTermSheet, OptionScheduleItem
from yubiprice.optionality import price_to_exercise_date, yield_to_worst


def _callable_bond(*, discounting: str = "street_periodic") -> BondTermSheet:
    return BondTermSheet(
        bond_id="CALL-5Y",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2030, 1, 15),
        frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="Unadjusted",
        calendar="NONE",
        discounting=discounting,  # type: ignore[arg-type]
        call_schedule=(
            OptionScheduleItem(date=dt.date(2027, 1, 15), price=Decimal("100")),
            OptionScheduleItem(date=dt.date(2028, 1, 15), price=Decimal("100")),
            OptionScheduleItem(date=dt.date(2029, 1, 15), price=Decimal("100")),
        ),
    )


@pytest.mark.container
def test_callable_par_premium_and_discount_ytw_behavior(repo_root: Path) -> None:
    """Par -> YTC==YTM==coupon; premium -> call binds; discount -> maturity binds."""
    # Sample fixture loads cleanly
    sample_callable = BondTermSheet.model_validate_json(
        (repo_root / "data" / "sample" / "callable_bond.json").read_text(encoding="utf-8")
    )
    assert sample_callable.call_schedule is not None

    bond = _callable_bond()
    settle_cpn = dt.date(2026, 1, 15)

    # 1. Par on coupon date with par calls -> YTC == YTM == YTW == coupon
    res_par = yield_to_worst(bond, settle_cpn, Decimal("100"))
    assert abs(res_par.ytm - Decimal("0.08")) < Decimal("1e-12")
    assert abs(res_par.ytw - Decimal("0.08")) < Decimal("1e-12")
    for cq in res_par.call_yields:
        assert abs(cq.yield_rate - Decimal("0.08")) < Decimal("1e-12")

    # 2. Premium (clean 106 > 100): earliest call date (2027-01-15) gives lowest yield
    settle = dt.date(2025, 4, 10)
    res_prem = yield_to_worst(bond, settle, Decimal("106"))
    assert res_prem.binding_type == "call"
    assert res_prem.binding_date == dt.date(2027, 1, 15)
    assert res_prem.ytw < res_prem.ytm
    assert res_prem.ytw == min(c.yield_rate for c in res_prem.call_yields)

    # 3. Discount (clean 92 < 100): holding to maturity yields less than early redemption
    res_disc = yield_to_worst(bond, settle, Decimal("92"))
    assert res_disc.binding_type == "maturity"
    assert res_disc.binding_date == bond.maturity_date
    assert res_disc.ytw == res_disc.ytm
    assert all(res_disc.ytw < c.yield_rate for c in res_disc.call_yields)


@pytest.mark.container
def test_putable_bond_and_expired_call_filtering_and_midperiod_exercise() -> None:
    """Putable bonds report all YTPs while keeping YTW <= YTM; past exercise dates are skipped."""
    putable = BondTermSheet(
        bond_id="PUT-5Y",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2030, 1, 15),
        frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="Unadjusted",
        calendar="NONE",
        put_schedule=(
            OptionScheduleItem(date=dt.date(2027, 1, 15), price=Decimal("100")),
            OptionScheduleItem(date=dt.date(2028, 1, 15), price=Decimal("100")),
        ),
    )
    settle = dt.date(2025, 4, 10)
    res_disc = yield_to_worst(putable, settle, Decimal("92"))
    assert len(res_disc.put_yields) == 2
    assert res_disc.ytw == res_disc.ytm
    assert res_disc.best_for_holder_type == "put"
    assert res_disc.optimal_put_yield > res_disc.ytm

    res_prem = yield_to_worst(putable, settle, Decimal("108"))
    assert res_prem.ytw == res_prem.ytm
    assert res_prem.best_for_holder_type == "maturity"
    assert res_prem.optimal_put_yield == res_prem.ytm

    # Settlement AFTER first call date (2027-01-15) skips expired call cleanly
    callable_b = _callable_bond()
    res_after_first = yield_to_worst(callable_b, dt.date(2027, 6, 15), Decimal("104"))
    assert [c.exercise_date for c in res_after_first.call_yields] == [
        dt.date(2028, 1, 15),
        dt.date(2029, 1, 15),
    ]
    assert res_after_first.binding_date == dt.date(2028, 1, 15)

    # Mid-period exercise date round-trips via price_to_exercise_date
    mid_call_bond = BondTermSheet(
        bond_id="MID-CALL",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.075"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2029, 1, 15),
        frequency=2,
        day_count="ACT/365F",
        business_day_convention="Unadjusted",
        calendar="NONE",
        call_schedule=(OptionScheduleItem(date=dt.date(2027, 4, 1), price=Decimal("101.5")),),
    )
    target_y = Decimal("0.0625")
    pq = price_to_exercise_date(
        mid_call_bond,
        dt.date(2025, 4, 10),
        dt.date(2027, 4, 1),
        Decimal("101.5"),
        target_y,
    )
    ytw_res = yield_to_worst(mid_call_bond, dt.date(2025, 4, 10), pq.clean_price)
    assert abs(ytw_res.call_yields[0].yield_rate - target_y) < Decimal("1e-12")


def test_option_schedule_validation_rejects_bad_dates_and_prices() -> None:
    """Invalid call/put schedules and maturity-date YTW calls raise typed errors."""
    base: dict[str, Any] = {
        "bond_id": "BAD-OPT",
        "bond_type": "fixed_bullet",
        "face_value": "100",
        "coupon_rate": "0.08",
        "issue_date": "2025-01-15",
        "maturity_date": "2030-01-15",
        "frequency": 2,
    }
    with pytest.raises(InvalidSchedule):
        BondTermSheet(**{**base, "call_schedule": []})
    with pytest.raises(InvalidSchedule):
        BondTermSheet(
            **{**base, "call_schedule": [{"date": "2025-01-15", "price": "100"}]}
        )
    with pytest.raises(InvalidSchedule):
        BondTermSheet(
            **{**base, "put_schedule": [{"date": "2030-01-15", "price": "100"}]}
        )
    with pytest.raises(InvalidSchedule):
        BondTermSheet(
            **{
                **base,
                "call_schedule": [
                    {"date": "2028-01-15", "price": "100"},
                    {"date": "2027-01-15", "price": "101"},
                ],
            }
        )
    with pytest.raises(InvalidSchedule):
        BondTermSheet(
            **{**base, "call_schedule": [{"date": "2027-01-15", "price": "0"}]}
        )

    with pytest.raises(NonConvergence):
        yield_to_worst(_callable_bond(), dt.date(2030, 1, 15), Decimal("100"))


def test_cli_and_api_curve_price_and_ytw_contracts(repo_root: Path) -> None:
    """CLI curve-price / ytw and API POST /curve-price /ytw match library & return 422 cleanly."""
    bond_path = repo_root / "data" / "sample" / "sample_bond.json"
    curve_path = repo_root / "data" / "sample" / "curve.json"
    call_path = repo_root / "data" / "sample" / "callable_bond.json"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")

    def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "yubiprice.cli", *args],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    # CLI curve-price (spread pricing + Z-spread round-trip)
    p_c = _run(
        [
            "curve-price",
            "--bond",
            str(bond_path),
            "--curve",
            str(curve_path),
            "--settlement",
            "2025-04-10",
            "--spread",
            "0.0075",
        ]
    )
    assert p_c.returncode == 0, p_c.stderr
    c_out = json.loads(p_c.stdout)
    ref_bond = BondTermSheet.model_validate_json(bond_path.read_text("utf-8"))
    ref_curve = load_curve(curve_path)
    ref_q = price_from_curve(ref_bond, dt.date(2025, 4, 10), ref_curve, Decimal("0.0075"))
    assert c_out["clean_price"] == str(ref_q.clean_price)

    p_z = _run(
        [
            "curve-price",
            "--bond",
            str(bond_path),
            "--curve",
            str(curve_path),
            "--settlement",
            "2025-04-10",
            "--price",
            c_out["clean_price"],
        ]
    )
    assert p_z.returncode == 0, p_z.stderr
    z_out = json.loads(p_z.stdout)
    assert abs(Decimal(z_out["z_spread"]) - Decimal("0.0075")) < Decimal("1e-12")

    # CLI ytw
    p_ytw = _run(
        [
            "ytw",
            "--bond",
            str(call_path),
            "--settlement",
            "2025-04-10",
            "--price",
            "105.5",
        ]
    )
    assert p_ytw.returncode == 0, p_ytw.stderr
    ytw_out = json.loads(p_ytw.stdout)
    call_bond = BondTermSheet.model_validate_json(call_path.read_text("utf-8"))
    ref_ytw = yield_to_worst(call_bond, dt.date(2025, 4, 10), Decimal("105.5"))
    assert ytw_out["ytw"] == str(ref_ytw.ytw)
    assert ytw_out["binding_type"] == ref_ytw.binding_type

    # API /curve-price and /ytw
    with TestClient(app) as client:
        api_cp = client.post(
            "/curve-price",
            json={
                "bond": json.loads(bond_path.read_text("utf-8")),
                "curve": json.loads(curve_path.read_text("utf-8")),
                "settlement_date": "2025-04-10",
                "spread": "0.0075",
            },
        )
        assert api_cp.status_code == 200, api_cp.text
        assert api_cp.json()["clean_price"] == str(ref_q.clean_price)

        api_zs = client.post(
            "/curve-price",
            json={
                "bond": json.loads(bond_path.read_text("utf-8")),
                "curve": json.loads(curve_path.read_text("utf-8")),
                "settlement_date": "2025-04-10",
                "target_price": str(ref_q.clean_price),
                "price_type": "clean",
            },
        )
        assert api_zs.status_code == 200, api_zs.text
        assert abs(Decimal(api_zs.json()["z_spread"]) - Decimal("0.0075")) < Decimal("1e-12")

        api_ytw = client.post(
            "/ytw",
            json={
                "bond": json.loads(call_path.read_text("utf-8")),
                "settlement_date": "2025-04-10",
                "target_price": "105.5",
                "price_type": "clean",
            },
        )
        assert api_ytw.status_code == 200, api_ytw.text
        assert api_ytw.json()["ytw"] == str(ref_ytw.ytw)

        # Typed 422 checks
        bad_curve_payload = json.loads(curve_path.read_text("utf-8"))
        bad_curve_payload["nodes"] = bad_curve_payload["nodes"][:2]
        r_err = client.post(
            "/curve-price",
            json={
                "bond": json.loads(bond_path.read_text("utf-8")),
                "curve": bad_curve_payload,
                "settlement_date": "2025-04-10",
                "allow_flat_extrapolation": False,
            },
        )
        assert r_err.status_code == 422
        assert r_err.json()["error_type"] == "InvalidCurve"


def test_optionality_module_forbids_floats_at_runtime_and_ast(repo_root: Path) -> None:
    """optionality.py rejects float arguments at runtime and contains zero float AST nodes."""
    bond = _callable_bond()
    with pytest.raises(InvalidPriceOrYield):
        yield_to_worst(bond, dt.date(2025, 4, 10), 100.0)  # type: ignore[arg-type]

    rel = "src/yubiprice/optionality.py"
    tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"), filename=rel)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            pytest.fail(f"Float literal {node.value!r} found in {rel}")
        if isinstance(node, ast.Name) and node.id == "float":
            pytest.fail(f"Reference to `float` found in {rel}")

    _ = z_spread_from_price  # keep explicit import check clean
