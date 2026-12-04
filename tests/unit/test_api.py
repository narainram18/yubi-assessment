"""API contract tests for FastAPI service endpoints, typed 422 mapping, and NaN guardrails."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from yubiprice.api import MAX_BATCH_SIZE, app
from yubiprice.instruments import BondTermSheet
from yubiprice.reference.engine import price_bond
from yubiprice.risk import compute_risk
from yubiprice.yield_solver import yield_from_price

client = TestClient(app)


def _sample_bond_dict(repo_root: Path) -> dict[str, Any]:
    return dict(
        json.loads((repo_root / "data" / "sample" / "sample_bond.json").read_text("utf-8"))
    )


@pytest.mark.container
def test_api_health_and_sample_endpoints(repo_root: Path) -> None:
    """GET /health and /sample report live conventions and sample fixtures from disk."""
    r_health = client.get("/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "ok"
    assert "ACT/ACT ICMA" in health["conventions"]["day_counts"]

    r_sample = client.get("/sample")
    assert r_sample.status_code == 200
    sample = r_sample.json()
    expected_bond = _sample_bond_dict(repo_root)
    assert sample["sample_bond"]["bond_id"] == expected_bond["bond_id"]
    assert len(sample["sample_order_book"]["orders"]) >= 3
    assert len(sample["sample_portfolio"]["items"]) >= 3


@pytest.mark.container
def test_api_price_yield_risk_match_reference_engine(repo_root: Path) -> None:
    """POST /price, /yield, /risk match authoritative Decimal reference strings."""
    bond_dict = _sample_bond_dict(repo_root)
    bond = BondTermSheet.model_validate(bond_dict)
    settle = dt.date(2025, 4, 10)
    yld = Decimal("0.0725")

    rp = client.post(
        "/price",
        json={"bond": bond_dict, "settlement_date": "2025-04-10", "yield_rate": "0.0725"},
    )
    assert rp.status_code == 200, rp.text
    p_data = rp.json()
    ref_p = price_bond(bond, settle, yld)
    assert p_data["clean_price"] == str(ref_p.clean_price)
    assert p_data["dirty_price"] == str(ref_p.dirty_price)
    assert p_data["accrued_interest"] == str(ref_p.accrued_interest)
    assert len(p_data["remaining_cashflows"]) == len(ref_p.remaining_cashflows)

    ry = client.post(
        "/yield",
        json={
            "bond": bond_dict,
            "settlement_date": "2025-04-10",
            "target_price": p_data["clean_price"],
            "price_type": "clean",
        },
    )
    assert ry.status_code == 200, ry.text
    y_data = ry.json()
    ref_y = yield_from_price(bond, settle, ref_p.clean_price, price_type="clean")
    assert Decimal(y_data["yield_rate"]) == ref_y.yield_rate

    rr = client.post(
        "/risk",
        json={"bond": bond_dict, "settlement_date": "2025-04-10", "yield_rate": "0.0725"},
    )
    assert rr.status_code == 200, rr.text
    r_data = rr.json()
    ref_r = compute_risk(bond, settle, yld)
    assert r_data["macaulay_duration"] == str(ref_r.macaulay_duration)
    assert r_data["modified_duration"] == str(ref_r.modified_duration)
    assert r_data["convexity"] == str(ref_r.convexity)
    assert r_data["dv01"] == str(ref_r.dv01)
    assert len(r_data["curve_points"]) >= 5


def test_api_batch_isolation_size_limit_and_elasticity(repo_root: Path) -> None:
    """POST /batch isolates bad rows and enforces MAX_BATCH_SIZE; /elasticity works."""
    bond_dict = _sample_bond_dict(repo_root)
    bad_bond = {**bond_dict, "bond_id": "BAD_NEG", "face_value": -100}

    rb = client.post(
        "/batch",
        json={
            "items": [
                {"bond": bond_dict, "settlement_date": "2025-04-10", "yield_rate": 0.0725},
                {"bond": bad_bond, "settlement_date": "2025-04-10", "yield_rate": 0.0725},
            ]
        },
    )
    assert rb.status_code == 200, rb.text
    b_data = rb.json()
    assert b_data["total"] == 2
    assert b_data["succeeded"] == 1
    assert b_data["failed"] == 1
    assert "1" in b_data["errors"]

    # Oversize batch must fail cleanly with 422
    too_big = [{"bond": bond_dict, "settlement_date": "2025-04-10", "yield_rate": 0.07}] * (
        MAX_BATCH_SIZE + 1
    )
    r_big = client.post("/batch", json={"items": too_big})
    assert r_big.status_code == 422
    assert r_big.json()["error_type"] == "InvalidTermSheet"

    sample_book = json.loads(
        (repo_root / "data" / "sample" / "sample_order_book.json").read_text("utf-8")
    )
    re = client.post(
        "/elasticity",
        json={
            "orders": sample_book["orders"],
            "reference_price": sample_book["reference_price"],
            "target_size": sample_book["target_issue_size"],
            "bond": bond_dict,
            "settlement_date": sample_book["settlement_date"],
            "seed": 20261206,
        },
    )
    assert re.status_code == 200, re.text
    el = re.json()
    assert abs(el["elasticity_at_revenue_max"] - (-1.0)) < 1e-12
    assert el["yield_equivalent"] is not None


@pytest.mark.container
def test_api_typed_errors_malformed_json_and_nan_rejection(repo_root: Path) -> None:
    """Every YubiPriceError maps cleanly to 422; malformed/NaN payloads never 500 or leak NaN."""
    bond_dict = _sample_bond_dict(repo_root)

    # SettlementAfterMaturity
    r_after = client.post(
        "/price",
        json={"bond": bond_dict, "settlement_date": "2035-01-01", "yield_rate": "0.07"},
    )
    assert r_after.status_code == 422
    assert r_after.json()["error_type"] == "SettlementAfterMaturity"

    # SettlementBeforeIssue
    r_before = client.post(
        "/price",
        json={"bond": bond_dict, "settlement_date": "2020-01-01", "yield_rate": "0.07"},
    )
    assert r_before.status_code == 422
    assert r_before.json()["error_type"] == "SettlementBeforeIssue"

    # UnknownConvention
    r_unk = client.post(
        "/price",
        json={
            "bond": {**bond_dict, "day_count": "BAD_DC"},
            "settlement_date": "2025-04-10",
            "yield_rate": "0.07",
        },
    )
    assert r_unk.status_code == 422
    assert r_unk.json()["error_type"] == "UnknownConvention"

    # InvalidPriceOrYield (1 + y/f <= 0)
    r_y = client.post(
        "/price",
        json={"bond": bond_dict, "settlement_date": "2025-04-10", "yield_rate": "-2.5"},
    )
    assert r_y.status_code == 422
    assert r_y.json()["error_type"] == "InvalidPriceOrYield"

    # NonConvergence on unreachable target price
    r_nc = client.post(
        "/yield",
        json={"bond": bond_dict, "settlement_date": "2025-04-10", "target_price": "-10"},
    )
    assert r_nc.status_code == 422
    assert r_nc.json()["error_type"] == "NonConvergence"

    # InsufficientMarketData on elasticity
    r_ins = client.post(
        "/elasticity",
        json={"orders": [{"price": 100.0, "quantity": 10.0}], "seed": 1},
    )
    assert r_ins.status_code == 422
    assert r_ins.json()["error_type"] == "InsufficientMarketData"

    # Malformed JSON & raw NaN token
    r_bad_json = client.post(
        "/price",
        content="{not valid json",
        headers={"content-type": "application/json"},
    )
    assert r_bad_json.status_code == 422
    r_nan = client.post(
        "/elasticity",
        content='{"orders": [{"price": NaN, "quantity": 10}]}',
        headers={"content-type": "application/json"},
    )
    assert r_nan.status_code == 422
    assert "NaN" not in r_nan.text
