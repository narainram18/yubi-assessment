"""Unit tests for Phase 7 CLI subcommands and error exit codes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from yubiprice.reference.engine import price_bond
from yubiprice.risk import compute_risk
from yubiprice.yield_solver import yield_from_price


def _run_cli(repo_root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    return subprocess.run(
        [sys.executable, "-m", "yubiprice.cli", *args],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.container
def test_cli_price_yield_risk_match_reference_engine(repo_root: Path) -> None:
    """CLI price, yield, and risk subcommands emit valid JSON matching Decimal reference."""
    bond_path = repo_root / "data" / "sample" / "sample_bond.json"
    settle = "2025-04-10"
    yld = "0.075"

    proc_p = _run_cli(
        repo_root,
        ["price", "--bond", str(bond_path), "--settlement", settle, "--yield", yld],
    )
    assert proc_p.returncode == 0, proc_p.stderr
    p_data = json.loads(proc_p.stdout)

    from yubiprice.instruments import BondTermSheet

    bond = BondTermSheet.model_validate_json(bond_path.read_text(encoding="utf-8"))
    import datetime as dt

    ref_p = price_bond(bond, dt.date(2025, 4, 10), Decimal(yld))
    assert p_data["clean_price"] == str(ref_p.clean_price)
    assert p_data["dirty_price"] == str(ref_p.dirty_price)
    assert p_data["accrued_interest"] == str(ref_p.accrued_interest)

    proc_y = _run_cli(
        repo_root,
        [
            "yield",
            "--bond",
            str(bond_path),
            "--settlement",
            settle,
            "--price",
            p_data["clean_price"],
            "--price-type",
            "clean",
        ],
    )
    assert proc_y.returncode == 0, proc_y.stderr
    y_data = json.loads(proc_y.stdout)
    ref_y = yield_from_price(bond, dt.date(2025, 4, 10), ref_p.clean_price)
    assert Decimal(y_data["yield_rate"]) == ref_y.yield_rate

    proc_r = _run_cli(
        repo_root,
        ["risk", "--bond", str(bond_path), "--settlement", settle, "--yield", yld],
    )
    assert proc_r.returncode == 0, proc_r.stderr
    r_data = json.loads(proc_r.stdout)
    ref_r = compute_risk(bond, dt.date(2025, 4, 10), Decimal(yld))
    assert r_data["dv01"] == str(ref_r.dv01)
    assert r_data["modified_duration"] == str(ref_r.modified_duration)


def test_cli_batch_json_and_csv_isolate_bad_rows(repo_root: Path, tmp_path: Path) -> None:
    """CLI batch subcommand handles JSON and CSV portfolios with per-row error isolation."""
    bond_json = json.loads((repo_root / "data" / "sample" / "sample_bond.json").read_text("utf-8"))
    bad_bond = {**bond_json, "bond_id": "BAD_NEG_FACE", "face_value": "-100"}
    in_json = tmp_path / "batch.json"
    in_json.write_text(
        json.dumps(
            [
                {"bond": bond_json, "settlement_date": "2025-04-10", "yield_rate": 0.0725},
                {"bond": bad_bond, "settlement_date": "2025-04-10", "yield_rate": 0.0725},
            ]
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "batch_out.json"
    proc_j = _run_cli(repo_root, ["batch", "--input", str(in_json), "--output", str(out_json)])
    assert proc_j.returncode == 0, proc_j.stderr
    res_j = json.loads(out_json.read_text(encoding="utf-8"))
    assert res_j["total"] == 2
    assert res_j["succeeded"] == 1
    assert res_j["failed"] == 1
    assert "1" in res_j["errors"] or 1 in {e["index"] for e in res_j["errors"].values()}

    # Also CSV batch input
    in_csv = tmp_path / "batch.csv"
    in_csv.write_text(
        "\n".join(
            [
                "bond_id,bond_type,face_value,coupon_rate,issue_date,maturity_date,"
                "frequency,day_count,business_day_convention,calendar,settlement_date,yield_rate",
                "CSV1,fixed_bullet,100,0.06,2024-01-15,2027-01-15,2,ACT/365F,"
                "Following,NONE,2025-04-10,0.065",
                "CSV_BAD,fixed_bullet,-50,0.06,2024-01-15,2027-01-15,2,ACT/365F,"
                "Following,NONE,2025-04-10,0.065",
            ]
        ),
        encoding="utf-8",
    )
    proc_c = _run_cli(repo_root, ["batch", "--input", str(in_csv)])
    assert proc_c.returncode == 0, proc_c.stderr
    res_c = json.loads(proc_c.stdout)
    assert res_c["total"] == 2
    assert res_c["succeeded"] == 1
    assert res_c["failed"] == 1


def test_cli_demo_and_elasticity_subcommands(repo_root: Path) -> None:
    """CLI demo and elasticity subcommands succeed cleanly."""
    proc_demo = _run_cli(repo_root, ["demo"])
    assert proc_demo.returncode == 0, proc_demo.stderr
    assert "IN-CORP" in proc_demo.stdout

    proc_el = _run_cli(repo_root, ["elasticity", "--demo"])
    assert proc_el.returncode == 0, proc_el.stderr
    assert "Revenue-Max Price" in proc_el.stdout


def test_cli_invalid_inputs_return_nonzero_without_traceback(
    repo_root: Path, tmp_path: Path
) -> None:
    """Expected user/domain errors exit non-zero cleanly without Python tracebacks."""
    missing = tmp_path / "does_not_exist.json"
    proc1 = _run_cli(
        repo_root,
        ["price", "--bond", str(missing), "--settlement", "2025-04-10", "--yield", "0.07"],
    )
    assert proc1.returncode != 0
    assert "Traceback" not in proc1.stderr

    bond_path = repo_root / "data" / "sample" / "sample_bond.json"
    proc2 = _run_cli(
        repo_root,
        ["price", "--bond", str(bond_path), "--settlement", "2035-01-01", "--yield", "0.07"],
    )
    assert proc2.returncode != 0
    assert "SettlementAfterMaturity" in proc2.stderr
    assert "Traceback" not in proc2.stderr
