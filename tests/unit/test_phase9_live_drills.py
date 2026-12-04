"""Phase 9 live-change defense drills using isolated temporary copies of config/conventions.yaml.

Verifies that all six live defense modifications work cleanly without changing Python code:
  (a) settlement_lag_days T+1 -> T+2
  (b) rounding.mode & rounding.price_decimals
  (c) coupon frequency & day-count via term sheet or defaults
  (d) discounting street_periodic <-> yearfrac_compounded
  (e) new holiday added to calendar CSV (including warm batch schedule cache invalidation)
  (f) different business_day_convention
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from yubiprice.batch import clear_schedule_cache, price_batch
from yubiprice.calendar import load_calendar
from yubiprice.cashflows import generate_cashflows
from yubiprice.config import load_registry
from yubiprice.instruments import BondTermSheet
from yubiprice.reference.engine import price_bond


def _copy_config_tree(repo_root: Path, tmp_path: Path) -> tuple[Path, Path]:
    """Copy config/conventions.yaml and calendars into an isolated temp directory."""
    cfg_dir = tmp_path / "config"
    cal_dir = cfg_dir / "calendars"
    cal_dir.mkdir(parents=True, exist_ok=True)
    yaml_dst = cfg_dir / "conventions.yaml"
    csv_dst = cal_dir / "in_holidays.csv"
    shutil.copy2(repo_root / "config" / "conventions.yaml", yaml_dst)
    shutil.copy2(repo_root / "config" / "calendars" / "in_holidays.csv", csv_dst)
    return yaml_dst, csv_dst


def test_drill_a_settlement_lag_t1_to_t2(repo_root: Path, tmp_path: Path) -> None:
    """Drill (a): Changing defaults.settlement_lag_days 1 -> 2 shifts settlement T+1 to T+2."""
    yaml_path, _ = _copy_config_tree(repo_root, tmp_path)
    reg_t1 = load_registry(yaml_path)
    cal_t1 = load_calendar("IN", registry=reg_t1)
    # 2025-04-09 (Wed), 2025-04-10 (Thu) is Mahavir Jayanti holiday -> T+1 is Fri 2025-04-11
    trade_date = dt.date(2025, 4, 9)
    assert cal_t1.settlement_date(trade_date) == dt.date(2025, 4, 11)

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw["defaults"]["settlement_lag_days"] = 2
    yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    reg_t2 = load_registry(yaml_path)
    cal_t2 = load_calendar("IN", registry=reg_t2)
    # T+2 skips weekend Apr 12-13 and holiday Apr 14 -> Tue 2025-04-15
    assert cal_t2.settlement_date(trade_date) == dt.date(2025, 4, 15)


def test_drill_b_rounding_mode_and_price_decimals(repo_root: Path, tmp_path: Path) -> None:
    """Drill (b): Changing defaults.rounding.{price_decimals,mode} alters quantized output."""
    yaml_path, _ = _copy_config_tree(repo_root, tmp_path)
    reg_default = load_registry(yaml_path)

    # Exact half-cent tie: unrounded price == 90.005000... at y = 0
    bond = BondTermSheet(
        bond_id="DRILL-RND",
        bond_type="zero_coupon",
        face_value=Decimal("90.005"),
        coupon_rate=Decimal("0"),
        issue_date=dt.date(2025, 1, 1),
        maturity_date=dt.date(2026, 1, 1),
        frequency=1,
        day_count="ACT/365F",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    settle = dt.date(2025, 1, 1)
    q_base = price_bond(bond, settle, Decimal("0"), registry=reg_default)
    assert q_base.clean_price == Decimal("90.005")
    assert q_base.rounded_clean_price == Decimal("90.0050")
    assert q_base.rounded_clean_price.as_tuple().exponent == -4

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw["defaults"]["rounding"]["price_decimals"] = 2
    raw["defaults"]["rounding"]["mode"] = "ROUND_HALF_UP"
    yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    q_2up = price_bond(bond, settle, Decimal("0"), registry=load_registry(yaml_path))
    assert q_2up.rounded_clean_price == Decimal("90.01")
    assert q_2up.rounded_clean_price.as_tuple().exponent == -2

    raw["defaults"]["rounding"]["mode"] = "ROUND_HALF_EVEN"
    yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    q_2even = price_bond(bond, settle, Decimal("0"), registry=load_registry(yaml_path))
    assert q_2even.rounded_clean_price == Decimal("90.00")


def test_drill_c_frequency_and_daycount_term_sheet_and_defaults(
    repo_root: Path, tmp_path: Path
) -> None:
    """Drill (c): Changing frequency & day-count on term sheet and via YAML defaults works live."""
    yaml_path, _ = _copy_config_tree(repo_root, tmp_path)
    base_data = {
        "bond_id": "DRILL-FD",
        "bond_type": "fixed_bullet",
        "face_value": "100",
        "coupon_rate": "0.08",
        "issue_date": "2025-01-15",
        "maturity_date": "2027-01-15",
        "business_day_convention": "Unadjusted",
        "calendar": "NONE",
    }
    # 1. Explicit term-sheet overrides
    b_semi = BondTermSheet(**{**base_data, "frequency": 2, "day_count": "ACT/ACT ICMA"})
    b_qtr = BondTermSheet(**{**base_data, "frequency": "QUARTERLY", "day_count": "ACT/365F"})
    assert len(generate_cashflows(b_semi)) == 4
    assert len(generate_cashflows(b_qtr)) == 8
    settle = dt.date(2025, 4, 10)
    assert price_bond(b_semi, settle, Decimal("0.075")).accrued_interest != price_bond(
        b_qtr, settle, Decimal("0.075")
    ).accrued_interest

    # 2. YAML defaults when frequency & day_count are omitted from term sheet
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw["defaults"]["frequency"] = "QUARTERLY"
    raw["defaults"]["day_count"] = "ACT/365F"
    yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    b_omitted = BondTermSheet(**base_data)
    reg_mod = load_registry(yaml_path)
    assert len(generate_cashflows(b_omitted, registry=reg_mod)) == 8
    assert price_bond(b_omitted, settle, Decimal("0.075"), registry=reg_mod).clean_price == (
        price_bond(b_qtr, settle, Decimal("0.075"), registry=reg_mod).clean_price
    )


def test_drill_d_discounting_mode_street_vs_yearfrac_without_code_edit(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drill (d): Switching defaults.discounting updates ref, batch, and CLI outputs live."""
    yaml_path, _ = _copy_config_tree(repo_root, tmp_path)
    bond = BondTermSheet(
        bond_id="DRILL-DISC",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2029, 1, 15),
        frequency=2,
        day_count="ACT/360",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    settle = dt.date(2025, 4, 10)
    yld = Decimal("0.075")

    reg_street = load_registry(yaml_path)
    q_sp = price_bond(bond, settle, yld, registry=reg_street)
    b_sp = price_batch([bond], settle, [float(yld)], use_cache=True, registry=reg_street)
    assert q_sp.discounting == "street_periodic"

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw["defaults"]["discounting"] = "yearfrac_compounded"
    yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    reg_yf = load_registry(yaml_path)
    q_yf = price_bond(bond, settle, yld, registry=reg_yf)
    b_yf = price_batch([bond], settle, [float(yld)], use_cache=True, registry=reg_yf)
    assert q_yf.discounting == "yearfrac_compounded"
    assert abs(q_sp.clean_price - q_yf.clean_price) > Decimal("0.1")
    assert abs(b_yf.clean_price[0] - float(q_yf.clean_price)) < 1e-12
    assert abs(b_sp.clean_price[0] - float(q_sp.clean_price)) < 1e-12

    # Also verify CLI honors YUBIPRICE_CONFIG without touching committed config
    bond_file = tmp_path / "bond.json"
    bond_file.write_text(bond.model_dump_json(), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    env["YUBIPRICE_CONFIG"] = str(yaml_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "yubiprice.cli",
            "price",
            "--bond",
            str(bond_file),
            "--settlement",
            settle.isoformat(),
            "--yield",
            "0.075",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_out = json.loads(proc.stdout)
    assert cli_out["discounting"] == "yearfrac_compounded"
    assert cli_out["clean_price"] == str(q_yf.clean_price)
    monkeypatch.delenv("YUBIPRICE_CONFIG", raising=False)


def test_drill_e_adding_new_holiday_to_calendar_csv(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drill (e): Appending a holiday to CSV updates schedule/batch even when cache=True."""
    yaml_path, csv_path = _copy_config_tree(repo_root, tmp_path)
    clear_schedule_cache()
    monkeypatch.setenv("YUBIPRICE_CONFIG", str(yaml_path))

    # 2026-07-15 is a Wednesday (not initially a holiday)
    target_date = dt.date(2026, 7, 15)
    bond = BondTermSheet(
        bond_id="DRILL-HOL",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        issue_date=dt.date(2025, 1, 15),
        maturity_date=dt.date(2027, 1, 15),
        frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="Following",
        calendar="IN",
    )
    reg_before = load_registry(yaml_path)
    assert load_calendar("IN", registry=reg_before).is_business_day(target_date)
    cfs_before = generate_cashflows(bond, registry=reg_before)
    assert any(cf.payment_date == target_date for cf in cfs_before)
    batch_before = price_batch(
        [bond], dt.date(2025, 4, 10), [0.075], use_cache=True, registry=reg_before
    )

    # Append new holiday directly to CSV without editing conventions.yaml or Python code
    from yubiprice.batch import get_schedule_cache_stats

    b_cache_test = BondTermSheet(**{**bond.model_dump(), "discounting": "yearfrac_compounded"})
    res_1 = price_batch(
        [b_cache_test], dt.date(2025, 4, 10), [0.075], use_cache=True
    )
    assert res_1.succeeded == 1
    misses_before = get_schedule_cache_stats()["misses"]

    csv_text = csv_path.read_text(encoding="utf-8").rstrip("\n")
    csv_path.write_text(csv_text + "\n2026-07-15,Defense Drill Holiday,IN\n", encoding="utf-8")

    reg_after = load_registry()
    assert reg_after.instance_id == reg_before.instance_id
    assert not load_calendar("IN", registry=reg_after).is_business_day(target_date)
    cfs_after = generate_cashflows(bond, registry=reg_after)
    assert not any(cf.payment_date == target_date for cf in cfs_after)
    assert any(cf.payment_date == dt.date(2026, 7, 16) for cf in cfs_after)

    # Cached batch must invalidate on updated CSV holiday even with same registry instance_id
    res_2 = price_batch(
        [b_cache_test], dt.date(2025, 4, 10), [0.075], use_cache=True
    )
    assert res_2.succeeded == 1
    assert get_schedule_cache_stats()["misses"] == misses_before + 1
    assert res_2.succeeded == batch_before.succeeded == 1


def test_drill_f_business_day_convention_change(repo_root: Path, tmp_path: Path) -> None:
    """Drill (f): Changing defaults.business_day_convention shifts weekend coupon adjustments."""
    yaml_path, _ = _copy_config_tree(repo_root, tmp_path)
    # 2026-05-31 is Sunday (month-end).
    # Modified Following rolls backward to Fri 2026-05-29; Following moves to Mon 2026-06-01.
    bond = BondTermSheet(
        bond_id="DRILL-BDC",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        issue_date=dt.date(2025, 11, 30),
        maturity_date=dt.date(2026, 11, 30),
        frequency=2,
        day_count="ACT/365F",
        calendar="IN",
        end_of_month=True,
    )
    reg_mf = load_registry(yaml_path)
    cfs_mf = generate_cashflows(bond, registry=reg_mf)
    assert cfs_mf[0].payment_date == dt.date(2026, 5, 29)

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw["defaults"]["business_day_convention"] = "Following"
    yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    reg_fol = load_registry(yaml_path)
    cfs_fol = generate_cashflows(bond, registry=reg_fol)
    assert cfs_fol[0].payment_date == dt.date(2026, 6, 1)
