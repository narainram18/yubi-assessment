"""Thin CLI wrapper over the yubiprice pricing, risk, batch, and elasticity engines.

Usage:
    python -m yubiprice.cli price --bond <path.json> --settlement YYYY-MM-DD --yield 0.0725
    python -m yubiprice.cli yield --bond <path.json> --settlement YYYY-MM-DD --price 99.5
    python -m yubiprice.cli risk --bond <path.json> --settlement YYYY-MM-DD --yield 0.0725
    python -m yubiprice.cli batch --input <portfolio.json|csv> [--output out.json]
    python -m yubiprice.cli elasticity [--demo] [--input order_book.json]
    python -m yubiprice.cli demo
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from yubiprice.batch import price_batch
from yubiprice.config import load_registry
from yubiprice.elasticity import OrderBookPoint, analyze_order_book
from yubiprice.elasticity import main as elasticity_cli_main
from yubiprice.errors import InvalidPriceOrYield, InvalidTermSheet, YubiPriceError
from yubiprice.instruments import BondTermSheet, DiscountingMethod
from yubiprice.reference.engine import price_bond
from yubiprice.risk import compute_risk
from yubiprice.yield_solver import PriceType, yield_from_price

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_date(val: str) -> dt.date:
    try:
        return dt.date.fromisoformat(val)
    except ValueError as exc:
        raise InvalidTermSheet(f"Invalid ISO date: {val!r}") from exc


def _parse_decimal(val: str, name: str) -> Decimal:
    try:
        dec = Decimal(val)
    except InvalidOperation as exc:
        raise InvalidPriceOrYield(f"Invalid {name}: {val!r}") from exc
    if not dec.is_finite():
        raise InvalidPriceOrYield(f"Non-finite {name}: {val!r}")
    return dec


def _load_bond_json(path: Path) -> BondTermSheet:
    if not path.exists():
        raise InvalidTermSheet(f"Bond JSON file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise InvalidTermSheet(f"Expected JSON object in {path}")
    return BondTermSheet.model_validate(raw)


def _dump_json(payload: dict[str, Any], output_path: Path | None = None) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False)
    if output_path is not None:
        output_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _cmd_price(args: argparse.Namespace) -> int:
    bond = _load_bond_json(args.bond)
    settle = _parse_date(args.settlement)
    yld = _parse_decimal(args.yield_rate, "yield")
    disc: DiscountingMethod | None = args.discounting
    quote = price_bond(bond, settle, yld, discounting=disc)
    payload = {
        "bond_id": quote.bond_id,
        "settlement_date": quote.settlement_date.isoformat(),
        "yield_rate": str(quote.yield_rate),
        "discounting": quote.discounting,
        "dirty_price": str(quote.dirty_price),
        "clean_price": str(quote.clean_price),
        "accrued_interest": str(quote.accrued_interest),
        "rounded_clean_price": str(quote.rounded_clean_price),
        "first_period_fraction": (
            None if quote.first_period_fraction is None else str(quote.first_period_fraction)
        ),
        "remaining_cashflows": [
            {
                "period_index": cf.period_index,
                "accrual_start": cf.accrual_start.isoformat(),
                "accrual_end": cf.accrual_end.isoformat(),
                "payment_date": cf.payment_date.isoformat(),
                "interest": str(cf.interest),
                "principal": str(cf.principal),
                "total": str(cf.total),
            }
            for cf in quote.remaining_cashflows
        ],
    }
    _dump_json(payload)
    return 0


def _cmd_yield(args: argparse.Namespace) -> int:
    bond = _load_bond_json(args.bond)
    settle = _parse_date(args.settlement)
    target = _parse_decimal(args.price, "price")
    ptype: PriceType = args.price_type
    disc: DiscountingMethod | None = args.discounting
    res = yield_from_price(bond, settle, target, price_type=ptype, discounting=disc)
    payload = {
        "bond_id": res.bond_id,
        "settlement_date": res.settlement_date.isoformat(),
        "target_price": str(res.target_price),
        "price_type": res.price_type,
        "discounting": res.discounting,
        "yield_rate": str(res.yield_rate),
        "iterations": res.iterations,
        "residual": str(res.residual),
        "method": res.method,
    }
    _dump_json(payload)
    return 0


def _cmd_risk(args: argparse.Namespace) -> int:
    bond = _load_bond_json(args.bond)
    settle = _parse_date(args.settlement)
    yld = _parse_decimal(args.yield_rate, "yield")
    disc: DiscountingMethod | None = args.discounting
    rk = compute_risk(bond, settle, yld, discounting=disc)
    payload = {
        "bond_id": rk.bond_id,
        "settlement_date": rk.settlement_date.isoformat(),
        "yield_rate": str(rk.yield_rate),
        "discounting": rk.discounting,
        "dirty_price": str(rk.dirty_price),
        "clean_price": str(rk.clean_price),
        "macaulay_duration": str(rk.macaulay_duration),
        "modified_duration": str(rk.modified_duration),
        "convexity": str(rk.convexity),
        "dv01": str(rk.dv01),
    }
    _dump_json(payload)
    return 0


def _load_batch_rows_from_json(path: Path, default_settlement: str | None) -> tuple[
    list[dict[str, Any]], list[Any], list[Any]
]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
    if not isinstance(items, list):
        raise InvalidTermSheet("Batch JSON must be a list or {'items': [...]} object")

    bonds: list[dict[str, Any]] = []
    settles: list[Any] = []
    yields: list[Any] = []
    for row in items:
        if not isinstance(row, dict):
            raise InvalidTermSheet("Each batch JSON row must be an object")
        if "bond" in row and isinstance(row["bond"], dict):
            bonds.append(row["bond"])
            settles.append(row.get("settlement_date", default_settlement))
            yields.append(row.get("yield_rate"))
        else:
            bonds.append(
                {k: v for k, v in row.items() if k not in ("settlement_date", "yield_rate")}
            )
            settles.append(row.get("settlement_date", default_settlement))
            yields.append(row.get("yield_rate"))
    return bonds, settles, yields


def _load_batch_rows_from_csv(path: Path, default_settlement: str | None) -> tuple[
    list[dict[str, Any]], list[Any], list[Any]
]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise InvalidTermSheet(f"CSV file has no header row: {path}")
        bonds: list[dict[str, Any]] = []
        settles: list[Any] = []
        yields: list[Any] = []
        for row in reader:
            cleaned: dict[str, Any] = {
                k: v for k, v in row.items() if k is not None and v not in ("", None)
            }
            if "frequency" in cleaned and isinstance(cleaned["frequency"], str):
                freq_str = cleaned["frequency"].strip()
                if freq_str.lstrip("-").isdigit():
                    cleaned["frequency"] = int(freq_str)
            if "end_of_month" in cleaned and isinstance(cleaned["end_of_month"], str):
                eom_str = cleaned["end_of_month"].strip().lower()
                if eom_str in ("true", "1", "yes"):
                    cleaned["end_of_month"] = True
                elif eom_str in ("false", "0", "no"):
                    cleaned["end_of_month"] = False
            if "amortization_schedule" in cleaned and isinstance(
                cleaned["amortization_schedule"], str
            ):
                cleaned["amortization_schedule"] = json.loads(cleaned["amortization_schedule"])
            settle_val = cleaned.pop("settlement_date", default_settlement)
            yield_val = cleaned.pop("yield_rate", None)
            bonds.append(cleaned)
            settles.append(settle_val)
            yields.append(yield_val)
    return bonds, settles, yields


def _cmd_batch(args: argparse.Namespace) -> int:
    in_path: Path = args.input
    if not in_path.exists():
        raise InvalidTermSheet(f"Batch input file not found: {in_path}")
    if in_path.suffix.lower() == ".csv":
        bonds, settles, yields = _load_batch_rows_from_csv(in_path, args.settlement)
    else:
        bonds, settles, yields = _load_batch_rows_from_json(in_path, args.settlement)

    disc: DiscountingMethod | None = args.discounting
    res = price_batch(
        bonds,
        settles,
        yields,
        discounting=disc,
        chunk_size=args.chunk_size,
    )
    rows_out: list[dict[str, Any]] = []
    for idx in range(res.total):
        if bool(res.ok_mask[idx]):
            rows_out.append(
                {
                    "index": idx,
                    "ok": True,
                    "dirty_price": float(res.dirty_price[idx]),
                    "clean_price": float(res.clean_price[idx]),
                    "accrued_interest": float(res.accrued_interest[idx]),
                    "macaulay_duration": float(res.macaulay_duration[idx]),
                    "modified_duration": float(res.modified_duration[idx]),
                    "convexity": float(res.convexity[idx]),
                    "dv01": float(res.dv01[idx]),
                }
            )
        else:
            err = res.errors[idx]
            rows_out.append(
                {
                    "index": idx,
                    "ok": False,
                    "error": {
                        "bond_id": err.bond_id,
                        "error_type": err.error_type,
                        "code": err.code,
                        "message": err.message,
                    },
                }
            )
    payload: dict[str, Any] = {
        "total": res.total,
        "succeeded": res.succeeded,
        "failed": res.failed,
        "golden_hash": res.golden_hash(),
        "results": rows_out,
        "errors": {
            str(k): {
                "index": v.index,
                "bond_id": v.bond_id,
                "error_type": v.error_type,
                "code": v.code,
                "message": v.message,
            }
            for k, v in res.errors.items()
        },
    }
    _dump_json(payload, args.output)
    return 0


def _cmd_elasticity(args: argparse.Namespace) -> int:
    if args.demo or args.input is None:
        return elasticity_cli_main(["--demo"])
    in_path: Path = args.input
    if not in_path.exists():
        raise InvalidTermSheet(f"Order-book JSON file not found: {in_path}")
    data = json.loads(in_path.read_text(encoding="utf-8"))
    pts = [OrderBookPoint.model_validate(row) for row in data["orders"]]
    bond = BondTermSheet.model_validate(data["bond"]) if "bond" in data else None
    settle = _parse_date(data["settlement_date"]) if "settlement_date" in data else None
    rep = analyze_order_book(
        pts,
        reference_price=data.get("reference_price"),
        target_size=data.get("target_issue_size"),
        bond=bond,
        settlement_date=settle,
        seed=int(args.seed),
    )
    _dump_json(json.loads(rep.model_dump_json()))
    return 0


def _cmd_demo(_args: argparse.Namespace) -> int:
    reg = load_registry()
    port_path = _REPO_ROOT / "data" / "sample" / "sample_portfolio.json"
    raw = json.loads(port_path.read_text(encoding="utf-8"))
    items = raw["items"]
    print("=== yubiprice Sample Portfolio Pricing & Risk Demo ===")
    print(f"Conventions: {len(reg.day_counts)} day-counts, {len(reg.calendars)} calendars")
    print(
        f"{'Bond ID':<18} {'Type':<13} {'Day Count':<13} {'Clean':>10} {'Dirty':>10} "
        f"{'AI':>8} {'ModDur':>8} {'DV01':>9}"
    )
    bonds: list[BondTermSheet] = []
    settles: list[dt.date] = []
    yields: list[float] = []
    for entry in items:
        bond = BondTermSheet.model_validate(entry["bond"])
        settle = _parse_date(str(entry["settlement_date"]))
        yld = _parse_decimal(str(entry["yield_rate"]), "yield_rate")
        q = price_bond(bond, settle, yld, registry=reg)
        rk = compute_risk(bond, settle, yld, registry=reg)
        print(
            f"{bond.bond_id:<18} {bond.bond_type:<13} {str(bond.day_count):<13} "
            f"{float(q.clean_price):>10.4f} {float(q.dirty_price):>10.4f} "
            f"{float(q.accrued_interest):>8.4f} {float(rk.modified_duration):>8.4f} "
            f"{float(rk.dv01):>9.4f}"
        )
        bonds.append(bond)
        settles.append(settle)
        yields.append(float(yld))

    batch_res = price_batch(bonds, settles, yields, registry=reg)
    print(
        f"Batch parity check: {batch_res.succeeded}/{batch_res.total} succeeded, "
        f"golden_hash={batch_res.golden_hash()[:16]}..."
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m yubiprice.cli",
        description="CLI interface to yubiprice reference, batch, and elasticity engines.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price a single bond using the Decimal reference.")
    p_price.add_argument("--bond", type=Path, required=True, help="Bond term-sheet JSON file.")
    p_price.add_argument("--settlement", type=str, required=True, help="ISO settlement date.")
    p_price.add_argument("--yield", dest="yield_rate", type=str, required=True, help="Yield rate.")
    p_price.add_argument(
        "--discounting", choices=["street_periodic", "yearfrac_compounded"], default=None
    )

    p_yield = sub.add_parser("yield", help="Solve YTM from clean/dirty price (Decimal reference).")
    p_yield.add_argument("--bond", type=Path, required=True, help="Bond term-sheet JSON file.")
    p_yield.add_argument("--settlement", type=str, required=True, help="ISO settlement date.")
    p_yield.add_argument("--price", type=str, required=True, help="Target price.")
    p_yield.add_argument("--price-type", choices=["clean", "dirty"], default="clean")
    p_yield.add_argument(
        "--discounting", choices=["street_periodic", "yearfrac_compounded"], default=None
    )

    p_risk = sub.add_parser("risk", help="Compute duration, convexity, and DV01 (Decimal).")
    p_risk.add_argument("--bond", type=Path, required=True, help="Bond term-sheet JSON file.")
    p_risk.add_argument("--settlement", type=str, required=True, help="ISO settlement date.")
    p_risk.add_argument("--yield", dest="yield_rate", type=str, required=True, help="Yield rate.")
    p_risk.add_argument(
        "--discounting", choices=["street_periodic", "yearfrac_compounded"], default=None
    )

    for cmd_name in ("batch", "price-batch"):
        p_batch = sub.add_parser(cmd_name, help="Price a JSON or CSV portfolio via fast batch.")
        p_batch.add_argument("--input", type=Path, required=True, help="Input JSON or CSV file.")
        p_batch.add_argument(
            "--settlement", type=str, default=None, help="Fallback settlement date."
        )
        p_batch.add_argument(
            "--discounting", choices=["street_periodic", "yearfrac_compounded"], default=None
        )
        p_batch.add_argument("--chunk-size", type=int, default=None, help="Optional chunk size.")
        p_batch.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")

    p_el = sub.add_parser("elasticity", help="Run primary-issue demand elasticity analysis.")
    p_el.add_argument("--input", type=Path, default=None, help="Optional order-book JSON file.")
    p_el.add_argument("--demo", action="store_true", help="Run built-in synthetic order-book demo.")
    p_el.add_argument("--seed", type=int, default=20261206, help="Bootstrap RNG seed.")

    sub.add_parser("demo", help="Run pricing & risk demo on data/sample/sample_portfolio.json.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning exit status 0 on success or non-zero without tracebacks."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        cmd = str(args.command)
        if cmd == "price":
            return _cmd_price(args)
        if cmd == "yield":
            return _cmd_yield(args)
        if cmd == "risk":
            return _cmd_risk(args)
        if cmd in ("batch", "price-batch"):
            return _cmd_batch(args)
        if cmd == "elasticity":
            return _cmd_elasticity(args)
        if cmd == "demo":
            return _cmd_demo(args)
        parser.print_help()
        return 2
    except YubiPriceError as exc:
        print(
            json.dumps(exc.to_dict(), allow_nan=False),
            file=sys.stderr,
        )
        return 1
    except (OSError, json.JSONDecodeError, csv.Error, ValueError, KeyError) as exc:
        print(
            json.dumps(
                {
                    "error_type": type(exc).__name__,
                    "code": "CLI_INPUT_ERROR",
                    "message": str(exc),
                },
                allow_nan=False,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
