"""Seeded synthetic term-sheet and market data generators (Phase 4).

All generators require an explicit integer ``seed`` and use an isolated
``random.Random(seed)`` instance so synthetic portfolios cover all conventions,
instrument types, stubs, and edge dates reproducibly without hardcoded outputs.
"""

from __future__ import annotations

import datetime as dt
import math
import random
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.elasticity import OrderBookPoint
from yubiprice.errors import InsufficientMarketData, InvalidPriceOrYield
from yubiprice.instruments import BondTermSheet, BondType, PrincipalPayment
from yubiprice.schedule import add_months, generate_schedule

_ALL_DAY_COUNTS = (
    "30/360 US",
    "30E/360",
    "ACT/360",
    "ACT/365F",
    "ACT/ACT ISDA",
    "ACT/ACT ICMA",
)
_ALL_BDCS = ("Following", "Modified Following", "Preceding", "Unadjusted")
_ALL_FREQS = (1, 2, 4, 12)
_ALL_CALENDARS = ("NONE", "IN")


@dataclass(frozen=True)
class SyntheticBondCase:
    """Single seeded synthetic bond with valuation settlement date and yield."""

    bond: BondTermSheet
    settlement_date: dt.date
    yield_rate: Decimal


def generate_synthetic_bonds(
    n: int,
    *,
    seed: int,
    include_maturity_edge: bool = False,
    registry: ConventionRegistry | None = None,
) -> list[SyntheticBondCase]:
    """Generate ``n`` reproducible synthetic bonds spanning conventions and instrument types."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an explicit integer")
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return []

    reg = registry if registry is not None else load_registry()
    rng = random.Random(seed)
    cases: list[SyntheticBondCase] = []

    for i in range(n):
        dc = _ALL_DAY_COUNTS[i % len(_ALL_DAY_COUNTS)]
        bdc = _ALL_BDCS[(i // len(_ALL_DAY_COUNTS)) % len(_ALL_BDCS)]
        freq = _ALL_FREQS[rng.randrange(len(_ALL_FREQS))]
        cal_name = _ALL_CALENDARS[rng.randrange(len(_ALL_CALENDARS))]
        eom = bool(rng.randrange(2))

        bond_type_roll = i % 10
        bond_type: BondType
        if bond_type_roll < 6:
            bond_type = "fixed_bullet"
        elif bond_type_roll < 8:
            bond_type = "zero_coupon"
        else:
            bond_type = "amortizing"

        issue_year = rng.randint(2020, 2026)
        issue_month = rng.randint(1, 12)
        issue_day = rng.choice((1, 10, 15, 20, 28, 30, 31))
        # Clamp invalid month days cleanly.
        while True:
            try:
                issue_date = dt.date(issue_year, issue_month, issue_day)
                break
            except ValueError:
                issue_day -= 1

        step_months = 12 // freq
        if bond_type == "amortizing":
            # Keep amortizing schedules clean (2 to 16 periods).
            n_periods = rng.randint(2, min(16, 8 * freq))
        else:
            max_periods = min(30 * freq, 120)
            n_periods = rng.randint(max(1, freq), max_periods)

        stub_mode = rng.randrange(5)
        if bond_type == "fixed_bullet" and stub_mode in (1, 2) and n_periods >= 2:
            # Introduce realistic short or long first stub by shifting issue date.
            stub_type = "short_first" if stub_mode == 1 else "long_first"
            maturity_date = add_months(issue_date, n_periods * step_months, eom=eom)
            if stub_mode == 1:
                issue_date = issue_date + dt.timedelta(days=rng.randint(5, 25))
            else:
                issue_date = issue_date - dt.timedelta(days=rng.randint(5, 25))
            if maturity_date <= issue_date:
                maturity_date = add_months(issue_date, n_periods * step_months, eom=eom)
        else:
            stub_type = "short_first"
            maturity_date = add_months(issue_date, n_periods * step_months, eom=eom)

        face_choices = (Decimal("100"), Decimal("1000"), Decimal("10000"))
        face = rng.choice(face_choices)
        if bond_type == "zero_coupon":
            cpn = Decimal("0")
        else:
            cpn = Decimal(rng.randint(0, 1400)) / Decimal("10000")

        amort_sched: tuple[PrincipalPayment, ...] | None = None
        if bond_type == "amortizing":
            sched = generate_schedule(
                issue_date,
                maturity_date,
                frequency=freq,
                bdc=bdc,
                calendar_name=cal_name,
                eom=eom,
                stub_type=stub_type,  # type: ignore[arg-type]
                registry=reg,
            )
            weights = [rng.randint(1, 20) for _ in sched]
            w_sum = sum(weights)
            # Allocate exact integer/Decimal amounts whose sum equals face_value identically.
            allocs: list[Decimal] = []
            running = Decimal("0")
            for idx_w, wt in enumerate(weights):
                if idx_w == len(weights) - 1:
                    amt = face - running
                else:
                    amt = ((face * Decimal(wt)) / Decimal(w_sum)).quantize(Decimal("0.01"))
                    if amt <= 0:
                        amt = Decimal("0.01")
                    running += amt
                allocs.append(amt)
            # Guard positive final principal if rounding ever overshot.
            if allocs[-1] <= 0:
                equal = (face / Decimal(len(sched))).quantize(Decimal("0.01"))
                allocs = [equal] * (len(sched) - 1) + [face - equal * Decimal(len(sched) - 1)]
            amort_sched = tuple(
                PrincipalPayment(date=p.accrual_end, amount=amt)
                for p, amt in zip(sched, allocs, strict=True)
            )

        bond = BondTermSheet(
            bond_id=f"SYN_{seed}_{i}",
            bond_type=bond_type,
            face_value=face,
            coupon_rate=cpn,
            issue_date=issue_date,
            maturity_date=maturity_date,
            frequency=freq,
            day_count=dc,
            business_day_convention=bdc,
            calendar=cal_name,
            end_of_month=eom,
            stub_type=stub_type,  # type: ignore[arg-type]
            amortization_schedule=amort_sched,
        )

        # Sample settlement date across issue, coupon, mid-period, and optional maturity edge.
        span_days = (maturity_date - issue_date).days
        if include_maturity_edge and i % 50 == 49:
            settlement = maturity_date
        elif i % 10 == 0:
            settlement = issue_date
        else:
            settlement = issue_date + dt.timedelta(days=rng.randint(0, max(0, span_days - 1)))

        # Sample yield across negative, zero, normal, and high regimes, staying safely > -freq.
        min_bps = max(-500, int((-0.8 * freq) * 10000))
        y_roll = rng.randrange(20)
        if y_roll == 0:
            y_bps = 0
        elif y_roll <= 2:
            y_bps = rng.randint(min_bps, -1)
        elif y_roll == 19:
            y_bps = rng.randint(1500, 5000)
        else:
            y_bps = rng.randint(50, 1500)
        yld = Decimal(y_bps) / Decimal("10000")

        cases.append(SyntheticBondCase(bond=bond, settlement_date=settlement, yield_rate=yld))

    return cases


def generate_synthetic_order_book(
    n: int = 40,
    *,
    a: float = 4040.0,
    b: float = 20.0,
    price_min: float = 95.0,
    price_max: float = 106.0,
    noise_std: float = 15.0,
    seed: int,
) -> tuple[OrderBookPoint, ...]:
    """Generate a **SYNTHETIC** primary-issue order book from planted ``Q = a - b*P + eps``.

    Marked explicitly as synthetic for regression/recovery validation only.
    Requires an explicit integer ``seed`` and never relies on global RNG state.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an explicit integer")
    if n < 3:
        raise InsufficientMarketData(f"Order book size must be >= 3, got {n}")
    if price_min <= 0.0 or price_max <= price_min:
        raise InvalidPriceOrYield("Need 0 < price_min < price_max")
    if a <= 0.0 or b <= 0.0 or a - b * price_max <= 0.0:
        raise InsufficientMarketData(
            "Planted (a, b) must produce positive demand across price range"
        )

    rng = np.random.default_rng(seed)
    grid = np.linspace(price_min, price_max, n, dtype=np.float64)
    jitter = rng.normal(0.0, noise_std, size=n)
    pts: list[OrderBookPoint] = []
    for px, eps in zip(grid.tolist(), jitter.tolist(), strict=True):
        q_val = max(1e-3, (a - b * px) + eps)
        pts.append(OrderBookPoint(price=round(px, 6), quantity=round(q_val, 6)))
    return tuple(pts)


def generate_loglog_order_book(
    n: int = 40,
    *,
    scale_a: float = 1e6,
    elasticity_eps: float = -2.0,
    price_min: float = 92.0,
    price_max: float = 108.0,
    log_noise_std: float = 0.02,
    seed: int,
) -> tuple[OrderBookPoint, ...]:
    """Generate a **SYNTHETIC** order book from planted ``Q = A * P^eps * exp(noise)``."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an explicit integer")
    if n < 3:
        raise InsufficientMarketData(f"Order book size must be >= 3, got {n}")
    if scale_a <= 0.0 or price_min <= 0.0 or price_max <= price_min:
        raise InvalidPriceOrYield("Need scale_a > 0 and 0 < price_min < price_max")
    if not math.isfinite(elasticity_eps):
        raise InvalidPriceOrYield("elasticity_eps must be finite")

    rng = np.random.default_rng(seed)
    grid = np.linspace(price_min, price_max, n, dtype=np.float64)
    log_q = math.log(scale_a) + elasticity_eps * np.log(grid) + rng.normal(
        0.0, log_noise_std, size=n
    )
    return tuple(
        OrderBookPoint(price=round(float(px), 6), quantity=round(float(math.exp(lq)), 6))
        for px, lq in zip(grid.tolist(), log_q.tolist(), strict=True)
    )
