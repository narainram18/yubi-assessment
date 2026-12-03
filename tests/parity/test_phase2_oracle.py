"""Oracle parity tests for Phase 2 reference bond pricing against committed QuantLib data."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubiprice.daycount import year_fraction
from yubiprice.instruments import BondTermSheet
from yubiprice.reference.engine import price_bond
from yubiprice.schedule import add_months, find_settlement_period, generate_schedule


def _load_bond_cases(repo_root: Path) -> list[dict[str, object]]:
    path = repo_root / "data" / "oracle" / "daycount_schedule_oracle.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["bond_cases"])


def test_reference_engine_matches_committed_quantlib_bond_oracle(repo_root: Path) -> None:
    """Match QuantLib AI on all 10 oracle cases and clean/dirty on periodic equal-basis cases.

    Note: On ACT/360 and ACT/365F (EX05, EX06, EX09) and non-EOM Feb-29 30/360 (EX10),
    QuantLib's FixedRateBond discounts by cumulative ``(1 + y/f)^(-f * YearFrac(s, t_k))``,
    whereas our periodic Street/ICMA formula uses ``(1 + y/f)^(-(w + k - 1))`` with
    ``w = YearFrac(s, n) / YearFrac(p, n)``. Accrued interest matches across all 10 cases.
    """
    cases = _load_bond_cases(repo_root)
    assert len(cases) == 10
    periodic_exact_ids = {"EX01", "EX02", "EX03", "EX04", "EX07", "EX08"}

    for c in cases:
        bond = BondTermSheet(
            bond_id=str(c["case_id"]),
            bond_type="fixed_bullet",
            face_value=Decimal(str(c["face_value"])),
            coupon_rate=Decimal(str(c["coupon_rate"])),
            issue_date=dt.date.fromisoformat(str(c["issue_date"])),
            maturity_date=dt.date.fromisoformat(str(c["maturity_date"])),
            frequency=int(c["frequency"]),  # type: ignore[call-overload]
            day_count=str(c["day_count"]),
            business_day_convention="Unadjusted",
            calendar="NONE",
            end_of_month=False,
        )
        quote = price_bond(
            bond,
            dt.date.fromisoformat(str(c["settlement_date"])),
            Decimal(str(c["yield_rate"])),
        )
        assert abs(float(quote.accrued_interest) - float(c["accrued_interest"])) < 1e-10  # type: ignore[arg-type]

        if c["case_id"] in periodic_exact_ids:
            assert abs(float(quote.clean_price) - float(c["clean_price"])) < 1e-10  # type: ignore[arg-type]
            assert abs(float(quote.dirty_price) - float(c["dirty_price"])) < 1e-10  # type: ignore[arg-type]
        else:
            # Verify documented bounded difference (< 0.30 per 100 face) vs exact-daycount QL
            assert abs(float(quote.clean_price) - float(c["clean_price"])) < 0.30  # type: ignore[arg-type]


@pytest.mark.oracle_live
@given(
    issue_year=st.integers(min_value=2021, max_value=2026),
    issue_month=st.integers(min_value=1, max_value=12),
    issue_day=st.integers(min_value=1, max_value=28),
    periods=st.integers(min_value=2, max_value=12),
    freq=st.sampled_from((1, 2, 4)),
    dc_name=st.sampled_from(("ACT/ACT ICMA", "30/360 US", "30E/360")),
    coupon_bps=st.integers(min_value=100, max_value=1200),
    yield_bps=st.integers(min_value=50, max_value=1500),
    settle_days_offset=st.integers(min_value=0, max_value=300),
)
@settings(max_examples=60)
def test_live_quantlib_bullet_price_parity(
    issue_year: int,
    issue_month: int,
    issue_day: int,
    periods: int,
    freq: int,
    dc_name: str,
    coupon_bps: int,
    yield_bps: int,
    settle_days_offset: int,
) -> None:
    """Live QuantLib FixedRateBond parity on regular fixed bullets (skipped without QuantLib)."""
    import QuantLib as ql  # type: ignore[import-untyped]

    issue = dt.date(issue_year, issue_month, issue_day)
    step_months = 12 // freq
    maturity = add_months(issue, periods * step_months, eom=False)
    settlement = issue + dt.timedelta(days=settle_days_offset)
    if settlement >= maturity:
        settlement = issue + dt.timedelta(days=10)

    cpn_dec = Decimal(coupon_bps) / Decimal("10000")
    yld_dec = Decimal(yield_bps) / Decimal("10000")
    bond = BondTermSheet(
        bond_id="LIVE-QL",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=cpn_dec,
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=dc_name,
        business_day_convention="Unadjusted",
        calendar="NONE",
        end_of_month=False,
    )
    quote = price_bond(bond, settlement, yld_dec)

    ql_iss = ql.Date(issue.day, issue.month, issue.year)
    ql_mat = ql.Date(maturity.day, maturity.month, maturity.year)
    ql_set = ql.Date(settlement.day, settlement.month, settlement.year)
    ql_freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly}[freq]
    ql.Settings.instance().evaluationDate = ql_set
    sched = ql.Schedule(
        ql_iss,
        ql_mat,
        ql.Period(ql_freq),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_dc = {
        "ACT/ACT ICMA": ql.ActualActual(ql.ActualActual.ISMA, sched),
        "30/360 US": ql.Thirty360(ql.Thirty360.USA),
        "30E/360": ql.Thirty360(ql.Thirty360.European),
    }[dc_name]
    ql_bond = ql.FixedRateBond(
        0, 100.0, sched, [float(cpn_dec)], ql_dc, ql.Unadjusted, 100.0, ql_iss
    )
    ql_clean = ql_bond.cleanPrice(float(yld_dec), ql_dc, ql.Compounded, ql_freq, ql_set)
    ql_dirty = ql_bond.dirtyPrice(float(yld_dec), ql_dc, ql.Compounded, ql_freq, ql_set)
    ql_ai = ql_bond.accruedAmount(ql_set)

    assert abs(float(quote.accrued_interest) - ql_ai) < 1e-10
    # 30/360 US can be non-additive across (p, s, n) on day 31 or Feb EOM when coupon day < 30;
    # QuantLib CashFlows.npv uses 1 - YearFrac(p, s) while our engine uses w = YF(s, n)/YF(p, n).
    p_sched = generate_schedule(
        issue, maturity, frequency=freq, bdc="Unadjusted", calendar_name="NONE", eom=False
    )
    _, active_p = find_settlement_period(p_sched, settlement)
    yf_ps = year_fraction(active_p.accrual_start, settlement, dc_name)
    yf_sn = year_fraction(settlement, active_p.accrual_end, dc_name)
    yf_pn = year_fraction(active_p.accrual_start, active_p.accrual_end, dc_name)
    is_additive = abs((yf_ps + yf_sn) - yf_pn) < Decimal("1e-20")

    if is_additive:
        assert abs(float(quote.clean_price) - ql_clean) < 1e-10
        assert abs(float(quote.dirty_price) - ql_dirty) < 1e-10
    else:
        assert abs(float(quote.clean_price) - ql_clean) < 0.15
