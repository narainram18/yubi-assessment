"""Phase 9 generalization tests on fresh unseen seeds and live QuantLib cross-checks."""

from __future__ import annotations

import datetime as dt
import decimal
import random
from decimal import Decimal

import numpy as np
import pytest

from yubiprice.batch import clear_schedule_cache, price_batch
from yubiprice.cashflows import generate_cashflows
from yubiprice.config import load_registry
from yubiprice.daycount import accrued_interest, year_fraction
from yubiprice.instruments import BondTermSheet
from yubiprice.marketdata import generate_synthetic_bonds
from yubiprice.reference.engine import build_pricing_terms, price_bond
from yubiprice.risk import bump_dv01, compute_risk
from yubiprice.schedule import add_months, find_settlement_period, generate_schedule
from yubiprice.yield_solver import yield_from_price

FRESH_SEEDS = (20261209, 31415926, 27182818, 42424242, 98765432)


@pytest.mark.parametrize("seed", FRESH_SEEDS)
def test_fresh_seeds_5k_parity_and_determinism(seed: int) -> None:
    """Out-of-sample 5k bonds per fresh seed match Decimal reference & keep stable golden hash."""
    n_bonds = 5_000
    cases = generate_synthetic_bonds(n_bonds, seed=seed, include_maturity_edge=True)
    bonds = [c.bond for c in cases]
    settles = [c.settlement_date for c in cases]
    yields_f = [float(c.yield_rate) for c in cases]

    clear_schedule_cache()
    res_cold = price_batch(bonds, settles, yields_f, use_cache=False)
    res_warm = price_batch(bonds, settles, yields_f, use_cache=True)
    assert res_cold.succeeded == n_bonds
    assert res_cold.failed == 0
    assert res_cold.golden_hash() == res_warm.golden_hash()
    assert np.array_equal(res_cold.dirty_price, res_warm.dirty_price)
    assert np.array_equal(res_cold.clean_price, res_warm.clean_price)
    assert np.array_equal(res_cold.dv01, res_warm.dv01)

    ref_dirty = np.empty(n_bonds, dtype=np.float64)
    ref_clean = np.empty(n_bonds, dtype=np.float64)
    ref_ai = np.empty(n_bonds, dtype=np.float64)
    ref_mac = np.empty(n_bonds, dtype=np.float64)
    ref_mod = np.empty(n_bonds, dtype=np.float64)
    ref_conv = np.empty(n_bonds, dtype=np.float64)
    ref_dv01 = np.empty(n_bonds, dtype=np.float64)

    for i, c in enumerate(cases):
        rm = compute_risk(c.bond, c.settlement_date, c.yield_rate)
        ref_dirty[i] = float(rm.dirty_price)
        ref_clean[i] = float(rm.clean_price)
        ref_ai[i] = float(rm.dirty_price - rm.clean_price)
        ref_mac[i] = float(rm.macaulay_duration)
        ref_mod[i] = float(rm.modified_duration)
        ref_conv[i] = float(rm.convexity)
        ref_dv01[i] = float(rm.dv01)

    worst_all = 0.0
    for name, f_arr, r_arr in (
        ("dirty", res_cold.dirty_price, ref_dirty),
        ("clean", res_cold.clean_price, ref_clean),
        ("ai", res_cold.accrued_interest, ref_ai),
        ("mac", res_cold.macaulay_duration, ref_mac),
        ("mod", res_cold.modified_duration, ref_mod),
        ("conv", res_cold.convexity, ref_conv),
        ("dv01", res_cold.dv01, ref_dv01),
    ):
        rel = np.abs(f_arr - r_arr) / np.maximum(np.abs(r_arr), 1.0)
        max_rel = float(np.max(rel))
        worst_all = max(worst_all, max_rel)
        assert max_rel < 1e-12, f"seed={seed} metric={name} max_rel={max_rel:.3e}"
    print(
        f"FRESH_SEED_PARITY seed={seed} n={n_bonds} "
        f"worst_rel={worst_all:.3e} hash={res_cold.golden_hash()[:16]}"
    )


@pytest.mark.parametrize("seed", FRESH_SEEDS)
def test_fresh_seeds_invariants_i1_to_i9(seed: int) -> None:
    """Verify invariants I1..I9 directly on out-of-sample pools generated from fresh seeds."""
    reg = load_registry()
    ctx = reg.decimal_context()
    cases = generate_synthetic_bonds(300, seed=seed, include_maturity_edge=False, registry=reg)
    rng = random.Random(seed)

    sample_cases = rng.sample(cases, 40)
    for c in sample_cases:
        bond, settle, yld = c.bond, c.settlement_date, c.yield_rate
        terms = build_pricing_terms(bond, settle, registry=reg)
        q = price_bond(bond, settle, yld, registry=reg)

        # I5: dirty == clean + AI exact Decimal
        with decimal.localcontext(ctx):
            assert q.dirty_price == ctx.add(q.clean_price, q.accrued_interest)

        # I6: sum of scheduled principal == face_value
        all_cfs = generate_cashflows(bond, registry=reg)
        assert sum((cf.principal for cf in all_cfs), Decimal(0)) == bond.face_value

        # I4: AI == 0 on coupon boundaries and 0 <= AI <= period coupon
        for p in all_cfs[: min(3, len(all_cfs))]:
            ai_cpn = accrued_interest(
                p.outstanding_before,
                bond.coupon_rate,
                p.accrual_start,
                p.accrual_start,
                bond.resolved_day_count(reg),
                ref_start=p.ref_start,
                ref_end=p.ref_end,
                frequency=bond.resolved_frequency(reg),
                eom=bond.resolved_eom(reg),
                registry=reg,
            )
            assert ai_cpn == Decimal(0)

        if bond.bond_type != "zero_coupon":
            sched = generate_schedule(
                bond.issue_date,
                bond.maturity_date,
                frequency=bond.resolved_frequency(reg),
                bdc=bond.resolved_bdc(reg),
                calendar_name=bond.resolved_calendar(reg),
                eom=bond.resolved_eom(reg),
                first_coupon_date=bond.first_coupon_date,
                stub_type=bond.stub_type,
                registry=reg,
            )
            _, active = find_settlement_period(sched, settle)
            dc = bond.resolved_day_count(reg)
            fq = bond.resolved_frequency(reg)
            eom = bond.resolved_eom(reg)
            active_cf = q.remaining_cashflows[0]
            per_cpn = (
                active_cf.outstanding_before
                * bond.coupon_rate
                * year_fraction(
                    active.accrual_start,
                    active.accrual_end,
                    dc,
                    ref_start=active.ref_start,
                    ref_end=active.ref_end,
                    frequency=fq,
                    eom=eom,
                    registry=reg,
                )
            )
            assert Decimal(0) <= q.accrued_interest <= per_cpn + Decimal("1e-25")

        if terms.exponents and terms.exponents[-1] > 0:
            # I1: price -> yield round-trip
            solved = yield_from_price(bond, settle, q.clean_price, price_type="clean", registry=reg)
            assert abs(solved.yield_rate - yld) < Decimal("1e-10")

            # I2: strict monotonicity in yield
            q_up = price_bond(bond, settle, yld + Decimal("0.001"), registry=reg)
            assert q_up.dirty_price < q.dirty_price
            assert q_up.clean_price < q.clean_price

            # I8 & I9: convexity >= 0 and analytic DV01 parity
            rm = compute_risk(bond, settle, yld, registry=reg)
            assert rm.convexity >= Decimal(0)
            bump = bump_dv01(bond, settle, yld, registry=reg)
            assert abs(rm.dv01 - bump) < Decimal("1e-3")

        # I7: zero-coupon closed form
        if bond.bond_type == "zero_coupon":
            fq_z = bond.resolved_frequency(reg)
            dc_z = bond.resolved_day_count(reg)
            tau_z = year_fraction(
                settle,
                bond.maturity_date,
                dc_z,
                ref_end=bond.maturity_date,
                frequency=fq_z,
                eom=bond.resolved_eom(reg),
                registry=reg,
            )
            with decimal.localcontext(ctx):
                expected_z = bond.face_value / ctx.power(
                    Decimal(1) + yld / Decimal(fq_z), Decimal(fq_z) * tau_z
                )
            assert q.accrued_interest == Decimal(0)
            assert abs(q.clean_price - expected_z) < Decimal("1e-35")

    # I3: par property on fresh-seed unstubbed regular bonds on coupon dates
    for _ in range(8):
        yr = rng.randint(2022, 2027)
        mo = rng.randint(1, 12)
        dy = rng.randint(1, 27)
        fq = rng.choice((1, 2, 4))
        periods = rng.randint(2, 10)
        dc = rng.choice(("ACT/ACT ICMA", "30/360 US", "30E/360"))
        cpn = Decimal(rng.randint(150, 1200)) / Decimal("10000")
        issue = dt.date(yr, mo, dy)
        step_m = 12 // fq
        mat = add_months(issue, periods * step_m, eom=False)
        par_bond = BondTermSheet(
            bond_id=f"I3-{seed}",
            bond_type="fixed_bullet",
            face_value=Decimal("1000"),
            coupon_rate=cpn,
            issue_date=issue,
            maturity_date=mat,
            frequency=fq,
            day_count=dc,
            business_day_convention="Unadjusted",
            calendar="NONE",
            end_of_month=False,
        )
        cpn_settle = add_months(issue, rng.randrange(periods) * step_m, eom=False)
        pq = price_bond(par_bond, cpn_settle, cpn, registry=reg)
        assert pq.accrued_interest == Decimal(0)
        assert abs(pq.clean_price - Decimal("1000")) < Decimal("1e-35")


@pytest.mark.oracle_live
@pytest.mark.parametrize("seed", FRESH_SEEDS)
def test_live_quantlib_fresh_seeds_parity_and_documented_deviations(seed: int) -> None:
    """Live QuantLib parity across conventions plus explicit checks on known deviations."""
    import QuantLib as ql  # type: ignore[import-untyped]

    rng = random.Random(seed)
    all_dcs = (
        "ACT/ACT ICMA",
        "ACT/ACT ISDA",
        "30/360 US",
        "30E/360",
        "ACT/360",
        "ACT/365F",
    )

    for dc_name in all_dcs:
        issue = dt.date(rng.randint(2022, 2025), rng.randint(1, 12), rng.randint(1, 27))
        freq = rng.choice((1, 2, 4))
        periods = rng.randint(2, 10)
        maturity = add_months(issue, periods * (12 // freq), eom=False)
        # Keep settlement in a middle period, away from boundaries
        settle = issue + dt.timedelta(days=rng.randint(15, max(20, (maturity - issue).days // 2)))
        cpn = Decimal(rng.randint(200, 1100)) / Decimal("10000")
        yld = Decimal(rng.randint(150, 1200)) / Decimal("10000")

        bond_yf = BondTermSheet(
            bond_id=f"QL-YF-{seed}",
            bond_type="fixed_bullet",
            face_value=Decimal("100"),
            coupon_rate=cpn,
            issue_date=issue,
            maturity_date=maturity,
            frequency=freq,
            day_count=dc_name,
            business_day_convention="Unadjusted",
            calendar="NONE",
            end_of_month=False,
            discounting="yearfrac_compounded",
        )
        q_yf = price_bond(bond_yf, settle, yld)
        rm_yf = compute_risk(bond_yf, settle, yld)

        ql_iss = ql.Date(issue.day, issue.month, issue.year)
        ql_mat = ql.Date(maturity.day, maturity.month, maturity.year)
        ql_set = ql.Date(settle.day, settle.month, settle.year)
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
            "ACT/ACT ISDA": ql.ActualActual(ql.ActualActual.ISDA),
            "30/360 US": ql.Thirty360(ql.Thirty360.USA),
            "30E/360": ql.Thirty360(ql.Thirty360.European),
            "ACT/360": ql.Actual360(),
            "ACT/365F": ql.Actual365Fixed(),
        }[dc_name]
        ql_bond = ql.FixedRateBond(
            0, 100.0, sched, [float(cpn)], ql_dc, ql.Unadjusted, 100.0, ql_iss
        )
        ql_clean = ql_bond.cleanPrice(float(yld), ql_dc, ql.Compounded, ql_freq, ql_set)
        ql_dirty = ql_bond.dirtyPrice(float(yld), ql_dc, ql.Compounded, ql_freq, ql_set)
        ql_ai = ql_bond.accruedAmount(ql_set)

        # AI matches QuantLib unconditionally across all 6 day-count conventions
        assert abs(float(q_yf.accrued_interest) - ql_ai) < 1e-10

        p_sched = generate_schedule(
            issue, maturity, frequency=freq, bdc="Unadjusted", calendar_name="NONE", eom=False
        )
        _, active_p = find_settlement_period(p_sched, settle)
        yf_ps = year_fraction(active_p.accrual_start, settle, dc_name)
        yf_sn = year_fraction(settle, active_p.accrual_end, dc_name)
        yf_pn = year_fraction(active_p.accrual_start, active_p.accrual_end, dc_name)
        is_additive = abs((yf_ps + yf_sn) - yf_pn) < Decimal("1e-20")

        if is_additive:
            assert abs(float(q_yf.clean_price) - ql_clean) < 1e-10
            assert abs(float(q_yf.dirty_price) - ql_dirty) < 1e-10
            ir = ql.InterestRate(float(yld), ql_dc, ql.Compounded, ql_freq)
            ql_mod = ql.BondFunctions.duration(ql_bond, ir, ql.Duration.Modified, ql_set)
            ql_conv = ql.BondFunctions.convexity(ql_bond, ir, ql_set)
            assert abs(float(rm_yf.modified_duration) - ql_mod) < 1e-9
            assert abs(float(rm_yf.convexity) - ql_conv) < 1e-8

    # Explicitly verify the 3 documented QuantLib deviations (never skipped silently):
    # Deviation 1: 30/360 US day-31 non-additivity under street_periodic (w = YF(s,n)/YF(p,n))
    dev_30_sp = BondTermSheet(
        bond_id="DEV-30360US",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.075"),
        issue_date=dt.date(2021, 3, 22),
        maturity_date=dt.date(2025, 3, 22),
        frequency=2,
        day_count="30/360 US",
        business_day_convention="Unadjusted",
        calendar="NONE",
        end_of_month=False,
        discounting="street_periodic",
    )
    dev_30_yf = BondTermSheet(**{**dev_30_sp.model_dump(), "discounting": "yearfrac_compounded"})
    settle_d31 = dt.date(2021, 12, 31)
    q_d31_sp = price_bond(dev_30_sp, settle_d31, Decimal("0.08"))
    q_d31_yf = price_bond(dev_30_yf, settle_d31, Decimal("0.08"))
    ql_set_31 = ql.Date(31, 12, 2021)
    ql.Settings.instance().evaluationDate = ql_set_31
    sch_31 = ql.Schedule(
        ql.Date(22, 3, 2021),
        ql.Date(22, 3, 2025),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_31 = ql.FixedRateBond(
        0,
        100.0,
        sch_31,
        [0.075],
        ql.Thirty360(ql.Thirty360.USA),
        ql.Unadjusted,
        100.0,
        ql.Date(22, 3, 2021),
    )
    assert abs(float(q_d31_sp.accrued_interest) - ql_31.accruedAmount(ql_set_31)) < 1e-10
    ql_31_px = ql_31.cleanPrice(
        0.08, ql.Thirty360(ql.Thirty360.USA), ql.Compounded, ql.Semiannual, ql_set_31
    )
    diff_31_sp = abs(float(q_d31_sp.clean_price) - ql_31_px)
    diff_31_yf = abs(float(q_d31_yf.clean_price) - ql_31_px)
    assert 1e-4 < diff_31_sp < 0.05
    assert diff_31_yf < 1e-10

    # Deviations 2 & 3: ACT/360 and ACT/365F under street_periodic (integer periods vs yearfrac)
    for dc_dev, ql_dc_obj in (
        ("ACT/360", ql.Actual360()),
        ("ACT/365F", ql.Actual365Fixed()),
    ):
        b_sp = BondTermSheet(
            bond_id=f"DEV-{dc_dev}",
            bond_type="fixed_bullet",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.075"),
            issue_date=dt.date(2024, 1, 15),
            maturity_date=dt.date(2028, 1, 15),
            frequency=2,
            day_count=dc_dev,
            business_day_convention="Unadjusted",
            calendar="NONE",
            end_of_month=False,
            discounting="street_periodic",
        )
        b_yf = BondTermSheet(**{**b_sp.model_dump(), "discounting": "yearfrac_compounded"})
        s_dev = dt.date(2025, 4, 10)
        ql_s = ql.Date(10, 4, 2025)
        ql.Settings.instance().evaluationDate = ql_s
        sch_d = ql.Schedule(
            ql.Date(15, 1, 2024),
            ql.Date(15, 1, 2028),
            ql.Period(ql.Semiannual),
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )
        ql_bd = ql.FixedRateBond(
            0, 100.0, sch_d, [0.075], ql_dc_obj, ql.Unadjusted, 100.0, ql.Date(15, 1, 2024)
        )
        ql_px = ql_bd.cleanPrice(0.082, ql_dc_obj, ql.Compounded, ql.Semiannual, ql_s)

        diff_sp = abs(float(price_bond(b_sp, s_dev, Decimal("0.082")).clean_price) - ql_px)
        diff_yf = abs(float(price_bond(b_yf, s_dev, Decimal("0.082")).clean_price) - ql_px)
        assert diff_sp > 1e-4
        assert diff_yf < 1e-10
