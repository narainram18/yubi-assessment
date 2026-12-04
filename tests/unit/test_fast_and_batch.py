"""Unit tests for Phase 4 fast vectorized engine, batch isolation, cache, and marketdata."""

from __future__ import annotations

import datetime as dt
import hashlib
import sys
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from yubiprice.batch import (
    BatchPricingResult,
    BatchYieldResult,
    clear_schedule_cache,
    get_schedule_cache_stats,
    price_batch,
    term_sheet_hash,
    term_sheet_key,
    yield_batch,
)
from yubiprice.errors import InvalidPriceOrYield, InvalidTermSheet
from yubiprice.fast.engine import (
    BatchMatrixInputs,
    build_fast_terms,
    pack_batch_matrices,
    price_fast_matrices,
)
from yubiprice.instruments import BondTermSheet
from yubiprice.marketdata import generate_synthetic_bonds
from yubiprice.reference.engine import price_bond
from yubiprice.risk import compute_risk


def _sample_bond(bond_id: str = "B1", day_count: str = "ACT/ACT ICMA") -> BondTermSheet:
    return BondTermSheet(
        bond_id=bond_id,
        bond_type="fixed_bullet",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.075"),
        issue_date=dt.date(2024, 1, 15),
        maturity_date=dt.date(2029, 1, 15),
        frequency=2,
        day_count=day_count,
        business_day_convention="Unadjusted",
        calendar="NONE",
        end_of_month=False,
    )


@pytest.mark.container
def test_padding_masking_invariance_is_bit_identical() -> None:
    """Changing matrix padding width M must produce bit-identical outputs per bond."""
    b1 = _sample_bond("SHORT", "ACT/ACT ICMA")
    b2 = BondTermSheet(
        bond_id="LONG",
        bond_type="fixed_bullet",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.08"),
        issue_date=dt.date(2024, 1, 15),
        maturity_date=dt.date(2044, 1, 15),
        frequency=2,
        day_count="ACT/365F",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    settle = dt.date(2025, 4, 10)
    t1 = build_fast_terms(b1, settle)
    t2 = build_fast_terms(b2, settle)

    m_small = pack_batch_matrices([t1])
    y_small = np.array([0.072], dtype=np.float64)
    res_small = price_fast_matrices(m_small, y_small)

    # Pad b1 to width of 20y bond (M=38) and also manually pad to M=120 with garbage unmasked cols
    m_pair = pack_batch_matrices([t1, t2])
    res_pair = price_fast_matrices(m_pair, np.array([0.072, 0.065], dtype=np.float64))

    assert res_small.dirty_price[0] == res_pair.dirty_price[0]
    assert res_small.clean_price[0] == res_pair.clean_price[0]
    assert res_small.macaulay_duration[0] == res_pair.macaulay_duration[0]
    assert res_small.modified_duration[0] == res_pair.modified_duration[0]
    assert res_small.convexity[0] == res_pair.convexity[0]
    assert res_small.dv01[0] == res_pair.dv01[0]

    # Put extreme sentinel values in masked-out columns to prove mask completely isolates padding
    extra_cols = 80
    n, m = m_small.cashflows.shape
    cf_poisoned = np.pad(m_small.cashflows, ((0, 0), (0, extra_cols)), constant_values=1e99)
    exp_poisoned = np.pad(m_small.exponents, ((0, 0), (0, extra_cols)), constant_values=-999.0)
    t_poisoned = np.pad(m_small.times_years, ((0, 0), (0, extra_cols)), constant_values=1e50)
    mask_poisoned = np.pad(m_small.mask, ((0, 0), (0, extra_cols)), constant_values=False)

    res_poisoned = price_fast_matrices(
        BatchMatrixInputs(
            cashflows=cf_poisoned,
            exponents=exp_poisoned,
            times_years=t_poisoned,
            mask=mask_poisoned,
            accrued_interest=m_small.accrued_interest,
            frequencies=m_small.frequencies,
        ),
        y_small,
    )
    assert res_poisoned.dirty_price[0] == res_small.dirty_price[0]
    assert res_poisoned.dv01[0] == res_small.dv01[0]


def test_fast_matrix_rejects_nonfinite_and_singularity_inputs() -> None:
    """I15: Fast matrix kernel rejects NaN/inf and (1 + y/f) <= 0 with typed errors."""
    t1 = build_fast_terms(_sample_bond(), dt.date(2025, 4, 10))
    mat = pack_batch_matrices([t1])
    with pytest.raises(InvalidPriceOrYield):
        price_fast_matrices(mat, np.array([float("nan")], dtype=np.float64))
    with pytest.raises(InvalidPriceOrYield):
        price_fast_matrices(mat, np.array([float("inf")], dtype=np.float64))
    with pytest.raises(InvalidPriceOrYield):
        price_fast_matrices(mat, np.array([-2.0], dtype=np.float64))


def test_batch_empty_single_duplicate_and_cache_switch() -> None:
    """Batch engine handles empty, single, duplicate bonds and tracks schedule cache hits."""
    clear_schedule_cache()
    empty = price_batch([], dt.date(2025, 4, 10), [])
    assert isinstance(empty, BatchPricingResult)
    assert empty.total == 0
    assert empty.succeeded == 0
    assert empty.failed == 0
    assert len(empty.dirty_price) == 0

    b = _sample_bond("DUP")
    settle = dt.date(2025, 4, 10)
    single = price_batch([b], settle, [0.075], use_cache=True)
    assert single.succeeded == 1
    assert single.failed == 0
    ref_q = price_bond(b, settle, Decimal("0.075"))
    ref_r = compute_risk(b, settle, Decimal("0.075"))
    assert abs(single.clean_price[0] - float(ref_q.clean_price)) < 1e-11
    assert abs(single.dv01[0] - float(ref_r.dv01)) < 1e-12

    # Duplicates hit cache when use_cache=True and bypass cache when use_cache=False
    clear_schedule_cache()
    dup_cached = price_batch([b, b, b, b], settle, [0.06, 0.07, 0.08, 0.09], use_cache=True)
    stats_cached = get_schedule_cache_stats()
    assert dup_cached.succeeded == 4
    assert stats_cached["misses"] == 1
    assert stats_cached["hits"] == 3

    clear_schedule_cache()
    dup_uncached = price_batch([b, b, b, b], settle, [0.06, 0.07, 0.08, 0.09], use_cache=False)
    assert np.array_equal(dup_cached.dirty_price, dup_uncached.dirty_price)
    assert get_schedule_cache_stats() == {"hits": 0, "misses": 0, "size": 0}


@pytest.mark.container
def test_batch_per_row_error_isolation_never_poisons_valid_rows() -> None:
    """Invalid/degenerate rows fail with typed errors locally without corrupting good rows."""
    good1 = _sample_bond("GOOD1")
    good2 = _sample_bond("GOOD2", "ACT/365F")
    bad_dict = {"bond_id": "BAD_FACE", "face_value": -100, "issue_date": "2024-01-15",
                "maturity_date": "2026-01-15"}
    bad_unknown_dc = {
        "bond_id": "BAD_DC",
        "face_value": 100,
        "coupon_rate": 0.05,
        "issue_date": "2024-01-15",
        "maturity_date": "2026-01-15",
        "day_count": "NO_SUCH_DC",
    }

    settle = dt.date(2025, 4, 10)
    res = price_batch(
        [good1, bad_dict, good1, bad_unknown_dc, good1, good2, good1],
        [
            settle,
            settle,
            dt.date(2030, 1, 1),   # SettlementAfterMaturity
            settle,
            dt.date(2023, 1, 1),   # SettlementBeforeIssue
            settle,
            settle,
        ],
        [0.07, 0.05, 0.05, 0.05, 0.05, 0.075, float("nan")],  # NaN yield
    )

    assert res.total == 7
    assert res.succeeded == 2
    assert res.failed == 5
    assert list(res.ok_mask) == [True, False, False, False, False, True, False]

    # Failed rows must never contain NaN/inf in columnar arrays
    assert np.all(np.isfinite(res.dirty_price))
    assert np.all(np.isfinite(res.clean_price))
    assert res.errors[1].error_type == "InvalidTermSheet"
    assert res.errors[2].error_type == "SettlementAfterMaturity"
    assert res.errors[3].error_type == "UnknownConvention"
    assert res.errors[4].error_type == "SettlementBeforeIssue"
    assert res.errors[6].error_type == "InvalidPriceOrYield"

    # Good rows match reference engine precisely
    ref0 = float(price_bond(good1, settle, Decimal("0.07")).clean_price)
    ref5 = float(price_bond(good2, settle, Decimal("0.075")).clean_price)
    assert abs(res.clean_price[0] - ref0) < 1e-11
    assert abs(res.clean_price[5] - ref5) < 1e-11


def test_yield_batch_vectorized_and_error_isolation() -> None:
    """Vectorized yield_batch solves valid bonds accurately and isolates unreachable prices."""
    b1 = _sample_bond("YB1", "ACT/ACT ICMA")
    b2 = _sample_bond("YB2", "ACT/365F")
    b_30360 = BondTermSheet(
        bond_id="DAY3031",
        bond_type="fixed_bullet",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        issue_date=dt.date(2024, 10, 2),
        maturity_date=dt.date(2025, 3, 31),
        frequency=2,
        day_count="30E/360",
        business_day_convention="Unadjusted",
        calendar="NONE",
    )
    settle = dt.date(2025, 4, 10)
    p1 = float(price_bond(b1, settle, Decimal("0.085")).clean_price)
    p2 = float(price_bond(b2, settle, Decimal("-0.025")).clean_price)

    y_res = yield_batch(
        [b1, b1, b2, b_30360, b1],
        [settle, settle, settle, dt.date(2025, 3, 30), b1.maturity_date],
        [p1, -50.0, p2, 1024.72, 1000.0],
        price_type="clean",
    )
    assert isinstance(y_res, BatchYieldResult)
    assert list(y_res.ok_mask) == [True, False, True, False, False]
    assert abs(y_res.yield_rate[0] - 0.085) < 1e-11
    assert abs(y_res.yield_rate[2] - (-0.025)) < 1e-11
    assert y_res.errors[1].error_type == "NonConvergence"
    assert y_res.errors[3].error_type == "NonConvergence"
    assert y_res.errors[4].error_type == "NonConvergence"


def test_marketdata_seeded_generator_coverage_and_determinism() -> None:
    """Synthetic bond generator requires seed, is deterministic, and covers all conventions."""
    with pytest.raises(TypeError):
        generate_synthetic_bonds(10)  # type: ignore[call-arg]

    c1 = generate_synthetic_bonds(120, seed=12345, include_maturity_edge=True)
    c2 = generate_synthetic_bonds(120, seed=12345, include_maturity_edge=True)
    assert c1 == c2

    dcs = {c.bond.day_count for c in c1}
    bdcs = {c.bond.business_day_convention for c in c1}
    freqs = {c.bond.frequency for c in c1}
    types = {c.bond.bond_type for c in c1}
    assert dcs == {"30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA"}
    assert bdcs == {"Following", "Modified Following", "Preceding", "Unadjusted"}
    assert freqs == {1, 2, 4, 12}
    assert types == {"fixed_bullet", "zero_coupon", "amortizing"}


def test_batch_chunking_is_bit_identical_to_unchunked() -> None:
    """Chunked price_batch and yield_batch produce bit-identical outputs to unchunked."""
    cases = generate_synthetic_bonds(150, seed=4242, include_maturity_edge=True)
    bonds = [c.bond for c in cases]
    settles = [c.settlement_date for c in cases]
    yields = [float(c.yield_rate) for c in cases]

    unchunked = price_batch(bonds, settles, yields, chunk_size=None)
    chunk7 = price_batch(bonds, settles, yields, chunk_size=7)
    chunk64 = price_batch(bonds, settles, yields, chunk_size=64)

    assert unchunked.golden_hash() == chunk7.golden_hash() == chunk64.golden_hash()
    assert np.array_equal(unchunked.dirty_price, chunk7.dirty_price)
    assert np.array_equal(unchunked.dv01, chunk64.dv01)

    # Also test yield_batch chunking invariance on non-maturity, positive-exponent subset
    valid_cases = [c for c in cases[:80] if c.settlement_date < c.bond.maturity_date]
    vb = [c.bond for c in valid_cases]
    vs = [c.settlement_date for c in valid_cases]
    vp = [
        float(price_bond(c.bond, c.settlement_date, c.yield_rate).clean_price)
        for c in valid_cases
    ]
    y_full = yield_batch(vb, vs, vp, chunk_size=None)
    y_c9 = yield_batch(vb, vs, vp, chunk_size=9)
    assert np.array_equal(y_full.ok_mask, y_c9.ok_mask)
    assert np.array_equal(y_full.yield_rate, y_c9.yield_rate)

    with pytest.raises(InvalidTermSheet):
        price_batch(bonds[:5], settles[:5], yields[:5], chunk_size=0)


def test_term_sheet_key_and_hash_equality_and_no_10k_collisions() -> None:
    """Structural key/hash match BondTermSheet equality and have 0 collisions across 10k bonds."""
    b_a = BondTermSheet(
        bond_id="EQ-1",
        bond_type="fixed_bullet",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.050"),
        issue_date=dt.date(2023, 1, 15),
        maturity_date=dt.date(2028, 1, 15),
        frequency=2,
        day_count="ACT/ACT ICMA",
    )
    b_b = BondTermSheet(
        bond_id="EQ-1",
        bond_type="fixed_bullet",
        face_value=Decimal("100.00"),
        coupon_rate=Decimal("0.05"),
        issue_date=dt.date(2023, 1, 15),
        maturity_date=dt.date(2028, 1, 15),
        frequency=2,
        day_count="ACT/ACT ICMA",
    )
    assert b_a == b_b
    assert term_sheet_key(b_a) == term_sheet_key(b_b)
    assert term_sheet_hash(b_a) == term_sheet_hash(b_b)

    b_diff = BondTermSheet(**{**b_a.model_dump(), "coupon_rate": Decimal("0.051")})
    assert term_sheet_key(b_a) != term_sheet_key(b_diff)
    assert term_sheet_hash(b_a) != term_sheet_hash(b_diff)

    cases = generate_synthetic_bonds(10_000, seed=9090, include_maturity_edge=True)
    keys = {term_sheet_key(c.bond) for c in cases}
    hashes = {term_sheet_hash(c.bond) for c in cases}
    assert len(keys) == 10_000
    assert len(hashes) == 10_000


def test_batch_preserves_exact_golden_hash_before_and_after_optimization() -> None:
    """Phase 8b optimizations keep IEEE-754 batch price & yield outputs bit-identical."""
    cases = generate_synthetic_bonds(500, seed=8842, include_maturity_edge=True)
    bonds = [c.bond for c in cases]
    settles = [c.settlement_date for c in cases]
    yields = [float(c.yield_rate) for c in cases]

    clear_schedule_cache()
    res_uncached = price_batch(bonds, settles, yields, use_cache=False)
    res_cached = price_batch(bonds, settles, yields, use_cache=True)
    res_chunked = price_batch(bonds, settles, yields, use_cache=True, chunk_size=37)
    assert res_uncached.golden_hash() == res_cached.golden_hash() == res_chunked.golden_hash()

    non_mat = [i for i, c in enumerate(cases) if c.settlement_date < c.bond.maturity_date]
    yb = [bonds[i] for i in non_mat]
    ys = [settles[i] for i in non_mat]
    yc = [float(res_uncached.clean_price[i]) for i in non_mat]
    y_uncached = yield_batch(yb, ys, yc, use_cache=False)
    y_cached = yield_batch(yb, ys, yc, use_cache=True)
    y_chunked = yield_batch(yb, ys, yc, use_cache=True, chunk_size=29)

    def _yhash(yr: BatchYieldResult) -> str:
        digest = hashlib.sha256()
        digest.update(yr.ok_mask.tobytes())
        digest.update(yr.yield_rate.tobytes())
        return digest.hexdigest()

    assert _yhash(y_uncached) == _yhash(y_cached) == _yhash(y_chunked)

    # Also verify exact match against Windows pre-8b reference hashes when running on win32
    # (cross-OS libm implementations can differ by 1 ULP on transcendental exp/log1p).
    if sys.platform == "win32":
        expected_win_p = "e498a1de31ff1b4c5e83251913fbe32c1e47f390eacdabea971be8fd9f472a79"
        expected_win_y = "51492bb229fe5b0664408de70b26e80115467f518c7de6d95d77d48bd11abf5f"
        assert res_uncached.golden_hash() == expected_win_p
        assert _yhash(y_cached) == expected_win_y


def test_batch_warm_cache_avoids_repeated_schedule_and_path_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm-cache batch avoids generate_schedule and per-row load_registry/load_calendar."""
    import yubiprice.fast.engine as fast_eng
    import yubiprice.instruments as inst_mod
    from yubiprice.config import load_registry
    from yubiprice.schedule import generate_schedule

    reg = load_registry()
    cases = generate_synthetic_bonds(60, seed=31337, registry=reg)
    assert any(c.bond.bond_type == "amortizing" for c in cases)
    bonds = [c.bond for c in cases]
    settles = [c.settlement_date for c in cases]
    yields = [float(c.yield_rate) for c in cases]

    clear_schedule_cache()
    _ = price_batch(bonds, settles, yields, use_cache=True, registry=reg)

    calls: dict[str, int] = {"sched": 0, "reg": 0}
    real_sched = generate_schedule

    def _counting_sched(*args: Any, **kwargs: Any) -> Any:
        calls["sched"] += 1
        return real_sched(*args, **kwargs)

    def _counting_reg(*args: Any, **kwargs: Any) -> Any:
        calls["reg"] += 1
        return reg

    monkeypatch.setattr(fast_eng, "generate_schedule", _counting_sched)
    monkeypatch.setattr(inst_mod, "generate_schedule", _counting_sched)
    monkeypatch.setattr(inst_mod, "load_registry", _counting_reg)

    res = price_batch(bonds, settles, yields, use_cache=True, registry=reg)
    assert res.succeeded == len(cases)
    assert calls["sched"] == 0
    assert calls["reg"] == 0
