"""Determinism invariant tests for Phase 4 batch engine (I10)."""

from __future__ import annotations

import hashlib
import random

import numpy as np
import pytest

from yubiprice.batch import price_batch
from yubiprice.marketdata import generate_synthetic_bonds
from yubiprice.risk import compute_risk

pytestmark = pytest.mark.container


def test_invariant_i10_repeated_runs_and_shuffled_order_bit_identical() -> None:
    """I10: Repeated runs and shuffled batch order produce bit-identical float64 outputs."""
    cases = generate_synthetic_bonds(500, seed=20261204, include_maturity_edge=True)
    bonds = [c.bond for c in cases]
    settles = [c.settlement_date for c in cases]
    yields = [float(c.yield_rate) for c in cases]

    res1 = price_batch(bonds, settles, yields, use_cache=False)
    res2 = price_batch(bonds, settles, yields, use_cache=True)
    assert res1.golden_hash() == res2.golden_hash()
    assert np.array_equal(res1.dirty_price, res2.dirty_price)
    assert np.array_equal(res1.clean_price, res2.clean_price)
    assert np.array_equal(res1.dv01, res2.dv01)

    # Shuffle rows across 3 independent permutations and verify per-bond bit identity.
    rng = random.Random(99)
    indices = list(range(len(cases)))
    for _ in range(3):
        rng.shuffle(indices)
        shuf_res = price_batch(
            [bonds[i] for i in indices],
            [settles[i] for i in indices],
            [yields[i] for i in indices],
            use_cache=False,
        )
        inv = np.empty(len(indices), dtype=np.intp)
        for pos, orig_idx in enumerate(indices):
            inv[orig_idx] = pos
        assert np.array_equal(shuf_res.dirty_price[inv], res1.dirty_price)
        assert np.array_equal(shuf_res.clean_price[inv], res1.clean_price)
        assert np.array_equal(shuf_res.accrued_interest[inv], res1.accrued_interest)
        assert np.array_equal(shuf_res.macaulay_duration[inv], res1.macaulay_duration)
        assert np.array_equal(shuf_res.modified_duration[inv], res1.modified_duration)
        assert np.array_equal(shuf_res.convexity[inv], res1.convexity)
        assert np.array_equal(shuf_res.dv01[inv], res1.dv01)


def test_invariant_i10_golden_hash_regression() -> None:
    """I10: Golden hashes match across runs/OS for Decimal exact and quantized float64 outputs."""
    cases = generate_synthetic_bonds(200, seed=7777)

    # 1. Intra-platform IEEE-754 bit-level identity across repeated fast batch runs.
    res_a = price_batch(
        [c.bond for c in cases],
        [c.settlement_date for c in cases],
        [float(c.yield_rate) for c in cases],
        use_cache=False,
    )
    res_b = price_batch(
        [c.bond for c in cases],
        [c.settlement_date for c in cases],
        [float(c.yield_rate) for c in cases],
        use_cache=True,
    )
    assert res_a.golden_hash() == res_b.golden_hash()

    # 2. Cross-OS/CPU quantized float64 golden hash (invariant to 1-ULP libm/SIMD differences).
    qh = hashlib.sha256()
    for arr in (
        res_a.dirty_price,
        res_a.clean_price,
        res_a.accrued_interest,
        res_a.macaulay_duration,
        res_a.modified_duration,
        res_a.convexity,
        res_a.dv01,
    ):
        qh.update(np.round(arr, 10).tobytes())
    assert qh.hexdigest() == "3153de6073fc8b88eca8af694a1df0f7a038547b31d38c59641b370be3c04c1d"

    # 3. Cross-OS exact Decimal reference golden hash (first 50 cases).
    dh = hashlib.sha256()
    for c in cases[:50]:
        rm = compute_risk(c.bond, c.settlement_date, c.yield_rate)
        dh.update(f"{rm.dirty_price}|{rm.clean_price}|{rm.macaulay_duration}|{rm.dv01}".encode())
    assert dh.hexdigest() == "4685d2035e60bb605e3abf2b4b684d5b6bb2c556e89377722b7c0f13df7ab0f5"
