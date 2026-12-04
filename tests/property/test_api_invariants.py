"""Hypothesis invariant tests for API I15 (never 500, never emit NaN/inf on fuzzed payloads)."""

from __future__ import annotations

import json
import math
from typing import Any

from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from yubiprice.api import app

_client = TestClient(app)


def _assert_no_nonfinite_json(obj: Any) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_no_nonfinite_json(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_nonfinite_json(item)


_FUZZ_VALUES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-10_000, max_value=10_000),
    st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6),
    st.text(max_size=30),
    st.lists(st.integers(), max_size=5),
)


def _reject_nonfinite_constant(token: str) -> Any:
    raise AssertionError(f"Non-finite JSON constant emitted: {token}")


@given(
    payload=st.dictionaries(
        keys=st.sampled_from(
            [
                "bond",
                "curve",
                "settlement_date",
                "yield_rate",
                "spread",
                "target_price",
                "price_type",
                "discounting",
                "allow_flat_extrapolation",
                "items",
                "orders",
                "seed",
                "unexpected_key",
            ]
        ),
        values=_FUZZ_VALUES,
        max_size=6,
    ),
    endpoint=st.sampled_from(
        ["/price", "/yield", "/risk", "/curve-price", "/ytw", "/batch", "/elasticity"]
    ),
)
@settings(max_examples=60)
def test_property_api_fuzzed_payloads_never_500_or_nan(
    payload: dict[str, Any], endpoint: str
) -> None:
    """Invariant I15: random malformed API payloads return 4xx/200 JSON without 500 or NaN."""
    resp = _client.post(endpoint, json=payload)
    assert resp.status_code != 500, f"{endpoint} returned 500 on {payload}: {resp.text}"
    parsed = json.loads(resp.text, parse_constant=_reject_nonfinite_constant)
    _assert_no_nonfinite_json(parsed)
