"""Shared pytest fixtures and custom marker handling for yubiprice tests."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
from hypothesis import settings

# Disable Hypothesis 200ms wall-clock deadline so cold imports (e.g. QuantLib)
# and shared CI runners never fail spuriously on the first example.
settings.register_profile("yubiprice", deadline=None)
settings.register_profile("stress", deadline=None, max_examples=2000)
_ACTIVE_HYPOTHESIS_PROFILE = os.environ.get("HYPOTHESIS_PROFILE", "yubiprice")
settings.load_profile(_ACTIVE_HYPOTHESIS_PROFILE)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Apply stress Hypothesis profile example count & skip oracle_live when QuantLib absent."""
    if _ACTIVE_HYPOTHESIS_PROFILE == "stress":
        target_examples = settings.default.max_examples
        for item in items:
            obj = getattr(item, "obj", None)
            if obj is not None and getattr(obj, "is_hypothesis_test", False):
                cur = getattr(obj, "_hypothesis_internal_use_settings", None)
                if cur is not None:
                    obj._hypothesis_internal_use_settings = settings(
                        cur, max_examples=target_examples, deadline=None
                    )

    if importlib.util.find_spec("QuantLib") is not None:
        return
    skip_oracle = pytest.mark.skip(reason="QuantLib dev-only oracle not installed")
    for item in items:
        if "oracle_live" in item.keywords:
            item.add_marker(skip_oracle)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the absolute path to the repository root."""
    return Path(__file__).resolve().parent.parent
