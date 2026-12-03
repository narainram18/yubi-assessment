"""Shared pytest fixtures and custom marker handling for yubiprice tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from hypothesis import settings

# Disable Hypothesis 200ms wall-clock deadline so cold imports (e.g. QuantLib)
# and shared CI runners never fail spuriously on the first example.
settings.register_profile("yubiprice", deadline=None)
settings.load_profile("yubiprice")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``oracle_live`` tests automatically when QuantLib is unavailable."""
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
