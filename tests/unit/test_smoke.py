"""Smoke tests verifying package exports, typed errors, and conventions registry."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from yubiprice import (
    InsufficientMarketData,
    InvalidCurve,
    InvalidPriceOrYield,
    InvalidSchedule,
    InvalidTermSheet,
    NonConvergence,
    SettlementAfterMaturity,
    SettlementBeforeIssue,
    UnknownCalendar,
    UnknownConvention,
    YubiPriceError,
    __version__,
)
from yubiprice.config import load_registry

pytestmark = pytest.mark.container


def test_package_version_and_registry_smoke() -> None:
    """Package version is set and default conventions registry loads cleanly."""
    assert __version__ == "0.1.0"
    reg = load_registry()
    assert reg.defaults.day_count in reg.day_counts


def test_typed_exception_hierarchy_and_diagnostics() -> None:
    """Typed errors inherit from YubiPriceError and preserve structured diagnostics."""
    err_classes = [
        InvalidTermSheet,
        SettlementAfterMaturity,
        SettlementBeforeIssue,
        UnknownConvention,
        UnknownCalendar,
        InvalidSchedule,
        InvalidPriceOrYield,
        NonConvergence,
        InvalidCurve,
        InsufficientMarketData,
    ]
    for cls in err_classes:
        assert issubclass(cls, YubiPriceError)

    nc = NonConvergence(
        "Solver failed to bracket root",
        iterations=100,
        bracket=(-0.5, 2.0),
        last_estimate=0.075,
        residual=1e-4,
    )
    payload = nc.to_dict()
    assert payload["error_type"] == "NonConvergence"
    assert payload["code"] == "NON_CONVERGENCE"
    assert payload["context"]["iterations"] == 100
    assert payload["context"]["bracket"] == (-0.5, 2.0)

    with pytest.raises(SettlementAfterMaturity):
        raise SettlementAfterMaturity("Settlement 2030-01-01 > maturity 2029-01-01")


def test_conventions_yaml_loads_expected_registries(repo_root: Path) -> None:
    """Registry config parses cleanly and defines required day-count/BDC/frequency keys."""
    cfg_path = repo_root / "config" / "conventions.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert "day_counts" in data
    for dc in ("30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA"):
        assert dc in data["day_counts"]
    assert set(data["business_day_conventions"]) == {
        "Following",
        "Modified Following",
        "Preceding",
        "Unadjusted",
    }
    assert data["frequencies"] == {
        "ANNUAL": 1,
        "SEMI_ANNUAL": 2,
        "QUARTERLY": 4,
        "MONTHLY": 12,
    }
