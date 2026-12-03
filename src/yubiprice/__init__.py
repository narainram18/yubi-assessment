"""yubiprice: Deterministic, high-precision bond pricing engine."""

from yubiprice.errors import (
    BatchRowError,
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
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BatchRowError",
    "InsufficientMarketData",
    "InvalidCurve",
    "InvalidPriceOrYield",
    "InvalidSchedule",
    "InvalidTermSheet",
    "NonConvergence",
    "SettlementAfterMaturity",
    "SettlementBeforeIssue",
    "UnknownCalendar",
    "UnknownConvention",
    "YubiPriceError",
]
