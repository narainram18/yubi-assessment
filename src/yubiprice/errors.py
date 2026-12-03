"""Typed failure hierarchy for yubiprice.

All invalid inputs, unsupported conventions, solver failures, and non-finite
numerical states raise an explicit ``YubiPriceError`` subclass with structured
diagnostics rather than returning ``NaN``, ``inf``, or failing silently.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any


class YubiPriceError(Exception):
    """Base typed exception for all deterministic pricing engine failures."""

    code: str = "YUBI_PRICE_ERROR"

    def __init__(self, message: str, *, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = dict(context) if context is not None else {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize error details for structured batch and API reporting."""
        return {
            "error_type": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "context": self.context,
        }


class InvalidTermSheet(YubiPriceError):
    """Raised when a bond term sheet has contradictory or malformed fields."""

    code = "INVALID_TERM_SHEET"


class SettlementAfterMaturity(InvalidTermSheet):
    """Raised when the settlement date is strictly after the maturity date."""

    code = "SETTLEMENT_AFTER_MATURITY"


class SettlementBeforeIssue(InvalidTermSheet):
    """Raised when the settlement date precedes the bond issue date."""

    code = "SETTLEMENT_BEFORE_ISSUE"


class UnknownConvention(YubiPriceError):
    """Raised when a day-count, business-day, frequency, or rounding rule is unknown."""

    code = "UNKNOWN_CONVENTION"


class UnknownCalendar(UnknownConvention):
    """Raised when a requested holiday calendar identifier is not registered."""

    code = "UNKNOWN_CALENDAR"


class InvalidSchedule(YubiPriceError):
    """Raised when coupon or principal schedules violate ordering or face-value invariants."""

    code = "INVALID_SCHEDULE"


class InvalidPriceOrYield(YubiPriceError):
    """Raised when price, yield, or discount inputs are non-finite or out of domain."""

    code = "INVALID_PRICE_OR_YIELD"


class NonConvergence(YubiPriceError):
    """Raised when a root-finding solver (YTM or Z-spread) fails to converge."""

    code = "NON_CONVERGENCE"

    def __init__(
        self,
        message: str,
        *,
        iterations: int | None = None,
        bracket: tuple[Decimal | float, Decimal | float] | None = None,
        last_estimate: Decimal | float | None = None,
        residual: Decimal | float | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        merged_context: dict[str, Any] = dict(context) if context is not None else {}
        if iterations is not None:
            merged_context["iterations"] = iterations
        if bracket is not None:
            merged_context["bracket"] = bracket
        if last_estimate is not None:
            merged_context["last_estimate"] = last_estimate
        if residual is not None:
            merged_context["residual"] = residual
        super().__init__(message, context=merged_context)
        self.iterations = iterations
        self.bracket = bracket
        self.last_estimate = last_estimate
        self.residual = residual


class InvalidCurve(YubiPriceError):
    """Raised when a zero/discount curve is empty, unsorted, or contains invalid tenors."""

    code = "INVALID_CURVE"


class InsufficientMarketData(YubiPriceError):
    """Raised when order-book data is insufficient or degenerate for elasticity fitting."""

    code = "INSUFFICIENT_MARKET_DATA"


class BatchRowError(YubiPriceError):
    """Structured error wrapper for isolating single-row failures in batch execution."""

    code = "BATCH_ROW_ERROR"
