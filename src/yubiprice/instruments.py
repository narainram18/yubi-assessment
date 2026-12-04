"""Strict Pydantic v2 bond term-sheet models for yubiprice (Phase 2).

Validates fixed-coupon bullet, zero-coupon, and amortizing bond structures,
normalizes financial scalars into exact ``Decimal`` values, and raises typed
``YubiPriceError`` exceptions on malformed or contradictory specifications.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from yubiprice.calendar import BusinessCalendar
from yubiprice.config import ConventionRegistry, load_registry
from yubiprice.errors import (
    InvalidPriceOrYield,
    InvalidSchedule,
    InvalidTermSheet,
    UnknownConvention,
)
from yubiprice.schedule import CouponPeriod, generate_schedule

BondType = Literal["fixed_bullet", "zero_coupon", "amortizing"]
StubChoice = Literal["short_first", "long_first"]
DiscountingMethod = Literal["street_periodic", "yearfrac_compounded"]


def _coerce_decimal(value: Any, *, field_name: str) -> Decimal:
    """Convert int/str/Decimal/finite-JSON-number to finite ``Decimal``."""
    if isinstance(value, bool):
        raise InvalidTermSheet(
            f"Field {field_name!r} cannot be boolean",
            context={"field": field_name, "value": value},
        )
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, str, float)):
        try:
            dec = Decimal(str(value))
        except InvalidOperation as exc:
            raise InvalidPriceOrYield(
                f"Invalid numeric value for {field_name!r}: {value!r}",
                context={"field": field_name, "value": repr(value)},
            ) from exc
    else:
        raise InvalidTermSheet(
            f"Expected numeric value for {field_name!r}, got {type(value).__name__}",
            context={"field": field_name},
        )

    if not dec.is_finite():
        raise InvalidPriceOrYield(
            f"Non-finite value for {field_name!r}: {value!r}",
            context={"field": field_name, "value": repr(value)},
        )
    return dec


class PrincipalPayment(BaseModel):
    """Single scheduled principal amortization event."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date: dt.date
    amount: Decimal

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, value: Any) -> Decimal:
        amt = _coerce_decimal(value, field_name="amount")
        if amt <= 0:
            raise InvalidSchedule(
                f"Principal amortization amount must be positive, got {amt}",
                context={"amount": str(amt)},
            )
        return amt


class OptionScheduleItem(BaseModel):
    """Single embedded call or put exercise event (date and clean redemption price)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date: dt.date
    price: Decimal

    @field_validator("price", mode="before")
    @classmethod
    def _validate_price(cls, value: Any) -> Decimal:
        px = _coerce_decimal(value, field_name="price")
        if px <= 0:
            raise InvalidSchedule(
                f"Option redemption price must be strictly positive, got {px}",
                context={"price": str(px)},
            )
        return px


def _validate_option_schedule(
    kind: str,
    items: tuple[OptionScheduleItem, ...] | None,
    issue_date: dt.date,
    maturity_date: dt.date,
) -> None:
    if items is None:
        return
    if not items:
        raise InvalidSchedule(
            f"{kind}_schedule cannot be empty when supplied; omit or pass None instead",
            context={"schedule": kind},
        )
    prev_date: dt.date | None = None
    for item in items:
        if item.date <= issue_date or item.date >= maturity_date:
            raise InvalidSchedule(
                f"{kind}_schedule date {item.date.isoformat()} must fall strictly between "
                f"issue_date {issue_date.isoformat()} and "
                f"maturity_date {maturity_date.isoformat()}",
                context={
                    "schedule": kind,
                    "date": item.date.isoformat(),
                    "issue_date": issue_date.isoformat(),
                    "maturity_date": maturity_date.isoformat(),
                },
            )
        if prev_date is not None and item.date <= prev_date:
            raise InvalidSchedule(
                f"{kind}_schedule dates must be strictly increasing",
                context={
                    "schedule": kind,
                    "prev": prev_date.isoformat(),
                    "curr": item.date.isoformat(),
                },
            )
        prev_date = item.date


class BondTermSheet(BaseModel):
    """Strict, immutable bond term-sheet schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str = "BOND"
    bond_type: BondType = "fixed_bullet"
    face_value: Decimal
    coupon_rate: Decimal = Decimal("0")
    issue_date: dt.date
    maturity_date: dt.date
    frequency: int | str | None = None
    day_count: str | None = None
    business_day_convention: str | None = None
    calendar: str | None = None
    end_of_month: bool | None = None
    first_coupon_date: dt.date | None = None
    stub_type: StubChoice = "short_first"
    discounting: DiscountingMethod | None = None
    amortization_schedule: tuple[PrincipalPayment, ...] | None = None
    call_schedule: tuple[OptionScheduleItem, ...] | None = None
    put_schedule: tuple[OptionScheduleItem, ...] | None = None

    @field_validator("discounting", mode="before")
    @classmethod
    def _validate_discounting(cls, value: Any) -> DiscountingMethod | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise UnknownConvention(
                f"Unknown discounting method: {value!r}",
                context={"discounting": repr(value)},
            )
        load_registry().require_discounting(value)
        return value  # type: ignore[return-value]

    @field_validator("face_value", mode="before")
    @classmethod
    def _validate_face_value(cls, value: Any) -> Decimal:
        face = _coerce_decimal(value, field_name="face_value")
        if face <= 0:
            raise InvalidTermSheet(
                f"face_value must be strictly positive, got {face}",
                context={"face_value": str(face)},
            )
        return face

    @field_validator("coupon_rate", mode="before")
    @classmethod
    def _validate_coupon_rate(cls, value: Any) -> Decimal:
        rate = _coerce_decimal(value, field_name="coupon_rate")
        if rate < 0:
            raise InvalidTermSheet(
                f"coupon_rate cannot be negative, got {rate}",
                context={"coupon_rate": str(rate)},
            )
        return rate

    @model_validator(mode="after")
    def _validate_structure_and_defaults(self) -> BondTermSheet:
        if self.maturity_date <= self.issue_date:
            raise InvalidTermSheet(
                f"maturity_date {self.maturity_date.isoformat()} must be after "
                f"issue_date {self.issue_date.isoformat()}",
                context={
                    "issue_date": self.issue_date.isoformat(),
                    "maturity_date": self.maturity_date.isoformat(),
                },
            )
        if self.first_coupon_date is not None and (
            self.first_coupon_date <= self.issue_date
            or self.first_coupon_date > self.maturity_date
        ):
            raise InvalidTermSheet(
                "first_coupon_date must satisfy issue_date < first_coupon_date <= maturity_date",
                context={
                    "issue_date": self.issue_date.isoformat(),
                    "first_coupon_date": self.first_coupon_date.isoformat(),
                    "maturity_date": self.maturity_date.isoformat(),
                },
            )
        if self.bond_type == "zero_coupon":
            if self.coupon_rate != 0:
                raise InvalidTermSheet(
                    f"zero_coupon bond must have coupon_rate == 0, got {self.coupon_rate}",
                    context={"coupon_rate": str(self.coupon_rate)},
                )
            if self.amortization_schedule:
                raise InvalidTermSheet("zero_coupon bond cannot define an amortization_schedule")
        elif self.bond_type == "fixed_bullet":
            if self.amortization_schedule:
                raise InvalidTermSheet("fixed_bullet bond cannot define an amortization_schedule")
        elif self.bond_type == "amortizing" and not self.amortization_schedule:
            raise InvalidTermSheet("amortizing bond requires a non-empty amortization_schedule")

        _validate_option_schedule("call", self.call_schedule, self.issue_date, self.maturity_date)
        _validate_option_schedule("put", self.put_schedule, self.issue_date, self.maturity_date)

        self.validate_with_registry(load_registry())
        return self

    def resolved_frequency(self, registry: ConventionRegistry | None = None) -> int:
        """Resolve payment/compounding frequency using term sheet or registry default."""
        reg = registry if registry is not None else load_registry()
        return reg.resolve_frequency(
            self.frequency if self.frequency is not None else reg.defaults.frequency
        )

    def resolved_day_count(self, registry: ConventionRegistry | None = None) -> str:
        """Resolve day-count convention name using term sheet or registry default."""
        reg = registry if registry is not None else load_registry()
        name = self.day_count if self.day_count is not None else reg.defaults.day_count
        reg.require_day_count(name)
        return name

    def resolved_bdc(self, registry: ConventionRegistry | None = None) -> str:
        """Resolve business-day convention using term sheet or registry default."""
        reg = registry if registry is not None else load_registry()
        name = (
            self.business_day_convention
            if self.business_day_convention is not None
            else reg.defaults.business_day_convention
        )
        return reg.require_bdc(name)

    def resolved_calendar(self, registry: ConventionRegistry | None = None) -> str:
        """Resolve holiday calendar name using term sheet or registry default."""
        reg = registry if registry is not None else load_registry()
        name = self.calendar if self.calendar is not None else reg.defaults.calendar
        reg.require_calendar(name)
        return name

    def resolved_eom(self, registry: ConventionRegistry | None = None) -> bool:
        """Resolve end-of-month rule using term sheet or registry default."""
        reg = registry if registry is not None else load_registry()
        return reg.defaults.end_of_month if self.end_of_month is None else self.end_of_month

    def resolved_discounting(
        self,
        registry: ConventionRegistry | None = None,
        override: DiscountingMethod | None = None,
    ) -> DiscountingMethod:
        """Resolve discounting method via explicit override, term sheet, or registry default."""
        reg = registry if registry is not None else load_registry()
        candidate = (
            override
            if override is not None
            else (self.discounting if self.discounting is not None else reg.defaults.discounting)
        )
        reg.require_discounting(candidate)
        return candidate  # type: ignore[return-value]

    def validate_with_registry(
        self,
        registry: ConventionRegistry,
        *,
        check_amortization: bool = True,
        schedule: tuple[CouponPeriod, ...] | None = None,
        calendar: BusinessCalendar | None = None,
    ) -> None:
        """Validate conventions and optional amortization alignment against ``registry``."""
        freq = self.resolved_frequency(registry)
        self.resolved_day_count(registry)
        bdc = self.resolved_bdc(registry)
        cal_name = self.resolved_calendar(registry)
        eom = self.resolved_eom(registry)
        self.resolved_discounting(registry)

        if (
            check_amortization
            and self.bond_type == "amortizing"
            and self.amortization_schedule is not None
        ):
            sched = (
                schedule
                if schedule is not None
                else generate_schedule(
                    self.issue_date,
                    self.maturity_date,
                    frequency=freq,
                    bdc=bdc,
                    calendar_name=cal_name,
                    eom=eom,
                    first_coupon_date=self.first_coupon_date,
                    stub_type=self.stub_type,
                    registry=registry,
                    calendar=calendar,
                )
            )
            validate_amortization_against_schedule(self, sched, registry)


def validate_amortization_against_schedule(
    bond: BondTermSheet,
    sched: tuple[CouponPeriod, ...],
    registry: ConventionRegistry,
) -> None:
    """Validate strictly increasing amortizing principal dates & sum == ``face_value``."""
    if bond.bond_type != "amortizing" or bond.amortization_schedule is None:
        return
    valid_dates = {p.accrual_end for p in sched}
    prev_date: dt.date | None = None
    total_principal = Decimal(0)
    ctx = registry.decimal_context()
    for item in bond.amortization_schedule:
        if prev_date is not None and item.date <= prev_date:
            raise InvalidSchedule(
                "Amortization dates must be strictly increasing",
                context={"prev": prev_date.isoformat(), "curr": item.date.isoformat()},
            )
        if item.date not in valid_dates:
            raise InvalidSchedule(
                f"Amortization date {item.date.isoformat()} does not match any "
                "scheduled coupon accrual_end date",
                context={
                    "date": item.date.isoformat(),
                    "valid_dates": [d.isoformat() for d in sorted(valid_dates)],
                },
            )
        prev_date = item.date
        total_principal = ctx.add(total_principal, item.amount)

    if total_principal != bond.face_value:
        raise InvalidSchedule(
            f"Sum of scheduled principal ({total_principal}) must equal "
            f"face_value ({bond.face_value})",
            context={
                "sum_principal": str(total_principal),
                "face_value": str(bond.face_value),
            },
        )


def validate_term_sheet(
    data: Mapping[str, Any] | BondTermSheet,
    *,
    registry: ConventionRegistry | None = None,
    check_amortization: bool = True,
) -> BondTermSheet:
    """Validate raw term-sheet mapping into ``BondTermSheet``, raising typed errors."""
    if isinstance(data, BondTermSheet):
        if registry is not None:
            data.validate_with_registry(registry, check_amortization=check_amortization)
        return data
    try:
        bond = BondTermSheet.model_validate(dict(data))
    except ValidationError as exc:
        raise InvalidTermSheet(
            f"Invalid bond term sheet: {exc}",
            context={"errors": exc.errors()},
        ) from exc
    if registry is not None:
        bond.validate_with_registry(registry, check_amortization=check_amortization)
    return bond
