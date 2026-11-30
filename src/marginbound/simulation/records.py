"""Records of a simulated path: status, failure, daily summaries and the event log.

Every record is immutable and exports to plain data. Amounts are USD millions.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from marginbound.institution.positions import EventPosition
from marginbound.institution.state import LiquidityFailureRecord
from marginbound.simulation.obligations import ObligationKind, ObligationRecord
from marginbound.simulation.plain import PlainValue, to_plain


def _fields(value: object) -> dict[str, PlainValue]:
    record = to_plain(value)
    if not isinstance(record, dict):
        raise TypeError(f"{type(value).__name__} has no field record")
    return record


class PathStatus(StrEnum):
    """Outcome of a path. Only the first two are financial outcomes."""

    VALID = "valid"
    LIQUIDITY_FAILURE = "liquidity_failure"
    INVALID_INPUT = "invalid_input"
    OPTIMISER_ERROR = "optimiser_error"
    COMPUTATIONAL_ERROR = "computational_error"

    @property
    def is_financial(self) -> bool:
        """True for a valid path and a liquidity failure."""
        return self in (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE)


@dataclass(frozen=True, slots=True)
class FailureRecord:
    """The liquidity failure of a path: the first obligation not met in full at its deadline.

    An obligation covered by a grace period and not cured within it is the failure at its
    original deadline: ``day``, ``date`` and ``position`` are those of the missed deadline,
    and the unmet amount, free cash, free inventory and NAV are measured there, when the
    obligation was first missed. The same quantities measured when the grace period ended
    uncured, on ``grace_expiry_day``, are kept beside them, so that a failure under grace is
    compared with one without grace on the measurements at the missed deadline.

    Attributes:
        day: Day index of the failure: the missed deadline.
        date: Calendar date of the failure.
        position: Settlement position of the obligation.
        obligation: Identifier of the obligation.
        kind: Obligation class.
        counterparty: Party owed.
        amount: Amount due.
        unmet_amount: Amount less the free cash, or the value deliverable from free
            eligible inventory, at the missed deadline; strictly positive.
        free_cash: Free cash at the missed deadline.
        free_inventory_value: Value of every free quantity at the mark then current.
        nav: Net asset value at the missed deadline.
        grace_expiry_day: Day on which the grace period ended uncured; None for a failure
            without grace.
        expiry_unmet_amount: Unmet amount when the grace period ended; None without grace.
        expiry_free_cash: Free cash then; None without grace.
        expiry_free_inventory_value: Value of every free quantity then; None without grace.
        expiry_nav: Net asset value then; None without grace.
    """

    day: int
    date: dt.date
    position: EventPosition
    obligation: str
    kind: ObligationKind
    counterparty: str
    amount: float
    unmet_amount: float
    free_cash: float
    free_inventory_value: float
    nav: float
    grace_expiry_day: int | None = None
    expiry_unmet_amount: float | None = None
    expiry_free_cash: float | None = None
    expiry_free_inventory_value: float | None = None
    expiry_nav: float | None = None

    def state_record(self) -> LiquidityFailureRecord:
        """The failure in the form recorded on the institutional state."""
        return LiquidityFailureRecord(
            day=self.day,
            position=self.position,
            obligation=self.obligation,
            counterparty=self.counterparty,
            unmet_amount=self.unmet_amount,
            free_cash=self.free_cash,
            free_inventory_value=self.free_inventory_value,
            nav=self.nav,
        )

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form of the record."""
        record = _fields(self)
        record["step"] = self.position.step
        return record


@dataclass(frozen=True, slots=True)
class DailyRecord:
    """State of the fund after the reconciliation of a day.

    Attributes:
        day: Day index.
        date: Calendar date.
        mark_date: Date of the market state of the last valuation.
        free_cash: Free cash.
        total_assets: Assets less the contra-asset.
        total_liabilities: Liabilities.
        nav: Net asset value.
        attribution: Profit and loss of the day by attribution category, gain positive.
        obligations_due: Identifiers of the obligations due on the day, settlement order.
        obligations_paid: Those paid or discharged, settlement order.
        obligations_unpaid: Those failed or recorded unpaid, settlement order.
        failure_day: True on the day the liquidity failure stops the path: the day of the
            missed deadline, or the last day of its grace period.
        post_failure: True on every later day: marked without cash movement, never pooled
            with surviving paths.
        insolvent: True when NAV at this day's close is at or below the insolvency
            threshold.
        obligations_overdue: Obligations of any due day overdue within a grace period at the
            end of the day, by due day in settlement order.
    """

    day: int
    date: dt.date
    mark_date: dt.date
    free_cash: float
    total_assets: float
    total_liabilities: float
    nav: float
    attribution: Mapping[str, float]
    obligations_due: tuple[str, ...]
    obligations_paid: tuple[str, ...]
    obligations_unpaid: tuple[str, ...]
    failure_day: bool
    post_failure: bool
    insolvent: bool
    obligations_overdue: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "attribution", MappingProxyType(dict(self.attribution)))
        object.__setattr__(self, "obligations_overdue", tuple(self.obligations_overdue))

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form of the record."""
        return _fields(self)


@dataclass(frozen=True, slots=True)
class ActionRecord:
    """A proposed action and the outcome of its validation.

    Attributes:
        day: Day of the decision.
        sequence: Order of proposal within the day, from 0.
        kind: Kind of the action.
        action: Plain-data form of the action.
        accepted: True when it was executed.
        reason: Why it was rejected; empty when accepted.
    """

    day: int
    sequence: int
    kind: str
    action: Mapping[str, PlainValue]
    accepted: bool
    reason: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", MappingProxyType(dict(self.action)))

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form of the record."""
        return _fields(self)


@dataclass(frozen=True, slots=True)
class ErrorRecord:
    """The typed error that gave a path a non-financial status.

    Attributes:
        status: Status given to the path.
        error_type: Name of the error type.
        message: Message of the error.
        day: Day being computed, or None before the first day.
        position: Position being computed, or None before the first day.
    """

    status: PathStatus
    error_type: str
    message: str
    day: int | None
    position: EventPosition | None

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form of the record."""
        return _fields(self)


@dataclass(frozen=True, slots=True)
class EventRecord:
    """One entry of the event log.

    Attributes:
        day: Day index.
        position: Position in the event order.
        source: Engine or component that emitted it.
        event: What happened, for example ``"obligation_paid"``.
        detail: Plain-data detail.
    """

    day: int
    position: EventPosition
    source: str
    event: str
    detail: Mapping[str, PlainValue]

    def __post_init__(self) -> None:
        object.__setattr__(self, "detail", MappingProxyType(dict(self.detail)))

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form of the record."""
        return _fields(self)


class RecordSink:
    """Collector of the event log of a path; discards events when disabled."""

    __slots__ = ("_enabled", "_events")

    def __init__(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        self._events: list[EventRecord] = []

    @property
    def enabled(self) -> bool:
        """True when events are kept."""
        return self._enabled

    def emit(
        self,
        day: int,
        position: EventPosition,
        source: str,
        event: str,
        detail: Mapping[str, object] | None = None,
    ) -> None:
        """Log an event; the detail is converted to plain data.

        Raises:
            TypeError: If the detail has no plain-data form.
        """
        if not self._enabled:
            return
        plain = {key: to_plain(value) for key, value in (detail or {}).items()}
        self._events.append(EventRecord(day, position, source, event, plain))

    @property
    def events(self) -> tuple[EventRecord, ...]:
        """Events logged, in order."""
        return tuple(self._events)


@dataclass(frozen=True, slots=True)
class PathRecord:
    """Complete record of one simulated path.

    Attributes:
        status: Outcome of the path.
        horizon_days: Business days of the horizon.
        survival_days: Business days to the liquidity failure (its missed deadline), or the
            horizon when the path survives (right-censored); None for a non-financial
            status.
        censored: True when survival is censored at the horizon.
        failure: The liquidity failure, if any.
        daily: One record per day reconciled, in order.
        obligations: Every obligation notified, with its status, by due day in settlement
            order.
        actions: Every proposed action with the outcome of its validation, in order.
        error: The error behind a non-financial status, if any.
        events: The event log when it was kept, else None.
        reconciliation_runs: Full reconciliations run: one per day reconciled.
        reconciliation_checks: Individual identities checked: those of every full
            reconciliation and of every check after a state-changing position.
        reconciliation_violations: Identities found not to hold; zero on every path
            computed correctly.
        first_insolvent_day: First day whose close NAV was at or below the insolvency
            threshold, or None.
    """

    status: PathStatus
    horizon_days: int
    survival_days: int | None
    censored: bool
    failure: FailureRecord | None
    daily: tuple[DailyRecord, ...]
    obligations: tuple[ObligationRecord, ...]
    actions: tuple[ActionRecord, ...]
    error: ErrorRecord | None
    events: tuple[EventRecord, ...] | None
    reconciliation_runs: int
    reconciliation_checks: int
    reconciliation_violations: int
    first_insolvent_day: int | None
    _by_day: Mapping[int, DailyRecord] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_day", MappingProxyType({r.day: r for r in self.daily}))

    @property
    def insolvent(self) -> bool:
        """True when NAV was at or below the insolvency threshold at some close."""
        return self.first_insolvent_day is not None

    def day(self, day: int) -> DailyRecord:
        """Daily record of a day.

        Raises:
            KeyError: If the day was not reconciled.
        """
        return self._by_day[day]

    def final_nav(self) -> float:
        """NAV at the last day reconciled; NaN when no day was reconciled."""
        return self.daily[-1].nav if self.daily else math.nan

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data export of the whole record."""
        return {
            "status": str(self.status),
            "horizon_days": self.horizon_days,
            "survival_days": self.survival_days,
            "censored": self.censored,
            "failure": None if self.failure is None else self.failure.as_record(),
            "daily": [record.as_record() for record in self.daily],
            "obligations": [record.as_record() for record in self.obligations],
            "actions": [record.as_record() for record in self.actions],
            "error": None if self.error is None else self.error.as_record(),
            "events": None if self.events is None else [e.as_record() for e in self.events],
            "reconciliation_runs": self.reconciliation_runs,
            "reconciliation_checks": self.reconciliation_checks,
            "reconciliation_violations": self.reconciliation_violations,
            "first_insolvent_day": self.first_insolvent_day,
        }
