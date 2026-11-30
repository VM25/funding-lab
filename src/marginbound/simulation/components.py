"""Extension protocol of the event engine: components, their context and their handlers.

A contract component (repo, margin, standby facility, sales, dealer default) acts at the
positions of the day through hooks. Each hook receives one ``StepContext`` and does nothing
unless overridden. The engine calls the components in the order they are given, which it
never changes.

Before day 1 the engine calls ``check_inputs`` of each component with the configuration
and the market path, so that terms the component cannot honour on that path give the path
status ``invalid_input`` before anything settles.

Hooks, in the order of the day:

* ``open``: accruals for the calendar days since the previous business day;
* ``default_and_termination``: dealer default, close-out dates, termination tests;
* ``scheduled_flows``: settlements, payment dates and releases identified;
* ``notifications``: obligations due today notified, notices given, decisions required;
* ``securities_inflows``: securities-window inflows, after the coupons of the day;
* ``unwinds``: pledged securities sold the previous day settle;
* ``draws``: borrowing and standby draws settle;
* ``securities_deadline``: releases and substitutions requested today complete;
* ``close``: after revaluation at today's marks, for example sales executing;
* ``cash_receipts``: cash owed to the fund, after every cash-deadline payment;
* ``mark``: at the close of the failure day and of every later day, in place of
  ``close``: claims re-marked, nothing settled;
* ``reconciliation``: the component's own identities, checked with the daily
  reconciliation.

At the decision position the engine asks each component for its terms in force, and
executes accepted actions through the action handlers the components register. Handlers
whose actions change the collateral or the amount secured at a pool or custodian record
those changes in the context's ``pending`` changes as they validate, so that later
validations at the same decision see them; the engine rolls back the changes of an
action it then rejects on the joint check of free cash and quantity. Payments of
cash obligations are posted by the engine from their settlement legs; securities obligations
are delivered through the securities handlers the components register.

A component changes balances and quantities only through the ledger and inventory of the
context's state, at the context's day and position; the engine refuses any entry or
inventory operation at another moment, and any cash entry or inventory operation after a
liquidity failure.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from marginbound.config.schema import FundConfig
from marginbound.config.timegrid import TimeGrid
from marginbound.institution.inventory import Location
from marginbound.institution.ledger import Entry
from marginbound.institution.positions import EventPosition, Moment
from marginbound.institution.reconciliation import ReconciliationItem
from marginbound.institution.state import InstitutionState
from marginbound.market.calendar import BusinessCalendar
from marginbound.market.state import MarketState
from marginbound.simulation.errors import ContextError, InvalidInputError
from marginbound.simulation.obligations import Obligation, ObligationBook, ObligationKind
from marginbound.simulation.policy import Action, DecisionRequirement, Notice, TermValue, Validation
from marginbound.simulation.records import RecordSink


class Journal:
    """Notices given and decisions required on a path, in the order given."""

    __slots__ = ("_notices", "_requirements")

    def __init__(self) -> None:
        self._notices: list[Notice] = []
        self._requirements: list[DecisionRequirement] = []

    def give(self, notice: Notice) -> None:
        """Record a notice."""
        self._notices.append(notice)

    def require(self, requirement: DecisionRequirement) -> None:
        """Record a required decision."""
        self._requirements.append(requirement)

    @property
    def notices(self) -> tuple[Notice, ...]:
        """Every notice given, in order."""
        return tuple(self._notices)

    def requirements(self, day: int) -> tuple[DecisionRequirement, ...]:
        """Decisions required on a day, in order."""
        return tuple(r for r in self._requirements if r.day == day)


@dataclass(frozen=True, slots=True)
class PendingChange:
    """A change to the collateral held at, or the amount secured by, a pool or custodian,
    from an action its handler has accepted at the current decision.

    Attributes:
        kind: Kind of the action.
        location: The pool or custodian.
        line: Security line whose quantity changes; None for cash collateral.
        quantity: Signed change of the quantity held, line units, or of the cash held,
            USD millions; zero when only the amount secured changes.
        secured: Signed change of the amount secured, USD millions.
        contract: Contract within the location whose amount secured changes, for example
            the repo tranche or the incremental borrowing a repayment pays; None when the
            change is not tied to one contract.

    Raises:
        InvalidInputError: If a field is invalid.
    """

    kind: str
    location: Location
    line: str | None
    quantity: float
    secured: float = 0.0
    contract: str | None = None

    def __post_init__(self) -> None:
        if not (isinstance(self.kind, str) and self.kind.strip()):
            raise InvalidInputError("a pending change names its action kind")
        if not isinstance(self.location, Location):
            raise InvalidInputError(f"location must be a Location, got {self.location!r}")
        if self.line is not None and not (isinstance(self.line, str) and self.line.strip()):
            raise InvalidInputError("a pending change names its line or None for cash")
        if self.contract is not None and not (
            isinstance(self.contract, str) and self.contract.strip()
        ):
            raise InvalidInputError("a pending change names its contract or None")
        for name in ("quantity", "secured"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise InvalidInputError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(value):
                raise InvalidInputError(f"{name} must be finite, got {value!r}")


@dataclass(frozen=True, slots=True)
class PendingMark:
    """Point in the record of a decision's changes and running totals, for ``rollback``.

    Attributes:
        changes: Number of changes recorded at the mark.
        totals: Number of running-total additions made at the mark.
    """

    changes: int
    totals: int


class PendingChanges:
    """Changes recorded by the handlers at one decision, in the order accepted, and the
    running totals they keep for that decision.

    A handler that accepts an action changing the collateral or the amount secured at a
    location records the change while it validates the action; every later validation of
    that location's coverage at the same decision includes the changes recorded before
    it, so that the set of actions is validated jointly against the contract terms. Other
    quantities a handler validates later actions against, such as the equity quantity sold
    or the value elected against a deficit called today, are kept as running totals with
    ``add`` and read with ``total``.

    The changes and totals of an action are provisional until the action is accepted
    jointly: the validator takes a ``mark`` before validating an action and, if the action
    is rejected by its handler or by the joint check of free cash and quantity, calls
    ``rollback`` to that mark. No later validation then counts collateral that will not be
    delivered or a reduction of the amount secured that will not be made.
    """

    __slots__ = ("_changes", "_totals")

    def __init__(self) -> None:
        self._changes: list[PendingChange] = []
        self._totals: list[tuple[str, str, float]] = []

    def record(self, change: PendingChange) -> None:
        """Record a change.

        Raises:
            InvalidInputError: If ``change`` is not a PendingChange.
        """
        if not isinstance(change, PendingChange):
            raise InvalidInputError(f"expected a PendingChange, got {change!r}")
        self._changes.append(change)

    def add(self, source: str, name: str, amount: float) -> None:
        """Add to a running total of the decision, kept by the component ``source`` under
        ``name``.

        Raises:
            InvalidInputError: If the source or name is empty or the amount is not a finite
                number.
        """
        for label, value in (("source", source), ("name", name)):
            if not (isinstance(value, str) and value.strip()):
                raise InvalidInputError(f"a running total names its {label}")
        if isinstance(amount, bool) or not isinstance(amount, int | float):
            raise InvalidInputError(f"a running total adds a number, got {amount!r}")
        if not math.isfinite(amount):
            raise InvalidInputError(f"a running total adds a finite number, got {amount!r}")
        self._totals.append((source, name, float(amount)))

    def total(self, source: str, name: str) -> float:
        """Running total kept by ``source`` under ``name``; zero when nothing was added."""
        return math.fsum(a for o, n, a in self._totals if o == source and n == name)

    def mark(self) -> PendingMark:
        """The current point of the record, to roll back to."""
        return PendingMark(len(self._changes), len(self._totals))

    def rollback(self, mark: PendingMark) -> None:
        """Discard every change and running-total addition made after ``mark``.

        Raises:
            InvalidInputError: If ``mark`` is not a point of this record.
        """
        if not isinstance(mark, PendingMark) or not (
            0 <= mark.changes <= len(self._changes) and 0 <= mark.totals <= len(self._totals)
        ):
            raise InvalidInputError(f"{mark!r} is not a point of this record")
        del self._changes[mark.changes :]
        del self._totals[mark.totals :]

    def at(self, location: Location) -> tuple[PendingChange, ...]:
        """Changes recorded at a location, in order."""
        return tuple(change for change in self._changes if change.location == location)

    def quantities(self, location: Location) -> dict[str, float]:
        """Net quantity change by line at a location, line units."""
        totals: dict[str, list[float]] = {}
        for change in self.at(location):
            if change.line is not None:
                totals.setdefault(change.line, []).append(change.quantity)
        return {line: math.fsum(values) for line, values in totals.items()}

    def cash(self, location: Location) -> float:
        """Net change of the cash held at a location, USD millions."""
        return math.fsum(c.quantity for c in self.at(location) if c.line is None)

    def secured(self, location: Location) -> float:
        """Net change of the amount secured at a location, USD millions."""
        return math.fsum(change.secured for change in self.at(location))

    def __len__(self) -> int:
        return len(self._changes)

    def __iter__(self) -> Iterator[PendingChange]:
        return iter(tuple(self._changes))


@dataclass(frozen=True, slots=True)
class StepContext:
    """Everything a hook or handler may use at one position of one day.

    Attributes:
        state: The authoritative institutional state.
        day: Day index.
        date: Calendar date of the day.
        position: Position in the event order.
        prior_close: Market state of the previous business day's close.
        today: Market state of today's close; None before the close.
        book: The obligation book of the path.
        calendar: Business calendar of marks, settlement and margin.
        grid: Day index to calendar date.
        sink: Event log of the path.
        post_failure: True once a liquidity failure is recorded on the path.
        journal: Notices given and decisions required on the path.
        pending: Changes recorded by the handlers at this position's decision; empty
            at every other position.
    """

    state: InstitutionState
    day: int
    date: dt.date
    position: EventPosition
    prior_close: MarketState
    today: MarketState | None
    book: ObligationBook
    calendar: BusinessCalendar
    grid: TimeGrid
    sink: RecordSink
    post_failure: bool
    journal: Journal = field(repr=False)
    pending: PendingChanges = field(default_factory=PendingChanges, repr=False, compare=False)

    def __post_init__(self) -> None:
        after_close = self.position >= EventPosition.CLOSE
        if after_close != (self.today is not None):
            raise ContextError("today's market state is given at and after the close only")

    @property
    def moment(self) -> Moment:
        """Day and position of the context."""
        return Moment(self.day, self.position)

    def _settling(self, action: str) -> None:
        if self.post_failure:
            raise ContextError(f"{action} after a liquidity failure")

    def post(self, entries: Iterable[Entry]) -> None:
        """Post entries atomically at the context's moment.

        Raises:
            ContextError: If an entry is at another day or position, or moves free cash
                after a liquidity failure.
            LedgerError: If the ledger rejects the entries; nothing is posted.
        """
        batch = tuple(entries)
        for entry in batch:
            if not isinstance(entry, Entry) or entry.moment != self.moment:
                raise ContextError(f"entries are posted at {self.moment.label()}")
            if entry.free_cash_effect() != 0.0 or entry.category.is_cash:
                self._settling("no cash moves")
        self.state.ledger.post_all(batch)

    def add_obligation(self, obligation: Obligation) -> None:
        """Notify an obligation at the context's moment.

        Raises:
            ContextError: After a liquidity failure.
            ObligationError: If the book refuses it.
        """
        self._settling("no obligation is notified")
        self.book.add(obligation, self.moment)
        self.sink.emit(
            self.day,
            self.position,
            obligation.contract,
            "obligation_notified",
            obligation.as_record(),
        )

    def reduce_obligation(self, revised: Obligation) -> None:
        """Reduce an outstanding obligation before its settlement position.

        Raises:
            ContextError: After a liquidity failure.
            ObligationError: If the book refuses it.
        """
        self._settling("no amount due is reduced")
        self.book.reduce(revised, self.moment)
        self.sink.emit(
            self.day, self.position, revised.contract, "obligation_reduced", revised.as_record()
        )

    def discharge_obligation(self, identifier: str) -> None:
        """Mark an outstanding obligation settled before its position, without cash from the
        payment rule; the component has posted the settlement.

        Raises:
            ContextError: After a liquidity failure.
            ObligationError: If the book refuses it.
        """
        self._settling("no obligation is discharged")
        self.book.discharge(identifier, self.moment)
        self.sink.emit(
            self.day, self.position, "engine", "obligation_discharged", {"obligation": identifier}
        )

    def void_obligation(self, identifier: str) -> None:
        """Mark void an obligation owed to a dealer in default and not yet settled.

        Raises:
            ContextError: After a liquidity failure.
            ObligationError: If the book refuses it.
        """
        self._settling("no obligation is made void")
        self.book.void(identifier, self.moment)
        self.sink.emit(
            self.day, self.position, "engine", "obligation_void", {"obligation": identifier}
        )

    def give_notice(self, source: str, subject: str, value: TermValue) -> Notice:
        """Give a notice at the context's moment; it is observed from the next decision.

        Raises:
            ContextError: After a liquidity failure.
            InvalidInputError: If the notice is malformed.
        """
        self._settling("no notice is given")
        notice = Notice(self.day, self.position, source, subject, value)
        self.journal.give(notice)
        self.sink.emit(self.day, self.position, source, "notice", {"subject": subject})
        return notice

    def require_decision(self, source: str, reason: str, action_kinds: Iterable[str]) -> None:
        """Require the policy to take a decision today, met by an accepted action of one of
        the kinds given.

        Raises:
            ContextError: After the notifications of the day or after a liquidity failure.
            InvalidInputError: If the requirement is malformed.
        """
        self._settling("no decision is required")
        if self.position > EventPosition.NOTIFICATIONS:
            raise ContextError("a decision is required by the notifications of the day")
        requirement = DecisionRequirement(self.day, source, reason, frozenset(action_kinds))
        self.journal.require(requirement)

    def record(self, source: str, event: str, detail: Mapping[str, object] | None = None) -> None:
        """Log an event at the context's moment."""
        self.sink.emit(self.day, self.position, source, event, detail)


@runtime_checkable
class ActionHandler(Protocol):
    """Validation and execution of one kind of action, by the component that owns it."""

    def validate(self, action: Action, context: StepContext) -> Validation:
        """Validate the action against contract terms; state the resources it uses."""
        ...

    def accept(self, action: Action, context: StepContext) -> None:
        """Execute an accepted action at the decision position, or record it for the
        component's later positions."""
        ...


@runtime_checkable
class SecuritiesHandler(Protocol):
    """Delivery of securities-form obligations of one class from free eligible inventory."""

    def deliverable(self, obligation: Obligation, context: StepContext) -> float:
        """Value that could be delivered against the obligation now, USD millions after
        haircut, from free eligible inventory; finite and non-negative."""
        ...

    def deliver(self, obligation: Obligation, context: StepContext) -> None:
        """Deliver the obligation in full; called only when the deliverable value covers
        it."""
        ...


class Component:
    """Base class of a contract component; every hook does nothing unless overridden.

    Attributes:
        name: Unique name of the component on a path.

    A component may keep state for the path it is used on; give each path its own
    components.

    Raises:
        InvalidInputError: If the name is empty.
    """

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("a component has a non-empty name")
        self.name = name

    def check_inputs(self, configuration: FundConfig, market_path: Sequence[MarketState]) -> None:
        """Refuse, before day 1, terms the component cannot honour on the market path.

        ``market_path`` holds the closes from day 0 to the last day of the horizon.

        Raises:
            InvalidInputError: If the component cannot honour the terms on the path.
        """

    def open(self, context: StepContext) -> None:
        """Accrue interest and fees for the calendar days since the previous business day."""

    def default_and_termination(self, context: StepContext) -> None:
        """Determine defaults and terminations from the previous close."""

    def scheduled_flows(self, context: StepContext) -> None:
        """Identify the scheduled flows of the day."""

    def notifications(self, context: StepContext) -> None:
        """Notify the obligations due today, give notices and require decisions."""

    def securities_inflows(self, context: StepContext) -> None:
        """Settle the securities-window inflows of the component."""

    def unwinds(self, context: StepContext) -> None:
        """Settle unwinds of pledged securities sold the previous day."""

    def draws(self, context: StepContext) -> None:
        """Settle draws requested at the decision position."""

    def securities_deadline(self, context: StepContext) -> None:
        """Complete releases and substitutions requested today."""

    def close(self, context: StepContext) -> None:
        """Act at the close, after revaluation at today's marks."""

    def cash_receipts(self, context: StepContext) -> None:
        """Receive cash owed to the fund, after every cash-deadline payment."""

    def mark(self, context: StepContext) -> None:
        """Re-mark claims at the close after a liquidity failure, without settlement."""

    def reconciliation(self, context: StepContext) -> Sequence[ReconciliationItem]:
        """Identities of the component checked with the daily reconciliation."""
        return ()

    def terms_in_force(self, context: StepContext) -> Mapping[str, TermValue]:
        """Terms in force at the decision position, observed by the policy."""
        return {}

    def action_handlers(self) -> Mapping[str, ActionHandler]:
        """Handlers of the action kinds the component executes."""
        return {}

    def securities_handlers(self) -> Mapping[ObligationKind, SecuritiesHandler]:
        """Handlers of the securities-form obligation classes the component delivers."""
        return {}
