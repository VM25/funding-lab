"""Extension protocol of the event engine: components, their context and their handlers.

A contract component (repo, margin, standby facility, sales, dealer default) acts at the
positions of the day through hooks. Each hook receives one ``StepContext`` and does nothing
unless overridden. The engine calls the components in the order they are given, which it
never changes.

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
executes accepted actions through the action handlers the components register. Payments of
cash obligations are posted by the engine from their settlement legs; securities obligations
are delivered through the securities handlers the components register.

A component changes balances and quantities only through the ledger and inventory of the
context's state, at the context's day and position; the engine refuses any entry or
inventory operation at another moment, and any cash entry or inventory operation after a
liquidity failure.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from marginbound.config.timegrid import TimeGrid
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
