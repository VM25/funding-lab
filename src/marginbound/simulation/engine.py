"""Timed event engine: one path of the fund through the business days of the horizon.

Each business day executes the positions of the timed event order:

1. open: component accruals;
2. default and termination;
3. scheduled flows;
4. notifications: obligations due today are notified, notices given, decisions required;
5. decision: the observation is built, the policy proposes, each action is validated by its
   handler and the set jointly against free cash and inventory, the accepted ones execute;
   the pending changes and running totals of an action rejected on either check are
   rolled back, so that no later validation counts them;
6a. securities-window inflows: the coupons of the day, then the components;
6a'. unwinds; 6b. draws;
6c-6e. secured-funding payments, securities top-ups and independent-amount deliveries;
7. securities deadline;
8. close: revaluation at today's marks, then the components;
9. cash deadline: payments, then the cash receipts of the components;
10-11. record and reconciliation: the components' identities, the institutional
   reconciliation with its insolvency test, and the daily record.

Payment and failure. Within the securities window (6c to 6e) and within the cash deadline,
the obligations due are paid in full in settlement order until the first that cannot be paid
in full: from free cash for a cash obligation, from free eligible inventory through the
component's handler for a securities obligation. That obligation is the liquidity failure;
its unmet amount is its amount less the free cash, or the value the handler can deliver, at
that position. Nothing is part-paid. Later obligations at the same deadline, and every
cash-deadline obligation after a failure in the securities window, are recorded unpaid. A
failure in the securities window stops the day there: the close and the cash deadline do
not execute, except that the positions are revalued at today's marks for the record.

Only resources settled at a strictly earlier position fund an obligation: inflows at 6a to
6b precede the securities window, and cash receipts at the cash deadline follow every
cash-deadline payment of the day. No inflow occurs from 6c to the close: an entry that
raises free cash at any of those positions ends the path with a context error.

Two sensitivities of the derivatives agreements change this rule; both are off in the
reference configuration, and with both off the engine behaves exactly as above.

* Grace. When the agreement with a dealer grants a grace period of ``g`` business days to
  an obligation class owed to that dealer (variation margin, independent amount, close-out
  amount), such an obligation not met at its position is marked overdue instead of failed,
  and later obligations at the deadline are judged as usual. On each of the next ``g``
  business days it is judged again at the same position, before the obligations of its
  class due that day, from the resources settled before it: paid in full, it is cured;
  still unmet on the last of those days, it is the liquidity failure, recorded at its
  original deadline with the unmet amount and resources measured there, and those
  measured at the end of the grace period beside them. When a later obligation at the
  same deadline, or any obligation before the cure, is the liquidity failure, an
  obligation still overdue is recorded unpaid at that failure. Secured-funding
  obligations have no grace.
* Same-cutoff netting. When ``margin_settlement.same_cutoff_netting`` is on, cash owed to
  the fund by the dealers at the cash deadline is received just before the first payment of
  the variation-margin class or a later class, from every component that implements
  ``CutoffReceipts``. That cash funds payments to the dealers at the same deadline
  (variation margin, close-out amounts, collateral interest); it is set aside from every
  other payment, which is funded only from cash settled at an earlier position.

After a failure no action, transfer or settlement occurs. On every later day the positions
are revalued at the close with no cash movement, and the day is labelled post-failure. A
coupon falling due then is carried as a coupon receivable at its amount instead of being
received in cash. Insolvency, NAV at or below the insolvency threshold at a close, is
flagged and does not stop the path.

After every position that changes the state, the ledger identity, the free-cash identity,
the balance floors and inventory conservation are checked to their tolerances. A typed error
from the engine, a component, a handler or a policy ends the path with the matching
non-financial status and is recorded; it is never a liquidity failure.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol, runtime_checkable

from marginbound.config.schema import FundConfig, GraceObligation
from marginbound.config.timegrid import CalendarError
from marginbound.institution.accounts import (
    Account,
    AccountError,
    AccountType,
    AttributionCategory,
    pnl_account,
)
from marginbound.institution.inventory import (
    CONSERVATION_TOLERANCE,
    QUANTITY_TOLERANCE,
    InventoryError,
    Location,
)
from marginbound.institution.ledger import NEGATIVE_TOLERANCE, Entry, EntryCategory, LedgerError
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.positions import EventPosition, Moment, MomentError, OrderingError
from marginbound.institution.reconciliation import (
    Comparison,
    ReconciliationBreachError,
    ReconciliationItem,
    reconcile,
)
from marginbound.institution.revaluation import receive_coupons, revalue
from marginbound.institution.state import STATE_TOLERANCE, InstitutionError, InstitutionState
from marginbound.instruments.context import InstrumentError
from marginbound.market.calendar import BusinessCalendarError
from marginbound.market.curves import CurveError
from marginbound.market.daycount import DayCountError
from marginbound.market.state import MarketState, MarketStateError
from marginbound.simulation.components import (
    ActionHandler,
    Component,
    Journal,
    SecuritiesHandler,
    StepContext,
)
from marginbound.simulation.errors import (
    ComputationalError,
    ContextError,
    InvalidInputError,
    OptimiserError,
    PositionCheckError,
    SimulationError,
)
from marginbound.simulation.obligations import (
    SECURITIES_WINDOW_POSITIONS,
    Obligation,
    ObligationBook,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
)
from marginbound.simulation.policy import (
    Action,
    Policy,
    TermValue,
    Validation,
    build_observation,
    check_term_value,
)
from marginbound.simulation.records import (
    ActionRecord,
    DailyRecord,
    ErrorRecord,
    FailureRecord,
    PathRecord,
    PathStatus,
    RecordSink,
)

ENGINE: Final = "engine"
"""Source name of the events the engine logs."""

_DOMAIN_ERRORS = (
    InstitutionError,
    LedgerError,
    InventoryError,
    AccountError,
    InstrumentError,
    CurveError,
    DayCountError,
    OrderingError,
    MomentError,
    MarketStateError,
    BusinessCalendarError,
    CalendarError,
)
"""Typed errors of the packages the engine builds on; each ends a path as computational."""

_NO_INFLOW_FIRST: Final = EventPosition.SECURED_FUNDING_PAYMENTS
_NO_INFLOW_LAST: Final = EventPosition.CLOSE
"""Positions 6c to 8, at which no entry may raise free cash."""

GRACE_CLASSES: Final[Mapping[GraceObligation, tuple[ObligationKind, ...]]] = {
    GraceObligation.VARIATION_MARGIN: (ObligationKind.VARIATION_MARGIN,),
    GraceObligation.INDEPENDENT_AMOUNT: (
        ObligationKind.INDEPENDENT_AMOUNT_DELIVERY,
        ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH,
    ),
    GraceObligation.CLOSE_OUT: (ObligationKind.CLOSE_OUT,),
}
"""Obligation classes covered by each grace term of a derivatives agreement."""

NETTED_CLASSES: Final = frozenset(
    {
        ObligationKind.VARIATION_MARGIN,
        ObligationKind.CLOSE_OUT,
        ObligationKind.COLLATERAL_INTEREST,
    }
)
"""Cash-deadline classes owed to a dealer that same-cutoff netting lets dealer receipts
fund."""


def grace_periods(configuration: FundConfig) -> dict[tuple[str, ObligationKind], int]:
    """Grace period in business days of each (dealer, obligation class) that has one.

    Taken from ``termination.grace_period_days`` and ``termination.grace_obligations`` of
    each agreement; empty when every grace period is zero, as in the reference.
    """
    periods: dict[tuple[str, ObligationKind], int] = {}
    for agreement in configuration.agreements:
        days = agreement.termination.grace_period_days
        if days <= 0:
            continue
        for covered in agreement.termination.grace_obligations:
            for kind in GRACE_CLASSES[covered]:
                periods[(agreement.dealer_id, kind)] = days
    return periods


@runtime_checkable
class CutoffReceipts(Protocol):
    """A component whose receipts from the dealers may be taken early at the cash deadline.

    With same-cutoff netting on, the engine calls ``receive_at_cutoff`` once at the cash
    deadline, just before the first payment of the variation-margin class or a later class.
    The component posts, at the context's moment, the cash owed to the fund by the dealers
    at that deadline and does not post it again among its cash receipts.
    """

    def receive_at_cutoff(self, context: StepContext) -> None:
        """Post the dealer receipts due at this cash deadline."""
        ...


@dataclass(frozen=True, slots=True)
class RunOptions:
    """Options of a path run.

    Attributes:
        event_log: Keep the event log in the path record.
        stop_at_failure: End the run after the reconciliation of the day on which the
            liquidity failure is determined, for evaluations that need only whether the
            path fails and its failure record. Status, survival, the failure record, the
            obligation and action records and every daily record up to that day are those
            of the full run; the post-failure days are not computed, so the daily records,
            the reconciliation counts and the first insolvent day cover only the days
            computed. Off by default.
    """

    event_log: bool = False
    stop_at_failure: bool = False


def _status_of(error: SimulationError) -> PathStatus:
    if isinstance(error, InvalidInputError):
        return PathStatus.INVALID_INPUT
    if isinstance(error, OptimiserError):
        return PathStatus.OPTIMISER_ERROR
    return PathStatus.COMPUTATIONAL_ERROR


def _check(name: str, measured: float, tolerance: float) -> ReconciliationItem:
    return ReconciliationItem(name, measured, 0.0, tolerance)


def _floor(name: str, measured: float, tolerance: float) -> ReconciliationItem:
    return ReconciliationItem(name, measured, 0.0, tolerance, Comparison.AT_LEAST)


class _PathRun:
    """Mutable working state of one path run."""

    def __init__(
        self,
        state: InstitutionState,
        market_path: tuple[MarketState, ...],
        policy: Policy,
        components: tuple[Component, ...],
        options: RunOptions,
    ) -> None:
        self.state = state
        self.path = market_path
        self.policy = policy
        self.components = components
        self.horizon = state.configuration.time.horizon_days
        self.book = ObligationBook()
        self.journal = Journal()
        self.sink = RecordSink(options.event_log)
        self.action_handlers: dict[str, ActionHandler] = {}
        self.securities_handlers: dict[ObligationKind, SecuritiesHandler] = {}
        self.failure: FailureRecord | None = None
        self.failure_moment: Moment | None = None
        self.missed: dict[str, tuple[float, float, float, float]] = {}
        """Measurements of each overdue obligation at the deadline it first missed."""
        self.grace = grace_periods(state.configuration)
        self.netting = state.configuration.margin_settlement.same_cutoff_netting
        self.dealers = frozenset(a.dealer_id for a in state.configuration.agreements)
        self.daily: list[DailyRecord] = []
        self.actions: list[ActionRecord] = []
        self.runs = 0
        self.checks = 0
        self.violations = 0
        self.day: int | None = None
        self.position: EventPosition | None = None

    # Inputs ---------------------------------------------------------------------------

    def check_inputs(self) -> None:
        state = self.state
        if state.market_state.day != 0 or state.liquidity_failure is not None:
            raise InvalidInputError("the institution must be freshly opened at day 0")
        if any(entry.day != 0 for entry in state.ledger.entries) or any(
            record.day != 0 for record in state.inventory.records
        ):
            raise InvalidInputError("the institution has already been advanced past day 0")
        if not 1 <= self.horizon <= state.grid.last_day:
            raise InvalidInputError(f"horizon of {self.horizon} days is outside the grid")
        if not isinstance(self.policy, Policy):
            raise InvalidInputError("the policy must provide decide(observation)")
        self._check_path()
        self._register()
        closes = self.path[: self.horizon + 1]
        for component in self.components:
            component.check_inputs(state.configuration, closes)

    def _check_path(self) -> None:
        state, path = self.state, self.path
        if len(path) < self.horizon + 1:
            raise InvalidInputError(
                f"the market path has {len(path)} states; days 0..{self.horizon} are needed"
            )
        if path[0] != state.market_state:
            raise InvalidInputError("day 0 of the market path is not the opening market state")
        for day in range(1, self.horizon + 1):
            market = path[day]
            if not isinstance(market, MarketState):
                raise InvalidInputError(f"day {day} of the market path is not a MarketState")
            if market.day != day or market.date != state.grid.date_of(day):
                raise InvalidInputError(
                    f"day {day} of the market path is day {market.day} on "
                    f"{market.date.isoformat()}, not {state.grid.date_of(day).isoformat()}"
                )
            if market.node_maturities_years != path[0].node_maturities_years:
                raise InvalidInputError(f"day {day} of the market path has other curve nodes")

    def _register(self) -> None:
        names: set[str] = set()
        for component in self.components:
            if not isinstance(component, Component):
                raise InvalidInputError(f"{component!r} is not a Component")
            if component.name in names:
                raise InvalidInputError(f"two components are named {component.name!r}")
            names.add(component.name)
            for kind, handler in dict(component.action_handlers()).items():
                if not (isinstance(kind, str) and kind.strip()):
                    raise InvalidInputError(f"{component.name}: invalid action kind {kind!r}")
                if kind in self.action_handlers:
                    raise InvalidInputError(f"two handlers execute {kind!r} actions")
                if not isinstance(handler, ActionHandler):
                    raise InvalidInputError(f"{component.name}: {kind} handler is invalid")
                self.action_handlers[kind] = handler
            for obligation_kind, delivery in dict(component.securities_handlers()).items():
                if not isinstance(obligation_kind, ObligationKind) or (
                    obligation_kind.form is not ObligationForm.SECURITIES
                ):
                    raise InvalidInputError(
                        f"{component.name}: {obligation_kind!r} is not a securities obligation"
                    )
                if obligation_kind in self.securities_handlers:
                    raise InvalidInputError(f"two handlers deliver {obligation_kind}")
                if not isinstance(delivery, SecuritiesHandler):
                    raise InvalidInputError(
                        f"{component.name}: {obligation_kind} handler is invalid"
                    )
                self.securities_handlers[obligation_kind] = delivery

    # Positions ------------------------------------------------------------------------

    def _context(self, day: int, position: EventPosition, today: MarketState | None) -> StepContext:
        state = self.state
        return StepContext(
            state=state,
            day=day,
            date=state.grid.date_of(day),
            position=position,
            prior_close=self.path[day - 1],
            today=today if position >= EventPosition.CLOSE else None,
            book=self.book,
            calendar=state.calendar,
            grid=state.grid,
            sink=self.sink,
            post_failure=self.failure is not None,
            journal=self.journal,
        )

    def _at(
        self,
        day: int,
        position: EventPosition,
        work: Callable[[StepContext], None],
        today: MarketState | None = None,
    ) -> None:
        """Run the work of one position, then verify its entries and the identities."""
        self.day, self.position = day, position
        context = self._context(day, position, today)
        settled = context.post_failure
        ledger, inventory = self.state.ledger, self.state.inventory
        entries = ledger.entry_count
        operations = inventory.record_count
        work(context)
        new_entries = ledger.entries_from(entries)
        new_operations = inventory.records_from(operations)
        for entry in new_entries:
            if entry.moment != context.moment:
                raise ContextError(
                    f"an entry at {entry.moment.label()} was posted at {context.moment.label()}"
                )
            if settled and (entry.category.is_cash or entry.free_cash_effect() != 0.0):
                raise ContextError(f"{entry.category} posted after a liquidity failure")
            if _NO_INFLOW_FIRST <= position <= _NO_INFLOW_LAST and entry.free_cash_effect() > 0.0:
                raise ContextError(
                    f"{entry.category} brings free cash in at {context.moment.label()}: no "
                    "inflow occurs from the secured-funding payments to the cash deadline"
                )
        for operation in new_operations:
            if operation.moment != context.moment:
                raise ContextError(
                    f"an inventory operation at {operation.moment.label()} was made at "
                    f"{context.moment.label()}"
                )
            if settled:
                raise ContextError(f"{operation.operation} made after a liquidity failure")
        if new_entries or new_operations:
            self._check_identities(context)

    def _count(self, items: Sequence[ReconciliationItem], where: str) -> None:
        self.checks += len(items)
        failures = tuple(item.name for item in items if not item.passed)
        if failures:
            self.violations += len(failures)
            raise PositionCheckError(f"identities fail at {where}: {failures}", failures)

    def _check_identities(self, context: StepContext) -> None:
        ledger, inventory = self.state.ledger, self.state.inventory
        totals = ledger.reconcile()
        lowest = ledger.lowest_floored_balance()
        check = inventory.check()
        lowest_quantity = min((quantity for *_, quantity in check.negative), default=0.0)
        items = [
            _check("ledger.identity", totals.residual, STATE_TOLERANCE),
            _check("ledger.free_cash_identity", ledger.cash_identity().residual, STATE_TOLERANCE),
            _floor("ledger.balance_floors", lowest, NEGATIVE_TOLERANCE),
            *(
                _check(f"inventory.conservation.{line}", gap, CONSERVATION_TOLERANCE)
                for line, gap in check.conservation_gaps.items()
            ),
            _floor("inventory.non_negative", lowest_quantity, QUANTITY_TOLERANCE),
            _floor("free_cash.non_negative", self.state.free_cash(), NEGATIVE_TOLERANCE),
        ]
        self._count(items, context.moment.label())

    def _hooks(self, context: StepContext, hook: str) -> None:
        for component in self.components:
            getattr(component, hook)(context)

    def _calling(self, hook: str) -> Callable[[StepContext], None]:
        def work(context: StepContext) -> None:
            self._hooks(context, hook)

        return work

    # Day ------------------------------------------------------------------------------

    def run_day(self, day: int) -> None:
        if self.state.market_state.day != day - 1:
            raise ComputationalError(
                f"day {day} starts from the close of day {self.state.market_state.day}"
            )
        today = self.path[day]
        if self.failure is not None:
            self._post_failure_day(day, today)
            return
        for position, hook in (
            (EventPosition.OPEN, "open"),
            (EventPosition.DEFAULT_AND_TERMINATION, "default_and_termination"),
            (EventPosition.SCHEDULED_FLOWS, "scheduled_flows"),
            (EventPosition.NOTIFICATIONS, "notifications"),
        ):
            self._at(day, position, self._calling(hook))
        self._at(day, EventPosition.DECISION, self._decide)
        self._at(day, EventPosition.SECURITIES_INFLOWS, self._securities_inflows)
        self._at(day, EventPosition.UNWINDS, self._calling("unwinds"))
        self._at(day, EventPosition.DRAWS, self._calling("draws"))
        for position in SECURITIES_WINDOW_POSITIONS:
            self._at(day, position, self._settle)
            if self.failure is not None:
                break
        if self.failure is not None:
            self._record_unpaid_after_failure(day)
            self._at(day, EventPosition.CLOSE, lambda c: self._close(c, today, "mark"), today)
        else:
            self._at(day, EventPosition.SECURITIES_DEADLINE, self._calling("securities_deadline"))
            self._at(day, EventPosition.CLOSE, lambda c: self._close(c, today, "close"), today)
            self._at(day, EventPosition.CASH_DEADLINE, self._cash_deadline, today)
        self._at(day, EventPosition.RECONCILIATION, self._reconcile, today)

    def _post_failure_day(self, day: int, today: MarketState) -> None:
        self._at(day, EventPosition.SECURITIES_INFLOWS, self._carry_coupons)
        self._at(day, EventPosition.CLOSE, lambda c: self._close(c, today, "mark"), today)
        self._at(day, EventPosition.RECONCILIATION, self._reconcile, today)

    # Decision -------------------------------------------------------------------------

    def _decide(self, context: StepContext) -> None:
        terms: dict[str, dict[str, TermValue]] = {}
        for component in self.components:
            values = component.terms_in_force(context)
            if not isinstance(values, Mapping):
                raise ComputationalError(f"{component.name}: terms in force must be a mapping")
            try:
                terms[component.name] = {
                    str(key): check_term_value(value, f"term {component.name}.{key}")
                    for key, value in values.items()
                }
            except InvalidInputError as error:
                raise ComputationalError(str(error)) from error
        observation = build_observation(
            self.state, context.day, self.book, self.journal.notices, terms
        )
        proposals = self.policy.decide(observation)
        if isinstance(proposals, str | bytes) or not isinstance(proposals, Sequence):
            raise OptimiserError("a policy returns a sequence of actions")
        accepted: list[tuple[Action, ActionHandler]] = []
        cash_used = 0.0
        quantities_used: dict[tuple[str, Location], float] = {}
        free_cash = self.state.free_cash()
        for sequence, action in enumerate(tuple(proposals)):
            if not isinstance(action, Action):
                raise OptimiserError(f"proposal {sequence} is not an Action: {action!r}")
            handler = self.action_handlers.get(action.kind)
            reason = ""
            mark = context.pending.mark()
            if handler is None:
                reason = f"no component executes {action.kind} actions"
            else:
                validation = handler.validate(action, context)
                if not isinstance(validation, Validation):
                    raise ComputationalError(f"the {action.kind} handler returned no Validation")
                if not validation.accepted:
                    reason = validation.reason
                else:
                    claim = validation.claim
                    cash_after = cash_used + claim.cash
                    quantities = dict(quantities_used)
                    for line, location, quantity in claim.securities:
                        quantities[(line, location)] = quantities.get((line, location), 0.0) + (
                            quantity
                        )
                    short = [
                        f"{line} at {location.label()}"
                        for (line, location), quantity in quantities.items()
                        if quantity
                        > self.state.inventory.unflagged(line, location) + QUANTITY_TOLERANCE
                    ]
                    if cash_after > free_cash + NEGATIVE_TOLERANCE:
                        reason = (
                            f"the accepted actions jointly need {cash_after!r} of free cash, "
                            f"{free_cash!r} is available"
                        )
                    elif short:
                        reason = f"the accepted actions jointly need more of {', '.join(short)}"
                    else:
                        cash_used = cash_after
                        quantities_used = quantities
                        accepted.append((action, handler))
            if reason:
                context.pending.rollback(mark)
            self.actions.append(
                ActionRecord(
                    context.day, sequence, action.kind, action.as_record(), not reason, reason
                )
            )
            event = "action_rejected" if reason else "action_accepted"
            context.record(ENGINE, event, {"kind": action.kind, "reason": reason})
        kinds = {action.kind for action, _ in accepted}
        for requirement in self.journal.requirements(context.day):
            if not kinds & requirement.action_kinds:
                raise OptimiserError(
                    f"no valid action meets the decision required by {requirement.source}: "
                    f"{requirement.reason}"
                )
        for action, handler in accepted:
            handler.accept(action, context)

    # Securities window ----------------------------------------------------------------

    def _securities_inflows(self, context: StepContext) -> None:
        for payment in receive_coupons(self.state, context.day, context.position):
            context.record(
                ENGINE,
                "coupon_received",
                {"line": payment.line_id, "amount": payment.amount},
            )
        self._hooks(context, "securities_inflows")

    def _settle(self, context: StepContext) -> None:
        """Pay the obligations judged at the position in order: the outstanding ones due
        today and, with grace, the overdue ones of the position."""
        credit: float | None = None
        for obligation in self.book.judged_at(context.day, context.position):
            if self.failure is not None:
                self._mark_unpaid(context, obligation)
                continue
            if (
                credit is None
                and self.netting
                and context.position is EventPosition.CASH_DEADLINE
                and obligation.kind.rank >= ObligationKind.VARIATION_MARGIN.rank
            ):
                credit = self._receive_at_cutoff(context)
            if obligation.form is ObligationForm.CASH:
                nettable = credit is not None and self._nettable(obligation)
                reserved = 0.0 if credit is None or nettable else credit
                available = max(self.state.free_cash() - reserved, 0.0)
                if obligation.amount - available <= NEGATIVE_TOLERANCE:
                    self.state.ledger.post_all(obligation.entries(context.day))
                    self._mark_paid(context, obligation)
                    if credit is not None and nettable:
                        credit = max(credit - obligation.amount, 0.0)
                else:
                    self._unmet(context, obligation, obligation.amount - available)
                continue
            handler = self.securities_handlers.get(obligation.kind)
            if handler is None:
                raise ComputationalError(f"no handler delivers {obligation.kind} obligations")
            deliverable = handler.deliverable(obligation, context)
            if isinstance(deliverable, bool) or not isinstance(deliverable, int | float):
                raise ComputationalError(f"the {obligation.kind} handler returned no value")
            if not (math.isfinite(deliverable) and deliverable >= 0.0):
                raise ComputationalError(
                    f"the {obligation.kind} handler reports a deliverable value of {deliverable!r}"
                )
            if obligation.amount - deliverable <= NEGATIVE_TOLERANCE:
                handler.deliver(obligation, context)
                self._mark_paid(context, obligation)
            else:
                self._unmet(context, obligation, obligation.amount - float(deliverable))

    def _nettable(self, obligation: Obligation) -> bool:
        return obligation.kind in NETTED_CLASSES and obligation.counterparty in self.dealers

    def _receive_at_cutoff(self, context: StepContext) -> float:
        """Take the dealer receipts of the cash deadline; their free cash, USD millions."""
        before = self.state.free_cash()
        for component in self.components:
            if isinstance(component, CutoffReceipts):
                component.receive_at_cutoff(context)
        received = self.state.free_cash() - before
        context.record(ENGINE, "cutoff_receipts", {"amount": received})
        return max(received, 0.0)

    def _grace_days(self, obligation: Obligation) -> int:
        return self.grace.get((obligation.counterparty, obligation.kind), 0)

    def _unmet(self, context: StepContext, obligation: Obligation, unmet: float) -> None:
        """An obligation not met in full: overdue within its grace period, else the
        failure."""
        days = self._grace_days(obligation)
        if days and context.day < obligation.day + days:
            if self.book.status(obligation.identifier) is ObligationStatus.OUTSTANDING:
                self.missed[obligation.identifier] = self._measure(unmet)
                self.book.mark_overdue(obligation.identifier, context.moment)
            context.record(
                ENGINE,
                "obligation_overdue",
                {
                    "obligation": obligation.identifier,
                    "unmet_amount": unmet,
                    "cure_deadline_day": obligation.day + days,
                },
            )
            return
        self._fail(context, obligation, unmet)

    def _mark_paid(self, context: StepContext, obligation: Obligation) -> None:
        self.book.mark_paid(obligation.identifier, context.moment)
        context.record(
            ENGINE,
            "obligation_paid",
            {"obligation": obligation.identifier, "amount": obligation.amount},
        )

    def _mark_unpaid(self, context: StepContext, obligation: Obligation) -> None:
        if self.failure_moment is None:
            raise ComputationalError("an obligation is recorded unpaid only after a failure")
        self.book.mark_unpaid(obligation.identifier, self.failure_moment)
        context.record(ENGINE, "obligation_unpaid", {"obligation": obligation.identifier})

    def _measure(self, unmet: float) -> tuple[float, float, float, float]:
        """Unmet amount, free cash, free inventory value and NAV at the current position."""
        state = self.state
        return (unmet, state.free_cash(), state.free_inventory_value(), state.nav())

    def _fail(self, context: StepContext, obligation: Obligation, unmet: float) -> None:
        """Record the liquidity failure: measured at the missed deadline, and also at the
        end of the grace period for an obligation that was overdue."""
        state = self.state
        now = self._measure(unmet)
        expired = context.day != obligation.day
        missed = self.missed.get(obligation.identifier, now) if expired else now
        record = FailureRecord(
            day=obligation.day,
            date=state.grid.date_of(obligation.day),
            position=obligation.position,
            obligation=obligation.identifier,
            kind=obligation.kind,
            counterparty=obligation.counterparty,
            amount=obligation.amount,
            unmet_amount=missed[0],
            free_cash=missed[1],
            free_inventory_value=missed[2],
            nav=missed[3],
            grace_expiry_day=context.day if expired else None,
            expiry_unmet_amount=now[0] if expired else None,
            expiry_free_cash=now[1] if expired else None,
            expiry_free_inventory_value=now[2] if expired else None,
            expiry_nav=now[3] if expired else None,
        )
        state.record_liquidity_failure(record.state_record())
        self.book.mark_failed(obligation.identifier, context.moment)
        self.failure = record
        self.failure_moment = context.moment
        context.record(ENGINE, "liquidity_failure", record.as_record())

    def _record_unpaid_after_failure(self, day: int) -> None:
        """Record unpaid every obligation of the day not judged before the failure, and
        every obligation still overdue."""
        context = self._context(day, EventPosition.SECURITIES_DEADLINE, None)
        for obligation in self.book.due(day):
            if self.book.status(obligation.identifier) is ObligationStatus.OUTSTANDING:
                self._mark_unpaid(context, obligation)
        self._record_overdue_unpaid(context)

    def _record_overdue_unpaid(self, context: StepContext) -> None:
        for obligation in self.book.overdue():
            self._mark_unpaid(context, obligation)

    # Close and cash deadline ----------------------------------------------------------

    def _close(self, context: StepContext, today: MarketState, hook: str) -> None:
        revalue(self.state, today, context.day, context.position)
        context.record(ENGINE, "revalued", {"mark_date": today.date, "nav": self.state.nav()})
        self._hooks(context, hook)

    def _cash_deadline(self, context: StepContext) -> None:
        self._settle(context)
        if self.failure is None:
            self._hooks(context, "cash_receipts")
        else:
            self._record_overdue_unpaid(context)

    def _carry_coupons(self, context: StepContext) -> None:
        """Carry the coupons due on a post-failure day as coupon receivables.

        The coupon on the valued quantity of a line moves from the line's carrying value to
        a coupon receivable, and is attributed to coupons out of accrued interest as when it
        is received; no cash moves.
        """
        state = self.state
        flows = state.portfolio.security_cash_flows(context.date, state.calendar)
        for flow in flows:
            if flow.kind != "coupon":
                raise ComputationalError(
                    f"{flow.line_id}: a redemption falls due on {context.date.isoformat()}"
                )
        entries: list[Entry] = []
        paid: dict[str, float] = {}
        for flow in flows:
            quantity = state.inventory.valued(flow.line_id)
            if not quantity > 0.0:
                continue
            amount = quantity * flow.amount_per_unit
            entries.append(
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.RECLASSIFICATION,
                    debit=Account(AccountType.COUPON_RECEIVABLE, flow.line_id),
                    credit=Account(AccountType.SECURITIES, flow.line_id),
                    amount=amount,
                    contract=flow.line_id,
                    memo="coupon due after a liquidity failure carried as a receivable",
                )
            )
            entries.append(
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.RECLASSIFICATION,
                    debit=pnl_account(AttributionCategory.ACCRUED_INTEREST),
                    credit=pnl_account(AttributionCategory.COUPONS),
                    amount=amount,
                    contract=flow.line_id,
                    memo="coupon paid out of accrued interest",
                )
            )
            paid[flow.line_id] = flow.amount_per_unit
            context.record(
                ENGINE, "coupon_carried_as_receivable", {"line": flow.line_id, "amount": amount}
            )
        context.post(entries)
        for flow in flows:
            state.record_coupon(flow.line_id, context.date, paid.get(flow.line_id, 0.0))

    # Reconciliation -------------------------------------------------------------------

    def _reconcile(self, context: StepContext) -> None:
        items: list[ReconciliationItem] = []
        for component in self.components:
            for item in component.reconciliation(context):
                if not isinstance(item, ReconciliationItem):
                    raise ComputationalError(
                        f"{component.name}: reconciliation returns ReconciliationItem values"
                    )
                items.append(item)
        self._count(items, f"{context.moment.label()} (components)")
        try:
            report = reconcile(self.state, self.state.market_state)
        except ReconciliationBreachError as breach:
            self.checks += len(breach.report.items)
            self.violations += len(breach.report.failures())
            raise
        self.runs += 1
        self.checks += len(report.items)
        day = context.day
        due = self.book.due(day)
        status = {item.identifier: self.book.status(item.identifier) for item in due}
        failed = self.failure_moment is not None and self.failure_moment.day == day
        self.daily.append(
            DailyRecord(
                day=day,
                date=context.date,
                mark_date=self.state.market_state.date,
                free_cash=self.state.free_cash(),
                total_assets=report.assets,
                total_liabilities=report.liabilities,
                nav=report.nav,
                attribution={
                    str(category): amount
                    for category, amount in self.state.ledger.attribution(day).items()
                },
                obligations_due=tuple(status),
                obligations_paid=tuple(i for i, s in status.items() if s is ObligationStatus.PAID),
                obligations_unpaid=tuple(
                    i
                    for i, s in status.items()
                    if s in (ObligationStatus.FAILED, ObligationStatus.UNPAID)
                ),
                failure_day=failed,
                post_failure=self.failure is not None and not failed,
                insolvent=report.insolvent,
                obligations_overdue=tuple(item.identifier for item in self.book.overdue()),
            )
        )

    # Record ---------------------------------------------------------------------------

    def record(self, status: PathStatus, error: SimulationError | Exception | None) -> PathRecord:
        if status is PathStatus.VALID and self.failure is not None:
            status = PathStatus.LIQUIDITY_FAILURE
        if status is PathStatus.LIQUIDITY_FAILURE and self.failure is not None:
            survival: int | None = self.failure.day
            censored = False
        elif status is PathStatus.VALID:
            survival, censored = self.horizon, True
        else:
            survival, censored = None, False
        error_record = None
        if error is not None:
            error_record = ErrorRecord(
                status, type(error).__name__, str(error), self.day, self.position
            )
        return PathRecord(
            status=status,
            horizon_days=self.horizon,
            survival_days=survival,
            censored=censored,
            failure=self.failure,
            daily=tuple(self.daily),
            obligations=self.book.records(),
            actions=tuple(self.actions),
            error=error_record,
            events=self.sink.events if self.sink.enabled else None,
            reconciliation_runs=self.runs,
            reconciliation_checks=self.checks,
            reconciliation_violations=self.violations,
            first_insolvent_day=self.state.first_insolvent_day,
        )


def run_path(
    opened: OpenedInstitution,
    market_path: Sequence[MarketState],
    policy: Policy,
    components: Sequence[Component] = (),
    options: RunOptions | None = None,
) -> PathRecord:
    """Run one path of the fund from its opening through every day of the horizon.

    The opened state is advanced in place: open a fresh institution, and give fresh
    components, for every path.

    Args:
        opened: The institution opened at day 0 and not yet advanced.
        market_path: Market state of every close from day 0 (the opening market state) to
            at least the last day of the horizon.
        policy: Decision policy.
        components: Contract components, called in this order at every position.
        options: Run options.

    Returns:
        The path record. An input the engine cannot accept gives status ``invalid_input``;
        a typed error during the run gives the matching non-financial status.

    Raises:
        InvalidInputError: If ``opened`` is not an opened institution.
    """
    options = RunOptions() if options is None else options
    if not isinstance(opened, OpenedInstitution):
        raise InvalidInputError("run_path needs an OpenedInstitution")
    run = _PathRun(opened.state, tuple(market_path), policy, tuple(components), options)
    try:
        run.check_inputs()
    except SimulationError as error:
        return run.record(_status_of(error), error)
    except _DOMAIN_ERRORS as error:
        return run.record(PathStatus.INVALID_INPUT, error)
    try:
        for day in range(1, run.horizon + 1):
            run.run_day(day)
            if options.stop_at_failure and run.failure is not None:
                break
    except SimulationError as error:
        return run.record(_status_of(error), error)
    except ReconciliationBreachError as error:
        return run.record(PathStatus.COMPUTATIONAL_ERROR, error)
    except _DOMAIN_ERRORS as error:
        return run.record(PathStatus.COMPUTATIONAL_ERROR, error)
    return run.record(PathStatus.VALID, None)
