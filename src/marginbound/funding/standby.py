"""Committed standby facility of the repo lender.

Units and signs. Amounts are USD millions, quantities line units, rates and haircuts
decimals. ``D`` is the amount drawn (ledger account ``standby_drawn``), ``L`` the facility
limit of the funding scenario, ``K`` the cash margin held by the lender against the standby
pool.

Terms:

* **Limit.** ``D <= L`` at every position. The limit is outside the lender's uncommitted
  cap; a limit of zero is the declared sensitivity.
* **Collateral.** A separate standby pool. Treasuries at the fixed haircut ``h_T`` and the
  equity line at ``h_E``; equity after haircut counts at most ``s D``, with ``s`` the equity
  share limit. The haircuts are contractual for the commitment period: no funding scenario
  changes them.
* **Conditions.** The commitment conditions (no liquidity failure; NAV at the latest close
  at least ``f`` times opening NAV; nothing overdue to the lender; no obligation of the fund
  unpaid past its deadline) are tested at the notifications of each business day on
  prior-close values and again at every draw request. If one fails on day ``t`` the
  commitment ends permanently: no draw from ``t``, the outstanding draw is extended once at
  the same rate and is due in the securities window ``failed_condition_repayment_lag_days``
  business days later, and the commitment fee stops accruing. A draw condition (eligible
  collateral delivered to cover the draw) rejects the request only.
* **Expiry.** No draw on a day after the commitment end date; the overnight draw rolled on
  the last day of the commitment is due in the securities window of the next business day.
* **Draw.** Requested at the decision position only, the cut-off of the day; the cash and
  the collateral settle at the start of the securities window (6b). Collateral condition:
  after the draw any shortfall of the pool is no larger than before it, so the draw itself
  is fully covered by the collateral delivered with it and any excess already in the pool,
  while a shortfall the pool had before the draw is left to the coverage-deficit rule.
* **Tenor and interest.** Overnight; the draw rolls in the securities window each day
  while the commitment is in force. Interest at the overnight rate plus the drawn spread,
  ACT/360, accrued at the open for the calendar days since the previous business day and
  paid in the securities window of every business day, net of interest earned on cash
  margin; interest on cash margin beyond the standby interest due is paid to the fund at
  the start of a later securities window. With a one-day tenor every business day is a
  maturity of the rolling draw, so interest is paid daily under either interest timing.
* **Commitment fee.** ``r_c (L - D)`` a year on the undrawn limit, ACT/360, accrued from the
  as-of date while the commitment is in force, paid at the cash deadline on the configured
  business day of each month for the accrual period ending at the last calendar day of the
  prior month (end date excluded, as in every ACT/360 period of the facility).
* **Coverage test.** At the notifications on prior-close marks, pro forma for the standby
  principal and interest due in that day's securities window:
  ``T (1 - h_T) + min(E (1 - h_E), s D') + K >= D' + A'``, with ``D'`` and ``A'`` the
  amount drawn and accrued interest after those payments. A deficit of at least the call
  threshold is one obligation: elected securities (a standby pledge on that day) are
  delivered at 6d, the remainder is paid in cash at the cash deadline.
* **Release.** Excess collateral is released on a request at the decision; on a repayment
  the fund may request release of the excess the repayment creates. Released securities
  leave the pool at the securities deadline and are free from the next business day;
  released cash is paid at the start of the securities window of the next business day.
  Cash margin is also released in full, without a request, once all standby debt is repaid.

The component reads every balance, quantity and amount due from the shared state at each
use. Its own state holds only facts the shared state cannot hold: the status of the
commitment, draws and pledges awaiting settlement, elected securities, releases and
interest payments awaiting their dates. ``StandbyFacilityComponent.as_record`` exports it
as plain data.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from marginbound.config.schema import DayCount, FundConfig, StandbyCondition
from marginbound.config.timegrid import TimeGrid, nth_business_day_of_month
from marginbound.funding.actions import (
    COMMITMENT_FEE_CONTRACT,
    DRAW_STANDBY,
    PLEDGE_STANDBY,
    RELEASE_STANDBY,
    REPAY_STANDBY,
    STANDBY,
    STANDBY_CASH_MARGIN_CONTRACT,
    STANDBY_INTEREST_CONTRACT,
    DrawStandby,
    PledgeStandby,
    ReleaseStandby,
    RepayStandby,
    SecurityQuantity,
    as_action,
    obligation_identifier,
    resource_claim,
)
from marginbound.funding.collateral import (
    CollateralLine,
    CollateralRelease,
    Coverage,
    cash_collateral,
    close_unit_value,
    coverage,
    deliverable_value,
    elect_securities,
    give_release,
    held_lines,
    release_move_day,
    standby_drawn,
    standby_equity_cap,
    standby_haircuts,
    standby_secured_amount,
    with_changes,
)
from marginbound.funding.coverage import check_funding_rates, standby_rate_spreads
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import FREE, STANDBY_POOL, Location, SaleStage
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.positions import EventPosition, Moment
from marginbound.institution.postings import (
    accrue_collateral_interest,
    accrue_funding_cost,
    net_collateral_interest,
)
from marginbound.institution.reconciliation import Comparison, ReconciliationItem
from marginbound.institution.state import InstitutionState, LineMark
from marginbound.market.daycount import act_360, act_365
from marginbound.market.state import MarketState
from marginbound.simulation.components import (
    ActionHandler,
    Component,
    PendingChange,
    SecuritiesHandler,
    StepContext,
)
from marginbound.simulation.errors import ComputationalError, InvalidInputError
from marginbound.simulation.obligations import (
    Obligation,
    ObligationBook,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
    SettlementLeg,
)
from marginbound.simulation.plain import PlainValue
from marginbound.simulation.policy import Action, TermValue, Validation

STANDBY_COMMITMENT_ENDED: Final = "standby_commitment_ended"
"""Subject of the notice given when the commitment ends: ``(ended_day, principal_due_day,
reason)``; the due day is None when it falls beyond the horizon."""
EXPIRED: Final = "expired"
"""Reason code of a commitment that reached its end date."""
COVERAGE_TOLERANCE: Final = 1e-12
"""Representation guard on coverage and limit comparisons, relative to ``max(1, amount)``,
USD millions."""
AMOUNT_FLOOR: Final = 1e-15
"""Amounts due at or below this, USD millions, are not notified."""

_PRINCIPAL_KINDS: Final = frozenset({DRAW_STANDBY, REPAY_STANDBY})
"""Pending-change kinds whose secured change is a change of the amount drawn."""


class StandbyError(ComputationalError):
    """Raised when the facility cannot compute from the state it is given; inside a path it
    ends the path with a computational status."""


class StandbyTermsError(InvalidInputError):
    """Raised for facility terms the component cannot accept; inside a path it ends the
    path with status invalid_input."""


def _guard(amount: float) -> float:
    return COVERAGE_TOLERANCE * max(1.0, abs(amount))


# Day count and fee schedule -------------------------------------------------------------


def year_fraction(convention: DayCount, start: dt.date, end: dt.date) -> float:
    """Money-market year fraction of a period under ACT/360 or ACT/365.

    Raises:
        StandbyTermsError: For another convention.
    """
    if convention is DayCount.ACT_360:
        return act_360(start, end)
    if convention is DayCount.ACT_365:
        return act_365(start, end)
    raise StandbyTermsError(f"standby accruals use a money-market day count, not {convention}")


def fee_period_end(payment_date: dt.date) -> dt.date:
    """End date of the fee period paid on a date: the last calendar day of the prior
    month."""
    return payment_date.replace(day=1) - dt.timedelta(days=1)


def fee_payment_days(config: FundConfig, grid: TimeGrid) -> tuple[int, ...]:
    """Fee payment days on the horizon: the configured business day of each month, for a
    period ending after the as-of date.

    Raises:
        StandbyTermsError: If the first such day differs from the configured first payment.
    """
    terms = config.standby
    horizon = config.time.horizon_days
    days: list[int] = []
    for day in range(1, horizon + 1):
        date = grid.date_of(day)
        nth = nth_business_day_of_month(
            date.year, date.month, terms.fee_payment_business_day, grid.holidays
        )
        if date == nth and fee_period_end(date) > config.time.as_of:
            days.append(day)
    stated = terms.fee_payment.day
    first = days[0] if days else None
    if (stated <= horizon and first != stated) or (first is not None and first < stated):
        raise StandbyTermsError(
            f"the first commitment fee payment is day {first}, not the stated day {stated}"
        )
    return tuple(days)


def commitment_fee(undrawn: float, rate: float, fraction: float) -> float:
    """Fee on the undrawn limit for a year fraction, USD millions.

    Raises:
        StandbyError: If an input is negative or not finite.
    """
    for name, value in (("undrawn limit", undrawn), ("fee rate", rate), ("fraction", fraction)):
        if not (math.isfinite(value) and value >= 0.0):
            raise StandbyError(f"{name} must be finite and non-negative, got {value!r}")
    return undrawn * rate * fraction


# Conditions -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConditionResult:
    """Outcome of one availability condition.

    Attributes:
        condition: The condition.
        holds: True when it is met.
        detail: Values tested, or what fails.
    """

    condition: StandbyCondition
    holds: bool
    detail: str


def nav_floor_holds(nav: float, opening_nav: float, fraction: float) -> bool:
    """``nav >= fraction x opening_nav``, with a representation guard."""
    floor = fraction * opening_nav
    return nav >= floor - _guard(floor)


def _grace_counts(config: FundConfig, counterparty: str) -> bool:
    """True when an obligation overdue within a grace period of the counterparty's
    agreement blocks the facility."""
    dealers = {agreement.dealer_id for agreement in config.agreements}
    if counterparty not in dealers:
        return True
    return config.agreement(counterparty).termination.grace_blocks_standby


def _past_deadline(
    book: ObligationBook, moment: Moment, counterparty: str | None, config: FundConfig
) -> tuple[str, ...]:
    """Obligations whose settlement moment precedes ``moment`` and that were neither paid
    nor made void: failed, recorded unpaid, or overdue within a grace period of an agreement
    whose grace blocks the facility."""
    found: list[str] = []
    for record in book.records():
        obligation = record.obligation
        if counterparty is not None and obligation.counterparty != counterparty:
            continue
        if not obligation.moment < moment or record.status in (
            ObligationStatus.PAID,
            ObligationStatus.VOID,
        ):
            continue
        if record.status is ObligationStatus.OVERDUE and not _grace_counts(
            config, obligation.counterparty
        ):
            continue
        found.append(obligation.identifier)
    return tuple(found)


def evaluate_condition(
    condition: StandbyCondition,
    state: InstitutionState,
    book: ObligationBook,
    moment: Moment,
) -> ConditionResult:
    """One commitment condition at a moment, on prior-close values.

    Raises:
        StandbyError: For the collateral condition, which applies to a draw, or when the
            NAV history lacks the opening or a close before the moment.
    """
    config = state.configuration
    match condition:
        case StandbyCondition.NO_LIQUIDITY_FAILURE:
            failure = state.liquidity_failure
            if failure is None:
                return ConditionResult(condition, True, "no liquidity failure")
            return ConditionResult(condition, False, f"liquidity failure on day {failure.day}")
        case StandbyCondition.NAV_FLOOR:
            history = state.nav_history()
            closes = [day for day in history if day < moment.day]
            if 0 not in history or not closes:
                raise StandbyError("the NAV floor needs the opening NAV and a close before today")
            latest = max(closes)
            nav, opening = history[latest], history[0]
            fraction = config.standby.min_nav_fraction
            holds = nav_floor_holds(nav, opening, fraction)
            relation = "at least" if holds else "below"
            return ConditionResult(
                condition,
                holds,
                f"NAV {nav!r} at the close of day {latest} is {relation} "
                f"{fraction!r} x opening NAV {opening!r} = {fraction * opening!r}",
            )
        case StandbyCondition.NOTHING_OVERDUE_TO_LENDER:
            overdue = _past_deadline(book, moment, config.repo.lender_id, config)
            if not overdue:
                return ConditionResult(condition, True, "nothing overdue to the lender")
            return ConditionResult(condition, False, f"overdue to the lender: {', '.join(overdue)}")
        case StandbyCondition.NO_OBLIGATION_PAST_DEADLINE:
            unpaid = _past_deadline(book, moment, None, config)
            if not unpaid:
                return ConditionResult(condition, True, "no obligation unpaid past its deadline")
            return ConditionResult(
                condition, False, f"unpaid past the deadline: {', '.join(unpaid)}"
            )
    raise StandbyError(f"{condition} is tested on each draw, not on the commitment")


def evaluate_conditions(
    conditions: Sequence[StandbyCondition],
    state: InstitutionState,
    book: ObligationBook,
    moment: Moment,
) -> tuple[ConditionResult, ...]:
    """The given conditions other than the collateral condition, in order."""
    return tuple(
        evaluate_condition(condition, state, book, moment)
        for condition in conditions
        if condition is not StandbyCondition.ELIGIBLE_COLLATERAL_DELIVERED
    )


def _failed(results: Sequence[ConditionResult]) -> tuple[ConditionResult, ...]:
    return tuple(result for result in results if not result.holds)


def _describe(results: Sequence[ConditionResult]) -> str:
    return "; ".join(f"{result.condition}: {result.detail}" for result in results)


# Coverage of the standby pool -----------------------------------------------------------


def standby_pool_coverage(
    config: FundConfig,
    holdings: Mapping[tuple[str, Location], float],
    flags: Mapping[tuple[str, Location, SaleStage], float],
    marks: Mapping[str, LineMark],
    balances: Mapping[Account, float],
    *,
    principal_due: float = 0.0,
    interest_due: float = 0.0,
    quantity_changes: Mapping[str, float] | None = None,
    cash_change: float = 0.0,
    secured_change: float = 0.0,
    principal_change: float = 0.0,
) -> Coverage:
    """Coverage of the standby pool at the close of the marks given.

    ``T (1 - h_T) + min(E (1 - h_E), s D') + K' >= R'`` with ``D' = D - principal_due +
    principal_change``, ``R' = D + A - principal_due - interest_due + secured_change`` and
    ``K' = K + cash_change``; the pooled quantities are changed by ``quantity_changes``.
    Accepts the state's holdings, flags, marks and balances or those of an observation.

    Raises:
        CollateralError: If a change takes a quantity below zero.
        StandbyError: If a change takes the cash margin below zero.
    """
    terms = config.standby
    haircuts = standby_haircuts(config)
    equity_line = config.equity.line_id
    lines: Sequence[CollateralLine] = held_lines(
        holdings, flags, marks, STANDBY_POOL, haircuts, equity_line=equity_line
    )
    if quantity_changes:
        lines = with_changes(lines, quantity_changes, marks, haircuts, equity_line=equity_line)
    cash = cash_collateral(balances, STANDBY_POOL) + cash_change
    if cash < -_guard(cash_change):
        raise StandbyError(f"the change leaves {cash!r} of cash margin in the standby pool")
    drawn = standby_drawn(balances) - principal_due + principal_change
    secured = standby_secured_amount(balances) - principal_due - interest_due + secured_change
    return coverage(
        lines,
        max(secured, 0.0),
        cash=max(cash, 0.0),
        cash_valuation=terms.cash_margin.valuation,
        equity_cap=standby_equity_cap(max(drawn, 0.0), terms.equity_max_share_of_drawn),
    )


def standby_dues(book: ObligationBook, day: int, lender: str) -> tuple[float, float]:
    """Standby principal and interest outstanding in the securities window of a day,
    ``(principal, interest)``, from the legs of the obligations as they stand."""
    principal: list[float] = []
    interest: list[float] = []
    for obligation in book.outstanding(day, EventPosition.SECURED_FUNDING_PAYMENTS):
        if obligation.counterparty != lender:
            continue
        for leg in obligation.settlement:
            if leg.category is EntryCategory.STANDBY_PRINCIPAL_REPAID:
                principal.append(leg.amount)
            elif leg.category is EntryCategory.STANDBY_INTEREST_PAID:
                interest.append(leg.amount)
    return math.fsum(principal), math.fsum(interest)


# Private records ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PendingDraw:
    """A draw accepted at the decision, settling at 6b of the same day."""

    day: int
    amount: float
    collateral: tuple[SecurityQuantity, ...]


@dataclass(frozen=True, slots=True)
class PendingPledge:
    """Securities pledged with no deficit called that day, delivered at 6b."""

    day: int
    securities: tuple[SecurityQuantity, ...]


@dataclass(frozen=True, slots=True)
class Election:
    """Securities elected against the day's deficit, delivered at 6d.

    Attributes:
        identifier: The securities obligation they meet.
        day: Day of the election.
        securities: Quantities pledged.
        equity_headroom: Largest equity value after haircut they may count, USD millions.
    """

    identifier: str
    day: int
    securities: tuple[SecurityQuantity, ...]
    equity_headroom: float


@dataclass(frozen=True, slots=True)
class SecuritiesRelease:
    """Pooled securities released, leaving the pool at the securities deadline of
    ``day``."""

    day: int
    securities: tuple[SecurityQuantity, ...]


@dataclass(frozen=True, slots=True)
class CashPayment:
    """Cash the lender pays the fund at the start of the securities window of ``day``.

    Attributes:
        day: Payment day.
        kind: ``"margin_release"`` (released cash margin; ``amount`` None for the whole
            balance) or ``"margin_interest"`` (interest on cash margin not netted).
        amount: Amount, USD millions, or None for the whole balance.
    """

    day: int
    kind: str
    amount: float | None


MARGIN_RELEASE: Final = "margin_release"
MARGIN_INTEREST: Final = "margin_interest"


def _securities_record(items: Sequence[SecurityQuantity]) -> list[PlainValue]:
    return [{"line": item.line, "quantity": item.quantity} for item in items]


def _quantity_map(items: Sequence[SecurityQuantity], sign: float = 1.0) -> dict[str, float]:
    return {item.line: sign * item.quantity for item in items}


def _merge(*maps: Mapping[str, float]) -> dict[str, float]:
    merged: dict[str, list[float]] = {}
    for mapping in maps:
        for line, quantity in mapping.items():
            merged.setdefault(line, []).append(quantity)
    return {line: math.fsum(values) for line, values in merged.items()}


# Component ------------------------------------------------------------------------------


@dataclass(slots=True)
class _Status:
    ended_day: int | None = None
    reason: str | None = None
    detail: str | None = None
    principal_due_day: int | None = None


@dataclass(slots=True)
class _Book:
    """Private records of the component, all plain data."""

    draws: list[PendingDraw] = field(default_factory=list)
    pledges: list[PendingPledge] = field(default_factory=list)
    elections: list[Election] = field(default_factory=list)
    releases: list[SecuritiesRelease] = field(default_factory=list)
    payments: list[CashPayment] = field(default_factory=list)
    repayments: int = 0
    deficit: str | None = None
    deficit_day: int | None = None


class StandbyFacilityComponent(Component):
    """The committed standby facility, its pool and its cash margin.

    Hooks: open (drawn interest, cash-margin interest, commitment fee); notifications
    (commitment test, interest, principal, coverage test, fee); securities inflows (released
    cash margin, unnetted margin interest); draws (draws and pledges); securities deadline
    (releases); and the handlers of ``draw_standby``, ``repay_standby``, ``pledge_standby``,
    ``release_standby`` and of standby-pool top-ups.

    Args:
        conditions: Funding conditions of the path; the facility limit is their standby
            limit.

    Raises:
        StandbyTermsError: If ``conditions`` is not a FundingConditions.
    """

    def __init__(self, conditions: FundingConditions) -> None:
        super().__init__(STANDBY)
        if not isinstance(conditions, FundingConditions):
            raise StandbyTermsError("the standby facility needs the funding conditions")
        self.conditions = conditions
        self.limit = conditions.standby_limit
        self._status = _Status()
        self._records = _Book()
        self._fee_days: tuple[int, ...] | None = None

    # Status -----------------------------------------------------------------------------

    def commitment_in_force(self, day: int) -> bool:
        """True when the commitment has not ended by day ``day``."""
        return self._status.ended_day is None or self._status.ended_day > day

    def _in_force_at_open(self, day: int) -> bool:
        ended = self._status.ended_day
        return ended is None or ended >= day

    def _end(self, context: StepContext, reason: str, detail: str, lag: int) -> None:
        if self._status.ended_day is not None:
            return
        due = context.day + lag
        horizon = context.state.configuration.time.horizon_days
        self._status = _Status(context.day, reason, detail, due)
        context.record(STANDBY, "commitment_ended", {"reason": reason, "detail": detail})
        context.give_notice(
            STANDBY,
            STANDBY_COMMITMENT_ENDED,
            (context.day, due if due <= horizon else None, reason),
        )
        if lag == 0 and context.position is EventPosition.DECISION:
            self._notify_principal(context)

    def _test_commitment(self, context: StepContext) -> tuple[ConditionResult, ...]:
        """Expiry, then the commitment conditions; ends the commitment on a failure."""
        if not self.commitment_in_force(context.day):
            return ()
        terms = context.state.configuration.standby
        if context.date > terms.commitment_end:
            self._end(
                context,
                EXPIRED,
                f"the commitment ended on {terms.commitment_end.isoformat()}",
                0,
            )
            return ()
        results = evaluate_conditions(
            terms.commitment_conditions, context.state, context.book, context.moment
        )
        failed = _failed(results)
        if failed:
            self._end(
                context,
                ",".join(str(result.condition) for result in failed),
                _describe(failed),
                terms.failed_condition_repayment_lag_days,
            )
        return results

    # Shared reads -----------------------------------------------------------------------

    @staticmethod
    def _lender(context: StepContext) -> str:
        return context.state.configuration.repo.lender_id

    def _scheduled_cash_release(self) -> float | None:
        """Cash margin released and not yet paid, USD millions; None when the whole balance
        is to be released."""
        amounts: list[float] = []
        for payment in self._records.payments:
            if payment.kind != MARGIN_RELEASE:
                continue
            if payment.amount is None:
                return None
            amounts.append(payment.amount)
        return math.fsum(amounts)

    def _scheduled_securities_release(self) -> dict[str, float]:
        """Pooled quantities released and not yet moved, line units."""
        return _merge(*(_quantity_map(r.securities, -1.0) for r in self._records.releases))

    def _coverage(
        self,
        context: StepContext,
        *,
        pending: bool,
        quantity_changes: Mapping[str, float] | None = None,
        cash_change: float = 0.0,
        secured_change: float = 0.0,
        principal_change: float = 0.0,
    ) -> Coverage:
        """Pool coverage at the context, pro forma for today's standby dues and net of
        releases not yet completed; with the decision's pending changes when ``pending``."""
        state = context.state
        balances = state.ledger.balances()
        principal_due, interest_due = standby_dues(context.book, context.day, self._lender(context))
        scheduled_cash = self._scheduled_cash_release()
        held_cash = cash_collateral(balances, STANDBY_POOL)
        cash = -(held_cash if scheduled_cash is None else min(scheduled_cash, held_cash))
        quantities = [self._scheduled_securities_release()]
        secured, principal = 0.0, 0.0
        if pending:
            quantities.append(dict(context.pending.quantities(STANDBY_POOL)))
            cash += context.pending.cash(STANDBY_POOL)
            secured += context.pending.secured(STANDBY_POOL)
            principal += math.fsum(
                change.secured
                for change in context.pending.at(STANDBY_POOL)
                if change.kind in _PRINCIPAL_KINDS
            )
        if quantity_changes:
            quantities.append(dict(quantity_changes))
        return standby_pool_coverage(
            state.configuration,
            state.inventory.holdings(),
            state.inventory.flags(),
            state.line_marks(),
            balances,
            principal_due=principal_due,
            interest_due=interest_due,
            quantity_changes=_merge(*quantities),
            cash_change=cash + cash_change,
            secured_change=secured + secured_change,
            principal_change=principal + principal_change,
        )

    def _pending_draws(self, context: StepContext) -> float:
        return math.fsum(
            change.secured
            for change in context.pending.at(STANDBY_POOL)
            if change.kind == DRAW_STANDBY
        )

    def _pending_repayments(self, context: StepContext) -> float:
        return -math.fsum(
            change.secured
            for change in context.pending.at(STANDBY_POOL)
            if change.kind == REPAY_STANDBY
        )

    def _deficit_outstanding(self, context: StepContext) -> Obligation | None:
        records = self._records
        if records.deficit is None or records.deficit_day != context.day:
            return None
        if context.book.status(records.deficit) is not ObligationStatus.OUTSTANDING:
            return None
        return context.book.get(records.deficit)

    def _pooled_after_pending(self, context: StepContext) -> dict[str, float]:
        """Quantity of each line in the pool after scheduled releases and the decision's
        pending changes, line units."""
        holdings = context.state.inventory.holdings()
        current = {
            line: quantity
            for (line, location), quantity in holdings.items()
            if location == STANDBY_POOL
        }
        return _merge(
            current,
            self._scheduled_securities_release(),
            dict(context.pending.quantities(STANDBY_POOL)),
        )

    def _cash_after_pending(self, context: StepContext) -> float:
        held = cash_collateral(context.state.ledger.balances(), STANDBY_POOL)
        scheduled = self._scheduled_cash_release()
        held -= held if scheduled is None else min(scheduled, held)
        return held + context.pending.cash(STANDBY_POOL)

    # Hooks ------------------------------------------------------------------------------

    def check_inputs(self, configuration: FundConfig, market_path: Sequence[MarketState]) -> None:
        """Refuse spreads that would make the drawn rate or the cash-margin rate negative at
        an overnight rate of the path.

        Raises:
            NegativeRateError: If a rate would be negative.
        """
        check_funding_rates(
            standby_rate_spreads(configuration),
            (state.overnight_rate for state in market_path[:-1]),
            self.name,
        )

    def open(self, context: StepContext) -> None:
        """Accrue interest on the amount drawn, interest on cash margin and the commitment
        fee for the calendar days since the previous business day."""
        state = context.state
        config = state.configuration
        terms = config.standby
        balances = state.ledger.balances()
        start, end = context.grid.date_of(context.day - 1), context.date
        overnight = context.prior_close.overnight_rate
        drawn = standby_drawn(balances)
        entries: list[Entry] = []
        if drawn > 0.0:
            amount = drawn * (overnight + terms.drawn_spread)
            amount *= year_fraction(terms.drawn_day_count, start, end)
            entries.extend(
                accrue_funding_cost(
                    context.day,
                    context.position,
                    STANDBY_INTEREST_CONTRACT,
                    amount,
                    memo="standby interest accrued",
                )
            )
        margin = cash_collateral(balances, STANDBY_POOL)
        if margin > 0.0:
            rate = overnight + terms.cash_margin.interest_spread
            amount = margin * rate * year_fraction(terms.cash_margin.interest_day_count, start, end)
            entries.extend(
                accrue_collateral_interest(
                    context.day,
                    context.position,
                    STANDBY_CASH_MARGIN_CONTRACT,
                    amount,
                    memo="interest on standby cash margin accrued",
                )
            )
        fee = self._fee_accrual(context, start, end)
        entries.extend(
            accrue_funding_cost(
                context.day,
                context.position,
                COMMITMENT_FEE_CONTRACT,
                fee,
                memo="standby commitment fee accrued",
            )
        )
        context.post(entries)

    def _fee_accrual(self, context: StepContext, start: dt.date, end: dt.date) -> float:
        """Fee accrued at today's open on the part of ``[start, end)`` inside the
        commitment, when the commitment was in force at the open."""
        terms = context.state.configuration.standby
        if not self._in_force_at_open(context.day):
            return 0.0
        end = min(end, terms.commitment_end)
        if not start < end:
            return 0.0
        undrawn = max(self.limit - standby_drawn(context.state.ledger.balances()), 0.0)
        fraction = year_fraction(terms.fee_day_count, start, end)
        return commitment_fee(undrawn, terms.commitment_fee_rate, fraction)

    def _check_terms(self, context: StepContext) -> None:
        state = context.state
        config = state.configuration
        self.conditions.check_configuration(config)
        terms = config.standby
        for convention in (
            terms.drawn_day_count,
            terms.fee_day_count,
            terms.cash_margin.interest_day_count,
        ):
            year_fraction(convention, config.time.as_of, config.time.as_of)
        self._fee_days = fee_payment_days(config, context.grid)

    def notifications(self, context: StepContext) -> None:
        """Test the commitment; notify standby interest, principal due, the coverage
        deficit and the commitment fee."""
        if self._fee_days is None:
            self._check_terms(context)
        self._test_commitment(context)
        self._net_margin_interest(context)
        self._notify_interest(context)
        self._notify_principal(context)
        self._coverage_test(context)
        self._notify_fee(context)

    def _net_margin_interest(self, context: StepContext) -> None:
        """Net interest earned on cash margin against standby interest due today; schedule
        the rest for payment to the fund."""
        terms = context.state.configuration.standby
        balances = context.state.ledger.balances()
        receivable_account = Account(
            AccountType.COLLATERAL_INTEREST_RECEIVABLE, STANDBY_CASH_MARGIN_CONTRACT
        )
        scheduled = math.fsum(
            payment.amount or 0.0
            for payment in self._records.payments
            if payment.kind == MARGIN_INTEREST
        )
        available = balances.get(receivable_account, 0.0) - scheduled
        if available <= 0.0:
            return
        accrued = balances.get(
            Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, STANDBY_INTEREST_CONTRACT), 0.0
        )
        netted = min(available, accrued)
        if netted > 0.0:
            context.post(_net_entries(context, netted))
        excess = available - netted
        if excess > AMOUNT_FLOOR:
            lag = terms.cash_margin.unnetted_interest_payment_lag_days
            if lag is None:
                raise StandbyTermsError("standby cash-margin interest is netted with interest")
            self._records.payments.append(CashPayment(context.day + lag, MARGIN_INTEREST, excess))

    def _notify_interest(self, context: StepContext) -> None:
        accrued = context.state.ledger.balance(
            Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, STANDBY_INTEREST_CONTRACT)
        )
        if accrued <= AMOUNT_FLOOR:
            return
        debit = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, STANDBY_INTEREST_CONTRACT)
        context.add_obligation(
            Obligation(
                identifier=obligation_identifier(
                    STANDBY, ObligationKind.STANDBY_INTEREST, context.day
                ),
                day=context.day,
                kind=ObligationKind.STANDBY_INTEREST,
                counterparty=self._lender(context),
                amount=accrued,
                form=ObligationForm.CASH,
                contract=STANDBY,
                settlement=(SettlementLeg(EntryCategory.STANDBY_INTEREST_PAID, debit, accrued),),
            )
        )

    def _notify_principal(self, context: StepContext) -> None:
        """The amount drawn, due on the day the ended commitment sets."""
        if self._status.principal_due_day != context.day:
            return
        due, _ = standby_dues(context.book, context.day, self._lender(context))
        amount = standby_drawn(context.state.ledger.balances()) - due
        if amount <= AMOUNT_FLOOR:
            return
        context.add_obligation(
            _principal_obligation(
                obligation_identifier(
                    STANDBY, ObligationKind.STANDBY_PRINCIPAL, context.day, "due"
                ),
                context.day,
                self._lender(context),
                amount,
            )
        )

    def _coverage_test(self, context: StepContext) -> None:
        terms = context.state.configuration.standby
        result = self._coverage(context, pending=False)
        context.record(
            STANDBY,
            "coverage_test",
            {
                "collateral": result.collateral,
                "requirement": result.requirement,
                "deficit": result.deficit,
            },
        )
        if not result.called(terms.call_threshold):
            return
        deficit = result.deficit
        identifier = obligation_identifier(
            STANDBY, ObligationKind.STANDBY_DEFICIT_CASH, context.day
        )
        context.add_obligation(
            Obligation(
                identifier=identifier,
                day=context.day,
                kind=ObligationKind.STANDBY_DEFICIT_CASH,
                counterparty=self._lender(context),
                amount=deficit,
                form=ObligationForm.CASH,
                contract=STANDBY,
                settlement=(
                    SettlementLeg(
                        EntryCategory.CASH_MARGIN_DELIVERED,
                        Account(AccountType.CASH_MARGIN_STANDBY_LENDER),
                        deficit,
                    ),
                ),
            )
        )
        self._records.deficit = identifier
        self._records.deficit_day = context.day

    def _notify_fee(self, context: StepContext) -> None:
        fee_days = self._fee_days or ()
        if context.day not in fee_days:
            return
        terms = context.state.configuration.standby
        account = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, COMMITMENT_FEE_CONTRACT)
        accrued = context.state.ledger.balance(account)
        period_end = fee_period_end(context.date)
        start = max(period_end, context.grid.date_of(context.day - 1))
        after = self._fee_accrual(context, start, context.date)
        due = accrued - after
        if due <= AMOUNT_FLOOR:
            return
        context.add_obligation(
            Obligation(
                identifier=obligation_identifier(
                    STANDBY, ObligationKind.COMMITMENT_FEE, context.day
                ),
                day=context.day,
                kind=ObligationKind.COMMITMENT_FEE,
                counterparty=self._lender(context),
                amount=due,
                form=ObligationForm.CASH,
                contract=COMMITMENT_FEE_CONTRACT,
                settlement=(SettlementLeg(EntryCategory.COMMITMENT_FEE_PAID, account, due),),
            )
        )
        context.record(
            STANDBY,
            "commitment_fee_due",
            {
                "period_end": period_end.isoformat(),
                "amount": due,
                "rate": terms.commitment_fee_rate,
            },
        )

    def securities_inflows(self, context: StepContext) -> None:
        """Pay released cash margin and unnetted margin interest due today."""
        due = [payment for payment in self._records.payments if payment.day == context.day]
        if not due:
            return
        self._records.payments = [p for p in self._records.payments if p.day != context.day]
        entries: list[Entry] = []
        balances = context.state.ledger.balances()
        margin = cash_collateral(balances, STANDBY_POOL)
        receivable = balances.get(
            Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, STANDBY_CASH_MARGIN_CONTRACT), 0.0
        )
        whole = False
        for payment in due:
            if payment.kind == MARGIN_INTEREST:
                amount = min(payment.amount or 0.0, receivable)
                receivable -= amount
                entries.extend(_inflow(context, EntryCategory.COLLATERAL_INTEREST_RECEIVED, amount))
            elif payment.amount is None:
                whole = True
            else:
                amount = min(payment.amount, margin)
                margin -= amount
                entries.extend(_inflow(context, EntryCategory.CASH_MARGIN_RETURNED, amount))
        if whole and margin > 0.0:
            entries.extend(_inflow(context, EntryCategory.CASH_MARGIN_RETURNED, margin))
        context.post(entries)

    def draws(self, context: StepContext) -> None:
        """Settle today's draws and deliver pledges made with no deficit called."""
        records = self._records
        inventory = context.state.inventory
        for pledge in [p for p in records.pledges if p.day == context.day]:
            for item in pledge.securities:
                inventory.move(
                    context.day,
                    context.position,
                    item.line,
                    item.quantity,
                    FREE,
                    STANDBY_POOL,
                    "pledged to the standby pool",
                )
        entries: list[Entry] = []
        for draw in [d for d in records.draws if d.day == context.day]:
            for item in draw.collateral:
                inventory.move(
                    context.day,
                    context.position,
                    item.line,
                    item.quantity,
                    FREE,
                    STANDBY_POOL,
                    "standby draw collateral",
                )
            entries.append(
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.STANDBY_DRAW,
                    debit=FREE_CASH,
                    credit=Account(AccountType.STANDBY_DRAWN),
                    amount=draw.amount,
                    contract=STANDBY,
                    memo="standby draw",
                )
            )
        context.post(entries)
        records.pledges = [p for p in records.pledges if p.day != context.day]
        records.draws = [d for d in records.draws if d.day != context.day]

    def securities_deadline(self, context: StepContext) -> None:
        """Complete the releases of the day; once all standby debt is repaid, schedule the
        release of the whole cash margin."""
        records = self._records
        inventory = context.state.inventory
        for release in [r for r in records.releases if r.day == context.day]:
            for item in release.securities:
                inventory.move(
                    context.day,
                    context.position,
                    item.line,
                    item.quantity,
                    STANDBY_POOL,
                    FREE,
                    "released from the standby pool",
                )
        records.releases = [r for r in records.releases if r.day != context.day]
        records.elections = [e for e in records.elections if e.day != context.day]
        balances = context.state.ledger.balances()
        terms = context.state.configuration.standby.cash_margin
        if (
            terms.release_in_full_on_full_repayment
            and standby_secured_amount(balances) <= AMOUNT_FLOOR
            and not any(p.kind == MARGIN_RELEASE and p.amount is None for p in records.payments)
        ):
            deficit = self._deficit_outstanding(context)
            if cash_collateral(balances, STANDBY_POOL) > 0.0 or deficit is not None:
                pay_day = context.day + terms.release_payment_lag_days
                scheduled = self._scheduled_cash_release() or 0.0
                records.payments.append(CashPayment(pay_day, MARGIN_RELEASE, None))
                released = (
                    cash_collateral(balances, STANDBY_POOL)
                    - scheduled
                    + (0.0 if deficit is None else deficit.amount)
                )
                if released > AMOUNT_FLOOR:
                    give_release(
                        context,
                        self.name,
                        CollateralRelease(STANDBY_POOL, None, released, pay_day),
                    )

    def reconciliation(self, context: StepContext) -> Sequence[ReconciliationItem]:
        """The amount drawn within the limit; only eligible lines in the standby pool."""
        state = context.state
        config = state.configuration
        drawn = standby_drawn(state.ledger.balances())
        haircuts = standby_haircuts(config)
        ineligible = math.fsum(
            quantity
            for (line, location), quantity in state.inventory.holdings().items()
            if location == STANDBY_POOL and line not in haircuts
        )
        return (
            ReconciliationItem(
                "standby.drawn_within_limit", self.limit - drawn, 0.0, 1e-9, Comparison.AT_LEAST
            ),
            ReconciliationItem(
                "standby.drawn_non_negative", drawn, 0.0, 1e-12, Comparison.AT_LEAST
            ),
            ReconciliationItem("standby.pool_eligible_only", ineligible, 0.0, 1e-12),
        )

    # Terms in force ---------------------------------------------------------------------

    def terms_in_force(self, context: StepContext) -> Mapping[str, TermValue]:
        """Terms observed by the policy at the decision.

        ``commitment_in_force``, ``commitment_ended_day``, ``commitment_end_reason``,
        ``principal_due_day``, ``limit``, ``drawn``, ``available`` (limit less drawn while the
        commitment is in force, else zero), ``principal_due``, ``interest_due``,
        ``secured_amount_pro_forma``, ``collateral``, ``equity_cap``, ``cash_margin``,
        ``deficit_called`` (the deficit called today, zero if none), ``excess``,
        ``fee_accrued``, ``next_fee_payment_day``, ``treasury_haircut``,
        ``equity_haircut``, ``equity_share``.
        """
        state = context.state
        config = state.configuration
        terms = config.standby
        balances = state.ledger.balances()
        drawn = standby_drawn(balances)
        principal_due, interest_due = standby_dues(context.book, context.day, self._lender(context))
        result = self._coverage(context, pending=False)
        in_force = self.commitment_in_force(context.day)
        deficit = 0.0
        if self._records.deficit is not None and self._records.deficit_day == context.day:
            deficit = context.book.record(self._records.deficit).original_amount
        upcoming = [day for day in (self._fee_days or ()) if day > context.day]
        return {
            "commitment_in_force": in_force,
            "commitment_ended_day": self._status.ended_day,
            "commitment_end_reason": self._status.reason,
            "principal_due_day": self._status.principal_due_day,
            "limit": self.limit,
            "drawn": drawn,
            "available": max(self.limit - drawn, 0.0) if in_force else 0.0,
            "principal_due": principal_due,
            "interest_due": interest_due,
            "secured_amount_pro_forma": result.requirement,
            "collateral": result.collateral,
            "equity_cap": result.equity_cap,
            "cash_margin": result.cash,
            "deficit_called": deficit,
            "excess": result.excess,
            "fee_accrued": balances.get(
                Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, COMMITMENT_FEE_CONTRACT),
                0.0,
            ),
            "next_fee_payment_day": upcoming[0] if upcoming else None,
            "treasury_haircut": terms.treasury_haircut,
            "equity_haircut": terms.equity_haircut,
            "equity_share": terms.equity_max_share_of_drawn,
        }

    # Handlers ---------------------------------------------------------------------------

    def action_handlers(self) -> Mapping[str, ActionHandler]:
        """Handlers of the standby action kinds."""
        return {
            DRAW_STANDBY: _Handler(self._validate_draw, self._accept_draw),
            REPAY_STANDBY: _Handler(self._validate_repay, self._accept_repay),
            PLEDGE_STANDBY: _Handler(self._validate_pledge, self._accept_pledge),
            RELEASE_STANDBY: _Handler(self._validate_release, self._accept_release),
        }

    def securities_handlers(self) -> Mapping[ObligationKind, SecuritiesHandler]:
        """Delivery of the securities elected against standby-pool deficits."""
        return {ObligationKind.STANDBY_POOL_TOP_UP: _TopUpHandler(self)}

    def _ineligible(self, context: StepContext, items: Sequence[SecurityQuantity]) -> str:
        haircuts = standby_haircuts(context.state.configuration)
        lines = [item.line for item in items if item.line not in haircuts]
        if lines:
            return f"{', '.join(lines)} is not eligible collateral for the standby pool"
        return ""

    def _not_held(self, context: StepContext, items: Sequence[SecurityQuantity]) -> str:
        pooled = self._pooled_after_pending(context)
        short = [
            item.line
            for item in items
            if item.quantity > pooled.get(item.line, 0.0) + _guard(item.quantity)
        ]
        if short:
            return f"the standby pool does not hold the quantity released of {', '.join(short)}"
        return ""

    def _validate_draw(self, action: Action, context: StepContext) -> Validation:
        draw = as_action(action, DrawStandby)
        config = context.state.configuration
        terms = config.standby
        if context.position is not EventPosition.DECISION:
            return Validation.reject(
                f"a standby draw is requested by the cut-off at the decision "
                f"({terms.request_time.isoformat()}), not at {context.moment.label()}"
            )
        if not self.commitment_in_force(context.day):
            return Validation.reject(self._ended_reason())
        if context.date > terms.commitment_end:
            self._end(context, EXPIRED, f"the commitment ended on {terms.commitment_end}", 0)
            return Validation.reject(self._ended_reason())
        results = evaluate_conditions(
            terms.commitment_conditions, context.state, context.book, context.moment
        )
        failed = _failed(results)
        if failed:
            self._end(
                context,
                ",".join(str(result.condition) for result in failed),
                _describe(failed),
                terms.failed_condition_repayment_lag_days,
            )
            return Validation.reject(self._ended_reason())
        draw_conditions = _failed(
            evaluate_conditions(terms.draw_conditions, context.state, context.book, context.moment)
        )
        if draw_conditions:
            return Validation.reject(
                f"a draw condition fails at the request: {_describe(draw_conditions)}"
            )
        drawn = standby_drawn(context.state.ledger.balances())
        available = self.limit - drawn - self._pending_draws(context)
        if draw.amount > available + _guard(self.limit):
            return Validation.reject(
                f"the draw of {draw.amount!r} exceeds the available limit {max(available, 0.0)!r}"
                f" (limit {self.limit!r}, drawn {drawn!r})"
            )
        ineligible = self._ineligible(context, draw.collateral)
        if ineligible:
            return Validation.reject(
                f"{StandbyCondition.ELIGIBLE_COLLATERAL_DELIVERED}: {ineligible}"
            )
        before = self._coverage(context, pending=True)
        after = self._coverage(
            context,
            pending=True,
            quantity_changes=_quantity_map(draw.collateral),
            secured_change=draw.amount,
            principal_change=draw.amount,
        )
        floor = min(before.surplus, 0.0)
        if after.surplus < floor - _guard(after.requirement):
            return Validation.reject(
                f"{StandbyCondition.ELIGIBLE_COLLATERAL_DELIVERED}: the collateral does not "
                f"cover the draw: pool collateral {after.collateral!r} against "
                f"{after.requirement!r} secured after the draw, short by "
                f"{floor - after.surplus!r}"
            )
        for item in draw.collateral:
            context.pending.record(
                PendingChange(DRAW_STANDBY, STANDBY_POOL, item.line, item.quantity)
            )
        context.pending.record(PendingChange(DRAW_STANDBY, STANDBY_POOL, None, 0.0, draw.amount))
        return Validation.accept(resource_claim(draw))

    def _ended_reason(self) -> str:
        status = self._status
        return (
            f"the standby commitment ended on day {status.ended_day} ({status.reason}): "
            f"{status.detail}"
        )

    def _accept_draw(self, action: Action, context: StepContext) -> None:
        draw = as_action(action, DrawStandby)
        self._records.draws.append(PendingDraw(context.day, draw.amount, draw.collateral))

    def _validate_repay(self, action: Action, context: StepContext) -> Validation:
        repayment = as_action(action, RepayStandby)
        if context.position is not EventPosition.DECISION:
            return Validation.reject("a standby repayment is requested at the decision")
        balances = context.state.ledger.balances()
        principal_due, _ = standby_dues(context.book, context.day, self._lender(context))
        rolling = standby_drawn(balances) - principal_due - self._pending_repayments(context)
        if repayment.amount > rolling + _guard(repayment.amount):
            return Validation.reject(
                f"the repayment of {repayment.amount!r} exceeds the {max(rolling, 0.0)!r} "
                "drawn that would otherwise roll"
            )
        held = self._not_held(context, repayment.release)
        if held:
            return Validation.reject(held)
        cash_held = self._cash_after_pending(context)
        if repayment.release_cash > cash_held + _guard(repayment.release_cash):
            return Validation.reject(
                f"the release of {repayment.release_cash!r} of cash exceeds the "
                f"{max(cash_held, 0.0)!r} held"
            )
        after = self._coverage(
            context,
            pending=True,
            quantity_changes=_quantity_map(repayment.release, -1.0),
            cash_change=-min(repayment.release_cash, max(cash_held, 0.0)),
            secured_change=-repayment.amount,
            principal_change=-repayment.amount,
        )
        if after.surplus < -_guard(after.requirement):
            return Validation.reject(
                "the release exceeds the excess the repayment creates: pool collateral "
                f"{after.collateral!r} against {after.requirement!r} secured, short by "
                f"{after.deficit!r}"
            )
        context.pending.record(
            PendingChange(REPAY_STANDBY, STANDBY_POOL, None, 0.0, -repayment.amount)
        )
        for item in repayment.release:
            context.pending.record(
                PendingChange(REPAY_STANDBY, STANDBY_POOL, item.line, -item.quantity)
            )
        if repayment.release_cash > 0.0:
            context.pending.record(
                PendingChange(REPAY_STANDBY, STANDBY_POOL, None, -repayment.release_cash)
            )
        return Validation.accept(resource_claim(repayment))

    def _accept_repay(self, action: Action, context: StepContext) -> None:
        repayment = as_action(action, RepayStandby)
        records = self._records
        records.repayments += 1
        identifier = obligation_identifier(
            STANDBY,
            ObligationKind.STANDBY_PRINCIPAL,
            context.day,
            "repayment",
            str(records.repayments),
        )
        context.add_obligation(
            _principal_obligation(identifier, context.day, self._lender(context), repayment.amount)
        )
        self._schedule_release(context, repayment.release, repayment.release_cash)

    def _schedule_release(
        self, context: StepContext, securities: tuple[SecurityQuantity, ...], cash: float
    ) -> None:
        terms = context.state.configuration.standby
        move_day = release_move_day(context.day, terms.release_lag_days)
        if securities:
            if move_day is None:
                for item in securities:
                    context.state.inventory.move(
                        context.day,
                        context.position,
                        item.line,
                        item.quantity,
                        STANDBY_POOL,
                        FREE,
                        "released from the standby pool",
                    )
            else:
                self._records.releases.append(SecuritiesRelease(move_day, securities))
                for item in securities:
                    give_release(
                        context,
                        self.name,
                        CollateralRelease(STANDBY_POOL, item.line, item.quantity, move_day),
                    )
        if cash > 0.0:
            day = context.day + terms.cash_margin.release_payment_lag_days
            self._records.payments.append(CashPayment(day, MARGIN_RELEASE, cash))
            give_release(context, self.name, CollateralRelease(STANDBY_POOL, None, cash, day))

    def _validate_pledge(self, action: Action, context: StepContext) -> Validation:
        pledge = as_action(action, PledgeStandby)
        if context.position is not EventPosition.DECISION:
            return Validation.reject("a standby pledge is requested at the decision")
        ineligible = self._ineligible(context, pledge.securities)
        if ineligible:
            return Validation.reject(ineligible)
        for item in pledge.securities:
            context.pending.record(
                PendingChange(PLEDGE_STANDBY, STANDBY_POOL, item.line, item.quantity)
            )
        return Validation.accept(resource_claim(pledge))

    def _accept_pledge(self, action: Action, context: StepContext) -> None:
        pledge = as_action(action, PledgeStandby)
        records = self._records
        deficit = self._deficit_outstanding(context)
        if deficit is None:
            records.pledges.append(PendingPledge(context.day, pledge.securities))
            return
        config = context.state.configuration
        haircuts = standby_haircuts(config)
        marks = context.state.line_marks()
        equity_line = config.equity.line_id
        candidates = tuple(
            CollateralLine(
                item.line,
                item.quantity,
                close_unit_value(marks[item.line]),
                haircuts[item.line],
                item.line == equity_line,
            )
            for item in pledge.securities
        )
        test = self._coverage(context, pending=False)
        counted = test.equity_value
        for election in records.elections:
            if election.day == context.day:
                counted += self._election_equity(context, election)
        cap = test.equity_cap if test.equity_cap is not None else math.inf
        headroom = max(cap - counted, 0.0)
        value = deliverable_value(candidates, equity_headroom=headroom)
        elected = min(deficit.amount, value)
        if elected <= 0.0:
            records.pledges.append(PendingPledge(context.day, pledge.securities))
            return
        identifier = obligation_identifier(
            STANDBY,
            ObligationKind.STANDBY_POOL_TOP_UP,
            context.day,
            str(len([e for e in records.elections if e.day == context.day]) + 1),
        )
        elect_securities(context, deficit.identifier, elected, identifier)
        records.elections.append(Election(identifier, context.day, pledge.securities, headroom))

    def _election_equity(self, context: StepContext, election: Election) -> float:
        config = context.state.configuration
        marks = context.state.line_marks()
        equity_line = config.equity.line_id
        value = math.fsum(
            item.quantity
            * close_unit_value(marks[item.line])
            * (1.0 - config.standby.equity_haircut)
            for item in election.securities
            if item.line == equity_line
        )
        return min(value, election.equity_headroom)

    def _validate_release(self, action: Action, context: StepContext) -> Validation:
        release = as_action(action, ReleaseStandby)
        if context.position is not EventPosition.DECISION:
            return Validation.reject("a standby release is requested at the decision")
        held = self._not_held(context, release.securities)
        if held:
            return Validation.reject(held)
        cash_held = self._cash_after_pending(context)
        if release.cash > cash_held + _guard(release.cash):
            return Validation.reject(
                f"the release of {release.cash!r} of cash exceeds the {max(cash_held, 0.0)!r} held"
            )
        after = self._coverage(
            context,
            pending=True,
            quantity_changes=_quantity_map(release.securities, -1.0),
            cash_change=-min(release.cash, max(cash_held, 0.0)),
        )
        if after.surplus < -_guard(after.requirement):
            return Validation.reject(
                "the release exceeds the excess of the standby pool: collateral "
                f"{after.collateral!r} against {after.requirement!r} secured, short by "
                f"{after.deficit!r}"
            )
        for item in release.securities:
            context.pending.record(
                PendingChange(RELEASE_STANDBY, STANDBY_POOL, item.line, -item.quantity)
            )
        if release.cash > 0.0:
            context.pending.record(
                PendingChange(RELEASE_STANDBY, STANDBY_POOL, None, -release.cash)
            )
        return Validation.accept(resource_claim(release))

    def _accept_release(self, action: Action, context: StepContext) -> None:
        release = as_action(action, ReleaseStandby)
        self._schedule_release(context, release.securities, release.cash)

    # Securities delivery ----------------------------------------------------------------

    def _election(self, identifier: str) -> Election:
        for election in self._records.elections:
            if election.identifier == identifier:
                return election
        raise StandbyError(f"no securities were elected for {identifier}")

    def top_up_deliverable(self, obligation: Obligation, context: StepContext) -> float:
        """Value of the elected securities still free, at the valuation of the election."""
        election = self._election(obligation.identifier)
        config = context.state.configuration
        haircuts = standby_haircuts(config)
        marks = context.state.line_marks()
        inventory = context.state.inventory
        candidates = tuple(
            CollateralLine(
                item.line,
                min(item.quantity, max(inventory.free(item.line), 0.0)),
                close_unit_value(marks[item.line]),
                haircuts[item.line],
                item.line == config.equity.line_id,
            )
            for item in election.securities
        )
        return deliverable_value(candidates, equity_headroom=election.equity_headroom)

    def deliver_top_up(self, obligation: Obligation, context: StepContext) -> None:
        """Move the elected securities from free inventory to the standby pool."""
        election = self._election(obligation.identifier)
        inventory = context.state.inventory
        for item in election.securities:
            quantity = min(item.quantity, inventory.free(item.line))
            if quantity > 0.0:
                inventory.move(
                    context.day,
                    context.position,
                    item.line,
                    quantity,
                    FREE,
                    STANDBY_POOL,
                    "elected against a standby pool deficit",
                )

    # Export -----------------------------------------------------------------------------

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data export of the component's own state."""
        status, records = self._status, self._records
        return {
            "limit": self.limit,
            "commitment": {
                "ended_day": status.ended_day,
                "reason": status.reason,
                "detail": status.detail,
                "principal_due_day": status.principal_due_day,
            },
            "fee_payment_days": None if self._fee_days is None else list(self._fee_days),
            "draws": [
                {"day": d.day, "amount": d.amount, "collateral": _securities_record(d.collateral)}
                for d in records.draws
            ],
            "pledges": [
                {"day": p.day, "securities": _securities_record(p.securities)}
                for p in records.pledges
            ],
            "elections": [
                {
                    "identifier": e.identifier,
                    "day": e.day,
                    "securities": _securities_record(e.securities),
                    "equity_headroom": e.equity_headroom,
                }
                for e in records.elections
            ],
            "releases": [
                {"day": r.day, "securities": _securities_record(r.securities)}
                for r in records.releases
            ],
            "payments": [
                {"day": p.day, "kind": p.kind, "amount": p.amount} for p in records.payments
            ],
            "repayments": records.repayments,
            "deficit": records.deficit,
            "deficit_day": records.deficit_day,
        }


# Helpers --------------------------------------------------------------------------------


def _principal_obligation(identifier: str, day: int, lender: str, amount: float) -> Obligation:
    return Obligation(
        identifier=identifier,
        day=day,
        kind=ObligationKind.STANDBY_PRINCIPAL,
        counterparty=lender,
        amount=amount,
        form=ObligationForm.CASH,
        contract=STANDBY,
        settlement=(
            SettlementLeg(
                EntryCategory.STANDBY_PRINCIPAL_REPAID, Account(AccountType.STANDBY_DRAWN), amount
            ),
        ),
    )


def _net_entries(context: StepContext, amount: float) -> tuple[Entry, ...]:
    return net_collateral_interest(
        context.day,
        context.position,
        STANDBY_CASH_MARGIN_CONTRACT,
        STANDBY_INTEREST_CONTRACT,
        amount,
    )


def _inflow(context: StepContext, category: EntryCategory, amount: float) -> tuple[Entry, ...]:
    if not amount > 0.0:
        return ()
    if category is EntryCategory.COLLATERAL_INTEREST_RECEIVED:
        credit = Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, STANDBY_CASH_MARGIN_CONTRACT)
        memo = "interest on standby cash margin paid to the fund"
    else:
        credit = Account(AccountType.CASH_MARGIN_STANDBY_LENDER)
        memo = "standby cash margin returned"
    return (
        Entry(
            day=context.day,
            position=context.position,
            category=category,
            debit=FREE_CASH,
            credit=credit,
            amount=amount,
            contract=STANDBY_CASH_MARGIN_CONTRACT,
            memo=memo,
        ),
    )


class _Handler:
    """An action handler made of the component's validation and execution."""

    __slots__ = ("_accept", "_validate")

    def __init__(
        self,
        validate: Callable[[Action, StepContext], Validation],
        accept: Callable[[Action, StepContext], None],
    ) -> None:
        self._validate = validate
        self._accept = accept

    def validate(self, action: Action, context: StepContext) -> Validation:
        """Validate against the facility terms; state the resources used."""
        return self._validate(action, context)

    def accept(self, action: Action, context: StepContext) -> None:
        """Execute or record the accepted action."""
        self._accept(action, context)


class _TopUpHandler:
    """Delivery of standby-pool top-ups."""

    __slots__ = ("_component",)

    def __init__(self, component: StandbyFacilityComponent) -> None:
        self._component = component

    def deliverable(self, obligation: Obligation, context: StepContext) -> float:
        """Value of the elected securities still free."""
        return self._component.top_up_deliverable(obligation, context)

    def deliver(self, obligation: Obligation, context: StepContext) -> None:
        """Deliver the elected securities."""
        self._component.deliver_top_up(obligation, context)
