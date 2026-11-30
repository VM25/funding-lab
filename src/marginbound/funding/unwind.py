"""Unwind of pledged repo collateral: the acceptance test at the decision position and the
settlement of the proceeds against the amounts due to the lender.

A pledged Treasury sold for settlement on day ``s`` stays in the repo pool, flagged as sold,
until settlement. Its net proceeds are applied at the unwinds position of ``s``, atomically
with delivery from the pool, in the configured order (``repo.unwind_application_order``):

* lender dues: the principal and interest due to the lender in the securities window of
  ``s`` under the obligations in scope (``repo.unwind_lender_due_scope``), in settlement
  order and, within an obligation, interest legs before principal legs. A due the proceeds
  do not cover stays due for its uncovered part, the only partial settlement permitted. The
  cash part of a coverage deficit is never among them;
* overnight prepayment: principal of the uncommitted tranches beyond the principal still due
  that day, in tranche order;
* free cash: the remainder.

Acceptance. The unwind of quantity ``q`` of a line decided on day ``t`` is accepted only if
the repo pool covers the amount secured after the security is removed and its net proceeds
are applied, at the marks of the close of ``t - 1``, ex-coupon for a coupon paid on or
before ``s``, at the haircut of the coverage test of ``s`` as notified by the decision (the
haircut known to apply then; at the contract's T+1 a change for ``s`` is notified on ``t``):

    sum_i q_i u_i (1 - h_s) + K  >=  R_s - A,

where the pool quantities ``q_i`` are those held less the quantity sold and the changes of
the other actions accepted at the same decision, ``K`` the cash margin pro forma for
today's cash-deadline deficit part, ``R_s`` the repo principal and accrued interest at the
open of ``s`` pro forma for every payment known by the decision, and ``A`` the part of the
proceeds of every unwind accepted at this decision that the application order sends to repo
and incremental dues and to the overnight prepayment. Dues known at the decision for ``s``:
those already notified; otherwise the interest accruing to ``s`` and the term principal of
a maturity on ``s`` notified as not renewed. Principal not yet notified as not rolled is
assumed to roll. Interest to ``s`` accrues at the overnight rate of the last close plus
each contract's spread. Because proceeds beyond the dues of ``s`` prepay overnight funding
or become free cash, an unwind against a maturing term tranche is decided
``repo.unwind_term_maturity_lead_days`` business days before the maturity.

Amounts are USD millions; quantities are line units; rates and haircuts are decimals.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from marginbound.config.schema import (
    Commitment,
    FundConfig,
    InterestTiming,
    LenderObligation,
    UnwindApplication,
)
from marginbound.funding.actions import (
    BORROW,
    INCREMENTAL,
    PLEDGE_REPO,
    REPAY,
    SALES,
    STANDBY_INTEREST_CONTRACT,
    UNWIND,
)
from marginbound.funding.collateral import (
    CALL_TOLERANCE,
    Coverage,
    cash_collateral,
    close_unit_value,
    coverage,
    held_lines,
    interest,
    released_cash,
    released_quantities,
    repo_haircuts,
    with_changes,
)
from marginbound.funding.regimes import NotifiedFunding
from marginbound.funding.saleterms import (
    SaleCostInForce,
    SaleQuote,
    SaleSettlement,
    SaleTermsError,
    apply_proceeds,
    lender_dues,
    quote_sale,
    sale_settlements,
)
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import REPO_POOL, STANDBY_POOL
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.simulation.components import PendingChange, StepContext
from marginbound.simulation.errors import InvalidInputError
from marginbound.simulation.obligations import Obligation, ObligationKind

UNWIND_CONTRACT: Final = f"{SALES}.unwind"
"""Contract reference of the entries of an unwind."""

_SCOPE_KINDS: Final[Mapping[LenderObligation, tuple[ObligationKind, ...]]] = {
    LenderObligation.REPO: (ObligationKind.OVERNIGHT_REPO, ObligationKind.TERM_REPO),
    LenderObligation.INCREMENTAL: (ObligationKind.INCREMENTAL_BORROWING,),
    LenderObligation.STANDBY: (ObligationKind.STANDBY_INTEREST, ObligationKind.STANDBY_PRINCIPAL),
}
_REPO_KINDS: Final = frozenset(
    {
        ObligationKind.OVERNIGHT_REPO,
        ObligationKind.INCREMENTAL_BORROWING,
        ObligationKind.TERM_REPO,
    }
)
_STANDBY_KINDS: Final = frozenset(
    {ObligationKind.STANDBY_INTEREST, ObligationKind.STANDBY_PRINCIPAL}
)


UNWIND_SETTLEMENT_LAG_DAYS: Final = 1
"""Business days from the execution of an unwind to its settlement: the contract's T+1."""


def check_unwind_terms(config: FundConfig) -> None:
    """Refuse an unwind settlement lag other than the contract's T+1.

    At T+1 the haircut of the settlement day is notified by the decision that accepts the
    unwind, and the common validator values the dues of that day; a longer lag would make
    the acceptance depend on terms not yet notified.

    Raises:
        InvalidInputError: If unwinds are allowed with another settlement lag.
    """
    lag = config.repo.unwind_settlement_lag_days
    if config.repo.dvp_unwind_allowed and lag != UNWIND_SETTLEMENT_LAG_DAYS:
        raise InvalidInputError(
            f"an unwind settles T+{UNWIND_SETTLEMENT_LAG_DAYS} under the contract; a "
            f"settlement lag of {lag} business days cannot be honoured"
        )


def _amount(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise SaleTermsError(f"{name} must be a finite number, got {value!r}")
    if value < 0.0:
        raise SaleTermsError(f"{name} must be non-negative, got {value!r}")
    return float(value)


# Scope and tranches ---------------------------------------------------------------------


def due_kinds_in_scope(config: FundConfig) -> frozenset[ObligationKind]:
    """Obligation classes whose amounts due on the settlement day take unwind proceeds."""
    kinds: set[ObligationKind] = set()
    for scope in config.repo.unwind_lender_due_scope:
        kinds.update(_SCOPE_KINDS[scope])
    return frozenset(kinds)


def dues_in_scope(context: StepContext, day: int) -> tuple[Obligation, ...]:
    """Outstanding amounts due to the lender in the securities window of ``day`` that take
    unwind proceeds, in settlement order."""
    config = context.state.configuration
    kinds = due_kinds_in_scope(config)
    return tuple(
        obligation
        for obligation in lender_dues(context.book, day, config.repo.lender_id)
        if obligation.kind in kinds
    )


def overnight_tranches(config: FundConfig) -> tuple[str, ...]:
    """Uncommitted repo tranches, which unwind proceeds may prepay, in tranche order."""
    return tuple(
        tranche.tranche_id
        for tranche in config.repo.tranches
        if tranche.commitment is Commitment.UNCOMMITTED
    )


def _principal(tranche: str) -> Account:
    return Account(AccountType.REPO_PRINCIPAL, tranche)


def _accrued(contract: str) -> Account:
    return Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, contract)


def _legs_debiting(obligations: Iterable[Obligation], account: Account) -> float:
    return math.fsum(
        leg.amount
        for obligation in obligations
        for leg in obligation.settlement
        if leg.debit == account
    )


def _split_dues(obligations: Iterable[Obligation]) -> tuple[float, float]:
    """Total of repo and incremental dues, and of standby dues."""
    items = tuple(obligations)
    repo = math.fsum(o.amount for o in items if o.kind in _REPO_KINDS)
    standby = math.fsum(o.amount for o in items if o.kind in _STANDBY_KINDS)
    return repo, standby


# Allocation -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProceedsAllocation:
    """Net proceeds split by destination in the application order.

    Attributes:
        repo_dues: Applied to repo and incremental amounts due, USD millions.
        standby_dues: Applied to standby amounts due, USD millions.
        prepayment: Overnight principal prepaid, USD millions.
        free_cash: Remainder paid to the fund, USD millions.
    """

    repo_dues: float
    standby_dues: float
    prepayment: float
    free_cash: float

    @property
    def repo_reduction(self) -> float:
        """Fall in the amount secured by the repo pool: repo dues paid plus prepayment."""
        return self.repo_dues + self.prepayment

    @property
    def total(self) -> float:
        """Proceeds allocated."""
        return math.fsum((self.repo_dues, self.standby_dues, self.prepayment, self.free_cash))


def allocate_proceeds(
    net: float,
    order: Sequence[UnwindApplication],
    *,
    repo_dues: float,
    standby_dues: float,
    prepayment_room: float,
) -> ProceedsAllocation:
    """Split net proceeds in the application order: lender dues (repo and incremental
    before standby, the settlement order), overnight prepayment up to its room, then free
    cash.

    Raises:
        SaleTermsError: If an amount is negative or not finite, or the order does not end
            in free cash.
    """
    left = _amount(net, "net proceeds")
    repo_due = _amount(repo_dues, "repo dues")
    standby_due = _amount(standby_dues, "standby dues")
    room = _amount(prepayment_room, "prepayment room")
    if not order or order[-1] is not UnwindApplication.FREE_CASH:
        raise SaleTermsError("the unwind application order ends in free cash")
    repo = standby = prepaid = free = 0.0
    for step in order:
        if step is UnwindApplication.LENDER_DUE_TODAY:
            repo = min(left, repo_due)
            left -= repo
            standby = min(left, standby_due)
            left -= standby
        elif step is UnwindApplication.OVERNIGHT_PREPAYMENT:
            prepaid = min(left, room)
            left -= prepaid
        else:
            free = max(left, 0.0)
            left = 0.0
    return ProceedsAllocation(repo, standby, prepaid, free)


# Projection of the settlement day -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SettlementProjection:
    """Lender positions at the unwinds position of a settlement day, before the proceeds of
    the unwinds decided today.

    Attributes:
        day: Day of the decision.
        settlement_day: Settlement day.
        repo_secured: Repo principal and accrued interest, every tranche and incremental
            borrowing, at the open of the settlement day, pro forma for the payments known
            by the decision and the other actions accepted at it, USD millions.
        repo_dues: Repo and incremental amounts due on the settlement day that take
            proceeds, USD millions.
        standby_dues: Standby amounts due on the settlement day that take proceeds, USD
            millions.
        prepayment_room: Overnight principal that proceeds may prepay, USD millions.
        deficit_cash: Cash part of today's repo coverage deficit counted as cash margin at
            settlement, USD millions.
    """

    day: int
    settlement_day: int
    repo_secured: float
    repo_dues: float
    standby_dues: float
    prepayment_room: float
    deficit_cash: float


def _contract_rate(base: float, spread: float) -> float:
    return base + spread


def _renewed_before(notified: NotifiedFunding, tranche: str, day: int) -> bool:
    """True when a notified renewal of the tranche took effect before ``day``."""
    return any(
        item.tranche_id == tranche and item.renewed and item.maturity_day < day
        for item in notified.renewals
    )


def _accrued_at(
    principal: float,
    accrued: float,
    *,
    rates: Sequence[float],
    dates: Sequence[dt.date],
    daily: bool,
) -> float:
    """Interest accrued at the open of the last of ``dates`` on a constant principal.

    Each period between consecutive dates accrues at its rate. A line whose interest is
    paid daily carries only the last period, plus ``accrued`` when there is one period; a
    line paid at maturity carries ``accrued`` plus every period.
    """
    periods = [
        interest(max(principal, 0.0), rate, start, end)
        for rate, start, end in zip(rates, dates[:-1], dates[1:], strict=True)
    ]
    carried = max(accrued, 0.0)
    if daily:
        return (carried if len(periods) == 1 else 0.0) + periods[-1]
    return carried + math.fsum(periods)


def project_settlement(
    context: StepContext, settlement_day: int, *, deficit_haircut: float
) -> SettlementProjection:
    """Project the lender positions at the unwinds position of ``settlement_day`` from
    the decision position of today.

    Pro forma: every payment due in today's securities window is made; today's unwinds
    settle with their proceeds applied in the application order; the borrowing,
    repayments and standby draws accepted at this decision settle; the cash part of
    today's repo coverage deficit, less the value elected in securities by the pledges
    accepted at this decision at ``deficit_haircut``, is delivered. Interest accrues from
    today to the settlement day at the overnight rate of the last close plus each
    contract's spread, a renewed term tranche at the renewal spread.

    Raises:
        SaleTermsError: If the context is not the decision or the settlement day is not
            after today.
    """
    if context.position is not EventPosition.DECISION:
        raise SaleTermsError("an unwind is projected at the decision position")
    day = context.day
    if not settlement_day > day:
        raise SaleTermsError(f"an unwind decided on day {day} settles later, not {settlement_day}")
    state = context.state
    config = state.configuration
    lender = config.repo.lender_id
    order = config.repo.unwind_application_order
    balances: dict[Account, float] = dict(state.ledger.balances())

    def balance(account: Account) -> float:
        return balances.get(account, 0.0)

    # Today's securities-window payments.
    today_window = context.book.outstanding(day, EventPosition.SECURED_FUNDING_PAYMENTS)
    for obligation in today_window:
        for leg in obligation.settlement:
            balances[leg.debit] = balance(leg.debit) - leg.amount

    # Today's unwind settlements: proceeds beyond today's dues prepay overnight principal.
    overnight = overnight_tranches(config)
    settling = [s for s in sale_settlements(context.journal.notices, day) if s.unwind]
    if settling:
        repo_today, standby_today = _split_dues(dues_in_scope(context, day))
        room = math.fsum(max(balance(_principal(t)), 0.0) for t in overnight)
        allocation = allocate_proceeds(
            math.fsum(s.net for s in settling),
            order,
            repo_dues=repo_today,
            standby_dues=standby_today,
            prepayment_room=room,
        )
        prepay = allocation.prepayment
        for tranche_id in overnight:
            account = _principal(tranche_id)
            paid = min(prepay, max(balance(account), 0.0))
            balances[account] = balance(account) - paid
            prepay -= paid

    # Other actions accepted at this decision.
    repo_changes = [c for c in context.pending.at(REPO_POOL) if c.kind != UNWIND]
    standby_changes = [c for c in context.pending.at(STANDBY_POOL) if c.kind != UNWIND]
    borrowed = math.fsum(c.secured for c in repo_changes if c.kind == BORROW)
    repayments = [c for c in repo_changes if c.kind == REPAY and c.secured < 0.0]
    repaid_overnight = math.fsum(
        -c.secured for c in repayments if c.contract is None or c.contract in overnight
    )
    secured_other = math.fsum(c.secured for c in repo_changes)
    standby_other = math.fsum(c.secured for c in standby_changes)

    # Accrual from today to the settlement day.
    grid = context.grid
    days = list(range(day, settlement_day + 1))
    dates = [grid.date_of(d) for d in days]
    base = context.prior_close.overnight_rate
    notified = NotifiedFunding.from_notices(context.journal.notices, config, day)
    repo = config.repo

    def tranche_rates(tranche_id: str, spread: float) -> list[float]:
        return [
            _contract_rate(
                base, repo.renewal_spread if _renewed_before(notified, tranche_id, d) else spread
            )
            for d in days[1:]
        ]

    secured_parts: list[float] = []
    repo_dues: list[float] = []
    accrued_by_tranche: dict[str, float] = {}
    for tranche in repo.tranches:
        daily = (
            repo.overnight_interest_payment
            if tranche.commitment is Commitment.UNCOMMITTED
            else repo.term_interest_payment
        ) is InterestTiming.DAILY_WITH_ROLL
        principal = max(balance(_principal(tranche.tranche_id)), 0.0)
        accrued = _accrued_at(
            principal,
            balance(_accrued(tranche.tranche_id)),
            rates=tranche_rates(tranche.tranche_id, tranche.spread),
            dates=dates,
            daily=daily,
        )
        accrued_by_tranche[tranche.tranche_id] = accrued
        secured_parts.extend((principal, accrued))

    incremental_principal = max(balance(Account(AccountType.INCREMENTAL_BORROWING)), 0.0)
    incremental_rate = _contract_rate(base, config.uncommitted.spread)
    incremental_accrued = _accrued_at(
        incremental_principal,
        balance(_accrued(INCREMENTAL)),
        rates=[incremental_rate] * (len(dates) - 1),
        dates=dates,
        daily=True,
    )
    secured_parts.extend((incremental_principal, incremental_accrued))

    # Interest on the borrowing and repayments accepted at this decision, last period: a
    # repayment stops the interest of the facility it pays; one recorded without its
    # facility is taken at the lowest spread.
    last = interest(1.0, 1.0, dates[-2], dates[-1])
    spreads = {
        t.tranche_id: t.spread for t in repo.tranches if t.commitment is Commitment.UNCOMMITTED
    }
    spreads[INCREMENTAL] = config.uncommitted.spread
    lowest = min(spreads.values())
    secured_parts.append(secured_other)
    secured_parts.append(borrowed * incremental_rate * last)
    secured_parts.extend(
        c.secured * _contract_rate(base, spreads.get(c.contract or "", lowest)) * last
        for c in repayments
    )

    # Dues on the settlement day.
    scope = due_kinds_in_scope(config)
    known = tuple(
        o
        for o in context.book.known_outstanding()
        if o.day == settlement_day
        and o.counterparty == lender
        and o.kind in scope
        and o.position is EventPosition.SECURED_FUNDING_PAYMENTS
    )
    known_kinds = {o.kind for o in known}
    repo_dues.extend(o.amount for o in known if o.kind in _REPO_KINDS)
    if ObligationKind.OVERNIGHT_REPO in scope and ObligationKind.OVERNIGHT_REPO not in known_kinds:
        repo_dues.extend(accrued_by_tranche[t] for t in overnight)
    if (
        ObligationKind.INCREMENTAL_BORROWING in scope
        and ObligationKind.INCREMENTAL_BORROWING not in known_kinds
    ):
        repo_dues.append(incremental_accrued)
    if ObligationKind.TERM_REPO in scope and ObligationKind.TERM_REPO not in known_kinds:
        for tranche in repo.tranches:
            if tranche.commitment is Commitment.UNCOMMITTED:
                continue
            tid = tranche.tranche_id
            maturing = (
                tranche.maturity is not None and tranche.maturity.day == settlement_day
            ) or any(
                item.tranche_id == tid and item.renewal_maturity_day == settlement_day
                for item in notified.renewals
            )
            daily = repo.term_interest_payment is InterestTiming.DAILY_WITH_ROLL
            if maturing or daily:
                repo_dues.append(accrued_by_tranche[tid])
            if maturing:
                decision = notified.renewal(tid, settlement_day)
                if decision is not None and not decision.renewed:
                    repo_dues.append(max(balance(_principal(tid)), 0.0))

    standby_dues = [o.amount for o in known if o.kind in _STANDBY_KINDS]
    if (
        ObligationKind.STANDBY_INTEREST in scope
        and ObligationKind.STANDBY_INTEREST not in known_kinds
    ):
        drawn = max(balance(Account(AccountType.STANDBY_DRAWN)) + standby_other, 0.0)
        standby_rate = _contract_rate(base, config.standby.drawn_spread)
        standby_dues.append(
            _accrued_at(
                drawn,
                balance(_accrued(STANDBY_INTEREST_CONTRACT)),
                rates=[standby_rate] * (len(dates) - 1),
                dates=dates,
                daily=True,
            )
        )

    principal_due = math.fsum(_legs_debiting(known, _principal(t)) for t in overnight)
    room = math.fsum(max(balance(_principal(t)), 0.0) for t in overnight)
    room = max(room - principal_due - repaid_overnight, 0.0)

    # Cash part of today's repo deficit, less the value elected in securities.
    deficit = math.fsum(
        o.amount
        for o in context.book.outstanding(day, EventPosition.CASH_DEADLINE)
        if o.kind is ObligationKind.REPO_DEFICIT_CASH
    )
    deficit_cash = 0.0
    if deficit > 0.0:
        marks = state.line_marks()
        eligible = {line.line_id for line in config.treasuries}
        elected = math.fsum(
            c.quantity * close_unit_value(marks[c.line]) * (1.0 - deficit_haircut)
            for c in context.pending.at(REPO_POOL)
            if c.kind == PLEDGE_REPO
            and c.line is not None
            and c.line in eligible
            and c.quantity > 0.0
        )
        deficit_cash = max(deficit - elected, 0.0)

    return SettlementProjection(
        day=day,
        settlement_day=settlement_day,
        repo_secured=max(math.fsum(secured_parts), 0.0),
        repo_dues=math.fsum(repo_dues),
        standby_dues=math.fsum(standby_dues),
        prepayment_room=room,
        deficit_cash=deficit_cash,
    )


# Acceptance test ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UnwindAssessment:
    """Acceptance test of one unwind at the decision position.

    Attributes:
        line: Security line.
        quantity: Pooled quantity sold, line units.
        quote: Proceeds at the marks of the last close, ex-coupon for a coupon paid on or
            before settlement, at the cost in force on the execution day.
        haircut: Repo haircut of the settlement day's coverage test.
        projection: Lender positions on the settlement day.
        allocation: This unwind's proceeds by destination, after the unwinds accepted
            earlier at the same decision.
        coverage: Repo pool coverage with the security removed and the proceeds of every
            unwind of the decision applied.
    """

    line: str
    quantity: float
    quote: SaleQuote
    haircut: float
    projection: SettlementProjection
    allocation: ProceedsAllocation
    coverage: Coverage

    @property
    def settlement_day(self) -> int:
        """Settlement day of the unwind."""
        return self.quote.settlement_day

    @property
    def accepted(self) -> bool:
        """True when the pool covers the amount secured after the unwind."""
        return self.coverage.deficit <= CALL_TOLERANCE

    def pending_changes(self) -> tuple[PendingChange, ...]:
        """Changes the unwind makes to the repo pool, and to the standby pool's amount
        secured when part of its proceeds pays standby dues."""
        changes = [
            PendingChange(
                UNWIND, REPO_POOL, self.line, -self.quantity, -self.allocation.repo_reduction
            )
        ]
        if self.allocation.standby_dues > 0.0:
            changes.append(
                PendingChange(UNWIND, STANDBY_POOL, None, 0.0, -self.allocation.standby_dues)
            )
        return tuple(changes)


def pool_quantity_after(context: StepContext, line: str, quantity: float) -> float:
    """Unflagged repo-pool quantity of a line left after the releases still to complete,
    the changes accepted at this decision and an unwind of ``quantity``, line units."""
    pending = context.pending.quantities(REPO_POOL).get(line, 0.0)
    released = released_quantities(context.journal.notices, REPO_POOL, context.day)
    return (
        context.state.inventory.unflagged(line, REPO_POOL)
        + pending
        - released.get(line, 0.0)
        - quantity
    )


def assess_unwind(
    context: StepContext,
    line: str,
    quantity: float,
    *,
    cost: SaleCostInForce,
    haircut: float,
    deficit_haircut: float,
    earlier_net: float = 0.0,
) -> UnwindAssessment:
    """Acceptance test of an unwind of ``quantity`` of ``line`` decided today.

    Args:
        context: The decision context.
        line: Pooled Treasury line.
        quantity: Quantity sold, line units.
        cost: Liquidation cost in force on the execution day (today).
        haircut: Repo haircut of the settlement day's coverage test.
        deficit_haircut: Repo haircut of today's coverage test, at which a pledge elects
            securities against today's deficit.
        earlier_net: Net proceeds of the unwinds accepted earlier at this decision.

    Raises:
        SaleTermsError: If an input is invalid or the context is not the decision.
        RevaluationError: If the note cannot be quoted for the settlement day.
        CollateralError: If the changes at the pool exceed its holdings.
    """
    state = context.state
    config = state.configuration
    settlement = context.day + config.repo.unwind_settlement_lag_days
    quote = quote_sale(state, line, quantity, settlement, cost)
    projection = project_settlement(context, settlement, deficit_haircut=deficit_haircut)
    order = config.repo.unwind_application_order
    earlier = _amount(earlier_net, "earlier net proceeds")
    before = allocate_proceeds(
        earlier,
        order,
        repo_dues=projection.repo_dues,
        standby_dues=projection.standby_dues,
        prepayment_room=projection.prepayment_room,
    )
    after = allocate_proceeds(
        earlier + quote.net,
        order,
        repo_dues=projection.repo_dues,
        standby_dues=projection.standby_dues,
        prepayment_room=projection.prepayment_room,
    )
    allocation = ProceedsAllocation(
        repo_dues=max(after.repo_dues - before.repo_dues, 0.0),
        standby_dues=max(after.standby_dues - before.standby_dues, 0.0),
        prepayment=max(after.prepayment - before.prepayment, 0.0),
        free_cash=max(after.free_cash - before.free_cash, 0.0),
    )
    requirement = max(projection.repo_secured - after.repo_reduction, 0.0)
    haircuts = repo_haircuts(config, haircut)
    marks = state.line_marks()
    lines = held_lines(
        state.inventory.holdings(), state.inventory.flags(), marks, REPO_POOL, haircuts
    )
    notices = context.journal.notices
    changes = dict(context.pending.quantities(REPO_POOL))
    day = context.day
    for released_line, released in released_quantities(notices, REPO_POOL, day).items():
        changes[released_line] = changes.get(released_line, 0.0) - released
    changes[line] = changes.get(line, 0.0) - quantity
    lines = with_changes(lines, changes, marks, haircuts)
    cash = (
        cash_collateral(state.ledger.balances(), REPO_POOL)
        - released_cash(notices, REPO_POOL, day)
        + context.pending.cash(REPO_POOL)
        + projection.deficit_cash
    )
    pool = coverage(
        lines,
        requirement,
        cash=max(cash, 0.0),
        cash_valuation=config.repo.cash_margin.valuation,
    )
    return UnwindAssessment(line, quantity, quote, haircut, projection, allocation, pool)


# Settlement -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UnwindSettlement:
    """Settlement of one unwind at the unwinds position.

    Attributes:
        settlement: The executed sale settled.
        applied: Proceeds applied to lender dues, USD millions.
        prepaid: Overnight principal prepaid, USD millions.
        free_cash: Remainder paid to the fund, USD millions.
        revised: Each lender due reached: its identifier and the amount still due, or None
            when the proceeds settle it in full.
    """

    settlement: SaleSettlement
    applied: float
    prepaid: float
    free_cash: float
    revised: tuple[tuple[str, float | None], ...]


def settle_unwind(context: StepContext, settlement: SaleSettlement) -> UnwindSettlement:
    """Settle an unwind on its settlement day, atomically with delivery from the pool.

    The sale cost is settled against the sale receivable without cash; the net proceeds
    are applied in the configured order (lender dues, overnight prepayment, free cash);
    each due reached is reduced or discharged; the quantity sold leaves the pool. The
    prepayment of an uncommitted tranche is at most its principal less the principal still
    due on it in today's securities window.

    Raises:
        SaleTermsError: If the context is not the unwinds position of the settlement day
            or the sale is not an unwind.
    """
    day = context.day
    if context.position is not EventPosition.UNWINDS:
        raise SaleTermsError("an unwind settles at the unwinds position")
    if not settlement.unwind or settlement.settlement_day != day:
        raise SaleTermsError(f"{settlement.line}: no unwind of this line settles on day {day}")
    state = context.state
    config = state.configuration
    line = settlement.line
    receivable = Account(AccountType.SALE_RECEIVABLE, line)
    position = EventPosition.UNWINDS
    entries: list[Entry] = []
    if settlement.cost > 0.0:
        entries.append(
            Entry(
                day=day,
                position=position,
                category=EntryCategory.NON_CASH_SETTLEMENT,
                debit=Account(AccountType.SALE_COST_PAYABLE, line),
                credit=receivable,
                amount=settlement.cost,
                contract=UNWIND_CONTRACT,
                memo="sale cost settled out of the proceeds",
            )
        )
    left = _amount(settlement.net, "net proceeds")
    applied = prepaid = free = 0.0
    revised: tuple[tuple[str, Obligation | None], ...] = ()
    for step in config.repo.unwind_application_order:
        if step is UnwindApplication.LENDER_DUE_TODAY:
            application = apply_proceeds(
                dues_in_scope(context, day),
                left,
                receivable,
                day,
                position,
                contract=UNWIND_CONTRACT,
            )
            entries.extend(application.entries)
            revised = application.revised
            applied = application.applied
            left = application.remaining
        elif step is UnwindApplication.OVERNIGHT_PREPAYMENT:
            current = {
                o.identifier: o
                for o in context.book.outstanding(day, EventPosition.SECURED_FUNDING_PAYMENTS)
            }
            for identifier, obligation in revised:
                if obligation is None:
                    current.pop(identifier, None)
                else:
                    current[identifier] = obligation
            for tranche in overnight_tranches(config):
                account = _principal(tranche)
                principal = state.ledger.balance(account) - math.fsum(
                    e.amount for e in entries if e.debit == account
                )
                room = max(principal - _legs_debiting(current.values(), account), 0.0)
                paid = min(left, room)
                if paid > 0.0:
                    entries.append(
                        Entry(
                            day=day,
                            position=position,
                            category=EntryCategory.NON_CASH_SETTLEMENT,
                            debit=account,
                            credit=receivable,
                            amount=paid,
                            contract=UNWIND_CONTRACT,
                            memo="overnight principal prepaid from unwind proceeds",
                        )
                    )
                    prepaid += paid
                    left -= paid
        elif left > 0.0:
            entries.append(
                Entry(
                    day=day,
                    position=position,
                    category=EntryCategory.UNWIND_REMAINDER,
                    debit=FREE_CASH,
                    credit=receivable,
                    amount=left,
                    contract=UNWIND_CONTRACT,
                    memo="unwind proceeds beyond the amounts due to the lender",
                )
            )
            free = left
            left = 0.0
    context.post(entries)
    for identifier, obligation in revised:
        if obligation is None:
            context.discharge_obligation(identifier)
        else:
            context.reduce_obligation(obligation)
    state.inventory.deliver(
        day, position, line, settlement.quantity, REPO_POOL, "unwind delivered from the pool"
    )
    return UnwindSettlement(
        settlement=settlement,
        applied=applied,
        prepaid=prepaid,
        free_cash=free,
        revised=tuple(
            (identifier, None if obligation is None else obligation.amount)
            for identifier, obligation in revised
        ),
    )
