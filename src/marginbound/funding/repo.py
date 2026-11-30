"""Secured funding from the repo lender: the overnight and term tranches, the repo pool and
its daily coverage test, cash margin, release and substitution of collateral, and
uncommitted incremental borrowing into the same pool.

Positions of the day (timed event order):

* open: interest accrues on the principal of every tranche and of incremental borrowing at
  the overnight rate of the previous close plus the tranche's spread in force, and on cash
  margin at the overnight rate plus its spread, over the calendar days since the previous
  business day at the configured day count. A term tranche accrues at its contractual
  spread until its first maturity and at the renewal spread once renewed.
* notifications (10:00): the interest earned on cash margin is netted against the
  uncommitted tranches' interest due today, up to that interest; any excess is paid to the
  fund at the start of the securities window ``unnetted_interest_payment_lag_days`` later.
  Then the amounts due at the secured-funding payments are notified: for each uncommitted
  tranche its interest and the ``(1 - rho_t)`` of principal not rolled; for incremental
  borrowing its interest and the ``(1 - kappa_t)`` not rolled; for a term tranche maturing
  today its interest and, unless renewed, its principal (a renewed tranche settles interest
  only and runs ``renewal_term_days`` more at the renewal spread). Last the coverage test,
  on prior-close marks at the haircut of the day, pro forma for those payments and for
  unwinds settling today; a deficit of at least the call threshold is one cash obligation
  due at the cash deadline, paid into cash margin held by the lender.
* decision (10:30): borrowing, repayment of amounts that would otherwise roll, pledges,
  release requests and substitutions, each validated against the contract terms and, with
  the changes accepted before it at the same decision, against the coverage of the pool. A
  pledge made on a day a deficit is called is the election of the coverage-deficit rule:
  the elected value moves from the cash obligation to a securities obligation delivered at
  6d; the remainder stays due in cash at the cash deadline.
* securities window: released cash margin and unnetted cash-margin interest are paid at 6a;
  borrowing settles, voluntary pledges and substitution deliveries are delivered at 6b;
  elected top-ups at 6d.
* securities deadline: released and substituted-out securities leave the pool, free from
  the next business day; once every repo debt is repaid the cash margin is released in
  full, paid at the start of the next securities window.

Validation rules. Every coverage valuation at the decision uses the prior-close marks at the
haircut of the day's test, the amount secured pro forma for the day, the changes recorded so
far at the decision, and the cash part of a deficit called today as forthcoming cash margin.

* borrow: ``amount <= kappa_t x max(cap - repo principal, 0)`` less earlier borrowing at the
  decision; collateral free and eligible; the pool with the collateral covers the secured
  amount with the new borrowing (a pool already short by an uncalled amount must not become
  shorter: the borrowing is fully collateralised by its own collateral).
* repay: an uncommitted tranche or incremental borrowing, at most the principal the lender
  rolls today less earlier repayments of that facility at the decision; a term tranche
  cannot be prepaid. A release with the repayment is at most the excess the repayment
  creates and leaves the pool covered.
* pledge: free eligible Treasuries.
* release: unflagged pooled quantities not already released, cash margin not already
  released; only excess: the pool stays covered after the release.
* substitute: allowed by the terms; delivered lines free and eligible, released lines
  pooled and unflagged; the pool's coverage does not fall below the lesser of zero and its
  coverage before the substitution.

Private state, all plain data and exportable with ``export_state``: borrowing, pledges and
deliveries accepted for the draws, securities and cash released and not yet moved or paid,
unnetted cash-margin interest awaiting payment, and the securities elected against today's
deficit. Every balance, quantity, principal and amount due is read from the ledger, the
inventory and the obligation book. Amounts are USD millions; quantities are line units;
rates and haircuts are decimals.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from marginbound.config.schema import Commitment, FundConfig, InterestTiming, RepoTranche
from marginbound.funding.actions import (
    BORROW,
    INCREMENTAL,
    PLEDGE_REPO,
    RELEASE_REPO,
    REPAY,
    REPO,
    REPO_CASH_MARGIN_CONTRACT,
    SUBSTITUTE,
    Borrow,
    PledgeRepo,
    ReleaseRepo,
    Repay,
    SecurityQuantity,
    Substitute,
    as_action,
    obligation_identifier,
    resource_claim,
)
from marginbound.funding.collateral import (
    CALL_TOLERANCE,
    CollateralRelease,
    close_unit_value,
    elect_securities,
    forthcoming_deficit_cash,
    give_release,
    release_move_day,
    repo_haircuts,
    repo_principal,
)
from marginbound.funding.coverage import (
    COVERAGE_TOLERANCE,
    PoolPosition,
    RepoConfigurationError,
    RepoError,
    check_funding_rates,
    committed_tranches,
    legs_paying,
    lender_window_dues,
    period_interest,
    pool_position,
    pro_forma,
    repo_rate_spreads,
    secured_accounts,
    uncommitted_tranches,
)
from marginbound.funding.incremental import (
    INCREMENTAL_PRINCIPAL,
    borrowing_capacity,
    borrowing_entry,
    incremental_principal,
    repayment_obligation,
    roll_obligation,
)
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import FREE, QUANTITY_TOLERANCE, REPO_POOL
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.institution.postings import (
    accrue_collateral_interest,
    accrue_funding_cost,
    net_collateral_interest,
)
from marginbound.institution.reconciliation import Comparison, ReconciliationItem
from marginbound.market.state import MarketState
from marginbound.simulation.components import (
    ActionHandler,
    Component,
    PendingChange,
    SecuritiesHandler,
    StepContext,
)
from marginbound.simulation.obligations import (
    Obligation,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
    SettlementLeg,
)
from marginbound.simulation.plain import PlainValue, to_plain
from marginbound.simulation.policy import Action, TermValue, Validation

__all__ = [
    "CASH_MARGIN_ACCOUNT",
    "CASH_MARGIN_INTEREST_ACCOUNT",
    "PendingBorrowing",
    "PendingDelivery",
    "RepoComponent",
    "RepoConfigurationError",
    "RepoError",
    "ScheduledCash",
    "ScheduledRelease",
]

CASH_MARGIN_ACCOUNT: Final = Account(AccountType.CASH_MARGIN_REPO_LENDER)
"""Asset account of the cash margin held by the repo lender."""
CASH_MARGIN_INTEREST_ACCOUNT: Final = Account(
    AccountType.COLLATERAL_INTEREST_RECEIVABLE, REPO_CASH_MARGIN_CONTRACT
)
"""Interest earned on cash margin and not yet netted or paid."""
_DEBT_TOLERANCE: Final = 1e-12
"""Repo debt at or below which every repo debt is repaid, USD millions."""
_ELECTED: Final = "elected"
"""Running total of the decision: value elected against today's deficit, USD millions."""
_REPAID: Final = "repaid"
"""Running total of the decision, by facility: principal repaid, USD millions."""


def _principal_account(tranche: str) -> Account:
    return Account(AccountType.REPO_PRINCIPAL, tranche)


def _accrued_account(contract: str) -> Account:
    return Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, contract)


def _elected(remaining: float, value: float) -> float:
    """Value elected against what remains of a deficit: the securities' value, the whole
    remainder when they cover it to the representation guard."""
    if value >= remaining - CALL_TOLERANCE:
        return remaining
    return value


# Private state ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PendingBorrowing:
    """Incremental borrowing accepted at a decision, settling at the draws of that day.

    Attributes:
        day: Day of the decision.
        amount: Principal borrowed, USD millions.
        collateral: Free Treasuries delivered to the pool with it.
    """

    day: int
    amount: float
    collateral: tuple[SecurityQuantity, ...]


@dataclass(frozen=True, slots=True)
class PendingDelivery:
    """Free securities delivered to the repo pool at the draws of a day: a voluntary
    pledge or the delivery side of a substitution.

    Attributes:
        day: Day of delivery.
        securities: Quantities delivered.
        reason: Pledge or substitution.
    """

    day: int
    securities: tuple[SecurityQuantity, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class ScheduledRelease:
    """Pooled securities released and awaiting their move out of the pool.

    Attributes:
        request_day: Day of the request.
        move_day: Day at whose securities deadline the quantity leaves the pool; it is free
            from the next business day.
        line: Security line.
        quantity: Quantity released, line units.
        reason: Release, release with a repayment, or substitution.
    """

    request_day: int
    move_day: int
    line: str
    quantity: float
    reason: str


@dataclass(frozen=True, slots=True)
class ScheduledCash:
    """Cash owed to the fund by the lender, paid at the start of the securities window of a
    day.

    Attributes:
        origin_day: Day of the release or of the interest accrual.
        pay_day: Day of payment.
        amount: Amount, USD millions.
        reason: Cash margin released or cash-margin interest not netted.
    """

    origin_day: int
    pay_day: int
    amount: float
    reason: str


# Handlers --------------------------------------------------------------------------------


class _Handler:
    """Action handler delegating to the component."""

    def __init__(self, component: RepoComponent, kind: str) -> None:
        self._component = component
        self._kind = kind

    def validate(self, action: Action, context: StepContext) -> Validation:
        return self._component.validate(self._kind, action, context)

    def accept(self, action: Action, context: StepContext) -> None:
        self._component.accept(self._kind, action, context)


class _TopUpDelivery:
    """Delivery of the securities elected against a repo-pool deficit, at 6d."""

    def __init__(self, component: RepoComponent) -> None:
        self._component = component

    def deliverable(self, obligation: Obligation, context: StepContext) -> float:
        return self._component.deliverable(obligation, context)

    def deliver(self, obligation: Obligation, context: StepContext) -> None:
        self._component.deliver(obligation, context)


# Component -------------------------------------------------------------------------------


class RepoComponent(Component):
    """The repo tranches, the repo pool, cash margin and incremental borrowing of one path.

    Args:
        conditions: Funding conditions of the path: the lender's rollover, availability,
            renewal and haircut decisions by day.
        name: Component name; the shared name ``repo`` by default.

    Give each path its own component. Put the funding-conditions component before it.

    Raises:
        RepoConfigurationError: If ``conditions`` are not FundingConditions, and at the open
            of day 1 if the conditions were built for another configuration or the terms
            are ones the component cannot honour (coupons not passed through to the fund,
            or advance notice of the overnight rollover).
    """

    def __init__(self, conditions: FundingConditions, *, name: str = REPO) -> None:
        super().__init__(name)
        if not isinstance(conditions, FundingConditions):
            raise RepoConfigurationError("the repo component needs FundingConditions")
        self.conditions = conditions
        self._borrowings: list[PendingBorrowing] = []
        self._deliveries: list[PendingDelivery] = []
        self._releases: list[ScheduledRelease] = []
        self._cash_releases: list[ScheduledCash] = []
        self._interest_payments: list[ScheduledCash] = []
        self._elections: dict[str, tuple[SecurityQuantity, ...]] = {}
        self._sequence = (0, 0)
        self._checked = False

    # Plain state ---------------------------------------------------------------------

    def export_state(self) -> dict[str, PlainValue]:
        """Private state of the component as plain data."""
        return {
            "borrowings": to_plain(self._borrowings),
            "deliveries": to_plain(self._deliveries),
            "releases": to_plain(self._releases),
            "cash_releases": to_plain(self._cash_releases),
            "interest_payments": to_plain(self._interest_payments),
            "elections": to_plain(self._elections),
        }

    # Terms -----------------------------------------------------------------------------

    def _check(self, config: FundConfig) -> None:
        self.conditions.check_configuration(config)
        if not config.repo.coupon_pass_through:
            raise RepoConfigurationError(
                "coupons on pledged securities are paid to the fund by the event engine; "
                "terms that keep them with the lender cannot be honoured"
            )
        if config.repo.rollover_notice_days != 0:
            raise RepoConfigurationError(
                "the overnight rollover fraction is notified on the day it applies; advance "
                "notice cannot be honoured"
            )
        self._checked = True

    def _tranche_spread(self, tranche: RepoTranche, config: FundConfig, day: int) -> float:
        """Spread in force for the accrual at the open of ``day``: the contractual spread
        until the tranche's first maturity, the renewal spread once it has been renewed."""
        if tranche.commitment is Commitment.UNCOMMITTED:
            return tranche.spread
        spread = tranche.spread
        for maturity in self.conditions.maturities:
            if maturity.tranche_id == tranche.tranche_id and maturity.maturity_day < day:
                spread = config.repo.renewal_spread if maturity.renewed else tranche.spread
        return spread

    def _next(self, day: int) -> int:
        last_day, last = self._sequence
        sequence = last + 1 if last_day == day else 1
        self._sequence = (day, sequence)
        return sequence

    def _elected_today(self, context: StepContext) -> float:
        """Value elected so far at the decision against today's deficit."""
        return context.pending.total(self.name, _ELECTED)

    def _repaid_today(self, context: StepContext, facility: str) -> float:
        """Principal of a facility repaid so far at the decision."""
        return context.pending.total(self.name, f"{_REPAID}.{facility}")

    # Views -----------------------------------------------------------------------------

    def _released_securities(self) -> dict[str, float]:
        released: dict[str, list[float]] = {}
        for item in self._releases:
            released.setdefault(item.line, []).append(item.quantity)
        return {line: math.fsum(values) for line, values in released.items()}

    def _released_cash(self) -> float:
        return math.fsum(item.amount for item in self._cash_releases)

    def _scheduled_interest(self) -> float:
        return math.fsum(item.amount for item in self._interest_payments)

    def _deficit_identifier(self, day: int) -> str:
        return obligation_identifier(self.name, ObligationKind.REPO_DEFICIT_CASH, day)

    def _deficit_cash(self, context: StepContext) -> Obligation | None:
        """Today's deficit cash obligation while it is outstanding."""
        identifier = self._deficit_identifier(context.day)
        if identifier not in context.book:
            return None
        if context.book.status(identifier) is not ObligationStatus.OUTSTANDING:
            return None
        return context.book.get(identifier)

    def _deficit_called(self, context: StepContext) -> float:
        identifier = self._deficit_identifier(context.day)
        if identifier not in context.book:
            return 0.0
        return context.book.record(identifier).original_amount

    def _pool(
        self, context: StepContext, requirement: float, forthcoming: float = 0.0
    ) -> PoolPosition:
        state = context.state
        return pool_position(
            state.configuration,
            holdings=state.inventory.holdings(),
            flags=state.inventory.flags(),
            marks=state.line_marks(),
            balances=state.ledger.balances(),
            haircut=self.conditions.repo_haircut_on(context.day),
            requirement=requirement,
            released_securities=self._released_securities(),
            released_cash=self._released_cash(),
            forthcoming_cash=forthcoming,
        )

    def _requirement(self, context: StepContext) -> float:
        state = context.state
        return pro_forma(
            state.ledger.balances(),
            state.configuration,
            context.book,
            context.journal.notices,
            context.day,
        ).requirement

    def _decision_pool(self, context: StepContext) -> PoolPosition:
        """The pool at the decision with the changes recorded so far and the forthcoming
        cash part of today's deficit."""
        deficit = self._deficit_cash(context)
        forthcoming = (
            0.0
            if deficit is None
            else forthcoming_deficit_cash(deficit.amount, self._elected_today(context))
        )
        base = self._pool(context, self._requirement(context), forthcoming)
        pending = context.pending
        return base.changed(
            pending.quantities(REPO_POOL),
            pending.cash(REPO_POOL),
            pending.secured(REPO_POOL),
            context.state.line_marks(),
            context.state.configuration,
        )

    # Hooks -----------------------------------------------------------------------------

    def check_inputs(self, configuration: FundConfig, market_path: Sequence[MarketState]) -> None:
        """Refuse spreads that would make a repo, incremental or cash-margin rate negative at
        an overnight rate of the path.

        Raises:
            NegativeRateError: If a rate would be negative.
        """
        check_funding_rates(
            repo_rate_spreads(configuration),
            (state.overnight_rate for state in market_path[:-1]),
            self.name,
        )

    def open(self, context: StepContext) -> None:
        """Accrue repo, incremental and cash-margin interest since the previous business
        day."""
        state = context.state
        config = state.configuration
        if not self._checked:
            self._check(config)
        day = context.day
        start, end = context.grid.date_of(day - 1), context.date
        rate = context.prior_close.overnight_rate
        balances = state.ledger.balances()
        day_count = config.repo.interest_day_count
        entries: list[Entry] = []
        for tranche in config.repo.tranches:
            principal = balances.get(_principal_account(tranche.tranche_id), 0.0)
            spread = self._tranche_spread(tranche, config, day)
            amount = period_interest(principal, rate + spread, start, end, day_count)
            entries.extend(
                accrue_funding_cost(
                    day, context.position, tranche.tranche_id, amount, memo="repo interest accrued"
                )
            )
        principal = incremental_principal(balances)
        amount = period_interest(principal, rate + config.uncommitted.spread, start, end, day_count)
        entries.extend(
            accrue_funding_cost(
                day, context.position, INCREMENTAL, amount, memo="incremental interest accrued"
            )
        )
        margin = config.repo.cash_margin
        held = balances.get(CASH_MARGIN_ACCOUNT, 0.0)
        earned = period_interest(
            held, rate + margin.interest_spread, start, end, margin.interest_day_count
        )
        entries.extend(
            accrue_collateral_interest(
                day,
                context.position,
                REPO_CASH_MARGIN_CONTRACT,
                earned,
                memo="interest earned on repo cash margin",
            )
        )
        context.post(entries)

    def notifications(self, context: StepContext) -> None:
        """Net cash-margin interest, notify the secured-funding payments of the day and run
        the coverage test."""
        state = context.state
        config = state.configuration
        day = context.day
        self._net_cash_margin_interest(context)
        balances = state.ledger.balances()
        rollover = self.conditions.overnight_rollover_on(day)
        for tranche in uncommitted_tranches(config):
            legs = self._legs(
                EntryCategory.REPO_INTEREST_PAID,
                _accrued_account(tranche),
                balances.get(_accrued_account(tranche), 0.0),
                EntryCategory.REPO_PRINCIPAL_REPAID,
                _principal_account(tranche),
                (1.0 - rollover) * balances.get(_principal_account(tranche), 0.0),
            )
            self._notify(context, ObligationKind.OVERNIGHT_REPO, tranche, legs, (tranche,))
        incremental = roll_obligation(
            day,
            config,
            balances,
            self.conditions.uncommitted_availability_on(day),
            component=self.name,
        )
        if incremental is not None:
            context.add_obligation(incremental)
        daily_term_interest = config.repo.term_interest_payment is InterestTiming.DAILY_WITH_ROLL
        for tranche in committed_tranches(config):
            maturity = self.conditions.maturity(tranche, day)
            if maturity is None and not daily_term_interest:
                continue
            principal = 0.0
            if maturity is not None and not maturity.renewed:
                principal = balances.get(_principal_account(tranche), 0.0)
            legs = self._legs(
                EntryCategory.REPO_INTEREST_PAID,
                _accrued_account(tranche),
                balances.get(_accrued_account(tranche), 0.0),
                EntryCategory.REPO_PRINCIPAL_REPAID,
                _principal_account(tranche),
                principal,
            )
            self._notify(context, ObligationKind.TERM_REPO, tranche, legs, (tranche,))
        self._coverage_test(context)

    def _legs(
        self,
        interest_category: EntryCategory,
        interest_account: Account,
        interest: float,
        principal_category: EntryCategory,
        principal_account: Account,
        principal: float,
    ) -> tuple[SettlementLeg, ...]:
        """Interest leg first, then principal; legs of zero are left out."""
        legs: list[SettlementLeg] = []
        if interest > 0.0:
            legs.append(SettlementLeg(interest_category, interest_account, interest))
        if principal > 0.0:
            legs.append(SettlementLeg(principal_category, principal_account, principal))
        return tuple(legs)

    def _notify(
        self,
        context: StepContext,
        kind: ObligationKind,
        contract: str,
        legs: tuple[SettlementLeg, ...],
        parts: tuple[str, ...],
    ) -> Obligation | None:
        if not legs:
            return None
        obligation = Obligation(
            identifier=obligation_identifier(self.name, kind, context.day, *parts),
            day=context.day,
            kind=kind,
            counterparty=context.state.configuration.repo.lender_id,
            amount=math.fsum(leg.amount for leg in legs),
            form=ObligationForm.CASH,
            contract=contract,
            settlement=legs,
        )
        context.add_obligation(obligation)
        return obligation

    def _net_cash_margin_interest(self, context: StepContext) -> None:
        """Net the interest earned on cash margin against the uncommitted tranches' interest
        due today; schedule the excess for the securities window of a later day."""
        state = context.state
        config = state.configuration
        balances = state.ledger.balances()
        available = max(
            balances.get(CASH_MARGIN_INTEREST_ACCOUNT, 0.0) - self._scheduled_interest(), 0.0
        )
        if available <= 0.0:
            return
        entries: list[Entry] = []
        for tranche in uncommitted_tranches(config):
            due = balances.get(_accrued_account(tranche), 0.0)
            netted = min(available, due)
            if netted > 0.0:
                entries.extend(
                    net_collateral_interest(
                        context.day,
                        context.position,
                        REPO_CASH_MARGIN_CONTRACT,
                        tranche,
                        netted,
                    )
                )
                available -= netted
        context.post(entries)
        if available > 0.0:
            lag = config.repo.cash_margin.unnetted_interest_payment_lag_days
            if lag is None:
                raise RepoError("unnetted cash-margin interest has no payment lag")
            self._interest_payments.append(
                ScheduledCash(context.day, context.day + lag, available, "cash margin interest")
            )

    def _coverage_test(self, context: StepContext) -> None:
        config = context.state.configuration
        pool = self._pool(context, self._requirement(context))
        cover = pool.coverage
        deficit = cover.called_deficit(config.repo.call_threshold)
        context.record(
            self.name,
            "coverage_test",
            {
                "haircut": pool.haircut,
                "requirement": cover.requirement,
                "collateral": cover.collateral,
                "deficit": cover.deficit,
                "called": deficit > 0.0,
            },
        )
        if deficit <= 0.0:
            return
        context.add_obligation(
            Obligation(
                identifier=self._deficit_identifier(context.day),
                day=context.day,
                kind=ObligationKind.REPO_DEFICIT_CASH,
                counterparty=config.repo.lender_id,
                amount=deficit,
                form=ObligationForm.CASH,
                contract=REPO_CASH_MARGIN_CONTRACT,
                settlement=(
                    SettlementLeg(
                        EntryCategory.CASH_MARGIN_DELIVERED, CASH_MARGIN_ACCOUNT, deficit
                    ),
                ),
            )
        )

    def securities_inflows(self, context: StepContext) -> None:
        """Pay released cash margin and unnetted cash-margin interest due today."""
        day = context.day
        entries: list[Entry] = []
        for item in self._cash_releases:
            if item.pay_day == day:
                entries.append(
                    Entry(
                        day=day,
                        position=context.position,
                        category=EntryCategory.CASH_MARGIN_RETURNED,
                        debit=FREE_CASH,
                        credit=CASH_MARGIN_ACCOUNT,
                        amount=item.amount,
                        contract=REPO_CASH_MARGIN_CONTRACT,
                        memo=item.reason,
                    )
                )
        for item in self._interest_payments:
            if item.pay_day == day:
                entries.append(
                    Entry(
                        day=day,
                        position=context.position,
                        category=EntryCategory.COLLATERAL_INTEREST_RECEIVED,
                        debit=FREE_CASH,
                        credit=CASH_MARGIN_INTEREST_ACCOUNT,
                        amount=item.amount,
                        contract=REPO_CASH_MARGIN_CONTRACT,
                        memo=item.reason,
                    )
                )
        context.post(entries)
        self._cash_releases = [item for item in self._cash_releases if item.pay_day != day]
        self._interest_payments = [item for item in self._interest_payments if item.pay_day != day]

    def draws(self, context: StepContext) -> None:
        """Settle today's borrowing and deliver voluntary pledges and substitutions."""
        day = context.day
        inventory = context.state.inventory
        for borrowing in self._borrowings:
            if borrowing.day != day:
                continue
            context.post((borrowing_entry(day, borrowing.amount),))
            for item in borrowing.collateral:
                inventory.move(
                    day, context.position, item.line, item.quantity, FREE, REPO_POOL, "borrowing"
                )
        for delivery in self._deliveries:
            if delivery.day != day:
                continue
            for item in delivery.securities:
                inventory.move(
                    day,
                    context.position,
                    item.line,
                    item.quantity,
                    FREE,
                    REPO_POOL,
                    delivery.reason,
                )
        self._borrowings = [item for item in self._borrowings if item.day != day]
        self._deliveries = [item for item in self._deliveries if item.day != day]

    def securities_deadline(self, context: StepContext) -> None:
        """Move released securities out of the pool; release the cash margin in full once
        every repo debt is repaid."""
        day = context.day
        state = context.state
        for item in self._releases:
            if item.move_day == day:
                state.inventory.move(
                    day, context.position, item.line, item.quantity, REPO_POOL, FREE, item.reason
                )
        self._releases = [item for item in self._releases if item.move_day != day]
        self._elections = {}
        config = state.configuration
        balances = state.ledger.balances()
        debt = math.fsum(
            balance for account, balance in balances.items() if account in secured_accounts(config)
        )
        held = balances.get(CASH_MARGIN_ACCOUNT, 0.0) - self._released_cash()
        if debt <= _DEBT_TOLERANCE and held > COVERAGE_TOLERANCE:
            pay_day = day + config.repo.cash_margin.release_payment_lag_days
            self._cash_releases.append(
                ScheduledCash(day, pay_day, held, "cash margin released on full repayment")
            )
            give_release(context, self.name, CollateralRelease(REPO_POOL, None, held, pay_day))

    def reconciliation(self, context: StepContext) -> Sequence[ReconciliationItem]:
        """The lender cap and the consistency of the releases and payments scheduled."""
        state = context.state
        config = state.configuration
        balances = state.ledger.balances()
        items = [
            ReconciliationItem(
                f"{self.name}.lender_cap",
                config.uncommitted_cap - repo_principal(balances, config),
                0.0,
                COVERAGE_TOLERANCE,
                Comparison.AT_LEAST,
            ),
            ReconciliationItem(
                f"{self.name}.released_cash",
                balances.get(CASH_MARGIN_ACCOUNT, 0.0) - self._released_cash(),
                0.0,
                COVERAGE_TOLERANCE,
                Comparison.AT_LEAST,
            ),
            ReconciliationItem(
                f"{self.name}.scheduled_interest",
                balances.get(CASH_MARGIN_INTEREST_ACCOUNT, 0.0) - self._scheduled_interest(),
                0.0,
                COVERAGE_TOLERANCE,
                Comparison.AT_LEAST,
            ),
        ]
        for line, quantity in sorted(self._released_securities().items()):
            items.append(
                ReconciliationItem(
                    f"{self.name}.released_securities.{line}",
                    state.inventory.unflagged(line, REPO_POOL) - quantity,
                    0.0,
                    QUANTITY_TOLERANCE,
                    Comparison.AT_LEAST,
                )
            )
        return items

    def terms_in_force(self, context: StepContext) -> Mapping[str, TermValue]:
        """Repo terms at the decision: the pool's coverage, the amounts due and the
        uncommitted capacity."""
        state = context.state
        config = state.configuration
        balances = state.ledger.balances()
        day = context.day
        pool = self._decision_pool(context)
        cover = pool.coverage
        dues = lender_window_dues(context.book, day, config.repo.lender_id)
        uncommitted = frozenset(_principal_account(t) for t in uncommitted_tranches(config))
        availability = self.conditions.uncommitted_availability_on(day)
        deficit = self._deficit_cash(context)
        return {
            "haircut": pool.haircut,
            "secured_amount": math.fsum(
                balance
                for account, balance in balances.items()
                if account in secured_accounts(config)
            ),
            "secured_amount_pro_forma": pool.requirement,
            "collateral_value": pool.collateral_value,
            "cash_margin": pool.cash,
            "deficit_called": self._deficit_called(context),
            "deficit_cash_outstanding": 0.0 if deficit is None else deficit.amount,
            "excess": cover.excess,
            "releasable_cash": cover.releasable_cash(pool.cash, pool.cash_valuation),
            "repo_principal": repo_principal(balances, config),
            "incremental_principal": incremental_principal(balances),
            "overnight_principal_due": legs_paying(dues, uncommitted),
            "incremental_principal_due": legs_paying(dues, frozenset({INCREMENTAL_PRINCIPAL})),
            "uncommitted_capacity": borrowing_capacity(availability, balances, config),
            "cap": config.uncommitted_cap,
        }

    def action_handlers(self) -> Mapping[str, ActionHandler]:
        """Borrowing, repayment, pledges, releases and substitution of repo collateral."""
        return {
            kind: _Handler(self, kind)
            for kind in (BORROW, REPAY, PLEDGE_REPO, RELEASE_REPO, SUBSTITUTE)
        }

    def securities_handlers(self) -> Mapping[ObligationKind, SecuritiesHandler]:
        """Delivery of the securities elected against a repo-pool deficit."""
        return {ObligationKind.REPO_POOL_TOP_UP: _TopUpDelivery(self)}

    # Validation ------------------------------------------------------------------------

    def validate(self, kind: str, action: Action, context: StepContext) -> Validation:
        """Validate an action of one of the component's kinds against the repo terms."""
        if context.position is not EventPosition.DECISION:
            raise RepoError("repo actions are validated at the decision position")
        reason: str | None
        if kind == BORROW:
            reason = self._validate_borrow(as_action(action, Borrow), context)
        elif kind == REPAY:
            reason = self._validate_repay(as_action(action, Repay), context)
        elif kind == PLEDGE_REPO:
            reason = self._validate_pledge(as_action(action, PledgeRepo), context)
        elif kind == RELEASE_REPO:
            reason = self._validate_release(as_action(action, ReleaseRepo), context)
        elif kind == SUBSTITUTE:
            reason = self._validate_substitute(as_action(action, Substitute), context)
        else:
            raise RepoError(f"the repo component does not execute {kind} actions")
        if reason is not None:
            return Validation.reject(reason)
        return Validation.accept(resource_claim(action))

    def _eligible_free(
        self, context: StepContext, securities: Sequence[SecurityQuantity]
    ) -> str | None:
        config = context.state.configuration
        eligible = repo_haircuts(config, self.conditions.repo_haircut_on(context.day))
        for item in securities:
            if item.line not in eligible:
                return f"{item.line} is not eligible repo collateral"
            free = context.state.inventory.free(item.line)
            if item.quantity > free + QUANTITY_TOLERANCE:
                return f"{item.quantity!r} of {item.line} exceeds the {free!r} free"
        return None

    def _removable(
        self, context: StepContext, securities: Sequence[SecurityQuantity]
    ) -> str | None:
        released = self._released_securities()
        pending = context.pending.at(REPO_POOL)
        for item in securities:
            leaving = math.fsum(
                -change.quantity
                for change in pending
                if change.line == item.line and change.quantity < 0.0
            )
            available = (
                context.state.inventory.unflagged(item.line, REPO_POOL)
                - released.get(item.line, 0.0)
                - leaving
            )
            if item.quantity > available + QUANTITY_TOLERANCE:
                return (
                    f"{item.quantity!r} of {item.line} exceeds the {max(available, 0.0)!r} "
                    "pooled, unflagged and not released"
                )
        return None

    def _cash_removable(self, context: StepContext, cash: float) -> str | None:
        if cash <= 0.0:
            return None
        leaving = math.fsum(
            -change.quantity
            for change in context.pending.at(REPO_POOL)
            if change.line is None and change.quantity < 0.0
        )
        held = context.state.ledger.balance(CASH_MARGIN_ACCOUNT)
        available = held - self._released_cash() - leaving
        if cash > available + COVERAGE_TOLERANCE:
            return f"cash margin of {cash!r} exceeds the {max(available, 0.0)!r} held"
        return None

    @staticmethod
    def _changes(
        add: Sequence[SecurityQuantity] = (), remove: Sequence[SecurityQuantity] = ()
    ) -> dict[str, float]:
        changes: dict[str, float] = {}
        for item in add:
            changes[item.line] = changes.get(item.line, 0.0) + item.quantity
        for item in remove:
            changes[item.line] = changes.get(item.line, 0.0) - item.quantity
        return changes

    def _record(
        self,
        context: StepContext,
        kind: str,
        add: Sequence[SecurityQuantity] = (),
        remove: Sequence[SecurityQuantity] = (),
        cash: float = 0.0,
        secured: float = 0.0,
        contract: str | None = None,
    ) -> None:
        for item in add:
            context.pending.record(PendingChange(kind, REPO_POOL, item.line, item.quantity))
        for item in remove:
            context.pending.record(PendingChange(kind, REPO_POOL, item.line, -item.quantity))
        if cash != 0.0 or secured != 0.0:
            context.pending.record(PendingChange(kind, REPO_POOL, None, cash, secured, contract))

    def _after(
        self,
        context: StepContext,
        pool: PoolPosition,
        add: Sequence[SecurityQuantity] = (),
        remove: Sequence[SecurityQuantity] = (),
        cash: float = 0.0,
        secured: float = 0.0,
    ) -> PoolPosition:
        return pool.changed(
            self._changes(add, remove),
            cash,
            secured,
            context.state.line_marks(),
            context.state.configuration,
        )

    def _validate_borrow(self, action: Borrow, context: StepContext) -> str | None:
        state = context.state
        config = state.configuration
        availability = self.conditions.uncommitted_availability_on(context.day)
        borrowed = math.fsum(
            change.secured for change in context.pending.at(REPO_POOL) if change.kind == BORROW
        )
        capacity = borrowing_capacity(availability, state.ledger.balances(), config, borrowed)
        if action.amount > capacity + COVERAGE_TOLERANCE:
            return (
                f"borrowing of {action.amount!r} exceeds the uncommitted capacity {capacity!r} "
                f"(availability {availability!r}, cap {config.uncommitted_cap!r})"
            )
        reason = self._eligible_free(context, action.collateral)
        if reason is not None:
            return reason
        before = self._decision_pool(context)
        after = self._after(context, before, add=action.collateral, secured=action.amount)
        floor = min(before.coverage.surplus, 0.0)
        if after.coverage.surplus < floor - COVERAGE_TOLERANCE:
            return (
                f"the pool would be short by {max(-after.coverage.surplus, 0.0)!r} with the "
                "borrowing: its collateral does not cover it"
            )
        self._record(context, BORROW, add=action.collateral, secured=action.amount)
        return None

    def _validate_repay(self, action: Repay, context: StepContext) -> str | None:
        state = context.state
        config = state.configuration
        day = context.day
        balances = state.ledger.balances()
        if action.facility in uncommitted_tranches(config):
            rolled = self.conditions.overnight_rollover_on(day) * balances.get(
                _principal_account(action.facility), 0.0
            )
        elif action.facility == INCREMENTAL:
            rolled = self.conditions.uncommitted_availability_on(day) * incremental_principal(
                balances
            )
        elif action.facility in committed_tranches(config):
            return f"term tranche {action.facility} cannot be prepaid"
        else:
            return f"no repo facility {action.facility!r}"
        room = rolled - self._repaid_today(context, action.facility)
        if action.amount > room + COVERAGE_TOLERANCE:
            return (
                f"repayment of {action.amount!r} exceeds the {max(room, 0.0)!r} of "
                f"{action.facility} the lender rolls today"
            )
        releases = bool(action.release) or action.release_cash > 0.0
        if releases:
            if not config.repo.release_on_repayment:
                return "the terms allow no release with a repayment"
            reason = self._removable(context, action.release) or self._cash_removable(
                context, action.release_cash
            )
            if reason is not None:
                return reason
            before = self._decision_pool(context)
            released = (
                before.value_of(
                    ((item.line, item.quantity) for item in action.release), state.line_marks()
                )
                + action.release_cash * before.cash_valuation
            )
            if released > action.amount + COVERAGE_TOLERANCE:
                return (
                    f"the release of {released!r} exceeds the excess of {action.amount!r} "
                    "the repayment creates"
                )
            after = self._after(
                context,
                before,
                remove=action.release,
                cash=-action.release_cash,
                secured=-action.amount,
            )
            if after.coverage.surplus < -COVERAGE_TOLERANCE:
                return f"the pool would be short by {-after.coverage.surplus!r} after the release"
        self._record(
            context,
            REPAY,
            remove=action.release,
            cash=-action.release_cash,
            secured=-action.amount,
            contract=action.facility,
        )
        context.pending.add(self.name, f"{_REPAID}.{action.facility}", action.amount)
        return None

    def _validate_pledge(self, action: PledgeRepo, context: StepContext) -> str | None:
        reason = self._eligible_free(context, action.securities)
        if reason is not None:
            return reason
        deficit = self._deficit_cash(context)
        if deficit is not None:
            remaining = forthcoming_deficit_cash(deficit.amount, self._elected_today(context))
            elected = _elected(remaining, self._election_value(context, action.securities))
            context.pending.add(self.name, _ELECTED, elected)
        self._record(context, PLEDGE_REPO, add=action.securities)
        return None

    def _election_value(
        self, context: StepContext, securities: Sequence[SecurityQuantity]
    ) -> float:
        haircut = self.conditions.repo_haircut_on(context.day)
        state = context.state
        return math.fsum(
            item.quantity * close_unit_value(state.line_mark(item.line)) * (1.0 - haircut)
            for item in securities
        )

    def _validate_release(self, action: ReleaseRepo, context: StepContext) -> str | None:
        reason = self._removable(context, action.securities) or self._cash_removable(
            context, action.cash
        )
        if reason is not None:
            return reason
        before = self._decision_pool(context)
        after = self._after(context, before, remove=action.securities, cash=-action.cash)
        if after.coverage.surplus < -COVERAGE_TOLERANCE:
            return (
                f"the release exceeds the excess {before.coverage.excess!r}: the pool would be "
                f"short by {-after.coverage.surplus!r}"
            )
        self._record(context, RELEASE_REPO, remove=action.securities, cash=-action.cash)
        return None

    def _validate_substitute(self, action: Substitute, context: StepContext) -> str | None:
        if not context.state.configuration.repo.substitution_allowed:
            return "the terms allow no substitution of repo collateral"
        delivered = {item.line for item in action.deliver}
        if delivered & {item.line for item in action.release}:
            return "a substitution delivers and releases different lines"
        reason = self._eligible_free(context, action.deliver) or self._removable(
            context, action.release
        )
        if reason is not None:
            return reason
        before = self._decision_pool(context)
        after = self._after(context, before, add=action.deliver, remove=action.release)
        floor = min(before.coverage.surplus, 0.0)
        if after.coverage.surplus < floor - COVERAGE_TOLERANCE:
            return (
                f"the substitution lowers the pool's coverage to {after.coverage.surplus!r}; "
                "the collateral delivered does not replace the collateral released"
            )
        self._record(context, SUBSTITUTE, add=action.deliver, remove=action.release)
        return None

    # Execution -------------------------------------------------------------------------

    def accept(self, kind: str, action: Action, context: StepContext) -> None:
        """Execute an accepted action, or record it for the positions that settle it."""
        day = context.day
        config = context.state.configuration
        if kind == BORROW:
            borrow = as_action(action, Borrow)
            self._borrowings.append(PendingBorrowing(day, borrow.amount, borrow.collateral))
        elif kind == REPAY:
            self._accept_repay(as_action(action, Repay), context)
        elif kind == PLEDGE_REPO:
            self._accept_pledge(as_action(action, PledgeRepo), context)
        elif kind == RELEASE_REPO:
            release = as_action(action, ReleaseRepo)
            self._schedule_release(
                context, release.securities, release.cash, config.repo.release_lag_days, "release"
            )
        elif kind == SUBSTITUTE:
            substitution = as_action(action, Substitute)
            self._deliveries.append(PendingDelivery(day, substitution.deliver, "substitution"))
            self._schedule_release(
                context,
                substitution.release,
                0.0,
                config.repo.substitution_release_lag_days,
                "substitution",
            )
        else:
            raise RepoError(f"the repo component does not execute {kind} actions")

    def _schedule_release(
        self,
        context: StepContext,
        securities: Sequence[SecurityQuantity],
        cash: float,
        lag_days: int,
        reason: str,
    ) -> None:
        """Release securities at the securities deadline of the day before they are free
        (at the request when they are free at once), and cash at the start of the
        securities window of its payment day; give the notice of each release still to
        complete."""
        day = context.day
        move_day = release_move_day(day, lag_days)
        for item in securities:
            if move_day is None:
                context.state.inventory.move(
                    day, context.position, item.line, item.quantity, REPO_POOL, FREE, reason
                )
                continue
            self._releases.append(ScheduledRelease(day, move_day, item.line, item.quantity, reason))
            give_release(
                context, self.name, CollateralRelease(REPO_POOL, item.line, item.quantity, move_day)
            )
        if cash > 0.0:
            lag = context.state.configuration.repo.cash_margin.release_payment_lag_days
            self._cash_releases.append(
                ScheduledCash(day, day + lag, cash, f"cash margin released ({reason})")
            )
            give_release(context, self.name, CollateralRelease(REPO_POOL, None, cash, day + lag))

    def _accept_repay(self, action: Repay, context: StepContext) -> None:
        day = context.day
        config = context.state.configuration
        sequence = self._next(day)
        if action.facility == INCREMENTAL:
            context.add_obligation(
                repayment_obligation(day, config, action.amount, sequence, component=self.name)
            )
        else:
            context.add_obligation(
                Obligation(
                    identifier=obligation_identifier(
                        self.name,
                        ObligationKind.OVERNIGHT_REPO,
                        day,
                        action.facility,
                        "repay",
                        str(sequence),
                    ),
                    day=day,
                    kind=ObligationKind.OVERNIGHT_REPO,
                    counterparty=config.repo.lender_id,
                    amount=action.amount,
                    form=ObligationForm.CASH,
                    contract=action.facility,
                    settlement=(
                        SettlementLeg(
                            EntryCategory.REPO_PRINCIPAL_REPAID,
                            _principal_account(action.facility),
                            action.amount,
                        ),
                    ),
                )
            )
        self._schedule_release(
            context,
            action.release,
            action.release_cash,
            config.repo.release_lag_days,
            "release with a repayment",
        )

    def _accept_pledge(self, action: PledgeRepo, context: StepContext) -> None:
        deficit = self._deficit_cash(context)
        if deficit is not None:
            value = _elected(deficit.amount, self._election_value(context, action.securities))
            if value > 0.0:
                identifier = obligation_identifier(
                    self.name,
                    ObligationKind.REPO_POOL_TOP_UP,
                    context.day,
                    str(self._next(context.day)),
                )
                self._elections[identifier] = action.securities
                elect_securities(context, deficit.identifier, value, identifier)
                return
        self._deliveries.append(PendingDelivery(context.day, action.securities, "pledge"))

    # Securities delivery ---------------------------------------------------------------

    def deliverable(self, obligation: Obligation, context: StepContext) -> float:
        """Value of the elected securities still free, at the prior-close marks and the
        haircut of the day's test."""
        securities = self._elections.get(obligation.identifier)
        if securities is None:
            raise RepoError(f"no securities were elected against {obligation.identifier}")
        inventory = context.state.inventory
        available = [
            (item.line, min(item.quantity, inventory.free(item.line))) for item in securities
        ]
        return self._election_value(
            context,
            [SecurityQuantity(line, quantity) for line, quantity in available if quantity > 0.0],
        )

    def deliver(self, obligation: Obligation, context: StepContext) -> None:
        """Move the elected securities from free inventory to the pool."""
        securities = self._elections.get(obligation.identifier)
        if securities is None:
            raise RepoError(f"no securities were elected against {obligation.identifier}")
        inventory = context.state.inventory
        for item in securities:
            quantity = min(item.quantity, inventory.free(item.line))
            if quantity > 0.0:
                inventory.move(
                    context.day,
                    context.position,
                    item.line,
                    quantity,
                    FREE,
                    REPO_POOL,
                    "coverage deficit met in securities",
                )
