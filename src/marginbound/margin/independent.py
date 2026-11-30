"""Independent amount posted by the fund to each dealer, and the NAV-decline termination.

Requirement. For each dealer, the schedule on inception notional (15% of the equity
forward, 1% / 2% / 4% of swap notional by the duration bucket fixed at the as-of date)
times the multiplier applying that day: the contractual one, or the funding scenario's
once its notified change is effective.

Collateral. Eligible Treasuries at the valuation percentage of their residual maturity at
the as-of date (99.5% / 98% / 96% for [0, 1), [1, 5), [5, 10] years), cash at its valuation
(100%); equity is ineligible. The collateral sits at the dealer's custodian, segregated in
the reference.

Coverage test. At the notifications of each day on the marks of the previous close: a
deficit of at least the call threshold (0.10) is one cash obligation due at the cash
deadline. A pledge to the dealer accepted at the decision of that day is the election of
the coverage-deficit rule: the elected value moves to a securities obligation delivered at
the independent-amount deliveries (6e, dealer order) and judged there; the remainder stays
due in cash. A pledge on a day without a called deficit is delivered with the draws (6b).
Excess is released on a request at the decision: securities leave the custodian at the
securities deadline and are free from the next business day; released cash is paid at the
start of the next business day's securities window and stops counting from the request.
Cash posted as independent amount earns the overnight rate plus the cash-collateral spread,
paid with collateral interest on the agreement's payment date.

NAV-decline termination (see ``marginbound.margin.termination``). The test runs at the
default-and-termination position. From the open of the termination day the dealer's
independent amount is neither tested nor released on request; the close-out amount is
fixed at the cash deadline of the valuation day, after every payment of that deadline, on
the value of the valuation close; the payment of the settlement day is an obligation of the
fund or a receipt; the independent amount and its interest are returned after the payment,
free from the release day. If the dealer defaults after the amount is fixed and before the
settlement, a dealer in default pays nothing (its amount becomes a claim on its estate,
posted by the dealer-default component), the fund still pays an amount it owes, and the
independent amount is released under the dealer-default rule below. Received margin held
restricted is applied to an amount the fund pays, and the rest becomes free cash, at the
settlement.

Dealer default. From the open of the default day ``tau`` (the dealer-default notice) the
dealer's independent amount is neither tested nor pledged nor released on request, its cash
earns no further interest, and releases requested before ``tau`` and not yet completed are
void: everything stays at the custodian. Segregated independent amount is released on
``max(tau + 5, t_x + 1)``, whatever the sign of the settlement amount, once nothing the
fund owes on the close-out is unpaid: the securities leave the custodian and its cash and
accrued interest are paid at the cash deadline of that day, after every payment, so they are
free from the next business day. If the fund has not paid, everything stays at the
custodian; it never offsets the estate's debt to the fund. Independent amount held by the
dealer joins the claim on the estate at ``tau`` (posted by the dealer-default component);
its accrued interest is then part of that claim.

Amounts are USD millions.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from marginbound.config.schedule import independent_amount_requirements
from marginbound.config.schema import Custody, DerivativesAgreement, FundConfig
from marginbound.counterparty.types import CloseOutDates
from marginbound.funding.actions import (
    INDEPENDENT_AMOUNT,
    PLEDGE_INDEPENDENT_AMOUNT,
    RELEASE_INDEPENDENT_AMOUNT,
    PledgeIndependentAmount,
    ReleaseIndependentAmount,
    SecurityQuantity,
    independent_amount_contract,
    obligation_identifier,
    resource_claim,
)
from marginbound.funding.collateral import (
    CALL_TOLERANCE,
    CollateralRelease,
    Coverage,
    close_unit_value,
    coverage,
    elect_securities,
    give_release,
    held_lines,
    independent_amount_haircuts,
    release_move_day,
    with_changes,
)
from marginbound.funding.regimes import FundingConditions, FundingConditionsError
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import FREE, QUANTITY_TOLERANCE, Location, custodian
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.reconciliation import ReconciliationItem
from marginbound.margin.termination import (
    CLOSE_OUT_AMOUNT,
    TERMINATION,
    TerminationSchedule,
    close_out_account,
    closed_dealers,
    dealer_defaults,
    nav_decline_triggered,
    suspends_payments,
    terminate_netting_set,
)
from marginbound.margin.variation import CollateralInterest, month_key, payment_through
from marginbound.simulation.components import (
    ActionHandler,
    Component,
    PendingChange,
    SecuritiesHandler,
    StepContext,
)
from marginbound.simulation.errors import ComputationalError
from marginbound.simulation.obligations import (
    Obligation,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
    SettlementLeg,
)
from marginbound.simulation.plain import PlainValue
from marginbound.simulation.policy import Action, TermValue, Validation

_IA_KINDS = (
    ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH,
    ObligationKind.INDEPENDENT_AMOUNT_DELIVERY,
)


def requirement_on(
    config: FundConfig, dealer: str, day: int, conditions: FundingConditions | None
) -> float:
    """Independent amount required of the fund by a dealer on a day, USD millions.

    Raises:
        ComputationalError: If the dealer has no agreement.
    """
    return _requirement(config, dealer, _multiplier(config, dealer, day, conditions))


def _multiplier(
    config: FundConfig, dealer: str, day: int, conditions: FundingConditions | None
) -> float:
    if conditions is None:
        return config.agreement(dealer).independent_amount.multiplier
    return conditions.ia_multiplier_on(dealer, day)


def _requirement(config: FundConfig, dealer: str, multiplier: float) -> float:
    for item in independent_amount_requirements(config, multiplier):
        if item.dealer_id == dealer:
            return item.requirement
    raise ComputationalError(f"no independent-amount requirement for {dealer!r}")


@dataclass(frozen=True, slots=True)
class _Election:
    dealer: str
    securities: tuple[SecurityQuantity, ...]


@dataclass(frozen=True, slots=True)
class _CashRelease:
    dealer: str
    amount: float
    payment_day: int


@dataclass(frozen=True, slots=True)
class _SecuritiesRelease:
    dealer: str
    securities: tuple[SecurityQuantity, ...]
    move_day: int


@dataclass(slots=True)
class _CloseOut:
    """A NAV-decline termination in progress."""

    schedule: TerminationSchedule
    amount: float | None = None
    """Fixed ``N_k``, positive when owed to the fund; None before the valuation."""
    obligation: str | None = None
    """The fund's payment obligation, when it pays free cash."""
    received: bool = False
    """True once an amount owed to the fund has been received."""
    settled: bool = False
    released_day: int | None = None
    """Day the independent amount was released."""

    def as_record(self) -> dict[str, PlainValue]:
        return {
            "schedule": self.schedule.as_record(),
            "amount": self.amount,
            "obligation": self.obligation,
            "received": self.received,
            "settled": self.settled,
            "released_day": self.released_day,
        }


@dataclass(slots=True)
class _DefaultHold:
    """Independent amount of a dealer in default, held until its release."""

    dates: CloseOutDates
    segregated: bool
    released_day: int | None = None

    def as_record(self) -> dict[str, PlainValue]:
        return {
            "dates": dict(self.dates.as_record()),
            "segregated": self.segregated,
            "released_day": self.released_day,
        }


@dataclass(slots=True)
class _Day:
    """Requests of the current day, executed at the later positions of the day."""

    day: int = 0
    deficits: dict[str, str] = field(default_factory=dict)
    deliveries: list[tuple[str, tuple[SecurityQuantity, ...]]] = field(default_factory=list)
    elections: int = 0


class IndependentAmountComponent(Component):
    """Independent amount of every derivatives agreement, with its NAV-decline termination.

    Args:
        conditions: Funding conditions giving the multiplier of each day; None keeps every
            dealer at its contractual multiplier.

    Private state: securities elected against today's deficits, voluntary pledges and
    releases awaiting their positions, cash releases awaiting payment, the split of
    accrued cash-collateral interest by month, and terminations in progress;
    ``export_state`` gives it as plain data.

    Terms in force, by dealer: ``requirement``, ``collateral``, ``deficit``,
    ``deficit_called``, ``excess``, ``cash``, ``multiplier``, ``terminated`` and
    ``close_out_amount``; and ``custody``.

    Raises:
        FundingConditionsError: At the first notifications if the conditions were built
            for another configuration.
    """

    def __init__(
        self, conditions: FundingConditions | None = None, *, name: str = INDEPENDENT_AMOUNT
    ) -> None:
        super().__init__(name)
        if conditions is not None and not isinstance(conditions, FundingConditions):
            raise FundingConditionsError("expected FundingConditions")
        self.conditions = conditions
        self._today = _Day()
        self._elections: dict[str, _Election] = {}
        self._cash_releases: list[_CashRelease] = []
        self._releases: list[_SecuritiesRelease] = []
        self._interest: dict[str, CollateralInterest] = {}
        self._interest_receipts: list[tuple[str, str]] = []
        self._interest_payments: dict[str, tuple[str, str]] = {}
        self._close_outs: dict[str, _CloseOut] = {}
        self._defaults: dict[str, _DefaultHold] = {}
        self._handlers = (_Pledge(self), _Release(self), _Delivery(self))
        self._requirement_config: FundConfig | None = None
        self._requirements: dict[tuple[str, float], float] = {}
        """Requirement by dealer and multiplier, for ``_requirement_config``: a pure
        function of the configuration, kept for the path."""

    # Shared reads -------------------------------------------------------------------------

    def _day(self, context: StepContext) -> _Day:
        if self._today.day != context.day:
            self._today = _Day(day=context.day)
        return self._today

    def _account(self, dealer: str) -> CollateralInterest:
        account = self._interest.get(dealer)
        if account is None:
            account = CollateralInterest(dealer, independent_amount_contract(dealer))
            self._interest[dealer] = account
        return account

    def _terminated(self, context: StepContext, day: int) -> frozenset[str]:
        """Dealers whose agreement has ended by the open of ``day``: terminated on NAV
        decline or in default."""
        return closed_dealers(context.journal.notices, day)

    def requirement(self, context: StepContext, dealer: str) -> float:
        """Requirement of a dealer on the context's day."""
        config = context.state.configuration
        multiplier = _multiplier(config, dealer, context.day, self.conditions)
        if self._requirement_config is not config:
            self._requirement_config = config
            self._requirements = {}
        key = (dealer, multiplier)
        found = self._requirements.get(key)
        if found is None:
            found = _requirement(config, dealer, multiplier)
            self._requirements[key] = found
        return found

    def pending_cash_release(self, dealer: str) -> float:
        """Cash released on request and not yet paid, USD millions."""
        return math.fsum(r.amount for r in self._cash_releases if r.dealer == dealer)

    def pending_securities_release(self, dealer: str) -> dict[str, float]:
        """Quantities released on request and still at the dealer's custodian, line units."""
        totals: dict[str, list[float]] = {}
        for release in self._releases:
            if release.dealer == dealer:
                for item in release.securities:
                    totals.setdefault(item.line, []).append(item.quantity)
        return {line: math.fsum(values) for line, values in totals.items()}

    def coverage_of(
        self,
        context: StepContext,
        dealer: str,
        *,
        pending: bool = False,
        changes: Mapping[str, float] | None = None,
        cash_change: float = 0.0,
    ) -> Coverage:
        """Coverage of a dealer's requirement on the marks of the previous close.

        Cash released and not yet paid does not count; obligations overdue to the dealer
        within a grace period count as delivered. With ``pending`` the changes recorded at
        the current decision are included; ``changes`` (signed quantities by line) and
        ``cash_change`` are applied on top, for an action being validated.
        """
        state = context.state
        config = state.configuration
        location = custodian(dealer)
        haircuts = independent_amount_haircuts(config, dealer)
        marks = state.line_marks()
        lines = held_lines(
            state.inventory.holdings(), state.inventory.flags(), marks, location, haircuts
        )
        released = self.pending_securities_release(dealer)
        if released:
            lines = with_changes(lines, {line: -q for line, q in released.items()}, marks, haircuts)
        cash = state.ledger.balance(Account(AccountType.CASH_INDEPENDENT_AMOUNT, dealer))
        cash -= self.pending_cash_release(dealer)
        required = self.requirement(context, dealer)
        if pending:
            lines = with_changes(lines, context.pending.quantities(location), marks, haircuts)
            cash += context.pending.cash(location)
            required += context.pending.secured(location)
        if changes:
            lines = with_changes(lines, changes, marks, haircuts)
        cash += cash_change
        overdue_cash = 0.0
        overdue_securities = 0.0
        for obligation in context.book.overdue():
            if obligation.counterparty != dealer or obligation.kind not in _IA_KINDS:
                continue
            if obligation.form is ObligationForm.CASH:
                overdue_cash += obligation.amount
            else:
                overdue_securities += obligation.amount
        valuation = config.agreement(dealer).independent_amount.cash_valuation
        result = coverage(
            lines,
            max(required, 0.0),
            cash=max(cash + overdue_cash, 0.0),
            cash_valuation=valuation,
        )
        if overdue_securities:
            result = dataclasses.replace(
                result, treasury_value=result.treasury_value + overdue_securities
            )
        return result

    # Hooks --------------------------------------------------------------------------------

    def open(self, context: StepContext) -> None:
        """Accrue interest on cash posted as independent amount."""
        self._sync(context)
        ended = self._terminated(context, context.day - 1)
        for agreement in context.state.configuration.agreements:
            dealer = agreement.dealer_id
            if dealer in ended:
                continue
            cash = context.state.ledger.balance(
                Account(AccountType.CASH_INDEPENDENT_AMOUNT, dealer)
            )
            terms = agreement.independent_amount.cash_collateral
            rate = context.prior_close.overnight_rate + terms.interest_spread
            self._account(dealer).accrue(context, cash, 0.0, rate)

    def default_and_termination(self, context: StepContext) -> None:
        """Test the NAV-decline termination on the previous close; a dealer in default is
        not tested."""
        self._sync(context)
        history = context.state.nav_history()
        prior, opening = history.get(context.day - 1), history.get(0)
        if prior is None or opening is None:
            raise ComputationalError("the NAV-decline test needs the opening and prior-close NAV")
        for agreement in context.state.configuration.agreements:
            terms = agreement.termination
            dealer = agreement.dealer_id
            if not terms.nav_decline_enabled or dealer in self._close_outs:
                continue
            if dealer in self._defaults:
                continue
            if not nav_decline_triggered(prior, opening, terms.nav_decline_fraction):
                continue
            schedule = TerminationSchedule.from_terms(dealer, context.day, terms)
            self._close_outs[dealer] = _CloseOut(schedule)
            context.give_notice(INDEPENDENT_AMOUNT, TERMINATION, schedule.notice_value())

    def scheduled_flows(self, context: StepContext) -> None:
        """Release the independent amount of a settled close-out, free from its release day
        or the day after the settlement, whichever is later; its cash and interest are paid
        at the securities window of that day. Once the dealer is in default the release
        follows the dealer-default rule instead."""
        self._sync(context)
        for dealer, close_out in self._close_outs.items():
            if close_out.released_day is not None or not close_out.settled:
                continue
            if context.day < close_out.schedule.release_day or dealer in self._defaults:
                continue
            location = custodian(dealer)
            held = tuple(context.state.inventory.holdings().items())
            for (line, held_at), quantity in held:
                if held_at == location and quantity > 0.0:
                    context.state.inventory.move(
                        context.day,
                        context.position,
                        line,
                        quantity,
                        location,
                        FREE,
                        "independent amount released after close-out",
                    )
            through = month_key(context.date)
            obligation = self._account(dealer).payment_obligation(
                INDEPENDENT_AMOUNT, context.day, through
            )
            if obligation is not None:
                context.add_obligation(obligation)
                self._interest_payments[obligation.identifier] = (dealer, through)
            close_out.released_day = context.day
            context.record(INDEPENDENT_AMOUNT, "independent_amount_released", {"dealer": dealer})

    def notifications(self, context: StepContext) -> None:
        """Test coverage, notify the deficits, the interest payments and the close-out
        payments of the day."""
        self._sync(context)
        config = context.state.configuration
        if context.day == 1 and self.conditions is not None:
            self.conditions.check_configuration(config)
        today = self._day(context)
        ended = self._terminated(context, context.day)
        for agreement in config.agreements:
            dealer = agreement.dealer_id
            if dealer in ended:
                continue
            terms = agreement.independent_amount
            if context.day == agreement.variation_margin.interest_payment.day:
                self._interest_due(context, agreement)
            deficit = self.coverage_of(context, dealer).called_deficit(terms.call_threshold)
            if deficit <= 0.0:
                continue
            identifier = obligation_identifier(
                INDEPENDENT_AMOUNT,
                ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH,
                context.day,
                dealer,
            )
            context.add_obligation(
                Obligation(
                    identifier=identifier,
                    day=context.day,
                    kind=ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH,
                    counterparty=dealer,
                    amount=deficit,
                    form=ObligationForm.CASH,
                    contract=independent_amount_contract(dealer),
                    settlement=(
                        SettlementLeg(
                            EntryCategory.CASH_INDEPENDENT_AMOUNT_DELIVERED,
                            Account(AccountType.CASH_INDEPENDENT_AMOUNT, dealer),
                            deficit,
                        ),
                    ),
                )
            )
            today.deficits[dealer] = identifier
        for dealer, close_out in self._close_outs.items():
            if close_out.amount is None or context.day != close_out.schedule.settlement_day:
                continue
            free_part = self._close_out_cash(context, dealer, close_out.amount)
            if free_part <= 0.0:
                continue
            identifier = obligation_identifier(
                INDEPENDENT_AMOUNT, ObligationKind.CLOSE_OUT, context.day, dealer
            )
            context.add_obligation(
                Obligation(
                    identifier=identifier,
                    day=context.day,
                    kind=ObligationKind.CLOSE_OUT,
                    counterparty=dealer,
                    amount=free_part,
                    form=ObligationForm.CASH,
                    contract=dealer,
                    settlement=(
                        SettlementLeg(
                            EntryCategory.CLOSE_OUT_PAID,
                            Account(AccountType.CLOSE_OUT_PAYABLE, dealer),
                            free_part,
                        ),
                    ),
                )
            )
            close_out.obligation = identifier

    def _close_out_cash(self, context: StepContext, dealer: str, amount: float) -> float:
        """Free cash the fund pays on a close-out amount: ``-N_k`` less received margin
        held restricted, which is applied first."""
        if amount >= 0.0:
            return 0.0
        restricted = context.state.ledger.balance(Account(AccountType.RESTRICTED_CASH, dealer))
        return max(-amount - restricted, 0.0)

    def _interest_due(self, context: StepContext, agreement: DerivativesAgreement) -> None:
        terms = agreement.variation_margin
        dealer = agreement.dealer_id
        through = payment_through(terms.interest_payment.date, terms.interest_payment_month_offset)
        account = self._account(dealer)
        obligation = account.payment_obligation(INDEPENDENT_AMOUNT, context.day, through)
        if obligation is not None:
            context.add_obligation(obligation)
            self._interest_payments[obligation.identifier] = (dealer, through)
        if account.owed_to_fund(through) > 0.0:
            self._interest_receipts.append((dealer, through))

    def securities_inflows(self, context: StepContext) -> None:
        """Pay the cash released on request yesterday and the cash of a released
        close-out, with its interest."""
        self._sync(context)
        entries: list[Entry] = []
        kept: list[_CashRelease] = []
        for release in self._cash_releases:
            if release.payment_day != context.day:
                kept.append(release)
                continue
            entries.append(self._cash_returned(context, release.dealer, release.amount))
        self._cash_releases = kept
        for dealer, close_out in self._close_outs.items():
            if close_out.released_day != context.day:
                continue
            cash = context.state.ledger.balance(
                Account(AccountType.CASH_INDEPENDENT_AMOUNT, dealer)
            )
            if cash > 0.0:
                entries.append(self._cash_returned(context, dealer, cash))
            through = month_key(context.date)
            account = self._account(dealer)
            entries.extend(account.receipt_entries(context, through))
            account.settle_owed_to_fund(through)
        context.post(entries)

    def _cash_returned(self, context: StepContext, dealer: str, amount: float) -> Entry:
        return Entry(
            day=context.day,
            position=context.position,
            category=EntryCategory.CASH_INDEPENDENT_AMOUNT_RETURNED,
            debit=FREE_CASH,
            credit=Account(AccountType.CASH_INDEPENDENT_AMOUNT, dealer),
            amount=amount,
            contract=independent_amount_contract(dealer),
            memo="cash independent amount returned",
        )

    def draws(self, context: StepContext) -> None:
        """Deliver today's pledges made without a called deficit."""
        self._sync(context)
        today = self._day(context)
        for dealer, securities in today.deliveries:
            for item in securities:
                context.state.inventory.move(
                    context.day,
                    context.position,
                    item.line,
                    item.quantity,
                    FREE,
                    custodian(dealer),
                    "independent amount pledged",
                )
        today.deliveries.clear()

    def securities_deadline(self, context: StepContext) -> None:
        """Complete the releases of securities due today: free from the next business
        day."""
        self._sync(context)
        for release in self._releases:
            if release.move_day == context.day:
                self._move_released(context, release.dealer, release.securities)
        self._releases = [r for r in self._releases if r.move_day != context.day]

    @staticmethod
    def _move_released(
        context: StepContext, dealer: str, securities: Sequence[SecurityQuantity]
    ) -> None:
        for item in securities:
            context.state.inventory.move(
                context.day,
                context.position,
                item.line,
                item.quantity,
                custodian(dealer),
                FREE,
                "independent amount released",
            )

    def receive_at_cutoff(self, context: StepContext) -> None:
        """Receive the dealers' payments early at the cash deadline (same-cutoff netting)."""
        self._sync(context)
        self._receive(context)

    def cash_receipts(self, context: StepContext) -> None:
        """Fix close-outs valued today, settle close-outs due today, receive interest and
        release the independent amount of a dealer in default when it is due."""
        self._sync(context)
        self._receive(context)
        for dealer, close_out in self._close_outs.items():
            if close_out.amount is None and context.day == close_out.schedule.valuation_day:
                self._fix(context, dealer, close_out)
            due = context.day >= close_out.schedule.settlement_day
            if close_out.amount is not None and not close_out.settled and due:
                self._settle_close_out(context, dealer, close_out)
        for dealer, hold in self._defaults.items():
            if self._default_release_due(context, dealer, hold):
                self._release_on_default(context, dealer, hold)

    @staticmethod
    def _default_release_due(context: StepContext, dealer: str, hold: _DefaultHold) -> bool:
        """True when a segregated independent amount of a dealer in default is released
        today: on or after its release day, the close-out fixed, and nothing the fund owes
        on it unpaid."""
        if not hold.segregated or hold.released_day is not None:
            return False
        dates = hold.dates
        if context.day < dates.ia_release_day or context.day <= dates.valuation_day:
            return False
        payable = context.state.ledger.balance(Account(AccountType.CLOSE_OUT_PAYABLE, dealer))
        return payable <= QUANTITY_TOLERANCE

    def _release_on_default(self, context: StepContext, dealer: str, hold: _DefaultHold) -> None:
        """Release a defaulted dealer's segregated independent amount: securities to free,
        cash and its accrued interest paid; free from the next business day."""
        location = custodian(dealer)
        held = tuple(context.state.inventory.holdings().items())
        for (line, held_at), quantity in held:
            if held_at == location and quantity > 0.0:
                context.state.inventory.move(
                    context.day,
                    context.position,
                    line,
                    quantity,
                    location,
                    FREE,
                    "independent amount released after a dealer default",
                )
        entries: list[Entry] = []
        cash = context.state.ledger.balance(Account(AccountType.CASH_INDEPENDENT_AMOUNT, dealer))
        if cash > 0.0:
            entries.append(self._cash_returned(context, dealer, cash))
        through = month_key(context.date)
        account = self._account(dealer)
        entries.extend(account.receipt_entries(context, through))
        context.post(entries)
        account.settle_owed_to_fund(through)
        self._interest_receipts = [r for r in self._interest_receipts if r[0] != dealer]
        hold.released_day = context.day
        context.record(
            INDEPENDENT_AMOUNT,
            "independent_amount_released_after_default",
            {"dealer": dealer, "cash": cash},
        )

    def _receive(self, context: StepContext) -> None:
        config = context.state.configuration
        ended = self._terminated(context, context.day)
        entries: list[Entry] = []
        kept: list[tuple[str, str]] = []
        for dealer, through in self._interest_receipts:
            agreement = config.agreement(dealer)
            if dealer in ended or suspends_payments(agreement.termination, context.book, dealer):
                kept.append((dealer, through))
                continue
            account = self._account(dealer)
            entries.extend(account.receipt_entries(context, through))
            account.settle_owed_to_fund(through)
        self._interest_receipts = kept
        for dealer, close_out in self._close_outs.items():
            amount = close_out.amount
            if amount is None or amount <= 0.0 or close_out.received or close_out.settled:
                continue
            if dealer in self._defaults:
                continue
            if context.day < close_out.schedule.settlement_day:
                continue
            entries.append(
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.CLOSE_OUT_RECEIVED,
                    debit=FREE_CASH,
                    credit=close_out_account(dealer, amount),
                    amount=amount,
                    contract=dealer,
                    memo="close-out amount received",
                )
            )
            close_out.received = True
        context.post(entries)

    def _fix(self, context: StepContext, dealer: str, close_out: _CloseOut) -> None:
        termination = terminate_netting_set(
            context.state, dealer, day=context.day, position=context.position
        )
        balances = termination.balances
        close_out.amount = balances.amount
        schedule = close_out.schedule
        context.give_notice(
            INDEPENDENT_AMOUNT,
            CLOSE_OUT_AMOUNT,
            (dealer, schedule.valuation_day, schedule.settlement_day, balances.amount),
        )
        context.record(INDEPENDENT_AMOUNT, "close_out_fixed", balances.as_record())

    def _settle_close_out(self, context: StepContext, dealer: str, close_out: _CloseOut) -> None:
        amount = close_out.amount
        if amount is None or (amount > 0.0 and not close_out.received):
            return
        unpaid = close_out.obligation is not None and (
            context.book.status(close_out.obligation) is not ObligationStatus.PAID
        )
        if unpaid:
            return
        restricted = context.state.ledger.balance(Account(AccountType.RESTRICTED_CASH, dealer))
        applied = min(restricted, -amount) if amount < 0.0 else 0.0
        entries: list[Entry] = []
        if applied > 0.0:
            entries.append(
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.NON_CASH_SETTLEMENT,
                    debit=Account(AccountType.CLOSE_OUT_PAYABLE, dealer),
                    credit=Account(AccountType.RESTRICTED_CASH, dealer),
                    amount=applied,
                    contract=dealer,
                    memo="received margin held restricted applied to the close-out amount",
                )
            )
        if restricted - applied > 0.0:
            entries.append(
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.RESTRICTED_MARGIN_RELEASED,
                    debit=FREE_CASH,
                    credit=Account(AccountType.RESTRICTED_CASH, dealer),
                    amount=restricted - applied,
                    contract=dealer,
                    memo="received margin kept by set-off becomes free",
                )
            )
        context.post(entries)
        close_out.settled = True
        context.record(
            INDEPENDENT_AMOUNT, "close_out_settled", {"dealer": dealer, "amount": amount}
        )

    def _sync(self, context: StepContext) -> None:
        """Bring the private state up to the shared state: interest payments made, and
        dealers notified in default."""
        for identifier, (dealer, through) in tuple(self._interest_payments.items()):
            if context.book.status(identifier) is ObligationStatus.PAID:
                self._account(dealer).settle_owed_by_fund(through)
                del self._interest_payments[identifier]
        config = context.state.configuration
        for dealer, dates in dealer_defaults(context.journal.notices).items():
            if dealer in self._defaults or dates.default_day > context.day:
                continue
            custody = config.agreement(dealer).independent_amount.custody
            segregated = custody is Custody.SEGREGATED_CUSTODIAN
            self._defaults[dealer] = _DefaultHold(dates, segregated)
            self._cash_releases = [r for r in self._cash_releases if r.dealer != dealer]
            self._releases = [r for r in self._releases if r.dealer != dealer]
            if not segregated:
                self._account(dealer).clear()
                self._interest_receipts = [r for r in self._interest_receipts if r[0] != dealer]
            context.record(
                INDEPENDENT_AMOUNT,
                "independent_amount_held_on_default",
                {"dealer": dealer, "segregated": segregated},
            )

    # Decision -----------------------------------------------------------------------------

    def terms_in_force(self, context: StepContext) -> Mapping[str, TermValue]:
        """Requirement and coverage of each dealer at the decision."""
        config = context.state.configuration
        ended = self._terminated(context, context.day)
        terms: dict[str, TermValue] = {}
        for agreement in config.agreements:
            dealer = agreement.dealer_id
            terms[f"terminated.{dealer}"] = dealer in ended
            terms[f"in_default.{dealer}"] = dealer in self._defaults
            terms[f"custody.{dealer}"] = str(agreement.independent_amount.custody)
            close_out = self._close_outs.get(dealer)
            terms[f"close_out_amount.{dealer}"] = None if close_out is None else close_out.amount
            if self.conditions is None:
                multiplier = agreement.independent_amount.multiplier
            else:
                multiplier = self.conditions.ia_multiplier_on(dealer, context.day)
            terms[f"multiplier.{dealer}"] = multiplier
            if dealer in ended:
                for key in ("requirement", "collateral", "deficit", "excess", "cash"):
                    terms[f"{key}.{dealer}"] = None
                terms[f"deficit_called.{dealer}"] = False
                continue
            result = self.coverage_of(context, dealer)
            identifier = self._day(context).deficits.get(dealer)
            terms[f"requirement.{dealer}"] = result.requirement
            terms[f"collateral.{dealer}"] = result.collateral
            terms[f"deficit.{dealer}"] = result.deficit
            terms[f"deficit_called.{dealer}"] = identifier is not None
            terms[f"excess.{dealer}"] = result.excess
            terms[f"cash.{dealer}"] = result.cash
        return terms

    def action_handlers(self) -> Mapping[str, ActionHandler]:
        """Pledges and releases of independent amount."""
        return {
            PLEDGE_INDEPENDENT_AMOUNT: self._handlers[0],
            RELEASE_INDEPENDENT_AMOUNT: self._handlers[1],
        }

    def securities_handlers(self) -> Mapping[ObligationKind, SecuritiesHandler]:
        """Delivery of elected securities at 6e."""
        return {ObligationKind.INDEPENDENT_AMOUNT_DELIVERY: self._handlers[2]}

    # Reconciliation -----------------------------------------------------------------------

    def reconciliation(self, context: StepContext) -> Sequence[ReconciliationItem]:
        """Accrued cash-collateral interest split by month equal to the ledger."""
        self._sync(context)
        balances = context.state.ledger.balances()
        items: list[ReconciliationItem] = []
        for agreement in context.state.configuration.agreements:
            items.extend(self._account(agreement.dealer_id).reconciliation(balances))
        return items

    def export_state(self) -> dict[str, PlainValue]:
        """Private state as plain data."""
        return {
            "elections": {
                identifier: {
                    "dealer": e.dealer,
                    "securities": [[s.line, s.quantity] for s in e.securities],
                }
                for identifier, e in sorted(self._elections.items())
            },
            "cash_releases": [
                {"dealer": r.dealer, "amount": r.amount, "payment_day": r.payment_day}
                for r in self._cash_releases
            ],
            "releases": [
                {
                    "dealer": r.dealer,
                    "securities": [[q.line, q.quantity] for q in r.securities],
                    "move_day": r.move_day,
                }
                for r in self._releases
            ],
            "interest": [account.export() for _, account in sorted(self._interest.items())],
            "close_outs": {dealer: c.as_record() for dealer, c in sorted(self._close_outs.items())},
            "defaults": {dealer: h.as_record() for dealer, h in sorted(self._defaults.items())},
        }

    # Handlers' access -----------------------------------------------------------------------

    def closed_reason(self, context: StepContext, dealer: str) -> str:
        """Empty when pledges and releases with the dealer are accepted, else the reason."""
        config = context.state.configuration
        if dealer not in {agreement.dealer_id for agreement in config.agreements}:
            return f"no agreement with {dealer!r}"
        if dealer in self._defaults:
            return f"{dealer} is in default"
        if dealer in self._terminated(context, context.day):
            return f"the agreement with {dealer} has terminated"
        return ""

    def elect(self, context: StepContext, pledge: PledgeIndependentAmount) -> None:
        """Execute an accepted pledge: the election against today's deficit, or a delivery
        with the draws."""
        today = self._day(context)
        identifier = today.deficits.get(pledge.dealer)
        if (
            identifier is not None
            and context.book.status(identifier) is ObligationStatus.OUTSTANDING
        ):
            cash = context.book.get(identifier)
            value = pledged_value(context, pledge.dealer, pledge.securities)
            elected = min(cash.amount, value)
            if elected > 0.0:
                today.elections += 1
                securities_id = obligation_identifier(
                    INDEPENDENT_AMOUNT,
                    ObligationKind.INDEPENDENT_AMOUNT_DELIVERY,
                    context.day,
                    pledge.dealer,
                    str(today.elections),
                )
                elect_securities(context, identifier, elected, securities_id)
                self._elections[securities_id] = _Election(pledge.dealer, pledge.securities)
                return
        today.deliveries.append((pledge.dealer, pledge.securities))

    def release(self, context: StepContext, request: ReleaseIndependentAmount) -> None:
        """Execute an accepted release: securities leave the custodian at the securities
        deadline of the day before they are free (``release_lag_days`` after the request,
        at once for a lag of zero); cash is paid at the start of the securities window
        ``release_payment_lag_days`` after the request. A release still to complete is
        notified."""
        terms = context.state.configuration.agreement(request.dealer).independent_amount
        location = custodian(request.dealer)
        if request.securities:
            move_day = release_move_day(context.day, terms.release_lag_days)
            if move_day is None:
                self._move_released(context, request.dealer, request.securities)
            else:
                self._releases.append(
                    _SecuritiesRelease(request.dealer, request.securities, move_day)
                )
                for item in request.securities:
                    give_release(
                        context,
                        self.name,
                        CollateralRelease(location, item.line, item.quantity, move_day),
                    )
        if request.cash > 0.0:
            pay_day = context.day + terms.cash_collateral.release_payment_lag_days
            self._cash_releases.append(_CashRelease(request.dealer, request.cash, pay_day))
            give_release(
                context, self.name, CollateralRelease(location, None, request.cash, pay_day)
            )

    def election(self, identifier: str) -> _Election:
        """Securities elected for a delivery obligation."""
        try:
            return self._elections[identifier]
        except KeyError:
            raise ComputationalError(f"no securities are elected for {identifier}") from None


def pledged_value(
    context: StepContext,
    dealer: str,
    securities: Sequence[SecurityQuantity],
    *,
    free_only: bool = False,
) -> float:
    """Value of securities at a dealer's valuation percentages on the marks of the previous
    close; with ``free_only`` only the quantities still free count."""
    config = context.state.configuration
    haircuts = independent_amount_haircuts(config, dealer)
    total: list[float] = []
    for item in securities:
        haircut = haircuts.get(item.line)
        if haircut is None:
            continue
        quantity = item.quantity
        if free_only:
            quantity = min(quantity, context.state.inventory.free(item.line))
        unit = close_unit_value(context.state.line_mark(item.line))
        total.append(quantity * unit * (1.0 - haircut))
    return math.fsum(total)


class _Pledge:
    def __init__(self, component: IndependentAmountComponent) -> None:
        self.component = component

    def validate(self, action: Action, context: StepContext) -> Validation:
        if not isinstance(action, PledgeIndependentAmount):
            return Validation.reject("not a pledge of independent amount")
        reason = self.component.closed_reason(context, action.dealer)
        if reason:
            return Validation.reject(reason)
        haircuts = independent_amount_haircuts(context.state.configuration, action.dealer)
        location = custodian(action.dealer)
        for item in action.securities:
            if item.line not in haircuts:
                return Validation.reject(f"{item.line} is not eligible as independent amount")
            if item.quantity > context.state.inventory.free(item.line) + QUANTITY_TOLERANCE:
                return Validation.reject(f"more {item.line} than is free")
        for item in action.securities:
            context.pending.record(PendingChange(action.kind, location, item.line, item.quantity))
        return Validation.accept(resource_claim(action))

    def accept(self, action: Action, context: StepContext) -> None:
        if not isinstance(action, PledgeIndependentAmount):
            raise ComputationalError("not a pledge of independent amount")
        self.component.elect(context, action)


class _Release:
    def __init__(self, component: IndependentAmountComponent) -> None:
        self.component = component

    def validate(self, action: Action, context: StepContext) -> Validation:
        if not isinstance(action, ReleaseIndependentAmount):
            return Validation.reject("not a release of independent amount")
        component = self.component
        reason = component.closed_reason(context, action.dealer)
        if reason:
            return Validation.reject(reason)
        location: Location = custodian(action.dealer)
        inventory = context.state.inventory
        pending = context.pending.quantities(location)
        released = component.pending_securities_release(action.dealer)
        for item in action.securities:
            held = (
                inventory.unflagged(item.line, location)
                + pending.get(item.line, 0.0)
                - released.get(item.line, 0.0)
            )
            if item.quantity > held + QUANTITY_TOLERANCE:
                return Validation.reject(f"more {item.line} than is held for {action.dealer}")
        cash_held = (
            context.state.ledger.balance(
                Account(AccountType.CASH_INDEPENDENT_AMOUNT, action.dealer)
            )
            - component.pending_cash_release(action.dealer)
            + context.pending.cash(location)
        )
        if action.cash > cash_held + QUANTITY_TOLERANCE:
            return Validation.reject(f"more cash than is held for {action.dealer}")
        after = component.coverage_of(
            context,
            action.dealer,
            pending=True,
            changes={item.line: -item.quantity for item in action.securities},
            cash_change=-action.cash,
        )
        if after.surplus < -CALL_TOLERANCE:
            return Validation.reject(
                f"the release leaves the requirement of {action.dealer} short by {after.deficit!r}"
            )
        for item in action.securities:
            context.pending.record(PendingChange(action.kind, location, item.line, -item.quantity))
        if action.cash > 0.0:
            context.pending.record(PendingChange(action.kind, location, None, -action.cash))
        return Validation.accept(resource_claim(action))

    def accept(self, action: Action, context: StepContext) -> None:
        if not isinstance(action, ReleaseIndependentAmount):
            raise ComputationalError("not a release of independent amount")
        self.component.release(context, action)


class _Delivery:
    def __init__(self, component: IndependentAmountComponent) -> None:
        self.component = component

    def deliverable(self, obligation: Obligation, context: StepContext) -> float:
        election = self.component.election(obligation.identifier)
        return pledged_value(context, election.dealer, election.securities, free_only=True)

    def deliver(self, obligation: Obligation, context: StepContext) -> None:
        election = self.component.election(obligation.identifier)
        for item in election.securities:
            quantity = min(item.quantity, context.state.inventory.free(item.line))
            if quantity > 0.0:
                context.state.inventory.move(
                    context.day,
                    context.position,
                    item.line,
                    quantity,
                    FREE,
                    custodian(election.dealer),
                    "independent amount delivered against a deficit",
                )
