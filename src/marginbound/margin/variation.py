"""Variation margin in cash with each dealer and interest on cash collateral.

Each dealer is one netting set under one agreement. Signs follow the ledger: ``V_k`` is the
value of the netting set to the fund, ``R_k`` the cash margin received from the dealer and
``Q_k`` the cash margin posted to it, both non-negative, with ``C_k = R_k - Q_k``.

Call. At the notifications of day ``t + 1`` the netting set is valued at the close of ``t``.
The required balance is ``V_k`` less the threshold towards zero; the unrounded transfer is
``X = required - C_k``, positive when the dealer pays the fund. No transfer is made when
``|X|`` is below the minimum transfer amount. Otherwise the transfer is split into a return
of the existing balance of the opposite sign, rounded down to the rounding increment, or
returned in full when the transfer exceeds it, and a new delivery of the rest, rounded up,
so that at most one of ``R_k`` and ``Q_k`` is non-zero after the transfer. Both settle in
cash at the cash deadline of ``t + 1``: what the fund owes is an obligation paid in the
variation-margin order (larger amount first, ties by dealer identifier); what the dealer
owes arrives after every payment of the deadline and is usable from the next business day,
or is held as restricted cash when the agreement restricts received margin. The return of
margin held restricted is settled from restricted cash atomically with the call's
obligation, at the call's rank: it is made exactly when the call is paid.

Collateral interest. Cash margin earns the overnight rate plus the agreement's spread,
ACT/360, accrued at the open of each business day on the balance at the open for the
calendar days since the previous business day, at the rate of the previous close. Interest
on ``Q_k`` is owed to the fund, interest on ``R_k`` by it. Interest is paid at the cash
deadline of the agreement's payment date for every accrual month up to the month the
payment offset designates (January's interest on day 23 in the reference): what the fund
owes as a collateral-interest obligation, what the dealer owes as a receipt after every
payment.

Grace. A variation-margin payment the fund misses within a grace period stays due; the
next call is made against the balance as if it had been paid. While the fund is overdue
the dealer suspends its own margin payments, and a payment the dealer owes against a
balance that counts an overdue variation-margin payment of the fund is not made before
that payment is cured; the next day's call is made afresh. After a NAV-decline termination
no margin or collateral interest moves with the dealer.

Dealer default. Collateral interest accrues to the open of the default day ``tau`` and then
stops; from the dealer-default notice at the default-and-termination position of ``tau`` no
call is made with the dealer, no payment of the dealer is received and no collateral
interest is paid either way: the margin balances and the interest accrued and unpaid are
reclassified into the claim on the estate by the termination of the netting set.

Amounts are USD millions.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from marginbound.config.schema import (
    DerivativesAgreement,
    ReceivedCashUse,
    RoundingDirection,
    VariationMarginTerms,
)
from marginbound.funding.actions import VARIATION_MARGIN, obligation_identifier
from marginbound.funding.actions import variation_margin_contract as contract_of
from marginbound.funding.collateral import interest
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.postings import accrue_collateral_interest
from marginbound.institution.reconciliation import ReconciliationItem
from marginbound.institution.state import STATE_TOLERANCE
from marginbound.margin.termination import (
    closed_dealers,
    dealer_defaults,
    fixed_close_outs,
    overdue_to,
    suspends_payments,
)
from marginbound.simulation.components import Component, StepContext
from marginbound.simulation.errors import ComputationalError
from marginbound.simulation.obligations import (
    Obligation,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
    SettlementLeg,
    TransferLeg,
)
from marginbound.simulation.plain import PlainValue
from marginbound.simulation.policy import TermValue

GRID_TOLERANCE: Final = 1e-9
"""Representation guard of rounding, in rounding increments: an amount within this many
increments of a grid point is on it."""
MINIMUM_TRANSFER_TOLERANCE: Final = 1e-12
"""Representation guard on the minimum-transfer test, USD millions."""
CALL: Final = "variation_margin_call"
"""Notice subject: ``(dealer, signed amount, returned, delivered)`` of a call made at the
notifications, the amount positive when the dealer pays the fund."""


class MarginError(ComputationalError):
    """Raised for invalid margin inputs; inside a path it ends the path with a
    computational status."""


def _amount(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise MarginError(f"{name} must be a finite number, got {value!r}")
    if value < 0.0:
        raise MarginError(f"{name} must be non-negative, got {value}")
    return float(value)


# Transfer arithmetic ----------------------------------------------------------------------


def round_to_increment(amount: float, increment: float, direction: RoundingDirection) -> float:
    """``amount`` rounded up or down to a multiple of ``increment``.

    Raises:
        MarginError: If the amount is negative or the increment not positive.
    """
    value = _amount(amount, "amount")
    step = _amount(increment, "increment")
    if step <= 0.0:
        raise MarginError("the rounding increment must be positive")
    units = value / step
    if direction is RoundingDirection.UP:
        whole = math.ceil(units - GRID_TOLERANCE)
    else:
        whole = math.floor(units + GRID_TOLERANCE)
    return max(whole, 0) * step


def required_balance(value: float, threshold: float) -> float:
    """Balance the fund must hold (positive) or post (negative): ``V`` less the threshold
    towards zero, zero within the threshold."""
    if not math.isfinite(value):
        raise MarginError(f"the netting-set value must be finite, got {value!r}")
    limit = _amount(threshold, "threshold")
    if value > limit:
        return value - limit
    if value < -limit:
        return value + limit
    return 0.0


@dataclass(frozen=True, slots=True)
class MarginTransfer:
    """The variation-margin transfer of one netting set on a call day.

    Attributes:
        value: ``V_k`` at the valuation close.
        required: Required balance after the threshold.
        received: ``R_k`` before the transfer.
        posted: ``Q_k`` before the transfer.
        unrounded: ``required - (R_k - Q_k)``; positive when the dealer pays.
        returned: Existing balance of the opposite sign returned, non-negative.
        delivered: New delivery, non-negative.
        to_fund: True when the dealer pays the fund.
    """

    value: float
    required: float
    received: float
    posted: float
    unrounded: float
    returned: float
    delivered: float
    to_fund: bool

    @property
    def amount(self) -> float:
        """Cash transferred: the return plus the delivery."""
        return self.returned + self.delivered

    @property
    def signed(self) -> float:
        """Cash transferred, positive when the dealer pays the fund."""
        return self.amount if self.to_fund else -self.amount

    @property
    def received_after(self) -> float:
        """``R_k`` after the transfer."""
        if self.to_fund:
            return self.received + self.delivered
        return self.received - self.returned

    @property
    def posted_after(self) -> float:
        """``Q_k`` after the transfer."""
        if self.to_fund:
            return self.posted - self.returned
        return self.posted + self.delivered

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "value": self.value,
            "required": self.required,
            "received": self.received,
            "posted": self.posted,
            "unrounded": self.unrounded,
            "returned": self.returned,
            "delivered": self.delivered,
            "to_fund": self.to_fund,
        }


def margin_transfer(
    value: float,
    received: float,
    posted: float,
    *,
    threshold: float,
    minimum_transfer_amount: float,
    rounding: float,
    return_rounding: RoundingDirection = RoundingDirection.DOWN,
    delivery_rounding: RoundingDirection = RoundingDirection.UP,
) -> MarginTransfer:
    """Transfer due on a call day for a netting-set value and the balances held.

    Args:
        value: ``V_k`` at the valuation close, positive for a claim of the fund.
        received: ``R_k``.
        posted: ``Q_k``.
        threshold: Threshold, applied symmetrically.
        minimum_transfer_amount: Tested on the unrounded total transfer.
        rounding: Rounding increment.
        return_rounding: Rounding of a partial return of the opposite balance.
        delivery_rounding: Rounding of a new delivery.

    Raises:
        MarginError: If an input is invalid or both balances are non-zero.
    """
    r = _amount(received, "margin received")
    q = _amount(posted, "margin posted")
    if r > 0.0 and q > 0.0:
        raise MarginError("margin received and margin posted cannot both be non-zero")
    mta = _amount(minimum_transfer_amount, "minimum transfer amount")
    required = required_balance(value, threshold)
    unrounded = required - (r - q)
    to_fund = unrounded > 0.0
    none = MarginTransfer(value, required, r, q, unrounded, 0.0, 0.0, to_fund)
    size = abs(unrounded)
    if size == 0.0 or size < mta - MINIMUM_TRANSFER_TOLERANCE:
        return none
    opposite = q if to_fund else r
    if opposite > 0.0 and size >= opposite:
        returned, rest = opposite, size - opposite
    elif opposite > 0.0:
        returned = min(round_to_increment(size, rounding, return_rounding), opposite)
        rest = 0.0
    else:
        returned, rest = 0.0, size
    delivered = round_to_increment(rest, rounding, delivery_rounding) if rest > 0.0 else 0.0
    return MarginTransfer(value, required, r, q, unrounded, returned, delivered, to_fund)


def call_for(
    terms: VariationMarginTerms, value: float, received: float, posted: float
) -> MarginTransfer:
    """The transfer under an agreement's variation-margin terms."""
    return margin_transfer(
        value,
        received,
        posted,
        threshold=terms.threshold,
        minimum_transfer_amount=terms.minimum_transfer_amount,
        rounding=terms.rounding,
        return_rounding=terms.return_rounding,
        delivery_rounding=terms.delivery_rounding,
    )


# Collateral interest ----------------------------------------------------------------------


def month_key(day: dt.date) -> str:
    """Accrual month of a date, ``YYYY-MM``."""
    return f"{day.year:04d}-{day.month:02d}"


def shift_month(key: str, months: int) -> str:
    """Month ``months`` after ``key`` (before it when negative)."""
    year, month = (int(part) for part in key.split("-"))
    index = year * 12 + (month - 1) + months
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def month_segments(start: dt.date, end: dt.date) -> tuple[tuple[str, dt.date, dt.date], ...]:
    """``[start, end)`` split at month boundaries: ``(month, segment start, segment end)``.

    The night of a date belongs to that date's month.
    """
    segments: list[tuple[str, dt.date, dt.date]] = []
    cursor = start
    while cursor < end:
        following = dt.date(cursor.year + cursor.month // 12, cursor.month % 12 + 1, 1)
        stop = min(end, following)
        segments.append((month_key(cursor), cursor, stop))
        cursor = stop
    return tuple(segments)


def payment_through(payment_date: dt.date, month_offset: int) -> str:
    """Last accrual month paid on a payment date: the month ``month_offset`` before it."""
    return shift_month(month_key(payment_date), -month_offset)


class CollateralInterest:
    """Interest on cash collateral of one contract with one dealer, by accrual month.

    The ledger holds the total accrued and unpaid (``collateral_interest_receivable`` and
    ``collateral_interest_payable`` under the contract key); this account holds its split
    by accrual month, which the ledger cannot, so that a payment covers exactly the months
    it pays. ``reconciliation`` checks the split against the ledger.
    """

    def __init__(self, dealer: str, contract: str) -> None:
        self.dealer = dealer
        self.contract = contract
        self._owed_to_fund: dict[str, float] = {}
        self._owed_by_fund: dict[str, float] = {}

    def accrue(
        self,
        context: StepContext,
        earning: float,
        costing: float,
        annual_rate: float,
    ) -> None:
        """Accrue at the open of a day for the calendar days since the previous business day.

        Args:
            context: The open of the day.
            earning: Cash collateral whose interest is owed to the fund, USD millions.
            costing: Cash collateral whose interest the fund owes, USD millions.
            annual_rate: Interest rate, decimal a year.
        """
        start = context.grid.date_of(context.day - 1)
        entries: list[Entry] = []
        for month, first, last in month_segments(start, context.date):
            amount = interest(earning, annual_rate, first, last) - interest(
                costing, annual_rate, first, last
            )
            if amount == 0.0:
                continue
            entries.extend(
                accrue_collateral_interest(
                    context.day,
                    context.position,
                    self.contract,
                    amount,
                    memo=f"collateral interest accrued for {month}",
                )
            )
            book = self._owed_to_fund if amount > 0.0 else self._owed_by_fund
            book[month] = book.get(month, 0.0) + abs(amount)
        context.post(entries)

    def owed_to_fund(self, through: str | None = None) -> float:
        """Interest owed to the fund for the months up to ``through`` (all by default)."""
        return math.fsum(
            v for m, v in self._owed_to_fund.items() if through is None or m <= through
        )

    def owed_by_fund(self, through: str | None = None) -> float:
        """Interest owed by the fund for the months up to ``through`` (all by default)."""
        return math.fsum(
            v for m, v in self._owed_by_fund.items() if through is None or m <= through
        )

    def settle_owed_to_fund(self, through: str) -> None:
        """Remove the months paid to the fund."""
        self._owed_to_fund = {m: v for m, v in self._owed_to_fund.items() if m > through}

    def settle_owed_by_fund(self, through: str) -> None:
        """Remove the months paid by the fund."""
        self._owed_by_fund = {m: v for m, v in self._owed_by_fund.items() if m > through}

    def clear(self) -> None:
        """Drop every month: the ledger balances have been reclassified at a close-out."""
        self._owed_to_fund.clear()
        self._owed_by_fund.clear()

    def receipt_entries(self, context: StepContext, through: str) -> tuple[Entry, ...]:
        """Cash entry of the interest owed to the fund for the months up to ``through``."""
        amount = self.owed_to_fund(through)
        if amount <= 0.0:
            return ()
        return (
            Entry(
                day=context.day,
                position=context.position,
                category=EntryCategory.COLLATERAL_INTEREST_RECEIVED,
                debit=FREE_CASH,
                credit=Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, self.contract),
                amount=amount,
                contract=self.contract,
                memo=f"collateral interest received through {through}",
            ),
        )

    def payment_obligation(self, component: str, day: int, through: str) -> Obligation | None:
        """Collateral-interest obligation of the fund for the months up to ``through``."""
        amount = self.owed_by_fund(through)
        if amount <= 0.0:
            return None
        payable = Account(AccountType.COLLATERAL_INTEREST_PAYABLE, self.contract)
        return Obligation(
            identifier=obligation_identifier(
                component, ObligationKind.COLLATERAL_INTEREST, day, self.contract
            ),
            day=day,
            kind=ObligationKind.COLLATERAL_INTEREST,
            counterparty=self.dealer,
            amount=amount,
            form=ObligationForm.CASH,
            contract=self.contract,
            settlement=(SettlementLeg(EntryCategory.COLLATERAL_INTEREST_PAID, payable, amount),),
        )

    def reconciliation(self, balances: Mapping[Account, float]) -> tuple[ReconciliationItem, ...]:
        """The split by month against the ledger balances."""
        receivable = Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, self.contract)
        payable = Account(AccountType.COLLATERAL_INTEREST_PAYABLE, self.contract)
        return (
            ReconciliationItem(
                f"collateral_interest_receivable.{self.contract}",
                self.owed_to_fund(),
                balances.get(receivable, 0.0),
                STATE_TOLERANCE,
            ),
            ReconciliationItem(
                f"collateral_interest_payable.{self.contract}",
                self.owed_by_fund(),
                balances.get(payable, 0.0),
                STATE_TOLERANCE,
            ),
        )

    def export(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "dealer": self.dealer,
            "contract": self.contract,
            "owed_to_fund": dict(sorted(self._owed_to_fund.items())),
            "owed_by_fund": dict(sorted(self._owed_by_fund.items())),
        }


# Component ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _InterestReceipt:
    dealer: str
    through: str


def _received(context: StepContext, dealer: str) -> float:
    return context.state.ledger.balance(Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer))


def _posted(context: StepContext, dealer: str) -> float:
    return context.state.ledger.balance(Account(AccountType.VARIATION_MARGIN_POSTED, dealer))


def _clean(balance: float) -> float:
    """A balance with representation residue below 1e-12 set to zero."""
    return balance if balance > 1e-12 else 0.0


def _restricted(agreement: DerivativesAgreement) -> bool:
    return agreement.variation_margin.received_cash_use is ReceivedCashUse.RESTRICTED


class VariationMarginComponent(Component):
    """Variation margin and collateral interest of every derivatives agreement.

    Notifications: the day's calls on the previous close, the fund's payments notified as
    variation-margin obligations, and the collateral-interest payments of the payment date.
    Cash receipts: the dealers' payments and collateral interest owed to the fund. Open:
    collateral-interest accruals.

    Private state: the dealers' payments due at today's cash deadline and the split of
    accrued collateral interest by accrual month; ``export_state`` gives it as plain data.
    The return of received margin held restricted is a transfer leg of the call's
    obligation, so it settles with the call or not at all.

    Terms in force, by dealer: ``value``, ``required_balance``, ``balance`` (``C_k`` as if
    every overdue payment were made), ``call`` (signed, positive when the dealer pays),
    ``payment``, ``receipt``, ``minimum_transfer_amount``, ``rounding``,
    ``received_cash_restricted``, ``terminated`` (on NAV decline or default) and
    ``in_default``.
    """

    def __init__(self, *, name: str = VARIATION_MARGIN) -> None:
        super().__init__(name)
        self._calls: dict[str, MarginTransfer] = {}
        self._receipts: dict[str, MarginTransfer] = {}
        self._interest: dict[str, CollateralInterest] = {}
        self._interest_receipts: list[_InterestReceipt] = []
        self._interest_payments: dict[str, tuple[str, str]] = {}
        self._closed: set[str] = set()

    # Helpers ------------------------------------------------------------------------------

    def _account(self, dealer: str) -> CollateralInterest:
        account = self._interest.get(dealer)
        if account is None:
            account = CollateralInterest(dealer, contract_of(dealer))
            self._interest[dealer] = account
        return account

    def _sync(self, context: StepContext) -> None:
        """Bring the private state up to the shared state: interest payments made, and
        close-outs and dealer defaults whose balances have been reclassified."""
        for identifier, (dealer, through) in tuple(self._interest_payments.items()):
            status = context.book.status(identifier)
            if status is ObligationStatus.PAID:
                self._account(dealer).settle_owed_by_fund(through)
                del self._interest_payments[identifier]
        notices = context.journal.notices
        defaulted = (
            dealer
            for dealer, dates in dealer_defaults(notices).items()
            if dates.default_day <= context.day
        )
        for dealer in (*fixed_close_outs(notices), *defaulted):
            if dealer not in self._closed:
                self._closed.add(dealer)
                self._account(dealer).clear()
                self._receipts.pop(dealer, None)
                self._calls.pop(dealer, None)
                self._interest_receipts = [r for r in self._interest_receipts if r.dealer != dealer]

    def _pro_forma(self, context: StepContext, dealer: str) -> tuple[float, float]:
        """``(R_k, Q_k)`` as if every overdue payment to the dealer were made."""
        received, posted = _received(context, dealer), _posted(context, dealer)
        for obligation in context.book.overdue():
            if obligation.kind is not ObligationKind.VARIATION_MARGIN:
                continue
            if obligation.counterparty != dealer:
                continue
            for leg in obligation.settlement:
                if leg.category is EntryCategory.VARIATION_MARGIN_RETURNED_BY_FUND:
                    received -= leg.amount
                elif leg.category is EntryCategory.VARIATION_MARGIN_POSTED:
                    posted += leg.amount
            for transfer in obligation.transfers:
                received -= transfer.amount
        return _clean(received), _clean(posted)

    # Hooks --------------------------------------------------------------------------------

    def open(self, context: StepContext) -> None:
        """Accrue collateral interest on ``Q_k`` (owed to the fund) and ``R_k`` (owed by
        it) for every agreement not terminated, and with no dealer in default, before
        today."""
        self._sync(context)
        config = context.state.configuration
        ended = closed_dealers(context.journal.notices, context.day - 1)
        for agreement in config.agreements:
            dealer = agreement.dealer_id
            if dealer in ended:
                continue
            rate = context.prior_close.overnight_rate + agreement.variation_margin.interest_spread
            self._account(dealer).accrue(
                context, _posted(context, dealer), _received(context, dealer), rate
            )

    def notifications(self, context: StepContext) -> None:
        """Make the day's calls and notify the fund's payments."""
        self._sync(context)
        config = context.state.configuration
        day = context.day
        ended = closed_dealers(context.journal.notices, day)
        values = context.state.netting_set_values()
        self._calls = {}
        self._receipts = {}
        for agreement in config.agreements:
            dealer = agreement.dealer_id
            if dealer in ended:
                continue
            terms = agreement.variation_margin
            if day == terms.interest_payment.day:
                self._interest_due(context, agreement)
            received, posted = self._pro_forma(context, dealer)
            transfer = call_for(terms, values.get(dealer, 0.0), received, posted)
            self._calls[dealer] = transfer
            if transfer.amount == 0.0:
                continue
            context.give_notice(
                VARIATION_MARGIN,
                CALL,
                (dealer, transfer.signed, transfer.returned, transfer.delivered),
            )
            if transfer.to_fund:
                self._receipts[dealer] = transfer
            else:
                self._notify_payment(context, agreement, transfer)

    def _interest_due(self, context: StepContext, agreement: DerivativesAgreement) -> None:
        terms = agreement.variation_margin
        dealer = agreement.dealer_id
        through = payment_through(terms.interest_payment.date, terms.interest_payment_month_offset)
        account = self._account(dealer)
        obligation = account.payment_obligation(VARIATION_MARGIN, context.day, through)
        if obligation is not None:
            context.add_obligation(obligation)
            self._interest_payments[obligation.identifier] = (dealer, through)
        if account.owed_to_fund(through) > 0.0:
            self._interest_receipts.append(_InterestReceipt(dealer, through))

    def _notify_payment(
        self, context: StepContext, agreement: DerivativesAgreement, transfer: MarginTransfer
    ) -> None:
        """Notify the fund's payment of a call as one variation-margin obligation.

        Cash legs: the return of margin received, when it is usable, and the new delivery.
        When received margin is restricted its return is a transfer leg from restricted
        cash, settled atomically with the cash legs at the call's rank; a call that only
        returns restricted margin is an obligation of that transfer alone, with a cash
        amount of zero.
        """
        dealer = agreement.dealer_id
        restricted = _restricted(agreement)
        legs: list[SettlementLeg] = []
        transfers: list[TransferLeg] = []
        if transfer.returned > 0.0 and not restricted:
            legs.append(
                SettlementLeg(
                    EntryCategory.VARIATION_MARGIN_RETURNED_BY_FUND,
                    Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer),
                    transfer.returned,
                )
            )
        if transfer.returned > 0.0 and restricted:
            transfers.append(
                TransferLeg(
                    EntryCategory.RESTRICTED_MARGIN_RETURNED,
                    Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer),
                    Account(AccountType.RESTRICTED_CASH, dealer),
                    transfer.returned,
                )
            )
        if transfer.delivered > 0.0:
            legs.append(
                SettlementLeg(
                    EntryCategory.VARIATION_MARGIN_POSTED,
                    Account(AccountType.VARIATION_MARGIN_POSTED, dealer),
                    transfer.delivered,
                )
            )
        if not (legs or transfers):
            return
        context.add_obligation(
            Obligation(
                identifier=obligation_identifier(
                    VARIATION_MARGIN, ObligationKind.VARIATION_MARGIN, context.day, dealer
                ),
                day=context.day,
                kind=ObligationKind.VARIATION_MARGIN,
                counterparty=dealer,
                amount=math.fsum(leg.amount for leg in legs),
                form=ObligationForm.CASH,
                contract=contract_of(dealer),
                settlement=tuple(legs),
                transfers=tuple(transfers),
            )
        )

    def receive_at_cutoff(self, context: StepContext) -> None:
        """Receive the dealers' payments early at the cash deadline (same-cutoff netting)."""
        self._sync(context)
        self._receive(context, final=False)

    def cash_receipts(self, context: StepContext) -> None:
        """Receive the dealers' payments and the collateral interest owed to the fund."""
        self._sync(context)
        self._receive(context, final=True)

    def _receive(self, context: StepContext, *, final: bool) -> None:
        config = context.state.configuration
        ended = closed_dealers(context.journal.notices, context.day)
        entries: list[Entry] = []
        for dealer, transfer in tuple(self._receipts.items()):
            agreement = config.agreement(dealer)
            overdue_margin = any(
                obligation.kind is ObligationKind.VARIATION_MARGIN
                for obligation in overdue_to(context.book, dealer)
            )
            if overdue_margin or suspends_payments(agreement.termination, context.book, dealer):
                if final:
                    del self._receipts[dealer]
                    context.record(VARIATION_MARGIN, "dealer_payment_suspended", {"dealer": dealer})
                continue
            entries.extend(self._receipt_entries(context, agreement, transfer))
            del self._receipts[dealer]
        kept: list[_InterestReceipt] = []
        for receipt in self._interest_receipts:
            agreement = config.agreement(receipt.dealer)
            if receipt.dealer in ended or suspends_payments(
                agreement.termination, context.book, receipt.dealer
            ):
                kept.append(receipt)
                continue
            account = self._account(receipt.dealer)
            entries.extend(account.receipt_entries(context, receipt.through))
            account.settle_owed_to_fund(receipt.through)
        self._interest_receipts = kept
        context.post(entries)

    def _receipt_entries(
        self, context: StepContext, agreement: DerivativesAgreement, transfer: MarginTransfer
    ) -> list[Entry]:
        dealer = agreement.dealer_id
        contract = contract_of(dealer)
        entries: list[Entry] = []
        if transfer.returned > 0.0:
            entries.append(
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.VARIATION_MARGIN_RETURNED_TO_FUND,
                    debit=FREE_CASH,
                    credit=Account(AccountType.VARIATION_MARGIN_POSTED, dealer),
                    amount=transfer.returned,
                    contract=contract,
                    memo="variation margin returned to the fund",
                )
            )
        if transfer.delivered > 0.0:
            restricted = _restricted(agreement)
            entries.append(
                Entry(
                    day=context.day,
                    position=context.position,
                    category=(
                        EntryCategory.RESTRICTED_MARGIN_RECEIVED
                        if restricted
                        else EntryCategory.VARIATION_MARGIN_RECEIVED
                    ),
                    debit=(
                        Account(AccountType.RESTRICTED_CASH, dealer) if restricted else FREE_CASH
                    ),
                    credit=Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer),
                    amount=transfer.delivered,
                    contract=contract,
                    memo="variation margin received",
                )
            )
        return entries

    # Decision -----------------------------------------------------------------------------

    def terms_in_force(self, context: StepContext) -> Mapping[str, TermValue]:
        """The day's calls and the agreement terms, by dealer."""
        config = context.state.configuration
        ended = closed_dealers(context.journal.notices, context.day)
        defaulted = {
            dealer
            for dealer, dates in dealer_defaults(context.journal.notices).items()
            if dates.default_day <= context.day
        }
        terms: dict[str, TermValue] = {}
        for agreement in config.agreements:
            dealer = agreement.dealer_id
            vm = agreement.variation_margin
            transfer = self._calls.get(dealer)
            terms[f"terminated.{dealer}"] = dealer in ended
            terms[f"in_default.{dealer}"] = dealer in defaulted
            terms[f"minimum_transfer_amount.{dealer}"] = vm.minimum_transfer_amount
            terms[f"rounding.{dealer}"] = vm.rounding
            terms[f"received_cash_restricted.{dealer}"] = _restricted(agreement)
            if transfer is None:
                for key in ("value", "required_balance", "balance", "call", "payment", "receipt"):
                    terms[f"{key}.{dealer}"] = None
                continue
            terms[f"value.{dealer}"] = transfer.value
            terms[f"required_balance.{dealer}"] = transfer.required
            terms[f"balance.{dealer}"] = transfer.received - transfer.posted
            terms[f"call.{dealer}"] = transfer.signed
            terms[f"payment.{dealer}"] = 0.0 if transfer.to_fund else transfer.amount
            terms[f"receipt.{dealer}"] = transfer.amount if transfer.to_fund else 0.0
        return terms

    # Reconciliation -----------------------------------------------------------------------

    def reconciliation(self, context: StepContext) -> Sequence[ReconciliationItem]:
        """Per open agreement: at most one of ``R_k`` and ``Q_k`` non-zero, restricted cash
        equal to ``R_k`` when received margin is restricted (zero otherwise), and accrued
        collateral interest split by month equal to the ledger."""
        self._sync(context)
        balances = context.state.ledger.balances()
        items: list[ReconciliationItem] = []
        for agreement in context.state.configuration.agreements:
            dealer = agreement.dealer_id
            if dealer in self._closed:
                continue
            received, posted = _received(context, dealer), _posted(context, dealer)
            restricted = balances.get(Account(AccountType.RESTRICTED_CASH, dealer), 0.0)
            items.append(
                ReconciliationItem(
                    f"variation_margin.single_balance.{dealer}",
                    min(received, posted),
                    0.0,
                    STATE_TOLERANCE,
                )
            )
            items.append(
                ReconciliationItem(
                    f"variation_margin.restricted_cash.{dealer}",
                    restricted,
                    received if _restricted(agreement) else 0.0,
                    STATE_TOLERANCE,
                )
            )
            items.extend(self._account(dealer).reconciliation(balances))
        return items

    def export_state(self) -> dict[str, PlainValue]:
        """Private state as plain data."""
        closed: list[PlainValue] = [dealer for dealer in sorted(self._closed)]
        return {
            "calls": {dealer: t.as_record() for dealer, t in sorted(self._calls.items())},
            "receipts": {dealer: t.as_record() for dealer, t in sorted(self._receipts.items())},
            "interest": [account.export() for _, account in sorted(self._interest.items())],
            "interest_receipts": [
                {"dealer": r.dealer, "through": r.through} for r in self._interest_receipts
            ],
            "closed": closed,
        }
