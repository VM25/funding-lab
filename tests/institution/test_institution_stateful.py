"""Rule-based state machines for the ledger and the inventory.

Every rule draws an operation that is valid for the current state, except the rules that
deliberately attempt an invalid one and assert that it is rejected without effect.
"""

from __future__ import annotations

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule
from institution_testing import DEALER_A, DEALER_B, EQUITY_LINE, LINES, opening_entries

from marginbound.institution.accounts import (
    FREE_CASH,
    Account,
    AccountType,
    AttributionCategory,
    pnl_account,
)
from marginbound.institution.inventory import (
    FREE,
    PENDING_SALE,
    REPO_POOL,
    SOLD_AWAITING_DELIVERY,
    STANDBY_POOL,
    Inventory,
    InventoryError,
    Location,
    SaleStage,
    custodian,
)
from marginbound.institution.ledger import (
    NEGATIVE_TOLERANCE,
    RESIDUAL_TOLERANCE,
    Entry,
    EntryCategory,
    Ledger,
    NegativeBalanceError,
)
from marginbound.institution.positions import EventPosition, Moment
from marginbound.institution.postings import (
    coupon_received,
    revalue_netting_set,
    revalue_security,
)

DEALERS = st.sampled_from((DEALER_A, DEALER_B))
SECURITY_LINES = st.sampled_from((*LINES, EQUITY_LINE))
FRACTIONS = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
AMOUNTS = st.floats(min_value=1e-6, max_value=50.0, allow_nan=False)
CHANGES = st.floats(min_value=-5.0, max_value=5.0, allow_nan=False)
POSITIONS = st.sampled_from(tuple(EventPosition))

STATEFUL = settings(max_examples=60, stateful_step_count=40, deadline=None)


class LedgerMachine(RuleBasedStateMachine):
    """Ledger opened with the reference balance sheet and driven by valid entries."""

    def __init__(self) -> None:
        super().__init__()
        self.ledger = Ledger()
        self.day = 0
        self.position = EventPosition.OPEN
        self.checkpoints: list[Moment] = []

    @initialize()
    def open_reference(self) -> None:
        self.ledger.post_all(opening_entries())

    def _entry(
        self, category: EntryCategory, debit: Account, credit: Account, amount: float
    ) -> Entry:
        return Entry(self.day, self.position, category, debit, credit, amount, memo="generated")

    def _post_if_positive(
        self, category: EntryCategory, debit: Account, credit: Account, amount: float
    ) -> None:
        if amount > 0.0:
            self.ledger.post(self._entry(category, debit, credit, amount))

    @rule(position=POSITIONS, next_day=st.booleans())
    def advance(self, position: EventPosition, next_day: bool) -> None:
        if next_day or position < self.position:
            self.day += 1
        self.position = position
        self.checkpoints.append(Moment(self.day, self.position))

    @rule(dealer=DEALERS, fraction=FRACTIONS)
    def post_margin(self, dealer: str, fraction: float) -> None:
        amount = fraction * self.ledger.balance(FREE_CASH)
        posted = Account(AccountType.VARIATION_MARGIN_POSTED, dealer)
        self._post_if_positive(EntryCategory.VARIATION_MARGIN_POSTED, posted, FREE_CASH, amount)

    @rule(dealer=DEALERS, amount=AMOUNTS)
    def receive_margin(self, dealer: str, amount: float) -> None:
        received = Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer)
        self._post_if_positive(EntryCategory.VARIATION_MARGIN_RECEIVED, FREE_CASH, received, amount)

    @rule(dealer=DEALERS, fraction=FRACTIONS)
    def return_margin_to_fund(self, dealer: str, fraction: float) -> None:
        posted = Account(AccountType.VARIATION_MARGIN_POSTED, dealer)
        amount = fraction * self.ledger.balance(posted)
        self._post_if_positive(
            EntryCategory.VARIATION_MARGIN_RETURNED_TO_FUND, FREE_CASH, posted, amount
        )

    @rule(dealer=DEALERS, fraction=FRACTIONS)
    def return_margin_by_fund(self, dealer: str, fraction: float) -> None:
        received = Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer)
        amount = fraction * min(self.ledger.balance(received), self.ledger.balance(FREE_CASH))
        self._post_if_positive(
            EntryCategory.VARIATION_MARGIN_RETURNED_BY_FUND, received, FREE_CASH, amount
        )

    @rule(line=SECURITY_LINES, clean=CHANGES, accrued=CHANGES)
    def revalue_line(self, line: str, clean: float, accrued: float) -> None:
        balance = self.ledger.balance(Account(AccountType.SECURITIES, line))
        clean = max(clean, -0.5 * balance)
        accrued = max(accrued, -0.25 * balance)
        self.ledger.post_all(revalue_security(self.day, self.position, line, clean, accrued))

    @rule(dealer=DEALERS, new_value=st.floats(min_value=-20.0, max_value=20.0))
    def revalue_derivatives(self, dealer: str, new_value: float) -> None:
        previous = self.ledger.balance(
            Account(AccountType.DERIVATIVE_RECEIVABLE, dealer)
        ) - self.ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer))
        self.ledger.post_all(
            revalue_netting_set(self.day, self.position, dealer, previous, new_value)
        )

    @rule(line=SECURITY_LINES, fraction=st.floats(min_value=0.0, max_value=0.05))
    def coupon(self, line: str, fraction: float) -> None:
        amount = fraction * self.ledger.balance(Account(AccountType.SECURITIES, line))
        if amount > 0.0:
            self.ledger.post_all(coupon_received(self.day, self.position, line, amount))

    @rule(amount=st.floats(min_value=1e-6, max_value=0.1))
    def accrue_interest(self, amount: float) -> None:
        payable = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "overnight")
        funding = pnl_account(AttributionCategory.FUNDING_COST)
        self._post_if_positive(EntryCategory.ACCRUAL, funding, payable, amount)

    @rule(fraction=FRACTIONS)
    def pay_interest(self, fraction: float) -> None:
        payable = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "overnight")
        amount = fraction * min(self.ledger.balance(payable), self.ledger.balance(FREE_CASH))
        self._post_if_positive(EntryCategory.REPO_INTEREST_PAID, payable, FREE_CASH, amount)

    @rule(amount=AMOUNTS)
    def borrow_incremental(self, amount: float) -> None:
        borrowing = Account(AccountType.INCREMENTAL_BORROWING)
        self._post_if_positive(EntryCategory.INCREMENTAL_BORROWING, FREE_CASH, borrowing, amount)

    @rule(fraction=FRACTIONS)
    def repay_incremental(self, fraction: float) -> None:
        borrowing = Account(AccountType.INCREMENTAL_BORROWING)
        amount = fraction * min(self.ledger.balance(borrowing), self.ledger.balance(FREE_CASH))
        self._post_if_positive(
            EntryCategory.INCREMENTAL_PRINCIPAL_REPAID, borrowing, FREE_CASH, amount
        )

    @rule(line=SECURITY_LINES, fraction=FRACTIONS, cost_rate=st.floats(0.0, 0.01))
    def sell_and_settle(self, line: str, fraction: float, cost_rate: float) -> None:
        securities = Account(AccountType.SECURITIES, line)
        receivable = Account(AccountType.SALE_RECEIVABLE, line)
        cost_payable = Account(AccountType.SALE_COST_PAYABLE, line)
        value = fraction * self.ledger.balance(securities)
        if value <= 0.0:
            return
        cost = cost_rate * value
        entries = [self._entry(EntryCategory.DERECOGNITION, receivable, securities, value)]
        if cost > 0.0:
            transaction = pnl_account(AttributionCategory.TRANSACTION_COST)
            entries.append(self._entry(EntryCategory.RECOGNITION, transaction, cost_payable, cost))
        entries.append(self._entry(EntryCategory.SALE_SETTLEMENT, FREE_CASH, receivable, value))
        if cost > 0.0:
            entries.append(self._entry(EntryCategory.SALE_COST_PAID, cost_payable, FREE_CASH, cost))
        self.ledger.post_all(entries)

    @rule(dealer=DEALERS, excess=st.floats(min_value=1e-9, max_value=10.0))
    def overdraw_is_rejected(self, dealer: str, excess: float) -> None:
        before = (dict(self.ledger.balances()), len(self.ledger.entries))
        amount = self.ledger.balance(FREE_CASH) + excess
        posted = Account(AccountType.VARIATION_MARGIN_POSTED, dealer)
        try:
            self.ledger.post(
                self._entry(EntryCategory.VARIATION_MARGIN_POSTED, posted, FREE_CASH, amount)
            )
        except NegativeBalanceError:
            pass
        else:
            raise AssertionError("an overdraft of free cash was accepted")
        assert (dict(self.ledger.balances()), len(self.ledger.entries)) == before

    @invariant()
    def nav_reconciles(self) -> None:
        result = self.ledger.reconcile()
        assert abs(result.residual) <= RESIDUAL_TOLERANCE, result
        assert result.within_tolerance

    @invariant()
    def cash_identity_holds(self) -> None:
        assert self.ledger.cash_identity().within_tolerance
        for since in self.checkpoints[-3:]:
            assert self.ledger.cash_identity(since).within_tolerance

    @invariant()
    def balances_respect_floors(self) -> None:
        assert self.ledger.negative_balances() == ()
        assert self.ledger.balance(FREE_CASH) >= -NEGATIVE_TOLERANCE

    @invariant()
    def derivative_receivable_and_payable_exclusive(self) -> None:
        for dealer in (DEALER_A, DEALER_B):
            receivable = self.ledger.balance(Account(AccountType.DERIVATIVE_RECEIVABLE, dealer))
            payable = self.ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer))
            assert min(receivable, payable) <= 1e-12


LedgerMachine.TestCase.settings = STATEFUL
TestLedgerMachine = LedgerMachine.TestCase


HOLDING = (FREE, REPO_POOL, STANDBY_POOL, custodian(DEALER_A), custodian(DEALER_B))
HOLDINGS = st.sampled_from(HOLDING)
POOLS = st.sampled_from((REPO_POOL, STANDBY_POOL))
QUANTITIES = st.floats(min_value=1e-6, max_value=30.0, allow_nan=False)


class InventoryMachine(RuleBasedStateMachine):
    """Inventory driven by valid operations, tracked against independent totals."""

    def __init__(self) -> None:
        super().__init__()
        self.inventory = Inventory()
        self.day = 0
        self.position = EventPosition.OPEN
        self.totals: dict[str, float] = {}

    def _moment(self) -> tuple[int, EventPosition]:
        return (self.day, self.position)

    @rule(position=POSITIONS, next_day=st.booleans())
    def advance(self, position: EventPosition, next_day: bool) -> None:
        if next_day or position < self.position:
            self.day += 1
        self.position = position

    @rule(line=SECURITY_LINES, quantity=QUANTITIES, location=HOLDINGS)
    def receive(self, line: str, quantity: float, location: Location) -> None:
        self.inventory.receive(*self._moment(), line, quantity, location, "received")
        self.totals[line] = self.totals.get(line, 0.0) + quantity

    @rule(line=SECURITY_LINES, fraction=FRACTIONS, source=HOLDINGS, destination=HOLDINGS)
    def move(self, line: str, fraction: float, source: Location, destination: Location) -> None:
        quantity = fraction * self.inventory.unflagged(line, source)
        if quantity > 0.0 and source != destination:
            self.inventory.move(*self._moment(), line, quantity, source, destination, "moved")

    @rule(line=SECURITY_LINES, fraction=FRACTIONS)
    def reserve(self, line: str, fraction: float) -> None:
        quantity = fraction * self.inventory.free(line)
        if quantity > 0.0:
            self.inventory.reserve_for_sale(*self._moment(), line, quantity, "sale accepted")

    @rule(line=SECURITY_LINES, fraction=FRACTIONS, pool=POOLS)
    def flag(self, line: str, fraction: float, pool: Location) -> None:
        quantity = fraction * self.inventory.unflagged(line, pool)
        if quantity > 0.0:
            self.inventory.flag_sold(*self._moment(), line, quantity, pool, "unwind accepted")

    @rule(line=SECURITY_LINES, fraction=FRACTIONS)
    def execute_pending(self, line: str, fraction: float) -> None:
        quantity = fraction * self.inventory.at(line, PENDING_SALE)
        if quantity > 0.0:
            self.inventory.execute_sale(*self._moment(), line, quantity, PENDING_SALE, "executed")

    @rule(line=SECURITY_LINES, fraction=FRACTIONS, pool=POOLS)
    def execute_pool(self, line: str, fraction: float, pool: Location) -> None:
        quantity = fraction * self.inventory.flagged(line, pool, SaleStage.ACCEPTED)
        if quantity > 0.0:
            self.inventory.execute_sale(*self._moment(), line, quantity, pool, "executed")

    @rule(line=SECURITY_LINES, fraction=FRACTIONS)
    def deliver_sold(self, line: str, fraction: float) -> None:
        quantity = fraction * self.inventory.at(line, SOLD_AWAITING_DELIVERY)
        if quantity > 0.0:
            self.inventory.deliver(
                *self._moment(), line, quantity, SOLD_AWAITING_DELIVERY, "settled"
            )
            self.totals[line] -= quantity

    @rule(line=SECURITY_LINES, fraction=FRACTIONS, pool=POOLS)
    def deliver_unwound(self, line: str, fraction: float, pool: Location) -> None:
        quantity = fraction * self.inventory.flagged(line, pool, SaleStage.EXECUTED)
        if quantity > 0.0:
            self.inventory.deliver(*self._moment(), line, quantity, pool, "unwind settled")
            self.totals[line] -= quantity

    @rule(line=SECURITY_LINES, pool=POOLS, excess=st.floats(min_value=1e-9, max_value=5.0))
    def flagged_release_is_rejected(self, line: str, pool: Location, excess: float) -> None:
        before = (dict(self.inventory.holdings()), dict(self.inventory.flags()))
        quantity = self.inventory.unflagged(line, pool) + excess
        try:
            self.inventory.move(*self._moment(), line, quantity, pool, FREE, "release")
        except InventoryError:
            pass
        else:
            raise AssertionError("a release beyond the unflagged quantity was accepted")
        assert (dict(self.inventory.holdings()), dict(self.inventory.flags())) == before

    @invariant()
    def non_negative_and_conserved(self) -> None:
        check = self.inventory.check()
        assert check.passed, check
        for line, total in self.totals.items():
            assert abs(self.inventory.total(line) - total) <= 1e-9

    @invariant()
    def valued_within_total(self) -> None:
        for line in self.inventory.lines():
            valued = self.inventory.valued(line)
            assert -1e-9 <= valued <= self.inventory.total(line) + 1e-9


InventoryMachine.TestCase.settings = STATEFUL
TestInventoryMachine = InventoryMachine.TestCase
