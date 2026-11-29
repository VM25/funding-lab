"""Hand-calculated ledger cases. Amounts in USD millions; tolerance 1e-9."""

from __future__ import annotations

import pytest
from institution_testing import (
    DEALER_A,
    DEALER_B,
    REFERENCE_ASSETS,
    opening_entries,
    reference_inventory,
    reference_ledger,
    securities,
)

from marginbound.institution.accounts import (
    FREE_CASH,
    OPENING_EQUITY,
    Account,
    AccountType,
    AttributionCategory,
    pnl_account,
)
from marginbound.institution.inventory import FREE, REPO_POOL
from marginbound.institution.ledger import (
    NEGATIVE_TOLERANCE,
    Entry,
    EntryCategory,
    EntryError,
    Ledger,
    NegativeBalanceError,
    ReconciliationError,
    SequenceError,
)
from marginbound.institution.positions import EventPosition, Moment, OrderingError
from marginbound.institution.postings import (
    book_coupon_receivable,
    coupon_received,
    opening_balance,
    revalue_netting_set,
    revalue_security,
    settle_coupon_receivable,
)

TOL = 1e-9
CLOSE = EventPosition.CLOSE
CASH_DEADLINE = EventPosition.CASH_DEADLINE
POSTED_A = Account(AccountType.VARIATION_MARGIN_POSTED, DEALER_A)
RECEIVED_B = Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_B)


def _entry(
    category: EntryCategory,
    debit: Account,
    credit: Account,
    amount: float,
    day: int = 1,
    position: EventPosition = CASH_DEADLINE,
) -> Entry:
    return Entry(day, position, category, debit, credit, amount, contract=None, memo="case")


def test_opening_reference_balance_sheet() -> None:
    """Cash 10 + notes 30 + 40 + 20 + equities 40 = assets 140; repo 16 + 12 + 12 = 40;
    NAV 140 - 40 = 100 = opening equity; residual 0."""
    ledger = reference_ledger()
    result = ledger.reconcile()
    assert result.assets == pytest.approx(140.0, abs=TOL)
    assert result.liabilities == pytest.approx(40.0, abs=TOL)
    assert result.nav == pytest.approx(100.0, abs=TOL)
    assert result.equity == pytest.approx(100.0, abs=TOL)
    assert abs(result.residual) <= TOL
    assert ledger.balance(OPENING_EQUITY) == pytest.approx(100.0, abs=TOL)
    assert ledger.verify() == result
    identity = ledger.cash_identity()
    assert identity.opening_free_cash == 0.0
    assert identity.closing_free_cash == pytest.approx(10.0, abs=TOL)
    assert dict(identity.flows) == {EntryCategory.OPENING_BALANCE: pytest.approx(10.0)}


def test_variation_margin_posting_leaves_nav_unchanged() -> None:
    """Posting 3.00 to Dealer A: cash 10 - 3 = 7, margin posted 0 + 3 = 3; NAV stays 100."""
    ledger = reference_ledger()
    ledger.post(_entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 3.0))
    assert ledger.balance(FREE_CASH) == pytest.approx(7.0, abs=TOL)
    assert ledger.balance(POSTED_A) == pytest.approx(3.0, abs=TOL)
    assert ledger.nav() == pytest.approx(100.0, abs=TOL)
    identity = ledger.cash_identity(Moment(1, EventPosition.OPEN))
    assert identity.opening_free_cash == pytest.approx(10.0, abs=TOL)
    assert identity.flows[EntryCategory.VARIATION_MARGIN_POSTED] == pytest.approx(-3.0)
    assert identity.within_tolerance


def test_variation_margin_received_raises_cash_and_liability_equally() -> None:
    """Receiving 1.00 from Dealer B: cash 10 + 1 = 11, liability R_B 0 + 1 = 1; assets
    141, liabilities 41, NAV 100."""
    ledger = reference_ledger()
    ledger.post(_entry(EntryCategory.VARIATION_MARGIN_RECEIVED, FREE_CASH, RECEIVED_B, 1.0))
    result = ledger.reconcile()
    assert ledger.balance(FREE_CASH) == pytest.approx(11.0, abs=TOL)
    assert ledger.balance(RECEIVED_B) == pytest.approx(1.0, abs=TOL)
    assert result.assets == pytest.approx(141.0, abs=TOL)
    assert result.liabilities == pytest.approx(41.0, abs=TOL)
    assert result.nav == pytest.approx(100.0, abs=TOL)
    assert result.within_tolerance


def test_derivative_sign_change_moves_value_from_receivable_to_payable() -> None:
    """Day 1: 0 -> +2.00, receivable 2.00, P&L +2.00. Day 2: +2.00 -> -1.50, receivable
    2.00 - 2.00 = 0, payable 0 + 1.50 = 1.50, P&L -2.00 - 1.50 = -3.50; NAV 100 + 2 - 3.5
    = 98.50."""
    ledger = reference_ledger()
    ledger.post_all(revalue_netting_set(1, CLOSE, DEALER_A, 0.0, 2.0))
    ledger.post_all(revalue_netting_set(2, CLOSE, DEALER_A, 2.0, -1.5))
    receivable = Account(AccountType.DERIVATIVE_RECEIVABLE, DEALER_A)
    payable = Account(AccountType.DERIVATIVE_PAYABLE, DEALER_A)
    assert ledger.balance(receivable) == pytest.approx(0.0, abs=TOL)
    assert ledger.balance(payable) == pytest.approx(1.5, abs=TOL)
    day_two = ledger.attribution(2)
    assert day_two[AttributionCategory.DERIVATIVE_VALUE] == pytest.approx(-3.5, abs=TOL)
    assert sum(day_two.values()) == pytest.approx(-3.5, abs=TOL)
    assert ledger.attribution(1)[AttributionCategory.DERIVATIVE_VALUE] == pytest.approx(2.0)
    assert ledger.nav() == pytest.approx(98.5, abs=TOL)
    assert ledger.reconcile().within_tolerance


def test_coupon_with_matching_fall_in_accrued_interest_leaves_nav_unchanged() -> None:
    """Coupon 0.725 on T5: cash 10 + 0.725 = 10.725; T5 40 - 0.725 = 39.275; NAV 100.
    Attribution: coupons +0.725, accrued interest -0.725, total 0."""
    ledger = reference_ledger()
    ledger.post_all(coupon_received(10, EventPosition.SECURITIES_INFLOWS, "T5", 0.725))
    assert ledger.balance(FREE_CASH) == pytest.approx(10.725, abs=TOL)
    assert ledger.balance(securities("T5")) == pytest.approx(39.275, abs=TOL)
    assert ledger.nav() == pytest.approx(100.0, abs=TOL)
    day = ledger.attribution(10)
    assert day[AttributionCategory.COUPONS] == pytest.approx(0.725, abs=TOL)
    assert day[AttributionCategory.ACCRUED_INTEREST] == pytest.approx(-0.725, abs=TOL)
    assert sum(day.values()) == pytest.approx(0.0, abs=TOL)
    assert ledger.cash_identity(Moment(10, EventPosition.OPEN)).flows == {
        EntryCategory.COUPON_RECEIVED: pytest.approx(0.725)
    }


def test_coupon_day_attribution_sums_to_dirty_change_plus_coupon() -> None:
    """Prior close: dirty 40.00 = clean 39.30 + accrued 0.70. Coupon 0.725 paid: carrying
    value 39.275 with carrying accrued 0.70 - 0.725 = -0.025. Close: clean 39.40, accrued
    0.004; clean change +0.10, accrued change 0.004 + 0.025 = +0.029. Attribution:
    clean 0.10, accrued -0.725 + 0.029 = -0.696, coupons 0.725; total 0.129 = dirty change
    (39.404 - 40.00 = -0.596) + coupon 0.725."""
    ledger = reference_ledger()
    ledger.post_all(coupon_received(10, EventPosition.SECURITIES_INFLOWS, "T5", 0.725))
    ledger.post_all(revalue_security(10, CLOSE, "T5", 0.10, 0.029))
    day = ledger.attribution(10)
    assert day[AttributionCategory.CLEAN_PRICE] == pytest.approx(0.10, abs=TOL)
    assert day[AttributionCategory.ACCRUED_INTEREST] == pytest.approx(-0.696, abs=TOL)
    assert day[AttributionCategory.COUPONS] == pytest.approx(0.725, abs=TOL)
    assert ledger.balance(securities("T5")) == pytest.approx(39.404, abs=TOL)
    assert ledger.nav() - 100.0 == pytest.approx(sum(day.values()), abs=TOL)
    assert ledger.nav() == pytest.approx(100.129, abs=TOL)


def test_security_revaluation_splits_clean_and_accrued() -> None:
    """T10: clean -0.30, accrued +0.01: T10 20 - 0.29 = 19.71; NAV 99.71. The rising
    accrued leg is posted before the falling clean leg."""
    ledger = reference_ledger()
    entries = revalue_security(1, CLOSE, "T10", -0.30, 0.01)
    assert [e.amount for e in entries] == [0.01, 0.30]
    assert [e.memo for e in entries] == ["change in accrued interest", "clean-price change"]
    ledger.post_all(entries)
    assert ledger.balance(securities("T10")) == pytest.approx(19.71, abs=TOL)
    day = ledger.attribution(1)
    assert day[AttributionCategory.CLEAN_PRICE] == pytest.approx(-0.30, abs=TOL)
    assert day[AttributionCategory.ACCRUED_INTEREST] == pytest.approx(0.01, abs=TOL)
    assert ledger.nav() == pytest.approx(99.71, abs=TOL)
    assert revalue_security(1, CLOSE, "T10", 0.0, 0.0) == ()


def test_coupon_receivable_booked_and_settled() -> None:
    """T5 sold across the coupon date: 0.70 of its mark moves to a coupon receivable (NAV
    unchanged). Coupon 0.725 paid: receivable 0.70 + 0.025 = 0.725, then 0; cash +0.725;
    accrued interest +0.025; NAV 100.025."""
    ledger = reference_ledger()
    ledger.post_all(book_coupon_receivable(9, CLOSE, "T5", 0.70))
    receivable = Account(AccountType.COUPON_RECEIVABLE, "T5")
    assert ledger.balance(receivable) == pytest.approx(0.70, abs=TOL)
    assert ledger.nav() == pytest.approx(100.0, abs=TOL)
    ledger.post_all(
        settle_coupon_receivable(10, EventPosition.SECURITIES_INFLOWS, "T5", 0.70, 0.725)
    )
    assert ledger.balance(receivable) == pytest.approx(0.0, abs=TOL)
    assert ledger.balance(FREE_CASH) == pytest.approx(10.725, abs=TOL)
    assert ledger.attribution(10)[AttributionCategory.ACCRUED_INTEREST] == pytest.approx(0.025)
    assert ledger.nav() == pytest.approx(100.025, abs=TOL)


def test_coupon_receivable_settled_below_carried_value() -> None:
    """Carried 0.75, coupon 0.725: accrued -0.025 first, then the cash; receivable 0."""
    ledger = reference_ledger()
    ledger.post_all(book_coupon_receivable(9, CLOSE, "T5", 0.75))
    ledger.post_all(
        settle_coupon_receivable(10, EventPosition.SECURITIES_INFLOWS, "T5", 0.75, 0.725)
    )
    assert ledger.balance(Account(AccountType.COUPON_RECEIVABLE, "T5")) == pytest.approx(0.0)
    assert ledger.attribution(10)[AttributionCategory.ACCRUED_INTEREST] == pytest.approx(-0.025)


def test_sale_execution_and_settlement() -> None:
    """Sell T2 worth 10.00 at the close of day 3, cost 0.015% = 0.0015: securities -10,
    receivable +10, cost payable +0.0015, NAV 99.9985. Day 4 at 6a: cash +10 gross, cost
    paid 0.0015; cash 19.9985. Identity: 10 - 0.0015 = 9.9985."""
    ledger = reference_ledger()
    receivable = Account(AccountType.SALE_RECEIVABLE, "T2")
    cost = Account(AccountType.SALE_COST_PAYABLE, "T2")
    ledger.post_all(
        (
            _entry(EntryCategory.DERECOGNITION, receivable, securities("T2"), 10.0, 3, CLOSE),
            _entry(
                EntryCategory.RECOGNITION,
                pnl_account(AttributionCategory.TRANSACTION_COST),
                cost,
                0.0015,
                3,
                CLOSE,
            ),
        )
    )
    assert ledger.nav() == pytest.approx(99.9985, abs=TOL)
    assert ledger.attribution(3)[AttributionCategory.TRANSACTION_COST] == pytest.approx(-0.0015)
    inflows = EventPosition.SECURITIES_INFLOWS
    ledger.post_all(
        (
            _entry(EntryCategory.SALE_SETTLEMENT, FREE_CASH, receivable, 10.0, 4, inflows),
            _entry(EntryCategory.SALE_COST_PAID, cost, FREE_CASH, 0.0015, 4, inflows),
        )
    )
    assert ledger.balance(FREE_CASH) == pytest.approx(19.9985, abs=TOL)
    assert ledger.balance(receivable) == pytest.approx(0.0, abs=TOL)
    assert ledger.balance(cost) == pytest.approx(0.0, abs=TOL)
    identity = ledger.cash_identity(Moment(4, EventPosition.OPEN))
    assert identity.closing_free_cash - identity.opening_free_cash == pytest.approx(9.9985)
    assert identity.within_tolerance
    assert ledger.verify().within_tolerance


def test_pledging_and_releasing_change_no_ledger_balance() -> None:
    """Pledge 5 of free T5 to the repo pool, release 2.895 of T10: every balance and NAV
    unchanged."""
    ledger = reference_ledger()
    inventory = reference_inventory()
    before = dict(ledger.balances())
    decision = EventPosition.DECISION
    inventory.move(1, decision, "T5", 5.0, FREE, REPO_POOL, "pledge")
    inventory.move(1, decision, "T10", 2.895, REPO_POOL, FREE, "release of excess")
    assert dict(ledger.balances()) == before
    assert ledger.nav() == pytest.approx(100.0, abs=TOL)
    assert inventory.at("T5", REPO_POOL) == pytest.approx(30.0)
    assert inventory.free("T10") == pytest.approx(2.895)


def test_entry_making_free_cash_negative_raises_and_leaves_ledger_unchanged() -> None:
    """Cash 10; posting 10.50 of margin would leave -0.50: rejected, never clipped."""
    ledger = reference_ledger()
    before = (dict(ledger.balances()), ledger.entries)
    with pytest.raises(NegativeBalanceError) as raised:
        ledger.post(_entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 10.5))
    assert raised.value.account == FREE_CASH
    assert raised.value.balance == pytest.approx(-0.5)
    assert (dict(ledger.balances()), ledger.entries) == before


def test_negative_tolerance_boundary() -> None:
    """Exactly the cash balance is accepted; a shortfall above 1e-12 is not."""
    ledger = reference_ledger()
    with pytest.raises(NegativeBalanceError):
        ledger.post(
            _entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 10.0 + 1e-11)
        )
    ledger.post(_entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 10.0))
    assert ledger.balance(FREE_CASH) >= -NEGATIVE_TOLERANCE


def test_post_all_is_atomic() -> None:
    """A batch whose second entry overdraws cash posts nothing."""
    ledger = reference_ledger()
    count = len(ledger.entries)
    with pytest.raises(NegativeBalanceError):
        ledger.post_all(
            (
                _entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 6.0),
                _entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 6.0),
            )
        )
    assert len(ledger.entries) == count
    assert ledger.balance(FREE_CASH) == pytest.approx(10.0)


def test_liability_cannot_be_overpaid() -> None:
    """Repaying 13 of a 12 term tranche is rejected."""
    ledger = reference_ledger()
    ledger.post(
        _entry(
            EntryCategory.VARIATION_MARGIN_RECEIVED,
            FREE_CASH,
            RECEIVED_B,
            5.0,
            1,
            EventPosition.CASH_DEADLINE,
        )
    )
    term = Account(AccountType.REPO_PRINCIPAL, "term_1")
    with pytest.raises(NegativeBalanceError):
        ledger.post(
            _entry(EntryCategory.REPO_PRINCIPAL_REPAID, term, FREE_CASH, 13.0, 2, EventPosition(9))
        )


def test_entries_out_of_order_are_rejected() -> None:
    ledger = reference_ledger()
    ledger.post(_entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 1.0, 2))
    with pytest.raises(OrderingError):
        ledger.post(_entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 1.0, 1))


def test_opening_balance_after_operating_entry_is_rejected() -> None:
    ledger = reference_ledger()
    ledger.post(_entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 1.0))
    with pytest.raises(SequenceError):
        ledger.post_all(opening_balance(Account(AccountType.FREE_CASH), 1.0, day=2))


@pytest.mark.parametrize(
    ("category", "debit", "credit"),
    [
        (EntryCategory.VARIATION_MARGIN_POSTED, FREE_CASH, POSTED_A),
        (EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, securities("T5")),
        (EntryCategory.REVALUATION, FREE_CASH, pnl_account(AttributionCategory.CLEAN_PRICE)),
        (EntryCategory.REVALUATION, securities("T5"), POSTED_A),
        (EntryCategory.RECLASSIFICATION, POSTED_A, OPENING_EQUITY),
        (EntryCategory.NON_CASH_SETTLEMENT, pnl_account(AttributionCategory.COUPONS), POSTED_A),
        (EntryCategory.OPENING_BALANCE, FREE_CASH, POSTED_A),
        (
            EntryCategory.RESTRICTED_MARGIN_RECEIVED,
            FREE_CASH,
            Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A),
        ),
        (EntryCategory.COUPON_RECEIVED, FREE_CASH, POSTED_A),
    ],
)
def test_accounts_must_fit_the_category(
    category: EntryCategory, debit: Account, credit: Account
) -> None:
    with pytest.raises(EntryError):
        _entry(category, debit, credit, 1.0)


@pytest.mark.parametrize("amount", [0.0, -1.0, float("nan"), float("inf")])
def test_amount_must_be_strictly_positive_and_finite(amount: float) -> None:
    with pytest.raises(EntryError):
        _entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, amount)


def test_restricted_margin_never_enters_free_cash() -> None:
    """Restricted receipt of 2.00 from Dealer A: restricted cash 2, R_A 2, free cash 10.
    Later 0.80 is returned from restricted cash (R_A 1.20) and 1.20 becomes free: free cash
    10 + 1.20 = 11.20, restricted 2 - 0.80 - 1.20 = 0, R_A stays 1.20; NAV 100."""
    ledger = reference_ledger()
    restricted = Account(AccountType.RESTRICTED_CASH, DEALER_A)
    received = Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A)
    ledger.post(_entry(EntryCategory.RESTRICTED_MARGIN_RECEIVED, restricted, received, 2.0))
    assert ledger.balance(FREE_CASH) == pytest.approx(10.0)
    assert ledger.cash_identity(Moment(1, EventPosition.OPEN)).flows == {}
    ledger.post_all(
        (
            _entry(EntryCategory.RESTRICTED_MARGIN_RETURNED, received, restricted, 0.8, 5),
            _entry(EntryCategory.RESTRICTED_MARGIN_RELEASED, FREE_CASH, restricted, 1.2, 5),
        )
    )
    assert ledger.balance(FREE_CASH) == pytest.approx(11.2)
    assert ledger.balance(restricted) == pytest.approx(0.0)
    assert ledger.balance(received) == pytest.approx(1.2)
    assert ledger.cash_identity(Moment(5, EventPosition.OPEN)).flows == {
        EntryCategory.RESTRICTED_MARGIN_RELEASED: pytest.approx(1.2)
    }
    assert ledger.verify().nav == pytest.approx(100.0)


def test_cash_identity_detects_inconsistent_history() -> None:
    """The identity uses category directions; it agrees with account sides on every
    valid history, here a multi-day sequence."""
    ledger = reference_ledger()
    ledger.post(_entry(EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 2.0, 1))
    ledger.post(_entry(EntryCategory.VARIATION_MARGIN_RECEIVED, FREE_CASH, RECEIVED_B, 1.0, 2))
    ledger.post(
        _entry(EntryCategory.VARIATION_MARGIN_RETURNED_TO_FUND, FREE_CASH, POSTED_A, 2.0, 3)
    )
    identity = ledger.cash_identity(Moment(2, EventPosition.OPEN))
    assert identity.opening_free_cash == pytest.approx(8.0)
    assert identity.closing_free_cash == pytest.approx(11.0)
    assert identity.within_tolerance
    assert ledger.balance(POSTED_A) == pytest.approx(0.0)


def test_entry_log_is_immutable_and_exports_plain_data() -> None:
    ledger = reference_ledger()
    log = ledger.entries
    assert isinstance(log, tuple)
    assert len(log) == len(opening_entries())
    records = ledger.export_entries()
    first = records[0]
    assert first["category"] == "opening_balance"
    assert first["step"] == "1"
    assert first["debit_type"] == "free_cash"
    assert first["amount"] == 10.0
    records.clear()
    assert len(ledger.entries) == len(log)
    with pytest.raises(AttributeError):
        log[0].amount = 1.0  # type: ignore[misc]


def test_verify_raises_on_residual() -> None:
    """A ledger built only from balanced entries always verifies; an unbalanced state is
    constructed directly to exercise the error."""
    ledger = Ledger()
    ledger.post_all(opening_entries())
    ledger._balances[FREE_CASH] += 1.0
    with pytest.raises(ReconciliationError):
        ledger.verify()


def test_opening_balance_helper_sides() -> None:
    """Asset debited against opening equity; liability and contra credited."""
    (asset,) = opening_balance(securities("T5"), 40.0)
    assert (asset.debit, asset.credit) == (securities("T5"), OPENING_EQUITY)
    repo = Account(AccountType.REPO_PRINCIPAL, "overnight")
    (liability,) = opening_balance(repo, 16.0)
    assert (liability.debit, liability.credit) == (OPENING_EQUITY, repo)
    assert opening_balance(repo, 0.0) == ()
    with pytest.raises(EntryError):
        opening_balance(repo, -1.0)
    with pytest.raises(EntryError):
        opening_balance(OPENING_EQUITY, 1.0)
    assert sum(REFERENCE_ASSETS.values()) == pytest.approx(140.0)
