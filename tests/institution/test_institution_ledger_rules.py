"""Balance floors, opening-balance sides, revaluation order, input validation and the
package interface of the ledger. Amounts in USD millions; tolerance 1e-9."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from institution_testing import DEALER_A, reference_inventory, reference_ledger, securities

import marginbound.institution as institution
from marginbound.institution import postings
from marginbound.institution.accounts import (
    FREE_CASH,
    OPENING_EQUITY,
    Account,
    AccountClass,
    AccountError,
    AccountType,
    AttributionCategory,
    KeyKind,
    pnl_account,
)
from marginbound.institution.inventory import FREE, InventoryError, LocationError, custodian
from marginbound.institution.ledger import (
    NEGATIVE_TOLERANCE,
    Entry,
    EntryCategory,
    EntryError,
    Ledger,
    LedgerError,
    NegativeBalanceError,
)
from marginbound.institution.positions import EventPosition, Moment, MomentError, order_key
from marginbound.institution.postings import (
    coupon_received,
    opening_balance,
    revalue_netting_set,
    revalue_security,
)

TOL = 1e-9
RHO_R = 0.40
OPEN = EventPosition.OPEN
CLOSE = EventPosition.CLOSE
CASH_DEADLINE = EventPosition.CASH_DEADLINE
TERMINATION = EventPosition.DEFAULT_AND_TERMINATION
CLAIM_A = Account(AccountType.CLAIM_ON_ESTATE, DEALER_A)
ALLOWANCE_A = Account(AccountType.LOSS_ALLOWANCE, DEALER_A)
POSTED_A = Account(AccountType.VARIATION_MARGIN_POSTED, DEALER_A)
PAYABLE_A = Account(AccountType.DERIVATIVE_PAYABLE, DEALER_A)
CLOSE_OUT_A = Account(AccountType.CLOSE_OUT_PAYABLE, DEALER_A)
BALANCE_SHEET_TYPES = tuple(kind for kind in AccountType if kind.is_balance_sheet)


def _entry(
    day: int,
    position: EventPosition,
    category: EntryCategory,
    debit: Account,
    credit: Account,
    amount: float,
) -> Entry:
    return Entry(day, position, category, debit, credit, amount, memo="case")


def _account_of(kind: AccountType) -> Account:
    return Account(kind, None if kind.key_kind is KeyKind.NONE else "k")


# Signed claim on the estate


def test_only_the_estate_claim_is_signed() -> None:
    signed = [kind for kind in AccountType if kind.is_signed]
    assert signed == [AccountType.CLAIM_ON_ESTATE]
    assert AccountType.CLAIM_ON_ESTATE.account_class is AccountClass.ASSET


def test_negative_estate_claim_of_fund_payable_case() -> None:
    """Fund payable case: RC = -1.50, R = 0, Q = 0.90, so N = -1.50 - 0 + 0.90 = -0.60.

    Day 1: netting set 0 -> -1.50 at the close (payable 1.50, NAV 98.50); 0.90 posted at
    the cash deadline (cash 9.10). Day 2, open of tau: payable 1.50 and Q 0.90 reclassified
    into the claim: 0 - 1.50 = -1.50, then -1.50 + 0.90 = -0.60; allowance
    (1 - 0.40) * max(-0.60, 0) = 0; NAV 98.50. Day 3, close of t_x: close-out payable 0.60
    recognised against the claim (-0.60 + 0.60 = 0). Day 4, cash deadline: 0.60 paid; cash
    9.10 - 0.60 = 8.50; NAV 98.50 throughout."""
    ledger = reference_ledger()
    ledger.post_all(revalue_netting_set(1, CLOSE, DEALER_A, 0.0, -1.5))
    ledger.post(
        _entry(1, CASH_DEADLINE, EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 0.9)
    )
    assert ledger.nav() == pytest.approx(98.5, abs=TOL)

    reclass = EntryCategory.RECLASSIFICATION
    ledger.post_all(
        (
            _entry(2, TERMINATION, reclass, PAYABLE_A, CLAIM_A, 1.5),
            _entry(2, TERMINATION, reclass, CLAIM_A, POSTED_A, 0.9),
        )
    )
    claim = ledger.balance(CLAIM_A)
    assert claim == pytest.approx(-0.60, abs=TOL)
    assert ledger.balance(PAYABLE_A) == pytest.approx(0.0, abs=TOL)
    assert ledger.balance(POSTED_A) == pytest.approx(0.0, abs=TOL)
    assert (1.0 - RHO_R) * max(claim, 0.0) == 0.0
    assert ledger.balance(ALLOWANCE_A) == 0.0
    assert ledger.negative_balances() == ()
    assert ledger.verify().nav == pytest.approx(98.5, abs=TOL)

    ledger.post(_entry(3, CLOSE, EntryCategory.RECOGNITION, CLAIM_A, CLOSE_OUT_A, 0.6))
    assert ledger.balance(CLAIM_A) == pytest.approx(0.0, abs=TOL)
    assert ledger.balance(CLOSE_OUT_A) == pytest.approx(0.60, abs=TOL)
    ledger.post(_entry(4, CASH_DEADLINE, EntryCategory.CLOSE_OUT_PAID, CLOSE_OUT_A, FREE_CASH, 0.6))
    assert ledger.balance(FREE_CASH) == pytest.approx(8.50, abs=TOL)
    assert ledger.balance(CLOSE_OUT_A) == pytest.approx(0.0, abs=TOL)
    assert ledger.attribution(4)[AttributionCategory.CREDIT_LOSS] == 0.0
    identity = ledger.cash_identity(Moment(1, OPEN))
    assert identity.flows[EntryCategory.CLOSE_OUT_PAID] == pytest.approx(-0.60)
    assert identity.within_tolerance
    assert ledger.verify().nav == pytest.approx(98.5, abs=TOL)


def test_other_assets_keep_the_floor_during_reclassification() -> None:
    """Q_A is 0.90; reclassifying 1.00 of it into the claim would leave Q_A at -0.10."""
    ledger = reference_ledger()
    ledger.post(
        _entry(1, CASH_DEADLINE, EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 0.9)
    )
    before = (dict(ledger.balances()), ledger.entries)
    with pytest.raises(NegativeBalanceError) as raised:
        ledger.post(_entry(2, TERMINATION, EntryCategory.RECLASSIFICATION, CLAIM_A, POSTED_A, 1.0))
    assert raised.value.account == POSTED_A
    assert raised.value.balance == pytest.approx(-0.10)
    assert (dict(ledger.balances()), ledger.entries) == before


def test_loss_allowance_keeps_the_floor() -> None:
    ledger = reference_ledger()
    with pytest.raises(NegativeBalanceError):
        ledger.post(
            _entry(
                2,
                CLOSE,
                EntryCategory.REVALUATION,
                ALLOWANCE_A,
                pnl_account(AttributionCategory.CREDIT_LOSS),
                0.1,
            )
        )


# Opening-balance sides


def test_opening_balance_crediting_free_cash_is_rejected() -> None:
    """After the reference opening (cash 10), an opening entry crediting free cash
    5.00 would leave cash 5 while the identity counts only the +10 debit, a residual of
    -5. It is rejected when built, so the identity cannot be broken."""
    ledger = reference_ledger()
    with pytest.raises(EntryError):
        Entry(0, OPEN, EntryCategory.OPENING_BALANCE, OPENING_EQUITY, FREE_CASH, 5.0)
    identity = ledger.cash_identity()
    assert identity.closing_free_cash == pytest.approx(10.0, abs=TOL)
    assert identity.within_tolerance


def test_opening_balance_debiting_a_liability_is_rejected() -> None:
    repo = Account(AccountType.REPO_PRINCIPAL, "overnight")
    with pytest.raises(EntryError):
        Entry(0, OPEN, EntryCategory.OPENING_BALANCE, repo, OPENING_EQUITY, 1.0)


@pytest.mark.parametrize("kind", BALANCE_SHEET_TYPES, ids=str)
def test_opening_balance_must_be_on_the_normal_side(kind: AccountType) -> None:
    """Every balance-sheet type: the wrong side is rejected; the helper's side is accepted
    and the ledger verifies, free-cash identity included."""
    account = _account_of(kind)
    asset = kind.account_class is AccountClass.ASSET
    wrong = (OPENING_EQUITY, account) if asset else (account, OPENING_EQUITY)
    with pytest.raises(EntryError):
        Entry(0, OPEN, EntryCategory.OPENING_BALANCE, *wrong, 1.0)
    ledger = reference_ledger()
    before = ledger.balance(account)
    ledger.post_all(opening_balance(account, 1.0))
    assert ledger.balance(account) == pytest.approx(before + 1.0, abs=TOL)
    assert ledger.cash_identity().within_tolerance
    assert ledger.verify().within_tolerance


# Revaluation order


def _line_at_five_cents() -> Ledger:
    """T10 revalued from 20.00 to 0.05 on day 1 (clean -19.95)."""
    ledger = reference_ledger()
    ledger.post_all(revalue_security(1, CLOSE, "T10", -19.95, 0.0))
    assert ledger.balance(securities("T10")) == pytest.approx(0.05, abs=TOL)
    return ledger


def test_revaluation_with_valid_net_change_posts_rising_leg_first() -> None:
    """Carrying 0.05; clean -0.10, accrued +0.08: net -0.02, revalued 0.03. Clean first
    would pass through 0.05 - 0.10 = -0.05; accrued first passes through 0.13."""
    ledger = _line_at_five_cents()
    nav = ledger.nav()
    entries = revalue_security(2, CLOSE, "T10", -0.10, 0.08)
    assert [e.memo for e in entries] == ["change in accrued interest", "clean-price change"]
    ledger.post_all(entries)
    assert ledger.balance(securities("T10")) == pytest.approx(0.03, abs=TOL)
    day = ledger.attribution(2)
    assert day[AttributionCategory.CLEAN_PRICE] == pytest.approx(-0.10, abs=TOL)
    assert day[AttributionCategory.ACCRUED_INTEREST] == pytest.approx(0.08, abs=TOL)
    assert ledger.nav() - nav == pytest.approx(-0.02, abs=TOL)
    assert ledger.verify().within_tolerance


def test_clean_first_order_would_fail_and_leave_the_ledger_unchanged() -> None:
    ledger = _line_at_five_cents()
    before = (dict(ledger.balances()), ledger.entries)
    with pytest.raises(NegativeBalanceError) as raised:
        ledger.post_all(tuple(reversed(revalue_security(2, CLOSE, "T10", -0.10, 0.08))))
    assert raised.value.balance == pytest.approx(-0.05)
    assert (dict(ledger.balances()), ledger.entries) == before


def test_revaluation_with_negative_net_carrying_value_is_rejected_atomically() -> None:
    """Carrying 0.05; clean -0.10, accrued +0.04: revalued -0.01, rejected; nothing posted."""
    ledger = _line_at_five_cents()
    before = (dict(ledger.balances()), ledger.entries)
    with pytest.raises(NegativeBalanceError) as raised:
        ledger.post_all(revalue_security(2, CLOSE, "T10", -0.10, 0.04))
    assert raised.value.balance == pytest.approx(-0.01)
    assert (dict(ledger.balances()), ledger.entries) == before


@settings(max_examples=200, deadline=None)
@given(
    carrying=st.floats(min_value=0.0, max_value=5.0),
    clean=st.floats(min_value=-5.0, max_value=5.0),
    accrued=st.floats(min_value=-5.0, max_value=5.0),
)
def test_revaluation_posts_whenever_revalued_value_is_non_negative(
    carrying: float, clean: float, accrued: float
) -> None:
    ledger = Ledger()
    line = securities("T5")
    ledger.post_all(opening_balance(line, carrying))
    entries = revalue_security(1, CLOSE, "T5", clean, accrued)
    final = ledger.balance(line)
    for entry in entries:
        final += entry.amount if entry.debit == line else -entry.amount
    if final < -NEGATIVE_TOLERANCE:
        with pytest.raises(NegativeBalanceError):
            ledger.post_all(entries)
        assert ledger.balance(line) == carrying
    else:
        ledger.post_all(entries)
        assert ledger.balance(line) == pytest.approx(carrying + clean + accrued, abs=TOL)


# Typed errors for invalid inputs


def _entry_with(**fields: object) -> Callable[[], object]:
    base: dict[str, object] = {
        "day": 1,
        "position": CASH_DEADLINE,
        "category": EntryCategory.VARIATION_MARGIN_POSTED,
        "debit": POSTED_A,
        "credit": FREE_CASH,
        "amount": 1.0,
        "contract": None,
        "memo": "",
    }
    base.update(fields)
    return lambda: Entry(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "build",
    [
        _entry_with(contract=5),
        _entry_with(contract=""),
        _entry_with(memo=None),
        _entry_with(memo=3),
        _entry_with(day=1.5),
        _entry_with(day="1"),
        _entry_with(day=True),
        _entry_with(day=-1),
        _entry_with(position=13),
    ],
    ids=[
        "contract-int",
        "contract-empty",
        "memo-none",
        "memo-int",
        "day-float",
        "day-str",
        "day-bool",
        "day-negative",
        "position-int",
    ],
)
def test_entry_rejects_invalid_reference_fields(build: Callable[[], object]) -> None:
    with pytest.raises(EntryError):
        build()


def test_moment_errors_are_typed() -> None:
    with pytest.raises(MomentError):
        Moment(1.5, OPEN)  # type: ignore[arg-type]
    with pytest.raises(MomentError):
        Moment(1, 13)  # type: ignore[arg-type]
    with pytest.raises(MomentError):
        order_key("1", OPEN)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "call",
    [
        lambda: opening_balance("free_cash", 1.0),  # type: ignore[arg-type]
        lambda: opening_balance(FREE_CASH, 1.0, memo=None),  # type: ignore[arg-type]
        lambda: opening_balance(FREE_CASH, 0.0, contract=7),  # type: ignore[arg-type]
        lambda: opening_balance(FREE_CASH, 0.0, day=0.5),  # type: ignore[arg-type]
        lambda: revalue_security(1.5, CLOSE, "T5", 0.0, 0.0),  # type: ignore[arg-type]
        lambda: revalue_security(1, CLOSE, "T5", 0.1, 0.0, contract=3),  # type: ignore[arg-type]
        lambda: revalue_netting_set(1, CLOSE, DEALER_A, 0.0, 0.0, contract=3),  # type: ignore[arg-type]
        lambda: coupon_received("2", CLOSE, "T5", 0.1),  # type: ignore[arg-type]
        lambda: revalue_security(1, CLOSE, "T5", "0.1", 0.0),  # type: ignore[arg-type]
    ],
    ids=[
        "opening-account-str",
        "opening-memo-none",
        "opening-contract-int",
        "opening-day-float",
        "revalue-day-float",
        "revalue-contract-int",
        "netting-contract-int",
        "coupon-day-str",
        "revalue-change-str",
    ],
)
def test_entry_constructors_raise_entry_errors(call: Callable[[], object]) -> None:
    with pytest.raises(EntryError):
        call()


def test_invalid_account_keys_raise_account_errors() -> None:
    with pytest.raises(AccountError):
        revalue_security(1, CLOSE, 5, 0.1, 0.0)  # type: ignore[arg-type]
    with pytest.raises(AccountError):
        revalue_netting_set(1, CLOSE, None, 0.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(AccountError):
        pnl_account("coupons")  # type: ignore[arg-type]


def test_ledger_rejects_invalid_arguments_with_ledger_errors() -> None:
    ledger = reference_ledger()
    with pytest.raises(EntryError):
        ledger.post_all(5)  # type: ignore[arg-type]
    with pytest.raises(EntryError):
        ledger.post_all([1])  # type: ignore[list-item]
    with pytest.raises(EntryError):
        ledger.post("entry")  # type: ignore[arg-type]
    with pytest.raises(LedgerError):
        ledger.balance("free_cash")  # type: ignore[arg-type]
    with pytest.raises(LedgerError):
        ledger.attribution(1.5)  # type: ignore[arg-type]
    with pytest.raises(LedgerError):
        ledger.cash_identity(3)  # type: ignore[arg-type]
    entry = _entry(1, CASH_DEADLINE, EntryCategory.VARIATION_MARGIN_POSTED, POSTED_A, FREE_CASH, 1)
    for factor in ("2", 0.0, -1.0, float("nan"), True):
        with pytest.raises(EntryError):
            entry.scaled(factor)  # type: ignore[arg-type]


def test_inventory_rejects_invalid_arguments_with_inventory_errors() -> None:
    inventory = reference_inventory()
    with pytest.raises(InventoryError):
        inventory.receive(1.5, OPEN, "T5", 1.0, FREE, "case")  # type: ignore[arg-type]
    with pytest.raises(InventoryError):
        inventory.receive(1, 13, "T5", 1.0, FREE, "case")  # type: ignore[arg-type]
    with pytest.raises(LocationError):
        inventory.receive(1, OPEN, "T5", 1.0, "free", "case")  # type: ignore[arg-type]
    with pytest.raises(LocationError):
        inventory.move(1, OPEN, "T5", 1.0, None, FREE, "case")  # type: ignore[arg-type]
    with pytest.raises(LocationError):
        inventory.flag_sold(1, OPEN, "T5", 1.0, "repo_pool", "case")  # type: ignore[arg-type]
    with pytest.raises(LocationError):
        inventory.execute_sale(1, OPEN, "T5", 1.0, 3, "case")  # type: ignore[arg-type]
    with pytest.raises(LocationError):
        inventory.deliver(1, OPEN, "T5", 1.0, "free", "case")  # type: ignore[arg-type]
    with pytest.raises(LocationError):
        custodian(5)  # type: ignore[arg-type]
    with pytest.raises(InventoryError):
        inventory.receive(1, OPEN, "T5", 1.0, FREE, None)  # type: ignore[arg-type]


# Package interface


@pytest.mark.parametrize(
    "name",
    [
        "book_coupon_receivable",
        "coupon_received",
        "netting_set_balances",
        "opening_balance",
        "revalue_netting_set",
        "revalue_security",
        "settle_coupon_receivable",
    ],
)
def test_entry_constructors_are_exported_from_the_package(name: str) -> None:
    assert name in institution.__all__
    assert getattr(institution, name) is getattr(postings, name)


def test_package_exports_resolve() -> None:
    missing = [name for name in institution.__all__ if not hasattr(institution, name)]
    assert missing == []
