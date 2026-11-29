"""Constructors of standard entries that need no contract terms.

Each constructor is a pure function returning the entries to post, in posting order. All
amounts are USD millions. A zero change yields no entry.
"""

from __future__ import annotations

import math

from marginbound.institution.accounts import (
    FREE_CASH,
    OPENING_EQUITY,
    Account,
    AccountClass,
    AccountType,
    AttributionCategory,
    pnl_account,
)
from marginbound.institution.ledger import Entry, EntryCategory, EntryError
from marginbound.institution.positions import EventPosition


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise EntryError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _change(
    day: int,
    position: EventPosition,
    account: Account,
    change: float,
    category: AttributionCategory,
    entry_category: EntryCategory,
    contract: str | None,
    memo: str,
) -> tuple[Entry, ...]:
    """Entry raising (positive) or lowering (negative) a balance against profit and loss."""
    if change == 0.0:
        return ()
    pnl = pnl_account(category)
    increase = change > 0.0
    debit_normal = account.account_class is AccountClass.ASSET
    debit, credit = (account, pnl) if increase == debit_normal else (pnl, account)
    return (
        Entry(
            day=day,
            position=position,
            category=entry_category,
            debit=debit,
            credit=credit,
            amount=abs(change),
            contract=contract,
            memo=memo,
        ),
    )


def opening_balance(
    account: Account,
    amount: float,
    *,
    day: int = 0,
    position: EventPosition = EventPosition.OPEN,
    contract: str | None = None,
    memo: str = "opening balance",
) -> tuple[Entry, ...]:
    """Opening balance of a balance-sheet account posted against opening equity.

    An asset is debited and a liability or the contra-asset credited. A zero amount yields
    no entry.

    Raises:
        EntryError: if the account is an equity account or the amount is negative.
    """
    amount = _finite(amount, "amount")
    if not account.kind.is_balance_sheet:
        raise EntryError("opening balances are posted to balance-sheet accounts")
    if amount < 0.0:
        raise EntryError(f"opening balance must be non-negative, got {amount}")
    if amount == 0.0:
        return ()
    asset = account.account_class is AccountClass.ASSET
    debit, credit = (account, OPENING_EQUITY) if asset else (OPENING_EQUITY, account)
    return (
        Entry(
            day=day,
            position=position,
            category=EntryCategory.OPENING_BALANCE,
            debit=debit,
            credit=credit,
            amount=amount,
            contract=contract,
            memo=memo,
        ),
    )


def revalue_security(
    day: int,
    position: EventPosition,
    line: str,
    clean_change: float,
    accrued_change: float,
    *,
    contract: str | None = None,
) -> tuple[Entry, ...]:
    """Revaluation of a security line split into clean-price change and accrued change.

    ``clean_change + accrued_change`` is the change in the carrying dirty value of the
    line. The clean-price entry is posted first.
    """
    account = Account(AccountType.SECURITIES, line)
    clean = _finite(clean_change, "clean_change")
    accrued = _finite(accrued_change, "accrued_change")
    return _change(
        day,
        position,
        account,
        clean,
        AttributionCategory.CLEAN_PRICE,
        EntryCategory.REVALUATION,
        contract,
        "clean-price change",
    ) + _change(
        day,
        position,
        account,
        accrued,
        AttributionCategory.ACCRUED_INTEREST,
        EntryCategory.REVALUATION,
        contract,
        "change in accrued interest",
    )


def netting_set_balances(value: float) -> tuple[float, float]:
    """``(receivable, payable) = (max(V, 0), max(-V, 0))`` of a netting-set value ``V``."""
    value = _finite(value, "value")
    return (max(value, 0.0), max(-value, 0.0))


def revalue_netting_set(
    day: int,
    position: EventPosition,
    dealer: str,
    previous_value: float,
    new_value: float,
    *,
    contract: str | None = None,
) -> tuple[Entry, ...]:
    """Revaluation of the netting set of a dealer from ``previous_value`` to ``new_value``.

    Values are signed, positive for a claim of the fund. The receivable carries
    ``max(V, 0)`` and the payable ``max(-V, 0)``; a sign change moves value from one to the
    other. Total profit and loss is ``new_value - previous_value``.
    """
    old_receivable, old_payable = netting_set_balances(previous_value)
    new_receivable, new_payable = netting_set_balances(new_value)
    receivable = Account(AccountType.DERIVATIVE_RECEIVABLE, dealer)
    payable = Account(AccountType.DERIVATIVE_PAYABLE, dealer)
    return _change(
        day,
        position,
        receivable,
        new_receivable - old_receivable,
        AttributionCategory.DERIVATIVE_VALUE,
        EntryCategory.REVALUATION,
        contract,
        "derivative receivable revalued",
    ) + _change(
        day,
        position,
        payable,
        new_payable - old_payable,
        AttributionCategory.DERIVATIVE_VALUE,
        EntryCategory.REVALUATION,
        contract,
        "derivative payable revalued",
    )


def coupon_received(
    day: int,
    position: EventPosition,
    line: str,
    amount: float,
    *,
    contract: str | None = None,
) -> tuple[Entry, ...]:
    """Coupon received in cash on a held line.

    Cash rises and the dirty value of the line falls by the coupon, leaving NAV unchanged.
    The coupon is attributed to coupons and the matching fall in accrued interest to the
    accrued-interest category.
    """
    amount = _finite(amount, "amount")
    securities = Account(AccountType.SECURITIES, line)
    return (
        Entry(
            day=day,
            position=position,
            category=EntryCategory.COUPON_RECEIVED,
            debit=FREE_CASH,
            credit=securities,
            amount=amount,
            contract=contract,
            memo="coupon received",
        ),
        Entry(
            day=day,
            position=position,
            category=EntryCategory.RECLASSIFICATION,
            debit=pnl_account(AttributionCategory.ACCRUED_INTEREST),
            credit=pnl_account(AttributionCategory.COUPONS),
            amount=amount,
            contract=contract,
            memo="coupon paid out of accrued interest",
        ),
    )


def book_coupon_receivable(
    day: int,
    position: EventPosition,
    line: str,
    value: float,
    *,
    contract: str | None = None,
) -> tuple[Entry, ...]:
    """Coupon receivable booked at execution of a sale across a coupon date.

    ``value`` is the coupon's value inside the closing dirty mark; it moves from the
    securities line to the coupon receivable.
    """
    value = _finite(value, "value")
    return (
        Entry(
            day=day,
            position=position,
            category=EntryCategory.RECLASSIFICATION,
            debit=Account(AccountType.COUPON_RECEIVABLE, line),
            credit=Account(AccountType.SECURITIES, line),
            amount=value,
            contract=contract,
            memo="coupon receivable on sale across a coupon date",
        ),
    )


def settle_coupon_receivable(
    day: int,
    position: EventPosition,
    line: str,
    carried_value: float,
    coupon: float,
    *,
    contract: str | None = None,
) -> tuple[Entry, ...]:
    """Settlement of a coupon receivable by the coupon paid on its date.

    The difference ``coupon - carried_value`` is accrued interest; it is posted first, so
    the receivable equals the coupon when the cash arrives and is zero after.
    """
    carried = _finite(carried_value, "carried_value")
    coupon = _finite(coupon, "coupon")
    receivable = Account(AccountType.COUPON_RECEIVABLE, line)
    difference = _change(
        day,
        position,
        receivable,
        coupon - carried,
        AttributionCategory.ACCRUED_INTEREST,
        EntryCategory.ACCRUAL,
        contract,
        "coupon receivable trued up to the coupon paid",
    )
    settlement = Entry(
        day=day,
        position=position,
        category=EntryCategory.COUPON_RECEIVED,
        debit=FREE_CASH,
        credit=receivable,
        amount=coupon,
        contract=contract,
        memo="coupon receivable settled",
    )
    return (*difference, settlement)
