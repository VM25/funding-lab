"""Constructors of standard entries.

Revaluation, coupons and opening balances need no contract terms; the accrual and netting
constructors take the contract reference that keys their accounts.

Each constructor is a pure function returning the entries to post, in posting order. All
amounts are USD millions. A zero change yields no entry. Invalid arguments raise EntryError,
or AccountError for an invalid account key, including when no entry would be produced.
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
from marginbound.institution.ledger import (
    Entry,
    EntryCategory,
    EntryError,
    check_entry_reference,
)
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
        EntryError: if the account is not an Account or is an equity account, the amount is
            negative, or a reference field is invalid.
    """
    amount = _finite(amount, "amount")
    check_entry_reference(day, position, contract, memo)
    if not isinstance(account, Account):
        raise EntryError(f"expected an Account, got {account!r}")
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
    line. A leg that raises the carrying value is posted before a leg that lowers it, so
    that when the revalued carrying value is non-negative every intermediate balance is
    too; with both legs in the same direction the clean-price entry is posted first. The
    entries are meant to be posted together with ``Ledger.post_all``, which is atomic.
    """
    account = Account(AccountType.SECURITIES, line)
    clean = _finite(clean_change, "clean_change")
    accrued = _finite(accrued_change, "accrued_change")
    check_entry_reference(day, position, contract, "")
    legs = (
        (clean, AttributionCategory.CLEAN_PRICE, "clean-price change"),
        (accrued, AttributionCategory.ACCRUED_INTEREST, "change in accrued interest"),
    )
    entries: list[Entry] = []
    for change, category, memo in sorted(legs, key=lambda leg: leg[0] < 0.0):
        entries.extend(
            _change(
                day,
                position,
                account,
                change,
                category,
                EntryCategory.REVALUATION,
                contract,
                memo,
            )
        )
    return tuple(entries)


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
    check_entry_reference(day, position, contract, "")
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
    """Coupon received in cash on a line held through its coupon date.

    The holder is the holder through the close of the last business day before the
    unadjusted coupon date; the cash arrives on the payment date, the following business day
    when the coupon date is not one, at the unchanged coupon amount.

    Cash rises and the dirty value of the line falls by the coupon, leaving NAV unchanged.
    In NAV attribution the coupon is attributed to coupons, and the matching fall in the
    dirty value is attributed to accrued interest as a fall of the same amount; the two
    offset on the day. The cash is a coupon inflow of the free-cash identity.

    A coupon on a line sold across its coupon date is not posted here: see
    ``book_coupon_receivable`` and ``settle_coupon_receivable``.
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

    ``value`` is the coupon's value inside the closing dirty mark of the execution day; it
    moves from the securities line to the coupon receivable, leaving NAV unchanged. A sale
    is across a coupon date when it settles on or after the unadjusted coupon date. The
    sale proceeds exclude the coupon, so it is received once, by the fund, through
    ``settle_coupon_receivable``. Nothing is attributed to coupons for a line sold across
    its coupon date: the coupon's value is already in the mark and the only later profit or
    loss is the difference settled as accrued interest.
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


def accrue_funding_cost(
    day: int,
    position: EventPosition,
    contract: str,
    amount: float,
    *,
    memo: str = "funding interest or fee accrued",
) -> tuple[Entry, ...]:
    """Interest or fee owed by the fund on a funding contract, accrued as payable.

    The payable ``accrued_interest_and_fees_payable[contract]`` rises against funding
    cost; NAV falls by the amount. A zero amount yields no entry.

    Raises:
        EntryError: If the amount is negative or not finite, or a reference is invalid.
    """
    amount = _finite(amount, "amount")
    check_entry_reference(day, position, contract, memo)
    if amount < 0.0:
        raise EntryError(f"an accrual is non-negative, got {amount}")
    if amount == 0.0:
        return ()
    return (
        Entry(
            day=day,
            position=position,
            category=EntryCategory.ACCRUAL,
            debit=pnl_account(AttributionCategory.FUNDING_COST),
            credit=Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, contract),
            amount=amount,
            contract=contract,
            memo=memo,
        ),
    )


def accrue_collateral_interest(
    day: int,
    position: EventPosition,
    contract: str,
    amount: float,
    *,
    memo: str = "collateral interest accrued",
) -> tuple[Entry, ...]:
    """Interest on cash collateral, signed: positive when owed to the fund, on collateral
    the fund has delivered; negative when owed by the fund, on collateral it holds.

    Owed to the fund: ``collateral_interest_receivable[contract]`` rises. Owed by the fund:
    ``collateral_interest_payable[contract]`` rises. Both against collateral interest. A
    zero amount yields no entry.

    Raises:
        EntryError: If the amount is not finite or a reference is invalid.
    """
    amount = _finite(amount, "amount")
    check_entry_reference(day, position, contract, memo)
    if amount > 0.0:
        account = Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, contract)
    else:
        account = Account(AccountType.COLLATERAL_INTEREST_PAYABLE, contract)
    return _change(
        day,
        position,
        account,
        abs(amount),
        AttributionCategory.COLLATERAL_INTEREST,
        EntryCategory.ACCRUAL,
        contract,
        memo,
    )


def net_collateral_interest(
    day: int,
    position: EventPosition,
    collateral_contract: str,
    funding_contract: str,
    amount: float,
) -> tuple[Entry, ...]:
    """Interest earned on cash collateral netted against interest the fund owes the same
    secured party: the funding payable and the collateral-interest receivable fall
    together, without cash; NAV is unchanged. A zero amount yields no entry.

    Raises:
        EntryError: If the amount is negative or not finite, or a reference is invalid.
    """
    amount = _finite(amount, "amount")
    check_entry_reference(day, position, funding_contract, "")
    check_entry_reference(day, position, collateral_contract, "")
    if amount < 0.0:
        raise EntryError(f"a netted amount is non-negative, got {amount}")
    if amount == 0.0:
        return ()
    return (
        Entry(
            day=day,
            position=position,
            category=EntryCategory.NON_CASH_SETTLEMENT,
            debit=Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, funding_contract),
            credit=Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, collateral_contract),
            amount=amount,
            contract=funding_contract,
            memo="collateral interest netted against interest due",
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

    The difference ``coupon - carried_value`` is attributed to change in accrued interest,
    not to coupons; it is posted first, so the receivable equals the coupon when the cash
    arrives and is zero after. The cash is a coupon inflow of the free-cash identity.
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
