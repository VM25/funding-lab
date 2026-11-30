"""Double-entry ledger of the fund.

Every change to a balance is a balanced entry with a debit account, a credit account, a
strictly positive amount in USD millions, the day and position in the event order, a
category, a contract reference and a memo. Categories are disjoint. Cash categories are the
terms of the free-cash identity: each one moves free cash in one fixed direction against a
fixed set of counter-account types. Non-cash categories never touch free cash.

``NAV = total assets - total liabilities`` and ``equity = opening equity + profit and
loss``; their difference is the reconciliation residual. No balance-sheet balance may fall
below ``-NEGATIVE_TOLERANCE`` in its natural sign, except a signed account (the claim on the
estate of a defaulted dealer); a violation is rejected and never clipped.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from types import MappingProxyType
from typing import Final

from marginbound.institution.accounts import (
    FREE_CASH,
    Account,
    AccountClass,
    AccountType,
    AttributionCategory,
    NormalSide,
)
from marginbound.institution.positions import EventPosition, Moment, MomentError, OrderingError

RESIDUAL_TOLERANCE: Final = 1e-9
"""Tolerance on ``NAV - equity`` and on the free-cash identity, USD millions."""
NEGATIVE_TOLERANCE: Final = 1e-12
"""Largest permitted shortfall below zero of a balance-sheet balance, USD millions."""


class LedgerError(ValueError):
    """Base class of ledger errors."""


class EntryError(LedgerError):
    """Raised when an entry is malformed or its accounts do not fit its category."""


class NegativeBalanceError(LedgerError):
    """Raised when an entry would take an unsigned balance-sheet balance below zero."""

    def __init__(self, account: Account, balance: float, entry: Entry) -> None:
        super().__init__(
            f"{account.label()} would be {balance:.15g} after {entry.category} at "
            f"{entry.moment.label()}"
        )
        self.account = account
        self.balance = balance
        self.entry = entry


class SequenceError(LedgerError):
    """Raised when an opening balance is posted after operating entries."""


class ReconciliationError(LedgerError):
    """Raised when NAV and equity, or the free-cash identity, disagree beyond tolerance."""


class CashDirection(IntEnum):
    """Direction in which a category moves free cash."""

    OUTFLOW = -1
    NONE = 0
    INFLOW = 1


class EntryCategory(StrEnum):
    """Disjoint entry categories.

    Inflows and outflows are the cash categories of the free-cash identity; the remaining
    categories never move free cash, except that an opening balance establishes it.
    """

    # Free-cash inflows
    SALE_SETTLEMENT = "sale_settlement"
    """Gross proceeds of a sale received in cash."""
    UNWIND_REMAINDER = "unwind_remainder"
    """Unwind proceeds left after amounts due to the lender."""
    COUPON_RECEIVED = "coupon_received"
    REPO_BORROWING = "repo_borrowing"
    INCREMENTAL_BORROWING = "incremental_borrowing"
    STANDBY_DRAW = "standby_draw"
    VARIATION_MARGIN_RECEIVED = "variation_margin_received"
    """Variation margin received into usable cash."""
    VARIATION_MARGIN_RETURNED_TO_FUND = "variation_margin_returned_to_fund"
    COLLATERAL_INTEREST_RECEIVED = "collateral_interest_received"
    CASH_MARGIN_RETURNED = "cash_margin_returned"
    CASH_INDEPENDENT_AMOUNT_RETURNED = "cash_independent_amount_returned"
    CLOSE_OUT_RECEIVED = "close_out_received"
    RESTRICTED_MARGIN_RELEASED = "restricted_margin_released"
    """Restricted cash that becomes free when kept by set-off at close-out."""
    # Free-cash outflows
    SALE_COST_PAID = "sale_cost_paid"
    REPO_PRINCIPAL_REPAID = "repo_principal_repaid"
    INCREMENTAL_PRINCIPAL_REPAID = "incremental_principal_repaid"
    REPO_INTEREST_PAID = "repo_interest_paid"
    INCREMENTAL_INTEREST_PAID = "incremental_interest_paid"
    STANDBY_INTEREST_PAID = "standby_interest_paid"
    COMMITMENT_FEE_PAID = "commitment_fee_paid"
    STANDBY_PRINCIPAL_REPAID = "standby_principal_repaid"
    VARIATION_MARGIN_POSTED = "variation_margin_posted"
    VARIATION_MARGIN_RETURNED_BY_FUND = "variation_margin_returned_by_fund"
    COLLATERAL_INTEREST_PAID = "collateral_interest_paid"
    CASH_MARGIN_DELIVERED = "cash_margin_delivered"
    CASH_INDEPENDENT_AMOUNT_DELIVERED = "cash_independent_amount_delivered"
    CLOSE_OUT_PAID = "close_out_paid"
    # Non-cash
    OPENING_BALANCE = "opening_balance"
    """An opening balance posted against opening equity."""
    REVALUATION = "revaluation"
    """A change in value against one profit-and-loss account."""
    ACCRUAL = "accrual"
    """Interest or fees accrued against one profit-and-loss account."""
    RECLASSIFICATION = "reclassification"
    """Value moved between accounts or between attribution categories."""
    RECOGNITION = "recognition"
    """A receivable or payable recognised."""
    DERECOGNITION = "derecognition"
    """An asset or liability removed against another account."""
    NON_CASH_SETTLEMENT = "non_cash_settlement"
    """Amounts applied against each other without passing through free cash."""
    RESTRICTED_MARGIN_RECEIVED = "restricted_margin_received"
    RESTRICTED_MARGIN_RETURNED = "restricted_margin_returned"

    @property
    def cash_direction(self) -> CashDirection:
        """Direction of the free-cash movement of a cash category; NONE otherwise."""
        rule = _CASH_RULES.get(self)
        return CashDirection.NONE if rule is None else rule[0]

    @property
    def is_cash(self) -> bool:
        """True for the inflow and outflow categories of the free-cash identity."""
        return self in _CASH_RULES


_CASH_RULES: Final[dict[EntryCategory, tuple[CashDirection, frozenset[AccountType]]]] = {
    EntryCategory.SALE_SETTLEMENT: (
        CashDirection.INFLOW,
        frozenset({AccountType.SALE_RECEIVABLE}),
    ),
    EntryCategory.UNWIND_REMAINDER: (
        CashDirection.INFLOW,
        frozenset({AccountType.SALE_RECEIVABLE}),
    ),
    EntryCategory.COUPON_RECEIVED: (
        CashDirection.INFLOW,
        frozenset({AccountType.SECURITIES, AccountType.COUPON_RECEIVABLE}),
    ),
    EntryCategory.REPO_BORROWING: (
        CashDirection.INFLOW,
        frozenset({AccountType.REPO_PRINCIPAL}),
    ),
    EntryCategory.INCREMENTAL_BORROWING: (
        CashDirection.INFLOW,
        frozenset({AccountType.INCREMENTAL_BORROWING}),
    ),
    EntryCategory.STANDBY_DRAW: (
        CashDirection.INFLOW,
        frozenset({AccountType.STANDBY_DRAWN}),
    ),
    EntryCategory.VARIATION_MARGIN_RECEIVED: (
        CashDirection.INFLOW,
        frozenset({AccountType.VARIATION_MARGIN_RECEIVED}),
    ),
    EntryCategory.VARIATION_MARGIN_RETURNED_TO_FUND: (
        CashDirection.INFLOW,
        frozenset({AccountType.VARIATION_MARGIN_POSTED}),
    ),
    EntryCategory.COLLATERAL_INTEREST_RECEIVED: (
        CashDirection.INFLOW,
        frozenset({AccountType.COLLATERAL_INTEREST_RECEIVABLE}),
    ),
    EntryCategory.CASH_MARGIN_RETURNED: (
        CashDirection.INFLOW,
        frozenset({AccountType.CASH_MARGIN_REPO_LENDER, AccountType.CASH_MARGIN_STANDBY_LENDER}),
    ),
    EntryCategory.CASH_INDEPENDENT_AMOUNT_RETURNED: (
        CashDirection.INFLOW,
        frozenset({AccountType.CASH_INDEPENDENT_AMOUNT}),
    ),
    EntryCategory.CLOSE_OUT_RECEIVED: (
        CashDirection.INFLOW,
        frozenset({AccountType.CLAIM_ON_ESTATE, AccountType.CLOSE_OUT_RECEIVABLE}),
    ),
    EntryCategory.RESTRICTED_MARGIN_RELEASED: (
        CashDirection.INFLOW,
        frozenset({AccountType.RESTRICTED_CASH}),
    ),
    EntryCategory.SALE_COST_PAID: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.SALE_COST_PAYABLE}),
    ),
    EntryCategory.REPO_PRINCIPAL_REPAID: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.REPO_PRINCIPAL}),
    ),
    EntryCategory.INCREMENTAL_PRINCIPAL_REPAID: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.INCREMENTAL_BORROWING}),
    ),
    EntryCategory.REPO_INTEREST_PAID: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE}),
    ),
    EntryCategory.INCREMENTAL_INTEREST_PAID: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE}),
    ),
    EntryCategory.STANDBY_INTEREST_PAID: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE}),
    ),
    EntryCategory.COMMITMENT_FEE_PAID: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE}),
    ),
    EntryCategory.STANDBY_PRINCIPAL_REPAID: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.STANDBY_DRAWN}),
    ),
    EntryCategory.VARIATION_MARGIN_POSTED: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.VARIATION_MARGIN_POSTED}),
    ),
    EntryCategory.VARIATION_MARGIN_RETURNED_BY_FUND: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.VARIATION_MARGIN_RECEIVED}),
    ),
    EntryCategory.COLLATERAL_INTEREST_PAID: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.COLLATERAL_INTEREST_PAYABLE}),
    ),
    EntryCategory.CASH_MARGIN_DELIVERED: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.CASH_MARGIN_REPO_LENDER, AccountType.CASH_MARGIN_STANDBY_LENDER}),
    ),
    EntryCategory.CASH_INDEPENDENT_AMOUNT_DELIVERED: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.CASH_INDEPENDENT_AMOUNT}),
    ),
    EntryCategory.CLOSE_OUT_PAID: (
        CashDirection.OUTFLOW,
        frozenset({AccountType.CLOSE_OUT_PAYABLE}),
    ),
}

_FIXED_PAIRS: Final[dict[EntryCategory, tuple[AccountType, AccountType]]] = {
    EntryCategory.RESTRICTED_MARGIN_RECEIVED: (
        AccountType.RESTRICTED_CASH,
        AccountType.VARIATION_MARGIN_RECEIVED,
    ),
    EntryCategory.RESTRICTED_MARGIN_RETURNED: (
        AccountType.VARIATION_MARGIN_RECEIVED,
        AccountType.RESTRICTED_CASH,
    ),
}
"""Non-cash categories with a fixed (debit type, credit type)."""

_ONE_PNL_SIDE: Final = frozenset({EntryCategory.REVALUATION, EntryCategory.ACCRUAL})
_PNL_PERMITTED: Final = frozenset(
    {
        EntryCategory.REVALUATION,
        EntryCategory.ACCRUAL,
        EntryCategory.RECLASSIFICATION,
        EntryCategory.RECOGNITION,
        EntryCategory.DERECOGNITION,
    }
)


def _is_pnl(account: Account) -> bool:
    return account.kind.attribution is not None


def _floored(account: Account) -> bool:
    """True for a balance-sheet account whose balance may not fall below zero."""
    return account.kind.is_balance_sheet and not account.kind.is_signed


_FLOORED: Final = frozenset(
    kind for kind in AccountType if kind.is_balance_sheet and not kind.is_signed
)
"""Account types whose balances may not fall below zero (``_floored``)."""


def check_entry_reference(
    day: int, position: EventPosition, contract: str | None, memo: str
) -> None:
    """Validate the reference fields of an entry: moment, contract reference and memo.

    Raises:
        EntryError: if the day is not a non-negative integer, the position is not an
            EventPosition, the contract reference is neither None nor a non-empty string,
            or the memo is not a string.
    """
    try:
        Moment(day, position)
    except MomentError as error:
        raise EntryError(str(error)) from error
    if contract is not None and (not isinstance(contract, str) or not contract.strip()):
        raise EntryError(f"contract reference must be a non-empty string or None, got {contract!r}")
    if not isinstance(memo, str):
        raise EntryError(f"memo must be a string, got {memo!r}")


@dataclass(frozen=True, slots=True)
class Entry:
    """A balanced ledger entry. Amount in USD millions, strictly positive.

    Raises:
        EntryError: if the day is not a non-negative integer, the position is not an
            EventPosition, the amount is not finite and positive, the two accounts are the
            same, the contract reference is not a non-empty string or None, the memo is not
            a string, or the accounts do not fit the category.
    """

    day: int
    position: EventPosition
    category: EntryCategory
    debit: Account
    credit: Account
    amount: float
    contract: str | None = None
    """Reference of the contract the entry belongs to, if any."""
    memo: str = ""

    def __post_init__(self) -> None:
        check_entry_reference(self.day, self.position, self.contract, self.memo)
        if not isinstance(self.category, EntryCategory):
            raise EntryError(f"category must be an EntryCategory, got {self.category!r}")
        if not isinstance(self.debit, Account) or not isinstance(self.credit, Account):
            raise EntryError("debit and credit must be accounts")
        if isinstance(self.amount, bool) or not isinstance(self.amount, int | float):
            raise EntryError(f"amount must be a number, got {self.amount!r}")
        if not math.isfinite(self.amount) or self.amount <= 0.0:
            raise EntryError(f"amount must be finite and strictly positive, got {self.amount}")
        if self.debit == self.credit:
            raise EntryError(f"debit and credit are the same account {self.debit.label()}")
        _check_category(self)

    @property
    def moment(self) -> Moment:
        """Position of the entry in the event order."""
        return Moment(self.day, self.position)

    def free_cash_effect(self) -> float:
        """Signed change in free cash from the accounts of the entry, USD millions."""
        if self.debit == FREE_CASH:
            return float(self.amount)
        if self.credit == FREE_CASH:
            return -float(self.amount)
        return 0.0

    def scaled(self, factor: float) -> Entry:
        """The same entry with its amount multiplied by a positive factor.

        Raises:
            EntryError: if the factor is not a finite, strictly positive number.
        """
        if isinstance(factor, bool) or not isinstance(factor, int | float):
            raise EntryError(f"scale factor must be a number, got {factor!r}")
        if not math.isfinite(factor) or factor <= 0.0:
            raise EntryError(f"scale factor must be finite and strictly positive, got {factor}")
        return Entry(
            day=self.day,
            position=self.position,
            category=self.category,
            debit=self.debit,
            credit=self.credit,
            amount=self.amount * factor,
            contract=self.contract,
            memo=self.memo,
        )

    def as_record(self) -> dict[str, str | int | float | None]:
        """Plain-data form of the entry."""
        return {
            "day": self.day,
            "position": self.position.name.lower(),
            "step": self.position.step,
            "category": str(self.category),
            "debit_type": str(self.debit.kind),
            "debit_key": self.debit.key,
            "credit_type": str(self.credit.kind),
            "credit_key": self.credit.key,
            "amount": float(self.amount),
            "contract": self.contract,
            "memo": self.memo,
        }


def _check_category(entry: Entry) -> None:
    category = entry.category
    debit, credit = entry.debit, entry.credit
    touches_cash = FREE_CASH in (debit, credit)
    has_opening = AccountType.OPENING_EQUITY in (debit.kind, credit.kind)
    pnl_sides = int(_is_pnl(debit)) + int(_is_pnl(credit))
    if has_opening and category is not EntryCategory.OPENING_BALANCE:
        raise EntryError(f"{category} cannot use opening equity")
    if pnl_sides and category not in _PNL_PERMITTED:
        raise EntryError(f"{category} cannot use a profit-and-loss account")
    rule = _CASH_RULES.get(category)
    if rule is not None:
        direction, counters = rule
        cash_side, counter = (
            (debit, credit) if direction is CashDirection.INFLOW else (credit, debit)
        )
        if cash_side != FREE_CASH:
            side = "debit" if direction is CashDirection.INFLOW else "credit"
            raise EntryError(f"{category} must {side} free cash")
        if counter.kind not in counters:
            allowed = ", ".join(sorted(str(kind) for kind in counters))
            raise EntryError(f"{category} counter-account must be one of {allowed}")
        return
    if category is EntryCategory.OPENING_BALANCE:
        _check_opening_balance(debit, credit)
        return
    if touches_cash:
        raise EntryError(f"{category} cannot move free cash")
    fixed = _FIXED_PAIRS.get(category)
    if fixed is not None and (debit.kind, credit.kind) != fixed:
        raise EntryError(f"{category} must debit {fixed[0]} and credit {fixed[1]}")
    if category in _ONE_PNL_SIDE and pnl_sides != 1:
        raise EntryError(f"{category} has exactly one profit-and-loss side")


def _check_opening_balance(debit: Account, credit: Account) -> None:
    """An opening balance raises one balance-sheet account against opening equity.

    The account is on its normal side: an asset is debited, the contra-asset or a liability
    credited. Free cash is therefore only ever debited by an opening balance, which is the
    flow the free-cash identity counts for this category.
    """
    if credit.kind is AccountType.OPENING_EQUITY:
        other, side = debit, NormalSide.DEBIT
    elif debit.kind is AccountType.OPENING_EQUITY:
        other, side = credit, NormalSide.CREDIT
    else:
        raise EntryError("an opening balance is posted against opening equity")
    if not other.kind.is_balance_sheet:
        raise EntryError("an opening balance is posted to a balance-sheet account")
    if other.kind.normal_side is not side:
        raise EntryError(
            f"an opening balance must {other.kind.normal_side} {other.label()}, the side on "
            f"which its balance is positive"
        )


@dataclass(frozen=True, slots=True)
class Reconciliation:
    """Balance-sheet totals and the residual ``NAV - equity``, USD millions."""

    assets: float
    liabilities: float
    nav: float
    equity: float
    residual: float

    @property
    def within_tolerance(self) -> bool:
        """True when ``|NAV - equity| <= RESIDUAL_TOLERANCE``."""
        return abs(self.residual) <= RESIDUAL_TOLERANCE


@dataclass(frozen=True, slots=True)
class CashIdentity:
    """Free-cash identity over the entries at or after ``since``, USD millions.

    ``residual = (closing - opening) - sum(flows)``, where each flow is signed by the
    direction of its category, not by the accounts of the entries.
    """

    since: Moment | None
    opening_free_cash: float
    closing_free_cash: float
    flows: Mapping[EntryCategory, float]
    residual: float

    @property
    def within_tolerance(self) -> bool:
        """True when ``|residual| <= RESIDUAL_TOLERANCE``."""
        return abs(self.residual) <= RESIDUAL_TOLERANCE


def _signed_flow(entry: Entry) -> float:
    """Free-cash flow of an entry signed by its category."""
    direction = entry.category.cash_direction
    if direction is not CashDirection.NONE:
        return float(direction) * float(entry.amount)
    if entry.category is EntryCategory.OPENING_BALANCE and entry.debit == FREE_CASH:
        return float(entry.amount)
    return 0.0


class Ledger:
    """The fund's double-entry ledger.

    Entries are posted in non-decreasing event order. Opening balances precede every other
    entry. Each entry is checked against the balances left by the entries before it, so
    every intermediate balance of a batch obeys the balance floors. A posting that fails
    validation leaves the ledger unchanged.
    """

    __slots__ = (
        "_balances",
        "_by_day",
        "_entries",
        "_flows",
        "_negatives",
        "_operating",
        "_snapshot",
        "_totals",
    )

    def __init__(self) -> None:
        self._balances: dict[Account, float] = {}
        self._entries: list[Entry] = []
        self._operating = False
        self._by_day: dict[int, list[Entry]] = {}
        """Entries of each day, in posting order."""
        self._flows: dict[EntryCategory, list[float]] = {}
        """Non-zero free-cash flows by category, in posting order."""
        self._snapshot: Mapping[Account, float] | None = None
        self._totals: dict[AccountClass, float] = {}
        self._negatives: tuple[tuple[Account, float], ...] | None = None

    def post(self, entry: Entry) -> None:
        """Post one entry.

        Raises:
            OrderingError: if the entry precedes the last posted entry.
            SequenceError: if an opening balance follows an operating entry.
            NegativeBalanceError: if an unsigned balance-sheet balance would fall below
                ``-NEGATIVE_TOLERANCE``.
            EntryError: if ``entry`` is not an Entry.
        """
        self.post_all((entry,))

    def post_all(self, entries: Iterable[Entry]) -> None:
        """Post entries atomically, in the order given: all are posted or none.

        Raises:
            EntryError: if ``entries`` is not an iterable of Entry.
            The errors of ``post``, for the first entry that fails.
        """
        if isinstance(entries, Entry) or not isinstance(entries, Iterable):
            raise EntryError(f"expected an iterable of entries, got {entries!r}")
        batch = tuple(entries)
        staged = dict(self._balances)
        last = self._entries[-1].moment if self._entries else None
        operating = self._operating
        for entry in batch:
            if not isinstance(entry, Entry):
                raise EntryError(f"expected an Entry, got {entry!r}")
            if last is not None and entry.moment < last:
                raise OrderingError(
                    f"entry at {entry.moment.label()} precedes the last entry at {last.label()}"
                )
            if entry.category is EntryCategory.OPENING_BALANCE:
                if operating:
                    raise SequenceError("opening balances precede every other entry")
            else:
                operating = True
            for account, change in ((entry.debit, entry.amount), (entry.credit, -entry.amount)):
                signed = change if account.kind.normal_side is NormalSide.DEBIT else -change
                balance = staged.get(account, 0.0) + signed
                if _floored(account) and balance < -NEGATIVE_TOLERANCE:
                    raise NegativeBalanceError(account, balance, entry)
                staged[account] = balance
            last = entry.moment
        self._balances = staged
        self._entries.extend(batch)
        self._operating = operating
        self._snapshot = None
        self._totals = {}
        self._negatives = None
        for entry in batch:
            self._by_day.setdefault(entry.day, []).append(entry)
            flow = _signed_flow(entry)
            if flow != 0.0:
                self._flows.setdefault(entry.category, []).append(flow)

    def balance(self, account: Account) -> float:
        """Balance of an account in its natural sign, USD millions.

        Raises:
            LedgerError: if ``account`` is not an Account.
        """
        if not isinstance(account, Account):
            raise LedgerError(f"expected an Account, got {account!r}")
        return self._balances.get(account, 0.0)

    def balances(self) -> Mapping[Account, float]:
        """Read-only snapshot of every account posted to, in natural sign, sorted."""
        if self._snapshot is None:
            self._snapshot = MappingProxyType(dict(sorted(self._balances.items())))
        return self._snapshot

    def _class_total(self, account_class: AccountClass) -> float:
        if not self._totals:
            parts: dict[AccountClass, list[float]] = {c: [] for c in AccountClass}
            for account, balance in self._balances.items():
                parts[account.kind.account_class].append(balance)
            self._totals = {c: math.fsum(values) for c, values in parts.items()}
        return self._totals[account_class]

    def total_assets(self) -> float:
        """Assets less the contra-asset, USD millions."""
        return self._class_total(AccountClass.ASSET) - self._class_total(AccountClass.CONTRA_ASSET)

    def total_liabilities(self) -> float:
        """Total liabilities, USD millions."""
        return self._class_total(AccountClass.LIABILITY)

    def nav(self) -> float:
        """Net asset value: total assets less total liabilities, USD millions."""
        return self.total_assets() - self.total_liabilities()

    def equity(self) -> float:
        """Opening equity plus profit and loss, USD millions."""
        return self._class_total(AccountClass.EQUITY)

    def reconcile(self) -> Reconciliation:
        """Assets, liabilities, NAV, equity and the residual ``NAV - equity``."""
        assets = self.total_assets()
        liabilities = self.total_liabilities()
        nav = assets - liabilities
        equity = self.equity()
        return Reconciliation(
            assets=assets,
            liabilities=liabilities,
            nav=nav,
            equity=equity,
            residual=nav - equity,
        )

    def cash_identity(self, since: Moment | None = None) -> CashIdentity:
        """Free-cash identity over the entries at or after ``since``.

        With ``since`` None the identity runs from the empty ledger, opening balances
        included.

        Raises:
            LedgerError: if ``since`` is neither a Moment nor None.
        """
        if since is not None and not isinstance(since, Moment):
            raise LedgerError(f"since must be a Moment or None, got {since!r}")
        if since is None:
            totals = {category: math.fsum(values) for category, values in self._flows.items()}
            closing = self.balance(FREE_CASH)
            opening = math.fsum(())
            return CashIdentity(
                since=None,
                opening_free_cash=opening,
                closing_free_cash=closing,
                flows=MappingProxyType(totals),
                residual=(closing - opening) - math.fsum(totals.values()),
            )
        before = [e for e in self._entries if since is not None and e.moment < since]
        after = [e for e in self._entries if since is None or e.moment >= since]
        opening = math.fsum(entry.free_cash_effect() for entry in before)
        closing = self.balance(FREE_CASH)
        flows: dict[EntryCategory, list[float]] = {}
        for entry in after:
            flow = _signed_flow(entry)
            if flow != 0.0:
                flows.setdefault(entry.category, []).append(flow)
        totals = {category: math.fsum(values) for category, values in flows.items()}
        residual = (closing - opening) - math.fsum(totals.values())
        return CashIdentity(
            since=since,
            opening_free_cash=opening,
            closing_free_cash=closing,
            flows=MappingProxyType(totals),
            residual=residual,
        )

    def attribution(self, day: int) -> Mapping[AttributionCategory, float]:
        """Profit and loss of a day by attribution category, USD millions (gain positive).

        Raises:
            LedgerError: if ``day`` is not a non-negative integer.
        """
        try:
            Moment(day, EventPosition.OPEN)
        except MomentError as error:
            raise LedgerError(str(error)) from error
        parts: dict[AttributionCategory, list[float]] = {c: [] for c in AttributionCategory}
        for entry in self._by_day.get(day, ()):
            credit_category = entry.credit.kind.attribution
            if credit_category is not None:
                parts[credit_category].append(float(entry.amount))
            debit_category = entry.debit.kind.attribution
            if debit_category is not None:
                parts[debit_category].append(-float(entry.amount))
        return MappingProxyType({c: math.fsum(values) for c, values in parts.items()})

    def lowest_floored_balance(self) -> float:
        """Lowest balance of an unsigned balance-sheet account below
        ``-NEGATIVE_TOLERANCE``, as ``negative_balances``; zero when there is none."""
        return min(
            (
                balance
                for account, balance in self._balances.items()
                if balance < -NEGATIVE_TOLERANCE and account.kind in _FLOORED
            ),
            default=0.0,
        )

    def negative_balances(self) -> tuple[tuple[Account, float], ...]:
        """Unsigned balance-sheet accounts below ``-NEGATIVE_TOLERANCE``; empty when none."""
        if self._negatives is None:
            self._negatives = tuple(
                (account, balance)
                for account, balance in sorted(self._balances.items())
                if _floored(account) and balance < -NEGATIVE_TOLERANCE
            )
        return self._negatives

    def verify(self) -> Reconciliation:
        """Reconcile, check the free-cash identity from inception and the balance floors.

        Raises:
            ReconciliationError: if the residual or the cash identity exceeds tolerance, or
                an unsigned balance-sheet balance is below its floor.
        """
        reconciliation = self.reconcile()
        if not reconciliation.within_tolerance:
            raise ReconciliationError(f"NAV - equity = {reconciliation.residual:.3e}")
        identity = self.cash_identity()
        if not identity.within_tolerance:
            raise ReconciliationError(f"free-cash identity residual {identity.residual:.3e}")
        negatives = self.negative_balances()
        if negatives:
            account, balance = negatives[0]
            raise ReconciliationError(f"{account.label()} is {balance:.15g}")
        return reconciliation

    @property
    def entries(self) -> tuple[Entry, ...]:
        """Immutable log of posted entries in posting order."""
        return tuple(self._entries)

    @property
    def entry_count(self) -> int:
        """Number of entries posted."""
        return len(self._entries)

    def entries_from(self, start: int) -> tuple[Entry, ...]:
        """Entries posted from position ``start`` of the log on, in posting order."""
        return tuple(self._entries[start:])

    def export_entries(self) -> list[dict[str, str | int | float | None]]:
        """Plain-data export of the entry log."""
        return [entry.as_record() for entry in self._entries]
