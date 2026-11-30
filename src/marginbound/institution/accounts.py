"""Chart of accounts of the fund.

All balances are in USD millions. An account is an account type plus an optional key that
names the dealer, repo tranche, security line or contract it belongs to. Balances are read
in the natural sign of the account: debit-positive for assets, credit-positive for the
contra-asset, liabilities and equity. Balance-sheet balances are floored at zero, except
the claim on the estate of a defaulted dealer, which is signed.

The netting set, the derivatives agreement and the independent-amount custodian of a dealer
are keyed by the dealer identifier: each dealer has one netting set.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class AccountError(ValueError):
    """Raised when an account is built with a key that does not match its type."""


class AccountClass(StrEnum):
    """Balance-sheet class of an account type."""

    ASSET = "asset"
    CONTRA_ASSET = "contra_asset"
    LIABILITY = "liability"
    EQUITY = "equity"


class NormalSide(StrEnum):
    """Side on which an account's balance is positive."""

    DEBIT = "debit"
    CREDIT = "credit"


class KeyKind(StrEnum):
    """What the key of an account names."""

    NONE = "none"
    DEALER = "dealer"
    TRANCHE = "tranche"
    SECURITY_LINE = "security_line"
    CONTRACT = "contract"


class AttributionCategory(StrEnum):
    """Categories of the daily NAV attribution, one profit-and-loss account each.

    Clean-price change, change in accrued interest and coupons received sum to the change
    in dirty value of the securities.
    """

    CLEAN_PRICE = "clean_price"
    ACCRUED_INTEREST = "accrued_interest"
    COUPONS = "coupons"
    DERIVATIVE_VALUE = "derivative_value"
    COLLATERAL_INTEREST = "collateral_interest"
    FUNDING_COST = "funding_cost"
    """Funding interest and fees."""
    TRANSACTION_COST = "transaction_cost"
    CREDIT_LOSS = "credit_loss"


class AccountType(StrEnum):
    """Account types of the fund's ledger."""

    # Assets
    FREE_CASH = "free_cash"
    RESTRICTED_CASH = "restricted_cash"
    """Received variation margin held restricted, by dealer."""
    SECURITIES = "securities"
    """Securities at dirty mark, by line, all locations."""
    CASH_MARGIN_REPO_LENDER = "cash_margin_repo_lender"
    CASH_MARGIN_STANDBY_LENDER = "cash_margin_standby_lender"
    CASH_INDEPENDENT_AMOUNT = "cash_independent_amount"
    """Cash posted as independent amount at the custodian of a dealer."""
    DERIVATIVE_RECEIVABLE = "derivative_receivable"
    """``max(V_k, 0)`` for the netting set of a dealer."""
    VARIATION_MARGIN_POSTED = "variation_margin_posted"
    """``Q_k``: cash variation margin posted to a dealer and not yet returned."""
    COLLATERAL_INTEREST_RECEIVABLE = "collateral_interest_receivable"
    SALE_RECEIVABLE = "sale_receivable"
    """Gross proceeds of executed sales not yet settled, by line."""
    COUPON_RECEIVABLE = "coupon_receivable"
    """Coupon on a security sold across a coupon date, by line."""
    CLAIM_ON_ESTATE = "claim_on_estate"
    """Claim on the estate of a defaulted dealer; signed, positive when owed to the fund."""
    CLOSE_OUT_RECEIVABLE = "close_out_receivable"
    """Close-out amount owed to the fund by a dealer that terminated without defaulting
    (NAV-decline termination), fixed at the valuation and not yet received."""
    # Contra-asset
    LOSS_ALLOWANCE = "loss_allowance"
    """Loss allowance against the claim on the estate of a dealer."""
    # Liabilities
    REPO_PRINCIPAL = "repo_principal"
    INCREMENTAL_BORROWING = "incremental_borrowing"
    STANDBY_DRAWN = "standby_drawn"
    ACCRUED_INTEREST_AND_FEES_PAYABLE = "accrued_interest_and_fees_payable"
    VARIATION_MARGIN_RECEIVED = "variation_margin_received"
    """``R_k``: cash variation margin received from a dealer and not yet returned."""
    DERIVATIVE_PAYABLE = "derivative_payable"
    """``max(-V_k, 0)`` for the netting set of a dealer."""
    COLLATERAL_INTEREST_PAYABLE = "collateral_interest_payable"
    SALE_COST_PAYABLE = "sale_cost_payable"
    CLOSE_OUT_PAYABLE = "close_out_payable"
    # Equity
    OPENING_EQUITY = "opening_equity"
    PNL_CLEAN_PRICE = "pnl_clean_price"
    PNL_ACCRUED_INTEREST = "pnl_accrued_interest"
    PNL_COUPONS = "pnl_coupons"
    PNL_DERIVATIVE_VALUE = "pnl_derivative_value"
    PNL_COLLATERAL_INTEREST = "pnl_collateral_interest"
    PNL_FUNDING_COST = "pnl_funding_cost"
    PNL_TRANSACTION_COST = "pnl_transaction_cost"
    PNL_CREDIT_LOSS = "pnl_credit_loss"

    @property
    def account_class(self) -> AccountClass:
        """Balance-sheet class."""
        return _CLASSES[self]

    @property
    def normal_side(self) -> NormalSide:
        """Side on which the balance is positive."""
        if self.account_class is AccountClass.ASSET:
            return NormalSide.DEBIT
        return NormalSide.CREDIT

    @property
    def key_kind(self) -> KeyKind:
        """What the key of an account of this type names."""
        return _KEY_KINDS[self]

    @property
    def attribution(self) -> AttributionCategory | None:
        """Attribution category of a profit-and-loss account; None for every other type."""
        return _ATTRIBUTION.get(self)

    @property
    def is_balance_sheet(self) -> bool:
        """True for assets, the contra-asset and liabilities."""
        return self.account_class is not AccountClass.EQUITY

    @property
    def is_signed(self) -> bool:
        """True for a balance-sheet account whose balance may take either sign.

        Only the claim on the estate of a defaulted dealer is signed: it carries
        ``V_k - R_k + Q_k + U_k`` from default to close-out, which is negative when the fund
        owes the estate. Every other balance-sheet account is floored at zero.
        """
        return self in _SIGNED


_ASSETS: Final = (
    AccountType.FREE_CASH,
    AccountType.RESTRICTED_CASH,
    AccountType.SECURITIES,
    AccountType.CASH_MARGIN_REPO_LENDER,
    AccountType.CASH_MARGIN_STANDBY_LENDER,
    AccountType.CASH_INDEPENDENT_AMOUNT,
    AccountType.DERIVATIVE_RECEIVABLE,
    AccountType.VARIATION_MARGIN_POSTED,
    AccountType.COLLATERAL_INTEREST_RECEIVABLE,
    AccountType.SALE_RECEIVABLE,
    AccountType.COUPON_RECEIVABLE,
    AccountType.CLAIM_ON_ESTATE,
    AccountType.CLOSE_OUT_RECEIVABLE,
)
_LIABILITIES: Final = (
    AccountType.REPO_PRINCIPAL,
    AccountType.INCREMENTAL_BORROWING,
    AccountType.STANDBY_DRAWN,
    AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE,
    AccountType.VARIATION_MARGIN_RECEIVED,
    AccountType.DERIVATIVE_PAYABLE,
    AccountType.COLLATERAL_INTEREST_PAYABLE,
    AccountType.SALE_COST_PAYABLE,
    AccountType.CLOSE_OUT_PAYABLE,
)
_SIGNED: Final = frozenset({AccountType.CLAIM_ON_ESTATE})
_ATTRIBUTION: Final[dict[AccountType, AttributionCategory]] = {
    AccountType.PNL_CLEAN_PRICE: AttributionCategory.CLEAN_PRICE,
    AccountType.PNL_ACCRUED_INTEREST: AttributionCategory.ACCRUED_INTEREST,
    AccountType.PNL_COUPONS: AttributionCategory.COUPONS,
    AccountType.PNL_DERIVATIVE_VALUE: AttributionCategory.DERIVATIVE_VALUE,
    AccountType.PNL_COLLATERAL_INTEREST: AttributionCategory.COLLATERAL_INTEREST,
    AccountType.PNL_FUNDING_COST: AttributionCategory.FUNDING_COST,
    AccountType.PNL_TRANSACTION_COST: AttributionCategory.TRANSACTION_COST,
    AccountType.PNL_CREDIT_LOSS: AttributionCategory.CREDIT_LOSS,
}
_CLASSES: Final[dict[AccountType, AccountClass]] = {
    **dict.fromkeys(_ASSETS, AccountClass.ASSET),
    AccountType.LOSS_ALLOWANCE: AccountClass.CONTRA_ASSET,
    **dict.fromkeys(_LIABILITIES, AccountClass.LIABILITY),
    AccountType.OPENING_EQUITY: AccountClass.EQUITY,
    **dict.fromkeys(_ATTRIBUTION, AccountClass.EQUITY),
}
_KEY_KINDS: Final[dict[AccountType, KeyKind]] = {
    AccountType.FREE_CASH: KeyKind.NONE,
    AccountType.RESTRICTED_CASH: KeyKind.DEALER,
    AccountType.SECURITIES: KeyKind.SECURITY_LINE,
    AccountType.CASH_MARGIN_REPO_LENDER: KeyKind.NONE,
    AccountType.CASH_MARGIN_STANDBY_LENDER: KeyKind.NONE,
    AccountType.CASH_INDEPENDENT_AMOUNT: KeyKind.DEALER,
    AccountType.DERIVATIVE_RECEIVABLE: KeyKind.DEALER,
    AccountType.VARIATION_MARGIN_POSTED: KeyKind.DEALER,
    AccountType.COLLATERAL_INTEREST_RECEIVABLE: KeyKind.CONTRACT,
    AccountType.SALE_RECEIVABLE: KeyKind.SECURITY_LINE,
    AccountType.COUPON_RECEIVABLE: KeyKind.SECURITY_LINE,
    AccountType.CLAIM_ON_ESTATE: KeyKind.DEALER,
    AccountType.CLOSE_OUT_RECEIVABLE: KeyKind.DEALER,
    AccountType.LOSS_ALLOWANCE: KeyKind.DEALER,
    AccountType.REPO_PRINCIPAL: KeyKind.TRANCHE,
    AccountType.INCREMENTAL_BORROWING: KeyKind.NONE,
    AccountType.STANDBY_DRAWN: KeyKind.NONE,
    AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE: KeyKind.CONTRACT,
    AccountType.VARIATION_MARGIN_RECEIVED: KeyKind.DEALER,
    AccountType.DERIVATIVE_PAYABLE: KeyKind.DEALER,
    AccountType.COLLATERAL_INTEREST_PAYABLE: KeyKind.CONTRACT,
    AccountType.SALE_COST_PAYABLE: KeyKind.SECURITY_LINE,
    AccountType.CLOSE_OUT_PAYABLE: KeyKind.DEALER,
    AccountType.OPENING_EQUITY: KeyKind.NONE,
    **dict.fromkeys(_ATTRIBUTION, KeyKind.NONE),
}


@dataclass(frozen=True, slots=True, order=True)
class Account:
    """An account of the ledger: a type and, where the type requires one, a key.

    Raises:
        AccountError: if a key is missing for a keyed type, given for an unkeyed type, or
            empty.
    """

    kind: AccountType
    key: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, AccountType):
            raise AccountError(f"account type must be an AccountType, got {self.kind!r}")
        needs_key = self.kind.key_kind is not KeyKind.NONE
        if needs_key and self.key is None:
            raise AccountError(f"{self.kind} needs a {self.kind.key_kind} key")
        if not needs_key and self.key is not None:
            raise AccountError(f"{self.kind} takes no key")
        if self.key is not None and (not isinstance(self.key, str) or not self.key.strip()):
            raise AccountError(f"{self.kind} key must be a non-empty string")

    @property
    def account_class(self) -> AccountClass:
        """Balance-sheet class of the account."""
        return self.kind.account_class

    def label(self) -> str:
        """Readable label such as ``"securities[T5]"``."""
        return str(self.kind) if self.key is None else f"{self.kind}[{self.key}]"


FREE_CASH: Final = Account(AccountType.FREE_CASH)
OPENING_EQUITY: Final = Account(AccountType.OPENING_EQUITY)
PNL_TYPES: Final[dict[AttributionCategory, AccountType]] = {
    category: kind for kind, category in _ATTRIBUTION.items()
}


def pnl_account(category: AttributionCategory) -> Account:
    """Profit-and-loss account of an attribution category.

    Raises:
        AccountError: if ``category`` is not an AttributionCategory.
    """
    if not isinstance(category, AttributionCategory):
        raise AccountError(f"attribution category expected, got {category!r}")
    return Account(PNL_TYPES[category])


def account_types(account_class: AccountClass) -> tuple[AccountType, ...]:
    """Account types of a class, in declaration order."""
    return tuple(kind for kind in AccountType if kind.account_class is account_class)
