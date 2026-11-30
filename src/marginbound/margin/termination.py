"""Fund failure, grace and termination terms of the derivatives agreements.

Grace. The payment rule of the event engine marks an obligation owed to a dealer overdue
instead of failed when the agreement grants a grace period; ``overdue_to`` reads such
obligations from the obligation book. While the fund is overdue to a dealer, that dealer
suspends its own margin payments.

NAV-decline termination (optional, off in the reference). When NAV at the close of
``t - 1`` is at or below ``nav_decline_fraction`` of opening NAV, the dealer whose agreement
enables the term terminates at the open of ``t``. From then no margin, independent amount
or collateral interest moves with it. The close-out value is fixed at the close of
``t + nav_decline_valuation_lag_days``:

    N_k = V_k + U_k - R_k + Q_k,

with ``U_k`` the collateral interest accrued and unpaid, owed to the fund less owed by it,
and no credit loss. At the valuation the netting set's derivative balances, ``R_k``,
``Q_k`` and the collateral-interest balances are reclassified into one close-out balance:
a close-out payable ``-N_k`` when ``N_k <= 0``, a close-out receivable ``N_k`` otherwise;
NAV is unchanged. The dealer has not defaulted, so the receivable is an ordinary unsigned
asset, received once in cash, and not a claim on an estate. The trades leave the portfolio
and are no longer revalued. Either party pays its amount at the cash deadline on
``t + nav_decline_settlement_lag_days``; non-payment by the fund is a liquidity failure. The
independent amount is released after the payment and is free from
``t + nav_decline_ia_free_lag_days``. The reclassification is the institution's
termination of a netting set into a close-out balance (``terminate_netting_set``).

Representation residue. Repeated revaluation can leave a balance of a netting set a few
units of the last place below zero. Before a termination such a balance, within the
ledger's negative tolerance, is moved to the opposite account of its pair (derivative
receivable and payable, margin posted and received, collateral interest receivable and
payable), which leaves every net amount and NAV unchanged (``residue_entries``).

Dealer default. The dealer-default notice, given at the default-and-termination position
of the default day, carries the close-out dates; ``dealer_defaults`` reads them. From the
open of the default day no variation margin, independent amount or collateral interest
moves with the dealer, and ``closed_dealers`` names every dealer whose agreement has ended
by a day, by termination or by default.

Amounts are USD millions.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

from marginbound.config.schema import TerminationTerms
from marginbound.counterparty.types import (
    DEALER_DEFAULT_NOTICE,
    CloseOutDates,
    CounterpartyError,
    parse_dealer_default_notice,
)
from marginbound.funding.actions import variation_margin_contract
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.ledger import NEGATIVE_TOLERANCE, Entry, EntryCategory, LedgerError
from marginbound.institution.positions import EventPosition
from marginbound.institution.state import (
    InstitutionState,
    NettingSetTermination,
    StateError,
    TerminationBalance,
)
from marginbound.simulation.errors import ComputationalError, InvalidInputError
from marginbound.simulation.obligations import Obligation, ObligationBook
from marginbound.simulation.plain import PlainValue
from marginbound.simulation.policy import Notice, TermValue

TERMINATION: Final = "termination"
"""Notice subject: ``(dealer, termination_day, valuation_day, settlement_day,
release_day)``, given at the default-and-termination position of the termination day."""
CLOSE_OUT_AMOUNT: Final = "close_out_amount"
"""Notice subject: ``(dealer, valuation_day, settlement_day, amount)``, the fixed
settlement amount ``N_k`` (positive when owed to the fund), given at the valuation."""
NAV_TOLERANCE: Final = 1e-12
"""Representation guard on the comparison of NAV with the termination level, USD
millions."""


class TerminationError(ComputationalError):
    """Raised for an invalid termination input; inside a path it ends the path with a
    computational status."""


def _day(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TerminationError(f"{name} must be a non-negative integer day, got {value!r}")
    return value


# Grace ----------------------------------------------------------------------------------


def overdue_to(book: ObligationBook, dealer: str) -> tuple[Obligation, ...]:
    """Obligations owed to a dealer and overdue within a grace period."""
    return tuple(obligation for obligation in book.overdue() if obligation.counterparty == dealer)


def suspends_payments(terms: TerminationTerms, book: ObligationBook, dealer: str) -> bool:
    """True when the dealer suspends its own margin payments: the agreement says so and the
    fund is overdue to the dealer."""
    return terms.grace_suspends_dealer_payments and bool(overdue_to(book, dealer))


# NAV-decline termination ----------------------------------------------------------------


def nav_decline_triggered(prior_nav: float, opening_nav: float, fraction: float) -> bool:
    """True when NAV at the prior close is at or below ``fraction`` of opening NAV.

    Raises:
        TerminationError: If an input is not finite.
    """
    for name, value in (("prior NAV", prior_nav), ("opening NAV", opening_nav)):
        if not math.isfinite(value):
            raise TerminationError(f"{name} must be finite, got {value!r}")
    if not (math.isfinite(fraction) and 0.0 < fraction < 1.0):
        raise TerminationError(f"the termination fraction must be in (0, 1), got {fraction!r}")
    return prior_nav <= fraction * opening_nav + NAV_TOLERANCE


@dataclass(frozen=True, slots=True)
class TerminationSchedule:
    """Dates of a NAV-decline termination of one agreement.

    Attributes:
        dealer: Dealer of the terminated agreement.
        termination_day: Day at whose open the agreement terminates.
        valuation_day: Day at whose close the close-out value is fixed.
        settlement_day: Day at whose cash deadline the close-out amount is paid.
        release_day: Day from which the independent amount is free.

    Raises:
        InvalidInputError: If the dates are not in order: the amount must be fixed before
            the settlement day so that it is notified by then, and the independent amount
            is released after the payment.
    """

    dealer: str
    termination_day: int
    valuation_day: int
    settlement_day: int
    release_day: int

    def __post_init__(self) -> None:
        if not (isinstance(self.dealer, str) and self.dealer.strip()):
            raise InvalidInputError("a termination names its dealer")
        days = (self.termination_day, self.valuation_day, self.settlement_day, self.release_day)
        for value in days:
            _day(value, "termination date")
        if not (
            1 <= self.termination_day <= self.valuation_day < self.settlement_day
            and self.settlement_day < self.release_day
        ):
            raise InvalidInputError(
                f"{self.dealer}: NAV-decline termination needs termination <= valuation < "
                f"settlement < release, got days {days}"
            )

    @classmethod
    def from_terms(cls, dealer: str, day: int, terms: TerminationTerms) -> TerminationSchedule:
        """Schedule of a termination at the open of ``day`` under the agreement's terms."""
        return cls(
            dealer=dealer,
            termination_day=day,
            valuation_day=day + terms.nav_decline_valuation_lag_days,
            settlement_day=day + terms.nav_decline_settlement_lag_days,
            release_day=day + terms.nav_decline_ia_free_lag_days,
        )

    def notice_value(self) -> TermValue:
        """Content of the termination notice."""
        return (
            self.dealer,
            self.termination_day,
            self.valuation_day,
            self.settlement_day,
            self.release_day,
        )

    @classmethod
    def from_notice(cls, notice: Notice) -> TerminationSchedule:
        """The schedule a termination notice carries.

        Raises:
            TerminationError: If the notice is not a well-formed termination notice.
        """
        value = notice.value
        if notice.subject != TERMINATION or not isinstance(value, tuple) or len(value) != 5:
            raise TerminationError(f"malformed termination notice {value!r}")
        dealer, *days = value
        if not isinstance(dealer, str) or not all(
            isinstance(d, int) and not isinstance(d, bool) for d in days
        ):
            raise TerminationError(f"malformed termination notice {value!r}")
        termination, valuation, settlement, release = (int(d) for d in days if isinstance(d, int))
        return cls(dealer, termination, valuation, settlement, release)

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "dealer": self.dealer,
            "termination_day": self.termination_day,
            "valuation_day": self.valuation_day,
            "settlement_day": self.settlement_day,
            "release_day": self.release_day,
        }


def terminations(notices: Iterable[Notice]) -> tuple[TerminationSchedule, ...]:
    """Every termination notified, in the order given."""
    return tuple(
        TerminationSchedule.from_notice(notice)
        for notice in notices
        if notice.subject == TERMINATION
    )


def terminated_dealers(notices: Iterable[Notice], day: int) -> frozenset[str]:
    """Dealers whose agreement has terminated at the open of ``day`` or earlier."""
    return frozenset(
        schedule.dealer for schedule in terminations(notices) if schedule.termination_day <= day
    )


def fixed_close_outs(notices: Iterable[Notice]) -> Mapping[str, float]:
    """Fixed close-out amount ``N_k`` of each terminated dealer, positive when owed to the
    fund.

    Raises:
        TerminationError: If a close-out notice is malformed.
    """
    amounts: dict[str, float] = {}
    for notice in notices:
        if notice.subject != CLOSE_OUT_AMOUNT:
            continue
        value = notice.value
        if not isinstance(value, tuple) or len(value) != 4:
            raise TerminationError(f"malformed close-out notice {value!r}")
        dealer, amount = value[0], value[3]
        if not isinstance(dealer, str) or isinstance(amount, bool):
            raise TerminationError(f"malformed close-out notice {value!r}")
        if not isinstance(amount, int | float):
            raise TerminationError(f"malformed close-out notice {value!r}")
        amounts[dealer] = float(amount)
    return amounts


@dataclass(frozen=True, slots=True)
class CloseOutBalances:
    """Balances of one dealer's netting set and margin at a close-out valuation.

    Attributes:
        dealer: Dealer.
        value: ``V_k``, value of the netting set at the valuation close, positive for a
            claim of the fund.
        derivative_receivable: Ledger balance ``max(V_k, 0)``.
        derivative_payable: Ledger balance ``max(-V_k, 0)``.
        received: ``R_k``, variation margin received and not returned.
        posted: ``Q_k``, variation margin posted and not returned.
        interest_receivable: Collateral interest accrued and unpaid, owed to the fund.
        interest_payable: Collateral interest accrued and unpaid, owed by the fund.
    """

    dealer: str
    value: float
    derivative_receivable: float
    derivative_payable: float
    received: float
    posted: float
    interest_receivable: float
    interest_payable: float

    @property
    def unpaid(self) -> float:
        """``U_k``: interest owed to the fund less interest owed by it."""
        return self.interest_receivable - self.interest_payable

    @property
    def amount(self) -> float:
        """``N_k = V_k + U_k - R_k + Q_k``; positive when owed to the fund."""
        return math.fsum(
            (
                self.derivative_receivable,
                -self.derivative_payable,
                self.interest_receivable,
                -self.interest_payable,
                -self.received,
                self.posted,
            )
        )

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "dealer": self.dealer,
            "value": self.value,
            "received": self.received,
            "posted": self.posted,
            "unpaid": self.unpaid,
            "amount": self.amount,
        }


def close_out_balances(state: InstitutionState, dealer: str) -> CloseOutBalances:
    """Balances of a dealer read from the ledger and the last valuation.

    Raises:
        TerminationError: If the dealer has no netting set in the portfolio or the ledger's
            derivative balances differ from the last valuation.
    """
    values = state.netting_set_values()
    if dealer not in values:
        raise TerminationError(f"{dealer} has no netting set to close out")
    ledger = state.ledger
    contract = variation_margin_contract(dealer)
    balances = CloseOutBalances(
        dealer=dealer,
        value=values[dealer],
        derivative_receivable=ledger.balance(Account(AccountType.DERIVATIVE_RECEIVABLE, dealer)),
        derivative_payable=ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer)),
        received=ledger.balance(Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer)),
        posted=ledger.balance(Account(AccountType.VARIATION_MARGIN_POSTED, dealer)),
        interest_receivable=ledger.balance(
            Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, contract)
        ),
        interest_payable=ledger.balance(Account(AccountType.COLLATERAL_INTEREST_PAYABLE, contract)),
    )
    booked = balances.derivative_receivable - balances.derivative_payable
    if abs(booked - balances.value) > 1e-9:
        raise TerminationError(
            f"{dealer}: derivative balances {booked!r} differ from the valuation {balances.value!r}"
        )
    return balances


def close_out_account(dealer: str, amount: float) -> Account:
    """Account carrying a fixed NAV-decline close-out amount: the close-out payable when the
    fund owes it (``N_k <= 0``), the close-out receivable from the dealer otherwise."""
    if amount <= 0.0:
        return Account(AccountType.CLOSE_OUT_PAYABLE, dealer)
    return Account(AccountType.CLOSE_OUT_RECEIVABLE, dealer)


def close_out_entries(
    day: int, position: EventPosition, balances: CloseOutBalances
) -> tuple[Entry, ...]:
    """Reclassification of a dealer's balances into its fixed close-out balance.

    Every balance that raises the close-out balance is moved first, so that no
    intermediate balance falls below zero; NAV is unchanged.
    """
    dealer = balances.dealer
    amount = balances.amount
    target = close_out_account(dealer, amount)
    owed_by_fund = target.kind is AccountType.CLOSE_OUT_PAYABLE
    contract = variation_margin_contract(dealer)
    assets = (
        (Account(AccountType.DERIVATIVE_RECEIVABLE, dealer), balances.derivative_receivable),
        (Account(AccountType.VARIATION_MARGIN_POSTED, dealer), balances.posted),
        (
            Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, contract),
            balances.interest_receivable,
        ),
    )
    liabilities = (
        (Account(AccountType.DERIVATIVE_PAYABLE, dealer), balances.derivative_payable),
        (Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer), balances.received),
        (Account(AccountType.COLLATERAL_INTEREST_PAYABLE, contract), balances.interest_payable),
    )
    raising: list[Entry] = []
    lowering: list[Entry] = []

    def entry(debit: Account, credit: Account, value: float, memo: str) -> Entry:
        return Entry(
            day=day,
            position=position,
            category=EntryCategory.RECLASSIFICATION,
            debit=debit,
            credit=credit,
            amount=value,
            contract=dealer,
            memo=memo,
        )

    for account, value in assets:
        if value <= 0.0:
            continue
        item = entry(target, account, value, f"{account.label()} into the close-out balance")
        (lowering if owed_by_fund else raising).append(item)
    for account, value in liabilities:
        if value <= 0.0:
            continue
        item = entry(account, target, value, f"{account.label()} into the close-out balance")
        (raising if owed_by_fund else lowering).append(item)
    return (*raising, *lowering)


def residue_entries(
    state: InstitutionState,
    dealer: str,
    interest_contract: str,
    *,
    day: int,
    position: EventPosition,
) -> tuple[Entry, ...]:
    """Entries moving each balance of a dealer's netting set that lies below zero by no more
    than the ledger's negative tolerance to the opposite account of its pair.

    The pairs are the derivative receivable and payable, margin posted (an asset) and
    received (a liability), and collateral interest receivable and payable under
    ``interest_contract``. Each entry debits the asset of the pair and credits the
    liability by the residue, so the net of the pair, every other balance and NAV are
    unchanged. A balance further below zero is left for the termination to refuse.
    """
    pairs = (
        (
            Account(AccountType.DERIVATIVE_RECEIVABLE, dealer),
            Account(AccountType.DERIVATIVE_PAYABLE, dealer),
        ),
        (
            Account(AccountType.VARIATION_MARGIN_POSTED, dealer),
            Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer),
        ),
        (
            Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, interest_contract),
            Account(AccountType.COLLATERAL_INTEREST_PAYABLE, interest_contract),
        ),
    )
    entries: list[Entry] = []
    for asset, liability in pairs:
        for account in (asset, liability):
            balance = state.ledger.balance(account)
            if not -NEGATIVE_TOLERANCE <= balance < 0.0:
                continue
            entries.append(
                Entry(
                    day=day,
                    position=position,
                    category=EntryCategory.RECLASSIFICATION,
                    debit=asset,
                    credit=liability,
                    amount=-balance,
                    contract=dealer,
                    memo=f"rounding residue of {account.label()} moved within its pair",
                )
            )
    return tuple(entries)


def terminate_netting_set(
    state: InstitutionState, dealer: str, *, day: int, position: EventPosition
) -> NettingSetTermination:
    """Terminate a dealer's netting set without default at its close-out valuation.

    The institution reclassifies the derivative balances, ``R_k``, ``Q_k`` and the
    collateral-interest balances into the close-out payable ``-N_k`` when ``N_k <= 0``, the
    close-out receivable ``N_k`` otherwise, with the entries of ``close_out_entries``; NAV
    is unchanged and no credit loss arises. The trades leave the portfolio, so later
    revaluations and reconciliations leave the dealer out.

    Representation residue below zero is first moved within its pair
    (``residue_entries``).

    Raises:
        TerminationError: If the dealer has no netting set, was terminated before, or the
            institution refuses the termination; the state is then unchanged.
    """
    contract = variation_margin_contract(dealer)
    try:
        residue = residue_entries(state, dealer, contract, day=day, position=position)
        if residue:
            state.ledger.post_all(residue)
        return state.terminate_netting_set(
            dealer,
            day=day,
            position=position,
            interest_contract=contract,
            into=TerminationBalance.CLOSE_OUT,
        )
    except (StateError, LedgerError) as error:
        raise TerminationError(f"{dealer}: {error}") from error


# Dealer default -------------------------------------------------------------------------


def dealer_defaults(notices: Iterable[Notice]) -> Mapping[str, CloseOutDates]:
    """Close-out dates of every dealer in default, by dealer, in the order notified.

    Raises:
        TerminationError: If a dealer-default notice is malformed or names a dealer twice.
    """
    defaults: dict[str, CloseOutDates] = {}
    for notice in notices:
        if notice.subject != DEALER_DEFAULT_NOTICE:
            continue
        try:
            dealer, dates = parse_dealer_default_notice(notice.value)
        except CounterpartyError as error:
            raise TerminationError(str(error)) from error
        if dealer in defaults:
            raise TerminationError(f"{dealer} is notified in default twice")
        defaults[dealer] = dates
    return defaults


def defaulted_dealers(notices: Iterable[Notice], day: int) -> frozenset[str]:
    """Dealers in default at the open of ``day``: default determined on ``day`` or before."""
    return frozenset(
        dealer for dealer, dates in dealer_defaults(notices).items() if dates.default_day <= day
    )


def closed_dealers(notices: Iterable[Notice], day: int) -> frozenset[str]:
    """Dealers with which nothing moves from the open of ``day``: their agreement has
    terminated on NAV decline, or they are in default."""
    given = tuple(notices)
    return terminated_dealers(given, day) | defaulted_dealers(given, day)
