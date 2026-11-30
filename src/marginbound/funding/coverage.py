"""Coverage of the repo pool and the amount it secures.

The repo pool secures every repo tranche and incremental borrowing from the lender. Its
coverage on business day ``t`` is valued on the dirty marks of the close of ``t - 1`` at the
haircut of the day's test:

``T(1 - h) + v K >= R``

with ``T`` the pooled Treasuries not sold at an executed close, ``K`` the cash margin held by
the lender less any cash already released and awaiting payment, ``v`` its valuation
percentage and ``R`` the amount secured pro forma for the day:

``R = principal + accrued interest - repo dues of the day's securities window
- overnight prepayment from unwinds settling that day``.

The repo dues are the legs, of the lender's outstanding obligations due at the
secured-funding payments of the day, that pay down repo principal, incremental borrowing or
their accrued interest. An unwind settling on the day applies its net proceeds to every
amount due to the lender in that window (repo, incremental and standby), then prepays the
uncommitted tranches; only the prepayment lowers ``R`` beyond the dues, which are removed
whatever pays them.

At the decision position the same position is extended by the changes recorded by the
handlers accepted so far (``PendingChanges``) and by the cash part of a deficit called that
day, which reaches the pool as cash margin at the cash deadline.

Money-market interest is simple interest on the balance at the configured day count. Amounts
are USD millions; quantities are line units; rates and haircuts are decimals.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from marginbound.config.schema import Commitment, DayCount, FundConfig
from marginbound.funding.actions import INCREMENTAL, STANDBY_INTEREST_CONTRACT
from marginbound.funding.collateral import (
    CollateralLine,
    Coverage,
    close_unit_value,
    coverage,
    held_lines,
    repo_haircuts,
    repo_secured_amount,
    with_changes,
)
from marginbound.funding.saleterms import sale_settlements
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import REPO_POOL, Location, SaleStage
from marginbound.institution.positions import EventPosition
from marginbound.institution.state import LineMark
from marginbound.market.daycount import act_360, act_365
from marginbound.simulation.errors import ComputationalError, InvalidInputError
from marginbound.simulation.obligations import Obligation, ObligationBook, ObligationKind
from marginbound.simulation.policy import Notice

COVERAGE_TOLERANCE: Final = 1e-9
"""Largest shortfall, USD millions, accepted when an action is validated against the
coverage of the pool; the tolerance of the hand-calculated ledger cases."""

_STANDBY_DUE_KINDS: Final = (ObligationKind.STANDBY_INTEREST, ObligationKind.STANDBY_PRINCIPAL)


class RepoError(ComputationalError):
    """Raised when the repo contract cannot be computed on a path; ends the path with a
    computational status."""


class RepoConfigurationError(InvalidInputError):
    """Raised for repo terms or funding conditions the repo component cannot honour; ends
    the path with status ``invalid_input``."""


# Interest -------------------------------------------------------------------------------


def accrual_fraction(day_count: DayCount, start: dt.date, end: dt.date) -> float:
    """Year fraction of the accrual period from ``start`` to ``end``.

    ACT/360 and ACT/365 divide the calendar days by 360 and 365; ACT/ACT (ISDA) divides the
    days falling in each calendar year by the length of that year.

    Raises:
        RepoError: If ``end`` precedes ``start``.
    """
    if end < start:
        raise RepoError(f"an accrual period cannot end on {end} before it starts on {start}")
    match day_count:
        case DayCount.ACT_360:
            return act_360(start, end)
        case DayCount.ACT_365:
            return act_365(start, end)
        case DayCount.ACT_ACT:
            fraction = 0.0
            for year in range(start.year, end.year + 1):
                first = max(start, dt.date(year, 1, 1))
                last = min(end, dt.date(year + 1, 1, 1))
                length = (dt.date(year + 1, 1, 1) - dt.date(year, 1, 1)).days
                fraction += max((last - first).days, 0) / length
            return fraction
    raise RepoError(f"unknown day count {day_count!r}")


def period_interest(
    balance: float, annual_rate: float, start: dt.date, end: dt.date, day_count: DayCount
) -> float:
    """Simple interest on ``balance`` at ``annual_rate`` over the accrual period, USD
    millions.

    Raises:
        RepoError: If the balance is negative or not finite, or the rate is not finite or is
            negative on a positive balance (a negative funding rate is not supported by the
            accrual entries).
    """
    if not (math.isfinite(balance) and balance >= 0.0):
        raise RepoError(f"an interest-bearing balance is finite and non-negative, got {balance}")
    if not math.isfinite(annual_rate):
        raise RepoError(f"an interest rate is finite, got {annual_rate}")
    if balance == 0.0:
        return 0.0
    if annual_rate < 0.0:
        raise RepoError(f"a negative funding rate of {annual_rate!r} is not supported")
    return balance * annual_rate * accrual_fraction(day_count, start, end)


class NegativeRateError(InvalidInputError):
    """Raised for terms under which a funding or cash-margin rate would be negative on the
    path; ends the path with status ``invalid_input`` before day 1."""


def repo_rate_spreads(config: FundConfig) -> dict[str, float]:
    """Spread over the overnight rate of every repo funding and cash-margin rate, by name:
    each tranche's contractual spread, the renewal spread when a term tranche exists, the
    spread of incremental borrowing and that of interest on cash margin, decimals."""
    repo = config.repo
    spreads = {f"repo.{tranche.tranche_id}": tranche.spread for tranche in repo.tranches}
    if committed_tranches(config):
        spreads["repo.renewal"] = repo.renewal_spread
    spreads[INCREMENTAL] = config.uncommitted.spread
    spreads["repo.cash_margin"] = repo.cash_margin.interest_spread
    return spreads


def standby_rate_spreads(config: FundConfig) -> dict[str, float]:
    """Spread over the overnight rate of the standby drawn rate and of interest on its cash
    margin, by name, decimals."""
    standby = config.standby
    return {
        "standby.drawn": standby.drawn_spread,
        "standby.cash_margin": standby.cash_margin.interest_spread,
    }


def check_funding_rates(
    spreads: Mapping[str, float], overnight_rates: Iterable[float], where: str
) -> None:
    """Refuse terms under which a funding or cash-margin rate can be negative on the path.

    Interest accrues at the open of each day at the overnight rate of the previous close
    (the base rate plus the scenario's add-on in force) plus the contract's spread; the
    accrual entries carry no negative funding cost. Every rate is therefore checked at the
    lowest overnight rate of the closes from the as-of date to the day before the last day
    of the horizon.

    Args:
        spreads: Spread of each rate, by name, decimals.
        overnight_rates: Overnight rate of each close that sets an accrual, decimals.
        where: Contract named in the error.

    Raises:
        NegativeRateError: If a rate is negative at the lowest overnight rate, or a rate is
            not finite.
    """
    rates = tuple(overnight_rates)
    if not rates:
        return
    if not all(math.isfinite(rate) for rate in rates):
        raise NegativeRateError(f"{where}: an overnight rate of the path is not finite")
    lowest = min(rates)
    negative = {
        name: lowest + spread for name, spread in sorted(spreads.items()) if lowest + spread < 0.0
    }
    if negative:
        detail = ", ".join(f"{name} {rate!r}" for name, rate in negative.items())
        raise NegativeRateError(
            f"{where}: at the path's lowest overnight rate {lowest!r} these rates are "
            f"negative, which the accrual of funding cost does not support: {detail}"
        )


# Accounts secured by the pool -----------------------------------------------------------


def uncommitted_tranches(config: FundConfig) -> tuple[str, ...]:
    """Identifiers of the uncommitted (overnight) repo tranches, in configuration order."""
    return tuple(
        tranche.tranche_id
        for tranche in config.repo.tranches
        if tranche.commitment is Commitment.UNCOMMITTED
    )


def committed_tranches(config: FundConfig) -> tuple[str, ...]:
    """Identifiers of the committed (term) repo tranches, in configuration order."""
    return tuple(
        tranche.tranche_id
        for tranche in config.repo.tranches
        if tranche.commitment is Commitment.COMMITTED
    )


def secured_accounts(config: FundConfig) -> frozenset[Account]:
    """Liability accounts of the amount secured by the repo pool: the principal and accrued
    interest of every tranche and of incremental borrowing."""
    accounts: set[Account] = {
        Account(AccountType.INCREMENTAL_BORROWING),
        Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, INCREMENTAL),
    }
    for tranche in config.repo.tranches:
        accounts.add(Account(AccountType.REPO_PRINCIPAL, tranche.tranche_id))
        accounts.add(Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, tranche.tranche_id))
    return frozenset(accounts)


def uncommitted_principal(balances: Mapping[Account, float], config: FundConfig) -> float:
    """Principal of the uncommitted tranches, from ledger balances."""
    return math.fsum(
        balances.get(Account(AccountType.REPO_PRINCIPAL, tranche), 0.0)
        for tranche in uncommitted_tranches(config)
    )


def legs_paying(obligations: Iterable[Obligation], accounts: frozenset[Account]) -> float:
    """Sum of the settlement legs of ``obligations`` that debit one of ``accounts``."""
    return math.fsum(
        leg.amount
        for obligation in obligations
        for leg in obligation.settlement
        if leg.debit in accounts
    )


def lender_window_dues(book: ObligationBook, day: int, lender: str) -> tuple[Obligation, ...]:
    """Outstanding cash obligations to the lender settled at the secured-funding payments of
    a day, in settlement order."""
    return tuple(
        obligation
        for obligation in book.outstanding(day, EventPosition.SECURED_FUNDING_PAYMENTS)
        if obligation.counterparty == lender
    )


@dataclass(frozen=True, slots=True)
class ProForma:
    """Amount secured by the repo pool pro forma for a day.

    Attributes:
        secured: Principal plus accrued interest of every tranche and of incremental
            borrowing in the ledger, USD millions.
        dues: Repo principal and interest due to the lender in the day's securities
            window, USD millions.
        unwind_proceeds: Net proceeds of unwinds of pooled collateral settling on the day,
            USD millions.
        lender_dues: Every amount due to the lender in the day's securities window,
            standby included, to which unwind proceeds apply first, USD millions.
        prepayment: Uncommitted principal the unwind proceeds prepay, USD millions.
    """

    secured: float
    dues: float
    unwind_proceeds: float
    lender_dues: float
    prepayment: float

    @property
    def requirement(self) -> float:
        """``secured - dues - prepayment``, floored at zero."""
        return max(self.secured - self.dues - self.prepayment, 0.0)


def pro_forma(
    balances: Mapping[Account, float],
    config: FundConfig,
    book: ObligationBook,
    notices: Sequence[Notice],
    day: int,
) -> ProForma:
    """The amount secured by the repo pool pro forma for the payments due in the securities
    window of ``day`` and for the unwinds settling that day.

    Standby amounts due on the day that are not yet in the book are counted at the standby
    interest accrued in the ledger, the interest the standby facility pays daily; an amount
    so counted can only lower the prepayment, which keeps the test conservative.
    """
    lender = config.repo.lender_id
    dues = lender_window_dues(book, day, lender)
    repo_dues = legs_paying(dues, secured_accounts(config))
    every_due = math.fsum(obligation.amount for obligation in dues)
    standby_in_book = any(obligation.kind is ObligationKind.STANDBY_INTEREST for obligation in dues)
    if not standby_in_book:
        every_due += balances.get(
            Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, STANDBY_INTEREST_CONTRACT), 0.0
        )
    proceeds = math.fsum(
        settlement.net for settlement in sale_settlements(notices, day) if settlement.unwind
    )
    uncommitted_due = legs_paying(
        dues,
        frozenset(
            Account(AccountType.REPO_PRINCIPAL, tranche) for tranche in uncommitted_tranches(config)
        ),
    )
    prepayable = max(uncommitted_principal(balances, config) - uncommitted_due, 0.0)
    prepayment = min(max(proceeds - every_due, 0.0), prepayable)
    return ProForma(
        secured=repo_secured_amount(balances, config),
        dues=repo_dues,
        unwind_proceeds=proceeds,
        lender_dues=every_due,
        prepayment=prepayment,
    )


# The pool as the lender values it -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PoolPosition:
    """Collateral of the repo pool against the amount it secures, at one moment.

    Attributes:
        haircut: Haircut of the day's test.
        lines: Pooled Treasuries counted, valued at the close of the prior mark.
        cash: Cash margin counted, before its valuation percentage, USD millions.
        cash_valuation: Valuation percentage of cash margin.
        forthcoming_cash: Cash part of a deficit called today and not yet paid, which
            reaches the pool at the cash deadline, USD millions.
        requirement: Amount secured, USD millions.
    """

    haircut: float
    lines: tuple[CollateralLine, ...]
    cash: float
    cash_valuation: float
    forthcoming_cash: float
    requirement: float

    @property
    def coverage(self) -> Coverage:
        """Coverage of the requirement by the lines, the cash margin and the forthcoming
        cash."""
        return coverage(
            self.lines,
            self.requirement,
            cash=self.cash + self.forthcoming_cash,
            cash_valuation=self.cash_valuation,
        )

    @property
    def collateral_value(self) -> float:
        """Pooled securities after the haircut, USD millions."""
        return math.fsum(line.value for line in self.lines)

    def quantity(self, line: str) -> float:
        """Quantity of a line counted, line units."""
        return math.fsum(item.quantity for item in self.lines if item.line == line)

    def changed(
        self,
        quantities: Mapping[str, float],
        cash: float,
        secured: float,
        marks: Mapping[str, LineMark],
        config: FundConfig,
    ) -> PoolPosition:
        """The position after signed changes of the pooled quantities, the cash margin and
        the amount secured.

        The amount secured is floored at zero: a pending reduction beyond it (proceeds
        expected to repay everything the pool secures) leaves nothing secured.

        Raises:
            CollateralError: If a change takes a quantity below zero.
            RepoError: If it takes the cash margin below zero.
        """
        new_cash = self.cash + cash
        new_requirement = self.requirement + secured
        if new_cash < -COVERAGE_TOLERANCE:
            raise RepoError(f"a change takes the cash margin to {new_cash!r}")
        lines = with_changes(self.lines, quantities, marks, repo_haircuts(config, self.haircut))
        return PoolPosition(
            haircut=self.haircut,
            lines=lines,
            cash=max(new_cash, 0.0),
            cash_valuation=self.cash_valuation,
            forthcoming_cash=self.forthcoming_cash,
            requirement=max(new_requirement, 0.0),
        )

    def value_of(
        self, securities: Iterable[tuple[str, float]], marks: Mapping[str, LineMark]
    ) -> float:
        """Collateral value at the position's haircut of quantities of eligible lines."""
        return math.fsum(
            quantity * close_unit_value(marks[line]) * (1.0 - self.haircut)
            for line, quantity in securities
        )


def pool_position(
    config: FundConfig,
    *,
    holdings: Mapping[tuple[str, Location], float],
    flags: Mapping[tuple[str, Location, SaleStage], float],
    marks: Mapping[str, LineMark],
    balances: Mapping[Account, float],
    haircut: float,
    requirement: float,
    released_securities: Mapping[str, float] | None = None,
    released_cash: float = 0.0,
    forthcoming_cash: float = 0.0,
) -> PoolPosition:
    """The repo pool on the state's balances and inventory.

    Args:
        config: Fund configuration.
        holdings: Quantity by (line, location), as ``Inventory.holdings``.
        flags: Sold flags, as ``Inventory.flags``.
        marks: Line marks of the prior close.
        balances: Ledger balances.
        haircut: Haircut of the day's test.
        requirement: Amount secured, USD millions.
        released_securities: Pooled quantities already released and not yet moved out,
            which no longer secure the pool.
        released_cash: Cash margin already released and awaiting payment.
        forthcoming_cash: Cash part of a deficit called today and not yet paid.

    Raises:
        RepoError: If a released amount exceeds what the pool holds.
    """
    released = {} if released_securities is None else released_securities
    adjusted = dict(holdings)
    for line, quantity in released.items():
        held = adjusted.get((line, REPO_POOL), 0.0)
        if quantity > held + COVERAGE_TOLERANCE:
            raise RepoError(f"{line}: {quantity!r} released exceeds the {held!r} pooled")
        adjusted[(line, REPO_POOL)] = max(held - quantity, 0.0)
    lines = held_lines(adjusted, flags, marks, REPO_POOL, repo_haircuts(config, haircut))
    held_cash = balances.get(Account(AccountType.CASH_MARGIN_REPO_LENDER), 0.0)
    if released_cash > held_cash + COVERAGE_TOLERANCE:
        raise RepoError(f"cash margin released {released_cash!r} exceeds {held_cash!r} held")
    return PoolPosition(
        haircut=haircut,
        lines=lines,
        cash=max(held_cash - released_cash, 0.0),
        cash_valuation=config.repo.cash_margin.valuation,
        forthcoming_cash=max(forthcoming_cash, 0.0),
        requirement=max(requirement, 0.0),
    )
