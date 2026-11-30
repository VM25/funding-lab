"""Authoritative financial state of the fund.

The state holds the configuration, the instruments with their static terms, the ledger,
the inventory, the marks at which every position was last valued and the outcome flags of
the path. Amounts are USD millions; quantities are in line units (USD millions of face for a
note, index units for the equity line).

Only the ledger changes balances and only the inventory changes quantities. The marks are
replaced by revaluation and lowered by coupon payments; the flags are set by reconciliation
and by the record of a liquidity failure. Everything else on the state is a read-only view.

A netting set is terminated once, by ``terminate_netting_set``: its derivative balances,
variation margin and collateral interest are reclassified into one balance (the signed
claim on a defaulted dealer's estate with its loss allowance, or the close-out payable or
receivable of a termination without default) and its trades leave the portfolio, so no
later revaluation or reconciliation values them. The terminated trades are kept on the
state so that the claim on an estate can be re-marked until the close-out valuation.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from marginbound.config.schema import FundConfig
from marginbound.config.timegrid import TimeGrid
from marginbound.institution.accounts import FREE_CASH, Account, AccountType, AttributionCategory
from marginbound.institution.inventory import (
    FREE,
    SOLD_AWAITING_DELIVERY,
    Inventory,
    Location,
    SaleStage,
)
from marginbound.institution.ledger import Entry, Ledger, LedgerError
from marginbound.institution.positions import EventPosition, OrderingError
from marginbound.institution.postings import (
    NettingSetBalances,
    loss_allowance_change,
    termination_entries,
)
from marginbound.instruments.context import InstrumentError, OvernightFixings, ValuationContext
from marginbound.instruments.portfolio import Derivative, Portfolio
from marginbound.market.calendar import BusinessCalendar
from marginbound.market.curves import SofrSpread
from marginbound.market.state import MarketState

STATE_TOLERANCE: Final = 1e-9
"""Tolerance of every reconciliation identity of the state, USD millions or line units."""


class InstitutionError(ValueError):
    """Base class of errors raised by the institutional state and its operations."""


class StateError(InstitutionError):
    """Raised when the state is asked for something it does not hold or cannot record."""


@dataclass(frozen=True, slots=True)
class LineMark:
    """Mark of one security line at its last valuation, per unit of the line.

    ``dirty_per_unit`` and ``accrued_per_unit`` are the closing dirty value and accrued
    interest of one unit, each less the coupons paid on the line since that close; a coupon
    lowers both by the amount paid, so the next revaluation attributes the day's accrual,
    not the coupon, to accrued interest.

    Attributes:
        line_id: Security line.
        dirty_per_unit: Dirty value of one unit, USD millions.
        accrued_per_unit: Accrued interest of one unit, USD millions; zero for equity.
        coupons_per_unit: Coupons paid per unit since the close of the mark, USD millions.
    """

    line_id: str
    dirty_per_unit: float
    accrued_per_unit: float
    coupons_per_unit: float = 0.0

    def __post_init__(self) -> None:
        values = (self.dirty_per_unit, self.accrued_per_unit, self.coupons_per_unit)
        if not all(math.isfinite(value) for value in values):
            raise StateError(f"{self.line_id}: line marks must be finite")
        if self.coupons_per_unit < 0.0:
            raise StateError(f"{self.line_id}: coupons paid cannot be negative")

    def after_coupon(self, per_unit: float) -> LineMark:
        """Mark after a coupon of ``per_unit`` USD millions per unit has been paid."""
        return LineMark(
            self.line_id,
            self.dirty_per_unit - per_unit,
            self.accrued_per_unit - per_unit,
            self.coupons_per_unit + per_unit,
        )


@dataclass(frozen=True, slots=True)
class CouponRecord:
    """Settlement of one coupon of a note line.

    Attributes:
        line_id: Security line.
        coupon_date: Unadjusted coupon date.
        payment_date: Payment date: the coupon date, or the following business day when the
            coupon date is not one.
        per_unit: Coupon paid per unit of the valued quantity, USD millions; zero when no
            quantity was held.
    """

    line_id: str
    coupon_date: dt.date
    payment_date: dt.date
    per_unit: float


@dataclass(frozen=True, slots=True)
class LiquidityFailureRecord:
    """The first contractual payment or delivery not met in full at its deadline.

    Attributes:
        day: Day index of the failure.
        position: Position in the event order at which the obligation was judged.
        obligation: Identifier of the obligation.
        counterparty: Counterparty owed.
        unmet_amount: Amount less the resources available at that position, USD millions.
        free_cash: Free cash at that position, USD millions.
        free_inventory_value: Free inventory at that position, USD millions at the mark.
        nav: Net asset value at that position, USD millions.
    """

    day: int
    position: EventPosition
    obligation: str
    counterparty: str
    unmet_amount: float
    free_cash: float
    free_inventory_value: float
    nav: float

    def __post_init__(self) -> None:
        if not (self.obligation.strip() and self.counterparty.strip()):
            raise StateError("a failure record names its obligation and counterparty")
        amounts = (self.unmet_amount, self.free_cash, self.free_inventory_value, self.nav)
        if not all(math.isfinite(value) for value in amounts):
            raise StateError("failure record amounts must be finite")
        if not self.unmet_amount > 0.0:
            raise StateError("the unmet amount of a failure is strictly positive")

    def as_record(self) -> dict[str, str | int | float]:
        """Plain-data form of the record."""
        return {
            "day": self.day,
            "step": self.position.step,
            "obligation": self.obligation,
            "counterparty": self.counterparty,
            "unmet_amount": self.unmet_amount,
            "free_cash": self.free_cash,
            "free_inventory_value": self.free_inventory_value,
            "nav": self.nav,
        }


@dataclass(frozen=True, slots=True)
class DailySummary:
    """Summary of the state at a day, plain data. Amounts in USD millions.

    Attributes:
        day: Day index.
        date: Calendar date of the day.
        free_cash: Free cash.
        total_assets: Assets less the contra-asset.
        total_liabilities: Liabilities.
        nav: Net asset value.
        leverage: Total assets over NAV; None when NAV is not positive.
        attribution: Profit and loss of the day by attribution category, gain positive.
        insolvent: True once NAV has been at or below the insolvency threshold at a
            reconciliation.
        liquidity_failure: True once a liquidity failure has been recorded.
    """

    day: int
    date: dt.date
    free_cash: float
    total_assets: float
    total_liabilities: float
    nav: float
    leverage: float | None
    attribution: Mapping[str, float]
    insolvent: bool
    liquidity_failure: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "attribution", MappingProxyType(dict(self.attribution)))

    def as_record(self) -> dict[str, str | int | float | bool | None]:
        """Flat plain-data form, attribution categories prefixed ``pnl_``."""
        record: dict[str, str | int | float | bool | None] = {
            "day": self.day,
            "date": self.date.isoformat(),
            "free_cash": self.free_cash,
            "total_assets": self.total_assets,
            "total_liabilities": self.total_liabilities,
            "nav": self.nav,
            "leverage": self.leverage,
            "insolvent": self.insolvent,
            "liquidity_failure": self.liquidity_failure,
        }
        for category, amount in self.attribution.items():
            record[f"pnl_{category}"] = amount
        return record


class TerminationBalance(StrEnum):
    """Balance into which a terminated netting set is crystallised."""

    ESTATE_CLAIM = "estate_claim"
    """Dealer default: the signed claim on the estate, ``V_k - R_k + Q_k + U_k``, with a
    loss allowance of ``(1 - recovery) max(claim, 0)``."""
    CLOSE_OUT = "close_out"
    """Termination without default: the close-out payable ``-N_k`` when ``N_k <= 0``, the
    close-out receivable ``N_k`` otherwise; no credit loss."""


@dataclass(frozen=True, slots=True)
class NettingSetTermination:
    """A terminated netting set.

    Attributes:
        dealer: Dealer of the netting set.
        day: Day of the termination.
        position: Position of the termination in the event order.
        balance: Kind of the balance the netting set was crystallised into.
        account: The account carrying it.
        balances: Balances reclassified, at the last valuation before the termination.
        recovery_rate: Recovery rate of an estate claim; None for a close-out balance.
        allowance: Loss allowance booked at the termination, USD millions.
        trades: The trades removed from the portfolio.
        entries: Entries posted at the termination.
    """

    dealer: str
    day: int
    position: EventPosition
    balance: TerminationBalance
    account: Account
    balances: NettingSetBalances
    recovery_rate: float | None
    allowance: float
    trades: tuple[Derivative, ...]
    entries: tuple[Entry, ...]

    @property
    def amount(self) -> float:
        """``V_k + U_k - R_k + Q_k`` at the termination, positive when owed to the fund."""
        return self.balances.amount

    def value(self, context: ValuationContext) -> float:
        """Value of the terminated trades to the fund at a close, USD millions.

        Raises:
            InstrumentError: If a trade cannot be valued in the context.
        """
        return math.fsum(trade.value(context) for trade in self.trades)


def estate_allowance(claim: float, recovery_rate: float) -> float:
    """Loss allowance ``(1 - recovery) max(claim, 0)`` of an estate claim, USD millions.

    Raises:
        StateError: If an input is not finite or the recovery rate is outside [0, 1].
    """
    if not math.isfinite(claim):
        raise StateError("an estate claim must be finite")
    if not (math.isfinite(recovery_rate) and 0.0 <= recovery_rate <= 1.0):
        raise StateError(f"a recovery rate is in [0, 1], got {recovery_rate!r}")
    return (1.0 - recovery_rate) * max(claim, 0.0)


@dataclass(slots=True)
class InstitutionState:
    """Configuration, instruments, ledger, inventory, last marks and flags of the fund.

    Attributes:
        configuration: Fund configuration.
        portfolio: Instruments with their static terms, built at the as-of close.
        calendar: Business calendar of marks, settlement and margin.
        grid: Day index to calendar date, day 0 the as-of date.
        spread: Synthetic SOFR spread used for SOFR discounting.
        ledger: The fund's double-entry ledger.
        inventory: Security quantities by location.
    """

    configuration: FundConfig
    portfolio: Portfolio
    calendar: BusinessCalendar
    grid: TimeGrid
    spread: SofrSpread
    ledger: Ledger
    inventory: Inventory
    _market_state: MarketState
    _fixings: OvernightFixings
    _line_marks: dict[str, LineMark]
    _netting_set_values: dict[str, float]
    _liquidity_failure: LiquidityFailureRecord | None = None
    _first_insolvent_day: int | None = None
    _nav_history: dict[int, float] = field(default_factory=dict)
    _coupons_settled: dict[tuple[str, dt.date], CouponRecord] = field(default_factory=dict)
    _terminated: dict[str, NettingSetTermination] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if set(self._line_marks) != set(self.portfolio.line_ids):
            raise StateError("one mark is needed per security line of the portfolio")
        if set(self._netting_set_values) != set(self.portfolio.netting_sets):
            raise StateError("one value is needed per netting set of the portfolio")

    # Marks ----------------------------------------------------------------------------

    @property
    def market_state(self) -> MarketState:
        """Market state of the last valuation."""
        return self._market_state

    @property
    def fixings(self) -> OvernightFixings:
        """Overnight fixings of every market state valued so far, by date."""
        return self._fixings

    def context(self) -> ValuationContext:
        """Valuation context of the last valuation, with the fixings recorded so far."""
        return ValuationContext(self._market_state, self.spread, self.calendar, self._fixings)

    def line_mark(self, line_id: str) -> LineMark:
        """Mark of a security line.

        Raises:
            StateError: If the line is not in the portfolio.
        """
        try:
            return self._line_marks[line_id]
        except KeyError:
            raise StateError(f"no security line {line_id!r}") from None

    def line_marks(self) -> Mapping[str, LineMark]:
        """Read-only view of every line mark, in portfolio order."""
        return MappingProxyType({line: self._line_marks[line] for line in self.portfolio.line_ids})

    def netting_set_values(self) -> Mapping[str, float]:
        """Value of each netting set at the last valuation, positive for a claim of the fund,
        USD millions, in portfolio order."""
        return MappingProxyType(
            {dealer: self._netting_set_values[dealer] for dealer in self.portfolio.netting_sets}
        )

    def apply_valuation(
        self,
        market_state: MarketState,
        fixings: OvernightFixings,
        line_marks: Mapping[str, LineMark],
        netting_set_values: Mapping[str, float],
    ) -> None:
        """Replace the marks after a revaluation has been posted to the ledger.

        Raises:
            StateError: If a line or netting set is missing or unknown, or the market state
                precedes the last one valued.
        """
        if market_state.date < self._market_state.date:
            raise StateError("a valuation cannot precede the last one recorded")
        if set(line_marks) != set(self.portfolio.line_ids):
            raise StateError("one mark is needed per security line of the portfolio")
        if set(netting_set_values) != set(self.portfolio.netting_sets):
            raise StateError("one value is needed per netting set of the portfolio")
        self._market_state = market_state
        self._fixings = fixings
        self._line_marks = dict(line_marks)
        self._netting_set_values = dict(netting_set_values)

    def coupon_settled(self, line_id: str, payment_date: dt.date) -> bool:
        """True once the coupon of a line paid on a date has been settled.

        Raises:
            StateError: If the line is not in the portfolio.
        """
        self.line_mark(line_id)
        return (line_id, payment_date) in self._coupons_settled

    def record_coupon(self, line_id: str, payment_date: dt.date, per_unit: float) -> None:
        """Record the settlement of a coupon paid on a date and lower the mark of the line.

        ``per_unit`` is the coupon paid per unit of the valued quantity, USD millions; zero
        when no quantity was held on the payment date, which records the date without
        changing the mark. A coupon is settled at most once. The record carries the
        unadjusted coupon date of the coupon paid on the date.

        Raises:
            StateError: If the line is unknown or not a note, pays no coupon on the date, the
                coupon is already settled, the amount is not finite and non-negative, or the
                mark already carries a coupon paid since its close.
        """
        if self.coupon_settled(line_id, payment_date):
            raise StateError(
                f"{line_id}: the coupon paid on {payment_date.isoformat()} is already settled"
            )
        if not (math.isfinite(per_unit) and per_unit >= 0.0):
            raise StateError("a coupon per unit is finite and non-negative")
        if line_id == self.portfolio.equity.line_id:
            raise StateError(f"{line_id} is not a note line")
        coupon_date = self.portfolio.note(line_id).coupon_date_paid_on(payment_date, self.calendar)
        if coupon_date is None:
            raise StateError(f"{line_id} pays no coupon on {payment_date.isoformat()}")
        mark = self.line_mark(line_id)
        if per_unit > 0.0:
            if mark.coupons_per_unit > 0.0:
                raise StateError(f"{line_id}: a coupon is already paid since the last close")
            self._line_marks[line_id] = mark.after_coupon(per_unit)
        record = CouponRecord(line_id, coupon_date, payment_date, per_unit)
        self._coupons_settled[(line_id, payment_date)] = record

    def coupon_records(self) -> tuple[CouponRecord, ...]:
        """Every coupon settled so far, by payment date, then line."""
        return tuple(
            record
            for _, record in sorted(
                self._coupons_settled.items(), key=lambda item: (item[0][1], item[0][0])
            )
        )

    # Termination ----------------------------------------------------------------------

    def netting_set_balances(self, dealer: str, interest_contract: str) -> NettingSetBalances:
        """Balances of a dealer's netting set and variation margin, read from the ledger and
        the last valuation.

        Args:
            dealer: Dealer of a netting set in the portfolio.
            interest_contract: Contract key of the collateral interest on the dealer's
                variation margin.

        Raises:
            StateError: If the dealer has no netting set in the portfolio or the derivative
                balances differ from the last valuation by more than the state tolerance.
        """
        if dealer not in self.portfolio.netting_sets:
            raise StateError(f"{dealer} has no netting set in the portfolio")
        ledger = self.ledger
        balances = NettingSetBalances(
            dealer=dealer,
            value=self._netting_set_values[dealer],
            derivative_receivable=ledger.balance(
                Account(AccountType.DERIVATIVE_RECEIVABLE, dealer)
            ),
            derivative_payable=ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer)),
            received=ledger.balance(Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer)),
            posted=ledger.balance(Account(AccountType.VARIATION_MARGIN_POSTED, dealer)),
            interest_receivable=ledger.balance(
                Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, interest_contract)
            ),
            interest_payable=ledger.balance(
                Account(AccountType.COLLATERAL_INTEREST_PAYABLE, interest_contract)
            ),
            interest_contract=interest_contract,
        )
        booked = balances.derivative_receivable - balances.derivative_payable
        if abs(booked - balances.value) > STATE_TOLERANCE:
            raise StateError(
                f"{dealer}: derivative balances {booked!r} differ from the valuation "
                f"{balances.value!r}"
            )
        return balances

    def terminate_netting_set(
        self,
        dealer: str,
        *,
        day: int,
        position: EventPosition,
        interest_contract: str,
        into: TerminationBalance,
        recovery_rate: float | None = None,
    ) -> NettingSetTermination:
        """Terminate a dealer's netting set at a position of a day.

        The balances at the last valuation are reclassified into one balance and the entries
        posted atomically; the dealer's trades then leave the portfolio and its value leaves
        the marks, so later revaluations and reconciliations leave it out.

        * ``ESTATE_CLAIM`` (dealer default, at the open of the default day): the derivative
          receivable or payable, ``R_k``, ``Q_k`` and the collateral-interest balances move
          into the signed claim on the estate, ``V_k - R_k + Q_k + U_k``; a loss allowance
          of ``(1 - recovery_rate) max(claim, 0)`` is booked against credit loss.
        * ``CLOSE_OUT`` (termination without default, at its valuation): the same balances
          move into the close-out payable ``-N_k`` when ``N_k <= 0``, the close-out
          receivable ``N_k`` otherwise; no credit loss.

        Restricted cash, independent amount and inventory are not touched.

        Args:
            dealer: Dealer of a netting set in the portfolio.
            day: Day of the termination.
            position: Position of the termination in the event order.
            interest_contract: Contract key of the collateral interest on the dealer's
                variation margin.
            into: Balance the netting set is crystallised into.
            recovery_rate: Recovery rate of an estate claim, in [0, 1]; None for a close-out
                balance.

        Returns:
            The termination, with the trades removed.

        Raises:
            StateError: If the dealer has no netting set (or was terminated before), the
                balances disagree with the valuation, the recovery rate is missing, given for
                a close-out balance or outside [0, 1], or the ledger refuses the entries; the
                state is then unchanged.
        """
        if not isinstance(into, TerminationBalance):
            raise StateError(f"termination balance must be a TerminationBalance, got {into!r}")
        if dealer in self._terminated:
            raise StateError(f"{dealer}: the netting set is already terminated")
        balances = self.netting_set_balances(dealer, interest_contract)
        allowance = 0.0
        if into is TerminationBalance.ESTATE_CLAIM:
            if recovery_rate is None:
                raise StateError("an estate claim needs a recovery rate")
            target = Account(AccountType.CLAIM_ON_ESTATE, dealer)
            allowance = estate_allowance(balances.amount, recovery_rate)
        else:
            if recovery_rate is not None:
                raise StateError("a close-out balance carries no recovery rate")
            kind = (
                AccountType.CLOSE_OUT_PAYABLE
                if balances.amount <= 0.0
                else AccountType.CLOSE_OUT_RECEIVABLE
            )
            target = Account(kind, dealer)
        try:
            entries = termination_entries(day, position, balances, target)
            if allowance > 0.0:
                entries = (*entries, *loss_allowance_change(day, position, dealer, allowance))
            self.ledger.post_all(entries)
        except (LedgerError, OrderingError) as error:
            raise StateError(f"{dealer}: termination entries rejected: {error}") from error
        portfolio = self.portfolio
        trades = portfolio.netting_set_trades(dealer)
        self.portfolio = dataclasses.replace(
            portfolio,
            forwards=tuple(trade for trade in portfolio.forwards if trade.dealer != dealer),
            swaps=tuple(trade for trade in portfolio.swaps if trade.dealer != dealer),
        )
        del self._netting_set_values[dealer]
        termination = NettingSetTermination(
            dealer=dealer,
            day=day,
            position=position,
            balance=into,
            account=target,
            balances=balances,
            recovery_rate=recovery_rate,
            allowance=allowance,
            trades=trades,
            entries=entries,
        )
        self._terminated[dealer] = termination
        return termination

    def terminated_netting_sets(self) -> Mapping[str, NettingSetTermination]:
        """Every terminated netting set, by dealer, in order of termination."""
        return MappingProxyType(dict(self._terminated))

    def terminated_value(self, dealer: str, context: ValuationContext | None = None) -> float:
        """Value of a terminated netting set's trades at a close, USD millions; at the last
        valuation when no context is given.

        Raises:
            StateError: If the dealer's netting set is not terminated or a trade cannot be
                valued.
        """
        try:
            termination = self._terminated[dealer]
        except KeyError:
            raise StateError(f"{dealer}: no terminated netting set") from None
        try:
            return termination.value(self.context() if context is None else context)
        except InstrumentError as error:
            raise StateError(f"{dealer}: terminated trades cannot be valued: {error}") from error

    # Flags ----------------------------------------------------------------------------

    @property
    def liquidity_failure(self) -> LiquidityFailureRecord | None:
        """The liquidity failure of the path, or None."""
        return self._liquidity_failure

    def record_liquidity_failure(self, record: LiquidityFailureRecord) -> None:
        """Record the first liquidity failure of the path.

        Raises:
            StateError: If a failure is already recorded.
        """
        if self._liquidity_failure is not None:
            raise StateError("a liquidity failure is already recorded on this path")
        self._liquidity_failure = record

    @property
    def insolvent(self) -> bool:
        """True once NAV has been at or below the insolvency threshold at a reconciliation."""
        return self._first_insolvent_day is not None

    @property
    def first_insolvent_day(self) -> int | None:
        """First day reconciled with NAV at or below the insolvency threshold, or None."""
        return self._first_insolvent_day

    def nav_history(self) -> Mapping[int, float]:
        """NAV at the last reconciliation of each reconciled day, USD millions."""
        return MappingProxyType(dict(sorted(self._nav_history.items())))

    def record_reconciliation(self, day: int, nav: float, insolvent: bool) -> None:
        """Record the reconciled NAV of a day and the insolvency test.

        Raises:
            StateError: If the day precedes the last reconciled day or NAV is not finite.
        """
        if not math.isfinite(nav):
            raise StateError("reconciled NAV must be finite")
        if self._nav_history and day < max(self._nav_history):
            raise StateError("a reconciliation cannot precede the last one recorded")
        self._nav_history[day] = nav
        if insolvent and self._first_insolvent_day is None:
            self._first_insolvent_day = day

    # Views ----------------------------------------------------------------------------

    def free_cash(self) -> float:
        """Free cash, USD millions."""
        return self.ledger.balance(FREE_CASH)

    def nav(self) -> float:
        """Net asset value: total assets less total liabilities, USD millions."""
        return self.ledger.nav()

    def leverage(self) -> float | None:
        """Total assets over NAV; None when NAV is not positive."""
        nav = self.nav()
        return self.ledger.total_assets() / nav if nav > 0.0 else None

    def carrying_value(self, line_id: str) -> float:
        """Ledger balance of a security line at dirty mark, all locations, USD millions."""
        self.line_mark(line_id)
        return self.ledger.balance(Account(AccountType.SECURITIES, line_id))

    def valued_quantity(self, line_id: str) -> float:
        """Owned quantity of a line that carries value, line units."""
        self.line_mark(line_id)
        return self.inventory.valued(line_id)

    def value_at(self, line_id: str, location: Location) -> float:
        """Value of a line at a location at the current mark, USD millions.

        A quantity sold awaiting delivery, and a pooled quantity whose sale has executed,
        carry no value.
        """
        unit = self.line_mark(line_id).dirty_per_unit
        if location == SOLD_AWAITING_DELIVERY:
            return 0.0
        quantity = self.inventory.at(line_id, location)
        if location.is_pool:
            quantity -= self.inventory.flagged(line_id, location, SaleStage.EXECUTED)
        return quantity * unit

    def value_by_line_and_location(self) -> Mapping[tuple[str, Location], float]:
        """Value of every held (line, location) at the current mark, USD millions."""
        values = {
            (line, location): self.value_at(line, location)
            for (line, location) in self.inventory.holdings()
            if location != SOLD_AWAITING_DELIVERY
        }
        return MappingProxyType(dict(sorted(values.items())))

    def free_inventory_value(self) -> float:
        """Value of every free quantity at the current mark, USD millions."""
        return math.fsum(
            value
            for (_, location), value in self.value_by_line_and_location().items()
            if location == FREE
        )

    def daily_summary(self, day: int) -> DailySummary:
        """Summary of the state with the profit and loss of a day.

        Raises:
            StateError: If the day is outside the grid.
        """
        if not 0 <= day <= self.grid.last_day:
            raise StateError(f"day {day} is outside the grid 0..{self.grid.last_day}")
        attribution = self.ledger.attribution(day)
        return DailySummary(
            day=day,
            date=self.grid.date_of(day),
            free_cash=self.free_cash(),
            total_assets=self.ledger.total_assets(),
            total_liabilities=self.ledger.total_liabilities(),
            nav=self.nav(),
            leverage=self.leverage(),
            attribution={str(category): attribution[category] for category in AttributionCategory},
            insolvent=self.insolvent,
            liquidity_failure=self._liquidity_failure is not None,
        )
