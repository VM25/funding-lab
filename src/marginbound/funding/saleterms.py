"""Sale terms shared by ordinary sales and unwinds of pledged collateral.

A sale decided at the decision position of day ``t`` executes at the close of ``t`` at
the closing mark and settles ``settlement_lag_days`` business days later (T+1), the cash
arriving at the start of the securities window. It uses the cost level and the equity
daily sale limit in force on ``t``: normal before the regime onset, the regime's level
from the onset day.

Pricing of a quantity ``q`` at a mark, settling on date ``s``:

* note: gross proceeds ``q (D - sum c_j) / 100``, with ``D`` the dirty price per 100 at
  the mark and ``c_j`` the value at the mark of every coupon whose unadjusted date is
  after the mark date and on or before ``s``; those coupons stay with the fund, booked as
  coupon receivables at execution and settled on their payment dates
  (``TreasuryNote.coupons_retained_on_sale``);
* equity: gross proceeds ``q S``;
* cost ``c x gross``, with ``c`` the cost rate of the line's type in force; net proceeds
  ``gross - cost``.

Recording at execution: the coupon receivables are booked out of the line, the rest of
its carrying value is derecognised against a sale receivable at gross proceeds, and a
cost payable is recognised against transaction cost. Both settle together.

Unwind settlement applies net proceeds, atomically with delivery from the pool, first to
the principal and interest due to the lender in that day's securities window, in
settlement order, then to prepay the overnight tranche; the remainder is free cash. An
amount due that the proceeds do not cover remains due for its uncovered part. Amounts are
USD millions; quantities are line units.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from marginbound.config.schema import CostLevel, SaleTerms
from marginbound.funding.collateral import close_unit_value
from marginbound.institution.accounts import Account, AccountType, AttributionCategory, pnl_account
from marginbound.institution.inventory import FREE, REPO_POOL, Location
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.institution.postings import book_coupon_receivable
from marginbound.institution.revaluation import RetainedCoupon, coupons_retained_on_sale
from marginbound.institution.state import InstitutionState
from marginbound.simulation.errors import ComputationalError
from marginbound.simulation.obligations import (
    Obligation,
    ObligationBook,
    ObligationKind,
    SettlementLeg,
)
from marginbound.simulation.policy import Notice, TermValue

SALE_SETTLEMENT: Final = "sale_settlement"
"""Subject of the notice of an executed sale, given at the close of its execution day."""

LENDER_DUE_KINDS: Final = (
    ObligationKind.OVERNIGHT_REPO,
    ObligationKind.INCREMENTAL_BORROWING,
    ObligationKind.TERM_REPO,
    ObligationKind.STANDBY_INTEREST,
    ObligationKind.STANDBY_PRINCIPAL,
)
"""Classes of the principal and interest due to the lender in the securities window, to
which unwind proceeds apply, in settlement order."""


class SaleTermsError(ComputationalError):
    """Raised for invalid sale inputs; inside a path it ends the path with a computational
    status."""


@dataclass(frozen=True, slots=True)
class SaleCostInForce:
    """Liquidation cost and sale limit in force on a day.

    Attributes:
        level: Liquidation-cost level.
        treasury_rate: Cost as a fraction of the value of Treasuries sold.
        equity_rate: Cost as a fraction of the value of equity sold.
        equity_daily_limit_fraction: Largest fraction of the opening equity position sold
            in a day; None for no limit.
    """

    level: CostLevel
    treasury_rate: float
    equity_rate: float
    equity_daily_limit_fraction: float | None

    def rate(self, equity: bool) -> float:
        """Cost rate of a Treasury sale, or of an equity sale when ``equity``."""
        return self.equity_rate if equity else self.treasury_rate

    def equity_daily_limit(self, opening_equity_quantity: float) -> float | None:
        """Largest equity quantity sold in a day, line units; None for no limit."""
        if self.equity_daily_limit_fraction is None:
            return None
        if not (math.isfinite(opening_equity_quantity) and opening_equity_quantity >= 0.0):
            raise SaleTermsError("the opening equity quantity is finite and non-negative")
        return self.equity_daily_limit_fraction * opening_equity_quantity

    def as_terms(self, opening_equity_quantity: float) -> dict[str, TermValue]:
        """Terms in force as plain data, for the observation."""
        return {
            "liquidation_cost": str(self.level),
            "treasury_cost_rate": self.treasury_rate,
            "equity_cost_rate": self.equity_rate,
            "equity_daily_limit_fraction": self.equity_daily_limit_fraction,
            "equity_daily_limit": self.equity_daily_limit(opening_equity_quantity),
        }


def sale_cost_in_force(terms: SaleTerms, level: CostLevel) -> SaleCostInForce:
    """Cost rates and equity limit of a liquidation-cost level."""
    cost = terms.costs.level(level)
    return SaleCostInForce(
        level=level,
        treasury_rate=cost.treasury_rate,
        equity_rate=cost.equity_rate,
        equity_daily_limit_fraction=cost.equity_daily_limit_fraction,
    )


def remaining_equity_capacity(limit: float | None, sold_today: float) -> float:
    """Equity quantity still saleable today under a daily limit; infinite for no limit."""
    if limit is None:
        return math.inf
    if not (math.isfinite(sold_today) and sold_today >= 0.0):
        raise SaleTermsError("the equity quantity sold is finite and non-negative")
    return max(limit - sold_today, 0.0)


def settlement_day(execution_day: int, terms: SaleTerms) -> int:
    """Settlement day index of a sale executed on a day: the lag in business days."""
    if isinstance(execution_day, bool) or not isinstance(execution_day, int) or execution_day < 1:
        raise SaleTermsError(f"a sale executes on a day of at least 1, not {execution_day!r}")
    return execution_day + terms.settlement_lag_days


@dataclass(frozen=True, slots=True)
class SaleQuote:
    """Proceeds of a quantity sold at the state's current marks.

    Attributes:
        line: Security line.
        quantity: Quantity sold, line units.
        settlement_day: Day index of settlement.
        carrying_value: ``q`` times the dirty value per unit at the mark.
        retained: Coupons kept by the fund, with their value at the mark.
        gross: Gross proceeds: carrying value less the retained coupons.
        cost_rate: Cost rate applied.
        cost: ``cost_rate x gross``.
    """

    line: str
    quantity: float
    settlement_day: int
    carrying_value: float
    retained: tuple[RetainedCoupon, ...]
    gross: float
    cost_rate: float
    cost: float

    @property
    def net(self) -> float:
        """Net proceeds, ``gross - cost``."""
        return self.gross - self.cost

    @property
    def retained_value(self) -> float:
        """Value at the mark of the coupons kept by the fund."""
        return math.fsum(coupon.value for coupon in self.retained)


def is_equity(state: InstitutionState, line: str) -> bool:
    """True for the equity line of the portfolio."""
    return line == state.portfolio.equity.line_id


def quote_sale(
    state: InstitutionState, line: str, quantity: float, settlement: int, cost: SaleCostInForce
) -> SaleQuote:
    """Proceeds of ``quantity`` of ``line`` at the state's last valuation, settling on
    day ``settlement``.

    At the decision position the last valuation is the previous close, as the acceptance
    test of an unwind requires; at the close hook, after revaluation, it is today's close,
    the execution price. A coupon of zero amount (a zero-coupon line on its coupon date) is
    not retained and carries no receivable.

    Raises:
        SaleTermsError: If the quantity is not finite and positive.
        RevaluationError: If the settlement day is off the grid or on or after the note's
            maturity payment.
    """
    if isinstance(quantity, bool) or not (math.isfinite(quantity) and quantity > 0.0):
        raise SaleTermsError(f"a quantity sold is finite and positive, got {quantity!r}")
    unit = close_unit_value(state.line_mark(line))
    carrying = quantity * unit
    equity = is_equity(state, line)
    retained = (
        ()
        if equity
        else tuple(
            coupon
            for coupon in coupons_retained_on_sale(state, line, quantity, settlement)
            if coupon.amount > 0.0 or coupon.value > 0.0
        )
    )
    gross = carrying - math.fsum(coupon.value for coupon in retained)
    rate = cost.rate(equity)
    return SaleQuote(
        line=line,
        quantity=quantity,
        settlement_day=settlement,
        carrying_value=carrying,
        retained=tuple(retained),
        gross=gross,
        cost_rate=rate,
        cost=rate * gross,
    )


def execution_entries(
    day: int, quote: SaleQuote, *, contract: str | None = None
) -> tuple[Entry, ...]:
    """Entries of a sale executing at the close of ``day``, after revaluation.

    Coupon receivables at the value of each retained coupon; the sale receivable at gross
    proceeds out of the securities line; the cost payable against transaction cost. The
    line's carrying value falls by ``q`` times today's dirty value. NAV falls by the cost.
    """
    position = EventPosition.CLOSE
    entries: list[Entry] = []
    for coupon in quote.retained:
        entries.extend(
            book_coupon_receivable(day, position, quote.line, coupon.value, contract=contract)
        )
    if quote.gross > 0.0:
        entries.append(
            Entry(
                day=day,
                position=position,
                category=EntryCategory.DERECOGNITION,
                debit=Account(AccountType.SALE_RECEIVABLE, quote.line),
                credit=Account(AccountType.SECURITIES, quote.line),
                amount=quote.gross,
                contract=contract,
                memo="sale executed at gross proceeds",
            )
        )
    if quote.cost > 0.0:
        entries.append(
            Entry(
                day=day,
                position=position,
                category=EntryCategory.RECOGNITION,
                debit=pnl_account(AttributionCategory.TRANSACTION_COST),
                credit=Account(AccountType.SALE_COST_PAYABLE, quote.line),
                amount=quote.cost,
                contract=contract,
                memo="sale cost payable",
            )
        )
    return tuple(entries)


# Notices of executed sales --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SaleSettlement:
    """An executed sale awaiting settlement, as notified at the close of its execution.

    Attributes:
        line: Security line.
        source: Location sold from: free, or the repo pool for an unwind.
        quantity: Quantity sold, line units.
        gross: Gross proceeds, USD millions.
        cost: Cost payable, USD millions.
        execution_day: Day of execution.
        settlement_day: Day of settlement.
    """

    line: str
    source: Location
    quantity: float
    gross: float
    cost: float
    execution_day: int
    settlement_day: int

    @property
    def net(self) -> float:
        """Net proceeds."""
        return self.gross - self.cost

    @property
    def unwind(self) -> bool:
        """True for an unwind of pledged collateral."""
        return self.source == REPO_POOL

    def notice_value(self) -> TermValue:
        """Content of the notice: ``(line, source, quantity, gross, cost, execution day,
        settlement day)``, the source ``"free"`` or ``"repo_pool"``."""
        return (
            self.line,
            self.source.label(),
            self.quantity,
            self.gross,
            self.cost,
            self.execution_day,
            self.settlement_day,
        )

    @classmethod
    def from_quote(cls, quote: SaleQuote, source: Location, execution_day: int) -> SaleSettlement:
        """Settlement of an executed quote."""
        if source not in (FREE, REPO_POOL):
            raise SaleTermsError(f"sales are from free inventory or the repo pool, not {source!r}")
        return cls(
            quote.line,
            source,
            quote.quantity,
            quote.gross,
            quote.cost,
            execution_day,
            quote.settlement_day,
        )

    @classmethod
    def from_notice_value(cls, value: TermValue) -> SaleSettlement:
        """Inverse of ``notice_value``.

        Raises:
            SaleTermsError: If the value is malformed.
        """
        if not isinstance(value, tuple) or len(value) != 7:
            raise SaleTermsError(f"malformed sale settlement {value!r}")
        line, source, quantity, gross, cost, execution, settlement = value
        sources = {FREE.label(): FREE, REPO_POOL.label(): REPO_POOL}
        if not (
            isinstance(line, str)
            and isinstance(source, str)
            and source in sources
            and all(
                isinstance(v, int | float) and not isinstance(v, bool)
                for v in (quantity, gross, cost)
            )
            and isinstance(execution, int)
            and isinstance(settlement, int)
        ):
            raise SaleTermsError(f"malformed sale settlement {value!r}")
        assert isinstance(quantity, int | float)
        assert isinstance(gross, int | float)
        assert isinstance(cost, int | float)
        return cls(
            line, sources[source], float(quantity), float(gross), float(cost), execution, settlement
        )


def sale_settlements(notices: Sequence[Notice], day: int) -> tuple[SaleSettlement, ...]:
    """Executed sales notified so far that settle on ``day``, in the order notified."""
    found: list[SaleSettlement] = []
    for notice in notices:
        if notice.subject != SALE_SETTLEMENT:
            continue
        settlement = SaleSettlement.from_notice_value(notice.value)
        if settlement.settlement_day == day:
            found.append(settlement)
    return tuple(found)


# Unwind proceeds against amounts due ----------------------------------------------------


def lender_dues(book: ObligationBook, day: int, lender: str) -> tuple[Obligation, ...]:
    """Outstanding principal and interest due to the lender in the securities window of a
    day, in settlement order."""
    return tuple(
        obligation
        for obligation in book.outstanding(day, EventPosition.SECURED_FUNDING_PAYMENTS)
        if obligation.counterparty == lender and obligation.kind in LENDER_DUE_KINDS
    )


@dataclass(frozen=True, slots=True)
class ProceedsApplication:
    """Net proceeds applied to amounts due, before their settlement position.

    Attributes:
        entries: Non-cash settlements debiting the liability of each leg paid down and
            crediting the receivable, in order.
        revised: For each obligation reached: its identifier and the reduced obligation,
            or None when the proceeds settle it in full (discharge it).
        applied: Total applied, USD millions.
        remaining: Proceeds left over, USD millions.
    """

    entries: tuple[Entry, ...]
    revised: tuple[tuple[str, Obligation | None], ...]
    applied: float
    remaining: float


def apply_proceeds(
    obligations: Sequence[Obligation],
    available: float,
    receivable: Account,
    day: int,
    position: EventPosition = EventPosition.UNWINDS,
    *,
    contract: str | None = None,
) -> ProceedsApplication:
    """Apply proceeds to cash obligations in the order given, each obligation's legs in
    the order listed, until the proceeds run out.

    Components list interest legs before principal legs, so proceeds pay interest first. A leg
    reached only in part keeps its uncovered amount; an obligation keeps the legs not
    covered. Nothing is posted: the caller posts ``entries``, then reduces or discharges
    each revised obligation, at ``position``.

    Raises:
        SaleTermsError: If the proceeds are negative or not finite, or an obligation is
            not a cash obligation.
    """
    if isinstance(available, bool) or not (math.isfinite(available) and available >= 0.0):
        raise SaleTermsError(f"proceeds must be finite and non-negative, got {available!r}")
    left = float(available)
    entries: list[Entry] = []
    revised: list[tuple[str, Obligation | None]] = []
    applied: list[float] = []
    for obligation in obligations:
        if left <= 0.0:
            break
        if not obligation.settlement:
            raise SaleTermsError(f"{obligation.identifier} is not a cash obligation")
        kept: list[SettlementLeg] = []
        for leg in obligation.settlement:
            paid = min(leg.amount, left)
            if paid > 0.0:
                entries.append(
                    Entry(
                        day=day,
                        position=position,
                        category=EntryCategory.NON_CASH_SETTLEMENT,
                        debit=leg.debit,
                        credit=receivable,
                        amount=paid,
                        contract=contract,
                        memo=f"proceeds applied to {obligation.identifier}",
                    )
                )
                applied.append(paid)
                left -= paid
            if leg.amount - paid > 0.0:
                kept.append(SettlementLeg(leg.category, leg.debit, leg.amount - paid, leg.credit))
        if kept:
            amount = math.fsum(leg.amount for leg in kept)
            revised.append((obligation.identifier, obligation.reduced_to(amount, tuple(kept))))
        else:
            revised.append((obligation.identifier, None))
    return ProceedsApplication(tuple(entries), tuple(revised), math.fsum(applied), max(left, 0.0))


def settlement_amounts(settlements: Sequence[SaleSettlement]) -> Mapping[str, float]:
    """Net proceeds by line of the given settlements."""
    totals: dict[str, list[float]] = {}
    for settlement in settlements:
        totals.setdefault(settlement.line, []).append(settlement.net)
    return {line: math.fsum(values) for line, values in totals.items()}
