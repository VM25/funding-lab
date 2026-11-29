"""Revaluation of positions at a close and receipt of coupons.

Revaluation at the close of day ``t`` with market state ``m``:

* each security line: with ``q`` the valued quantity, ``D`` and ``A`` the dirty value and
  accrued interest of one unit at ``m``, and ``A0`` the accrued interest per unit of the
  last mark (less coupons paid since),

      change in accrued interest  = q (A - A0),
      clean-price change          = (q D - carrying value) - q (A - A0),

  so the carrying value becomes ``q D``. The equity line has no accrued interest.
* each netting set: ``V(m) - V(last mark)``, posted between the derivative receivable
  ``max(V, 0)`` and payable ``max(-V, 0)``.

A coupon belongs to the quantity held through the close of the last business day before its
unadjusted coupon date and is paid on its payment date, the following business day when the
coupon date is not one, with no additional interest. On the payment date it is cash for the
valued quantity of the line wherever it is held, pledged or posted quantities included:
``cash = q c``, with ``c`` the coupon per unit. The securities line falls by the same amount,
so NAV is unchanged; the coupon is attributed to coupons and the matching fall to accrued
interest. A quantity sold across its coupon date, settling on or after the unadjusted date,
is not valued and receives its coupon through its coupon receivable instead (see
``coupons_retained_on_sale``). Each coupon is settled once: a second receipt of the same
coupon is refused, and a revaluation past a coupon payment date of a held line whose coupon
was not received is refused.

The overnight rate of every market state valued is recorded as the fixing of its date; a
swap period that has started is compounded over those fixings, so every business day from
the first swap effective date must be valued in order.

Amounts are USD millions; quantities are line units.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import SOLD_AWAITING_DELIVERY, SaleStage
from marginbound.institution.ledger import Entry, LedgerError
from marginbound.institution.positions import EventPosition, OrderingError
from marginbound.institution.postings import coupon_received, revalue_netting_set, revalue_security
from marginbound.institution.state import InstitutionError, InstitutionState, LineMark
from marginbound.instruments.context import InstrumentError, OvernightFixings, ValuationContext
from marginbound.instruments.portfolio import Portfolio
from marginbound.instruments.treasury import PRICE_BASIS
from marginbound.market.state import MarketState


class RevaluationError(InstitutionError):
    """Raised when a revaluation or a coupon receipt cannot be performed."""


@dataclass(frozen=True, slots=True)
class LineRevaluation:
    """Revaluation of one security line. Amounts in USD millions.

    Attributes:
        line_id: Security line.
        quantity: Valued quantity, line units.
        previous_value: Carrying value before the revaluation.
        value: Carrying value after: ``quantity`` times the dirty value per unit.
        clean_change: Clean-price change posted.
        accrued_change: Change in accrued interest posted.
    """

    line_id: str
    quantity: float
    previous_value: float
    value: float
    clean_change: float
    accrued_change: float


@dataclass(frozen=True, slots=True)
class NettingSetRevaluation:
    """Revaluation of one netting set; values positive for a claim of the fund.

    Attributes:
        dealer: Netting set.
        previous_value: Value at the last mark, USD millions.
        value: Value at the new mark, USD millions.
    """

    dealer: str
    previous_value: float
    value: float

    @property
    def change(self) -> float:
        """Derivative value change, USD millions."""
        return self.value - self.previous_value


@dataclass(frozen=True, slots=True)
class Revaluation:
    """Result of a revaluation at one position.

    Attributes:
        day: Day index.
        position: Position in the event order.
        lines: Per security line, in portfolio order.
        netting_sets: Per netting set, in portfolio order.
        entries: Entries posted, in posting order.
    """

    day: int
    position: EventPosition
    lines: tuple[LineRevaluation, ...]
    netting_sets: tuple[NettingSetRevaluation, ...]
    entries: tuple[Entry, ...]

    def line(self, line_id: str) -> LineRevaluation:
        """Revaluation of a line.

        Raises:
            KeyError: If the line was not revalued.
        """
        for line in self.lines:
            if line.line_id == line_id:
                return line
        raise KeyError(line_id)

    def netting_set(self, dealer: str) -> NettingSetRevaluation:
        """Revaluation of a netting set.

        Raises:
            KeyError: If the netting set was not revalued.
        """
        for netting_set in self.netting_sets:
            if netting_set.dealer == dealer:
                return netting_set
        raise KeyError(dealer)


@dataclass(frozen=True, slots=True)
class CouponPayment:
    """A coupon received on a line held on its payment date.

    Attributes:
        line_id: Security line.
        payment_date: Payment date.
        quantity: Valued quantity paid on, line units, every location included.
        per_unit: Coupon per unit, USD millions.
        quantities_by_location: Quantity paid on at each location label, line units.
        coupon_date: Unadjusted coupon date; the payment date when that is a business day.
    """

    line_id: str
    payment_date: dt.date
    quantity: float
    per_unit: float
    quantities_by_location: Mapping[str, float]
    coupon_date: dt.date

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "quantities_by_location", MappingProxyType(dict(self.quantities_by_location))
        )

    @property
    def amount(self) -> float:
        """Cash received, USD millions."""
        return self.quantity * self.per_unit


@dataclass(frozen=True, slots=True)
class RetainedCoupon:
    """A coupon kept by the fund on a quantity sold across its unadjusted coupon date.

    Attributes:
        line_id: Security line.
        coupon_date: Unadjusted coupon date, on or before settlement of the sale.
        payment_date: Payment date of the coupon.
        quantity: Quantity sold, line units.
        per_unit: Coupon per unit, USD millions.
        value: Value of the coupon on the quantity at the execution close, USD millions:
            the coupon receivable booked at execution.
    """

    line_id: str
    coupon_date: dt.date
    payment_date: dt.date
    quantity: float
    per_unit: float
    value: float

    @property
    def amount(self) -> float:
        """Cash received on the payment date, USD millions."""
        return self.quantity * self.per_unit


def _check_day(state: InstitutionState, day: int, position: EventPosition) -> dt.date:
    if isinstance(day, bool) or not isinstance(day, int):
        raise RevaluationError(f"day must be an integer day index, got {day!r}")
    if not isinstance(position, EventPosition):
        raise RevaluationError(f"position must be an EventPosition, got {position!r}")
    if not 0 <= day <= state.grid.last_day:
        raise RevaluationError(f"day {day} is outside the grid 0..{state.grid.last_day}")
    return state.grid.date_of(day)


def unit_accrued_interest(portfolio: Portfolio, line_id: str, context: ValuationContext) -> float:
    """Accrued interest of one unit of a line at the close, USD millions; zero for equity.

    Raises:
        InstrumentError: If the line is not in the portfolio or the note has paid out.
    """
    if line_id == portfolio.equity.line_id:
        return 0.0
    return portfolio.note(line_id).accrued_interest(context) / PRICE_BASIS


def _check_coupons_settled(state: InstitutionState, day: int) -> None:
    """Refuse a valuation past a coupon payment date of a held line not received."""
    for paid_day in range(state.market_state.day + 1, day + 1):
        payment_date = state.grid.date_of(paid_day)
        for flow in state.portfolio.security_cash_flows(payment_date, state.calendar):
            if flow.kind != "coupon" or state.coupon_settled(flow.line_id, payment_date):
                continue
            if state.inventory.valued(flow.line_id) > 0.0:
                raise RevaluationError(
                    f"{flow.line_id}: the coupon paid on {payment_date.isoformat()} has not "
                    "been received"
                )


def revalue(
    state: InstitutionState,
    market_state: MarketState,
    day: int,
    position: EventPosition = EventPosition.CLOSE,
) -> Revaluation:
    """Revalue every security line and netting set at a market state and post the changes.

    Raises:
        RevaluationError: If the day is off the grid, the market state is not at that day's
            date or precedes the last valuation, a coupon paid after the last valuation and
            up to the day on a held line was not received, an instrument cannot be valued (a missing
            fixing included), or the entries cannot be posted. The state is unchanged.
    """
    date = _check_day(state, day, position)
    if market_state.day != day or market_state.date != date:
        raise RevaluationError(
            f"market state of day {market_state.day} ({market_state.date.isoformat()}) "
            f"is not day {day} ({date.isoformat()})"
        )
    if market_state.date < state.market_state.date:
        raise RevaluationError("a revaluation cannot precede the last valuation")
    if market_state.node_maturities_years != state.market_state.node_maturities_years:
        raise RevaluationError("the market state's curve nodes differ from the state's")
    _check_coupons_settled(state, day)
    rates = dict(state.fixings.rates)
    rates[market_state.date] = market_state.overnight_rate
    fixings = OvernightFixings(rates)
    context = ValuationContext(market_state, state.spread, state.calendar, fixings)
    portfolio = state.portfolio

    lines: list[LineRevaluation] = []
    marks: dict[str, LineMark] = {}
    netting_sets: list[NettingSetRevaluation] = []
    values: dict[str, float] = {}
    entries: list[Entry] = []
    try:
        for line_id in portfolio.line_ids:
            unit = portfolio.unit_value(line_id, context)
            accrued = unit_accrued_interest(portfolio, line_id, context)
            quantity = state.inventory.valued(line_id)
            previous = state.ledger.balance(Account(AccountType.SECURITIES, line_id))
            value = quantity * unit
            accrued_change = quantity * (accrued - state.line_mark(line_id).accrued_per_unit)
            clean_change = (value - previous) - accrued_change
            entries.extend(revalue_security(day, position, line_id, clean_change, accrued_change))
            lines.append(
                LineRevaluation(line_id, quantity, previous, value, clean_change, accrued_change)
            )
            marks[line_id] = LineMark(line_id, unit, accrued)
        for dealer in portfolio.netting_sets:
            previous_value = state.netting_set_values()[dealer]
            value = portfolio.netting_set_value(dealer, context)
            entries.extend(revalue_netting_set(day, position, dealer, previous_value, value))
            netting_sets.append(NettingSetRevaluation(dealer, previous_value, value))
            values[dealer] = value
    except InstrumentError as error:
        raise RevaluationError(f"valuation at {date.isoformat()} failed: {error}") from error
    try:
        state.ledger.post_all(entries)
    except (LedgerError, OrderingError) as error:
        raise RevaluationError(f"revaluation entries rejected: {error}") from error
    state.apply_valuation(market_state, fixings, marks, values)
    return Revaluation(day, position, tuple(lines), tuple(netting_sets), tuple(entries))


def _valued_by_location(state: InstitutionState, line_id: str) -> dict[str, float]:
    """Valued quantity of a line at each location label, line units."""
    quantities: dict[str, float] = {}
    for (line, location), held in state.inventory.holdings().items():
        if line != line_id or location == SOLD_AWAITING_DELIVERY:
            continue
        quantity = held
        if location.is_pool:
            quantity -= state.inventory.flagged(line, location, SaleStage.EXECUTED)
        if quantity > 0.0:
            quantities[location.label()] = quantity
    return quantities


def _coupon_date(state: InstitutionState, line_id: str, payment_date: dt.date) -> dt.date:
    coupon = state.portfolio.note(line_id).coupon_date_paid_on(payment_date, state.calendar)
    if coupon is None:
        raise RevaluationError(f"{line_id} pays no coupon on {payment_date.isoformat()}")
    return coupon


def receive_coupons(
    state: InstitutionState,
    day: int,
    position: EventPosition = EventPosition.SECURITIES_INFLOWS,
) -> tuple[CouponPayment, ...]:
    """Receive in cash the coupons paid on a day on every line held, wherever located.

    The coupon is paid on the quantity held through the close of the last business day
    before its unadjusted coupon date, which is the valued quantity from that close to the
    payment. Must precede the revaluation at the close of the payment date, whose dirty
    price no longer contains the coupon. A day with no coupon posts nothing. Every coupon of
    the day is recorded as settled, on a line with no valued quantity too, and is settled
    once.

    Raises:
        RevaluationError: If the day is off the grid, the state is already valued at or after
            the payment date or not yet at the close of the last business day before the
            unadjusted coupon date, the coupon date is on or before the as-of date (the
            coupon belongs to the holder before the opening state), a coupon of the day is
            already received, a redemption falls due (redemptions are not received here), a
            liquidity failure is recorded (no settlement follows a failure), or the entries
            cannot be posted. The state is unchanged.
    """
    date = _check_day(state, day, position)
    flows = state.portfolio.security_cash_flows(date, state.calendar)
    if not flows:
        return ()
    if any(flow.kind != "coupon" for flow in flows):
        raise RevaluationError(f"a redemption falls due on {date.isoformat()}")
    if state.liquidity_failure is not None:
        raise RevaluationError("no settlement occurs after a liquidity failure")
    if state.market_state.date >= date:
        raise RevaluationError(
            f"the state is valued at {state.market_state.date.isoformat()}, on or after the "
            f"coupon date {date.isoformat()}"
        )
    coupon_dates: dict[str, dt.date] = {}
    for flow in flows:
        coupon = _coupon_date(state, flow.line_id, date)
        if coupon <= state.portfolio.as_of:
            raise RevaluationError(
                f"{flow.line_id}: the coupon of {coupon.isoformat()} belongs to the holder "
                "before the as-of date"
            )
        cum = state.portfolio.note(flow.line_id).last_cum_coupon_date(coupon, state.calendar)
        if state.market_state.date < cum:
            raise RevaluationError(
                f"{flow.line_id}: the holder of the coupon of {coupon.isoformat()} is set at "
                f"the close of {cum.isoformat()}, not yet valued"
            )
        if state.coupon_settled(flow.line_id, date):
            raise RevaluationError(
                f"{flow.line_id}: the coupon paid on {date.isoformat()} is already received"
            )
        if state.line_mark(flow.line_id).coupons_per_unit > 0.0:
            raise RevaluationError(f"{flow.line_id}: a coupon is already paid since the last close")
        coupon_dates[flow.line_id] = coupon
    payments: list[CouponPayment] = []
    entries: list[Entry] = []
    for flow in flows:
        quantity = state.inventory.valued(flow.line_id)
        if not quantity > 0.0:
            continue
        by_location = _valued_by_location(state, flow.line_id)
        payment = CouponPayment(
            flow.line_id,
            date,
            quantity,
            flow.amount_per_unit,
            by_location,
            coupon_dates[flow.line_id],
        )
        if not (math.isfinite(payment.amount) and payment.amount > 0.0):
            raise RevaluationError(
                f"{flow.line_id}: coupon of {payment.amount!r} on {date.isoformat()} is not "
                "finite and positive"
            )
        entries.extend(
            coupon_received(day, position, flow.line_id, payment.amount, contract=flow.line_id)
        )
        payments.append(payment)
    try:
        state.ledger.post_all(entries)
    except (LedgerError, OrderingError) as error:
        raise RevaluationError(f"coupon entries rejected: {error}") from error
    paid = {payment.line_id: payment.per_unit for payment in payments}
    for flow in flows:
        state.record_coupon(flow.line_id, date, paid.get(flow.line_id, 0.0))
    return tuple(payments)


def coupons_retained_on_sale(
    state: InstitutionState, line_id: str, quantity: float, settlement_day: int
) -> tuple[RetainedCoupon, ...]:
    """Coupons kept by the fund on a quantity of a note sold at the close of the last valuation.

    A sale executed at the close of day ``t`` and settling on day ``s`` leaves with the fund
    every coupon in the dirty price at that close whose unadjusted coupon date is on or
    before the settlement date: ``value = q P_c / 100`` with ``P_c`` the coupon's value per
    100 face at the close (``TreasuryNote.coupon_value``). The sale proceeds exclude it; it is
    booked as a coupon receivable at execution and settled by the coupon paid on its payment
    date. A sale settling before the unadjusted coupon date passes the coupon to the buyer.

    Raises:
        RevaluationError: If the line is not a note of the portfolio, the quantity is not
            finite and positive, the settlement day is off the grid or precedes the last
            valuation, or settlement is on or after the maturity payment date.
    """
    if isinstance(quantity, bool) or not (
        isinstance(quantity, int | float) and math.isfinite(quantity) and quantity > 0.0
    ):
        raise RevaluationError(f"a quantity sold is finite and positive, got {quantity!r}")
    settlement = _check_day(state, settlement_day, EventPosition.SECURITIES_INFLOWS)
    context = state.context()
    try:
        note = state.portfolio.note(line_id)
        retained = note.coupons_retained_on_sale(context, settlement)
    except InstrumentError as error:
        raise RevaluationError(f"{line_id}: {error}") from error
    return tuple(
        RetainedCoupon(
            line_id=line_id,
            coupon_date=_coupon_date(state, line_id, payment),
            payment_date=payment,
            quantity=quantity,
            per_unit=note.coupon_amount / PRICE_BASIS,
            value=quantity * value / PRICE_BASIS,
        )
        for payment, value in retained
    )
