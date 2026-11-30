"""Instruments of a fund configuration, constructed at the as-of close.

* Treasury notes: coupon rate = the as-of par coupon rounded down to the configured
  increment; face, USD millions, solved so the dirty market value equals the configured
  opening value.
* Equity: index units = opening value / index level.
* Equity forwards: struck for zero value at the as-of close.
* Swaps: fixed rate = the as-of par rate.

A security line's unit is one USD million of face for a note and one index unit for the
equity line. A netting set's value is the sum of its dealer's trades; values are never
netted across dealers.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from marginbound.config.schema import DayCount, DurationBucket, FundConfig
from marginbound.config.schema import EquityForward as EquityForwardTerms
from marginbound.config.schema import OvernightIndexSwap as SwapTerms
from marginbound.instruments.context import InstrumentError, ValuationContext
from marginbound.instruments.equity import EquityHolding
from marginbound.instruments.forward import EquityForward
from marginbound.instruments.swap import OvernightIndexSwap, SwapCashFlow, swap_schedule
from marginbound.instruments.treasury import (
    PRICE_BASIS,
    TreasuryNote,
    par_coupon,
    round_down_coupon,
)
from marginbound.market.calendar import BusinessCalendar
from marginbound.market.curves import SofrSpread
from marginbound.market.state import MarketState

DERIVATIVE_INCEPTION_TOLERANCE: Final = 1e-10
"""Largest accepted absolute value of a derivative at inception, USD millions."""
OPENING_VALUE_TOLERANCE: Final = 1e-9
"""Largest accepted difference between a line's value and its configured opening value."""
INDEX_LEVEL_TOLERANCE: Final = 1e-12
"""Largest accepted relative difference between the state's and the configured index."""

Derivative = EquityForward | OvernightIndexSwap

_VALUES_SIZE: Final = 512
"""Valuations kept by ``_VALUES``; the memo is cleared when full."""
_VALUES: Final[dict[tuple[object, ...], tuple[tuple[Portfolio, ValuationContext], float]]] = {}
"""Values of portfolio lines and netting sets by the identity of the portfolio and of the
market inputs of the context: market state, spread, calendar and fixings, every one
immutable. Each entry keeps those objects alive, so no identity in a key is reused while
the entry exists, and a value read from the memo is the value computed afresh."""


def _context_key(context: ValuationContext) -> tuple[int, int, int, int]:
    return (id(context.state), id(context.spread), id(context.calendar), id(context.fixings))


def _remember(
    key: tuple[object, ...], pinned: tuple[Portfolio, ValuationContext], value: float
) -> None:
    if len(_VALUES) >= _VALUES_SIZE:
        _VALUES.clear()
    _VALUES[key] = (pinned, value)


class PortfolioError(InstrumentError):
    """Raised when a configuration cannot be built into instruments."""


@dataclass(frozen=True, slots=True)
class SecurityCashFlow:
    """A payment on a security line per unit of the line, USD millions per unit.

    Attributes:
        line_id: Security line.
        kind: ``coupon`` or ``principal``.
        amount_per_unit: Amount per USD million of face.
    """

    line_id: str
    kind: str
    amount_per_unit: float


@dataclass(frozen=True, slots=True)
class TradeCashFlow:
    """A payment on a trade, positive when received by the fund, USD millions.

    Attributes:
        trade_id: Trade.
        dealer: Netting set.
        kind: ``forward_settlement``, ``swap_fixed`` or ``swap_floating``.
        amount: Amount, USD millions.
    """

    trade_id: str
    dealer: str
    kind: str
    amount: float


@dataclass(frozen=True, slots=True)
class ToleranceCheck:
    """Comparison of a computed value with its target.

    Attributes:
        item: Line or trade identifier.
        value: Computed value.
        target: Target value.
        tolerance: Largest accepted absolute difference.
    """

    item: str
    value: float
    target: float
    tolerance: float

    @property
    def difference(self) -> float:
        """Computed value less target."""
        return self.value - self.target

    @property
    def passed(self) -> bool:
        """True when the difference is within the tolerance."""
        return abs(self.difference) <= self.tolerance


@dataclass(frozen=True, slots=True)
class BucketCheck:
    """A swap's fixed-leg modified duration against its configured bucket.

    The duration is the annuity-style measure of the remaining fixed coupons alone, without
    the notional; it classifies the swap and is not a risk sensitivity.

    Attributes:
        trade_id: Swap.
        duration_years: Annuity-style fixed-leg modified duration on the as-of SOFR curve,
            years.
        bucket: Configured bucket.
    """

    trade_id: str
    duration_years: float
    bucket: DurationBucket

    @property
    def passed(self) -> bool:
        """True when the duration falls in the bucket."""
        return self.bucket.contains(self.duration_years)


@dataclass(frozen=True, slots=True)
class InceptionReport:
    """Checks of the constructed portfolio at the as-of close.

    Attributes:
        derivative_values: Each trade's value against zero.
        line_values: Each security line's value against its configured opening value.
        duration_buckets: Each swap's annuity-style fixed-leg duration against its
            configured bucket.
    """

    derivative_values: tuple[ToleranceCheck, ...]
    line_values: tuple[ToleranceCheck, ...]
    duration_buckets: tuple[BucketCheck, ...]

    @property
    def passed(self) -> bool:
        """True when every check passes."""
        checks: tuple[ToleranceCheck | BucketCheck, ...] = (
            *self.derivative_values,
            *self.line_values,
            *self.duration_buckets,
        )
        return all(check.passed for check in checks)

    def failures(self) -> tuple[str, ...]:
        """Identifiers of the items whose check fails."""
        tolerance = [c.item for c in (*self.derivative_values, *self.line_values) if not c.passed]
        buckets = [c.trade_id for c in self.duration_buckets if not c.passed]
        return (*tolerance, *buckets)


@dataclass(frozen=True, slots=True)
class Portfolio:
    """Instruments of the fund and their opening quantities.

    Attributes:
        as_of: As-of date of construction.
        notes: Treasury notes, in configuration order.
        equity: Equity line, with its opening units.
        forwards: Equity forwards, in configuration order.
        swaps: Overnight-index swaps, in configuration order.
        opening_faces: Opening face of each note, USD millions, by line.
        opening_market_values: Configured opening market value of each line, USD millions.
        swap_duration_buckets: Configured duration bucket of each swap, by trade.
    """

    as_of: dt.date
    notes: tuple[TreasuryNote, ...]
    equity: EquityHolding
    forwards: tuple[EquityForward, ...]
    swaps: tuple[OvernightIndexSwap, ...]
    opening_faces: Mapping[str, float]
    opening_market_values: Mapping[str, float]
    swap_duration_buckets: Mapping[str, DurationBucket]

    def __post_init__(self) -> None:
        for name in ("opening_faces", "opening_market_values", "swap_duration_buckets"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        ids = [note.line_id for note in self.notes] + [self.equity.line_id]
        if len(set(ids)) != len(ids):
            raise PortfolioError("security line identifiers must be unique")
        trade_ids = [trade.trade_id for trade in self.trades]
        if len(set(trade_ids)) != len(trade_ids):
            raise PortfolioError("trade identifiers must be unique")

    # Security lines -------------------------------------------------------------------

    @property
    def line_ids(self) -> tuple[str, ...]:
        """Security lines: notes in order, then the equity line."""
        return (*(note.line_id for note in self.notes), self.equity.line_id)

    def note(self, line_id: str) -> TreasuryNote:
        """Note of a line.

        Raises:
            PortfolioError: If the line is not a note of the portfolio.
        """
        for note in self.notes:
            if note.line_id == line_id:
                return note
        raise PortfolioError(f"no note line {line_id!r}")

    def opening_quantity(self, line_id: str) -> float:
        """Opening quantity of a line: face for a note, index units for the equity line."""
        if line_id == self.equity.line_id:
            return self.equity.units
        self.note(line_id)
        return self.opening_faces[line_id]

    def unit_value(self, line_id: str, context: ValuationContext) -> float:
        """Value of one unit of a line at the close, USD millions.

        Dirty price / 100 per USD million of face for a note; the index level per unit for
        the equity line.
        """
        if line_id == self.equity.line_id:
            return EquityHolding.unit_value(context)
        key = (id(self), "line", line_id, *_context_key(context))
        found = _VALUES.get(key)
        if found is not None:
            return found[1]
        value = self.note(line_id).dirty_price(context) / PRICE_BASIS
        _remember(key, (self, context), value)
        return value

    def line_value(self, line_id: str, quantity: float, context: ValuationContext) -> float:
        """Value of a quantity of a line at the close, USD millions."""
        return quantity * self.unit_value(line_id, context)

    # Trades ---------------------------------------------------------------------------

    @property
    def trades(self) -> tuple[Derivative, ...]:
        """Every trade: forwards, then swaps."""
        return (*self.forwards, *self.swaps)

    def trade(self, trade_id: str) -> Derivative:
        """Trade by identifier.

        Raises:
            PortfolioError: If no trade has the identifier.
        """
        for trade in self.trades:
            if trade.trade_id == trade_id:
                return trade
        raise PortfolioError(f"no trade {trade_id!r}")

    @property
    def netting_sets(self) -> tuple[str, ...]:
        """Dealers with at least one trade, in order of first appearance."""
        return tuple(dict.fromkeys(trade.dealer for trade in self.trades))

    def netting_set_trades(self, dealer: str) -> tuple[Derivative, ...]:
        """Trades of one dealer.

        Raises:
            PortfolioError: If the dealer has no trade.
        """
        trades = tuple(trade for trade in self.trades if trade.dealer == dealer)
        if not trades:
            raise PortfolioError(f"no trade with dealer {dealer!r}")
        return trades

    def netting_set_value(self, dealer: str, context: ValuationContext) -> float:
        """Value of one dealer's trades to the fund at the close, USD millions."""
        key = (id(self), "netting_set", dealer, *_context_key(context))
        found = _VALUES.get(key)
        if found is not None:
            return found[1]
        value = math.fsum(trade.value(context) for trade in self.netting_set_trades(dealer))
        _remember(key, (self, context), value)
        return value

    # Cash flows -----------------------------------------------------------------------

    def security_cash_flows(
        self, day: dt.date, calendar: BusinessCalendar
    ) -> tuple[SecurityCashFlow, ...]:
        """Coupons and redemptions paid on the date, per unit of each line."""
        flows: list[SecurityCashFlow] = []
        for note in self.notes:
            coupon = note.coupon_on(day, calendar)
            if coupon:
                flows.append(SecurityCashFlow(note.line_id, "coupon", coupon / PRICE_BASIS))
            principal = note.principal_on(day, calendar)
            if principal:
                flows.append(SecurityCashFlow(note.line_id, "principal", principal / PRICE_BASIS))
        return tuple(flows)

    def trade_cash_flows(
        self, day: dt.date, context: ValuationContext
    ) -> tuple[TradeCashFlow, ...]:
        """Trade payments on the date, USD millions, positive when received.

        A forward settling on the date needs the context at that close; a swap payment
        needs the fixings of its period.
        """
        flows: list[TradeCashFlow] = []
        for forward in self.forwards:
            if day == forward.settlement_date:
                amount = forward.cash_flow_on(day, context)
                flows.append(
                    TradeCashFlow(forward.trade_id, forward.dealer, "forward_settlement", amount)
                )
        for swap in self.swaps:
            flows.extend(_swap_flow(swap, flow) for flow in swap.cash_flows_on(day, context))
        return tuple(flows)

    def has_trade_cash_flow_between(self, start: dt.date, end: dt.date) -> bool:
        """True when a trade pays on a date in the closed interval [start, end]."""
        for forward in self.forwards:
            if start <= forward.settlement_date <= end:
                return True
        return any(start <= p.payment <= end for swap in self.swaps for p in swap.periods)

    # Inception ------------------------------------------------------------------------

    def inception_report(self, context: ValuationContext) -> InceptionReport:
        """Checks at the as-of close: derivative values, line values, swap buckets.

        Raises:
            PortfolioError: If the context is not at the as-of date.
        """
        if context.date != self.as_of:
            raise PortfolioError("the inception report needs the as-of context")
        derivatives = tuple(
            ToleranceCheck(
                trade.trade_id, trade.value(context), 0.0, DERIVATIVE_INCEPTION_TOLERANCE
            )
            for trade in self.trades
        )
        lines = tuple(
            ToleranceCheck(
                line_id,
                self.line_value(line_id, self.opening_quantity(line_id), context),
                self.opening_market_values[line_id],
                OPENING_VALUE_TOLERANCE,
            )
            for line_id in self.line_ids
        )
        buckets = tuple(
            BucketCheck(
                swap.trade_id,
                swap.fixed_leg_modified_duration(context),
                self.swap_duration_buckets[swap.trade_id],
            )
            for swap in self.swaps
        )
        return InceptionReport(derivatives, lines, buckets)


def _swap_flow(swap: OvernightIndexSwap, flow: SwapCashFlow) -> TradeCashFlow:
    return TradeCashFlow(swap.trade_id, swap.dealer, f"swap_{flow.leg.value}", flow.amount)


def _build_note(
    line_id: str,
    maturity: dt.date,
    month_days: tuple[tuple[int, int], ...],
    increment: float,
    context: ValuationContext,
) -> TreasuryNote:
    probe = TreasuryNote(line_id, maturity, 0.0)
    cycle = sorted({(d.month, d.day) for d in (probe.coupon_date(0), probe.coupon_date(1))})
    if tuple(cycle) != tuple(sorted(month_days)):
        raise PortfolioError(
            f"{line_id}: coupon month-days {month_days} differ from the semi-annual cycle "
            f"of maturity {maturity.isoformat()}"
        )
    rate = round_down_coupon(par_coupon(line_id, maturity, context), increment)
    return probe.with_coupon_rate(rate)


def _build_swap(terms: SwapTerms, context: ValuationContext) -> OvernightIndexSwap:
    if terms.fixed_frequency_months != terms.float_frequency_months:
        raise PortfolioError(f"{terms.trade_id}: legs with different frequencies are not supported")
    if terms.day_count is not DayCount.ACT_360:
        raise PortfolioError(f"{terms.trade_id}: only ACT/360 swaps are supported")
    periods = swap_schedule(
        effective=terms.effective.date,
        maturity=terms.maturity,
        calendar=context.calendar,
        frequency_months=terms.fixed_frequency_months,
        period_end_convention=terms.period_end_convention,
        payment_lag_days=terms.payment_lag_days,
        payment_convention=terms.payment_convention,
    )
    unpriced = OvernightIndexSwap(
        terms.trade_id, terms.netting_set, terms.position, terms.notional, 0.0, periods
    )
    return unpriced.with_fixed_rate(unpriced.par_rate(context))


def _build_forward(terms: EquityForwardTerms, context: ValuationContext) -> EquityForward:
    return EquityForward.at_inception(
        terms.trade_id,
        terms.netting_set,
        terms.position,
        terms.notional,
        terms.settlement_date,
        context,
    )


def build_portfolio(
    configuration: FundConfig,
    as_of_state: MarketState,
    spread: SofrSpread,
    calendar: BusinessCalendar,
) -> Portfolio:
    """Construct every instrument of a configuration at the as-of close.

    Raises:
        PortfolioError: If the state is not at the configured as-of date, its index level
            differs from the configured one, or a term is not supported.
    """
    if as_of_state.date != configuration.time.as_of:
        raise PortfolioError("the market state is not at the configured as-of date")
    index_level = configuration.equity.index_level
    if abs(as_of_state.equity_index - index_level) > INDEX_LEVEL_TOLERANCE * index_level:
        raise PortfolioError("the market state's index level differs from the configuration")
    context = ValuationContext(as_of_state, spread, calendar)

    notes: list[TreasuryNote] = []
    faces: dict[str, float] = {}
    values: dict[str, float] = {}
    for line in configuration.treasuries:
        note = _build_note(
            line.line_id,
            line.maturity,
            line.coupon_month_pairs,
            line.coupon_rate_increment,
            context,
        )
        notes.append(note)
        faces[line.line_id] = line.opening_market_value / (note.dirty_price(context) / PRICE_BASIS)
        values[line.line_id] = line.opening_market_value

    equity_terms = configuration.equity
    equity = EquityHolding(equity_terms.line_id, equity_terms.opening_market_value / index_level)
    values[equity_terms.line_id] = equity_terms.opening_market_value

    forwards: list[EquityForward] = []
    swaps: list[OvernightIndexSwap] = []
    buckets: dict[str, DurationBucket] = {}
    for trade in configuration.trades:
        if isinstance(trade, EquityForwardTerms):
            forwards.append(_build_forward(trade, context))
        else:
            swaps.append(_build_swap(trade, context))
            buckets[trade.trade_id] = trade.duration_bucket

    return Portfolio(
        as_of=configuration.time.as_of,
        notes=tuple(notes),
        equity=equity,
        forwards=tuple(forwards),
        swaps=tuple(swaps),
        opening_faces=faces,
        opening_market_values=values,
        swap_duration_buckets=buckets,
    )
