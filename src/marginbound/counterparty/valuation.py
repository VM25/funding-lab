"""Vectorised valuation of netting sets along many market paths.

The value of a netting set at the close of grid day ``t`` is the sum of its trades' values
under the valuation formulas of ``marginbound.instruments``, evaluated on every path at
once from the Treasury zero rates at the curve nodes and the equity index of that close:

* SOFR discount factor ``P_S(t, u) = exp(-(z_t(m) + s(m)) m)``, ``m`` = calendar days from
  ``t`` to ``u`` / 365, ``z_t`` linear in maturity between the nodes and flat outside, ``s``
  the synthetic SOFR spread;
* equity forward ``V = sign n (S_t - K P_S(t, T_F))`` before its settlement close, zero
  from it;
* overnight-index swap ``V = sign (PV_float - N K sum alpha_i P_S(t, pay_i))`` over the
  periods paid after ``t``; the floating coupon of a period not yet started is
  ``N (P_S(t, start) / P_S(t, end) - 1) P_S(t, pay)``, of the current period
  ``N (A_t / P_S(t, end) - 1) P_S(t, pay)`` with ``A_t`` the compounded overnight fixings
  from the period start up to but excluding ``t``, and of a period ended and not yet paid
  ``N (A_end - 1) P_S(t, pay)``.

Interpolation weights, spreads and compounded fixings depend only on the dates, so they
are fixed once per netting set; the path-dependent part is elementwise array arithmetic in
a fixed order. A path's values therefore never depend on the other paths valued with it.

The equity exposure of a netting set is the change of its value per unit relative change of
the equity index at the same close, ``sum over forwards of sign n S_t`` before settlement:
the value is linear in the index, so ``V(S (1 + J)) = V(S) + J E``.

Units: USD millions; zero rates as continuously compounded decimals; the index in points.
"""

from __future__ import annotations

import datetime as dt
import itertools
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from marginbound.counterparty.types import CounterpartyError
from marginbound.instruments.context import OvernightFixings
from marginbound.instruments.forward import EquityForward
from marginbound.instruments.portfolio import Portfolio
from marginbound.instruments.swap import OvernightIndexSwap
from marginbound.market.calendar import BusinessCalendar
from marginbound.market.curves import SofrSpread
from marginbound.market.daycount import curve_time

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DiscountTerm:
    """Static part of a SOFR discount factor from a valuation date to a payment date.

    ``z(m) = z_lower + weight (z_upper - z_lower)`` on the Treasury nodes (both indices equal
    and the weight zero outside the nodes), then ``exp(-(z(m) + spread) m)``.

    Attributes:
        maturity_years: ``m``, calendar days / 365.
        lower: Index of the lower interpolation node.
        upper: Index of the upper interpolation node.
        weight: Interpolation weight of the upper node.
        spread: Synthetic SOFR spread ``s(m)``, decimal.
    """

    maturity_years: float
    lower: int
    upper: int
    weight: float
    spread: float

    def discount(self, node_rates: FloatArray) -> FloatArray:
        """Discount factor on each path from node rates of shape (paths, nodes)."""
        if self.maturity_years == 0.0:
            return np.ones(node_rates.shape[0])
        low = node_rates[:, self.lower]
        zero = low + self.weight * (node_rates[:, self.upper] - low)
        factor: FloatArray = np.exp(-(zero + self.spread) * self.maturity_years)
        return factor


def discount_term(
    valuation_date: dt.date,
    payment_date: dt.date,
    node_years: Sequence[float],
    spread: SofrSpread,
) -> DiscountTerm:
    """Static part of ``P_S(valuation_date, payment_date)`` on the given nodes."""
    years = curve_time(valuation_date, payment_date)
    nodes = tuple(node_years)
    if years <= nodes[0]:
        lower = upper = 0
        weight = 0.0
    elif years >= nodes[-1]:
        lower = upper = len(nodes) - 1
        weight = 0.0
    else:
        upper = bisect_right(nodes, years)
        lower = upper - 1
        weight = (years - nodes[lower]) / (nodes[upper] - nodes[lower])
    return DiscountTerm(years, lower, upper, weight, spread.spread(years))


class CouponStage(StrEnum):
    """Stage of a swap period at a valuation date."""

    UNSTARTED = "unstarted"
    CURRENT = "current"
    ENDED = "ended"


@dataclass(frozen=True, slots=True)
class CouponTerm:
    """Static part of one swap period paid after a valuation date.

    Attributes:
        stage: Stage of the period at the valuation date.
        accrual: ACT/360 year fraction of the period.
        accrued: Compounded fixings ``A``: from the start up to the valuation date for the
            current period, over the whole period for an ended one, 1 otherwise.
        start: Discount to the period start (unstarted periods only).
        end: Discount to the period end (unstarted and current periods).
        payment: Discount to the payment date.
    """

    stage: CouponStage
    accrual: float
    accrued: float
    start: DiscountTerm | None
    end: DiscountTerm | None
    payment: DiscountTerm

    def growth(self, node_rates: FloatArray) -> FloatArray:
        """Floating growth factor on each path: ``P_S(t, start) / P_S(t, end)`` before the
        start, ``A_t / P_S(t, end)`` in the period and ``A_end`` after its end.

        Raises:
            CounterpartyError: If a discount the stage needs is missing.
        """
        if self.stage is CouponStage.ENDED:
            return np.full(node_rates.shape[0], self.accrued)
        if self.end is None:
            raise CounterpartyError("a started or unstarted period needs its end discount")
        if self.stage is CouponStage.CURRENT:
            current: FloatArray = self.accrued / self.end.discount(node_rates)
            return current
        if self.start is None:
            raise CounterpartyError("an unstarted period needs its start discount")
        unstarted: FloatArray = self.start.discount(node_rates) / self.end.discount(node_rates)
        return unstarted


@dataclass(frozen=True, slots=True)
class ForwardGrid:
    """An equity forward on every grid day.

    Attributes:
        trade_id: Trade.
        coefficient: ``sign n``, USD millions per index point.
        strike: ``K``, index points.
        discounts: Discount to the settlement date on each day before the settlement close;
            None from it, where the value is zero.
    """

    trade_id: str
    coefficient: float
    strike: float
    discounts: tuple[DiscountTerm | None, ...]

    def values(self, node_rates: FloatArray, equity_index: FloatArray) -> FloatArray:
        """Value on each path and day, shape (paths, days + 1)."""
        values = np.zeros(equity_index.shape)
        for day, term in enumerate(self.discounts):
            if term is None:
                continue
            factor = term.discount(node_rates[:, day, :])
            values[:, day] = self.coefficient * (equity_index[:, day] - self.strike * factor)
        return values

    def equity_exposure(self, equity_index: FloatArray) -> FloatArray:
        """``sign n S_t`` before the settlement close, zero from it, shape (paths, days + 1)."""
        exposure = np.zeros(equity_index.shape)
        for day, term in enumerate(self.discounts):
            if term is not None:
                exposure[:, day] = self.coefficient * equity_index[:, day]
        return exposure


@dataclass(frozen=True, slots=True)
class SwapGrid:
    """An overnight-index swap on every grid day.

    Attributes:
        trade_id: Trade.
        sign: +1 fixed payer, -1 fixed receiver.
        notional: ``N``, USD millions.
        fixed_rate: ``K``, ACT/360 decimal.
        coupons: Periods paid after each day's close, by day.
    """

    trade_id: str
    sign: float
    notional: float
    fixed_rate: float
    coupons: tuple[tuple[CouponTerm, ...], ...]

    def values(self, node_rates: FloatArray, equity_index: FloatArray) -> FloatArray:
        """Value on each path and day, shape (paths, days + 1)."""
        values = np.zeros(equity_index.shape)
        fixed_amount = self.notional * self.fixed_rate
        for day, terms in enumerate(self.coupons):
            if not terms:
                continue
            rates = node_rates[:, day, :]
            annuity = np.zeros(rates.shape[0])
            floating = np.zeros(rates.shape[0])
            for term in terms:
                pay = term.payment.discount(rates)
                annuity = annuity + term.accrual * pay
                growth = term.growth(rates)
                floating = floating + self.notional * (growth - 1.0) * pay
            values[:, day] = self.sign * (floating - fixed_amount * annuity)
        return values


def forward_grid(
    forward: EquityForward,
    dates: Sequence[dt.date],
    node_years: Sequence[float],
    spread: SofrSpread,
) -> ForwardGrid:
    """Static valuation terms of a forward on the given dates."""
    discounts = tuple(
        None
        if day >= forward.settlement_date
        else discount_term(day, forward.settlement_date, node_years, spread)
        for day in dates
    )
    return ForwardGrid(forward.trade_id, forward.sign * forward.units, forward.strike, discounts)


def swap_grid(
    swap: OvernightIndexSwap,
    dates: Sequence[dt.date],
    node_years: Sequence[float],
    spread: SofrSpread,
    calendar: BusinessCalendar,
    fixings: OvernightFixings,
) -> SwapGrid:
    """Static valuation terms of a swap on the given dates.

    Raises:
        FixingError: If a fixing needed to compound a started period is missing.
    """
    coupons: list[tuple[CouponTerm, ...]] = []
    for day in dates:
        terms: list[CouponTerm] = []
        for period in swap.periods:
            if period.payment <= day:
                continue
            payment = discount_term(day, period.payment, node_years, spread)
            if day < period.start:
                terms.append(
                    CouponTerm(
                        CouponStage.UNSTARTED,
                        period.accrual,
                        1.0,
                        discount_term(day, period.start, node_years, spread),
                        discount_term(day, period.end, node_years, spread),
                        payment,
                    )
                )
            elif day < period.end:
                accrued = fixings.compound_factor(period.start, day, calendar)
                terms.append(
                    CouponTerm(
                        CouponStage.CURRENT,
                        period.accrual,
                        accrued,
                        None,
                        discount_term(day, period.end, node_years, spread),
                        payment,
                    )
                )
            else:
                accrued = fixings.compound_factor(period.start, period.end, calendar)
                terms.append(
                    CouponTerm(CouponStage.ENDED, period.accrual, accrued, None, None, payment)
                )
        coupons.append(tuple(terms))
    return SwapGrid(swap.trade_id, swap.sign, swap.notional, swap.fixed_rate, tuple(coupons))


@dataclass(frozen=True, slots=True)
class NettingSetValuation:
    """Vectorised valuation of one dealer's trades on a grid of closes.

    Attributes:
        dealer: Dealer of the netting set.
        dates: Valuation dates, day 0 to the last day.
        node_years: Treasury node maturities of the node-rate arrays, years.
        forwards: Valuation grids of the dealer's forwards, in portfolio order.
        swaps: Valuation grids of the dealer's swaps, in portfolio order.
    """

    dealer: str
    dates: tuple[dt.date, ...]
    node_years: tuple[float, ...]
    forwards: tuple[ForwardGrid, ...]
    swaps: tuple[SwapGrid, ...]

    @classmethod
    def build(
        cls,
        portfolio: Portfolio,
        dealer: str,
        dates: Sequence[dt.date],
        node_years: Sequence[float],
        spread: SofrSpread,
        calendar: BusinessCalendar,
        fixings: OvernightFixings,
    ) -> NettingSetValuation:
        """Valuation grids of a dealer's trades in a portfolio.

        Raises:
            CounterpartyError: If the dealer has no trade or the dates do not increase.
        """
        trades = [trade for trade in portfolio.trades if trade.dealer == dealer]
        if not trades:
            raise CounterpartyError(f"no trade with dealer {dealer!r}")
        days = tuple(dates)
        if len(days) < 1 or any(b <= a for a, b in itertools.pairwise(days)):
            raise CounterpartyError("valuation dates must be strictly increasing")
        nodes = tuple(float(m) for m in node_years)
        forwards = tuple(
            forward_grid(trade, days, nodes, spread)
            for trade in trades
            if isinstance(trade, EquityForward)
        )
        swaps = tuple(
            swap_grid(trade, days, nodes, spread, calendar, fixings)
            for trade in trades
            if isinstance(trade, OvernightIndexSwap)
        )
        return cls(dealer, days, nodes, forwards, swaps)

    @property
    def trade_grids(self) -> tuple[ForwardGrid | SwapGrid, ...]:
        """Every trade grid: forwards, then swaps."""
        return (*self.forwards, *self.swaps)

    @property
    def trade_ids(self) -> tuple[str, ...]:
        """Trades of the netting set: forwards, then swaps."""
        return (*(f.trade_id for f in self.forwards), *(s.trade_id for s in self.swaps))

    def _check(self, node_rates: FloatArray, equity_index: FloatArray) -> None:
        days = len(self.dates)
        if equity_index.ndim != 2 or equity_index.shape[1] != days:
            raise CounterpartyError(f"the equity index must have shape (paths, {days})")
        expected = (equity_index.shape[0], days, len(self.node_years))
        if node_rates.shape != expected:
            raise CounterpartyError(f"node rates must have shape {expected}")

    def trade_values(
        self, trade_id: str, node_rates: FloatArray, equity_index: FloatArray
    ) -> FloatArray:
        """Value of one trade on each path and day, shape (paths, days + 1).

        Raises:
            CounterpartyError: If the trade is not in the netting set or a shape is wrong.
        """
        self._check(node_rates, equity_index)
        for grid in self.trade_grids:
            if grid.trade_id == trade_id:
                return grid.values(node_rates, equity_index)
        raise CounterpartyError(f"no trade {trade_id!r} in the netting set of {self.dealer}")

    def values(self, node_rates: FloatArray, equity_index: FloatArray) -> FloatArray:
        """``V_k(t)`` on each path and day, shape (paths, days + 1), positive for a claim of
        the fund.

        Args:
            node_rates: Treasury zero rates, shape (paths, days + 1, nodes).
            equity_index: Equity index, shape (paths, days + 1).

        Raises:
            CounterpartyError: If a shape is wrong.
        """
        self._check(node_rates, equity_index)
        total = np.zeros(equity_index.shape)
        for grid in self.trade_grids:
            total = total + grid.values(node_rates, equity_index)
        return total

    def equity_exposure(self, equity_index: FloatArray) -> FloatArray:
        """``E_k(t) = sum over forwards of sign n S_t`` before settlement, shape
        (paths, days + 1).

        Raises:
            CounterpartyError: If the shape is wrong.
        """
        if equity_index.ndim != 2 or equity_index.shape[1] != len(self.dates):
            raise CounterpartyError(f"the equity index must have shape (paths, {len(self.dates)})")
        total = np.zeros(equity_index.shape)
        for grid in self.forwards:
            total = total + grid.equity_exposure(equity_index)
        return total
