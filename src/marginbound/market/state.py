"""Market state on a business day and its one-day evolution.

The state holds the Treasury zero rates at the curve nodes (continuously compounded
decimals), the equity total-return index level and the overnight rate ``r_on`` (simple,
ACT/360 decimal). The overnight rate in force is the base rate plus a funding-spread
add-on; the add-on is a level relative to the base rate, set for the days it applies, and
does not accumulate from one day to the next. The continuously compounded ACT/365
equivalent of the rate in force is ``r_cc = 365 ln(1 + r_on / 360)``.

One step to the next business day, ``g`` calendar days later:

* each node rate changes additively by its innovation;
* ``ln S`` increases by ``r_cc g / 365 + mu g / 365 + e``, with ``r_cc`` from the
  overnight rate in force over the gap, ``mu`` the equity risk premium (continuously
  compounded, per year) and ``e`` the equity log-return innovation;
* the base overnight rate is unchanged; the add-on in force on the new date is the one
  passed to the step (zero unless stated), whatever the add-on of the previous date.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.timegrid import TimeGrid
from marginbound.market.curves import SofrCurve, SofrSpread, ZeroCurve
from marginbound.market.daycount import CALENDAR_YEAR_DAYS, MONEY_MARKET_DAYS, calendar_days

TREASURY_NODE_YEARS: Final = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0)
"""Treasury zero-curve node maturities, years."""
INITIAL_EQUITY_INDEX: Final = 100.0
"""Equity total-return index level at the as-of date."""
R_CC_CONSISTENCY_TOLERANCE: Final = 1e-12
"""Largest accepted difference between a stored and a recomputed ``r_cc``."""


class MarketStateError(ValueError):
    """Raised for an invalid market state or step."""


def continuous_overnight_rate(r_on: float) -> float:
    """``365 ln(1 + r_on / 360)``: an ACT/360 simple rate as a continuously compounded
    ACT/365 rate, decimals."""
    return CALENDAR_YEAR_DAYS * math.log1p(r_on / MONEY_MARKET_DAYS)


@dataclass(frozen=True, slots=True)
class MarketState:
    """Market state at the close of a grid day.

    Attributes:
        date: Calendar date.
        day: Grid day index; 0 is the as-of date.
        node_rates: Treasury zero rate at each node, continuously compounded decimals.
        equity_index: Equity total-return index level.
        base_overnight_rate: Base overnight rate, simple ACT/360 decimal.
        node_maturities_years: Node maturities of ``node_rates``, years.
        overnight_addon: Funding-spread add-on in force on the date, a level relative to
            the base overnight rate, simple ACT/360 decimal.
    """

    date: dt.date
    day: int
    node_rates: tuple[float, ...]
    equity_index: float
    base_overnight_rate: float
    node_maturities_years: tuple[float, ...] = TREASURY_NODE_YEARS
    overnight_addon: float = 0.0

    def __post_init__(self) -> None:
        if self.day < 0:
            raise MarketStateError("day index must be non-negative")
        if len(self.node_rates) != len(self.node_maturities_years):
            raise MarketStateError(
                f"expected {len(self.node_maturities_years)} node rates, got {len(self.node_rates)}"
            )
        if not all(math.isfinite(r) for r in self.node_rates):
            raise MarketStateError("node rates must be finite")
        if not (math.isfinite(self.equity_index) and self.equity_index > 0.0):
            raise MarketStateError("equity index must be finite and positive")
        if not (math.isfinite(self.base_overnight_rate) and math.isfinite(self.overnight_addon)):
            raise MarketStateError("base overnight rate and add-on must be finite")
        if not self.overnight_rate > -MONEY_MARKET_DAYS:
            raise MarketStateError("overnight rate in force must be above -360")

    @classmethod
    def from_parameters(
        cls, parameters: ParameterFile, equity_index: float = INITIAL_EQUITY_INDEX
    ) -> MarketState:
        """State at the as-of date from the parameter file, day 0.

        Raises:
            MarketStateError: If the stored ``r_cc`` disagrees with ``r_on``.
        """
        as_of = parameters.as_of
        r_on = as_of.overnight.r_on
        if abs(continuous_overnight_rate(r_on) - as_of.overnight.r_cc) > (
            R_CC_CONSISTENCY_TOLERANCE
        ):
            raise MarketStateError("parameter file r_cc disagrees with 365 ln(1 + r_on / 360)")
        return cls(
            date=as_of.as_of,
            day=0,
            node_rates=tuple(as_of.node_values),
            equity_index=equity_index,
            base_overnight_rate=r_on,
            node_maturities_years=tuple(parameters.node_maturities_years),
        )

    @property
    def overnight_rate(self) -> float:
        """Overnight rate in force: base rate plus add-on, simple ACT/360 decimal."""
        return self.base_overnight_rate + self.overnight_addon

    @property
    def r_cc(self) -> float:
        """Continuously compounded ACT/365 equivalent of the overnight rate in force."""
        return continuous_overnight_rate(self.overnight_rate)

    @property
    def log_equity_index(self) -> float:
        """Natural logarithm of the equity index."""
        return math.log(self.equity_index)

    def treasury_curve(self) -> ZeroCurve:
        """Treasury zero curve on the nodes."""
        key = (self.node_maturities_years, self.node_rates, _negative_zeros(self.node_rates))
        curve = _TREASURY_CURVES.get(key)
        if curve is None:
            curve = ZeroCurve(self.node_maturities_years, self.node_rates)
            _remember(_TREASURY_CURVES, key, curve)
        return curve

    def sofr_curve(self, spread: SofrSpread) -> SofrCurve:
        """SOFR zero curve: the Treasury curve plus the given synthetic spread."""
        terms = (spread.long_spread, spread.short_spread, spread.short_to_years)
        key = (
            self.node_maturities_years,
            self.node_rates,
            _negative_zeros(self.node_rates),
            spread,
            _negative_zeros(terms),
        )
        curve = _SOFR_CURVES.get(key)
        if curve is None:
            curve = SofrCurve(self.treasury_curve(), spread)
            _remember(_SOFR_CURVES, key, curve)
        return curve


_CURVE_MEMO_SIZE: Final = 2048
"""Curves kept per memo; the memo is cleared when full."""
_TREASURY_CURVES: Final[dict[tuple[object, ...], ZeroCurve]] = {}
"""Treasury curves by exact node rates. Curves are immutable values: a curve taken from the
memo is equal, bit for bit, to one built afresh."""
_SOFR_CURVES: Final[dict[tuple[object, ...], SofrCurve]] = {}
"""SOFR curves by exact node rates and spread, as ``_TREASURY_CURVES``."""


def _negative_zeros(values: tuple[float, ...]) -> tuple[int, ...]:
    """Positions of the negative zeros among ``values``, which compare equal to positive
    zeros: part of a memo key, so that a memo never returns a curve whose zeros differ in
    sign from the requested ones."""
    return tuple(i for i, v in enumerate(values) if v == 0.0 and math.copysign(1.0, v) < 0.0)


def _remember[K, V](memo: dict[K, V], key: K, value: V) -> None:
    if len(memo) >= _CURVE_MEMO_SIZE:
        memo.clear()
    memo[key] = value


def step(
    state: MarketState,
    node_changes: Sequence[float],
    equity_innovation: float,
    next_date: dt.date,
    equity_premium: float = 0.0,
    overnight_addon: float = 0.0,
) -> MarketState:
    """State at the next grid day.

    Args:
        state: State at the previous grid day.
        node_changes: Additive change of each node rate, decimals.
        equity_innovation: Equity log-return innovation ``e``.
        next_date: Date of the next grid day.
        equity_premium: Equity risk premium, continuously compounded decimal per year,
            accrued over calendar days / 365.
        overnight_addon: Add-on in force on ``next_date``, a level relative to the base
            overnight rate (not a change from the add-on of ``state``), simple ACT/360
            decimal; carry over the gap uses the rate in force on ``state``'s date.

    Raises:
        MarketStateError: If ``next_date`` does not follow the state's date or an input
            is not finite or of the wrong length.
    """
    if next_date <= state.date:
        raise MarketStateError("next date must follow the state's date")
    if len(node_changes) != len(state.node_rates):
        raise MarketStateError("one change is needed per node")
    inputs = (*node_changes, equity_innovation, equity_premium, overnight_addon)
    if not all(math.isfinite(v) for v in inputs):
        raise MarketStateError("step inputs must be finite")
    years = calendar_days(state.date, next_date) / CALENDAR_YEAR_DAYS
    log_return = (state.r_cc + equity_premium) * years + equity_innovation
    return MarketState(
        date=next_date,
        day=state.day + 1,
        node_rates=tuple(r + dr for r, dr in zip(state.node_rates, node_changes, strict=True)),
        equity_index=state.equity_index * math.exp(log_return),
        base_overnight_rate=state.base_overnight_rate,
        node_maturities_years=state.node_maturities_years,
        overnight_addon=overnight_addon,
    )


def flat_path(
    initial: MarketState, grid: TimeGrid, equity_premium: float = 0.0
) -> tuple[MarketState, ...]:
    """States on every grid day with zero innovations, starting from the day-0 state.

    Raises:
        MarketStateError: If the initial state is not day 0 on the grid's as-of date.
    """
    if initial.day != 0 or initial.date != grid.date_of(0):
        raise MarketStateError("the initial state must be day 0 on the grid's as-of date")
    zeros = (0.0,) * len(initial.node_rates)
    states = [initial]
    for day in range(1, grid.last_day + 1):
        states.append(step(states[-1], zeros, 0.0, grid.date_of(day), equity_premium))
    return tuple(states)
