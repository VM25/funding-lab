"""Market inputs of a valuation: state, SOFR spread, business calendar and fixings.

A valuation at date ``t`` is a value at the close of ``t``: cash flows paid on ``t`` are
excluded, and every discount factor runs from ``t`` with curve time calendar days / 365.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final

from marginbound.market.calendar import BusinessCalendar
from marginbound.market.curves import SofrCurve, SofrSpread, ZeroCurve
from marginbound.market.daycount import MONEY_MARKET_DAYS, calendar_days, curve_time
from marginbound.market.state import MarketState

BASIS_POINT: Final = 1e-4
"""One basis point, decimal."""


class InstrumentError(ValueError):
    """Raised for invalid instrument terms or a valuation outside an instrument's life."""


class FixingError(InstrumentError):
    """Raised when an overnight fixing needed for compounding is missing or invalid."""


def _empty_rates() -> Mapping[dt.date, float]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class OvernightFixings:
    """Published overnight rates by business day, simple ACT/360 decimals.

    The fixing of business day ``d`` applies from ``d`` to the next business day.

    Attributes:
        rates: Fixing by business date.
    """

    rates: Mapping[dt.date, float] = field(default_factory=_empty_rates)

    def __post_init__(self) -> None:
        frozen = MappingProxyType(dict(self.rates))
        for day, rate in frozen.items():
            if not (math.isfinite(rate) and rate > -MONEY_MARKET_DAYS):
                raise FixingError(f"fixing on {day.isoformat()} must be finite and above -360")
        object.__setattr__(self, "rates", frozen)

    @classmethod
    def from_states(cls, states: Iterable[MarketState]) -> OvernightFixings:
        """Fixings equal to the overnight rate in force on each state's date."""
        return cls({state.date: state.overnight_rate for state in states})

    @classmethod
    def constant(
        cls, rate: float, start: dt.date, end: dt.date, calendar: BusinessCalendar
    ) -> OvernightFixings:
        """The same fixing on every business day in the closed interval [start, end]."""
        return cls(dict.fromkeys(calendar.business_days(start, end), rate))

    def rate(self, day: dt.date) -> float:
        """Fixing of a business day.

        Raises:
            FixingError: If no fixing is recorded for the date.
        """
        try:
            return self.rates[day]
        except KeyError:
            raise FixingError(f"no overnight fixing for {day.isoformat()}") from None

    def compound_factor(self, start: dt.date, end: dt.date, calendar: BusinessCalendar) -> float:
        """Growth of one unit at the fixings over the nights from start up to end.

        ``prod_d (1 + r_d n_d / 360)`` over business days ``start <= d < end``, with
        ``n_d`` the calendar days from ``d`` to the next business day, or to ``end`` if
        that is earlier. One when ``end == start``.

        Raises:
            FixingError: If a fixing is missing.
            InstrumentError: If end precedes start.
        """
        if end < start:
            raise InstrumentError("compounding end precedes its start")
        factor = 1.0
        for day in calendar.business_days(start, end - dt.timedelta(days=1)):
            nights = calendar_days(day, min(calendar.next_business_day(day), end))
            factor *= 1.0 + self.rate(day) * nights / MONEY_MARKET_DAYS
        return factor


@dataclass(frozen=True, slots=True)
class ValuationContext:
    """The market of a valuation at the close of ``state.date``.

    Attributes:
        state: Market state: Treasury zero nodes, equity index, overnight rate.
        spread: Synthetic SOFR-minus-Treasury zero spread.
        calendar: Business calendar for payment and accrual dates.
        fixings: Overnight fixings published before the valuation date.
    """

    state: MarketState
    spread: SofrSpread
    calendar: BusinessCalendar
    fixings: OvernightFixings = field(default_factory=OvernightFixings)

    @property
    def date(self) -> dt.date:
        """Valuation date."""
        return self.state.date

    def treasury_curve(self) -> ZeroCurve:
        """Treasury zero curve of the state."""
        return self.state.treasury_curve()

    def sofr_curve(self) -> SofrCurve:
        """SOFR zero curve: Treasury curve plus the spread."""
        return self.state.sofr_curve(self.spread)

    def with_state(self, state: MarketState) -> ValuationContext:
        """Copy with another market state; spread, calendar and fixings unchanged."""
        return dataclasses.replace(self, state=state)

    def with_node_changes(self, node_changes: Iterable[float]) -> ValuationContext:
        """Copy with each Treasury node rate changed additively by a decimal amount.

        The SOFR curve moves with the Treasury curve; the spread is unchanged.
        """
        changes = tuple(node_changes)
        if len(changes) != len(self.state.node_rates):
            raise InstrumentError("one change is needed per curve node")
        rates = tuple(r + dr for r, dr in zip(self.state.node_rates, changes, strict=True))
        return self.with_state(dataclasses.replace(self.state, node_rates=rates))

    def with_parallel_shift(self, change: float) -> ValuationContext:
        """Copy with every Treasury node rate changed by the same decimal amount."""
        return self.with_node_changes((change,) * len(self.state.node_rates))


def node_sensitivities(
    value: Callable[[ValuationContext], float], context: ValuationContext
) -> tuple[float, ...]:
    """Change of a value for a one-basis-point rise of each Treasury curve node in turn.

    ``value(context with node k + 1 bp) - value(context)``, one entry per node, in the
    units of ``value``. The SOFR curve moves with the node; fixings do not.
    """
    base = value(context)
    count = len(context.state.node_rates)
    sensitivities: list[float] = []
    for k in range(count):
        changes = [0.0] * count
        changes[k] = BASIS_POINT
        sensitivities.append(value(context.with_node_changes(changes)) - base)
    return tuple(sensitivities)


def duration_of_flows(
    curve: ZeroCurve | SofrCurve, valuation_date: dt.date, flows: Iterable[tuple[dt.date, float]]
) -> float:
    """Modified duration of cash flows under a parallel shift of the zero curve, years.

    ``-(1/V) dV/dy = sum m_i CF_i P_i / sum CF_i P_i`` for continuously compounded zero
    rates, with ``m_i`` the curve time of each payment.

    Raises:
        InstrumentError: If the flows have no positive present value.
    """
    weighted = 0.0
    present = 0.0
    for payment, amount in flows:
        years = curve_time(valuation_date, payment)
        pv = amount * curve.discount_between(valuation_date, payment)
        weighted += years * pv
        present += pv
    if not present > 0.0:
        raise InstrumentError("modified duration needs a positive present value")
    return weighted / present
