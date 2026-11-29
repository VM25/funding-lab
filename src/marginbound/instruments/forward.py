"""Cash-settled forward on the equity total-return index.

The forward is on ``n = N / S_0`` index units, with ``N`` the inception notional and
``S_0`` the index at inception. Value to the fund at the close of ``t`` before settlement:

    ``V = sign n (S_t - K P_S(t, T_F))``, sign +1 long and -1 short.

The inception strike ``K = S_0 / P_S(t_0, T_F)`` gives zero value at inception. At
settlement the fund receives ``sign n (S_T - K)``; from the settlement close on the value
is zero.

With no innovation the index grows at the overnight rate, ``S_t = S_0 e^(r_cc tau)`` with
``tau`` the calendar days from inception over 365, and the curve's node rates are
unchanged. The value then changes only through cost of carry, the passage of time along
the curve to the settlement date:

    ``V_t = sign N (e^(r_cc tau) - P_S(t, T_F) / P_S(t_0, T_F))``.

It is constant only where the SOFR zero rate to the settlement date equals the overnight
rate ``r_cc`` at every remaining maturity.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass

from marginbound.config.schema import ForwardPosition
from marginbound.instruments.context import InstrumentError, ValuationContext, node_sensitivities


def position_sign(position: ForwardPosition) -> float:
    """+1 for a long and -1 for a short position."""
    return 1.0 if position is ForwardPosition.LONG else -1.0


@dataclass(frozen=True, slots=True)
class EquityForward:
    """Equity index forward in one netting set.

    Attributes:
        trade_id: Trade identifier.
        dealer: Netting set (dealer) identifier.
        position: Long or short.
        notional: Inception notional, USD millions.
        settlement_date: Cash-settlement and payment date.
        strike: Strike, index points.
        units: Index units ``n = N / S_0``.
    """

    trade_id: str
    dealer: str
    position: ForwardPosition
    notional: float
    settlement_date: dt.date
    strike: float
    units: float

    def __post_init__(self) -> None:
        if not (self.trade_id and self.dealer):
            raise InstrumentError("a forward needs a trade and a dealer identifier")
        values = (self.notional, self.strike, self.units)
        if not all(math.isfinite(v) and v > 0.0 for v in values):
            raise InstrumentError("forward notional, strike and units must be finite and positive")

    @classmethod
    def at_inception(
        cls,
        trade_id: str,
        dealer: str,
        position: ForwardPosition,
        notional: float,
        settlement_date: dt.date,
        context: ValuationContext,
    ) -> EquityForward:
        """Forward struck for zero value at the close of the context date.

        ``n = N / S_0`` and ``K = S_0 / P_S(t_0, T_F)``.

        Raises:
            InstrumentError: If settlement is not after the inception date.
        """
        if settlement_date <= context.date:
            raise InstrumentError("forward settlement must follow inception")
        index = context.state.equity_index
        discount = context.sofr_curve().discount_between(context.date, settlement_date)
        return cls(
            trade_id=trade_id,
            dealer=dealer,
            position=position,
            notional=notional,
            settlement_date=settlement_date,
            strike=index / discount,
            units=notional / index,
        )

    @property
    def sign(self) -> float:
        """+1 long, -1 short."""
        return position_sign(self.position)

    def reversed(self) -> EquityForward:
        """The same forward with the opposite position."""
        opposite = (
            ForwardPosition.SHORT if self.position is ForwardPosition.LONG else ForwardPosition.LONG
        )
        return EquityForward(
            self.trade_id,
            self.dealer,
            opposite,
            self.notional,
            self.settlement_date,
            self.strike,
            self.units,
        )

    def value(self, context: ValuationContext) -> float:
        """Value to the fund at the close, USD millions; zero from the settlement close."""
        t = context.date
        if t >= self.settlement_date:
            return 0.0
        discount = context.sofr_curve().discount_between(t, self.settlement_date)
        return self.sign * self.units * (context.state.equity_index - self.strike * discount)

    def equity_delta(self, context: ValuationContext) -> float:
        """Value change per index point, USD millions: ``sign n`` before settlement."""
        return 0.0 if context.date >= self.settlement_date else self.sign * self.units

    def node_sensitivities(self, context: ValuationContext) -> tuple[float, ...]:
        """Value change, USD millions, for a 1 bp rise at each curve node."""
        return node_sensitivities(self.value, context)

    def cash_flow_on(self, day: dt.date, context: ValuationContext) -> float:
        """Settlement amount received by the fund on the date, USD millions.

        ``sign n (S_T - K)`` on the settlement date, zero on any other date. The context
        must be at the close of the settlement date.

        Raises:
            InstrumentError: If the date is the settlement date and the context is not.
        """
        if day != self.settlement_date:
            return 0.0
        if context.date != day:
            raise InstrumentError("the settlement amount needs the settlement-date close")
        return self.sign * self.units * (context.state.equity_index - self.strike)
