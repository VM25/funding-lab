"""Equity holding on the total-return index: value = units x index level."""

from __future__ import annotations

import math
from dataclasses import dataclass

from marginbound.instruments.context import InstrumentError, ValuationContext


@dataclass(frozen=True, slots=True)
class EquityHolding:
    """Index units of the equity portfolio.

    Attributes:
        line_id: Security line identifier.
        units: Index units; value in USD millions is ``units * S``.
    """

    line_id: str
    units: float

    def __post_init__(self) -> None:
        if not self.line_id:
            raise InstrumentError("an equity holding needs a line identifier")
        if not (math.isfinite(self.units) and self.units >= 0.0):
            raise InstrumentError("equity units must be finite and non-negative")

    @staticmethod
    def unit_value(context: ValuationContext) -> float:
        """Value of one index unit, USD millions: the index level."""
        return context.state.equity_index

    def value(self, context: ValuationContext) -> float:
        """Value of the holding, USD millions."""
        return self.units * context.state.equity_index
