"""Helpers shared by the instrument tests: reference inputs and simple market contexts."""

import datetime as dt
from functools import cache
from pathlib import Path

from marginbound.calibration.parameters import ParameterFile, read_parameters
from marginbound.config.schema import FundConfig, load_fund_config
from marginbound.instruments.context import OvernightFixings, ValuationContext
from marginbound.instruments.portfolio import Portfolio, build_portfolio
from marginbound.market.calendar import BusinessCalendar
from marginbound.market.curves import SofrSpread
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.state import TREASURY_NODE_YEARS, MarketState

ROOT = Path(__file__).resolve().parents[2]
AS_OF = dt.date(2025, 12, 31)
ZERO_SPREAD = SofrSpread(long_spread=0.0, short_spread=0.0)


@cache
def reference_config() -> FundConfig:
    """The reference fund configuration."""
    return load_fund_config(ROOT / "config" / "reference.json")


@cache
def parameters() -> ParameterFile:
    """The calibrated parameter file."""
    return read_parameters(ROOT / "data" / "calibration" / "parameters.json")


@cache
def calendar() -> BusinessCalendar:
    """Business calendar of the reference configuration."""
    return BusinessCalendar.from_time_settings(reference_config().time)


@cache
def reference_spread() -> SofrSpread:
    """Base-case synthetic SOFR spread at the as-of date."""
    return sofr_spread_from_parameters(parameters())


@cache
def as_of_state() -> MarketState:
    """Market state at the as-of close."""
    return MarketState.from_parameters(parameters())


@cache
def reference_context() -> ValuationContext:
    """Valuation context at the as-of close."""
    return ValuationContext(as_of_state(), reference_spread(), calendar())


@cache
def reference_portfolio() -> Portfolio:
    """Reference portfolio built at the as-of close."""
    return build_portfolio(reference_config(), as_of_state(), reference_spread(), calendar())


def flat_state(
    rate: float,
    day: dt.date = AS_OF,
    overnight_rate: float = 0.0,
    equity_index: float = 100.0,
    day_index: int = 0,
) -> MarketState:
    """State with every Treasury node at the same continuously compounded rate."""
    return MarketState(
        date=day,
        day=day_index,
        node_rates=(rate,) * len(TREASURY_NODE_YEARS),
        equity_index=equity_index,
        base_overnight_rate=overnight_rate,
    )


def flat_context(
    rate: float,
    day: dt.date = AS_OF,
    overnight_rate: float = 0.0,
    equity_index: float = 100.0,
    fixings: OvernightFixings | None = None,
) -> ValuationContext:
    """Context on a flat Treasury curve with a zero SOFR spread: P(m) = exp(-rate m)."""
    return ValuationContext(
        flat_state(rate, day, overnight_rate, equity_index),
        ZERO_SPREAD,
        calendar(),
        fixings if fixings is not None else OvernightFixings(),
    )
