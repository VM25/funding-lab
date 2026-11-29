"""State of the market at the as-of date and the swap sensitivity of the test series.

Overnight rate: ``r_on`` is the median of the ten SOFR fixings (ACT/360 simple rates,
decimals) on the bond-market business days ending at the as-of date, with the last
business day of any year excluded; the as-of fixing itself is kept as the declared
sensitivity value. Its continuously compounded ACT/365 equivalent is
``r_cc = 365 ln(1 + r_on / 360)``.

Curves: Treasury zero rates are continuously compounded decimals, linear in maturity
between nodes and flat outside them. The SOFR discount factor is
``P_S(t0, m) = exp(-(z(m) + s(m)) m)`` with a synthetic spread ``s(m)``: constant
``s_long`` for ``m >= 1``, equal to ``s_short = r_cc - z(0.25)`` for ``m <= 0.25`` and
linear in between.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

import numpy as np
import polars as pl

from marginbound.calibration.factors import NODE_MATURITIES_YEARS, FloatArray
from marginbound.data.calendars import US_BOND_CALENDAR, MarketCalendar
from marginbound.data.sample import NODE_COLUMNS

AS_OF: Final = date(2025, 12, 31)
SWAP_NOTIONAL: Final = 60.0
"""Combined notional of the pay-fixed swaps, currency units."""
SWAP_PAYMENT_YEARS: Final = (1.0, 2.0, 3.0, 4.0, 5.0)
SWAP_SPREAD_LONG: Final = -0.0025
"""Synthetic SOFR-minus-Treasury zero spread for maturities of one year and more, decimal."""
SPREAD_LONG_FROM_YEARS: Final = 1.0
SPREAD_SHORT_TO_YEARS: Final = 0.25
BASIS_POINT: Final = 1e-4
OVERNIGHT_FIXINGS: Final = 10
"""Fixings in the median that sets the overnight rate."""
MONEY_MARKET_DAYS: Final = 360.0
"""Day-count denominator of a SOFR fixing (ACT/360)."""
CALENDAR_YEAR_DAYS: Final = 365.0
"""Day-count denominator of the continuously compounded rate (ACT/365)."""
_MAX_CALENDAR_SEARCH_DAYS: Final = 60


class AsOfError(ValueError):
    """Raised when the as-of state cannot be read from the inputs."""


@dataclass(frozen=True, slots=True)
class OvernightRate:
    """Overnight rate set from recent SOFR fixings.

    Attributes:
        fixing_dates: Dates of the fixings in the median, ascending.
        fixings: Fixings on those dates, ACT/360 decimals.
        r_on: Median fixing, ACT/360 decimal.
        r_cc: ``365 ln(1 + r_on / 360)``, continuously compounded ACT/365 decimal.
    """

    fixing_dates: tuple[date, ...]
    fixings: tuple[float, ...]
    r_on: float
    r_cc: float


@dataclass(frozen=True, slots=True)
class AsOfState:
    """Market state at the as-of date.

    Attributes:
        as_of: Valuation date.
        node_values: Zero rate at each node of ``NODE_MATURITIES_YEARS``, decimals.
        overnight: Overnight rate used for carry and the short end of the SOFR curve.
        sofr_fixing: SOFR fixing for the as-of date, ACT/360 decimal; the declared
            sensitivity value of ``r_on``.
        sofr_fixing_cc: Continuously compounded equivalent of ``sofr_fixing``.
        swap_spread_long: Synthetic spread ``s`` for maturities of one year and more.
        swap_spread_short: ``r_cc - z(0.25)``, the spread up to 0.25 years.
        swap_discount_factors: ``P_S(t0, i)`` for ``i`` in ``SWAP_PAYMENT_YEARS``.
        dv01_per_bp: ``N * sum_i P_S(t0, i) * 1e-4``, currency units per basis point.
    """

    as_of: date
    node_values: FloatArray
    overnight: OvernightRate
    sofr_fixing: float
    sofr_fixing_cc: float
    swap_spread_long: float
    swap_spread_short: float
    swap_discount_factors: FloatArray
    dv01_per_bp: float


def continuous_rate(money_market_rate: float) -> float:
    """``365 ln(1 + r / 360)``: an ACT/360 simple overnight rate as a continuously
    compounded ACT/365 rate, decimals."""
    return CALENDAR_YEAR_DAYS * float(np.log1p(money_market_rate / MONEY_MARKET_DAYS))


def is_year_end_business_day(day: date, calendar: MarketCalendar = US_BOND_CALENDAR) -> bool:
    """Whether ``day`` is open and the next open day of ``calendar`` falls in a later year.

    Raises:
        AsOfError: If no open day follows within the search limit.
    """
    if not calendar.is_open(day):
        return False
    nxt = day + timedelta(days=1)
    for _ in range(_MAX_CALENDAR_SEARCH_DAYS):
        if nxt.year != day.year:
            return True
        if calendar.is_open(nxt):
            return False
        nxt += timedelta(days=1)
    raise AsOfError(f"no open day within {_MAX_CALENDAR_SEARCH_DAYS} days after {day}")


def overnight_fixing_dates(
    as_of: date,
    n_fixings: int = OVERNIGHT_FIXINGS,
    calendar: MarketCalendar = US_BOND_CALENDAR,
) -> tuple[date, ...]:
    """The ``n_fixings`` open days of ``calendar`` ending at ``as_of``, ascending, after
    excluding the last business day of any year.

    Raises:
        AsOfError: If ``n_fixings`` is not positive or the days cannot be found.
    """
    if n_fixings < 1:
        raise AsOfError(f"need a positive number of fixings, got {n_fixings}")
    days: list[date] = []
    day = as_of
    for _ in range(_MAX_CALENDAR_SEARCH_DAYS * n_fixings):
        if calendar.is_open(day) and not is_year_end_business_day(day, calendar):
            days.append(day)
            if len(days) == n_fixings:
                return tuple(sorted(days))
        day -= timedelta(days=1)
    raise AsOfError(f"fewer than {n_fixings} eligible business days before {as_of}")


def overnight_rate(
    sofr: pl.DataFrame,
    as_of: date,
    n_fixings: int = OVERNIGHT_FIXINGS,
    calendar: MarketCalendar = US_BOND_CALENDAR,
) -> OvernightRate:
    """Median SOFR fixing over the eligible business days ending at ``as_of``.

    Args:
        sofr: Frame ``date, rate`` with ACT/360 rates in decimals.
        as_of: Last date of the window.
        n_fixings: Number of fixings in the median.
        calendar: Business-day calendar of the fixings.

    Raises:
        AsOfError: If any of the business days has no single finite fixing.
    """
    dates = overnight_fixing_dates(as_of, n_fixings, calendar)
    rows = sofr.filter(pl.col("date").is_in(list(dates))).sort("date")
    found = rows.get_column("date").to_list()
    if found != list(dates):
        missing = sorted(set(dates) - set(found))
        raise AsOfError(f"SOFR fixings missing or duplicated; missing dates {missing}")
    fixings = tuple(float(v) for v in rows.get_column("rate").to_list())
    if not all(np.isfinite(fixings)):
        raise AsOfError("non-finite SOFR fixing in the overnight window")
    r_on = float(np.median(np.asarray(fixings)))
    return OvernightRate(fixing_dates=dates, fixings=fixings, r_on=r_on, r_cc=continuous_rate(r_on))


def interpolate_zero(
    node_values: FloatArray,
    maturity_years: float,
    maturities: tuple[float, ...] = NODE_MATURITIES_YEARS,
) -> float:
    """Zero rate at ``maturity_years``, linear between nodes and flat outside them."""
    return float(np.interp(maturity_years, np.asarray(maturities), node_values))


def sofr_spread(
    maturity_years: float,
    spread_long: float,
    spread_short: float,
) -> float:
    """Synthetic SOFR-minus-Treasury zero spread at ``maturity_years``, decimal."""
    if maturity_years >= SPREAD_LONG_FROM_YEARS:
        return spread_long
    if maturity_years <= SPREAD_SHORT_TO_YEARS:
        return spread_short
    weight = (maturity_years - SPREAD_SHORT_TO_YEARS) / (
        SPREAD_LONG_FROM_YEARS - SPREAD_SHORT_TO_YEARS
    )
    return spread_short + weight * (spread_long - spread_short)


def sofr_discount_factor(
    node_values: FloatArray,
    maturity_years: float,
    spread_long: float,
    spread_short: float,
) -> float:
    """``P_S(t0, m) = exp(-(z(m) + s(m)) m)``."""
    rate = interpolate_zero(node_values, maturity_years) + sofr_spread(
        maturity_years, spread_long, spread_short
    )
    return float(np.exp(-rate * maturity_years))


def swap_dv01_per_bp(
    node_values: FloatArray,
    spread_long: float = SWAP_SPREAD_LONG,
    spread_short: float = 0.0,
    notional: float = SWAP_NOTIONAL,
    payment_years: tuple[float, ...] = SWAP_PAYMENT_YEARS,
) -> tuple[float, FloatArray]:
    """First-order swap sensitivity ``N * sum_i P_S(t0, i) * 1e-4`` and the factors used.

    Returns:
        DV01 in currency units per basis point, and the discount factors.
    """
    factors = np.array(
        [sofr_discount_factor(node_values, m, spread_long, spread_short) for m in payment_years],
        dtype=np.float64,
    )
    return notional * float(np.sum(factors)) * BASIS_POINT, factors


def short_spread(node_values: FloatArray, r_cc: float) -> float:
    """``s_short = r_cc - z(0.25)``, decimal."""
    return r_cc - interpolate_zero(node_values, SPREAD_SHORT_TO_YEARS)


def as_of_state(
    levels: pl.DataFrame,
    sofr: pl.DataFrame,
    as_of: date = AS_OF,
    spread_long: float = SWAP_SPREAD_LONG,
    calendar: MarketCalendar = US_BOND_CALENDAR,
) -> AsOfState:
    """Read node values and the SOFR fixings at ``as_of`` and compute the swap DV01.

    Args:
        levels: Frame with ``date`` and the node level columns.
        sofr: Frame ``date, rate`` with the rate in decimals.
        as_of: Valuation date.
        spread_long: Synthetic spread for maturities of one year and more.
        calendar: Business-day calendar of the SOFR fixings.

    Raises:
        AsOfError: If the node levels or the fixing at ``as_of`` are not a single finite
            row, or the overnight window is incomplete.
    """
    row = levels.filter(pl.col("date") == as_of)
    if row.height != 1:
        raise AsOfError(f"node levels have {row.height} rows at {as_of}")
    fixing_row = sofr.filter(pl.col("date") == as_of)
    if fixing_row.height != 1:
        raise AsOfError(f"SOFR has {fixing_row.height} fixings at {as_of}")
    nodes = row.select(list(NODE_COLUMNS)).to_numpy().astype(np.float64).reshape(-1)
    fixing = float(fixing_row.get_column("rate").item())
    if not (np.all(np.isfinite(nodes)) and np.isfinite(fixing)):
        raise AsOfError("non-finite as-of value")
    overnight = overnight_rate(sofr, as_of, calendar=calendar)
    spread_short = short_spread(nodes, overnight.r_cc)
    dv01, factors = swap_dv01_per_bp(nodes, spread_long, spread_short)
    return AsOfState(
        as_of=as_of,
        node_values=nodes,
        overnight=overnight,
        sofr_fixing=fixing,
        sofr_fixing_cc=continuous_rate(fixing),
        swap_spread_long=spread_long,
        swap_spread_short=spread_short,
        swap_discount_factors=factors,
        dv01_per_bp=dv01,
    )
