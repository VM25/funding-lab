"""State of the market at the as-of date and the swap sensitivity of the test series.

Curves: Treasury zero rates are continuously compounded decimals, linear in maturity
between nodes and flat outside them. The SOFR discount factor is
``P_S(t0, m) = exp(-(z(m) + s(m)) m)`` with a synthetic spread ``s(m)``: constant
``s_long`` for ``m >= 1``, equal to ``s_short`` for ``m <= 0.25`` and linear in between,
where ``s_short`` makes the 0.25-year SOFR zero rate equal to the overnight fixing.
"""

from dataclasses import dataclass
from datetime import date
from typing import Final

import numpy as np
import polars as pl

from marginbound.calibration.factors import NODE_MATURITIES_YEARS, FloatArray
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


class AsOfError(ValueError):
    """Raised when the as-of state cannot be read from the inputs."""


@dataclass(frozen=True, slots=True)
class AsOfState:
    """Market state at the as-of date.

    Attributes:
        as_of: Valuation date.
        node_values: Zero rate at each node of ``NODE_MATURITIES_YEARS``, decimals.
        sofr_fixing: Overnight SOFR fixing for the as-of date, decimal.
        swap_spread_long: Synthetic spread ``s`` for maturities of one year and more.
        swap_spread_short: Spread at maturities up to 0.25 years implied by the fixing.
        swap_discount_factors: ``P_S(t0, i)`` for ``i`` in ``SWAP_PAYMENT_YEARS``.
        dv01_per_bp: ``N * sum_i P_S(t0, i) * 1e-4``, currency units per basis point.
    """

    as_of: date
    node_values: FloatArray
    sofr_fixing: float
    swap_spread_long: float
    swap_spread_short: float
    swap_discount_factors: FloatArray
    dv01_per_bp: float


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


def as_of_state(
    changes: pl.DataFrame,
    sofr: pl.DataFrame,
    as_of: date = AS_OF,
    spread_long: float = SWAP_SPREAD_LONG,
) -> AsOfState:
    """Read node values and the SOFR fixing at ``as_of`` and compute the swap DV01.

    Args:
        changes: Model sample with ``date`` and the node level columns.
        sofr: Frame ``date, rate`` with the rate in decimals.
        as_of: Valuation date.
        spread_long: Synthetic spread for maturities of one year and more.

    Raises:
        AsOfError: If either input has no single row at ``as_of``.
    """
    row = changes.filter(pl.col("date") == as_of)
    if row.height != 1:
        raise AsOfError(f"model sample has {row.height} rows at {as_of}")
    fixing_row = sofr.filter(pl.col("date") == as_of)
    if fixing_row.height != 1:
        raise AsOfError(f"SOFR has {fixing_row.height} fixings at {as_of}")
    nodes = row.select(list(NODE_COLUMNS)).to_numpy().astype(np.float64).reshape(-1)
    fixing = float(fixing_row.get_column("rate").item())
    if not (np.all(np.isfinite(nodes)) and np.isfinite(fixing)):
        raise AsOfError("non-finite as-of value")
    spread_short = fixing - interpolate_zero(nodes, SPREAD_SHORT_TO_YEARS)
    dv01, factors = swap_dv01_per_bp(nodes, spread_long, spread_short)
    return AsOfState(
        as_of=as_of,
        node_values=nodes,
        sofr_fixing=fixing,
        swap_spread_long=spread_long,
        swap_spread_short=spread_short,
        swap_discount_factors=factors,
        dv01_per_bp=dv01,
    )
