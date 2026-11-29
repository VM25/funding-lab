"""Linear test series of the reference book.

Daily series, in currency units:

* (i) margin outflow ``30 R_t - DV01 dz5_t``, with ``R_t`` the simple equity return over
  the observation, ``DV01`` the swap sensitivity per basis point and ``dz5_t`` the 5-year
  zero-rate change in basis points; positive values are cash paid by the fund;
* (i, rates only) swap margin outflow ``-DV01 dz5_t``, the rate leg of (i), used when no
  equity return series is available;
* (ii) repo-pool collateral value change ``-25 * 4.5 * dz5_t - 20 * 8.2 * dz10_t`` (market
  value times modified duration times the decimal change at the matching node).

The model counterpart of each series is the linear combination ``w'x`` of the innovation
vector ``x = (dz_1, ..., dz_8, e)``, or ``x = (dz_1, ..., dz_8)`` without equity. The
swap and repo legs are exactly linear in the node changes; the equity leg replaces the
simple return by the log return ``e``, which agrees to first order.
"""

from enum import StrEnum
from typing import Final

import numpy as np

from marginbound.calibration.factors import NODE_MATURITIES_YEARS, FloatArray

EQUITY_FORWARD_UNITS: Final = 30.0
"""Combined short equity-forward exposure, currency units per unit simple return."""
REPO_POOL: Final = ((5.0, 25.0, 4.5), (10.0, 20.0, 8.2))
"""Repo-pool lines: (node maturity in years, market value, modified duration)."""
BP_PER_DECIMAL: Final = 1e4


class BookSeries(StrEnum):
    """Test series of the reference book."""

    MARGIN_OUTFLOW = "margin_outflow"
    SWAP_MARGIN_OUTFLOW = "swap_margin_outflow"
    REPO_COLLATERAL = "repo_collateral"


class SeriesError(ValueError):
    """Raised when a test series cannot be formed from the inputs."""


def _node_index(maturity_years: float) -> int:
    return NODE_MATURITIES_YEARS.index(maturity_years)


def margin_outflow(
    equity_log_return: FloatArray, dz5: FloatArray, dv01_per_bp: float
) -> FloatArray:
    """Empirical margin outflow, currency units.

    Args:
        equity_log_return: Equity log return per observation.
        dz5: 5-year zero-rate change per observation, decimal.
        dv01_per_bp: Swap sensitivity, currency units per basis point.
    """
    out: FloatArray = EQUITY_FORWARD_UNITS * np.expm1(equity_log_return) - (
        dv01_per_bp * dz5 * BP_PER_DECIMAL
    )
    return out


def repo_collateral_change(node_changes: FloatArray) -> FloatArray:
    """Empirical repo-pool value change, currency units.

    Args:
        node_changes: Node changes, shape (observations, nodes), decimals.
    """
    total = np.zeros(node_changes.shape[0], dtype=np.float64)
    for maturity, market_value, duration in REPO_POOL:
        total -= market_value * duration * node_changes[:, _node_index(maturity)]
    return total


def swap_margin_outflow(dz5: FloatArray, dv01_per_bp: float) -> FloatArray:
    """Rate leg of the margin outflow, ``-DV01 dz5``, currency units."""
    out: FloatArray = -dv01_per_bp * dz5 * BP_PER_DECIMAL
    return out


def empirical_series(
    series: BookSeries,
    node_changes: FloatArray,
    equity_log_return: FloatArray | None,
    dv01_per_bp: float,
) -> FloatArray:
    """Empirical values of ``series``, currency units.

    Raises:
        SeriesError: If ``series`` needs the equity return and none is given.
    """
    dz5 = node_changes[:, _node_index(5.0)]
    if series is BookSeries.MARGIN_OUTFLOW:
        if equity_log_return is None:
            raise SeriesError("the margin outflow needs the equity return")
        return margin_outflow(equity_log_return, dz5, dv01_per_bp)
    if series is BookSeries.SWAP_MARGIN_OUTFLOW:
        return swap_margin_outflow(dz5, dv01_per_bp)
    return repo_collateral_change(node_changes)


def model_weights(
    series: BookSeries,
    n_nodes: int,
    dv01_per_bp: float,
    include_equity: bool = True,
) -> FloatArray:
    """Weights ``w`` such that the model series is ``w'x``.

    ``x = (dz_1, ..., dz_n, e)`` when ``include_equity`` and ``(dz_1, ..., dz_n)``
    otherwise, with node changes in decimals.

    Raises:
        SeriesError: If ``series`` needs the equity component and it is excluded, or
            ``n_nodes`` does not match the model nodes.
    """
    if n_nodes != len(NODE_MATURITIES_YEARS):
        raise SeriesError(f"expected {len(NODE_MATURITIES_YEARS)} nodes, got {n_nodes}")
    w = np.zeros(n_nodes + (1 if include_equity else 0), dtype=np.float64)
    if series in (BookSeries.MARGIN_OUTFLOW, BookSeries.SWAP_MARGIN_OUTFLOW):
        w[_node_index(5.0)] = -dv01_per_bp * BP_PER_DECIMAL
        if series is BookSeries.MARGIN_OUTFLOW:
            if not include_equity:
                raise SeriesError("the margin outflow needs the equity component")
            w[n_nodes] = EQUITY_FORWARD_UNITS
        return w
    for maturity, market_value, duration in REPO_POOL:
        w[_node_index(maturity)] -= market_value * duration
    return w


def block_sums(values: FloatArray, horizon: int) -> FloatArray:
    """Non-overlapping sums of ``horizon`` consecutive values from the first; the
    incomplete remainder is dropped."""
    if horizon < 1:
        raise ValueError(f"horizon must be positive, got {horizon}")
    n_blocks = values.shape[0] // horizon
    sums: FloatArray = values[: n_blocks * horizon].reshape(n_blocks, horizon).sum(axis=1)
    return sums
