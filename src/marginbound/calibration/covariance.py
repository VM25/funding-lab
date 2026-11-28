"""Innovation covariance and covariance regimes.

The innovation vector is ``x = (f1, f2, f3, e)``: the three factor values obtained by
projecting node changes on the full-sample loadings, and the equity log return. Regime
windows are contiguous runs of observations; the loadings are not re-estimated in a
window, so factors keep their full-sample meaning.
"""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Final

import numpy as np

from marginbound.calibration.factors import FloatArray, sample_covariance

REGIME_WINDOW: Final = 250
"""Length of a regime window, observations."""
PD_RELATIVE_TOLERANCE: Final = 1e-12
"""Smallest eigenvalue must exceed this multiple of the largest."""


class CovarianceError(ValueError):
    """Raised when a covariance matrix is not usable as specified."""


class Regime(StrEnum):
    """Covariance regime."""

    FULL = "full"
    STRESSED = "stressed"
    CALM = "calm"


@dataclass(frozen=True, slots=True)
class RegimeWindow:
    """Observation window of one regime.

    Attributes:
        regime: Regime name.
        start_index: Index of the first observation, inclusive.
        stop_index: Index after the last observation.
        start: Date of the first observation.
        end: Date of the last observation.
        series_variance: Sample variance of the selecting series in the window.
    """

    regime: Regime
    start_index: int
    stop_index: int
    start: date
    end: date
    series_variance: float


def smallest_eigenvalue(matrix: FloatArray) -> float:
    """Smallest eigenvalue of a symmetric matrix."""
    return float(np.linalg.eigvalsh(matrix)[0])


def check_positive_definite(
    matrix: FloatArray, relative_tolerance: float = PD_RELATIVE_TOLERANCE
) -> float:
    """Return the smallest eigenvalue after checking symmetry and positive-definiteness.

    The matrix is accepted if it is finite, symmetric to 1e-12 relative and its smallest
    eigenvalue exceeds ``relative_tolerance`` times its largest.

    Raises:
        CovarianceError: Otherwise.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise CovarianceError(f"not a square matrix: shape {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise CovarianceError("non-finite entry")
    scale = float(np.max(np.abs(matrix)))
    if scale == 0.0:
        raise CovarianceError("zero matrix")
    if float(np.max(np.abs(matrix - matrix.T))) > 1e-12 * scale:
        raise CovarianceError("matrix is not symmetric")
    eigenvalues = np.linalg.eigvalsh(matrix)
    smallest = float(eigenvalues[0])
    largest = float(eigenvalues[-1])
    if smallest <= relative_tolerance * largest:
        raise CovarianceError(
            f"not positive definite: smallest eigenvalue {smallest:.6e}, largest {largest:.6e}"
        )
    return smallest


def innovation_matrix(factors: FloatArray, equity_log_return: FloatArray) -> FloatArray:
    """Stack factors and equity log returns as ``x = (f1, f2, f3, e)`` per row."""
    if factors.shape[0] != equity_log_return.shape[0]:
        raise CovarianceError("factor and equity samples differ in length")
    stacked: FloatArray = np.column_stack([factors, equity_log_return]).astype(np.float64)
    return stacked


def innovation_covariance(x: FloatArray) -> tuple[FloatArray, float]:
    """Sample covariance of the innovations and its smallest eigenvalue.

    Raises:
        CovarianceError: If the covariance is not positive definite.
    """
    sigma = sample_covariance(x)
    sigma = 0.5 * (sigma + sigma.T)
    return sigma, check_positive_definite(sigma)


def rolling_variance(values: FloatArray, window: int) -> FloatArray:
    """Sample variance (divisor ``window - 1``) of every contiguous window of ``values``.

    Element ``i`` is the variance of ``values[i : i + window]``.
    """
    if window < 2 or values.shape[0] < window:
        raise CovarianceError(f"window {window} invalid for {values.shape[0]} observations")
    views = np.lib.stride_tricks.sliding_window_view(values, window)
    variances: FloatArray = np.var(views, axis=1, ddof=1)
    return variances


def regime_windows(
    selecting_series: FloatArray,
    dates: list[date],
    window: int = REGIME_WINDOW,
) -> tuple[RegimeWindow, RegimeWindow, RegimeWindow]:
    """Full sample and the windows of largest and smallest variance of the series.

    Ties are resolved to the earliest window.

    Returns:
        Full, stressed and calm windows.
    """
    n = selecting_series.shape[0]
    if len(dates) != n:
        raise CovarianceError("dates and series differ in length")
    variances = rolling_variance(selecting_series, window)
    hi = int(np.argmax(variances))
    lo = int(np.argmin(variances))
    full = RegimeWindow(
        regime=Regime.FULL,
        start_index=0,
        stop_index=n,
        start=dates[0],
        end=dates[-1],
        series_variance=float(np.var(selecting_series, ddof=1)),
    )

    def make(regime: Regime, start: int) -> RegimeWindow:
        return RegimeWindow(
            regime=regime,
            start_index=start,
            stop_index=start + window,
            start=dates[start],
            end=dates[start + window - 1],
            series_variance=float(variances[start]),
        )

    return full, make(Regime.STRESSED, hi), make(Regime.CALM, lo)
