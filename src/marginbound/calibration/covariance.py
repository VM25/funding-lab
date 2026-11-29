"""Simulation covariance, covariance regimes and sample extremes.

The simulated innovation vector is ``x = (dz_1, ..., dz_8, e)``: the daily changes of
the eight zero-rate nodes, decimals, and the equity log return. The simulation
covariance ``Omega`` of a regime is the sample covariance of ``x`` over the regime
window, so every node variance, cross-node covariance and portfolio variance of the
window is reproduced. Regime windows are contiguous runs of observations selected by
the variance of a selecting series.
"""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Final

import numpy as np

from marginbound.calibration.factors import FloatArray, project, sample_covariance

REGIME_WINDOW: Final = 250
"""Length of a regime window, observations."""
PD_RELATIVE_TOLERANCE: Final = 1e-12
"""Smallest eigenvalue must exceed this multiple of the largest."""


class CovarianceError(ValueError):
    """Raised when a covariance matrix is not usable as specified."""


class Regime(StrEnum):
    """Covariance regime."""

    FULL = "full"
    EQUITY_STRESSED = "equity_stressed"
    RATE_STRESSED = "rate_stressed"
    CALM = "calm"


class WindowRule(StrEnum):
    """How a regime window is chosen."""

    FULL_SAMPLE = "full_sample"
    LARGEST_VARIANCE = "largest_variance"
    SMALLEST_VARIANCE = "smallest_variance"


@dataclass(frozen=True, slots=True)
class RegimeWindow:
    """Observation window of one regime.

    Attributes:
        regime: Regime name.
        rule: Selection rule.
        selecting_series: Name of the series whose variance selects the window, or
            ``None`` for the full sample.
        start_index: Index of the first observation, inclusive.
        stop_index: Index after the last observation.
        start: Date of the first observation.
        end: Date of the last observation.
        series_variance: Sample variance of the selecting series in the window, or
            ``None`` for the full sample.
    """

    regime: Regime
    rule: WindowRule
    selecting_series: str | None
    start_index: int
    stop_index: int
    start: date
    end: date
    series_variance: float | None

    @property
    def n_obs(self) -> int:
        """Observations in the window."""
        return self.stop_index - self.start_index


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


def innovation_matrix(node_changes: FloatArray, equity_log_return: FloatArray | None) -> FloatArray:
    """Stack node changes and, when given, the equity log return per row.

    Raises:
        CovarianceError: If the inputs differ in length or are not two-dimensional.
    """
    if node_changes.ndim != 2:
        raise CovarianceError(f"node changes must be two-dimensional, got {node_changes.shape}")
    if equity_log_return is None:
        return node_changes.astype(np.float64)
    if node_changes.shape[0] != equity_log_return.shape[0]:
        raise CovarianceError("node and equity samples differ in length")
    stacked: FloatArray = np.column_stack([node_changes, equity_log_return]).astype(np.float64)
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


def full_window(dates: list[date]) -> RegimeWindow:
    """The full sample as a window.

    Raises:
        CovarianceError: If there are fewer than two dates.
    """
    if len(dates) < 2:
        raise CovarianceError("the full sample needs at least two observations")
    return RegimeWindow(
        regime=Regime.FULL,
        rule=WindowRule.FULL_SAMPLE,
        selecting_series=None,
        start_index=0,
        stop_index=len(dates),
        start=dates[0],
        end=dates[-1],
        series_variance=None,
    )


def select_window(
    regime: Regime,
    rule: WindowRule,
    series_name: str,
    selecting_series: FloatArray,
    dates: list[date],
    window: int = REGIME_WINDOW,
) -> RegimeWindow:
    """The contiguous ``window``-observation run of largest or smallest sample variance
    of ``selecting_series``. Ties are resolved to the earliest window.

    Raises:
        CovarianceError: If the inputs differ in length, the window does not fit, or the
            rule is not a variance rule.
    """
    n = selecting_series.shape[0]
    if len(dates) != n:
        raise CovarianceError("dates and series differ in length")
    variances = rolling_variance(selecting_series, window)
    if rule is WindowRule.LARGEST_VARIANCE:
        start = int(np.argmax(variances))
    elif rule is WindowRule.SMALLEST_VARIANCE:
        start = int(np.argmin(variances))
    else:
        raise CovarianceError(f"{rule.value} is not a variance rule")
    return RegimeWindow(
        regime=regime,
        rule=rule,
        selecting_series=series_name,
        start_index=start,
        stop_index=start + window,
        start=dates[start],
        end=dates[start + window - 1],
        series_variance=float(variances[start]),
    )


@dataclass(frozen=True, slots=True)
class SampleExtremes:
    """Largest and smallest one-day value of each innovation component.

    Attributes:
        largest: Largest one-day value per component, in the units of the component.
        smallest: Smallest one-day value per component.
    """

    largest: FloatArray
    smallest: FloatArray


def sample_extremes(x: FloatArray) -> SampleExtremes:
    """Column-wise largest and smallest values of ``x`` (rows are observations).

    Raises:
        CovarianceError: If ``x`` is empty or contains a non-finite value.
    """
    if x.ndim != 2 or x.shape[0] == 0:
        raise CovarianceError(f"need a non-empty two-dimensional sample, got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise CovarianceError("non-finite value in the sample")
    return SampleExtremes(largest=x.max(axis=0), smallest=x.min(axis=0))


def captured_share(node_changes: FloatArray, loadings: FloatArray) -> FloatArray:
    """Share of each node's sample variance reproduced by the factors with fixed loadings.

    The factors are the projections ``f = (L'L)^{-1} L' dz`` of ``node_changes``; the
    share is ``diag(L Sigma_f L') / diag(S)`` with ``Sigma_f`` and ``S`` the sample
    covariances of ``f`` and ``dz``. It may exceed one outside the sample on which
    ``L`` was estimated.

    Raises:
        CovarianceError: If the shapes are inconsistent or a node has zero variance.
    """
    n_nodes = loadings.shape[0]
    if node_changes.ndim != 2 or node_changes.shape[1] != n_nodes:
        raise CovarianceError(f"node changes {node_changes.shape} do not match {n_nodes} nodes")
    f = project(node_changes, loadings)
    factor_cov = sample_covariance(f)
    node_variance = np.var(node_changes, axis=0, ddof=1)
    if np.any(node_variance <= 0.0):
        raise CovarianceError("a node has zero variance in the window")
    share: FloatArray = np.einsum("ik,kl,il->i", loadings, factor_cov, loadings) / node_variance
    return share
