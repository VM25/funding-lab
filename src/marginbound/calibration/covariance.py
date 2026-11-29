"""Innovation covariance, covariance regimes and node residual variances.

The innovation vector is ``x = (f1, f2, f3, e)``: the three factor values obtained by
projecting node changes on the full-sample loadings, ``f = (L'L)^{-1} L' dz``, and the
equity log return. Regime windows are contiguous runs of observations selected by the
variance of a selecting series; the loadings are not re-estimated in a window, so
factors keep their full-sample meaning. In every window the residual variance of a node
is its sample variance less the diagonal of ``L Sigma_f L'``, floored at zero, with
``Sigma_f`` the factor covariance of the window; node variances are therefore
reproduced in every regime unless the floor binds.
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
class NodeResiduals:
    """Decomposition of node variances in one window.

    Attributes:
        node_variance: Sample variance of each node's change, decimal^2.
        factor_variance: Diagonal of ``L Sigma_f L'``, decimal^2.
        residual_variance: ``max(node_variance - factor_variance, 0)``, decimal^2.
    """

    node_variance: FloatArray
    factor_variance: FloatArray
    residual_variance: FloatArray

    @property
    def captured_share(self) -> FloatArray:
        """Share of each node's variance captured by the factors, ``factor / node``."""
        share: FloatArray = self.factor_variance / self.node_variance
        return share

    @property
    def floored(self) -> tuple[bool, ...]:
        """Whether the zero floor binds at each node."""
        return tuple(bool(v) for v in self.factor_variance > self.node_variance)


def node_residuals(
    node_changes: FloatArray, loadings: FloatArray, factor_covariance: FloatArray
) -> NodeResiduals:
    """Node residual variances of one window.

    Args:
        node_changes: Node changes in the window, shape (observations, nodes), decimals.
        loadings: Full-sample ``L``, shape (nodes, factors).
        factor_covariance: ``Sigma_f`` of the window, shape (factors, factors).

    Raises:
        CovarianceError: If the shapes are inconsistent or a node has zero variance.
    """
    n_nodes, n_factors = loadings.shape
    if node_changes.ndim != 2 or node_changes.shape[1] != n_nodes:
        raise CovarianceError(f"node changes {node_changes.shape} do not match {n_nodes} nodes")
    if factor_covariance.shape != (n_factors, n_factors):
        raise CovarianceError(f"factor covariance must be {n_factors} x {n_factors}")
    node_variance = np.var(node_changes, axis=0, ddof=1)
    if np.any(node_variance <= 0.0):
        raise CovarianceError("a node has zero variance in the window")
    factor_variance = np.einsum("ik,kl,il->i", loadings, factor_covariance, loadings)
    return NodeResiduals(
        node_variance=node_variance,
        factor_variance=factor_variance,
        residual_variance=np.maximum(node_variance - factor_variance, 0.0),
    )
