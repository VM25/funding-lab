"""Diagnostics of the calibrated model that are reported but do not enter the selection.

* ratio of empirical to model standard deviation of non-overlapping multi-day sums;
* excess kurtosis of the test series at several horizons, empirical and model;
* share of simulated paths on which any zero-rate node becomes negative.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy import stats

from marginbound.calibration.backtest import Distribution, keyed_generator
from marginbound.calibration.factors import FloatArray
from marginbound.calibration.series import block_sums

NEGATIVE_NODE_PATHS: Final = 100_000
NEGATIVE_NODE_HORIZON_DAYS: Final = 30
KURTOSIS_HORIZONS_DAYS: Final = (1, 5, 30)
SD_RATIO_HORIZONS_DAYS: Final = (1, 5, 30)
UPPER_BOUND_CONFIDENCE: Final = 0.95


@dataclass(frozen=True, slots=True)
class SdRatio:
    """Empirical against model standard deviation of ``horizon``-day sums."""

    horizon: int
    n_blocks: int
    empirical_sd: float
    model_sd: float

    @property
    def ratio(self) -> float:
        """Empirical over model standard deviation."""
        return self.empirical_sd / self.model_sd


def sd_ratio(values: FloatArray, daily_sd: float, horizon: int) -> SdRatio:
    """Standard deviation (divisor n - 1) of non-overlapping sums against ``sqrt(h) s``."""
    sums = block_sums(values, horizon)
    if sums.shape[0] < 2:
        raise ValueError(f"fewer than two {horizon}-day blocks")
    return SdRatio(
        horizon=horizon,
        n_blocks=int(sums.shape[0]),
        empirical_sd=float(np.std(sums, ddof=1)),
        model_sd=float(np.sqrt(horizon) * daily_sd),
    )


def empirical_excess_kurtosis(values: FloatArray, horizon: int) -> tuple[int, float]:
    """Number of non-overlapping sums and their bias-corrected excess kurtosis."""
    sums = block_sums(values, horizon)
    if sums.shape[0] < 4:
        raise ValueError(f"fewer than four {horizon}-day blocks")
    return int(sums.shape[0]), float(stats.kurtosis(sums, fisher=True, bias=False))


def model_excess_kurtosis(distribution: Distribution, nu: float, horizon: int) -> float | None:
    """Excess kurtosis of an ``horizon``-day sum of i.i.d. model days.

    Zero under the Gaussian; ``6 / ((nu - 4) h)`` under the Student-t, and ``None`` when
    ``nu <= 4`` (infinite fourth moment).
    """
    if distribution is Distribution.GAUSSIAN:
        return 0.0
    if nu <= 4.0:
        return None
    return 6.0 / ((nu - 4.0) * horizon)


def clopper_pearson_upper(successes: int, trials: int, confidence: float) -> float:
    """One-sided Clopper-Pearson upper confidence bound of a proportion."""
    if successes >= trials:
        return 1.0
    return float(stats.beta.ppf(confidence, successes + 1, trials - successes))


@dataclass(frozen=True, slots=True)
class NegativeNodeShare:
    """Simulated paths with any negative node at any day.

    Attributes:
        n_paths: Simulated paths.
        horizon_days: Days per path.
        paths_negative: Paths on which some node is below zero on some day.
        upper_bound: One-sided 95% Clopper-Pearson upper bound of the share.
    """

    n_paths: int
    horizon_days: int
    paths_negative: int
    upper_bound: float

    @property
    def share(self) -> float:
        """Observed share of paths with a negative node."""
        return self.paths_negative / self.n_paths


def negative_node_share(
    node_values: FloatArray,
    loadings: FloatArray,
    sigma: FloatArray,
    distribution: Distribution,
    nu: float,
    root_seed: int,
    residual_variance: FloatArray | None = None,
    n_paths: int = NEGATIVE_NODE_PATHS,
    horizon_days: int = NEGATIVE_NODE_HORIZON_DAYS,
    chunk: int = 10_000,
) -> NegativeNodeShare:
    """Simulate node paths ``z_t = z_0 + sum_s (L f_s + eta_s)`` and count paths with a
    negative node.

    The innovations ``x = (f, e)`` are drawn with covariance ``sigma``; under the
    Student-t, ``x = sqrt((nu - 2) / W) C g`` with ``W ~ chi2(nu)``, ``g`` standard normal
    and ``C C' = sigma``. The node residuals ``eta`` are independent normals with variance
    ``residual_variance`` (decimal^2; omitted when ``None``). The normal, chi-square and
    residual draws come from separate keyed streams shared by every regime and
    distribution, so comparisons are paired.
    """
    if nu <= 2.0:
        raise ValueError(f"nu must exceed 2, got {nu}")
    chol = np.linalg.cholesky(sigma)
    n_nodes, n_factors = loadings.shape
    if residual_variance is not None and residual_variance.shape != (n_nodes,):
        raise ValueError(f"residual variance must have {n_nodes} entries")
    normal_rng = keyed_generator(root_seed, "diagnostics.negative_nodes.normal")
    chi2_rng = keyed_generator(root_seed, "diagnostics.negative_nodes.chi2")
    residual_rng = keyed_generator(root_seed, "diagnostics.negative_nodes.residual")
    negative = 0
    done = 0
    while done < n_paths:
        size = min(chunk, n_paths - done)
        g = normal_rng.standard_normal((size, horizon_days, sigma.shape[0]))
        w = chi2_rng.chisquare(nu, (size, horizon_days))
        x = g @ chol.T
        if distribution is Distribution.STUDENT_T:
            x = x * np.sqrt((nu - 2.0) / w)[:, :, None]
        dz = x[:, :, :n_factors] @ loadings.T
        if residual_variance is not None:
            eta = residual_rng.standard_normal((size, horizon_days, n_nodes))
            dz = dz + eta * np.sqrt(residual_variance)[None, None, :]
        levels = node_values[None, None, :] + np.cumsum(dz, axis=1)
        negative += int(np.sum(np.any(levels < 0.0, axis=(1, 2))))
        done += size
    return NegativeNodeShare(
        n_paths=n_paths,
        horizon_days=horizon_days,
        paths_negative=negative,
        upper_bound=clopper_pearson_upper(negative, n_paths, UPPER_BOUND_CONFIDENCE),
    )
