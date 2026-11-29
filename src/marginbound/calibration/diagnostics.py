"""Diagnostics of the calibrated model that are reported but do not enter the selection.

* ratio of empirical to model standard deviation of non-overlapping multi-day sums;
* excess kurtosis of the test series at several horizons, empirical and model;
* share of simulated 30-day paths on which any zero-rate node becomes negative, and on
  which a one-day equity innovation or reference-node change lies outside given bounds
  (the range of the regime's calibration window).
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy import stats

from marginbound.calibration.backtest import Distribution, keyed_generator
from marginbound.calibration.factors import FloatArray
from marginbound.calibration.mixing import TruncatedMixing, mixing_factor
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

    Zero under the Gaussian; ``6 / ((nu - 4) h)`` under the untruncated Student-t, and
    ``None`` when ``nu <= 4`` (infinite fourth moment). The truncated mixing has finite
    kurtosis for every ``nu``; see ``mixing_excess_kurtosis``.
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
class BeyondCounts:
    """Paths with a one-day move of one component outside given bounds.

    Attributes:
        largest: Upper bound, the largest one-day value of the component in the window.
        smallest: Lower bound, the smallest one-day value of the component in the window.
        above: Paths with a one-day value above ``largest``.
        below: Paths with a one-day value below ``smallest``.
        beyond: Paths with either.
    """

    largest: float
    smallest: float
    above: int
    below: int
    beyond: int


@dataclass(frozen=True, slots=True)
class PathSummary:
    """Counts over simulated paths of the innovations ``x = (dz, e)``.

    Node levels are ``z_t = z_0 + sum_{s <= t} dz_s``.

    Attributes:
        n_paths: Simulated paths.
        horizon_days: Days per path.
        paths_negative: Paths on which some node is below zero on some day.
        equity: Paths beyond the equity bounds, or ``None`` without bounds.
        node: Paths beyond the bounds of the reference node.
        paths_beyond_any: Paths with some day on which the equity innovation or the
            reference-node change lies outside its bounds.
    """

    n_paths: int
    horizon_days: int
    paths_negative: int
    equity: BeyondCounts | None
    node: BeyondCounts
    paths_beyond_any: int


def simulate_path_summary(
    node_values: FloatArray,
    omega: FloatArray,
    distribution: Distribution,
    mixing: TruncatedMixing,
    root_seed: int,
    reference_node: int,
    node_bounds: tuple[float, float],
    equity_bounds: tuple[float, float] | None,
    n_paths: int = NEGATIVE_NODE_PATHS,
    horizon_days: int = NEGATIVE_NODE_HORIZON_DAYS,
    chunk: int = 10_000,
) -> PathSummary:
    """Simulate ``n_paths`` paths of ``horizon_days`` daily innovations and count paths
    with a negative node and paths with a one-day move outside the bounds.

    The innovations are ``x = C g`` under the Gaussian and ``x = C g sqrt(nu / (W k))``
    under the Student-t, with ``C C' = omega``, ``g`` standard normal and ``W``
    chi-square(``nu``) truncated below at ``w_q``; both have covariance ``omega``. The
    last component of ``x`` is the equity log return. Bounds are ``(smallest,
    largest)`` one-day values. The normal and chi-square draws come from separate keyed
    streams shared by every regime and distribution, so comparisons are paired.

    Raises:
        ValueError: If the shapes or bounds are inconsistent.
    """
    dim = omega.shape[0]
    n_nodes = node_values.shape[0]
    if omega.shape != (dim, dim) or dim != n_nodes + 1:
        raise ValueError(f"omega {omega.shape} does not match {n_nodes} nodes and equity")
    if not 0 <= reference_node < n_nodes:
        raise ValueError(f"reference node {reference_node} out of range")
    bounds: list[tuple[int, tuple[float, float]]] = [(reference_node, node_bounds)]
    if equity_bounds is not None:
        bounds.append((n_nodes, equity_bounds))
    if any(lo > hi for _, (lo, hi) in bounds):
        raise ValueError("a smallest bound exceeds the largest")
    chol = np.linalg.cholesky(omega)
    normal_rng = keyed_generator(root_seed, "diagnostics.paths.normal")
    chi2_rng = keyed_generator(root_seed, "diagnostics.paths.chi2")
    negative = 0
    beyond_any = 0
    counts = np.zeros((len(bounds), 3), dtype=np.int64)
    done = 0
    while done < n_paths:
        size = min(chunk, n_paths - done)
        g = normal_rng.standard_normal((size, horizon_days, dim))
        scale = mixing_factor(chi2_rng, mixing, (size, horizon_days))
        x = g @ chol.T
        if distribution is Distribution.STUDENT_T:
            x = x * scale[:, :, None]
        levels = node_values[None, None, :] + np.cumsum(x[:, :, :n_nodes], axis=1)
        negative += int(np.sum(np.any(levels < 0.0, axis=(1, 2))))
        any_path = np.zeros(size, dtype=np.bool_)
        for j, (col, (lo, hi)) in enumerate(bounds):
            above = np.any(x[:, :, col] > hi, axis=1)
            below = np.any(x[:, :, col] < lo, axis=1)
            counts[j] += (int(np.sum(above)), int(np.sum(below)), int(np.sum(above | below)))
            any_path |= above | below
        beyond_any += int(np.sum(any_path))
        done += size
    beyond = [
        BeyondCounts(
            largest=hi,
            smallest=lo,
            above=int(counts[j, 0]),
            below=int(counts[j, 1]),
            beyond=int(counts[j, 2]),
        )
        for j, (_, (lo, hi)) in enumerate(bounds)
    ]
    return PathSummary(
        n_paths=n_paths,
        horizon_days=horizon_days,
        paths_negative=negative,
        equity=beyond[1] if equity_bounds is not None else None,
        node=beyond[0],
        paths_beyond_any=beyond_any,
    )
