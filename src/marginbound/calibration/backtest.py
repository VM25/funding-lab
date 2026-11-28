"""Unconditional coverage tests of model quantiles of a linear test series.

A test series is ``w'x`` with ``x`` the innovation vector, so its one-day standard
deviation under covariance ``Sigma`` is ``s = sqrt(w' Sigma w)``. Model quantiles:

* Gaussian, horizon ``h`` days: ``sqrt(h) s Phi^{-1}(p)``, exact;
* multivariate Student-t, one day: a linear combination of a multivariate t is a
  univariate t with the same ``nu`` and scale ``s sqrt((nu - 2) / nu)``, exact;
* Student-t, sum of ``h > 1`` independent days: Monte Carlo on a keyed counter-based
  stream, with the Monte Carlo standard error of each quantile by batch means.

A lower-tail quantile at level ``p`` is exceeded when the observation is below it, with
expected rate ``p``; an upper-tail quantile when the observation is above it, with
expected rate ``1 - p``.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np
from scipy import special, stats

from marginbound.calibration.factors import FloatArray
from marginbound.calibration.student_t import standardized_t_scale

COVERAGE_LEVELS: Final = (0.01, 0.025, 0.975, 0.99)
HORIZONS_DAYS: Final = (1, 5)
FAMILY_LEVEL: Final = 0.05
MC_SUMS: Final = 10_000_000
"""Simulated Student-t sums per horizon for multi-day quantiles."""
MC_CHUNK: Final = 500_000
MC_BATCHES: Final = 50


class BacktestError(ValueError):
    """Raised when a coverage test cannot be evaluated."""


class Distribution(StrEnum):
    """Candidate innovation distribution."""

    GAUSSIAN = "gaussian"
    STUDENT_T = "student_t"


class Tail(StrEnum):
    """Tail of a quantile level."""

    LOWER = "lower"
    UPPER = "upper"


def tail_of(level: float) -> Tail:
    """Lower tail for levels below one half, upper otherwise."""
    return Tail.LOWER if level < 0.5 else Tail.UPPER


def expected_rate(level: float) -> float:
    """Expected exceedance rate of the quantile at ``level``."""
    return level if tail_of(level) is Tail.LOWER else 1.0 - level


def stream_key(root_seed: int, stream: str) -> int:
    """128-bit Philox key from a root seed and a stream label."""
    if root_seed < 0 or root_seed >= 1 << 64:
        raise BacktestError(f"root seed must be a 64-bit unsigned integer, got {root_seed}")
    label = int.from_bytes(hashlib.sha256(stream.encode("utf-8")).digest()[:8], "big")
    return (root_seed << 64) | label


def keyed_generator(root_seed: int, stream: str) -> np.random.Generator:
    """Counter-based generator keyed by ``(root_seed, stream)``."""
    return np.random.Generator(np.random.Philox(key=stream_key(root_seed, stream)))


@dataclass(frozen=True, slots=True)
class KupiecResult:
    """Kupiec unconditional-coverage test.

    Attributes:
        n_obs: Observations.
        exceedances: Observed exceedances.
        expected_rate: Rate under the null.
        statistic: Likelihood-ratio statistic, chi-square(1) under the null.
        p_value: Asymptotic p-value.
        binomial_p_value: Exact two-sided binomial p-value.
    """

    n_obs: int
    exceedances: int
    expected_rate: float
    statistic: float
    p_value: float
    binomial_p_value: float


def kupiec(n_obs: int, exceedances: int, rate: float) -> KupiecResult:
    """Kupiec statistic ``-2 ln[(1-a)^(n-x) a^x] + 2 ln[(1-x/n)^(n-x) (x/n)^x]``.

    Raises:
        BacktestError: If the counts or the rate are out of range.
    """
    if n_obs < 1 or not 0 <= exceedances <= n_obs:
        raise BacktestError(f"invalid counts n={n_obs}, x={exceedances}")
    if not 0.0 < rate < 1.0:
        raise BacktestError(f"rate must lie in (0, 1), got {rate}")
    n, x = float(n_obs), float(exceedances)
    pi_hat = x / n
    null = special.xlogy(n - x, 1.0 - rate) + special.xlogy(x, rate)
    alt = special.xlogy(n - x, 1.0 - pi_hat) + special.xlogy(x, pi_hat)
    statistic = max(2.0 * float(alt - null), 0.0)
    return KupiecResult(
        n_obs=n_obs,
        exceedances=exceedances,
        expected_rate=rate,
        statistic=statistic,
        p_value=float(stats.chi2.sf(statistic, 1)),
        binomial_p_value=float(stats.binomtest(exceedances, n_obs, rate).pvalue),
    )


def holm(p_values: Sequence[float], level: float = FAMILY_LEVEL) -> tuple[list[bool], list[float]]:
    """Holm step-down procedure.

    The ordered p-values ``p_(1) <= ... <= p_(m)`` are rejected while
    ``p_(i) <= level / (m - i + 1)``; testing stops at the first non-rejection.

    Returns:
        Rejection flag and Holm-adjusted p-value of each hypothesis, in input order.
    """
    m = len(p_values)
    if m == 0:
        return [], []
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    reject = [False] * m
    adjusted = [1.0] * m
    running = 0.0
    stopped = False
    for rank, idx in enumerate(order):
        p = p_values[idx]
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[idx] = running
        if not stopped and p <= level / (m - rank):
            reject[idx] = True
        else:
            stopped = True
    return reject, adjusted


def gaussian_quantile(level: float, daily_sd: float, horizon: int) -> float:
    """Quantile of the ``horizon``-day sum of i.i.d. zero-mean Gaussian days."""
    return float(np.sqrt(horizon) * daily_sd * stats.norm.ppf(level))


def student_t_quantile(level: float, daily_sd: float, nu: float) -> float:
    """One-day quantile of a Student-t with ``nu`` and standard deviation ``daily_sd``."""
    return float(daily_sd * standardized_t_scale(nu) * stats.t.ppf(level, nu))


@dataclass(frozen=True, slots=True)
class SimulatedQuantiles:
    """Monte Carlo quantiles of a sum of i.i.d. unit-variance Student-t days.

    Attributes:
        nu: Degrees of freedom.
        horizon: Days summed.
        n_sums: Simulated sums.
        levels: Quantile levels.
        quantiles: Quantile of the unit-variance sum at each level.
        standard_errors: Batch-means Monte Carlo standard error of each quantile.
    """

    nu: float
    horizon: int
    n_sums: int
    levels: tuple[float, ...]
    quantiles: FloatArray
    standard_errors: FloatArray


def simulate_t_sum_quantiles(
    nu: float,
    horizon: int,
    levels: tuple[float, ...],
    root_seed: int,
    stream: str,
    n_sums: int = MC_SUMS,
    n_batches: int = MC_BATCHES,
    chunk: int = MC_CHUNK,
) -> SimulatedQuantiles:
    """Simulate sums of ``horizon`` i.i.d. unit-variance Student-t draws.

    Raises:
        BacktestError: If the sizes are inconsistent.
    """
    if horizon < 1 or n_sums < n_batches or n_sums % n_batches:
        raise BacktestError(f"invalid sizes horizon={horizon} n={n_sums} batches={n_batches}")
    rng = keyed_generator(root_seed, stream)
    scale = standardized_t_scale(nu)
    sums = np.empty(n_sums, dtype=np.float64)
    done = 0
    while done < n_sums:
        size = min(chunk, n_sums - done)
        draws = rng.standard_t(nu, size=(size, horizon))
        sums[done : done + size] = scale * draws.sum(axis=1)
        done += size
    probs = np.asarray(levels, dtype=np.float64)
    quantiles = np.quantile(sums, probs)
    batch_q = np.quantile(sums.reshape(n_batches, -1), probs, axis=1)
    se = np.std(batch_q, axis=1, ddof=1) / np.sqrt(n_batches)
    return SimulatedQuantiles(
        nu=nu,
        horizon=horizon,
        n_sums=n_sums,
        levels=levels,
        quantiles=quantiles.astype(np.float64),
        standard_errors=se.astype(np.float64),
    )


@dataclass(frozen=True, slots=True)
class CoverageTest:
    """One coverage test of a model quantile.

    Attributes:
        series: Test series name.
        horizon: Days per observation.
        level: Quantile level.
        tail: Tail of the level.
        model_quantile: Model quantile, currency units.
        mc_standard_error: Monte Carlo standard error of the quantile, or ``None`` if exact.
        result: Kupiec test.
    """

    series: str
    horizon: int
    level: float
    tail: Tail
    model_quantile: float
    mc_standard_error: float | None
    result: KupiecResult


def exceedance_count(values: FloatArray, quantile: float, level: float) -> int:
    """Number of observations beyond the quantile in the tail of ``level``."""
    if tail_of(level) is Tail.LOWER:
        return int(np.sum(values < quantile))
    return int(np.sum(values > quantile))


def coverage_test(
    series: str,
    values: FloatArray,
    horizon: int,
    level: float,
    model_quantile: float,
    mc_standard_error: float | None = None,
) -> CoverageTest:
    """Kupiec test of ``model_quantile`` on observations ``values``."""
    if values.ndim != 1 or values.shape[0] == 0:
        raise BacktestError("need a non-empty one-dimensional sample")
    if not np.all(np.isfinite(values)):
        raise BacktestError("non-finite observation")
    count = exceedance_count(values, model_quantile, level)
    return CoverageTest(
        series=series,
        horizon=horizon,
        level=level,
        tail=tail_of(level),
        model_quantile=model_quantile,
        mc_standard_error=mc_standard_error,
        result=kupiec(values.shape[0], count, expected_rate(level)),
    )
