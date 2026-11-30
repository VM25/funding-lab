"""Default probabilities of matched intensities and the quantities reported with them.

The intensity itself, ``lambda_k(t) = a_k(t) exp(beta_k Z_{t-1})``, is computed only by
``marginbound.counterparty.types.intensity_paths``. This module derives from it:

* the path-wise cumulative default probability ``PD_n(t) = 1 - exp(-Lambda_n(t))`` and the
  default weights ``w_t = S(t - 1) p(t)``;
* the time profile of the scale ``a(t) / lambda*`` and its approximation
  ``exp(-beta^2 (t - 1) / (2 H))``, the inverse of ``E[exp(beta Z_{t-1})]`` for a normal
  ``Z_{t-1}`` of variance ``(t - 1) / H``;
* the distribution of the default day given a default, its mean and total-variation
  distances between such distributions;
* the cross-path coefficient of variation of the horizon default probability and the ratio
  of the joint default probability of two dealers to the product of their marginals.
  Given the market path the dealers' defaults are independent, so the ratio is
  ``E[PD_A PD_B] / (E[PD_A] E[PD_B])``, which is ``1 + CV^2`` for equal dependence.

Sample moments are accumulated over batches of paths fixed by the caller and combined in
batch order, so a result depends only on the paths and the batch partition, never on the
worker or the order in which batches were computed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.counterparty.types import (
    DISTRESS_HORIZON_DAYS,
    HORIZON_DAYS,
    CounterpartyError,
    IntensityPaths,
    ScaleCurve,
)

FloatArray = npt.NDArray[np.float64]

MIN_JACKKNIFE_BATCHES: Final = 2


def cumulative_default_probability(paths: IntensityPaths) -> FloatArray:
    """``PD_n(t) = 1 - exp(-Lambda_n(t))``, shape (paths, horizon + 1); 0 at day 0."""
    probability: FloatArray = -np.expm1(-np.asarray(paths.cumulative))
    return probability


def scale_profile(curve: ScaleCurve) -> FloatArray:
    """``a(t) / lambda*`` for days 0 to the curve's horizon; 0 at day 0.

    Raises:
        CounterpartyError: If the target intensity is zero.
    """
    if curve.annual_intensity <= 0.0:
        raise CounterpartyError("the scale profile needs a positive target intensity")
    profile: FloatArray = np.asarray(curve.scale, dtype=np.float64) / curve.annual_intensity
    return profile


def scale_approximation(
    beta: float, horizon: int = HORIZON_DAYS, index_horizon: int = DISTRESS_HORIZON_DAYS
) -> FloatArray:
    """``exp(-beta^2 (t - 1) / (2 H))`` for days 1 to ``horizon``, shape (horizon + 1,);
    0 at day 0. With ``H = 30`` it is ``exp(-beta^2 (t - 1) / 60)``.

    Raises:
        CounterpartyError: If ``beta`` is not finite or a horizon is not positive.
    """
    if not math.isfinite(beta):
        raise CounterpartyError("beta is finite")
    if horizon < 1 or index_horizon < 1:
        raise CounterpartyError("horizons are positive")
    approximation = np.zeros(horizon + 1)
    days = np.arange(1, horizon + 1, dtype=np.float64)
    approximation[1:] = np.exp(-(beta**2) * (days - 1.0) / (2.0 * index_horizon))
    return approximation


def default_day_distribution(mean_weights: FloatArray) -> FloatArray:
    """Distribution of the default day given a default by the horizon,
    ``E[w_t] / sum_s E[w_s]``, from mean default weights of shape (horizon + 1,).

    Raises:
        CounterpartyError: If the weights are negative or sum to zero.
    """
    weights = np.asarray(mean_weights, dtype=np.float64)
    if weights.ndim != 1 or weights.size < 2 or np.any(weights < 0.0):
        raise CounterpartyError("mean default weights are a non-negative day-indexed vector")
    total = float(np.sum(weights[1:]))
    if total <= 0.0:
        raise CounterpartyError("no default probability: the default day is undefined")
    distribution = np.zeros(weights.size)
    distribution[1:] = weights[1:] / total
    return distribution


def target_default_day_distribution(target: FloatArray) -> FloatArray:
    """Distribution of the default day given a default under a target cumulative default
    probability ``F*`` of shape (horizon + 1,): ``(F*(t) - F*(t - 1)) / F*(horizon)``.

    Raises:
        CounterpartyError: If the target is not a non-decreasing positive curve.
    """
    curve = np.asarray(target, dtype=np.float64)
    if curve.ndim != 1 or curve.size < 2 or curve[0] != 0.0 or np.any(np.diff(curve) < 0.0):
        raise CounterpartyError("a target curve starts at 0 and never falls")
    if curve[-1] <= 0.0:
        raise CounterpartyError("no target default probability: the default day is undefined")
    distribution = np.zeros(curve.size)
    distribution[1:] = np.diff(curve) / curve[-1]
    return distribution


def mean_default_day(distribution: FloatArray) -> float:
    """``sum_t t pi_t`` of a day-indexed distribution."""
    values = np.asarray(distribution, dtype=np.float64)
    return float(np.sum(np.arange(values.size, dtype=np.float64) * values))


def total_variation(first: FloatArray, second: FloatArray) -> float:
    """``0.5 sum_t |p_t - q_t|`` of two distributions on the same days.

    Raises:
        CounterpartyError: If the shapes differ.
    """
    p = np.asarray(first, dtype=np.float64)
    q = np.asarray(second, dtype=np.float64)
    if p.shape != q.shape:
        raise CounterpartyError("distributions on different days")
    return 0.5 * float(np.sum(np.abs(p - q)))


def coefficient_of_variation(mean: float, variance: float) -> float:
    """``sqrt(variance) / mean``; 0 for a zero mean with zero variance.

    Raises:
        CounterpartyError: If the variance is negative or the mean is zero with a positive
            variance.
    """
    if variance < 0.0:
        raise CounterpartyError("a variance is non-negative")
    if mean == 0.0:
        if variance == 0.0:
            return 0.0
        raise CounterpartyError("a coefficient of variation needs a non-zero mean")
    return math.sqrt(variance) / abs(mean)


def joint_default_ratio(mean_first: float, mean_second: float, mean_product: float) -> float:
    """``E[PD_A PD_B] / (E[PD_A] E[PD_B])``.

    Raises:
        CounterpartyError: If a marginal is zero.
    """
    if mean_first <= 0.0 or mean_second <= 0.0:
        raise CounterpartyError("the joint default ratio needs positive marginals")
    return mean_product / (mean_first * mean_second)


# Batch accumulators -------------------------------------------------------------------------


def _check_values(values: FloatArray, width: int) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != width or array.shape[0] < 1:
        raise CounterpartyError(f"a batch has shape (paths, {width}) with at least one path")
    return array


def _columns(values: FloatArray) -> FloatArray:
    """The quantities of a batch as contiguous rows, so that each sum over paths is a
    pairwise summation."""
    columns: FloatArray = np.ascontiguousarray(values.T)
    return columns


class MomentAccumulator:
    """Means and sample variances of several quantities over batches of paths.

    Each batch keeps its count, sums and centred sums of squares; batches are combined in
    the order they were added: ``M2 = sum_b [M2_b + n_b (mean_b - mean)^2]``.
    """

    def __init__(self, width: int) -> None:
        if width < 1:
            raise CounterpartyError("an accumulator tracks at least one quantity")
        self.width = width
        self._counts: list[int] = []
        self._sums: list[FloatArray] = []
        self._squares: list[FloatArray] = []

    def extend(self, other: MomentAccumulator) -> None:
        """Append the batches of another accumulator after this one's.

        Raises:
            CounterpartyError: If the widths differ.
        """
        if other.width != self.width:
            raise CounterpartyError("accumulators of different widths")
        self._counts.extend(other._counts)
        self._sums.extend(other._sums)
        self._squares.extend(other._squares)

    def add(self, values: FloatArray) -> None:
        """Add a batch of shape (paths, width).

        Raises:
            CounterpartyError: If the shape is wrong.
        """
        columns = _columns(_check_values(values, self.width))
        sums = columns.sum(axis=1)
        mean = sums / columns.shape[1]
        self._counts.append(int(columns.shape[1]))
        self._sums.append(sums)
        self._squares.append(((columns - mean[:, None]) ** 2).sum(axis=1))

    @property
    def count(self) -> int:
        """Paths added."""
        return sum(self._counts)

    @property
    def batches(self) -> int:
        """Batches added."""
        return len(self._counts)

    def _require(self) -> None:
        if not self._counts:
            raise CounterpartyError("no batch has been added")

    def mean(self) -> FloatArray:
        """Mean over every path."""
        self._require()
        total = np.zeros(self.width)
        for sums in self._sums:
            total = total + sums
        mean: FloatArray = total / self.count
        return mean

    def variance(self) -> FloatArray:
        """Sample variance (divisor ``N - 1``) over every path; 0 for a single path."""
        self._require()
        mean = self.mean()
        squares = np.zeros(self.width)
        for count, sums, centred in zip(self._counts, self._sums, self._squares, strict=True):
            squares = squares + centred + count * (sums / count - mean) ** 2
        if self.count < 2:
            return np.zeros(self.width)
        variance: FloatArray = np.maximum(squares, 0.0) / (self.count - 1)
        return variance

    def standard_error(self) -> FloatArray:
        """Sample standard deviation over ``sqrt(N)``."""
        error: FloatArray = np.sqrt(self.variance() / self.count)
        return error


class ProductAccumulator:
    """Means and mean pairwise products of several quantities over batches of paths, for
    ratios estimated with delete-one-batch jackknife standard errors."""

    def __init__(self, width: int) -> None:
        if width < 1:
            raise CounterpartyError("an accumulator tracks at least one quantity")
        self.width = width
        self._counts: list[int] = []
        self._sums: list[FloatArray] = []
        self._products: list[FloatArray] = []

    def extend(self, other: ProductAccumulator) -> None:
        """Append the batches of another accumulator after this one's.

        Raises:
            CounterpartyError: If the widths differ.
        """
        if other.width != self.width:
            raise CounterpartyError("accumulators of different widths")
        self._counts.extend(other._counts)
        self._sums.extend(other._sums)
        self._products.extend(other._products)

    def add(self, values: FloatArray) -> None:
        """Add a batch of shape (paths, width).

        Raises:
            CounterpartyError: If the shape is wrong.
        """
        columns = _columns(_check_values(values, self.width))
        products = np.empty((self.width, self.width))
        for i in range(self.width):
            for j in range(i, self.width):
                products[i, j] = products[j, i] = float(np.sum(columns[i] * columns[j]))
        self._counts.append(int(columns.shape[1]))
        self._sums.append(columns.sum(axis=1))
        self._products.append(products)

    @property
    def count(self) -> int:
        """Paths added."""
        return sum(self._counts)

    @property
    def batches(self) -> int:
        """Batches added."""
        return len(self._counts)

    def _totals(self, leave_out: int | None = None) -> tuple[int, FloatArray, FloatArray]:
        count = 0
        sums = np.zeros(self.width)
        products = np.zeros((self.width, self.width))
        for index, (n, s, p) in enumerate(
            zip(self._counts, self._sums, self._products, strict=True)
        ):
            if index == leave_out:
                continue
            count += n
            sums = sums + s
            products = products + p
        return count, sums, products

    def means(self) -> tuple[FloatArray, FloatArray]:
        """Mean of each quantity and mean of each pairwise product.

        Raises:
            CounterpartyError: If nothing was added.
        """
        if not self._counts:
            raise CounterpartyError("no batch has been added")
        count, sums, products = self._totals()
        return sums / count, products / count

    def jackknife(
        self, statistic: Callable[[FloatArray, FloatArray], FloatArray]
    ) -> tuple[FloatArray, FloatArray]:
        """A statistic of (means, mean products) on every path and its delete-one-batch
        jackknife standard error.

        Raises:
            CounterpartyError: If fewer than two batches were added.
        """
        if self.batches < MIN_JACKKNIFE_BATCHES:
            raise CounterpartyError("a jackknife needs at least two batches")
        estimate = np.asarray(statistic(*self.means()), dtype=np.float64)
        replicates = []
        for index in range(self.batches):
            count, sums, products = self._totals(index)
            replicates.append(np.asarray(statistic(sums / count, products / count)))
        stacked = np.stack(replicates)
        b = self.batches
        centre = stacked.mean(axis=0)
        error: FloatArray = np.sqrt((b - 1) / b * np.sum((stacked - centre) ** 2, axis=0))
        return estimate, error


def joint_ratio_matrix(means: FloatArray, products: FloatArray) -> FloatArray:
    """``E[PD_i PD_j] / (E[PD_i] E[PD_j])`` for every pair of quantities; NaN where a
    marginal is zero."""
    m = np.asarray(means, dtype=np.float64)
    outer = np.outer(m, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio: FloatArray = np.where(outer > 0.0, np.asarray(products) / outer, np.nan)
    return ratio


def coefficient_of_variation_vector(means: FloatArray, products: FloatArray) -> FloatArray:
    """Coefficient of variation of each quantity from its mean and mean square
    (population moments); NaN where the mean is zero."""
    m = np.asarray(means, dtype=np.float64)
    variance = np.maximum(np.diag(np.asarray(products)) - m**2, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv: FloatArray = np.where(m > 0.0, np.sqrt(variance) / m, np.nan)
    return cv
