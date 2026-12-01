"""Estimators of the counterparty analysis on plain arrays: expected credit loss,
default-weighted close-out exposure, the dependence measure, self-normalised estimates
conditional on a default, the paired effect of a default with its market-selection
component, and the joint default of two dealers.

Notation, for one netting set ``k`` and default days ``t = 1..H``:

* ``w_t = S_k(t - 1) p_k(t)``, the probability given the path of a default at the open of
  ``t`` (``IntensityPaths.default_weights``), aligned with ``XE_k(t)`` of
  ``CloseOutExposure``;
* ``E[.]`` is the mean over all paths of the exposure-only run, in which no path is
  truncated by a fund failure.

Estimators:

* expected credit loss, real-world measure, undiscounted:
  ``ECL_k = (1 - rho_R) sum_t E[w_t XE_k(t)]``;
* default-weighted close-out exposure: ``EE*_k(t) = E[w_t XE_k(t)] / E[w_t]``;
* dependence measure: ``W = sum_t E[w_t XE_k(t)] / sum_t E[w_t] E[XE_k(t)]``. At
  ``beta = 0`` the weight of a day is the same on every path and ``W = 1`` exactly: the
  weight is split as ``w = w_ref + d`` with ``w_ref`` the smallest weight of the day, so
  ``d`` is identically zero at independence and numerator and denominator are the same
  floating-point sum;
* conditional on a default, with weights ``F_n = 1 - exp(-Lambda_n(H))``: the
  self-normalised ratio ``sum_n F_n y_n / sum_n F_n``, with the effective sample size
  ``(sum F_n)^2 / sum F_n^2``;
* effect of a default, both arms on the same weights and paths:
  ``sum_n F_n (y_n^default - y_n^none) / sum_n F_n``; the market-selection component is
  the weighted less the unweighted no-default mean;
* joint default of two dealers, conditionally independent given the path:
  ``P(both) = E[F_A F_B]`` and the ratio ``E[F_A F_B] / (E[F_A] E[F_B])``.

Standard errors of ratio estimators are by batching: paths are sorted by global identifier
and split into contiguous batches of near-equal size, and the delete-one-batch jackknife
is applied to the batch sums. Expected credit loss is a mean of independent path totals
and carries their standard error. Every result is computed on paths in identifier order,
so it does not depend on the order or chunking in which paths were produced.

A result computed from close-out exposure with a non-zero default-contingent move carries
that move and its synthetic-assumption label.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy import stats

from marginbound.counterparty.closeout import check_recovery_rate
from marginbound.counterparty.jump import assumption_label
from marginbound.counterparty.sampling import ConditionalDefaults, DefaultDraws
from marginbound.counterparty.types import (
    CONVERGENCE_LEVEL,
    CONVERGENCE_MIN_EVENTS,
    RECOVERY_RATE,
    CloseOutExposure,
    CounterpartyError,
    ExposureBasis,
    FloatArray,
    IntArray,
    IntensityPaths,
)
from marginbound.simulation.records import PathRecord, PathStatus

BATCH_COUNT: Final = 100
"""Batches of the batched standard errors."""
INTERVAL_LEVEL: Final = 0.95
"""Two-sided level of reported intervals."""
COMPUTATIONAL_SHARE_LIMIT: Final = 0.001
"""Largest share of paths with a non-financial status for a cell to be reported as a
finding."""
SMALL_UNMET_AMOUNT: Final = 1e-6
"""Unmet amount below which a liquidity failure is also counted separately, USD millions:
such a failure comes from a sale sized at the last close for the exact amount due and
executed at a lower close."""
AGGREGATE: Final = "aggregate"
"""Label of a measure pooled over every netting set, summed path by path."""

type Statistic = Callable[[FloatArray], FloatArray]
"""Statistic of total sums: maps sums of shape (cases, components...) to (cases,)."""


# Path order and batching --------------------------------------------------------------------


def _order(path_ids: IntArray) -> IntArray:
    ids = np.asarray(path_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or ids.shape[0] == 0:
        raise CounterpartyError("path identifiers are a non-empty one-dimensional integer array")
    order: IntArray = np.argsort(ids, kind="stable").astype(np.int64)
    if np.any(np.diff(ids[order]) == 0):
        raise CounterpartyError("path identifiers are distinct")
    return order


def _check_batches(batches: int, rows: int) -> int:
    if isinstance(batches, bool) or not isinstance(batches, int):
        raise CounterpartyError(f"the batch count is an integer, got {batches!r}")
    if not 2 <= batches <= rows:
        raise CounterpartyError(f"the batch count is in 2..paths ({rows}), got {batches}")
    return batches


def batch_sums(values: FloatArray, batches: int) -> FloatArray:
    """Sums over contiguous batches of near-equal size of rows already in identifier
    order, shape (batches, ...)."""
    array = np.asarray(values, dtype=np.float64)
    count = _check_batches(batches, int(array.shape[0]))
    sizes = np.full(count, array.shape[0] // count, dtype=np.int64)
    sizes[: array.shape[0] % count] += 1
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    sums: FloatArray = np.add.reduceat(array, starts, axis=0)
    return sums


def batch_bounds(rows: int, batches: int) -> IntArray:
    """First row of each batch of ``batch_sums`` and the row count, shape (batches + 1,)."""
    count = _check_batches(batches, rows)
    sizes = np.full(count, rows // count, dtype=np.int64)
    sizes[: rows % count] += 1
    bounds: IntArray = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    return bounds


class BatchedSums:
    """Batch sums of per-path values added in consecutive blocks of rows in identifier
    order; once every row is added they are those of ``batch_sums`` on all the rows.

    Args:
        rows: Rows to be added in all.
        batches: Batches.
        shape: Shape of the value of one row.

    Raises:
        CounterpartyError: If the batch count is outside 2..rows.
    """

    def __init__(self, rows: int, batches: int, shape: tuple[int, ...]) -> None:
        self.bounds = batch_bounds(rows, batches)
        self.rows = rows
        self.sums: FloatArray = np.zeros((int(self.bounds.shape[0]) - 1, *shape))
        self.added = 0

    def segments(self, count: int) -> tuple[slice, IntArray, IntArray]:
        """Where the next ``count`` rows fall: the batches they touch, the first row of
        each piece within the block, and the rows of each piece; marks them added.

        Raises:
            CounterpartyError: If the count is not positive or exceeds the rows left.
        """
        start, end = self.added, self.added + count
        if count < 1 or end > self.rows:
            raise CounterpartyError(f"rows {start}..{end - 1} exceed the {self.rows} declared")
        first = int(np.searchsorted(self.bounds, start, side="right")) - 1
        last = int(np.searchsorted(self.bounds, end - 1, side="right")) - 1
        starts = np.concatenate(([0], self.bounds[first + 1 : last + 1] - start)).astype(np.int64)
        lengths = np.diff(np.concatenate((starts, [count]))).astype(np.int64)
        self.added = end
        return slice(first, last + 1), starts, lengths

    def add(self, values: FloatArray) -> None:
        """Add the next block of rows, shape (block rows, *shape).

        Raises:
            CounterpartyError: If the block is empty, of another shape or beyond the rows.
        """
        array = np.asarray(values, dtype=np.float64)
        if array.ndim < 1 or array.shape[1:] != self.sums.shape[1:] or array.shape[0] < 1:
            raise CounterpartyError(f"a block of rows of shape {self.sums.shape[1:]}")
        where, starts, _ = self.segments(int(array.shape[0]))
        self.sums[where] += np.add.reduceat(array, starts, axis=0)

    @property
    def complete(self) -> bool:
        """True once every declared row is added."""
        return self.added == self.rows


def jackknife(sums: FloatArray, statistic: Statistic) -> tuple[float, float]:
    """Estimate on the total sums and its delete-one-batch jackknife standard error.

    Args:
        sums: Batch sums of the components, shape (batches, components...).
        statistic: Statistic of total sums, vectorised over a leading axis of cases.

    Returns:
        The estimate and its standard error; the error is NaN when a leave-one-out
        estimate is not finite.
    """
    total = sums.sum(axis=0)
    estimate = float(statistic(total[None, ...])[0])
    leave_one_out = statistic(total[None, ...] - sums)
    count = int(sums.shape[0])
    if not np.all(np.isfinite(leave_one_out)):
        return estimate, math.nan
    centred = leave_one_out - leave_one_out.mean()
    return estimate, math.sqrt((count - 1) / count * float(np.sum(centred * centred)))


def _z(level: float) -> float:
    if not 0.0 < level < 1.0:
        raise CounterpartyError("an interval level is in (0, 1)")
    return float(stats.norm.ppf(0.5 + level / 2.0))


def normal_interval(
    estimate: float, standard_error: float, level: float = INTERVAL_LEVEL
) -> tuple[float, float]:
    """Two-sided normal interval ``estimate +- z se``."""
    half = _z(level) * standard_error
    return estimate - half, estimate + half


# Alignment of intensity and exposure --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Aligned:
    weights: FloatArray
    exposure: FloatArray
    posted: FloatArray
    replacement: FloatArray
    rows: int


def _aligned(
    intensity: IntensityPaths, exposure: CloseOutExposure, basis: ExposureBasis
) -> _Aligned:
    if intensity.dealer != exposure.dealer:
        raise CounterpartyError(
            f"the intensity of {intensity.dealer} and the exposure of {exposure.dealer} differ"
        )
    if not isinstance(basis, ExposureBasis):
        raise CounterpartyError(f"unknown exposure basis {basis!r}")
    if intensity.horizon != exposure.horizon:
        raise CounterpartyError("the intensity and the exposure have different horizons")
    ids_w = np.asarray(intensity.path_ids)
    ids_x = np.asarray(exposure.path_ids)
    order_w = _order(ids_w)
    order_x = _order(ids_x)
    if not np.array_equal(ids_w[order_w], ids_x[order_x]):
        raise CounterpartyError("the intensity and the exposure are on different paths")
    weights = intensity.default_weights()[order_w]
    values = np.asarray(exposure.exposure(basis), dtype=np.float64)[order_x]
    for name, array in (("default weights", weights), ("exposure", values)):
        if not np.all(np.isfinite(array)):
            raise CounterpartyError(f"{name} must be finite")
    return _Aligned(
        weights=weights,
        exposure=values,
        posted=np.asarray(exposure.posted_part, dtype=np.float64)[order_x],
        replacement=np.asarray(exposure.replacement_part, dtype=np.float64)[order_x],
        rows=int(ids_w.shape[0]),
    )


# Expected credit loss -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CreditLoss:
    """Expected credit loss of one netting set, real-world measure, undiscounted, USD
    millions. It is not a credit valuation adjustment.

    Attributes:
        dealer: Dealer of the netting set.
        basis: Exposure basis.
        annual_intensity: Target ``lambda*`` of the intensity.
        beta: Dependence parameter.
        recovery_rate: ``rho_R``.
        margin_period: Close-out period ``M``.
        move: Default-contingent move ``J`` of the exposure.
        n_paths: Paths averaged over.
        expected_loss: ``(1 - rho_R) sum_t E[w_t XE(t)]``.
        standard_error: Standard error of the mean of path totals.
        by_day: ``(1 - rho_R) E[w_t XE(t)]`` for days 0 to the horizon (0 at day 0).
        replacement_cost_loss: Part from the replacement-cost exposure (collateralised
            basis only).
        posted_collateral_loss: Part from the posted-collateral exposure (collateralised
            basis only).
    """

    dealer: str
    basis: ExposureBasis
    annual_intensity: float
    beta: float
    recovery_rate: float
    margin_period: int
    move: float
    n_paths: int
    expected_loss: float
    standard_error: float
    by_day: FloatArray
    replacement_cost_loss: float | None
    posted_collateral_loss: float | None

    @property
    def relative_standard_error(self) -> float:
        """Standard error over the estimate; NaN at zero loss."""
        if self.expected_loss == 0.0:
            return math.nan
        return self.standard_error / abs(self.expected_loss)

    @property
    def assumption(self) -> str | None:
        """Synthetic-assumption label of a non-zero default-contingent move."""
        return assumption_label(self.move)

    def interval(self, level: float = INTERVAL_LEVEL) -> tuple[float, float]:
        """Two-sided normal interval."""
        return normal_interval(self.expected_loss, self.standard_error, level)


def expected_credit_loss(
    intensity: IntensityPaths,
    exposure: CloseOutExposure,
    recovery_rate: float = RECOVERY_RATE,
    basis: ExposureBasis = ExposureBasis.COLLATERALISED,
) -> CreditLoss:
    """Expected credit loss ``(1 - rho_R) sum_t E[S(t - 1) p(t) XE(t)]`` over all paths.

    Raises:
        CounterpartyError: If the intensity and the exposure are not of the same netting
            set and paths, or the recovery rate is outside [0, 1].
    """
    rho = check_recovery_rate(recovery_rate)
    data = _aligned(intensity, exposure, basis)
    loss_share = 1.0 - rho
    weighted = data.weights * data.exposure
    by_day = loss_share * weighted.mean(axis=0)
    by_day[0] = 0.0
    totals = loss_share * weighted[:, 1:].sum(axis=1)
    error = float(np.std(totals, ddof=1)) / math.sqrt(data.rows) if data.rows > 1 else math.nan
    collateralised = basis is ExposureBasis.COLLATERALISED
    return CreditLoss(
        dealer=intensity.dealer,
        basis=basis,
        annual_intensity=intensity.annual_intensity,
        beta=intensity.beta,
        recovery_rate=rho,
        margin_period=exposure.margin_period,
        move=exposure.jump,
        n_paths=data.rows,
        expected_loss=float(by_day[1:].sum()),
        standard_error=error,
        by_day=by_day,
        replacement_cost_loss=(
            loss_share * float((data.weights * data.replacement).mean(axis=0)[1:].sum())
            if collateralised
            else None
        ),
        posted_collateral_loss=(
            loss_share * float((data.weights * data.posted).mean(axis=0)[1:].sum())
            if collateralised
            else None
        ),
    )


# Default-weighted close-out exposure --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WeightedExposure:
    """Default-weighted close-out exposure profile of one netting set, USD millions.

    Attributes:
        dealer: Dealer of the netting set.
        basis: Exposure basis.
        annual_intensity: Target ``lambda*``.
        beta: Dependence parameter.
        margin_period: Close-out period ``M``.
        move: Default-contingent move ``J`` of the exposure.
        n_paths: Paths.
        batches: Batches of the standard errors.
        profile: ``EE*(t) = E[w_t XE(t)] / E[w_t]``, days 0 to the horizon (0 at day 0;
            NaN on a day with zero default probability).
        standard_error: Batched standard error of each day, same shape.
        default_probability: ``E[w_t]``, the unconditional probability of a default at the
            open of ``t``.
        independent_profile: ``E[XE(t)]``, the profile at independence.
    """

    dealer: str
    basis: ExposureBasis
    annual_intensity: float
    beta: float
    margin_period: int
    move: float
    n_paths: int
    batches: int
    profile: FloatArray
    standard_error: FloatArray
    default_probability: FloatArray
    independent_profile: FloatArray

    @property
    def assumption(self) -> str | None:
        """Synthetic-assumption label of a non-zero default-contingent move."""
        return assumption_label(self.move)


def default_weighted_exposure(
    intensity: IntensityPaths,
    exposure: CloseOutExposure,
    basis: ExposureBasis = ExposureBasis.COLLATERALISED,
    batches: int = BATCH_COUNT,
) -> WeightedExposure:
    """Default-weighted close-out exposure ``EE*(t) = E[w_t XE(t)] / E[w_t]`` with batched
    standard errors.

    Raises:
        CounterpartyError: If the inputs are not of the same netting set and paths, or the
            batch count is outside 2..paths.
    """
    data = _aligned(intensity, exposure, basis)
    count = _check_batches(batches, data.rows)
    horizon = int(data.weights.shape[1]) - 1
    profile = np.zeros(horizon + 1)
    errors = np.zeros(horizon + 1)
    sums = batch_sums(
        np.stack((data.weights * data.exposure, data.weights), axis=1)[:, :, 1:], count
    )

    def ratio(totals: FloatArray) -> FloatArray:
        with np.errstate(invalid="ignore", divide="ignore"):
            result: FloatArray = np.where(totals[:, 1] > 0.0, totals[:, 0] / totals[:, 1], math.nan)
        return result

    for day in range(1, horizon + 1):
        estimate, error = jackknife(sums[:, :, day - 1], ratio)
        profile[day] = estimate
        errors[day] = error
    probability = data.weights.mean(axis=0)
    probability[0] = 0.0
    independent = data.exposure.mean(axis=0)
    independent[0] = 0.0
    return WeightedExposure(
        dealer=intensity.dealer,
        basis=basis,
        annual_intensity=intensity.annual_intensity,
        beta=intensity.beta,
        margin_period=exposure.margin_period,
        move=exposure.jump,
        n_paths=data.rows,
        batches=count,
        profile=profile,
        standard_error=errors,
        default_probability=probability,
        independent_profile=independent,
    )


# Dependence measure -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DependenceMeasure:
    """Dependence between default timing and close-out exposure of one netting set.

    Attributes:
        dealer: Dealer of the netting set.
        basis: Exposure basis.
        annual_intensity: Target ``lambda*``.
        beta: Dependence parameter.
        margin_period: Close-out period ``M``.
        move: Default-contingent move ``J`` of the exposure.
        n_paths: Paths.
        batches: Batches of the standard error.
        value: ``W = sum_t E[w_t XE(t)] / sum_t E[w_t] E[XE(t)]``; NaN when the
            denominator is zero (no exposure or no default probability).
        standard_error: Delete-one-batch jackknife standard error.
        numerator: ``sum_t E[w_t XE(t)]``.
        denominator: ``sum_t E[w_t] E[XE(t)]``.
        daily_ratio: ``r_t = E[w_t XE(t)] / (E[w_t] E[XE(t)])``, days 0 to the horizon
            (0 at day 0; NaN where the day's denominator is zero).
        daily_weight: ``c_t = E[w_t] E[XE(t)]``, same shape; ``W = sum c_t r_t / sum c_t``.
    """

    dealer: str
    basis: ExposureBasis
    annual_intensity: float
    beta: float
    margin_period: int
    move: float
    n_paths: int
    batches: int
    value: float
    standard_error: float
    numerator: float
    denominator: float
    daily_ratio: FloatArray
    daily_weight: FloatArray

    @property
    def assumption(self) -> str | None:
        """Synthetic-assumption label of a non-zero default-contingent move."""
        return assumption_label(self.move)

    def interval(self, level: float = INTERVAL_LEVEL) -> tuple[float, float]:
        """Two-sided normal interval from the batched standard error."""
        return normal_interval(self.value, self.standard_error, level)


def _dependence_terms(totals: FloatArray, reference: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Numerator and denominator by case and day from total sums of
    ``(d XE, d, XE, 1)`` with ``w = reference + d``."""
    rows = totals[:, 3, :]
    mean_dx = totals[:, 0, :] / rows
    mean_d = totals[:, 1, :] / rows
    mean_x = totals[:, 2, :] / rows
    numerator = reference[None, :] * mean_x + mean_dx
    denominator = (reference[None, :] + mean_d) * mean_x
    return numerator, denominator


def dependence_measure(
    intensity: IntensityPaths,
    exposure: CloseOutExposure,
    basis: ExposureBasis = ExposureBasis.COLLATERALISED,
    batches: int = BATCH_COUNT,
) -> DependenceMeasure:
    """Dependence measure ``W`` with its batched standard error; identically one at
    ``beta = 0``.

    Raises:
        CounterpartyError: If the inputs are not of the same netting set and paths, or the
            batch count is outside 2..paths.
    """
    data = _aligned(intensity, exposure, basis)
    count = _check_batches(batches, data.rows)
    weights = data.weights[:, 1:]
    values = data.exposure[:, 1:]
    reference = weights.min(axis=0)
    excess = weights - reference[None, :]
    components = np.stack((excess * values, excess, values, np.ones(values.shape)), axis=1)
    sums = batch_sums(components, count)

    def measure(totals: FloatArray) -> FloatArray:
        numerator, denominator = _dependence_terms(totals, reference)
        top = numerator.sum(axis=1)
        bottom = denominator.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            result: FloatArray = np.where(bottom > 0.0, top / bottom, math.nan)
        return result

    value, error = jackknife(sums, measure)
    numerator, denominator = _dependence_terms(sums.sum(axis=0)[None, ...], reference)
    horizon = int(values.shape[1])
    daily_ratio = np.zeros(horizon + 1)
    daily_weight = np.zeros(horizon + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        daily_ratio[1:] = np.where(denominator[0] > 0.0, numerator[0] / denominator[0], math.nan)
    daily_weight[1:] = denominator[0]
    return DependenceMeasure(
        dealer=intensity.dealer,
        basis=basis,
        annual_intensity=intensity.annual_intensity,
        beta=intensity.beta,
        margin_period=exposure.margin_period,
        move=exposure.jump,
        n_paths=data.rows,
        batches=count,
        value=value,
        standard_error=error,
        numerator=float(numerator[0].sum()),
        denominator=float(denominator[0].sum()),
        daily_ratio=daily_ratio,
        daily_weight=daily_weight,
    )


@dataclass(slots=True)
class _Stream:
    sums: BatchedSums
    reference: FloatArray
    annual_intensity: float
    beta: float
    margin_period: int
    move: float
    last_id: int


class DependenceAccumulator:
    """The dependence measure of one or more netting sets on paths added block by block, in
    identifier order, for one exposure basis; and the measure pooled over the netting sets,
    ``sum_k sum_t E[w_kt XE_k(t)] / sum_k sum_t E[w_kt] E[XE_k(t)]``.

    The weight of a day is split as ``w = w_ref + d`` with ``w_ref`` the weight of the first
    path added, so that at ``beta = 0``, where every path has the same weight, ``d`` is
    identically zero and the measure is exactly one. Once every path is added the result
    equals ``dependence_measure`` on all of them to rounding.

    Args:
        dealers: Netting sets.
        rows: Paths to be added for each netting set.
        basis: Exposure basis.
        batches: Batches of the standard errors.
        horizon: Last default day.

    Raises:
        CounterpartyError: If no dealer is given or the batch count is invalid.
    """

    def __init__(
        self,
        dealers: Sequence[str],
        rows: int,
        basis: ExposureBasis,
        *,
        batches: int = BATCH_COUNT,
        horizon: int = 30,
    ) -> None:
        if not dealers or len(set(dealers)) != len(dealers):
            raise CounterpartyError("one or more distinct netting sets")
        if not isinstance(basis, ExposureBasis):
            raise CounterpartyError(f"unknown exposure basis {basis!r}")
        batch_bounds(rows, batches)
        self.dealers = tuple(dealers)
        self.rows = rows
        self.basis = basis
        self.batches = batches
        self.horizon = horizon
        self._streams: dict[str, _Stream] = {}

    def add(self, intensity: IntensityPaths, exposure: CloseOutExposure) -> None:
        """Add a block of paths of one netting set, after the blocks already added.

        Raises:
            CounterpartyError: If the inputs disagree, the dealer is not one of the
                accumulator's, the block repeats or precedes paths added, or its intensity
                or close-out terms differ from those of earlier blocks.
        """
        data = _aligned(intensity, exposure, self.basis)
        self.add_aligned(
            intensity.dealer,
            np.sort(np.asarray(intensity.path_ids)),
            data.weights,
            data.exposure,
            annual_intensity=intensity.annual_intensity,
            beta=intensity.beta,
            margin_period=exposure.margin_period,
            move=exposure.jump,
        )

    def add_aligned(
        self,
        dealer: str,
        path_ids: IntArray,
        weights: FloatArray,
        exposure: FloatArray,
        *,
        annual_intensity: float,
        beta: float,
        margin_period: int,
        move: float,
    ) -> None:
        """Add a block of one netting set from arrays already in identifier order: the
        default weights ``w_t`` and the close-out exposure on the accumulator's basis, each
        of shape (paths, horizon + 1) with day 0 first, as ``IntensityPaths.default_weights``
        and ``CloseOutExposure.exposure`` give them.

        Raises:
            CounterpartyError: As ``add``, or if the arrays are not finite, of other shapes,
                or the identifiers are not increasing.
        """
        if dealer not in self.dealers:
            raise CounterpartyError(f"{dealer!r} is not accumulated here")
        ids = np.asarray(path_ids)
        rows = int(ids.shape[0]) if ids.ndim == 1 else 0
        shape = (rows, self.horizon + 1)
        if rows < 1 or np.shape(weights) != shape or np.shape(exposure) != shape:
            raise CounterpartyError(f"weights and exposure of shape (paths, {self.horizon + 1})")
        if np.any(np.diff(ids) <= 0):
            raise CounterpartyError("path identifiers are increasing within a block")
        if not (np.all(np.isfinite(weights)) and np.all(np.isfinite(exposure))):
            raise CounterpartyError("default weights and exposure must be finite")
        weights = np.asarray(weights, dtype=np.float64)[:, 1:]
        values = np.asarray(exposure, dtype=np.float64)[:, 1:]
        stream = self._streams.get(dealer)
        terms = (annual_intensity, beta, margin_period, move)
        if stream is None:
            stream = _Stream(
                BatchedSums(self.rows, self.batches, (4, self.horizon)),
                weights[0].copy(),
                *terms,
                last_id=-1,
            )
            self._streams[dealer] = stream
        elif terms != (stream.annual_intensity, stream.beta, stream.margin_period, stream.move):
            raise CounterpartyError(f"{dealer}: a block of another intensity or close-out")
        if int(ids[0]) <= stream.last_id:
            raise CounterpartyError(f"{dealer}: blocks are added in identifier order")
        excess = weights - stream.reference[None, :]
        where, starts, lengths = stream.sums.segments(rows)
        target = stream.sums.sums[where]
        target[:, 0] += np.add.reduceat(excess * values, starts, axis=0)
        target[:, 1] += np.add.reduceat(excess, starts, axis=0)
        target[:, 2] += np.add.reduceat(values, starts, axis=0)
        target[:, 3] += lengths[:, None].astype(np.float64)
        stream.sums.sums[where] = target
        stream.last_id = int(ids[-1])

    @property
    def complete(self) -> bool:
        """True once every path of every netting set is added."""
        return len(self._streams) == len(self.dealers) and all(
            stream.sums.complete for stream in self._streams.values()
        )

    def result(self, dealer: str = AGGREGATE) -> DependenceMeasure:
        """The measure of one netting set, or pooled over all of them.

        Raises:
            CounterpartyError: If paths are missing, or the pooled measure is asked of
                netting sets with different intensities or close-out terms.
        """
        if not self.complete:
            raise CounterpartyError("every path of every netting set must be added first")
        chosen = self.dealers if dealer == AGGREGATE else (dealer,)
        if any(d not in self._streams for d in chosen):
            raise CounterpartyError(f"{dealer!r} is not accumulated here")
        streams = [self._streams[d] for d in chosen]
        terms = {(s.annual_intensity, s.beta, s.margin_period, s.move) for s in streams}
        if len(terms) != 1:
            raise CounterpartyError("a pooled measure needs one intensity and close-out")
        ((annual_intensity, beta, margin_period, move),) = terms
        sums = np.stack([s.sums.sums for s in streams], axis=1)
        references = [s.reference for s in streams]

        def parts(totals: FloatArray) -> tuple[FloatArray, FloatArray]:
            top = np.zeros((totals.shape[0], self.horizon))
            bottom = np.zeros((totals.shape[0], self.horizon))
            for index, reference in enumerate(references):
                numerator, denominator = _dependence_terms(totals[:, index], reference)
                top += numerator
                bottom += denominator
            return top, bottom

        def measure(totals: FloatArray) -> FloatArray:
            top, bottom = parts(totals)
            numerator = top.sum(axis=1)
            denominator = bottom.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                result: FloatArray = np.where(denominator > 0.0, numerator / denominator, math.nan)
            return result

        value, error = jackknife(sums, measure)
        top, bottom = parts(sums.sum(axis=0)[None, ...])
        daily_ratio = np.zeros(self.horizon + 1)
        daily_weight = np.zeros(self.horizon + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            daily_ratio[1:] = np.where(bottom[0] > 0.0, top[0] / bottom[0], math.nan)
        daily_weight[1:] = bottom[0]
        return DependenceMeasure(
            dealer=dealer,
            basis=self.basis,
            annual_intensity=annual_intensity,
            beta=beta,
            margin_period=margin_period,
            move=move,
            n_paths=self.rows,
            batches=int(sums.shape[0]),
            value=value,
            standard_error=error,
            numerator=float(top[0].sum()),
            denominator=float(bottom[0].sum()),
            daily_ratio=daily_ratio,
            daily_weight=daily_weight,
        )


# Calibration uncertainty --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CalibrationSpread:
    """Spread of an estimate across the intensity calibration sets: the same estimator on
    the same production paths with the frozen scale curves of each set.

    Attributes:
        sets: Calibration sets, in increasing order; set 0 is the production curve.
        values: The estimate with the curves of each set, same order.
    """

    sets: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.sets or len(self.sets) != len(self.values):
            raise CounterpartyError("one value per calibration set, at least one set")
        if list(self.sets) != sorted(set(self.sets)):
            raise CounterpartyError("calibration sets are distinct and in increasing order")

    @property
    def production(self) -> float:
        """The estimate with the production curves (set 0).

        Raises:
            CounterpartyError: If set 0 is not among the sets.
        """
        if 0 not in self.sets:
            raise CounterpartyError("set 0 is not among the sets")
        return self.values[self.sets.index(0)]

    @property
    def minimum(self) -> float:
        """Smallest value across sets."""
        return min(self.values)

    @property
    def maximum(self) -> float:
        """Largest value across sets."""
        return max(self.values)

    @property
    def standard_deviation(self) -> float:
        """Sample standard deviation across sets; NaN for one set."""
        if len(self.values) < 2:
            return math.nan
        return float(np.std(np.asarray(self.values), ddof=1))


def calibration_spread(values: Mapping[int, float]) -> CalibrationSpread:
    """Spread of an estimate from its value under each calibration set."""
    sets = tuple(sorted(values))
    return CalibrationSpread(sets, tuple(float(values[k]) for k in sets))


# Estimates conditional on a default ---------------------------------------------------------


def path_outcome(record: PathRecord) -> float:
    """Liquidity-failure indicator of a path: 1.0 for a failure, 0.0 for a valid path and
    NaN for a non-financial status, which is excluded from financial denominators."""
    if record.status is PathStatus.LIQUIDITY_FAILURE:
        return 1.0
    if record.status is PathStatus.VALID:
        return 0.0
    return math.nan


def _weights(weights: FloatArray, rows: int) -> FloatArray:
    array = np.asarray(weights, dtype=np.float64)
    if array.shape != (rows,):
        raise CounterpartyError(f"weights must have shape ({rows},)")
    if not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise CounterpartyError("weights are finite and non-negative")
    return array


def _outcomes(values: FloatArray, rows: int, bounds: tuple[float, float] | None) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (rows,):
        raise CounterpartyError(f"outcomes must have shape ({rows},)")
    if np.any(np.isinf(array)):
        raise CounterpartyError("an outcome is finite, or NaN for a non-financial status")
    if bounds is not None:
        low, high = bounds
        if not low <= high:
            raise CounterpartyError("outcome bounds are ordered")
        finite = array[np.isfinite(array)]
        if np.any(finite < low) or np.any(finite > high):
            raise CounterpartyError("an outcome lies outside its declared bounds")
    return array


def _move(move: float) -> float:
    assumption_label(move)
    return float(move)


@dataclass(frozen=True, slots=True)
class SelfNormalisedEstimate:
    """Self-normalised estimate ``sum_n F_n y_n / sum_n F_n`` of an outcome conditional on
    a default.

    Attributes:
        estimate: The ratio over the included paths.
        standard_error: Delete-one-batch jackknife standard error.
        effective_sample_size: ``(sum F_n)^2 / sum F_n^2`` over those paths.
        n_paths: Paths included: those with a finite outcome.
        computational_paths: Paths left out: those with a NaN outcome. They are the paths
            with a non-financial status, unless the caller also leaves out financial paths
            on which its quantity is not defined.
        weight_sum: ``sum F_n`` over the included paths.
        batches: Batches of the standard error.
        lower_bound: Estimate with the excluded paths at the outcome's lower bound, in
            the weight of all paths; None without declared bounds.
        upper_bound: The same at the upper bound.
        events: Unweighted count of included paths with a non-zero outcome: for a failure
            indicator, the paths that fail.
        move: Default-contingent move ``J`` of the runs.
    """

    estimate: float
    standard_error: float
    effective_sample_size: float
    n_paths: int
    computational_paths: int
    weight_sum: float
    batches: int
    lower_bound: float | None
    upper_bound: float | None
    events: int
    move: float = 0.0

    @property
    def computational_share(self) -> float:
        """Share of paths left out; the share with a non-financial status when the caller
        leaves out no other path."""
        return self.computational_paths / (self.n_paths + self.computational_paths)

    @property
    def verified(self) -> bool:
        """True when the share of paths left out is at most 0.1%."""
        return self.computational_share <= COMPUTATIONAL_SHARE_LIMIT

    @property
    def assumption(self) -> str | None:
        """Synthetic-assumption label of a non-zero default-contingent move."""
        return assumption_label(self.move)

    def interval(self, level: float = INTERVAL_LEVEL) -> tuple[float, float]:
        """Two-sided normal interval from the batched standard error."""
        return normal_interval(self.estimate, self.standard_error, level)


def _ratio(totals: FloatArray) -> FloatArray:
    with np.errstate(invalid="ignore", divide="ignore"):
        result: FloatArray = np.where(totals[:, 0] > 0.0, totals[:, 1] / totals[:, 0], math.nan)
    return result


def self_normalised(
    weights: FloatArray,
    outcomes: FloatArray,
    path_ids: IntArray,
    *,
    batches: int = BATCH_COUNT,
    bounds: tuple[float, float] | None = (0.0, 1.0),
    move: float = 0.0,
) -> SelfNormalisedEstimate:
    """Self-normalised weighted mean of an outcome with its batched standard error and
    effective sample size. NaN outcomes mark paths left out of the estimate: paths with a
    non-financial status and, where a caller's quantity is not defined on every financial
    path, those paths too. ``computational_paths`` counts every path left out; a caller that
    leaves out financial paths reports the two counts apart and states no bound. The paths
    left out bound the estimate at the declared outcome bounds.

    Raises:
        CounterpartyError: If the shapes disagree, a weight is negative, an outcome lies
            outside its bounds, the included weights sum to zero or the batch count is
            outside 2..included paths.
    """
    order = _order(path_ids)
    rows = int(order.shape[0])
    weight = _weights(weights, rows)[order]
    outcome = _outcomes(outcomes, rows, bounds)[order]
    valid = np.isfinite(outcome)
    included = int(valid.sum())
    count = _check_batches(batches, included)
    kept_weight = weight[valid]
    kept_outcome = outcome[valid]
    weight_sum = float(kept_weight.sum())
    if not weight_sum > 0.0:
        raise CounterpartyError("the weights of the included paths sum to zero")
    sums = batch_sums(np.stack((kept_weight, kept_weight * kept_outcome), axis=1), count)
    estimate, error = jackknife(sums, _ratio)
    square = float(np.sum(kept_weight * kept_weight))
    lower = upper = None
    if bounds is not None:
        total = float(weight.sum())
        excluded = float(weight[~valid].sum())
        weighted = float(np.sum(kept_weight * kept_outcome))
        lower = (weighted + bounds[0] * excluded) / total
        upper = (weighted + bounds[1] * excluded) / total
    return SelfNormalisedEstimate(
        estimate=estimate,
        standard_error=error,
        effective_sample_size=weight_sum * weight_sum / square,
        n_paths=included,
        computational_paths=rows - included,
        weight_sum=weight_sum,
        batches=count,
        lower_bound=lower,
        upper_bound=upper,
        events=int(np.count_nonzero(kept_outcome)),
        move=_move(move),
    )


def conditional_estimate(
    sample: ConditionalDefaults,
    outcomes: FloatArray,
    *,
    batches: int = BATCH_COUNT,
    bounds: tuple[float, float] | None = (0.0, 1.0),
    move: float = 0.0,
) -> SelfNormalisedEstimate:
    """Conditional probability (or mean) of an outcome given a default of the sample's
    dealer within the horizon, from the forced-default runs of its paths in row order."""
    return self_normalised(
        sample.weights, outcomes, sample.path_ids, batches=batches, bounds=bounds, move=move
    )


@dataclass(frozen=True, slots=True)
class DefaultEffect:
    """Paired effect of a dealer default on an outcome, both arms on the same paths and
    the same weights ``F_n``.

    Attributes:
        effect: ``sum F_n (y^default - y^none) / sum F_n``.
        standard_error: Batched standard error of the effect.
        with_default: Weighted mean in the forced-default arm.
        without_default: Weighted mean in the no-default arm.
        unweighted_without_default: Plain mean of the no-default arm over the same paths.
        market_selection: ``without_default - unweighted_without_default``: the shift of
            the no-default outcome from the tilt of the weights towards the paths on which
            a default is likely.
        market_selection_error: Batched standard error of the market-selection component.
        effective_sample_size: ``(sum F_n)^2 / sum F_n^2``.
        n_paths: Paths with a financial status in both arms.
        computational_paths: Paths with a non-financial status in either arm, excluded.
        batches: Batches of the standard errors.
        lower_bound: Effect with each excluded arm outcome set to the bound that lowers
            it, in the weight of all paths; None without declared bounds.
        upper_bound: The same in the other direction.
        events_with_default: Unweighted count of included paths with a non-zero outcome
            in the forced-default arm (for a failure indicator, the paths that fail).
        events_without_default: The same in the no-default arm.
        discordant_higher: Included paths whose outcome is higher with the default than
            without it (for a failure indicator, failing only with the default).
        discordant_lower: Included paths whose outcome is lower with the default (failing
            only without it).
        move: Default-contingent move ``J`` of the forced-default arm.
    """

    effect: float
    standard_error: float
    with_default: float
    without_default: float
    unweighted_without_default: float
    market_selection: float
    market_selection_error: float
    effective_sample_size: float
    n_paths: int
    computational_paths: int
    batches: int
    lower_bound: float | None
    upper_bound: float | None
    events_with_default: int
    events_without_default: int
    discordant_higher: int
    discordant_lower: int
    move: float = 0.0

    @property
    def computational_share(self) -> float:
        """Share of paths with a non-financial status in either arm."""
        return self.computational_paths / (self.n_paths + self.computational_paths)

    @property
    def verified(self) -> bool:
        """True when the share of non-financial paths is at most 0.1%."""
        return self.computational_share <= COMPUTATIONAL_SHARE_LIMIT

    @property
    def assumption(self) -> str | None:
        """Synthetic-assumption label of a non-zero default-contingent move."""
        return assumption_label(self.move)

    def interval(self, level: float = INTERVAL_LEVEL) -> tuple[float, float]:
        """Two-sided normal interval of the effect."""
        return normal_interval(self.effect, self.standard_error, level)


def default_effect(
    weights: FloatArray,
    with_default: FloatArray,
    without_default: FloatArray,
    path_ids: IntArray,
    *,
    batches: int = BATCH_COUNT,
    bounds: tuple[float, float] | None = (0.0, 1.0),
    move: float = 0.0,
) -> DefaultEffect:
    """Paired effect of a default with its market-selection component. A path is included
    only when both arms have a financial status (finite outcome).

    Raises:
        CounterpartyError: If the shapes disagree, an outcome lies outside its bounds,
            the included weights sum to zero or the batch count is invalid.
    """
    order = _order(path_ids)
    rows = int(order.shape[0])
    weight = _weights(weights, rows)[order]
    first = _outcomes(with_default, rows, bounds)[order]
    second = _outcomes(without_default, rows, bounds)[order]
    valid = np.isfinite(first) & np.isfinite(second)
    included = int(valid.sum())
    count = _check_batches(batches, included)
    w = weight[valid]
    y1 = first[valid]
    y0 = second[valid]
    weight_sum = float(w.sum())
    if not weight_sum > 0.0:
        raise CounterpartyError("the weights of the included paths sum to zero")
    sums = batch_sums(np.stack((w, w * y1, w * y0, y0, np.ones(w.shape)), axis=1), count)

    def effect(totals: FloatArray) -> FloatArray:
        with np.errstate(invalid="ignore", divide="ignore"):
            result: FloatArray = (totals[:, 1] - totals[:, 2]) / totals[:, 0]
        return result

    def selection(totals: FloatArray) -> FloatArray:
        with np.errstate(invalid="ignore", divide="ignore"):
            result: FloatArray = totals[:, 2] / totals[:, 0] - totals[:, 3] / totals[:, 4]
        return result

    estimate, error = jackknife(sums, effect)
    market, market_error = jackknife(sums, selection)
    total = sums.sum(axis=0)
    lower = upper = None
    if bounds is not None:
        low, high = bounds
        first_low = np.where(np.isfinite(first), first, low)
        first_high = np.where(np.isfinite(first), first, high)
        second_low = np.where(np.isfinite(second), second, low)
        second_high = np.where(np.isfinite(second), second, high)
        all_weight = float(weight.sum())
        lower = float(np.sum(weight * (first_low - second_high))) / all_weight
        upper = float(np.sum(weight * (first_high - second_low))) / all_weight
    return DefaultEffect(
        effect=estimate,
        standard_error=error,
        with_default=float(total[1] / total[0]),
        without_default=float(total[2] / total[0]),
        unweighted_without_default=float(total[3] / total[4]),
        market_selection=market,
        market_selection_error=market_error,
        effective_sample_size=weight_sum * weight_sum / float(np.sum(w * w)),
        n_paths=included,
        computational_paths=rows - included,
        batches=count,
        lower_bound=lower,
        upper_bound=upper,
        events_with_default=int(np.count_nonzero(y1)),
        events_without_default=int(np.count_nonzero(y0)),
        discordant_higher=int(np.count_nonzero(y1 > y0)),
        discordant_lower=int(np.count_nonzero(y1 < y0)),
        move=_move(move),
    )


def conditional_effect(
    sample: ConditionalDefaults,
    with_default: FloatArray,
    without_default: FloatArray,
    *,
    batches: int = BATCH_COUNT,
    bounds: tuple[float, float] | None = (0.0, 1.0),
    move: float = 0.0,
) -> DefaultEffect:
    """Paired effect of a default of the sample's dealer, from the outcomes of its two
    arms in row order."""
    return default_effect(
        sample.weights,
        with_default,
        without_default,
        sample.path_ids,
        batches=batches,
        bounds=bounds,
        move=move,
    )


# Proportions and comparisons ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProportionInterval:
    """A proportion with its event count and exact interval.

    Attributes:
        events: Events observed.
        trials: Paths.
        estimate: ``events / trials``.
        lower: Lower limit (0 for a one-sided bound).
        upper: Upper limit.
        level: Confidence level.
        one_sided: True for the one-sided upper bound given at zero events.
    """

    events: int
    trials: int
    estimate: float
    lower: float
    upper: float
    level: float
    one_sided: bool


def clopper_pearson(events: int, trials: int, level: float = INTERVAL_LEVEL) -> ProportionInterval:
    """Clopper-Pearson interval of a proportion: two-sided at ``level``, or, at zero
    events, the one-sided upper bound at ``level``.

    Raises:
        CounterpartyError: If the counts or the level are invalid.
    """
    for name, value in (("events", events), ("trials", trials)):
        if isinstance(value, bool) or not isinstance(value, int | np.integer):
            raise CounterpartyError(f"{name} is an integer")
    k, n = int(events), int(trials)
    if not (n >= 1 and 0 <= k <= n):
        raise CounterpartyError("events lie in 0..trials and trials are positive")
    if not 0.0 < level < 1.0:
        raise CounterpartyError("an interval level is in (0, 1)")
    alpha = 1.0 - level
    if k == 0:
        return ProportionInterval(0, n, 0.0, 0.0, 1.0 - alpha ** (1.0 / n), level, True)
    lower = float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return ProportionInterval(k, n, k / n, lower, upper, level, False)


@dataclass(frozen=True, slots=True)
class HomogeneityTest:
    """Test that independent estimates share one mean.

    Attributes:
        statistic: ``sum_i (x_i - x_bar)^2 / se_i^2`` with ``x_bar`` the inverse-variance
            weighted mean.
        degrees_of_freedom: Estimates less one.
        p_value: Upper-tail chi-square probability; for two estimates the two-sided
            normal test of their difference.
    """

    statistic: float
    degrees_of_freedom: int
    p_value: float


def homogeneity_test(values: Sequence[float], standard_errors: Sequence[float]) -> HomogeneityTest:
    """One test of equality of independent estimates with known standard errors: for two
    halves of a sample, or for independent seeds.

    Raises:
        CounterpartyError: If fewer than two estimates are given or an error is not
            positive and finite.
    """
    x = np.asarray(values, dtype=np.float64)
    se = np.asarray(standard_errors, dtype=np.float64)
    if x.ndim != 1 or x.shape != se.shape or x.shape[0] < 2:
        raise CounterpartyError("at least two estimates with one standard error each")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(se)) and np.all(se > 0.0)):
        raise CounterpartyError("estimates are finite and standard errors positive")
    precision = 1.0 / (se * se)
    centre = float(np.sum(precision * x) / np.sum(precision))
    statistic = float(np.sum(precision * (x - centre) ** 2))
    dof = int(x.shape[0]) - 1
    return HomogeneityTest(statistic, dof, float(stats.chi2.sf(statistic, dof)))


@dataclass(frozen=True, slots=True)
class ConvergenceInput:
    """Estimates of one declared headline quantity for the convergence check.

    Attributes:
        name: The quantity.
        halves: ``(estimate, standard error)`` on paths ``1..N`` and on ``N+1..2N``.
        seeds: ``(estimate, standard error)`` under three or more independent root seeds.
        events: Events behind the estimate; None for a continuous quantity.
        finite_variance: For a continuous quantity, whether its variance is finite.
    """

    name: str
    halves: tuple[tuple[float, float], tuple[float, float]]
    seeds: tuple[tuple[float, float], ...]
    events: int | None = None
    finite_variance: bool = True


@dataclass(frozen=True, slots=True)
class ConvergenceResult:
    """Convergence of one quantity: both comparisons, each one two-sided test, with their
    Holm-adjusted p-values across the list.

    Attributes:
        name: The quantity.
        eligible: True with at least ``CONVERGENCE_MIN_EVENTS`` events, or a finite
            variance for a continuous quantity; otherwise a diagnostic and no claim.
        halves: Test of the two halves.
        seeds: Test of the seeds.
        halves_adjusted: Holm-adjusted p-value of the halves test among the eligible
            quantities; None when not eligible.
        seeds_adjusted: The same for the seeds test.
    """

    name: str
    eligible: bool
    halves: HomogeneityTest
    seeds: HomogeneityTest
    halves_adjusted: float | None
    seeds_adjusted: float | None

    @property
    def passed(self) -> bool | None:
        """True when neither adjusted test rejects at ``CONVERGENCE_LEVEL``; None when the
        quantity is not eligible."""
        if self.halves_adjusted is None or self.seeds_adjusted is None:
            return None
        return self.halves_adjusted > CONVERGENCE_LEVEL and self.seeds_adjusted > CONVERGENCE_LEVEL


def _holm_adjusted(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def convergence_checks(quantities: Sequence[ConvergenceInput]) -> tuple[ConvergenceResult, ...]:
    """Convergence check on a declared list of headline quantities: the estimate on paths
    ``N+1..2N`` against that on ``1..N``, and the independent seeds against each other, each
    by one two-sided test at 1%, Holm-corrected across the eligible quantities of the list,
    separately for each comparison. Quantities with fewer than ``CONVERGENCE_MIN_EVENTS``
    events are diagnostics and make no claim.

    Raises:
        CounterpartyError: If the list is empty, a name repeats, fewer than three seeds are
            given or an event count is negative.
    """
    if not quantities or len({q.name for q in quantities}) != len(quantities):
        raise CounterpartyError("a non-empty list of distinct quantities")
    tests: list[tuple[ConvergenceInput, bool, HomogeneityTest, HomogeneityTest]] = []
    for item in quantities:
        if len(item.seeds) < 3:
            raise CounterpartyError(f"{item.name}: at least three independent seeds")
        if item.events is not None and item.events < 0:
            raise CounterpartyError(f"{item.name}: a non-negative event count")
        claim = (
            item.events >= CONVERGENCE_MIN_EVENTS
            if item.events is not None
            else item.finite_variance
        )
        halves = homogeneity_test([v for v, _ in item.halves], [e for _, e in item.halves])
        seeds = homogeneity_test([v for v, _ in item.seeds], [e for _, e in item.seeds])
        tests.append((item, claim, halves, seeds))
    eligible = [i for i, (_, flag, _, _) in enumerate(tests) if flag]
    halves_adjusted = _holm_adjusted([tests[i][2].p_value for i in eligible])
    seeds_adjusted = _holm_adjusted([tests[i][3].p_value for i in eligible])
    position = {index: rank for rank, index in enumerate(eligible)}
    return tuple(
        ConvergenceResult(
            name=item.name,
            eligible=flag,
            halves=halves,
            seeds=seeds,
            halves_adjusted=halves_adjusted[position[i]] if flag else None,
            seeds_adjusted=seeds_adjusted[position[i]] if flag else None,
        )
        for i, (item, flag, halves, seeds) in enumerate(tests)
    )


# Joint default ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class JointDefault:
    """Joint default of two dealers within the horizon. Given the path the dealers default
    independently, so dependence comes only from the shared market driver.

    Attributes:
        dealers: The two dealers.
        betas: Their dependence parameters.
        annual_intensities: Their target intensities.
        n_paths: Paths.
        batches: Batches of the standard error.
        probability_first: ``E[F_A]``.
        probability_second: ``E[F_B]``.
        probability_joint: ``E[F_A F_B]``.
        ratio: ``E[F_A F_B] / (E[F_A] E[F_B])``; one plus the squared coefficient of
            variation of path-wise default probability when the two are equal path by
            path.
        ratio_error: Batched standard error of the ratio.
        variation_first: Coefficient of variation of ``F_A`` across paths.
        variation_second: Coefficient of variation of ``F_B``.
        cumulative_joint: ``E[(1 - S_A(t))(1 - S_B(t))]`` for days 0 to the horizon.
        sampled_first: Sampled defaults of the first dealer, with interval; None when no
            draws are given.
        sampled_second: The same for the second dealer.
        sampled_joint: Paths on which both sampled dealers default, with interval.
    """

    dealers: tuple[str, str]
    betas: tuple[float, float]
    annual_intensities: tuple[float, float]
    n_paths: int
    batches: int
    probability_first: float
    probability_second: float
    probability_joint: float
    ratio: float
    ratio_error: float
    variation_first: float
    variation_second: float
    cumulative_joint: FloatArray
    sampled_first: ProportionInterval | None
    sampled_second: ProportionInterval | None
    sampled_joint: ProportionInterval | None

    @property
    def sampled_ratio(self) -> float | None:
        """Ratio of the sampled joint frequency to the product of sampled marginals; None
        without draws or with no sampled default of a dealer."""
        if self.sampled_first is None or self.sampled_second is None or self.sampled_joint is None:
            return None
        product = self.sampled_first.estimate * self.sampled_second.estimate
        return None if product == 0.0 else self.sampled_joint.estimate / product


def _variation(values: FloatArray) -> float:
    mean = float(values.mean())
    return math.nan if mean == 0.0 else float(values.std()) / mean


def joint_default(
    first: IntensityPaths,
    second: IntensityPaths,
    draws: DefaultDraws | None = None,
    *,
    batches: int = BATCH_COUNT,
    level: float = INTERVAL_LEVEL,
) -> JointDefault:
    """Joint default of two dealers on the same paths, from their path-wise default
    probabilities, and, when ``draws`` are given, from the sampled defaults.

    Raises:
        CounterpartyError: If the dealers coincide, the intensities or draws are on other
            paths, or the batch count is invalid.
    """
    if first.dealer == second.dealer:
        raise CounterpartyError("a joint default concerns two different dealers")
    ids = np.asarray(first.path_ids)
    if not np.array_equal(ids, np.asarray(second.path_ids)):
        raise CounterpartyError("the two intensities are not on the same paths in order")
    if first.horizon != second.horizon:
        raise CounterpartyError("the two intensities have different horizons")
    order = _order(ids)
    rows = int(order.shape[0])
    count = _check_batches(batches, rows)
    f_a = first.horizon_probability()[order]
    f_b = second.horizon_probability()[order]
    sums = batch_sums(np.stack((f_a, f_b, f_a * f_b, np.ones(rows)), axis=1), count)

    def ratio(totals: FloatArray) -> FloatArray:
        with np.errstate(invalid="ignore", divide="ignore"):
            result: FloatArray = totals[:, 2] * totals[:, 3] / (totals[:, 0] * totals[:, 1])
        return result

    value, error = jackknife(sums, ratio)
    if not math.isfinite(value):
        value, error = math.nan, math.nan
    cumulative = (-np.expm1(-np.asarray(first.cumulative)[order])) * (
        -np.expm1(-np.asarray(second.cumulative)[order])
    )
    sampled: list[ProportionInterval | None] = [None, None, None]
    if draws is not None:
        if not np.array_equal(np.asarray(draws.path_ids), ids):
            raise CounterpartyError("the default draws are on other paths")
        flags_a = draws.defaulted(first.dealer)
        flags_b = draws.defaulted(second.dealer)
        sampled = [
            clopper_pearson(int(flags.sum()), rows, level)
            for flags in (flags_a, flags_b, flags_a & flags_b)
        ]
    return JointDefault(
        dealers=(first.dealer, second.dealer),
        betas=(first.beta, second.beta),
        annual_intensities=(first.annual_intensity, second.annual_intensity),
        n_paths=rows,
        batches=count,
        probability_first=float(f_a.mean()),
        probability_second=float(f_b.mean()),
        probability_joint=float((f_a * f_b).mean()),
        ratio=value,
        ratio_error=error,
        variation_first=_variation(f_a),
        variation_second=_variation(f_b),
        cumulative_joint=cumulative.mean(axis=0),
        sampled_first=sampled[0],
        sampled_second=sampled[1],
        sampled_joint=sampled[2],
    )
