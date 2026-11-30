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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy import stats

from marginbound.counterparty.closeout import check_recovery_rate
from marginbound.counterparty.jump import assumption_label
from marginbound.counterparty.sampling import ConditionalDefaults, DefaultDraws
from marginbound.counterparty.types import (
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
        estimate: The ratio over paths with a financial status.
        standard_error: Delete-one-batch jackknife standard error.
        effective_sample_size: ``(sum F_n)^2 / sum F_n^2`` over those paths.
        n_paths: Paths with a financial status.
        computational_paths: Paths with a non-financial status, excluded.
        weight_sum: ``sum F_n`` over the included paths.
        batches: Batches of the standard error.
        lower_bound: Estimate with the excluded paths at the outcome's lower bound, in
            the weight of all paths; None without declared bounds.
        upper_bound: The same at the upper bound.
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
    move: float = 0.0

    @property
    def computational_share(self) -> float:
        """Share of paths with a non-financial status."""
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
    effective sample size. NaN outcomes mark paths with a non-financial status: they are
    excluded from the estimate and bound it at the declared outcome bounds.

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
