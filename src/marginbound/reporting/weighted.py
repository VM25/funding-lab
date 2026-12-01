"""Estimators of targeted paired samples.

A targeted paired sample compares a changed arm (a contract-term variant, or another
policy) with a reference arm whose outcome is known on every path of the cell. The changed
arm is run only on a sample of the cell's paths, taken in strata defined from the
reference arm. Each sampled path carries its stratum and its inclusion probability: 1 in a
stratum taken whole, ``n_h / N_h`` in a stratum of ``N_h`` paths of which ``n_h`` are drawn
with equal probability without replacement. Weights are the inverse inclusion
probabilities, ``w_i = N_h / n_h``.

* **Totals, means and incidences** are Horvitz-Thompson: ``T = sum_h (N_h / n_h) sum_{i in
  s_h} y_i``, the mean ``T / N`` with ``N = sum_h N_h`` and an incidence the mean of an
  indicator. Where an outcome is undefined on some sampled paths (a non-financial status,
  or a quantity of surviving paths only) the mean is the ratio ``sum w y / sum w`` over the
  paths where it is defined; with every path defined it is the Horvitz-Thompson mean.
* **Variance.** Two components are reported and their sum gives the interval. The design
  variance is the stratified variance with the finite-population correction,
  ``sum_h N_h^2 (1 - n_h / N_h) s_h^2 / n_h`` over ``N^2`` for a mean, which is zero for a
  stratum taken whole: it is the precision of the sample against running the changed arm
  on every path of the cell. The paths of a cell are themselves a Monte Carlo sample, so
  the simulation variance of the full-cell value, ``S^2 / N`` with
  ``S^2 = sum w (y - ybar)^2 / (N - 1)``, is estimated from the weighted sample as well
  (``p (1 - p) / N`` for an incidence). With every inclusion probability 1 the design
  variance is zero and every estimator reduces exactly to the plain estimator of the cell.
* **Difference estimator.** The change from the reference is the weighted mean of the
  per-path change ``d = y_changed - y_reference`` over the sample; the changed arm's level
  is the reference level over every path of the cell plus that change. Its interval is
  normal on the design plus simulation variance (for a census, the plain paired interval).
  The design variance alone is the stratified variance with the finite-population
  correction named for the targeted design; adding the simulation variance widens the
  interval, so the interval on the design variance alone is reported beside it. The
  exact test is the sign-flip test of the design-weighted statistic ``T = sum w d``:
  under the null hypothesis that the two arms are exchangeable on every sampled path,
  each discordant pair's sign is +1 or -1 with probability 1/2 independently, and the
  p-value is the exact probability that ``|T|`` reaches the observed value, computed by
  convolving the strata. With equal weights it is the exact McNemar test. The half-width
  is checked against the paired-difference target, the larger of 0.5 percentage points
  and 10% of the absolute change.
* **Unsampled remainder.** When no sampled path of the stratum drawn from the rest of the
  cell changes its outcome, the estimate of the change is the change in the other strata
  alone and the possible contribution of the unsampled remainder is bounded at one-sided
  95% by ``(N_r / N) (1 - 0.05^(1 / n_r))``. Statements are conditional on that bound,
  which is reported beside the estimate. When a sampled path of the remainder changes,
  no bound applies and the estimate rests on the targeted sample. Changes in the
  remainder and changes in another stratum sampled with equal probability (a capped
  stratum) are counted separately. Where the design carries the escalation rule, a change
  in the remainder calls for the changed arm on every path of the cell; where it does
  not, the statement says that the changed arm was not run on the unsampled paths.
* **Incidence intervals.** Clopper-Pearson on the effective count: ``n* = N / deff`` with
  ``deff`` the ratio of the total variance to the binomial variance at ``N``, ``x* = p
  n*``. At zero events the one-sided 95% bound at the Kish effective size, worded "no
  failure observed".
* **Quantiles** of a weighted sample are the smallest sampled value at which the
  cumulative weight reaches ``q`` times the total weight; with unit weights this is
  ``X_(ceil(qN))``.
* **Paired bootstrap.** Paths are resampled with replacement, both arms together, with a
  fixed seed: the strata taken whole are resampled as one group and every stratum drawn
  at random within itself, each draw keeping its weight. Stratum sizes are held fixed and
  no finite-population correction is applied within a stratum drawn at random, which
  overstates its contribution. With every inclusion probability 1 this is the plain
  paired bootstrap, draw for draw.
* **Computational statuses.** Their share is reported raw (of the sampled paths) and on
  the design weights; a cell is not verified when the weighted share exceeds 0.1% and more
  than one sampled path is affected. A single such path is reported with its exact bound.

Amounts are USD millions; shares and rates are decimals.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import stats

from marginbound.counterparty.estimators import COMPUTATIONAL_SHARE_LIMIT
from marginbound.counterparty.exposure import quantile_rank
from marginbound.reporting.estimate import (
    LEVEL,
    NO_FAILURE_OBSERVED,
    NOT_VERIFIED,
    PAIRED_TARGET_RULE,
    REPORTED,
    Precision,
    Proportion,
    paired_target,
    plain_record,
    precision_of,
    proportion,
)
from marginbound.reporting.paired import (
    BINARY_OUTCOMES,
    BOOTSTRAP_CHUNK_VALUES,
    BOOTSTRAP_RESAMPLES,
    COMPARISON_QUANTILES,
    NEWCOMBE,
    PairedContinuous,
    PairedError,
    binary_outcome,
    bootstrap_generator,
    comparison_disclosure,
    continuous_outcomes,
    mcnemar_exact,
    newcombe_interval,
)
from marginbound.stress.cells import Cell
from marginbound.stress.summary import SummaryArray, check_summary, computational_mask

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

REMAINDER_LEVEL: Final = 0.95
"""One-sided level of the bound on the unsampled remainder."""
DESIGN_AND_SIMULATION: Final = "design_and_simulation_normal"
"""Interval method of a weighted estimate: normal, on the design plus simulation variance."""
EFFECTIVE_CLOPPER_PEARSON: Final = "effective_count_clopper_pearson"
"""Interval method of a weighted incidence."""
QUANTILE_TOLERANCE: Final = 1e-12
"""Relative tolerance of a cumulative weight against its quantile threshold."""
CONDITIONAL_NOTE: Final = (
    "The estimate is conditional on the one-sided bound for the unsampled remainder of the "
    "cell, reported beside it."
)
ESCALATION_NOTE: Final = (
    "A sampled path of the remainder changed its failure outcome; the design's escalation "
    "rule calls for the changed arm on every path of the cell, which is not reflected in "
    "this estimate."
)
NO_ESCALATION_NOTE: Final = (
    "A sampled path of the remainder changed its failure outcome, so no bound on the "
    "unsampled remainder applies; the changed arm was not run on the unsampled paths of the "
    "cell, and the estimate is the design-weighted change over the targeted sample."
)
WEIGHTED_SIGN_FLIP: Final = "exact_sign_flip_design_weighted"
"""Test of a targeted paired change: exact sign-flip test of the design-weighted
statistic."""
VARIANCE_NOTE: Final = (
    "The interval adds the Monte Carlo variance of the full-cell value to the stratified "
    "design variance with the finite-population correction; the interval on the design "
    "variance alone is reported beside it."
)


class WeightedError(ValueError):
    """Raised when a targeted sample or its outcomes are inconsistent."""


# Sample design -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Stratum:
    """One stratum of a targeted sample.

    Attributes:
        name: Stratum name.
        population: Paths of the cell in the stratum, ``N_h``.
        sampled: Paths sampled from it, ``n_h``.
        remainder: True for the stratum drawn at random from the rest of the cell, whose
            unsampled part is bounded when no sampled path changes.
    """

    name: str
    population: int
    sampled: int
    remainder: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise WeightedError("a stratum has a name")
        for label, value in (("population", self.population), ("sampled", self.sampled)):
            if isinstance(value, bool) or not isinstance(value, int | np.integer):
                raise WeightedError(f"the {label} of a stratum is an integer")
        if not 1 <= self.sampled <= self.population:
            raise WeightedError(f"{self.name}: 1 <= sampled <= population")

    @property
    def whole(self) -> bool:
        """True when the stratum is taken whole."""
        return self.sampled == self.population

    @property
    def inclusion_probability(self) -> float:
        """``n_h / N_h``."""
        return self.sampled / self.population

    @property
    def weight(self) -> Fraction:
        """Exact weight ``N_h / n_h`` of each sampled path."""
        return Fraction(self.population, self.sampled)


@dataclass(frozen=True, slots=True)
class TargetedSample:
    """The sampled paths of a cell with their strata and inclusion probabilities.

    Attributes:
        path_ids: Sampled path identifiers, increasing.
        stratum: Index into ``strata`` of each sampled path.
        inclusion: Inclusion probability carried by each sampled path.
        strata: The strata.
    """

    path_ids: IntArray
    stratum: IntArray
    inclusion: FloatArray
    strata: tuple[Stratum, ...]

    def __post_init__(self) -> None:
        ids = np.asarray(self.path_ids, dtype=np.int64)
        index = np.asarray(self.stratum, dtype=np.int64)
        probability = np.asarray(self.inclusion, dtype=np.float64)
        if not (ids.ndim == index.ndim == probability.ndim == 1):
            raise WeightedError("one stratum and one probability per sampled path")
        if not (ids.shape == index.shape == probability.shape) or ids.shape[0] == 0:
            raise WeightedError("one stratum and one probability per sampled path")
        if ids.shape[0] > 1 and np.any(np.diff(ids) <= 0):
            raise WeightedError("sampled paths are in increasing identifier order")
        if not self.strata or len({s.name for s in self.strata}) != len(self.strata):
            raise WeightedError("strata are named distinctly")
        if sum(s.remainder for s in self.strata) > 1:
            raise WeightedError("at most one stratum is the remainder")
        if np.any(index < 0) or np.any(index >= len(self.strata)):
            raise WeightedError("a stratum index is out of range")
        for h, item in enumerate(self.strata):
            members = index == h
            if int(np.count_nonzero(members)) != item.sampled:
                raise WeightedError(f"{item.name}: {item.sampled} sampled paths declared")
            expected = item.inclusion_probability
            if np.any(np.abs(probability[members] - expected) > 1e-12 * max(expected, 1e-300)):
                raise WeightedError(f"{item.name}: inclusion probabilities are n_h / N_h")
        object.__setattr__(self, "path_ids", ids)
        object.__setattr__(self, "stratum", index)
        object.__setattr__(self, "inclusion", probability)

    @property
    def population(self) -> int:
        """Paths of the cell, ``N``."""
        return sum(s.population for s in self.strata)

    @property
    def size(self) -> int:
        """Sampled paths."""
        return int(self.path_ids.shape[0])

    @property
    def weights(self) -> FloatArray:
        """``N_h / n_h`` of each sampled path."""
        per = np.asarray([float(s.weight) for s in self.strata], dtype=np.float64)
        weights: FloatArray = per[self.stratum]
        return weights

    @property
    def census(self) -> bool:
        """True when every inclusion probability is 1."""
        return all(s.whole for s in self.strata)

    def as_record(self) -> dict[str, object]:
        """Plain-data record of the design (not the path list)."""
        return {
            "population": self.population,
            "sampled": self.size,
            "census": self.census,
            "strata": [
                {
                    "name": s.name,
                    "population": s.population,
                    "sampled": s.sampled,
                    "inclusion_probability": s.inclusion_probability,
                    "whole": s.whole,
                    "remainder": s.remainder,
                }
                for s in self.strata
            ],
        }


def targeted_sample(
    path_ids: Sequence[int] | IntArray,
    strata: Sequence[str],
    inclusion: Sequence[float] | FloatArray,
    sizes: Mapping[str, int],
    *,
    remainder: str | None = None,
) -> TargetedSample:
    """A targeted sample from per-path stratum names and inclusion probabilities and the
    population of each stratum; paths may be given in any order.

    Raises:
        WeightedError: If the inputs are inconsistent.
    """
    ids = np.asarray(path_ids, dtype=np.int64)
    names = list(strata)
    probability = np.asarray(inclusion, dtype=np.float64)
    if not (ids.shape[0] == len(names) == probability.shape[0]):
        raise WeightedError("one stratum and one probability per sampled path")
    if remainder is not None and remainder not in sizes:
        raise WeightedError(f"the remainder {remainder!r} is not a stratum")
    order = np.argsort(ids, kind="stable")
    ordered_names = [names[i] for i in order.tolist()]
    declared = list(sizes)
    unknown = set(ordered_names) - set(declared)
    if unknown:
        raise WeightedError(f"strata without a size: {sorted(unknown)}")
    built = tuple(
        Stratum(
            name,
            int(sizes[name]),
            sum(1 for n in ordered_names if n == name),
            name == remainder,
        )
        for name in declared
    )
    position = {name: h for h, name in enumerate(declared)}
    return TargetedSample(
        ids[order],
        np.asarray([position[n] for n in ordered_names], dtype=np.int64),
        probability[order],
        built,
    )


def census_sample(path_ids: Sequence[int] | IntArray, name: str = "cell") -> TargetedSample:
    """Every path of a cell as one stratum taken whole: inclusion probability 1."""
    ids = np.asarray(path_ids, dtype=np.int64)
    n = int(ids.shape[0])
    return TargetedSample(ids, np.zeros(n, dtype=np.int64), np.ones(n), (Stratum(name, n, n),))


def sampled_rows(summary: SummaryArray, sample: TargetedSample) -> SummaryArray:
    """Rows of a summary array at the sampled paths, in sample order.

    Raises:
        WeightedError: If a sampled path is missing from the summary.
    """
    array = check_summary(summary)
    ids = array["path_id"].astype(np.int64)
    order = np.argsort(ids, kind="stable")
    position = np.searchsorted(ids[order], sample.path_ids)
    inside = position < ids.shape[0]
    found = np.zeros(sample.size, dtype=np.bool_)
    found[inside] = ids[order][position[inside]] == sample.path_ids[inside]
    if not np.all(found):
        raise WeightedError("a sampled path is missing from the summary")
    rows: SummaryArray = array[order[position]]
    return rows


# Estimators ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StratumEstimate:
    """Contribution of one stratum to a weighted mean.

    Attributes:
        name: Stratum.
        population: ``N_h``.
        sampled: ``n_h``.
        included: Sampled paths on which the outcome is defined.
        mean: Mean of the outcome over them; NaN without one.
        variance: Their sample variance ``s_h^2`` of the linearised outcome; 0 for fewer
            than two.
        design_variance: Contribution to the design variance of the mean; 0 for a stratum
            taken whole.
    """

    name: str
    population: int
    sampled: int
    included: int
    mean: float
    variance: float
    design_variance: float


@dataclass(frozen=True, slots=True)
class StratifiedEstimate:
    """A Horvitz-Thompson (ratio) mean of a targeted sample.

    Attributes:
        estimate: ``sum w y / sum w`` over the paths where the outcome is defined.
        total: ``sum w y``: the Horvitz-Thompson total.
        weight: ``sum w``: the estimated number of paths of the cell where the outcome is
            defined (``N`` when it is defined everywhere).
        included: Sampled paths on which it is defined.
        design_variance: Stratified variance with the finite-population correction.
        simulation_variance: Monte Carlo variance of the full-cell value, ``S^2 / N``.
        standard_error: Square root of their sum.
        lower: Two-sided normal lower limit.
        upper: Upper limit.
        effective_sample_size: Kish ``(sum w)^2 / sum w^2``.
        precision: Half-width achieved (no target applies).
        strata: Contribution of each stratum.
    """

    estimate: float
    total: float
    weight: float
    included: int
    design_variance: float
    simulation_variance: float
    standard_error: float
    lower: float
    upper: float
    effective_sample_size: float
    precision: Precision
    strata: tuple[StratumEstimate, ...]


def _values(sample: TargetedSample, values: FloatArray) -> FloatArray:
    y = np.asarray(values, dtype=np.float64)
    if y.shape != (sample.size,):
        raise WeightedError("one value per sampled path")
    return y


def _normal(estimate: float, error: float, level: float = LEVEL) -> tuple[float, float]:
    if not math.isfinite(error):
        return math.nan, math.nan
    half = float(stats.norm.ppf(0.5 + level / 2.0)) * error
    return estimate - half, estimate + half


@dataclass(frozen=True, slots=True)
class _Moments:
    mean: float
    total: float
    weight: float
    included: int
    design: float
    spread: float
    strata: tuple[StratumEstimate, ...]
    squares: float

    @property
    def simulation(self) -> float:
        """Monte Carlo variance of the full-cell mean, ``S^2 / N``."""
        return self.spread / self.weight

    @property
    def standard_error(self) -> float:
        """``sqrt(S^2 / N + design)``, written so that with no design variance it equals
        the plain ``sd / sqrt(N)`` bit for bit."""
        if not math.isfinite(self.spread):
            return math.nan
        if self.design == 0.0:
            return math.sqrt(self.spread) / math.sqrt(self.weight)
        return math.sqrt(self.spread / self.weight + self.design)


def _moments(sample: TargetedSample, values: FloatArray, *, binomial: bool = False) -> _Moments:
    """Weighted mean with its design variance, per-path spread and strata."""
    y = _values(sample, values)
    defined = np.isfinite(y)
    included = int(np.count_nonzero(defined))
    if included == 0:
        raise WeightedError("the outcome is defined on no sampled path")
    w = sample.weights
    wd, yd = w[defined], y[defined]
    weight = float(wd.sum())
    total = float((wd * yd).sum())
    mean = total / weight
    residual = np.where(defined, y - mean, 0.0)
    out: list[StratumEstimate] = []
    design = 0.0
    for h, item in enumerate(sample.strata):
        members = (sample.stratum == h) & defined
        k = int(np.count_nonzero(members))
        part_mean = float(y[members].mean()) if k else math.nan
        variance = float(np.var(residual[members], ddof=1)) if k > 1 else 0.0
        contribution = 0.0
        if not item.whole and k > 0:
            estimated = float(item.weight) * k
            contribution = (
                estimated * estimated * (1.0 - item.inclusion_probability) * variance / k
            ) / (weight * weight)
        design += contribution
        out.append(
            StratumEstimate(
                item.name, item.population, item.sampled, k, part_mean, variance, contribution
            )
        )
    if binomial:
        spread = mean * (1.0 - mean)
    else:
        rd = residual[defined]
        spread = float((wd * rd * rd).sum()) / (weight - 1.0) if weight > 1.0 else math.nan
    return _Moments(
        mean, total, weight, included, design, spread, tuple(out), float((wd * wd).sum())
    )


def weighted_mean(
    sample: TargetedSample, values: FloatArray, level: float = LEVEL
) -> StratifiedEstimate:
    """Horvitz-Thompson (ratio) mean of a per-path outcome of the sample with its design and
    simulation variance; NaN marks a path where the outcome is undefined.

    Raises:
        WeightedError: If the values do not match the sample or none is defined.
    """
    m = _moments(sample, values)
    error = m.standard_error
    low, high = _normal(m.mean, error, level)
    return StratifiedEstimate(
        estimate=m.mean,
        total=m.total,
        weight=m.weight,
        included=m.included,
        design_variance=m.design,
        simulation_variance=m.simulation,
        standard_error=error,
        lower=low,
        upper=high,
        effective_sample_size=m.weight * m.weight / m.squares,
        precision=precision_of(m.mean, low, high),
        strata=m.strata,
    )


def weighted_total(sample: TargetedSample, values: FloatArray) -> tuple[float, float]:
    """Horvitz-Thompson total ``sum_h (N_h / n_h) sum y`` of an outcome defined on every
    sampled path, and its design variance ``sum_h N_h^2 (1 - n_h / N_h) s_h^2 / n_h``.

    Raises:
        WeightedError: If the values do not match the sample or one is undefined.
    """
    y = _values(sample, values)
    if not np.all(np.isfinite(y)):
        raise WeightedError("a total needs the outcome on every sampled path")
    total = float((sample.weights * y).sum())
    variance = 0.0
    for h, item in enumerate(sample.strata):
        if item.whole or item.sampled < 2:
            continue
        part = y[sample.stratum == h]
        variance += (
            item.population**2
            * (1.0 - item.inclusion_probability)
            * float(np.var(part, ddof=1))
            / item.sampled
        )
    return total, variance


@dataclass(frozen=True, slots=True)
class WeightedIncidence:
    """Incidence of a binary outcome in a targeted sample.

    Attributes:
        estimate: Weighted share of paths with the event.
        events: Sampled paths with the event (unweighted).
        included: Sampled paths on which the outcome is defined.
        weighted_events: ``sum w y``.
        design_variance: Stratified variance with the finite-population correction.
        simulation_variance: ``p (1 - p) / N``.
        effective_trials: ``n*``: ``N`` divided by the design effect.
        effective_events: ``x* = p n*``.
        lower: Clopper-Pearson lower limit on the effective counts; 0 at zero events.
        upper: Upper limit, or the one-sided bound at zero events.
        one_sided: True at zero events.
        interval_method: How the interval is formed.
        wording: "no failure observed" at zero events of a failure outcome.
        precision: Half-width achieved (no target applies).
        strata: Contribution of each stratum.
    """

    estimate: float
    events: int
    included: int
    weighted_events: float
    design_variance: float
    simulation_variance: float
    effective_trials: float
    effective_events: float
    lower: float
    upper: float
    one_sided: bool
    interval_method: str
    wording: str | None
    precision: Precision
    strata: tuple[StratumEstimate, ...]


def _effective_clopper_pearson(events: float, trials: float, level: float) -> tuple[float, float]:
    alpha = 1.0 - level
    lower = float(stats.beta.ppf(alpha / 2.0, events, trials - events + 1.0))
    upper = (
        1.0
        if events >= trials
        else float(stats.beta.ppf(1.0 - alpha / 2.0, events + 1.0, trials - events))
    )
    return lower, upper


def weighted_incidence(
    sample: TargetedSample,
    indicator: FloatArray,
    level: float = LEVEL,
    *,
    zero_wording: str = NO_FAILURE_OBSERVED,
) -> WeightedIncidence:
    """Weighted incidence of a 0/1 outcome (NaN where undefined) with its Clopper-Pearson
    interval on the effective counts; with every inclusion probability 1 the interval is the
    exact interval of the plain proportion.

    Raises:
        WeightedError: If a defined value is not 0 or 1, or none is defined.
    """
    y = _values(sample, indicator)
    defined = y[np.isfinite(y)]
    if np.any((defined != 0.0) & (defined != 1.0)):
        raise WeightedError("an incidence is formed from 0/1 outcomes")
    m = _moments(sample, y, binomial=True)
    mean, total, weight, included = m.mean, m.total, m.weight, m.included
    design, simulation, strata = m.design, m.simulation, m.strata
    events = int(np.count_nonzero(defined == 1.0))
    if events == 0:
        kish = weight * weight / m.squares
        bound = 1.0 - (1.0 - level) ** (1.0 / kish)
        return WeightedIncidence(
            estimate=0.0,
            events=0,
            included=included,
            weighted_events=0.0,
            design_variance=design,
            simulation_variance=simulation,
            effective_trials=kish,
            effective_events=0.0,
            lower=0.0,
            upper=bound,
            one_sided=True,
            interval_method=EFFECTIVE_CLOPPER_PEARSON,
            wording=zero_wording,
            precision=precision_of(0.0, 0.0, bound, one_sided=True, wording=zero_wording),
            strata=strata,
        )
    effect = 1.0 + (design / simulation if simulation > 0.0 else 0.0)
    trials = weight / effect
    count = total / effect
    if trials.is_integer() and count.is_integer():
        exact = proportion(int(count), int(trials), level)
        lower, upper = exact.lower, exact.upper
    else:
        lower, upper = _effective_clopper_pearson(count, trials, level)
    return WeightedIncidence(
        estimate=mean,
        events=events,
        included=included,
        weighted_events=total,
        design_variance=design,
        simulation_variance=simulation,
        effective_trials=trials,
        effective_events=count,
        lower=lower,
        upper=upper,
        one_sided=False,
        interval_method=EFFECTIVE_CLOPPER_PEARSON,
        wording=None,
        precision=precision_of(mean, lower, upper),
        strata=strata,
    )


# Quantiles -----------------------------------------------------------------------------------


def _threshold(level: float, weight: Fraction) -> float:
    if not (math.isfinite(level) and 0.0 < level < 1.0):
        raise WeightedError(f"a quantile level is in (0, 1), got {level!r}")
    return float(Fraction(repr(float(level))) * weight)


def _exact_weight(sample: TargetedSample, members: BoolArray) -> Fraction:
    total = Fraction(0)
    for h, item in enumerate(sample.strata):
        total += item.weight * int(np.count_nonzero(members & (sample.stratum == h)))
    return total


def _row_quantiles(
    values: FloatArray, weights: FloatArray, threshold: float, total: float
) -> FloatArray:
    """Weighted quantile of each row: the smallest value whose cumulative weight reaches
    the threshold."""
    order = np.argsort(values, axis=1, kind="stable")
    ordered = np.take_along_axis(values, order, axis=1)
    cumulative = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
    reached = cumulative >= threshold - QUANTILE_TOLERANCE * total
    index = np.argmax(reached, axis=1)
    chosen: FloatArray = ordered[np.arange(values.shape[0]), index]
    return chosen


def weighted_quantile(sample: TargetedSample, values: FloatArray, level: float) -> float:
    """Weighted quantile of an outcome over the sampled paths where it is defined: the
    smallest value whose cumulative weight reaches ``level`` times the total weight; with
    unit weights the empirical quantile ``X_(ceil(qN))``.

    Raises:
        WeightedError: If the level is outside (0, 1) or no value is defined.
    """
    y = _values(sample, values)
    defined = np.isfinite(y)
    if not np.any(defined):
        raise WeightedError("the outcome is defined on no sampled path")
    exact = _exact_weight(sample, defined)
    threshold = _threshold(level, exact)
    w = sample.weights[defined]
    return float(_row_quantiles(y[defined][None, :], w[None, :], threshold, float(exact))[0])


# Paired bootstrap ----------------------------------------------------------------------------


def _groups(sample: TargetedSample, keep: BoolArray) -> list[IntArray]:
    """Positions (within the kept paths) of each resampling group: the strata taken whole
    together, then each stratum drawn at random."""
    stratum = sample.stratum[keep]
    whole = [h for h, s in enumerate(sample.strata) if s.whole]
    groups: list[IntArray] = []
    pooled = np.flatnonzero(np.isin(stratum, whole)).astype(np.int64)
    if pooled.size:
        groups.append(pooled)
    for h, item in enumerate(sample.strata):
        if item.whole:
            continue
        members = np.flatnonzero(stratum == h).astype(np.int64)
        if members.size:
            groups.append(members)
    return groups


def weighted_paired_bootstrap(
    sample: TargetedSample,
    base: FloatArray,
    other: FloatArray,
    *,
    outcome: str,
    label: str,
    statistics: Sequence[str | float] = ("mean",),
    resamples: int = BOOTSTRAP_RESAMPLES,
    level: float = LEVEL,
) -> tuple[PairedContinuous, ...]:
    """Weighted paired bootstrap of the difference of statistics (``"mean"`` and quantile
    levels) of a continuous outcome on the sampled paths; paths where the outcome is NaN in
    either arm are left out. The resampling stream is ``bootstrap.<label>``.

    Raises:
        WeightedError: If the values do not match the sample.
        PairedError: If the label is invalid or fewer than two resamples are asked.
    """
    x = _values(sample, base)
    y = _values(sample, other)
    if resamples < 2:
        raise PairedError("at least two resamples")
    keep = np.isfinite(x) & np.isfinite(y)
    xb, yo, wk = x[keep], y[keep], sample.weights[keep]
    n = int(xb.shape[0])
    weighted = not sample.census
    names = ["mean" if s == "mean" else f"quantile:{float(s)!r}" for s in statistics]
    if n < 2:
        return tuple(
            PairedContinuous(
                outcome,
                name,
                n,
                math.nan,
                math.nan,
                math.nan,
                math.nan,
                math.nan,
                math.nan,
                resamples,
                label,
                weighted,
                "fewer than two paths in both arms",
                precision_of(math.nan, math.nan, math.nan),
            )
            for name in names
        )
    exact = _exact_weight(sample, keep)
    total = float(exact)
    thresholds = {
        name: _threshold(float(s), exact)
        for s, name in zip(statistics, names, strict=True)
        if s != "mean"
    }
    groups = _groups(sample, keep)
    generator = bootstrap_generator(label)
    draws = {name: np.empty(resamples) for name in names}
    difference = yo - xb
    chunk = max(1, min(resamples, BOOTSTRAP_CHUNK_VALUES // n))
    done = 0
    while done < resamples:
        k = min(chunk, resamples - done)
        rows = slice(done, done + k)
        index = np.concatenate(
            [g[generator.integers(0, g.shape[0], size=(k, g.shape[0]))] for g in groups],
            axis=1,
        )
        weights = wk[index]
        if "mean" in names:
            draws["mean"][rows] = (weights * difference[index]).sum(axis=1) / weights.sum(axis=1)
        for name, threshold in thresholds.items():
            draws[name][rows] = _row_quantiles(
                yo[index], weights, threshold, total
            ) - _row_quantiles(xb[index], weights, threshold, total)
        done += k
    tail = (1.0 - level) / 2.0
    low_rank = quantile_rank(tail, resamples)
    high_rank = quantile_rank(1.0 - tail, resamples)
    out: list[PairedContinuous] = []
    for statistic, name in zip(statistics, names, strict=True):
        if statistic == "mean":
            base_value = float((wk * xb).sum() / wk.sum())
            other_value = float((wk * yo).sum() / wk.sum())
        else:
            threshold = thresholds[name]
            base_value = float(_row_quantiles(xb[None, :], wk[None, :], threshold, total)[0])
            other_value = float(_row_quantiles(yo[None, :], wk[None, :], threshold, total)[0])
        ordered = np.sort(draws[name])
        lower = float(ordered[low_rank - 1])
        upper = float(ordered[high_rank - 1])
        out.append(
            PairedContinuous(
                outcome=outcome,
                statistic=name,
                n_pairs=n,
                base_value=base_value,
                other_value=other_value,
                difference=other_value - base_value,
                lower=lower,
                upper=upper,
                standard_error=float(np.std(draws[name], ddof=1)),
                resamples=resamples,
                label=label,
                weighted=weighted,
                reason=None,
                precision=precision_of(other_value - base_value, lower, upper),
            )
        )
    return tuple(out)


# Difference estimator ------------------------------------------------------------------------


def remainder_bound(
    population: int, remainder: int, sampled: int, level: float = REMAINDER_LEVEL
) -> float:
    """One-sided bound ``(N_r / N) (1 - (1 - level)^(1 / n_r))`` on the contribution of the
    unsampled part of a stratum of ``N_r`` paths, ``n_r`` of them sampled at random with no
    change observed, to a change in incidence over ``N`` paths.

    Raises:
        WeightedError: If the counts are inconsistent.
    """
    if not (1 <= sampled <= remainder <= population):
        raise WeightedError("1 <= sampled <= remainder <= population")
    return (remainder / population) * (1.0 - float((1.0 - level) ** (1.0 / sampled)))


def weighted_sign_test(strata: Sequence[tuple[Fraction, int, int]]) -> float:
    """Two-sided exact sign-flip test of the design-weighted paired change.

    Each stratum is ``(w_h, a_h, b_h)``: the exact weight of its sampled paths and its
    discordant pairs with the event in the changed arm only (``a_h``) and in the reference
    arm only (``b_h``). The statistic is ``T = sum_h w_h (a_h - b_h)``. Under the null
    hypothesis that the arms are exchangeable on every sampled path each discordant sign is
    +1 or -1 with probability 1/2 independently, so ``T* = sum_h w_h (2 A_h - k_h)`` with
    ``A_h ~ Binomial(k_h, 1/2)``; the p-value is ``P(|T*| >= |T|)``, computed exactly on the
    integer lattice of the weights. With one weight it is ``mcnemar_exact``; 1 with no
    discordant pair.

    Raises:
        WeightedError: If a weight is not positive or a count is negative.
    """
    items = [(Fraction(w), int(a), int(b)) for w, a, b in strata]
    if any(w <= 0 or a < 0 or b < 0 for w, a, b in items):
        raise WeightedError("weights are positive and discordant counts non-negative")
    items = [item for item in items if item[1] + item[2] > 0]
    if not items:
        return 1.0
    if len({w for w, _, _ in items}) == 1:
        return mcnemar_exact(sum(a for _, a, _ in items), sum(b for _, _, b in items))
    scale = math.lcm(*(w.denominator for w, _, _ in items))
    values = np.zeros(1, dtype=np.int64)
    probabilities = np.ones(1, dtype=np.float64)
    observed = 0
    for weight, a, b in items:
        k = a + b
        step = int(weight * scale)
        observed += step * (a - b)
        own = step * (2 * np.arange(k + 1, dtype=np.int64) - k)
        mass = stats.binom.pmf(np.arange(k + 1), k, 0.5)
        values, inverse = np.unique((values[:, None] + own[None, :]).ravel(), return_inverse=True)
        probabilities = np.bincount(
            inverse, weights=(probabilities[:, None] * mass[None, :]).ravel()
        )
    tail = float(probabilities[np.abs(values) >= abs(observed)].sum())
    return min(1.0, tail)


@dataclass(frozen=True, slots=True)
class StratumChange:
    """Changes of a binary outcome in one stratum.

    Attributes:
        name: Stratum.
        population: ``N_h``.
        sampled: ``n_h``.
        whole: True when taken whole.
        remainder: True for the stratum drawn from the rest of the cell.
        pairs: Sampled paths with a financial status in both arms.
        to_event: Paths with the event in the changed arm only.
        from_event: Paths with the event in the reference arm only.
        bound: One-sided 95% bound on the contribution of the stratum's unsampled paths
            when none of its sampled paths changes; None for a stratum taken whole or one
            with a change.
        weight: Weight ``N_h / n_h`` of each of its sampled paths.
    """

    name: str
    population: int
    sampled: int
    whole: bool
    remainder: bool
    pairs: int
    to_event: int
    from_event: int
    bound: float | None
    weight: float


@dataclass(frozen=True, slots=True)
class TargetedBinary:
    """Change of a binary outcome from the reference in a targeted paired sample.

    Attributes:
        outcome: ``failure``, ``economic_failure`` or ``numerical_failure``.
        reference: Reference incidence over the financial paths of the whole cell.
        sampled_pairs: Sampled paths with a financial status in both arms.
        excluded: Sampled paths with a non-financial status in either arm.
        both: Sampled paths with the event in both arms.
        other_only: Sampled paths with the event in the changed arm only.
        base_only: Sampled paths with the event in the reference arm only.
        change: Weighted mean of the per-path change (difference estimator).
        other_rate: Reference incidence plus the change.
        design_variance: Stratified variance of the change with the finite-population
            correction.
        simulation_variance: Monte Carlo variance of the full-cell change.
        standard_error: Square root of their sum.
        lower: Lower limit of the two-sided interval of the change.
        upper: Upper limit.
        interval_method: ``design_and_simulation_normal``, or the plain paired method for a
            census.
        design_lower: Lower limit of the normal interval on the design variance alone;
            None for a census.
        design_upper: Its upper limit.
        variance_note: ``VARIANCE_NOTE`` for a sample; None for a census.
        p_value: Exact two-sided sign-flip test of the design-weighted change.
        test_method: ``exact_sign_flip_design_weighted``.
        precision: Half-width against the paired-difference target.
        remainder_bound: One-sided 95% bound on the contribution of the unsampled
            remainder when none of its sampled paths changes; None otherwise.
        target_met_with_remainder: Whether the half-width plus that bound meets the target;
            None without a bound.
        remainder_changes: Sampled paths of the remainder whose outcome changed.
        subsampled_changes: Sampled paths of the other strata sampled with equal
            probability (a capped stratum) whose outcome changed.
        escalation_rule: Whether the design carries the escalation rule.
        escalation: True when the design carries the rule and a path of the remainder
            changed.
        strata: Changes by stratum.
        statement: Plain statement of the estimate and what it is conditional on.
        wording: "no failure observed" when no sampled path has the event in either arm.
    """

    outcome: str
    reference: Proportion | None
    sampled_pairs: int
    excluded: int
    both: int
    other_only: int
    base_only: int
    change: float
    other_rate: float | None
    design_variance: float
    simulation_variance: float
    standard_error: float
    lower: float
    upper: float
    interval_method: str
    design_lower: float | None
    design_upper: float | None
    variance_note: str | None
    p_value: float
    test_method: str
    precision: Precision
    remainder_bound: float | None
    target_met_with_remainder: bool | None
    remainder_changes: int
    subsampled_changes: int
    escalation_rule: bool
    escalation: bool
    strata: tuple[StratumChange, ...]
    statement: str
    wording: str | None


def targeted_binary(
    sample: TargetedSample,
    reference: SummaryArray,
    other: SummaryArray,
    outcome: str = "failure",
    level: float = LEVEL,
    *,
    escalate: bool = False,
) -> TargetedBinary:
    """Difference estimator of the change of a binary outcome from the reference: the
    reference arm on every path of the cell, the changed arm on the sampled paths.
    ``escalate`` states whether the design carries the escalation rule.

    Raises:
        WeightedError: If the arms do not cover the sample or no sampled pair is financial.
    """
    full = check_summary(reference)
    if full.shape[0] != sample.population:
        raise WeightedError("the reference arm holds every path of the cell")
    y_full = binary_outcome(full, outcome)
    base = binary_outcome(sampled_rows(full, sample), outcome)
    changed = binary_outcome(sampled_rows(other, sample), outcome)
    keep = np.isfinite(base) & np.isfinite(changed)
    n = int(np.count_nonzero(keep))
    if n == 0:
        raise WeightedError("no sampled path has a financial status in both arms")
    yb, yo = base[keep], changed[keep]
    both = int(np.count_nonzero((yb == 1.0) & (yo == 1.0)))
    other_only = int(np.count_nonzero((yb == 0.0) & (yo == 1.0)))
    base_only = int(np.count_nonzero((yb == 1.0) & (yo == 0.0)))
    neither = n - both - other_only - base_only
    d = np.where(keep, changed - base, np.nan)
    m = _moments(sample, d)
    mean, design, simulation, error = m.mean, m.design, m.simulation, m.standard_error
    design_lower: float | None = None
    design_upper: float | None = None
    if sample.census:
        lower, upper = newcombe_interval(both, other_only, base_only, neither, level)
        method = NEWCOMBE
    else:
        lower, upper = _normal(mean, error, level)
        method = DESIGN_AND_SIMULATION
        design_lower, design_upper = _normal(mean, math.sqrt(design), level)
    financial = np.isfinite(y_full)
    events_full = int(np.count_nonzero(y_full[financial] == 1.0))
    trials_full = int(np.count_nonzero(financial))
    reference_rate = (
        proportion(events_full, trials_full, level, zero_wording=NO_FAILURE_OBSERVED)
        if trials_full
        else None
    )
    strata: list[StratumChange] = []
    remainder_changes = subsampled_changes = 0
    bound: float | None = None
    signs: list[tuple[Fraction, int, int]] = []
    for h, item in enumerate(sample.strata):
        members = (sample.stratum == h) & keep
        to_event = int(np.count_nonzero(members & (changed == 1.0) & (base == 0.0)))
        from_event = int(np.count_nonzero(members & (changed == 0.0) & (base == 1.0)))
        signs.append((item.weight, to_event, from_event))
        unchanged = to_event + from_event == 0
        own = (
            remainder_bound(sample.population, item.population, item.sampled)
            if unchanged and not item.whole
            else None
        )
        if item.remainder:
            bound = own
            remainder_changes += to_event + from_event
        elif not item.whole:
            subsampled_changes += to_event + from_event
        strata.append(
            StratumChange(
                item.name,
                item.population,
                item.sampled,
                item.whole,
                item.remainder,
                int(np.count_nonzero(members)),
                to_event,
                from_event,
                own,
                float(item.weight),
            )
        )
    precision = precision_of(
        mean, lower, upper, target=paired_target(mean), target_rule=PAIRED_TARGET_RULE
    )
    with_remainder = (
        None
        if bound is None or precision.target is None
        else bool(
            math.isfinite(precision.half_width) and precision.half_width + bound <= precision.target
        )
    )
    statement = precision.statement
    if bound is not None:
        statement += (
            f"; no sampled path of the remainder changed: the unsampled remainder could "
            f"contribute at most {bound:.6g} (one-sided {REMAINDER_LEVEL:.0%})"
        )
        if with_remainder is False:
            statement += (
                f"; with that bound added the half-width is "
                f"{precision.half_width + bound:.6g}: target not met once the remainder "
                "bound is included"
            )
        statement += ". " + CONDITIONAL_NOTE
    if subsampled_changes:
        statement += (
            f"; {subsampled_changes} sampled path(s) of a stratum sampled with equal "
            "probability (not the remainder) changed"
        )
    if remainder_changes:
        statement += f"; {remainder_changes} sampled path(s) of the remainder changed. " + (
            ESCALATION_NOTE if escalate else NO_ESCALATION_NOTE
        )
    return TargetedBinary(
        outcome=outcome,
        reference=reference_rate,
        sampled_pairs=n,
        excluded=sample.size - n,
        both=both,
        other_only=other_only,
        base_only=base_only,
        change=mean,
        other_rate=None if reference_rate is None else reference_rate.estimate + mean,
        design_variance=design,
        simulation_variance=simulation,
        standard_error=error,
        lower=lower,
        upper=upper,
        interval_method=method,
        design_lower=design_lower,
        design_upper=design_upper,
        variance_note=None if sample.census else VARIANCE_NOTE,
        p_value=weighted_sign_test(signs),
        test_method=WEIGHTED_SIGN_FLIP,
        precision=precision,
        remainder_bound=bound,
        target_met_with_remainder=with_remainder,
        remainder_changes=remainder_changes,
        subsampled_changes=subsampled_changes,
        escalation_rule=escalate,
        escalation=escalate and remainder_changes > 0,
        strata=tuple(strata),
        statement=statement,
        wording=NO_FAILURE_OBSERVED if both + other_only + base_only == 0 else None,
    )


# Computational statuses ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ComputationalShare:
    """Paths of a targeted sample with a non-financial status.

    Attributes:
        paths: Sampled paths.
        computational: Of which with a non-financial status.
        raw_share: ``computational / paths``.
        weighted_share: Their share on the design weights.
        exact_upper: Clopper-Pearson upper limit of the raw share (one-sided at zero).
        limit: Largest share of a verified cell.
        verified: False when the weighted share exceeds the limit and more than one path
            is affected; a single path is reported with its bound and does not by itself
            void the cell.
        status: ``reported`` or ``NOT VERIFIED``.
    """

    paths: int
    computational: int
    raw_share: float
    weighted_share: float
    exact_upper: float
    limit: float
    verified: bool
    status: str


def computational_share(sample: TargetedSample, summary: SummaryArray) -> ComputationalShare:
    """Share of sampled paths with a non-financial status, raw and on the design weights.

    Raises:
        WeightedError: If a sampled path is missing from the summary.
    """
    rows = sampled_rows(summary, sample)
    mask = computational_mask(rows)
    count = int(np.count_nonzero(mask))
    weights = sample.weights
    weighted = float(weights[mask].sum() / weights.sum())
    verified = not (weighted > COMPUTATIONAL_SHARE_LIMIT and count > 1)
    return ComputationalShare(
        paths=sample.size,
        computational=count,
        raw_share=count / sample.size,
        weighted_share=weighted,
        exact_upper=proportion(count, sample.size).upper,
        limit=COMPUTATIONAL_SHARE_LIMIT,
        verified=verified,
        status=REPORTED if verified else NOT_VERIFIED,
    )


# Targeted contrast ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TargetedContrast:
    """Comparison of a changed arm with the reference on a targeted paired sample.

    Attributes:
        base: Key of the reference cell.
        other: Key of the changed cell.
        design: The sample design.
        binary: Change of contractual, economically significant and numerical-scale failure.
        continuous: Weighted paired bootstrap of the continuous outcomes.
        computational: Non-financial statuses of the changed arm, raw and weighted.
        reference_computational: Non-financial statuses of the reference over the cell.
        disclosure: Forecast disclosure when the rolling-horizon policy is compared.
        status: ``reported`` or ``NOT VERIFIED``.
    """

    base: str
    other: str
    design: Mapping[str, object]
    binary: tuple[TargetedBinary, ...]
    continuous: tuple[PairedContinuous, ...]
    computational: ComputationalShare
    reference_computational: int
    disclosure: str | None
    status: str

    def as_record(self) -> dict[str, object]:
        """Plain-data record, marked ``kind: targeted``."""
        record = plain_record(self)
        record["kind"] = "targeted"
        return record


def targeted_compare(
    base_cell: Cell,
    other_cell: Cell,
    sample: TargetedSample,
    reference: SummaryArray,
    other: SummaryArray,
    *,
    opening_nav: float,
    resamples: int = BOOTSTRAP_RESAMPLES,
    quantile_levels: Sequence[float] = COMPARISON_QUANTILES,
    escalate: bool = False,
) -> TargetedContrast:
    """Targeted paired comparison: the three failure outcomes by the difference estimator,
    and every continuous outcome of ``paired.continuous_outcomes`` (means; for the minimum
    headroom also the quantiles at ``quantile_levels``) by the weighted paired bootstrap.
    ``escalate`` states whether the design carries the escalation rule.

    Raises:
        WeightedError: As ``targeted_binary``.
        PairedError: If the opening NAV is not positive.
    """
    full = check_summary(reference)
    base_rows = sampled_rows(full, sample)
    other_rows = sampled_rows(other, sample)
    binary = tuple(
        targeted_binary(sample, full, other, o, escalate=escalate) for o in BINARY_OUTCOMES
    )
    values_base = continuous_outcomes(base_rows, opening_nav)
    values_other = continuous_outcomes(other_rows, opening_nav)
    continuous: list[PairedContinuous] = []
    for outcome, x in values_base.items():
        statistics: tuple[str | float, ...] = ("mean",)
        if outcome == "min_headroom":
            statistics = ("mean", *quantile_levels)
        continuous.extend(
            weighted_paired_bootstrap(
                sample,
                x,
                values_other[outcome],
                outcome=outcome,
                label=f"targeted.{base_cell.short_hash}.{other_cell.short_hash}.{outcome}",
                statistics=statistics,
                resamples=resamples,
            )
        )
    share = computational_share(sample, other)
    return TargetedContrast(
        base=base_cell.key,
        other=other_cell.key,
        design=sample.as_record(),
        binary=binary,
        continuous=tuple(continuous),
        computational=share,
        reference_computational=int(np.count_nonzero(computational_mask(full))),
        disclosure=comparison_disclosure(base_cell, other_cell),
        status=share.status,
    )


# Reweighting ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Reweighted:
    """A self-normalised estimate under one set of path weights.

    Attributes:
        estimate: ``sum F y / sum F`` over the paths where the outcome is defined.
        effective_sample_size: Kish ``(sum F)^2 / sum F^2`` over those paths.
        included: Paths included.
    """

    estimate: float
    effective_sample_size: float
    included: int


def reweighted_mean(values: FloatArray, weights: FloatArray) -> Reweighted:
    """Self-normalised mean of a per-path outcome (NaN where undefined) under per-path
    weights, with the Kish effective sample size.

    Raises:
        WeightedError: If the shapes differ, a weight is negative or not finite, or the
            included weights sum to zero.
    """
    y = np.asarray(values, dtype=np.float64)
    f = np.asarray(weights, dtype=np.float64)
    if y.shape != f.shape or y.ndim != 1:
        raise WeightedError("one weight per path")
    if not np.all(np.isfinite(f)) or np.any(f < 0.0):
        raise WeightedError("weights are finite and non-negative")
    keep = np.isfinite(y)
    fk, yk = f[keep], y[keep]
    total = float(fk.sum())
    if not total > 0.0:
        raise WeightedError("the included weights sum to zero")
    return Reweighted(
        float((fk * yk).sum()) / total, total * total / float((fk * fk).sum()), int(keep.sum())
    )


def reweighted_quantile(values: FloatArray, weights: FloatArray, level: float) -> Reweighted:
    """Weighted quantile of a per-path outcome under per-path weights: the smallest value
    whose cumulative weight reaches ``level`` times the total weight.

    Raises:
        WeightedError: As ``reweighted_mean``, or for a level outside (0, 1).
    """
    base = reweighted_mean(values, weights)
    y = np.asarray(values, dtype=np.float64)
    f = np.asarray(weights, dtype=np.float64)
    keep = np.isfinite(y)
    total = float(f[keep].sum())
    if not (math.isfinite(level) and 0.0 < level < 1.0):
        raise WeightedError(f"a quantile level is in (0, 1), got {level!r}")
    value = float(_row_quantiles(y[keep][None, :], f[keep][None, :], level * total, total)[0])
    return Reweighted(value, base.effective_sample_size, base.included)


__all__ = [
    "CONDITIONAL_NOTE",
    "DESIGN_AND_SIMULATION",
    "EFFECTIVE_CLOPPER_PEARSON",
    "ESCALATION_NOTE",
    "NO_ESCALATION_NOTE",
    "REMAINDER_LEVEL",
    "VARIANCE_NOTE",
    "WEIGHTED_SIGN_FLIP",
    "ComputationalShare",
    "Reweighted",
    "StratifiedEstimate",
    "Stratum",
    "StratumChange",
    "StratumEstimate",
    "TargetedBinary",
    "TargetedContrast",
    "TargetedSample",
    "WeightedError",
    "WeightedIncidence",
    "census_sample",
    "computational_share",
    "remainder_bound",
    "reweighted_mean",
    "reweighted_quantile",
    "sampled_rows",
    "targeted_binary",
    "targeted_compare",
    "targeted_sample",
    "weighted_incidence",
    "weighted_mean",
    "weighted_paired_bootstrap",
    "weighted_quantile",
    "weighted_sign_test",
    "weighted_total",
]
