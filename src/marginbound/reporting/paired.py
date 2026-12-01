"""Paired comparisons of two cells on identical paths.

Two cells of a contrast are run on the same path identifiers, hence on identical market
paths and default thresholds, and are compared path by path on the common prefix of their
final paths ``[0, min N)``. A path with a non-financial status in either arm is excluded
and the comparison is bounded by setting each unknown outcome to the value that lowers,
then raises, the difference.

* **Binary outcomes** (contractual failure, and separately numerical-scale and
  economically significant failure): the paired difference ``other - base`` with the
  exact two-sided McNemar test on the discordant pairs and the Newcombe hybrid score
  interval for a difference of paired proportions (Newcombe 1998, method 10). When both
  arms carry the weights ``F_n`` of the conditional-on-default design the difference is
  that of the self-normalised weighted means, with a delete-one-batch jackknife interval;
  the exact test is then the sign test of the unweighted discordant pairs, valid for the
  null hypothesis that the two arms are exchangeable on every path. The precision target
  of a paired difference in incidence, a half-width of at most the larger of 0.5
  percentage points and 10% of the absolute difference, is checked; an unmet target is
  stated with the half-width achieved.
* **Continuous outcomes**: the paired bootstrap, resampling paths with replacement and
  both arms together, with a fixed seed: the resampling stream is a keyed stream of
  ``marginbound.market.streams`` named after the contrast and the outcome, so a result
  never depends on the order or grouping in which comparisons are run. The interval is
  the two-sided percentile interval. Its half-width and ratio to the estimate are
  reported; no target applies.
* **Multiplicity.** Where many contrasts are reported together their number is stated;
  intervals are marginal and not described as jointly valid. Exact-test p-values are also
  given Holm-adjusted across the family.
* **Forecast treatment.** Every comparison that includes the optimised (rolling-horizon)
  policy carries ``FORECAST_DISCLOSURE``.

The module also holds the path-for-path comparison of the first-order sizing model with
the event engine on the same market paths.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import stats

from marginbound.counterparty.estimators import batch_sums, jackknife
from marginbound.counterparty.exposure import quantile_rank
from marginbound.market.paths import MarketPaths
from marginbound.market.streams import PRODUCTION, ROOT_SEED, stream_key
from marginbound.reporting.estimate import (
    LEVEL,
    NO_FAILURE_OBSERVED,
    PAIRED_TARGET_RULE,
    RESOLUTION_NOTE,
    Precision,
    Proportion,
    default_weights,
    paired_target,
    plain_record,
    precision_of,
    proportion,
    total_cost,
    wilson_interval,
    zero_event_bound,
)
from marginbound.simulation.records import PathStatus
from marginbound.sizing.funding import FundingScenario
from marginbound.sizing.model import PathOutcomes, Policy, run_model
from marginbound.sizing.paths import DEFAULT_NODES
from marginbound.sizing.paths import MarketPaths as SizingMarketPaths
from marginbound.sizing.sensitivities import SizingBook
from marginbound.stress.cells import OPTIMISED_POLICY, Cell, Contrast
from marginbound.stress.summary import (
    STATUS_CODES,
    SummaryArray,
    check_summary,
    economic_failure_mask,
    failure_mask,
    financial_mask,
    numerical_failure_mask,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

FORECAST_DISCLOSURE: Final = (
    "The rolling-horizon policy's planning inputs count known coupons and cash released "
    "earlier as inflows; the projections of the rule policies do not count them."
)
"""Disclosure attached to every comparison that includes the optimised policy."""
BOOTSTRAP_RESAMPLES: Final = 2_000
"""Resamples of the paired bootstrap."""
BOOTSTRAP_SOURCE: Final = "bootstrap"
"""Prefix of the stream source of a bootstrap."""
BOOTSTRAP_CHUNK_VALUES: Final = 4_000_000
"""Resampled values held at once by the bootstrap."""
PAIRED_BATCHES: Final = 100
"""Batches of the jackknife standard error of a weighted paired difference."""
COMPARISON_QUANTILES: Final = (0.01, 0.05, 0.5)
"""Quantile levels of the daily minimum headroom compared between arms."""
BINARY_OUTCOMES: Final = ("failure", "economic_failure", "numerical_failure")
"""Binary outcomes compared: contractual failure and its two kinds."""
NEWCOMBE: Final = "newcombe_hybrid_score"
JACKKNIFE: Final = "batched_jackknife_normal"
MULTIPLICITY_NOTE: Final = (
    "{m} contrasts are reported together; each interval is a marginal two-sided 95% "
    "interval and the intervals are not jointly valid. Exact-test p-values are also given "
    "Holm-adjusted across the {m} contrasts."
)


class PairedError(ValueError):
    """Raised when two arms cannot be compared."""


# Alignment -----------------------------------------------------------------------------------


def common_prefix(base: SummaryArray, other: SummaryArray) -> tuple[SummaryArray, SummaryArray]:
    """The two arms on their common prefix of paths ``[0, min N)``.

    Raises:
        PairedError: If an arm is empty or the arms differ in path identifiers.
    """
    first = check_summary(base)
    second = check_summary(other)
    n = min(int(first.shape[0]), int(second.shape[0]))
    if n == 0:
        raise PairedError("both arms hold paths")
    first, second = first[:n], second[:n]
    if not np.array_equal(first["path_id"], second["path_id"]):
        raise PairedError("the arms are not on identical paths")
    if n > 1 and np.any(np.diff(first["path_id"]) <= 0):
        raise PairedError("paths are in increasing identifier order")
    return first, second


def comparison_disclosure(*cells: Cell) -> str | None:
    """``FORECAST_DISCLOSURE`` when any cell runs the optimised policy; None otherwise."""
    return FORECAST_DISCLOSURE if any(c.policy == OPTIMISED_POLICY for c in cells) else None


# Exact test and interval ---------------------------------------------------------------------


def mcnemar_exact(other_only: int, base_only: int) -> float:
    """Two-sided exact McNemar p-value: ``min(1, 2 P(X <= min(b, c)))`` with
    ``X ~ Binomial(b + c, 1/2)``; 1 with no discordant pair.

    Raises:
        PairedError: If a count is negative.
    """
    if other_only < 0 or base_only < 0:
        raise PairedError("discordant counts are non-negative")
    total = other_only + base_only
    if total == 0:
        return 1.0
    tail = float(stats.binom.cdf(min(other_only, base_only), total, 0.5))
    return min(1.0, 2.0 * tail)


def newcombe_interval(
    both: int, other_only: int, base_only: int, neither: int, level: float = LEVEL
) -> tuple[float, float]:
    """Newcombe's hybrid score interval (method 10) for ``p_other - p_base`` on paired
    binary data, from the Wilson intervals of the two marginal proportions and the phi
    coefficient of the 2x2 table.

    Raises:
        PairedError: If a count is negative or there is no pair.
    """
    counts = (both, other_only, base_only, neither)
    if any(c < 0 for c in counts):
        raise PairedError("cell counts are non-negative")
    n = sum(counts)
    if n == 0:
        raise PairedError("an interval needs at least one pair")
    p1 = (both + other_only) / n
    p2 = (both + base_only) / n
    l1, u1 = wilson_interval(both + other_only, n, level)
    l2, u2 = wilson_interval(both + base_only, n, level)
    product = float(
        (both + other_only) * (base_only + neither) * (both + base_only) * (other_only + neither)
    )
    phi = 0.0 if product == 0.0 else (both * neither - other_only * base_only) / math.sqrt(product)
    theta = p1 - p2
    delta = math.sqrt(max((p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0.0))
    epsilon = math.sqrt(
        max((u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0.0)
    )
    return max(theta - delta, -1.0), min(theta + epsilon, 1.0)


def holm_adjusted(p_values: Sequence[float]) -> tuple[float, ...]:
    """Holm step-down adjusted p-values, in the order given."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return tuple(adjusted)


# Binary comparison ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PairedBinary:
    """Paired difference ``other - base`` of a binary outcome.

    Attributes:
        outcome: The outcome.
        n_pairs: Paths with a financial status in both arms.
        excluded: Paths with a non-financial status in either arm.
        both: Paths with the outcome in both arms.
        other_only: Paths with the outcome in the other arm only.
        base_only: Paths with the outcome in the base arm only.
        neither: Paths with the outcome in neither arm.
        base_rate: Incidence in the base arm (weighted when the design is weighted).
        other_rate: Incidence in the other arm.
        difference: ``other_rate - base_rate``.
        lower: Lower limit of the two-sided interval.
        upper: Upper limit.
        interval_method: ``newcombe_hybrid_score`` or ``batched_jackknife_normal``.
        p_value: Two-sided exact McNemar p-value on the unweighted discordant pairs.
        standard_error: Jackknife standard error (weighted design); NaN otherwise.
        half_width: Half the interval's width.
        precision_target: Largest half-width targeted: the larger of 0.5 percentage points
            and 10% of the absolute difference.
        target_met: True when the half-width is at most the target.
        precision: Half-width, its ratio to the difference, the target and its statement.
        bound_low: Difference with every unknown outcome set to lower it, over all paths.
        bound_high: The same, set to raise it.
        weighted: True for the weighted conditional-on-default design.
        effective_sample_size: ``(sum F)^2 / sum F^2`` of the other arm (weighted only).
        market_selection: Weighted less unweighted base incidence, when both arms carry
            the same weights; None otherwise.
        wording: "no failure observed" when neither arm has an event.
        resolution_bound: One-sided 95% zero-event bound at the number of pairs.
        resolution_note: ``RESOLUTION_NOTE`` when both rates lie below that bound; None
            otherwise.
    """

    outcome: str
    n_pairs: int
    excluded: int
    both: int
    other_only: int
    base_only: int
    neither: int
    base_rate: float
    other_rate: float
    difference: float
    lower: float
    upper: float
    interval_method: str
    p_value: float
    standard_error: float
    half_width: float
    precision_target: float
    target_met: bool
    bound_low: float | None
    bound_high: float | None
    weighted: bool
    effective_sample_size: float | None
    market_selection: float | None
    wording: str | None
    precision: Precision
    resolution_bound: float
    resolution_note: str | None


def _outcome_mask(array: SummaryArray, outcome: str) -> BoolArray:
    if outcome == "failure":
        return failure_mask(array)
    if outcome == "economic_failure":
        return economic_failure_mask(array)
    if outcome == "numerical_failure":
        return numerical_failure_mask(array)
    raise PairedError(f"unknown binary outcome {outcome!r}")


def binary_outcome(array: SummaryArray, outcome: str) -> FloatArray:
    """Indicator of a binary outcome per path: 1 or 0, NaN for a non-financial status."""
    values: FloatArray = np.where(
        financial_mask(array), _outcome_mask(array, outcome).astype(np.float64), np.nan
    )
    return values


def _weighted_difference(
    w_base: FloatArray, y_base: FloatArray, w_other: FloatArray, y_other: FloatArray
) -> tuple[float, float, float, float]:
    n = int(w_base.shape[0])
    sums = batch_sums(
        np.stack((w_base, w_base * y_base, w_other, w_other * y_other), axis=1),
        min(PAIRED_BATCHES, n),
    )

    def statistic(totals: FloatArray) -> FloatArray:
        with np.errstate(invalid="ignore", divide="ignore"):
            result: FloatArray = totals[:, 3] / totals[:, 2] - totals[:, 1] / totals[:, 0]
        return result

    estimate, error = jackknife(sums, statistic)
    total = sums.sum(axis=0)
    return estimate, error, float(total[1] / total[0]), float(total[3] / total[2])


def _bounds(
    y_base: FloatArray, y_other: FloatArray, w_base: FloatArray, w_other: FloatArray
) -> tuple[float | None, float | None]:
    if not (np.all(np.isfinite(w_base)) and np.all(np.isfinite(w_other))):
        return None, None
    base_low = np.where(np.isfinite(y_base), y_base, 0.0)
    base_high = np.where(np.isfinite(y_base), y_base, 1.0)
    other_low = np.where(np.isfinite(y_other), y_other, 0.0)
    other_high = np.where(np.isfinite(y_other), y_other, 1.0)
    sb, so = float(w_base.sum()), float(w_other.sum())
    if not (sb > 0.0 and so > 0.0):
        return None, None
    low = float(np.sum(w_other * other_low)) / so - float(np.sum(w_base * base_high)) / sb
    high = float(np.sum(w_other * other_high)) / so - float(np.sum(w_base * base_low)) / sb
    return low, high


def paired_binary(
    base: SummaryArray,
    other: SummaryArray,
    outcome: str = "failure",
    *,
    level: float = LEVEL,
) -> PairedBinary:
    """Paired difference of a binary outcome between two arms on their common paths.

    Raises:
        PairedError: If the arms are not on identical paths, one arm carries weights and
            the other does not, or no path has a financial status in both arms.
    """
    first, second = common_prefix(base, other)
    y_base = binary_outcome(first, outcome)
    y_other = binary_outcome(second, outcome)
    w_base = default_weights(first)
    w_other = default_weights(second)
    if (w_base is None) != (w_other is None):
        raise PairedError("both arms or neither carry design weights")
    keep = np.isfinite(y_base) & np.isfinite(y_other)
    n = int(np.count_nonzero(keep))
    if n == 0:
        raise PairedError("no path has a financial status in both arms")
    yb, yo = y_base[keep], y_other[keep]
    both = int(np.count_nonzero((yb == 1.0) & (yo == 1.0)))
    other_only = int(np.count_nonzero((yb == 0.0) & (yo == 1.0)))
    base_only = int(np.count_nonzero((yb == 1.0) & (yo == 0.0)))
    neither = n - both - other_only - base_only
    p_value = mcnemar_exact(other_only, base_only)
    ones = np.ones(first.shape[0])
    if w_base is None or w_other is None:
        difference = (other_only - base_only) / n
        lower, upper = newcombe_interval(both, other_only, base_only, neither, level)
        base_rate = (both + base_only) / n
        other_rate = (both + other_only) / n
        error = math.nan
        method = NEWCOMBE
        ess: float | None = None
        selection: float | None = None
        b_low, b_high = _bounds(y_base, y_other, ones, ones)
    else:
        wb, wo = w_base[keep], w_other[keep]
        if n < 2:
            raise PairedError("a weighted comparison needs at least two pairs")
        difference, error, base_rate, other_rate = _weighted_difference(wb, yb, wo, yo)
        half = float(stats.norm.ppf(0.5 + level / 2.0)) * error
        lower, upper = difference - half, difference + half
        method = JACKKNIFE
        ess = float(wo.sum()) ** 2 / float(np.sum(wo * wo))
        selection = base_rate - float(yb.mean()) if np.array_equal(w_base, w_other) else None
        b_low, b_high = _bounds(y_base, y_other, w_base, w_other)
    half_width = (upper - lower) / 2.0
    target = paired_target(difference)
    precision = precision_of(
        difference, lower, upper, target=target, target_rule=PAIRED_TARGET_RULE
    )
    resolution = zero_event_bound(n)
    return PairedBinary(
        outcome=outcome,
        n_pairs=n,
        excluded=int(first.shape[0]) - n,
        both=both,
        other_only=other_only,
        base_only=base_only,
        neither=neither,
        base_rate=base_rate,
        other_rate=other_rate,
        difference=difference,
        lower=lower,
        upper=upper,
        interval_method=method,
        p_value=p_value,
        standard_error=error,
        half_width=half_width,
        precision_target=target,
        target_met=bool(precision.target_met),
        bound_low=b_low,
        bound_high=b_high,
        weighted=w_base is not None,
        effective_sample_size=ess,
        market_selection=selection,
        wording=NO_FAILURE_OBSERVED if both + other_only + base_only == 0 else None,
        precision=precision,
        resolution_bound=resolution,
        resolution_note=(RESOLUTION_NOTE if max(base_rate, other_rate) < resolution else None),
    )


# Paired bootstrap ----------------------------------------------------------------------------


_LABEL = re.compile(r"[a-z0-9][a-z0-9_.:-]*")


def bootstrap_generator(label: str, *, root_seed: int = ROOT_SEED) -> np.random.Generator:
    """Generator of the paired bootstrap named ``label``: Philox keyed by the stream key of
    ``bootstrap.<label>`` under the production purpose.

    Raises:
        PairedError: If the label is not lower-case text.
    """
    if not _LABEL.fullmatch(label):
        raise PairedError(f"a bootstrap label is lower-case text, got {label!r}")
    key = stream_key(root_seed, f"{BOOTSTRAP_SOURCE}.{label}", PRODUCTION)
    return np.random.Generator(np.random.Philox(key=key))


@dataclass(frozen=True, slots=True)
class PairedContinuous:
    """Paired difference ``other - base`` of a statistic of a continuous outcome.

    Attributes:
        outcome: The outcome.
        statistic: ``mean`` or ``quantile:<level>``.
        n_pairs: Paths on which the outcome is defined in both arms.
        base_value: Statistic in the base arm.
        other_value: Statistic in the other arm.
        difference: ``other_value - base_value``.
        lower: Lower limit of the two-sided percentile bootstrap interval.
        upper: Upper limit.
        standard_error: Standard deviation of the bootstrap differences.
        resamples: Bootstrap resamples.
        label: Name of the bootstrap stream.
        weighted: True when both arms carry the design weights.
        reason: Why no difference was formed (fewer than two pairs); None otherwise.
        precision: Half-width of the interval and its ratio to the difference (no target
            applies).
    """

    outcome: str
    statistic: str
    n_pairs: int
    base_value: float
    other_value: float
    difference: float
    lower: float
    upper: float
    standard_error: float
    resamples: int
    label: str
    weighted: bool
    reason: str | None
    precision: Precision


def _statistic_name(statistic: str | float) -> str:
    return "mean" if statistic == "mean" else f"quantile:{float(statistic)!r}"


def _apply(
    statistic: str | float,
    values: FloatArray,
    weights: FloatArray | None,
) -> FloatArray:
    """Statistic of each row of a (resamples, n) array."""
    if statistic == "mean":
        if weights is None:
            mean: FloatArray = values.mean(axis=1)
            return mean
        ratio: FloatArray = (weights * values).sum(axis=1) / weights.sum(axis=1)
        return ratio
    n = int(values.shape[1])
    rank = quantile_rank(float(statistic), n)
    chosen: FloatArray = np.partition(values, rank - 1, axis=1)[:, rank - 1]
    return chosen


def _resample(
    generator: np.random.Generator,
    base: FloatArray,
    other: FloatArray,
    base_weights: FloatArray | None,
    other_weights: FloatArray | None,
    statistics: Sequence[str | float],
    names: Sequence[str],
    draws: dict[str, FloatArray],
    resamples: int,
) -> None:
    """Fill ``draws`` with the bootstrap differences of each statistic. Each resample is
    one row of path indices drawn with replacement; a difference of means is the mean of
    the path differences, and every quantile of an arm is read from one partition."""
    n = int(base.shape[0])
    same_weights = base_weights is None or (
        other_weights is not None and np.array_equal(base_weights, other_weights)
    )
    difference = other - base
    ranks = {
        name: quantile_rank(float(s), n) - 1
        for s, name in zip(statistics, names, strict=True)
        if s != "mean"
    }
    kth = sorted(set(ranks.values()))
    chunk = max(1, min(resamples, BOOTSTRAP_CHUNK_VALUES // n))
    done = 0
    while done < resamples:
        k = min(chunk, resamples - done)
        rows = slice(done, done + k)
        index = generator.integers(0, n, size=(k, n))
        if "mean" in names:
            if same_weights and base_weights is None:
                draws["mean"][rows] = difference[index].mean(axis=1)
            elif same_weights and base_weights is not None:
                weights = base_weights[index]
                draws["mean"][rows] = (weights * difference[index]).sum(axis=1) / weights.sum(
                    axis=1
                )
            else:
                draws["mean"][rows] = _apply(
                    "mean", other[index], None if other_weights is None else other_weights[index]
                ) - _apply(
                    "mean", base[index], None if base_weights is None else base_weights[index]
                )
        if kth:
            ordered_base = np.partition(base[index], kth, axis=1)
            ordered_other = np.partition(other[index], kth, axis=1)
            for name, rank in ranks.items():
                draws[name][rows] = ordered_other[:, rank] - ordered_base[:, rank]
        done += k


def paired_bootstrap(
    base: FloatArray,
    other: FloatArray,
    *,
    outcome: str,
    label: str,
    statistics: Sequence[str | float] = ("mean",),
    base_weights: FloatArray | None = None,
    other_weights: FloatArray | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    level: float = LEVEL,
) -> tuple[PairedContinuous, ...]:
    """Paired bootstrap of the difference of statistics of a continuous outcome. Paths on
    which the outcome is NaN in either arm are left out. Each resample draws the paths with
    replacement, both arms together, from the stream ``bootstrap.<label>``.

    Args:
        base: Outcome per path in the base arm, path-identifier order.
        other: The same in the other arm.
        outcome: Name of the outcome.
        label: Name of the bootstrap stream; one per contrast and outcome.
        statistics: ``"mean"`` and quantile levels in (0, 1).
        base_weights: Design weights of the base arm, for self-normalised means.
        other_weights: Design weights of the other arm.
        resamples: Resamples.
        level: Two-sided level of the interval.

    Raises:
        PairedError: If the shapes disagree, weights are given for one arm only, a quantile
            is asked of a weighted design or the resample count is below 2.
    """
    x = np.asarray(base, dtype=np.float64)
    y = np.asarray(other, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise PairedError("the arms hold one value per path on the same paths")
    if (base_weights is None) != (other_weights is None):
        raise PairedError("both arms or neither carry design weights")
    weighted = base_weights is not None
    if weighted and any(s != "mean" for s in statistics):
        raise PairedError("a weighted design compares means only")
    if resamples < 2:
        raise PairedError("at least two resamples")
    keep = np.isfinite(x) & np.isfinite(y)
    xb, yo = x[keep], y[keep]
    wb = None if base_weights is None else np.asarray(base_weights, dtype=np.float64)[keep]
    wo = None if other_weights is None else np.asarray(other_weights, dtype=np.float64)[keep]
    n = int(xb.shape[0])
    names = [_statistic_name(s) for s in statistics]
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
    generator = bootstrap_generator(label)
    draws = {name: np.empty(resamples) for name in names}
    _resample(generator, xb, yo, wb, wo, statistics, names, draws, resamples)
    tail = (1.0 - level) / 2.0
    low_rank = quantile_rank(tail, resamples)
    high_rank = quantile_rank(1.0 - tail, resamples)
    out: list[PairedContinuous] = []
    for statistic, name in zip(statistics, names, strict=True):
        base_value = float(_apply(statistic, xb[None, :], None if wb is None else wb[None, :])[0])
        other_value = float(_apply(statistic, yo[None, :], None if wo is None else wo[None, :])[0])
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
                precision=precision_of(other_value - base_value, lower, upper),
                standard_error=float(np.std(draws[name], ddof=1)),
                resamples=resamples,
                label=label,
                weighted=weighted,
                reason=None,
            )
        )
    return tuple(out)


# Contrast ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContrastResult:
    """Paired comparison of the two cells of a contrast.

    Attributes:
        key: Contrast key.
        factor: What the contrast changes.
        base: Key of the base cell.
        other: Key of the other cell.
        base_paths: Final paths of the base cell.
        other_paths: Final paths of the other cell.
        n_paths: Paths of the common prefix compared.
        weighted: True for the weighted conditional-on-default design.
        binary: Binary outcomes: contractual, economically significant and numerical-scale
            failure.
        continuous: Continuous outcomes.
        disclosure: ``FORECAST_DISCLOSURE`` when the optimised policy is compared.
    """

    key: str
    factor: str
    base: str
    other: str
    base_paths: int
    other_paths: int
    n_paths: int
    weighted: bool
    binary: tuple[PairedBinary, ...]
    continuous: tuple[PairedContinuous, ...]
    disclosure: str | None

    def binary_outcome(self, outcome: str) -> PairedBinary:
        """The comparison of one binary outcome.

        Raises:
            PairedError: If it was not compared.
        """
        for item in self.binary:
            if item.outcome == outcome:
                return item
        raise PairedError(f"{outcome!r} was not compared")

    def as_record(self) -> dict[str, object]:
        """Plain-data record."""
        return plain_record(self)


def _valid(array: SummaryArray) -> BoolArray:
    mask: BoolArray = array["status"] == STATUS_CODES[PathStatus.VALID]
    return mask


def continuous_outcomes(array: SummaryArray, opening_nav: float) -> dict[str, FloatArray]:
    """Per-path continuous outcomes compared between arms; NaN where an outcome is not
    defined on a path:

    * ``min_headroom`` and ``total_cost`` on financial paths;
    * ``expected_shortfall_share``: unmet amount over opening NAV on a failing path, zero
      on a surviving one;
    * ``shortfall_share``: unmet amount over opening NAV on failing paths only;
    * ``nav_horizon``, ``terminal_free_cash`` and ``terminal_free_cash_net`` on surviving
      paths.

    Raises:
        PairedError: If the opening NAV is not positive.
    """
    if not (math.isfinite(opening_nav) and opening_nav > 0.0):
        raise PairedError("the opening NAV is positive and finite")
    data = check_summary(array)
    financial = financial_mask(data)
    failed = failure_mask(data)
    valid = _valid(data)
    unmet = np.nan_to_num(data["unmet_amount"], nan=0.0) / opening_nav
    nan = np.nan
    return {
        "min_headroom": np.where(financial, data["min_headroom"], nan),
        "total_cost": np.where(financial, total_cost(data), nan),
        "expected_shortfall_share": np.where(financial, np.where(failed, unmet, 0.0), nan),
        "shortfall_share": np.where(failed, unmet, nan),
        "nav_horizon": np.where(valid, data["nav_horizon"], nan),
        "terminal_free_cash": np.where(valid, data["terminal_free_cash"], nan),
        "terminal_free_cash_net": np.where(valid, data["terminal_free_cash_net"], nan),
    }


def compare(
    contrast: Contrast,
    base: SummaryArray,
    other: SummaryArray,
    *,
    opening_nav: float,
    resamples: int = BOOTSTRAP_RESAMPLES,
    quantile_levels: Sequence[float] = COMPARISON_QUANTILES,
    continuous: bool = True,
) -> ContrastResult:
    """Paired comparison of a contrast's two cells on their common final paths: the three
    binary failure outcomes and, unless ``continuous`` is False, every continuous outcome
    of ``continuous_outcomes`` (means; for the minimum headroom also the quantiles at
    ``quantile_levels`` in an unweighted design) by the paired bootstrap.

    Raises:
        PairedError: As ``paired_binary`` and ``paired_bootstrap``.
    """
    first, second = common_prefix(base, other)
    binary = tuple(paired_binary(first, second, outcome) for outcome in BINARY_OUTCOMES)
    w_base = default_weights(first)
    w_other = default_weights(second)
    weighted = w_base is not None
    results: list[PairedContinuous] = []
    if continuous:
        values_base = continuous_outcomes(first, opening_nav)
        values_other = continuous_outcomes(second, opening_nav)
        for outcome, x in values_base.items():
            statistics: tuple[str | float, ...] = ("mean",)
            if outcome == "min_headroom" and not weighted:
                statistics = ("mean", *quantile_levels)
            results.extend(
                paired_bootstrap(
                    x,
                    values_other[outcome],
                    outcome=outcome,
                    label=f"{contrast.base.short_hash}.{contrast.other.short_hash}.{outcome}",
                    statistics=statistics,
                    base_weights=w_base,
                    other_weights=w_other,
                    resamples=resamples,
                )
            )
    return ContrastResult(
        key=contrast.key,
        factor=str(contrast.factor),
        base=contrast.base.key,
        other=contrast.other.key,
        base_paths=int(check_summary(base).shape[0]),
        other_paths=int(check_summary(other).shape[0]),
        n_paths=int(first.shape[0]),
        weighted=weighted,
        binary=binary,
        continuous=tuple(results),
        disclosure=comparison_disclosure(contrast.base, contrast.other),
    )


# Families of contrasts -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContrastFamily:
    """Contrasts reported together, with their number and Holm-adjusted p-values.

    Attributes:
        name: The family.
        size: Contrasts reported together.
        keys: Contrast keys, in order.
        p_values: Exact-test p-values of the contractual failure difference.
        holm_adjusted: Their Holm-adjusted values.
        note: The multiplicity statement.
        disclosure: ``FORECAST_DISCLOSURE`` when a contrast includes the optimised policy.
    """

    name: str
    size: int
    keys: tuple[str, ...]
    p_values: tuple[float, ...]
    holm_adjusted: tuple[float, ...]
    note: str
    disclosure: str | None


def contrast_family(name: str, results: Sequence[ContrastResult]) -> ContrastFamily:
    """The family of contrasts reported together.

    Raises:
        PairedError: If the family is empty or a contrast repeats.
    """
    if not results or len({r.key for r in results}) != len(results):
        raise PairedError("a family holds distinct contrasts")
    p_values = tuple(r.binary_outcome("failure").p_value for r in results)
    m = len(results)
    return ContrastFamily(
        name=name,
        size=m,
        keys=tuple(r.key for r in results),
        p_values=p_values,
        holm_adjusted=holm_adjusted(p_values),
        note=MULTIPLICITY_NOTE.format(m=m),
        disclosure=FORECAST_DISCLOSURE if any(r.disclosure for r in results) else None,
    )


# Reverse-stress severity ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    """The reported result of one reverse-stress search.

    Attributes:
        key: Search target key.
        computed: False when the search was not computed within its budget.
        failure_found: True when a failing shock was found within the searched ball.
        converged: True when the final verification found no closer failure, or when no
            failure was found (nothing is verified then).
        severity: Least severity found; None without a failure.
        radial_resolution: Radial resolution of the search.
        angular_bound: Implied bound on how much the minimum can be overstated.
        domain_radius: Radius of the searched ball.
    """

    key: str
    computed: bool
    failure_found: bool
    converged: bool
    severity: float | None
    radial_resolution: float
    angular_bound: float
    domain_radius: float


@dataclass(frozen=True, slots=True)
class SeverityChange:
    """Change of the least severity found when one term changes.

    Attributes:
        base: Key of the base search.
        other: Key of the other search.
        difference: ``other - base``; None unless both searches found a failure and both
            converged.
        resolution: Sum of the two searches' radial resolutions and angular bounds.
        statement: Plain statement of the comparison.
        base_severity: Least severity found by the base search; None without a failure
            (zero for a failure on the flat market path).
        other_severity: The same for the other search.
        bound: When only one search found a failure: the gap between that severity and
            the radius of the searched ball, which the size of the change exceeds at the
            stated resolution; None otherwise.
        direction: ``increase`` when only the base search found a failure (the change is
            above ``+bound``), ``decrease`` when only the other did (below ``-bound``);
            None otherwise.
    """

    base: str
    other: str
    difference: float | None
    resolution: float | None
    statement: str
    base_severity: float | None = None
    other_severity: float | None = None
    bound: float | None = None
    direction: str | None = None


def _field(record: Mapping[str, object], *path: str) -> object:
    item: object = record
    for name in path:
        if not isinstance(item, Mapping) or name not in item:
            raise PairedError(f"the search record has no {'.'.join(path)}")
        item = item[name]
    return item


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise PairedError(f"the search record's {name} is not a number")
    return float(value)


def search_outcome(record: Mapping[str, object]) -> SearchOutcome:
    """The reported outcome of a stored reverse-stress record (the payload of a search
    record), read without change: its target, status, outcome, verification status,
    candidate severity, radial resolution, overstatement bound and domain radius.

    Raises:
        PairedError: If a field is missing or of the wrong type.
    """
    key = _field(record, "target")
    if not isinstance(key, str):
        raise PairedError("the search record's target is not text")
    computed = _field(record, "status") == "computed"
    found = computed and _field(record, "outcome") in ("failure_found", "flat_path_failure")
    converged = computed and (not found or _field(record, "verification", "status") == "converged")
    candidate = _field(record, "candidate") if found else None
    severity = (
        _real(_field(candidate, "severity"), "severity") if isinstance(candidate, Mapping) else None
    )
    bound = _field(record, "resolution", "overstatement_bound")
    return SearchOutcome(
        key=key,
        computed=computed,
        failure_found=found,
        converged=converged,
        severity=severity,
        radial_resolution=_real(_field(record, "resolution", "radial"), "radial resolution"),
        angular_bound=0.0 if bound is None else _real(bound, "overstatement bound"),
        domain_radius=_real(_field(record, "domain", "radius"), "domain radius"),
    )


def _found(severity: float) -> str:
    if severity == 0.0:
        return "fails on the flat market path (severity zero)"
    return f"least severity found {severity:.6g}"


def severity_change(base: SearchOutcome, other: SearchOutcome) -> SeverityChange:
    """Change of the least-severe failing shock between two searches. A failure on the flat
    market path has severity zero. When only one search found a failure within the ball of
    the searched radius, no difference is formed; the change is one-sided, its size above
    the gap between the found severity and that radius at the stated resolution."""
    if not (base.computed and other.computed):
        return SeverityChange(base.key, other.key, None, None, "not computed")
    if not (base.converged and other.converged):
        return SeverityChange(
            base.key,
            other.key,
            None,
            None,
            "not compared: a search did not converge",
            base.severity,
            other.severity,
        )
    found_base, found_other = base.severity, other.severity
    if found_base is not None and found_other is None:
        gap = other.domain_radius - found_base
        text = (
            f"base: {_found(found_base)}; variant: no failure found within radius "
            f"{other.domain_radius:g}; the change exceeds +{gap:.6g} at the stated "
            "resolution; no difference is formed"
        )
        return SeverityChange(
            base.key, other.key, None, None, text, found_base, None, gap, "increase"
        )
    if found_base is None and found_other is not None:
        gap = base.domain_radius - found_other
        text = (
            f"variant: {_found(found_other)}; base: no failure found within radius "
            f"{base.domain_radius:g}; the change is below -{gap:.6g} at the stated "
            "resolution; no difference is formed"
        )
        return SeverityChange(
            base.key, other.key, None, None, text, None, found_other, gap, "decrease"
        )
    if found_base is None or found_other is None:
        return SeverityChange(
            base.key,
            other.key,
            None,
            None,
            "no failure found within the searched ball in either search",
        )
    resolution = (
        base.radial_resolution + other.radial_resolution + base.angular_bound + other.angular_bound
    )
    return SeverityChange(
        base.key,
        other.key,
        found_other - found_base,
        resolution,
        "both converged",
        found_base,
        found_other,
    )


# Sizing model against the engine -------------------------------------------------------------


def sizing_market_paths(
    paths: MarketPaths, horizon: int, node_years: Sequence[float] = DEFAULT_NODES
) -> SizingMarketPaths:
    """The engine's market paths in the form the first-order sizing model reads: the equity
    ratio from the cumulative equity innovation (the sizing model carries no interest, so
    carry and premium are left out), the cumulative node changes from the as-of close, and
    the first beyond-range days from the engine's flags.

    Raises:
        PairedError: If the paths do not cover the horizon or a node is missing.
    """
    if paths.n_days < horizon:
        raise PairedError(f"paths cover {paths.n_days} days, the horizon is {horizon}")
    try:
        columns = [paths.node_years.index(float(node)) for node in node_years]
    except ValueError:
        raise PairedError(f"nodes {list(node_years)} are not all in the paths") from None
    days = horizon + 1
    rates = paths.node_rates[:, :days, :][:, :, columns]
    equity_flags = paths.equity_beyond_range[:, 1:days]
    node_flags = paths.node_beyond_range[:, 1:days]

    def first(flags: BoolArray) -> IntArray:
        hit = flags.any(axis=1)
        day: IntArray = np.where(hit, np.argmax(flags, axis=1) + 1, 0).astype(np.int64)
        return day

    return SizingMarketPaths(
        path_ids=np.asarray(paths.path_ids, dtype=np.int64),
        equity_ratio=np.exp(paths.equity_innovation_sum[:, :days]),
        node_change=rates - rates[:, :1, :],
        node_years=tuple(float(node) for node in node_years),
        first_beyond_day=first(equity_flags | node_flags),
        first_equity_beyond_day=first(equity_flags),
        first_node_beyond_day=first(node_flags),
    )


def sizing_outcomes(
    book: SizingBook,
    scenario: FundingScenario,
    policy: Policy,
    paths: MarketPaths,
    *,
    received_margin_restricted: bool = False,
) -> PathOutcomes:
    """The sizing model run on the engine's market paths."""
    return run_model(
        book,
        sizing_market_paths(paths, book.horizon_days),
        scenario,
        policy,
        received_margin_restricted=received_margin_restricted,
    )


@dataclass(frozen=True, slots=True)
class SizingComparison:
    """The first-order sizing model against the event engine on the same paths.

    Attributes:
        n_paths: Paths with a financial engine status.
        excluded: Paths with a non-financial engine status.
        engine: Engine failure incidence.
        engine_numerical: Engine failures of numerical scale.
        engine_economic: Engine failures of economic significance.
        sizing: Sizing-model failure incidence.
        both: Paths failing in both.
        engine_only: Paths failing in the engine only.
        sizing_only: Paths failing in the sizing model only.
        neither: Paths failing in neither.
        difference: Sizing less engine incidence.
        lower: Newcombe lower limit of the difference.
        upper: Newcombe upper limit.
        p_value: Exact McNemar p-value.
        same_failure_day: Paths failing in both on the same day.
        precision: Half-width of the difference's interval (no target applies).
    """

    n_paths: int
    excluded: int
    engine: Proportion
    engine_numerical: int
    engine_economic: int
    sizing: Proportion
    both: int
    engine_only: int
    sizing_only: int
    neither: int
    difference: float
    lower: float
    upper: float
    p_value: float
    same_failure_day: int
    precision: Precision


def sizing_comparison(engine: SummaryArray, sizing: PathOutcomes) -> SizingComparison:
    """Path-for-path comparison of failures of the sizing model and of the engine.

    Raises:
        PairedError: If the two are not on the same paths or no engine path is financial.
    """
    array = check_summary(engine)
    if not np.array_equal(array["path_id"], np.asarray(sizing.path_ids)):
        raise PairedError("the sizing outcomes are not on the engine's paths")
    keep = financial_mask(array)
    n = int(np.count_nonzero(keep))
    if n == 0:
        raise PairedError("no engine path has a financial status")
    e = failure_mask(array)[keep]
    s = np.asarray(sizing.failed, dtype=np.bool_)[keep]
    both = int(np.count_nonzero(e & s))
    engine_only = int(np.count_nonzero(e & ~s))
    sizing_only = int(np.count_nonzero(~e & s))
    neither = n - both - engine_only - sizing_only
    lower, upper = newcombe_interval(both, sizing_only, engine_only, neither)
    days_e = array["failure_day"][keep]
    days_s = np.asarray(sizing.failure_day)[keep]
    return SizingComparison(
        n_paths=n,
        excluded=int(array.shape[0]) - n,
        engine=proportion(int(np.count_nonzero(e)), n, zero_wording=NO_FAILURE_OBSERVED),
        engine_numerical=int(np.count_nonzero(numerical_failure_mask(array)[keep])),
        engine_economic=int(np.count_nonzero(economic_failure_mask(array)[keep])),
        sizing=proportion(int(np.count_nonzero(s)), n, zero_wording=NO_FAILURE_OBSERVED),
        both=both,
        engine_only=engine_only,
        sizing_only=sizing_only,
        neither=neither,
        difference=(sizing_only - engine_only) / n,
        lower=lower,
        upper=upper,
        p_value=mcnemar_exact(sizing_only, engine_only),
        same_failure_day=int(np.count_nonzero(e & s & (days_e == days_s))),
        precision=precision_of((sizing_only - engine_only) / n, lower, upper),
    )


__all__ = [
    "BINARY_OUTCOMES",
    "BOOTSTRAP_RESAMPLES",
    "COMPARISON_QUANTILES",
    "FORECAST_DISCLOSURE",
    "MULTIPLICITY_NOTE",
    "ContrastFamily",
    "ContrastResult",
    "PairedBinary",
    "PairedContinuous",
    "PairedError",
    "SearchOutcome",
    "SeverityChange",
    "SizingComparison",
    "binary_outcome",
    "bootstrap_generator",
    "common_prefix",
    "compare",
    "comparison_disclosure",
    "continuous_outcomes",
    "contrast_family",
    "holm_adjusted",
    "mcnemar_exact",
    "newcombe_interval",
    "paired_binary",
    "paired_bootstrap",
    "search_outcome",
    "severity_change",
    "sizing_comparison",
    "sizing_market_paths",
    "sizing_outcomes",
]
