"""Run summaries: failure incidence with intervals and distributional statistics.

Intervals on the failure share:

- two-sided 95% Wilson score interval, for display;
- one-sided 95% Clopper-Pearson upper bound, for claims.

With zero failures only the statement "no failure observed" and the one-sided upper bound
are reported: a zero count is never a zero share and never a statement that failure is
impossible.

Tail attribution: a day is beyond the window range when its equity log-return innovation
or its change at the 5-year node lies outside the range of one-day values over the
calibration window of the regime simulated; a path is beyond the window range when any day
up to its failure day, or up to the horizon on a surviving path, is. Both the share of
failing paths and the share of all paths beyond the window range are reported. Equity is
compared only when the parameter file states an equity range.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np
from scipy import special, stats

from marginbound.sizing.model import SIMPLIFICATIONS, Deadline, PathOutcomes
from marginbound.sizing.sensitivities import FloatArray

CONFIDENCE: Final = 0.95
QUANTILE_LEVELS: Final = (0.001, 0.01, 0.05, 0.5, 0.95, 0.99)
NO_FAILURE_OBSERVED: Final = "no failure observed"
WILSON_LABEL: Final = "two-sided 95% Wilson score interval"
CLOPPER_PEARSON_LABEL: Final = "one-sided 95% Clopper-Pearson upper bound"


class SummaryError(ValueError):
    """Raised when a summary cannot be formed."""


@dataclass(frozen=True, slots=True)
class Interval:
    """Labelled interval of a proportion."""

    label: str
    lower: float
    upper: float


def wilson_interval(failures: int, paths: int, confidence: float = CONFIDENCE) -> Interval:
    """Two-sided Wilson score interval of a binomial proportion.

    ``centre = (k + z^2/2) / (n + z^2)``, ``half = z sqrt(k (n - k) / n + z^2 / 4) / (n + z^2)``
    with ``z`` the two-sided normal quantile.

    Raises:
        SummaryError: If the counts are inconsistent.
    """
    _check_counts(failures, paths)
    z = float(special.ndtri(0.5 + confidence / 2.0))
    z2 = z * z
    centre = (failures + z2 / 2.0) / (paths + z2)
    half = z * math.sqrt(failures * (paths - failures) / paths + z2 / 4.0) / (paths + z2)
    return Interval(WILSON_LABEL, max(centre - half, 0.0), min(centre + half, 1.0))


def clopper_pearson_upper(failures: int, paths: int, confidence: float = CONFIDENCE) -> float:
    """One-sided Clopper-Pearson upper bound: the ``confidence`` quantile of
    Beta(k + 1, n - k); one when every path fails.

    Raises:
        SummaryError: If the counts are inconsistent.
    """
    _check_counts(failures, paths)
    if failures == paths:
        return 1.0
    return float(stats.beta.ppf(confidence, failures + 1, paths - failures))


def _check_counts(failures: int, paths: int) -> None:
    if paths < 1 or not 0 <= failures <= paths:
        raise SummaryError(f"invalid counts: {failures} failures in {paths} paths")


@dataclass(frozen=True, slots=True)
class Incidence:
    """Failure incidence of a run.

    ``share`` and ``wilson`` are ``None`` when no failure is observed; the statement then
    reads "no failure observed" and only the one-sided upper bound is given.
    """

    paths: int
    failures: int
    share: float | None
    wilson: Interval | None
    upper_bound: Interval
    statement: str


def incidence(failures: int, paths: int) -> Incidence:
    """Failure count, share and intervals."""
    upper = Interval(CLOPPER_PEARSON_LABEL, 0.0, clopper_pearson_upper(failures, paths))
    if failures == 0:
        return Incidence(paths, 0, None, None, upper, f"{NO_FAILURE_OBSERVED} in {paths} paths")
    share = failures / paths
    return Incidence(
        paths,
        failures,
        share,
        wilson_interval(failures, paths),
        upper,
        f"{failures} failures in {paths} paths",
    )


TAIL_STATEMENT: Final = (
    "paths on which the equity log-return innovation or the 5-year node change of some day "
    "up to the failure day (the horizon on a surviving path) lies outside its one-day range "
    "over the regime's calibration window"
)


@dataclass(frozen=True, slots=True)
class TailAttribution:
    """Paths with a day beyond the window range, up to the failure day or the horizon.

    Attributes:
        statement: Definition of the attribution.
        equity_compared: Whether equity innovations were compared (equity range stated).
        paths_beyond: Paths beyond the window range.
        share_of_paths: ``paths_beyond`` over all paths.
        paths_beyond_equity: Paths with an equity innovation outside the range.
        paths_beyond_nodes: Paths with a 5-year node change outside the range.
        failures_beyond: Failing paths beyond the window range.
        share_of_failures: ``failures_beyond`` over failing paths; ``None`` without failures.
        failures_beyond_equity: Failing paths with an equity innovation outside the range.
        failures_beyond_nodes: Failing paths with a 5-year node change outside the range.
    """

    statement: str
    equity_compared: bool
    paths_beyond: int
    share_of_paths: float
    paths_beyond_equity: int
    paths_beyond_nodes: int
    failures_beyond: int
    share_of_failures: float | None
    failures_beyond_equity: int
    failures_beyond_nodes: int


def tail_attribution(outcomes: PathOutcomes, *, equity_compared: bool) -> TailAttribution:
    """Tail attribution of a run.

    Raises:
        SummaryError: If the run has no paths.
    """
    n = int(outcomes.failed.shape[0])
    if n == 0:
        raise SummaryError("a run needs at least one path")
    beyond = outcomes.equity_beyond | outcomes.node_beyond
    failed = outcomes.failed
    count = int(np.sum(failed))
    failures_beyond = int(np.sum(beyond & failed))
    return TailAttribution(
        statement=TAIL_STATEMENT,
        equity_compared=equity_compared,
        paths_beyond=int(np.sum(beyond)),
        share_of_paths=float(np.mean(beyond)),
        paths_beyond_equity=int(np.sum(outcomes.equity_beyond)),
        paths_beyond_nodes=int(np.sum(outcomes.node_beyond)),
        failures_beyond=failures_beyond,
        share_of_failures=failures_beyond / count if count else None,
        failures_beyond_equity=int(np.sum(outcomes.equity_beyond & failed)),
        failures_beyond_nodes=int(np.sum(outcomes.node_beyond & failed)),
    )


@dataclass(frozen=True, slots=True)
class RunSummary:
    """Summary of a run.

    Attributes:
        incidence: Failure count, share and intervals.
        by_obligation: Failures by obligation class, counterparty and detail.
        by_day: Failures by day.
        by_deadline: Failures by deadline.
        min_headroom_quantiles: Quantiles of the least daily free cash after a deadline's
            payments (minus the unmet amount on a failing path).
        peak_obligation_quantiles: Quantiles of the largest daily total of cash
            obligations.
        positive_nav_share_of_failures: Share of failing paths whose first-order NAV at the
            close of the failure day is positive; ``None`` without failures.
        mean_unmet: Mean unmet amount over failing paths; ``None`` without failures.
        tail: Tail attribution.
        simplifications: Stated simplifications of the model.
    """

    incidence: Incidence
    by_obligation: dict[str, int]
    by_day: dict[int, int]
    by_deadline: dict[str, int]
    min_headroom_quantiles: dict[str, float]
    peak_obligation_quantiles: dict[str, float]
    positive_nav_share_of_failures: float | None
    mean_unmet: float | None
    tail: TailAttribution
    simplifications: tuple[str, ...] = SIMPLIFICATIONS


def _quantiles(values: FloatArray) -> dict[str, float]:
    levels = np.asarray(QUANTILE_LEVELS)
    points = np.quantile(values, levels, method="inverted_cdf")
    return {
        f"q{level:g}": float(point) for level, point in zip(QUANTILE_LEVELS, points, strict=True)
    }


def summarise(outcomes: PathOutcomes, *, equity_compared: bool) -> RunSummary:
    """Summary of the outcomes of a run.

    Args:
        outcomes: Outcomes of the run.
        equity_compared: Whether the paths compared equity innovations with a stated
            range.

    Raises:
        SummaryError: If the run has no paths.
    """
    n = int(outcomes.failed.shape[0])
    if n == 0:
        raise SummaryError("a run needs at least one path")
    failed = outcomes.failed
    count = int(np.sum(failed))
    by_obligation: Counter[str] = Counter()
    for code in outcomes.obligation[failed]:
        key = outcomes.obligations[int(code)]
        name = f"{key.obligation.value}:{key.counterparty}"
        by_obligation[name + (f":{key.detail}" if key.detail else "")] += 1
    by_day = Counter(int(day) for day in outcomes.failure_day[failed])
    by_deadline = Counter(Deadline(int(code)).label for code in outcomes.deadline[failed])
    return RunSummary(
        incidence=incidence(count, n),
        by_obligation=dict(sorted(by_obligation.items())),
        by_day=dict(sorted(by_day.items())),
        by_deadline=dict(sorted(by_deadline.items())),
        min_headroom_quantiles=_quantiles(outcomes.min_headroom),
        peak_obligation_quantiles=_quantiles(outcomes.peak_obligation),
        positive_nav_share_of_failures=(
            float(np.mean(outcomes.nav_at_failure[failed] > 0.0)) if count else None
        ),
        mean_unmet=float(np.mean(outcomes.unmet[failed])) if count else None,
        tail=tail_attribution(outcomes, equity_compared=equity_compared),
    )


def as_record(value: object) -> object:
    """JSON-compatible form of dataclasses, enumerations, tuples and numpy scalars."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: as_record(getattr(value, item.name)) for item in dataclasses.fields(value)
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): as_record(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [as_record(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value
