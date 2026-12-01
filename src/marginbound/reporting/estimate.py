"""Estimates of one study cell from its per-path summaries.

Every function here is pure: it takes a summary array (``marginbound.stress.summary``) in
path-identifier order and returns frozen values with a plain-data record. Each estimate
carries the number of paths, the number of events, its interval and the number of paths
with a non-financial (computational) status.

Conventions:

* **Denominators.** Paths with a non-financial status are counted, kept and excluded from
  financial denominators. Every estimate that depends on them is bounded by counting them
  once as failures and once as survivors. A cell in which they exceed 0.1% of the paths is
  ``NOT VERIFIED`` and is not reported as a finding.
* **Proportions.** Exact two-sided 95% Clopper-Pearson intervals for claims and Wilson
  score intervals for display. With no event the one-sided 95% upper bound is given and
  the outcome is described as not observed ("no failure observed"), never as impossible.
  An incidence below the zero-event bound of its cell cannot be told apart from another
  such incidence; every incidence carries that bound.
* **Precision.** Every figure carries the half-width it achieved, its ratio to the
  estimate, the half-width target that applies (if any) and whether the target was met.
  No target applies to a single incidence or a continuous quantity; the target of a paired
  difference in incidence is the larger of 0.5 percentage points and 10% of the absolute
  difference. An unmet target is stated with the half-width achieved.
* **Failures.** The contractual definition is used throughout. Failures with an unmet
  amount below ``NUMERICAL_UNMET_AMOUNT`` (numerical scale) and failures with a larger
  unmet amount (economically significant) are always counted beside the contractual
  total, never instead of it.
* **Quantiles.** The empirical inverse-distribution quantile ``X_(ceil(qN))`` with a
  distribution-free order-statistic interval of at least 95% coverage.
* **Means.** Two-sided normal interval from the sample standard error.
* **Survival.** Survival time is the day of the missed deadline, censored at the horizon.
  Censoring happens only at the horizon, so the survival function at day ``t`` is one less
  the share of paths failed by ``t``, with exact pointwise intervals, and the restricted
  mean survival time is the mean of ``min(T, H)``.
* **Terminal liquidity.** Free cash at the horizon close of surviving paths, gross, and
  net of the uncommitted borrowing and standby draws newly accepted on the horizon day.
* **Conditional on a dealer default.** In the paired design every path carries the weight
  ``F_n``; conditional quantities are self-normalised weighted means with batched
  standard errors and effective sample sizes.

Amounts are USD millions; shares and rates are decimals; days are business-day indices of
the grid (day 0 the as-of close).
"""

from __future__ import annotations

import dataclasses
import enum
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import stats

from marginbound.counterparty.estimators import (
    BATCH_COUNT,
    COMPUTATIONAL_SHARE_LIMIT,
    INTERVAL_LEVEL,
    SelfNormalisedEstimate,
    clopper_pearson,
    self_normalised,
)
from marginbound.counterparty.exposure import AGGREGATE as _AGGREGATE_LABEL
from marginbound.counterparty.exposure import (
    PFE_RELATIVE_WIDTH_TARGET,
    ExposureProfile,
    ExposureResult,
    order_statistic_ranks,
    quantile_rank,
)
from marginbound.counterparty.types import CounterpartyError
from marginbound.institution.positions import EventPosition, Moment
from marginbound.simulation.records import PathStatus
from marginbound.stress.cells import Cell, DefaultMode, FundingRegimeRef
from marginbound.stress.summary import (
    NUMERICAL_UNMET_AMOUNT,
    STATUS_CODES,
    SUMMARY_DEALERS,
    SummaryArray,
    check_summary,
    computational_mask,
    economic_failure_mask,
    failure_mask,
    financial_mask,
    numerical_failure_mask,
    obligation_class_of,
    party_of,
    position_of,
    trapped_collateral,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

LEVEL: Final = INTERVAL_LEVEL
"""Two-sided confidence level of every interval, and the one-sided level of a bound."""
HORIZON_DAYS: Final = 30
"""Last day of the horizon."""
NO_FAILURE_OBSERVED: Final = "no failure observed"
"""Wording of a failure proportion with no event."""
NONE_OBSERVED: Final = "none observed"
"""Wording of any other proportion with no event."""
NOT_VERIFIED: Final = "NOT VERIFIED"
"""Status of a cell whose share of computational paths exceeds the limit."""
REPORTED: Final = "reported"
"""Status of a cell reported as a finding."""
DISTRIBUTION_LEVELS: Final = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
"""Quantile levels of a reported distribution."""
HEADROOM_LEVELS: Final = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5)
"""Quantile levels of the daily minimum headroom."""
FIRST_MARKET_INFLOW: Final = Moment(2, EventPosition.SECURITIES_INFLOWS)
"""Earliest moment at which a market-dependent inflow can settle under the reference terms
(``scenarios.first_market_inflow`` gives it for any configuration): a sale decided on day 1
settles in the day-2 securities window, before the day-2 cash deadline at which variation
margin called on the day-1 close is paid."""
NET_TERMINAL_NOTE: Final = (
    "Net terminal free cash deducts uncommitted borrowing and standby draws newly "
    "accepted on the last day of the horizon."
)
"""Statement carried by every terminal-liquidity figure."""


NO_TARGET: Final = "no half-width target applies; the half-width achieved is reported"
"""Target rule of a figure without a precision target."""
PAIRED_TARGET_FLOOR: Final = 0.005
"""Smallest half-width target of a paired difference in incidence, as a decimal."""
PAIRED_TARGET_SHARE: Final = 0.10
"""Half-width target of a paired difference in incidence as a share of its absolute value,
where that exceeds the floor."""
PAIRED_TARGET_RULE: Final = (
    "half-width at most the larger of 0.5 percentage points and 10% of the absolute difference"
)
"""Target rule of a paired difference in incidence."""
RESOLUTION_NOTE: Final = (
    "Incidences below the one-sided zero-event bound of a cell cannot be told apart from "
    "one another or from zero at this path count."
)
"""Statement carried wherever incidences near the zero-event bound are compared."""


class EstimateError(ValueError):
    """Raised when an estimate cannot be formed from its inputs."""


# Precision -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Precision:
    """Precision a figure achieved, against the target that applies to it.

    Attributes:
        half_width: Half the width of the two-sided interval; for a one-sided bound, the
            bound less the estimate; ``inf`` when the interval is unbounded; NaN when no
            interval could be formed.
        relative: ``half_width / |estimate|``; None when the estimate is zero or either
            value is not finite.
        target: Largest half-width targeted; None when no target applies.
        target_rule: How the target is set, or that none applies.
        target_met: True when ``half_width <= target``; None when no target applies.
        one_sided: True for the one-sided bound given at zero events.
        statement: Plain statement of the precision, naming an unmet target.
    """

    half_width: float
    relative: float | None
    target: float | None
    target_rule: str
    target_met: bool | None
    one_sided: bool
    statement: str


def paired_target(difference: float) -> float:
    """Half-width target of a paired difference in incidence: the larger of 0.5 percentage
    points and 10% of the absolute difference; the floor for an undefined difference."""
    if not math.isfinite(difference):
        return PAIRED_TARGET_FLOOR
    return max(PAIRED_TARGET_FLOOR, PAIRED_TARGET_SHARE * abs(difference))


def precision_of(
    estimate: float,
    lower: float,
    upper: float,
    *,
    target: float | None = None,
    target_rule: str = NO_TARGET,
    one_sided: bool = False,
    wording: str | None = None,
) -> Precision:
    """Precision of a figure from its interval.

    Args:
        estimate: The figure.
        lower: Lower limit of its interval (ignored for a one-sided bound).
        upper: Upper limit, or the one-sided upper bound.
        target: Largest half-width targeted; None when no target applies.
        target_rule: How the target is set.
        one_sided: True for a one-sided bound at zero events.
        wording: Description of a zero count, such as "no failure observed".
    """
    if one_sided:
        half = upper - estimate
    elif math.isnan(lower) or math.isnan(upper):
        half = math.nan
    else:
        half = (upper - lower) / 2.0
    relative = (
        abs(half / estimate)
        if math.isfinite(half) and math.isfinite(estimate) and estimate != 0.0
        else None
    )
    met = None if target is None else bool(math.isfinite(half) and half <= target)
    if one_sided:
        text = (
            f"{wording or NONE_OBSERVED}: one-sided {LEVEL:.0%} upper bound {upper:.6g}"
            if wording is not None or estimate == 0.0
            else f"one-sided {LEVEL:.0%} upper bound {upper:.6g}"
        )
    elif math.isnan(half):
        text = "no interval could be formed"
    else:
        text = f"half-width {half:.6g}"
        if relative is not None:
            text += f" ({relative:.4g} of the estimate)"
    if target is None:
        text += "; no half-width target applies"
    elif met:
        text += f"; target {target:.6g} met"
    else:
        text += f"; target {target:.6g} not met"
    return Precision(half, relative, target, target_rule, met, one_sided, text)


def zero_event_bound(trials: int, level: float = LEVEL) -> float:
    """One-sided upper bound ``1 - (1 - level)^(1 / trials)`` of a proportion with no event
    in ``trials`` paths.

    Raises:
        EstimateError: If there is no trial.
    """
    if trials < 1:
        raise EstimateError("a bound needs at least one trial")
    return 1.0 - float((1.0 - level) ** (1.0 / trials))


# Plain records -------------------------------------------------------------------------------


def plain(value: object) -> object:
    """Plain data of a value: dataclasses as mappings of their fields, enumerations as
    their values, tuples as lists and NumPy scalars and arrays as Python numbers."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return plain(value.value)
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return [plain(v) for v in value.tolist()]
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, bool | int | float | str) or value is None:
        return value
    raise EstimateError(f"no plain form for {type(value).__name__}")


def plain_record(value: object) -> dict[str, object]:
    """Plain data of a dataclass value as a mapping.

    Raises:
        EstimateError: If the value is not a dataclass instance.
    """
    record = plain(value)
    if not isinstance(record, dict):
        raise EstimateError("a record is a mapping")
    return record


# Context and path counts ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CellContext:
    """What a figure is conditional on: configuration, funding, covariance regime,
    innovation law, policy, standby limit, shock, contract terms, default design and
    sensitivity, as their canonical texts.

    Attributes:
        key: Canonical cell key.
        configuration: Configuration identifier.
        funding: Funding regime or lattice point.
        standby_limit: Standby facility limit, USD millions.
        policy: Decision policy.
        covariance: Covariance regime; None for a deterministic scenario.
        law: Innovation law; None for a deterministic scenario.
        shock: Market shock; None for a stochastic cell.
        terms: Contract-term variant.
        default: Dealer-default design.
        sensitivity: Declared sensitivity.
    """

    key: str
    configuration: str
    funding: str
    standby_limit: float
    policy: str
    covariance: str | None
    law: str | None
    shock: str | None
    terms: str
    default: str
    sensitivity: str

    @classmethod
    def of(cls, cell: Cell) -> CellContext:
        """Context of a cell."""
        return cls(
            key=cell.key,
            configuration=cell.configuration,
            funding=cell.funding.key,
            standby_limit=cell.standby_limit,
            policy=cell.policy,
            covariance=cell.covariance,
            law=cell.law,
            shock=None if cell.shock is None else cell.shock.key,
            terms=cell.terms.key,
            default=cell.default.key,
            sensitivity=cell.sensitivity.key,
        )


@dataclass(frozen=True, slots=True)
class PathCounts:
    """Paths of a cell by status.

    Attributes:
        paths: All paths.
        financial: Paths with a financial status (valid or liquidity failure).
        computational: Paths with a non-financial status.
        by_status: Paths of each status, by status name.
    """

    paths: int
    financial: int
    computational: int
    by_status: Mapping[str, int]

    @property
    def computational_share(self) -> float:
        """Share of paths with a non-financial status; 0 for no path."""
        return self.computational / self.paths if self.paths else 0.0

    @property
    def verified(self) -> bool:
        """True when the computational share is at most 0.1% and a financial path exists."""
        return self.financial > 0 and self.computational_share <= COMPUTATIONAL_SHARE_LIMIT

    @property
    def status(self) -> str:
        """``reported`` or ``NOT VERIFIED``."""
        return REPORTED if self.verified else NOT_VERIFIED

    def as_record(self) -> dict[str, object]:
        """Plain-data record with the share and status."""
        record = plain_record(self)
        record["computational_share"] = self.computational_share
        record["status"] = self.status
        return record


def path_counts(summary: SummaryArray) -> PathCounts:
    """Paths of a summary array by status."""
    array = check_summary(summary)
    by_status = {
        str(status): int(np.count_nonzero(array["status"] == code))
        for status, code in STATUS_CODES.items()
    }
    computational = int(np.count_nonzero(computational_mask(array)))
    return PathCounts(
        int(array.shape[0]), int(array.shape[0]) - computational, computational, by_status
    )


# Proportions ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Proportion:
    """A proportion with its event count, exact interval and display interval.

    Attributes:
        events: Events.
        trials: Paths in the denominator.
        estimate: ``events / trials``.
        lower: Clopper-Pearson lower limit; 0 for a one-sided bound.
        upper: Clopper-Pearson upper limit, or the one-sided upper bound at zero events.
        one_sided: True for the one-sided bound given at zero events.
        wilson_lower: Wilson score lower limit, for display.
        wilson_upper: Wilson score upper limit, for display.
        level: Confidence level.
        wording: Description of a zero count (for example "no failure observed"); None
            when events were observed.
        precision: Half-width achieved by the exact interval (no target applies).
    """

    events: int
    trials: int
    estimate: float
    lower: float
    upper: float
    one_sided: bool
    wilson_lower: float
    wilson_upper: float
    level: float
    wording: str | None
    precision: Precision


def wilson_interval(events: int, trials: int, level: float = LEVEL) -> tuple[float, float]:
    """Two-sided Wilson score interval of a proportion.

    Raises:
        EstimateError: If the counts are invalid.
    """
    if not (trials >= 1 and 0 <= events <= trials):
        raise EstimateError("events lie in 0..trials and trials are positive")
    n = float(trials)
    share = events / n
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    denominator = 1.0 + z * z / n
    centre = (share + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(share * (1.0 - share) / n + z * z / (4.0 * n * n)) / denominator
    lower = 0.0 if events == 0 else max(centre - half, 0.0)
    upper = 1.0 if events == trials else min(centre + half, 1.0)
    return lower, upper


def proportion(
    events: int, trials: int, level: float = LEVEL, *, zero_wording: str = NONE_OBSERVED
) -> Proportion:
    """A proportion with its Clopper-Pearson interval (or one-sided bound at zero events)
    and Wilson display interval.

    Raises:
        EstimateError: If the counts are invalid.
    """
    try:
        exact = clopper_pearson(int(events), int(trials), level)
    except CounterpartyError as exc:
        raise EstimateError(str(exc)) from None
    low, high = wilson_interval(int(events), int(trials), level)
    wording = zero_wording if exact.events == 0 else None
    return Proportion(
        events=exact.events,
        trials=exact.trials,
        estimate=exact.estimate,
        lower=exact.lower,
        upper=exact.upper,
        one_sided=exact.one_sided,
        wilson_lower=low,
        wilson_upper=high,
        level=level,
        wording=wording,
        precision=precision_of(
            exact.estimate,
            exact.lower,
            exact.upper,
            one_sided=exact.one_sided,
            wording=wording,
        ),
    )


def _proportion_or_none(
    events: int, trials: int, *, zero_wording: str = NONE_OBSERVED
) -> Proportion | None:
    return proportion(events, trials, zero_wording=zero_wording) if trials > 0 else None


# Failure incidence ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IncidenceEstimate:
    """Liquidity-failure incidence of a cell by the horizon.

    Attributes:
        counts: Paths by status.
        contractual: All liquidity failures under the contractual definition, over the
            financial paths; None without a financial path.
        numerical: Failures with an unmet amount below ``NUMERICAL_UNMET_AMOUNT``.
        economic: Failures with an unmet amount of at least ``NUMERICAL_UNMET_AMOUNT``.
        bound_as_failures: Contractual incidence over all paths with every computational
            path counted as a failure.
        bound_as_survivors: The same with every computational path counted as a survivor.
        resolution_bound: One-sided 95% bound at zero events for the cell's financial
            paths: incidences below it cannot be told apart at this path count; None
            without a financial path.
        numerical_threshold: The unmet amount separating the two kinds of failure, USD m.
        resolution_note: Statement of what the resolution bound means.
    """

    counts: PathCounts
    contractual: Proportion | None
    numerical: Proportion | None
    economic: Proportion | None
    bound_as_failures: float | None
    bound_as_survivors: float | None
    resolution_bound: float | None = None
    numerical_threshold: float = NUMERICAL_UNMET_AMOUNT
    resolution_note: str = RESOLUTION_NOTE

    @property
    def status(self) -> str:
        """``reported`` or ``NOT VERIFIED``."""
        return self.counts.status

    def as_record(self) -> dict[str, object]:
        """Plain-data record."""
        record = plain_record(self)
        record["counts"] = self.counts.as_record()
        record["status"] = self.status
        return record


def failure_incidence(summary: SummaryArray) -> IncidenceEstimate:
    """Failure incidence with exact intervals, split into numerical-scale and economically
    significant failures beside the contractual total, bounded for computational paths."""
    array = check_summary(summary)
    counts = path_counts(array)
    failures = int(np.count_nonzero(failure_mask(array)))
    numerical = int(np.count_nonzero(numerical_failure_mask(array)))
    economic = int(np.count_nonzero(economic_failure_mask(array)))
    n = counts.financial
    total = counts.paths
    return IncidenceEstimate(
        counts=counts,
        contractual=_proportion_or_none(failures, n, zero_wording=NO_FAILURE_OBSERVED),
        numerical=_proportion_or_none(numerical, n, zero_wording=NO_FAILURE_OBSERVED),
        economic=_proportion_or_none(economic, n, zero_wording=NO_FAILURE_OBSERVED),
        bound_as_failures=(failures + counts.computational) / total if total else None,
        bound_as_survivors=failures / total if total else None,
        resolution_bound=zero_event_bound(n) if n > 0 else None,
    )


# Survival ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SurvivalEstimate:
    """Survival function over days 1 to the horizon and restricted mean survival time.

    Attributes:
        horizon: Last day.
        n_paths: Financial paths.
        computational: Computational paths, excluded.
        days: Days 1 to the horizon.
        failed_by_day: Paths failed by the end of each day.
        survival: ``S(t) = 1 - failed_by_day / n_paths``.
        lower: Exact pointwise lower limit of ``S(t)`` (one-sided at zero failures).
        upper: Exact pointwise upper limit of ``S(t)``.
        survival_bound_low: ``S(t)`` over all paths with computational paths counted as
            failures from day 1.
        survival_bound_high: ``S(t)`` over all paths with computational paths counted as
            survivors.
        rmst: Restricted mean survival time ``E[min(T, H)]``, business days.
        rmst_standard_error: Its standard error.
        rmst_lower: Two-sided normal lower limit.
        rmst_upper: Two-sided normal upper limit.
        rmst_bound_low: RMST over all paths with computational paths at ``T = 1``.
        rmst_bound_high: RMST over all paths with computational paths at ``T = H``.
        rmst_precision: Half-width achieved by the RMST interval (no target applies).
    """

    horizon: int
    n_paths: int
    computational: int
    days: tuple[int, ...]
    failed_by_day: tuple[int, ...]
    survival: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    survival_bound_low: tuple[float, ...]
    survival_bound_high: tuple[float, ...]
    rmst: float
    rmst_standard_error: float
    rmst_lower: float
    rmst_upper: float
    rmst_bound_low: float
    rmst_bound_high: float
    rmst_precision: Precision


def _normal_interval(estimate: float, error: float, level: float = LEVEL) -> tuple[float, float]:
    if not math.isfinite(error):
        return math.nan, math.nan
    half = float(stats.norm.ppf(0.5 + level / 2.0)) * error
    return estimate - half, estimate + half


def survival(summary: SummaryArray, horizon: int = HORIZON_DAYS) -> SurvivalEstimate | None:
    """Survival function and restricted mean survival time over the financial paths; None
    without a financial path.

    Raises:
        EstimateError: If a survival time lies outside 1..horizon.
    """
    array = check_summary(summary)
    keep = financial_mask(array)
    n = int(np.count_nonzero(keep))
    c = int(array.shape[0]) - n
    if n == 0:
        return None
    times = array["survival_days"][keep].astype(np.int64)
    failed = failure_mask(array)[keep]
    if np.any(times < 1) or np.any(times > horizon):
        raise EstimateError(f"survival times lie in 1..{horizon}")
    days = tuple(range(1, horizon + 1))
    fail_days = times[failed]
    by_day = np.searchsorted(np.sort(fail_days), np.arange(1, horizon + 1), side="right")
    cumulative = tuple(int(v) for v in by_day)
    surv, low, high, b_low, b_high = [], [], [], [], []
    total = n + c
    for count in cumulative:
        interval = proportion(count, n)
        surv.append(1.0 - count / n)
        low.append(1.0 - interval.upper)
        high.append(1.0 - interval.lower)
        b_low.append(1.0 - (count + c) / total)
        b_high.append(1.0 - count / total)
    capped = np.minimum(times, horizon).astype(np.float64)
    mean = float(capped.mean())
    error = float(capped.std(ddof=1)) / math.sqrt(n) if n > 1 else math.nan
    r_low, r_high = _normal_interval(mean, error)
    return SurvivalEstimate(
        horizon=horizon,
        n_paths=n,
        computational=c,
        days=days,
        failed_by_day=cumulative,
        survival=tuple(surv),
        lower=tuple(low),
        upper=tuple(high),
        survival_bound_low=tuple(b_low),
        survival_bound_high=tuple(b_high),
        rmst=mean,
        rmst_standard_error=error,
        rmst_lower=r_low,
        rmst_upper=r_high,
        rmst_bound_low=(float(capped.sum()) + c * 1.0) / total,
        rmst_bound_high=(float(capped.sum()) + c * float(horizon)) / total,
        rmst_precision=precision_of(mean, r_low, r_high),
    )


# Distributions -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QuantileEstimate:
    """An empirical quantile with its order-statistic interval.

    Attributes:
        level: ``q``.
        rank: 1-based rank ``ceil(q N)`` of the estimate.
        value: ``X_(rank)``.
        lower: ``X_(l)``; ``-inf`` when unbounded below.
        upper: ``X_(u)``; ``+inf`` when unbounded above.
        coverage: Exact coverage of ``[X_(l), X_(u)]`` for a continuous law.
        precision: Half-width achieved (``inf`` when unbounded; no target applies).
    """

    level: float
    rank: int
    value: float
    lower: float
    upper: float
    coverage: float
    precision: Precision


@dataclass(frozen=True, slots=True)
class DistributionEstimate:
    """Distribution of a per-path quantity over a set of paths.

    Attributes:
        n_paths: Paths.
        mean: Sample mean.
        standard_error: Standard error of the mean; NaN for one path.
        mean_lower: Two-sided normal lower limit of the mean.
        mean_upper: Two-sided normal upper limit of the mean.
        minimum: Smallest value.
        maximum: Largest value.
        quantiles: Quantiles with order-statistic intervals.
        precision: Half-width achieved by the interval of the mean (no target applies).
    """

    n_paths: int
    mean: float
    standard_error: float
    mean_lower: float
    mean_upper: float
    minimum: float
    maximum: float
    quantiles: tuple[QuantileEstimate, ...]
    precision: Precision

    def quantile(self, level: float) -> QuantileEstimate:
        """The quantile at a level.

        Raises:
            EstimateError: If it was not computed.
        """
        for item in self.quantiles:
            if item.level == level:
                return item
        raise EstimateError(f"no quantile at level {level}")


def quantiles(
    values: FloatArray, levels: Sequence[float], level: float = LEVEL
) -> tuple[QuantileEstimate, ...]:
    """Empirical quantiles ``X_(ceil(qN))`` with distribution-free order-statistic intervals.

    Raises:
        EstimateError: If there is no value, a value is NaN or a level is outside (0, 1).
    """
    data = np.sort(np.asarray(values, dtype=np.float64))
    n = int(data.shape[0])
    if n < 1 or np.any(np.isnan(data)):
        raise EstimateError("quantiles need at least one value and no NaN")
    out: list[QuantileEstimate] = []
    for q in levels:
        try:
            rank = quantile_rank(q, n)
            low, high, coverage = order_statistic_ranks(q, n, level)
        except CounterpartyError as exc:
            raise EstimateError(str(exc)) from None
        value = float(data[rank - 1])
        lower = float(data[low - 1]) if low is not None else -math.inf
        upper = float(data[high - 1]) if high is not None else math.inf
        out.append(
            QuantileEstimate(
                level=float(q),
                rank=rank,
                value=value,
                lower=lower,
                upper=upper,
                coverage=coverage,
                precision=precision_of(value, lower, upper),
            )
        )
    return tuple(out)


def distribution(
    values: FloatArray, levels: Sequence[float] = DISTRIBUTION_LEVELS
) -> DistributionEstimate | None:
    """Mean, extremes and quantiles of a per-path quantity; None for no value.

    Raises:
        EstimateError: If a value is NaN.
    """
    data = np.asarray(values, dtype=np.float64)
    n = int(data.shape[0])
    if n == 0:
        return None
    if np.any(np.isnan(data)):
        raise EstimateError("a distribution is formed from defined values")
    mean = float(data.mean())
    error = float(data.std(ddof=1)) / math.sqrt(n) if n > 1 else math.nan
    low, high = _normal_interval(mean, error)
    return DistributionEstimate(
        n_paths=n,
        mean=mean,
        standard_error=error,
        mean_lower=low,
        mean_upper=high,
        minimum=float(data.min()),
        maximum=float(data.max()),
        quantiles=quantiles(data, levels),
        precision=precision_of(mean, low, high),
    )


# Shortfall and causes ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CauseCount:
    """Failures of one cause: obligation class, party owed and event position.

    Attributes:
        obligation_class: Obligation class of the failing obligation.
        counterparty: Party owed.
        position: Event-order position of the failure.
        failures: Failures of this cause.
        numerical: Of which numerical-scale.
        economic: Of which economically significant.
        share: Share of all failures, with interval.
    """

    obligation_class: str
    counterparty: str
    position: str
    failures: int
    numerical: int
    economic: int
    share: Proportion


@dataclass(frozen=True, slots=True)
class ShortfallEstimate:
    """Unmet amount at failure as a share of opening NAV, and the causes of failure.

    Attributes:
        opening_nav: Opening NAV, USD millions.
        failures: Contractual failures.
        numerical: Numerical-scale failures.
        economic: Economically significant failures.
        share_all: Unmet amount over opening NAV, over every failure.
        share_economic: The same over economically significant failures.
        unmet_all: Unmet amount, USD millions, over every failure.
        causes: Failures by cause, most frequent first.
    """

    opening_nav: float
    failures: int
    numerical: int
    economic: int
    share_all: DistributionEstimate | None
    share_economic: DistributionEstimate | None
    unmet_all: DistributionEstimate | None
    causes: tuple[CauseCount, ...]


def _opening(opening_nav: float) -> float:
    if not (math.isfinite(opening_nav) and opening_nav > 0.0):
        raise EstimateError("the opening NAV is positive and finite")
    return float(opening_nav)


def failure_causes(summary: SummaryArray) -> tuple[CauseCount, ...]:
    """Failures by obligation class, party owed and position, most frequent first, ties in
    settlement order."""
    array = check_summary(summary)
    failed = failure_mask(array)
    total = int(np.count_nonzero(failed))
    if total == 0:
        return ()
    rows = array[failed]
    keys = np.stack(
        (
            rows["failure_class"].astype(np.int64),
            rows["failure_counterparty"].astype(np.int64),
            rows["failure_position"].astype(np.int64),
        ),
        axis=1,
    )
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    numerical = rows["numerical_unmet"] == 1
    out: list[CauseCount] = []
    for index, (kind, party, position) in enumerate(unique.tolist()):
        members = inverse.reshape(-1) == index
        count = int(np.count_nonzero(members))
        small = int(np.count_nonzero(members & numerical))
        out.append(
            CauseCount(
                obligation_class=str(obligation_class_of(int(kind))),
                counterparty=party_of(int(party)),
                position=position_of(int(position)).name.lower(),
                failures=count,
                numerical=small,
                economic=count - small,
                share=proportion(count, total),
            )
        )
    order = sorted(range(len(out)), key=lambda i: (-out[i].failures, unique[i].tolist()))
    return tuple(out[i] for i in order)


def shortfall(summary: SummaryArray, opening_nav: float) -> ShortfallEstimate:
    """Shortfall at failure relative to opening NAV and the distribution of causes.

    Raises:
        EstimateError: If the opening NAV is not positive or an unmet amount is undefined.
    """
    nav = _opening(opening_nav)
    array = check_summary(summary)
    failed = failure_mask(array)
    economic = economic_failure_mask(array)
    unmet = array["unmet_amount"]
    if np.any(np.isnan(unmet[failed])):
        raise EstimateError("every failure records its unmet amount")
    return ShortfallEstimate(
        opening_nav=nav,
        failures=int(np.count_nonzero(failed)),
        numerical=int(np.count_nonzero(numerical_failure_mask(array))),
        economic=int(np.count_nonzero(economic)),
        share_all=distribution(unmet[failed] / nav),
        share_economic=distribution(unmet[economic] / nav),
        unmet_all=distribution(unmet[failed]),
        causes=failure_causes(array),
    )


# Headroom ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HeadroomBound:
    """A quantile of the daily minimum headroom over all paths with the computational
    paths counted as failures (lowest headroom) and as survivors (highest headroom).

    Attributes:
        level: ``q``.
        as_failures: Quantile with computational paths at ``-inf``.
        as_survivors: Quantile with computational paths at ``+inf``.
    """

    level: float
    as_failures: float
    as_survivors: float


@dataclass(frozen=True, slots=True)
class HeadroomEstimate:
    """Daily minimum of resources less obligations, by quantile across paths.

    Attributes:
        n_paths: Financial paths.
        computational: Computational paths, excluded.
        distribution: Distribution over the financial paths.
        negative: Share of financial paths whose minimum headroom is below
            ``-NUMERICAL_UNMET_AMOUNT`` (a failure or an overdue obligation beyond numerical
            scale).
        negative_numerical: Share of financial paths whose minimum headroom is negative but
            not below ``-NUMERICAL_UNMET_AMOUNT``: a zero headroom carrying floating-point
            rounding, counted separately.
        threshold: The numerical-scale threshold, USD millions.
        bounds: Quantile bounds for the computational paths.
    """

    n_paths: int
    computational: int
    distribution: DistributionEstimate | None
    negative: Proportion | None
    negative_numerical: Proportion | None
    threshold: float
    bounds: tuple[HeadroomBound, ...]


def _augmented_quantile(sorted_values: FloatArray, extra: int, level: float, low: bool) -> float:
    n = int(sorted_values.shape[0]) + extra
    rank = quantile_rank(level, n)
    if low:
        return -math.inf if rank <= extra else float(sorted_values[rank - extra - 1])
    return float(sorted_values[rank - 1]) if rank <= sorted_values.shape[0] else math.inf


def headroom(summary: SummaryArray, levels: Sequence[float] = HEADROOM_LEVELS) -> HeadroomEstimate:
    """Distribution of the daily minimum headroom across financial paths, with the share
    below ``-NUMERICAL_UNMET_AMOUNT``, the share of numerical scale (negative, not below
    that threshold) counted separately, and quantile bounds for the computational paths.

    Raises:
        EstimateError: If a financial path has no headroom.
    """
    array = check_summary(summary)
    keep = financial_mask(array)
    values = array["min_headroom"][keep].astype(np.float64)
    if np.any(np.isnan(values)):
        raise EstimateError("every financial path records its minimum headroom")
    n = int(values.shape[0])
    c = int(array.shape[0]) - n
    ordered = np.sort(values)
    bounds = (
        tuple(
            HeadroomBound(
                float(q),
                _augmented_quantile(ordered, c, q, low=True),
                _augmented_quantile(ordered, c, q, low=False),
            )
            for q in levels
        )
        if n + c > 0
        else ()
    )
    return HeadroomEstimate(
        n_paths=n,
        computational=c,
        distribution=distribution(values, levels),
        negative=_proportion_or_none(int(np.count_nonzero(values < -NUMERICAL_UNMET_AMOUNT)), n),
        negative_numerical=_proportion_or_none(
            int(np.count_nonzero((values < 0.0) & (values >= -NUMERICAL_UNMET_AMOUNT))), n
        ),
        threshold=NUMERICAL_UNMET_AMOUNT,
        bounds=bounds,
    )


# Solvency, NAV and insolvency ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SolvencyAtFailure:
    """NAV at failure relative to opening NAV.

    Attributes:
        opening_nav: Opening NAV, USD millions.
        ratio_all: NAV at failure over opening NAV, over every failure.
        ratio_economic: The same over economically significant failures.
        positive_all: Share of failures with positive NAV at failure.
        positive_economic: The same over economically significant failures.
    """

    opening_nav: float
    ratio_all: DistributionEstimate | None
    ratio_economic: DistributionEstimate | None
    positive_all: Proportion | None
    positive_economic: Proportion | None


def solvency_at_failure(summary: SummaryArray, opening_nav: float) -> SolvencyAtFailure:
    """NAV at failure relative to opening NAV and the share of failures with positive NAV.

    Raises:
        EstimateError: If the opening NAV is not positive or a failure has no NAV.
    """
    nav = _opening(opening_nav)
    array = check_summary(summary)
    failed = failure_mask(array)
    economic = economic_failure_mask(array)
    values = array["nav_at_failure"]
    if np.any(np.isnan(values[failed])):
        raise EstimateError("every failure records its NAV")
    return SolvencyAtFailure(
        opening_nav=nav,
        ratio_all=distribution(values[failed] / nav),
        ratio_economic=distribution(values[economic] / nav),
        positive_all=_proportion_or_none(
            int(np.count_nonzero(values[failed] > 0.0)), int(np.count_nonzero(failed))
        ),
        positive_economic=_proportion_or_none(
            int(np.count_nonzero(values[economic] > 0.0)), int(np.count_nonzero(economic))
        ),
    )


@dataclass(frozen=True, slots=True)
class NavEstimate:
    """Drawdown distribution, insolvency incidence and NAV at the horizon.

    Attributes:
        opening_nav: Opening NAV, USD millions.
        drawdown: Largest fall of close NAV below its running peak over the financial
            days, USD millions, over financial paths.
        drawdown_share: The same over opening NAV.
        insolvency: Share of financial paths with NAV at or below zero at some close.
        horizon_nav_survivors: NAV at the horizon close of surviving paths, USD millions.
        insolvency_bound_as_events: Insolvency over all paths, computational paths counted
            as insolvent.
        insolvency_bound_as_non_events: The same, counted as solvent.
    """

    opening_nav: float
    drawdown: DistributionEstimate | None
    drawdown_share: DistributionEstimate | None
    insolvency: Proportion | None
    horizon_nav_survivors: DistributionEstimate | None
    insolvency_bound_as_events: float | None
    insolvency_bound_as_non_events: float | None


def _valid_mask(array: SummaryArray) -> BoolArray:
    mask: BoolArray = array["status"] == STATUS_CODES[PathStatus.VALID]
    return mask


def nav_outcomes(summary: SummaryArray, opening_nav: float) -> NavEstimate:
    """Drawdown distribution, insolvency incidence and horizon NAV of surviving paths.

    Raises:
        EstimateError: If the opening NAV is not positive or a value is undefined.
    """
    nav = _opening(opening_nav)
    array = check_summary(summary)
    keep = financial_mask(array)
    n = int(np.count_nonzero(keep))
    c = int(array.shape[0]) - n
    drawdown = array["max_drawdown"][keep]
    insolvent = int(np.count_nonzero(array["first_insolvent_day"][keep] > 0))
    survivors = array["nav_horizon"][_valid_mask(array)]
    total = n + c
    return NavEstimate(
        opening_nav=nav,
        drawdown=distribution(drawdown),
        drawdown_share=distribution(drawdown / nav),
        insolvency=_proportion_or_none(insolvent, n),
        horizon_nav_survivors=distribution(survivors),
        insolvency_bound_as_events=(insolvent + c) / total if total else None,
        insolvency_bound_as_non_events=insolvent / total if total else None,
    )


# Terminal liquidity and cost -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TerminalLiquidity:
    """Free cash at the horizon close of surviving paths, gross and net of the financing
    newly taken on the horizon day.

    Attributes:
        survivors: Surviving paths.
        gross: Free cash at the horizon close, USD millions.
        net: Gross less uncommitted borrowing and standby draws accepted on the horizon day.
        new_borrowing: Uncommitted borrowing accepted on the horizon day.
        new_standby: Standby draws accepted on the horizon day.
        with_new_financing: Share of surviving paths taking new financing on that day.
        note: How the net figure is formed.
    """

    survivors: int
    gross: DistributionEstimate | None
    net: DistributionEstimate | None
    new_borrowing: DistributionEstimate | None
    new_standby: DistributionEstimate | None
    with_new_financing: Proportion | None
    note: str = NET_TERMINAL_NOTE


def terminal_liquidity(summary: SummaryArray) -> TerminalLiquidity:
    """Terminal free cash of surviving paths, gross and net of last-day financing.

    Raises:
        EstimateError: If a surviving path has no terminal free cash.
    """
    array = check_summary(summary)
    valid = _valid_mask(array)
    rows = array[valid]
    gross = rows["terminal_free_cash"]
    if np.any(np.isnan(gross)) or np.any(np.isnan(rows["terminal_free_cash_net"])):
        raise EstimateError("every surviving path records its terminal free cash")
    financed = (rows["terminal_new_borrowing"] > 0.0) | (rows["terminal_new_standby"] > 0.0)
    return TerminalLiquidity(
        survivors=int(rows.shape[0]),
        gross=distribution(gross),
        net=distribution(rows["terminal_free_cash_net"]),
        new_borrowing=distribution(rows["terminal_new_borrowing"]),
        new_standby=distribution(rows["terminal_new_standby"]),
        with_new_financing=_proportion_or_none(int(np.count_nonzero(financed)), int(rows.shape[0])),
    )


@dataclass(frozen=True, slots=True)
class CostEstimate:
    """Costs over the financial days of financial paths, USD millions, costs positive.

    Attributes:
        funding: Funding interest and fees.
        liquidation: Liquidation (transaction) cost.
        total: Funding plus liquidation cost.
        credit_loss: Credit loss recognised, reported separately.
    """

    funding: DistributionEstimate | None
    liquidation: DistributionEstimate | None
    total: DistributionEstimate | None
    credit_loss: DistributionEstimate | None


def total_cost(summary: SummaryArray) -> FloatArray:
    """Funding plus liquidation cost of each path, USD millions."""
    array = check_summary(summary)
    total: FloatArray = array["funding_cost"] + array["liquidation_cost"]
    return total


def costs(summary: SummaryArray) -> CostEstimate:
    """Funding, liquidation and total cost, and credit loss, over financial paths."""
    array = check_summary(summary)
    keep = financial_mask(array)
    return CostEstimate(
        funding=distribution(array["funding_cost"][keep]),
        liquidation=distribution(array["liquidation_cost"][keep]),
        total=distribution(total_cost(array)[keep]),
        credit_loss=distribution(array["credit_loss"][keep]),
    )


# Tail attribution ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TailAttribution:
    """Share of failing paths, and of all paths, that are beyond the regime window's range
    on some day up to the failure (or the horizon).

    Attributes:
        failing: Beyond-range share of failing paths.
        economic_failing: Beyond-range share of economically significant failures.
        all_paths: Beyond-range share of financial paths.
    """

    failing: Proportion | None
    economic_failing: Proportion | None
    all_paths: Proportion | None


def tail_attribution(summary: SummaryArray) -> TailAttribution | None:
    """Tail attribution of a stochastic cell; None for a deterministic scenario.

    Raises:
        EstimateError: If some paths carry flags and others do not.
    """
    array = check_summary(summary)
    flags = array["beyond_range"]
    if array.shape[0] and np.all(flags == -1):
        return None
    if np.any(flags == -1):
        raise EstimateError("beyond-range flags are recorded on every path of a stochastic cell")
    beyond = flags == 1
    keep = financial_mask(array)
    failed = failure_mask(array)
    economic = economic_failure_mask(array)
    return TailAttribution(
        failing=_proportion_or_none(
            int(np.count_nonzero(beyond & failed)), int(np.count_nonzero(failed))
        ),
        economic_failing=_proportion_or_none(
            int(np.count_nonzero(beyond & economic)), int(np.count_nonzero(economic))
        ),
        all_paths=_proportion_or_none(
            int(np.count_nonzero(beyond & keep)), int(np.count_nonzero(keep))
        ),
    )


# Conditional on a dealer default -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WeightedEstimate:
    """A self-normalised weighted estimate with its batched standard error.

    Attributes:
        estimate: ``sum F_n y_n / sum F_n`` over the included paths.
        standard_error: Delete-one-batch jackknife standard error.
        lower: Two-sided normal lower limit.
        upper: Two-sided normal upper limit.
        effective_sample_size: ``(sum F_n)^2 / sum F_n^2`` over the included paths.
        n_paths: Paths included.
        computational: Paths excluded for a non-financial status.
        not_defined: Paths with a financial status left out because the quantity is not
            defined on them (a close-out amount not fixed within the run, for instance).
            These are not computational paths.
        events: Unweighted count of included paths with a non-zero outcome.
        bound_low: Estimate with every computational path at the outcome's lower bound;
            None without declared bounds, and None when ``not_defined`` is not zero, since
            a path on which the quantity is not defined has no unknown outcome to bound.
        bound_high: The same at the upper bound.
        precision: Half-width achieved (no target applies).
    """

    estimate: float
    standard_error: float
    lower: float
    upper: float
    effective_sample_size: float
    n_paths: int
    computational: int
    not_defined: int
    events: int
    bound_low: float | None
    bound_high: float | None
    precision: Precision


def _weighted(
    item: SelfNormalisedEstimate, *, computational: int, not_defined: int
) -> WeightedEstimate:
    if computational + not_defined != item.computational_paths:
        raise EstimateError("the paths left out of a weighted estimate do not add up")
    low, high = item.interval(LEVEL)
    bounded = not_defined == 0
    return WeightedEstimate(
        precision=precision_of(item.estimate, low, high),
        estimate=item.estimate,
        standard_error=item.standard_error,
        lower=low,
        upper=high,
        effective_sample_size=item.effective_sample_size,
        n_paths=item.n_paths,
        computational=computational,
        not_defined=not_defined,
        events=item.events,
        bound_low=item.lower_bound if bounded else None,
        bound_high=item.upper_bound if bounded else None,
    )


def default_weights(summary: SummaryArray) -> FloatArray | None:
    """Weights ``F_n`` of the paired conditional-on-default design; None when the paths
    carry none.

    Raises:
        EstimateError: If some paths carry weights and others do not.
    """
    array = check_summary(summary)
    weights = array["default_weight"].astype(np.float64)
    defined = np.isfinite(weights)
    if not np.any(defined):
        return None
    if not np.all(defined):
        raise EstimateError("every path of a paired design carries its weight")
    return weights


def weighted_mean(
    summary: SummaryArray,
    outcomes: FloatArray,
    *,
    bounds: tuple[float, float] | None,
    batches: int = BATCH_COUNT,
) -> WeightedEstimate | None:
    """Self-normalised weighted mean of a per-path outcome; None when the paths carry no
    weights or fewer than two paths are included. NaN marks a path left out, and the two
    reasons are counted apart: a non-financial status (``computational``), or a financial
    path on which the quantity is not defined (``not_defined``).

    Raises:
        EstimateError: If the weights of the included paths sum to zero.
    """
    array = check_summary(summary)
    weights = default_weights(array)
    if weights is None:
        return None
    values = np.asarray(outcomes, dtype=np.float64)
    left_out = ~np.isfinite(values)
    included = int(values.size - np.count_nonzero(left_out))
    if included < 2:
        return None
    financial = financial_mask(array)
    try:
        estimate = self_normalised(
            weights,
            values,
            array["path_id"].astype(np.int64),
            batches=min(batches, included),
            bounds=bounds,
        )
    except CounterpartyError as exc:
        raise EstimateError(str(exc)) from None
    return _weighted(
        estimate,
        computational=int(np.count_nonzero(left_out & ~financial)),
        not_defined=int(np.count_nonzero(left_out & financial)),
    )


def _indicator(array: SummaryArray, mask: BoolArray) -> FloatArray:
    values: FloatArray = np.where(financial_mask(array), mask.astype(np.float64), np.nan)
    return values


@dataclass(frozen=True, slots=True)
class CloseOutEffect:
    """Close-out consequences of a forced default of one dealer, conditional on the
    default, weighted by ``F_n``.

    Attributes:
        dealer: The defaulted dealer.
        trapped_collateral: Variation margin posted at termination plus the independent
            amount at the dealer's custodian, USD millions.
        payable: Cash payable by the fund at close-out where the amount was fixed.
        fixed_share: Share of paths on which the close-out amount was fixed.
        in_horizon_share: Share of paths whose close-out settled inside the horizon.
        failure_in_horizon: Failure incidence on paths whose close-out settled inside the
            horizon.
        failure_outside_horizon: Failure incidence on the other paths.
    """

    dealer: str
    trapped_collateral: WeightedEstimate | None
    payable: WeightedEstimate | None
    fixed_share: WeightedEstimate | None
    in_horizon_share: WeightedEstimate | None
    failure_in_horizon: WeightedEstimate | None
    failure_outside_horizon: WeightedEstimate | None


def _suffix(dealer: str) -> str:
    if dealer not in SUMMARY_DEALERS:
        raise EstimateError(f"no close-out columns for {dealer!r}")
    return "_a" if dealer == SUMMARY_DEALERS[0] else "_b"


def close_out_effect(summary: SummaryArray, dealer: str) -> CloseOutEffect:
    """Close-out consequences of the forced default of ``dealer`` in its arm of the paired
    design. Every close-out quantity is taken over financial paths on which the dealer's
    default was determined within the run.

    Raises:
        EstimateError: If the dealer is unknown or the paths carry no weights.
    """
    array = check_summary(summary)
    suffix = _suffix(dealer)
    if default_weights(array) is None:
        raise EstimateError("close-out consequences are estimated in the paired design")
    defaulted = (array["default_day" + suffix] > 0) & financial_mask(array)
    trapped = np.where(defaulted, trapped_collateral(array, dealer), np.nan)
    payable_raw = array["closeout_payable" + suffix]
    fixed = defaulted & np.isfinite(payable_raw)
    payable = np.where(fixed, payable_raw, np.nan)
    in_horizon_flag = array["closeout_in_horizon" + suffix] == 1
    failed = failure_mask(array).astype(np.float64)
    inside = np.where(defaulted & in_horizon_flag, failed, np.nan)
    outside = np.where(defaulted & ~in_horizon_flag, failed, np.nan)
    return CloseOutEffect(
        dealer=dealer,
        trapped_collateral=weighted_mean(array, trapped, bounds=None),
        payable=weighted_mean(array, payable, bounds=None),
        fixed_share=weighted_mean(
            array, np.where(defaulted, fixed.astype(np.float64), np.nan), bounds=(0.0, 1.0)
        ),
        in_horizon_share=weighted_mean(
            array,
            np.where(defaulted, in_horizon_flag.astype(np.float64), np.nan),
            bounds=(0.0, 1.0),
        ),
        failure_in_horizon=weighted_mean(array, inside, bounds=(0.0, 1.0)),
        failure_outside_horizon=weighted_mean(array, outside, bounds=(0.0, 1.0)),
    )


@dataclass(frozen=True, slots=True)
class ConditionalEstimate:
    """Quantities of a cell of the paired conditional-on-default design, weighted by
    ``F_n``: conditional on a default of the design's dealer in the forced arm, and the
    same paths and weights without it in the other arm.

    Attributes:
        mode: Arm of the design.
        dealer: Dealer of the design.
        incidence: Contractual failure incidence.
        numerical: Numerical-scale failure incidence.
        economic: Economically significant failure incidence.
        min_headroom: Mean daily minimum headroom.
        close_out: Close-out consequences (forced arm only).
    """

    mode: str
    dealer: str
    incidence: WeightedEstimate | None
    numerical: WeightedEstimate | None
    economic: WeightedEstimate | None
    min_headroom: WeightedEstimate | None
    close_out: CloseOutEffect | None


def conditional_estimate(cell: Cell, summary: SummaryArray) -> ConditionalEstimate | None:
    """Weighted estimates of a cell of the paired design; None for any other cell.

    Raises:
        EstimateError: If a paired cell's paths carry no weights.
    """
    design = cell.default
    if design.mode not in (DefaultMode.FORCED, DefaultMode.SUPPRESSED) or design.dealer is None:
        return None
    array = check_summary(summary)
    if default_weights(array) is None:
        raise EstimateError("the paths of a paired-design cell carry their weights")
    headroom_values = np.where(financial_mask(array), array["min_headroom"], np.nan)
    return ConditionalEstimate(
        mode=str(design.mode),
        dealer=design.dealer,
        incidence=weighted_mean(array, _indicator(array, failure_mask(array)), bounds=(0.0, 1.0)),
        numerical=weighted_mean(
            array, _indicator(array, numerical_failure_mask(array)), bounds=(0.0, 1.0)
        ),
        economic=weighted_mean(
            array, _indicator(array, economic_failure_mask(array)), bounds=(0.0, 1.0)
        ),
        min_headroom=weighted_mean(array, headroom_values, bounds=None),
        close_out=(
            close_out_effect(array, design.dealer) if design.mode is DefaultMode.FORCED else None
        ),
    )


# Deterministic scenarios and flat-path labels ------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScenarioOutcome:
    """Outcome of a deterministic scenario (one path, no draw).

    Attributes:
        status: Path status.
        failed: True for a liquidity failure.
        failure_day: Day of the missed deadline; 0 without failure.
        obligation_class: Class of the failing obligation; None without failure.
        counterparty: Party owed; None without failure.
        position: Event position of the failure; None without failure.
        unmet_amount: Unmet amount, USD millions; NaN without failure.
        numerical: True for a numerical-scale failure.
        nav_at_failure: NAV at the missed deadline; NaN without failure.
        min_headroom: Daily minimum headroom.
        terminal_free_cash: Free cash at the horizon close, gross; NaN on a failing path.
        terminal_free_cash_net: The same net of last-day financing.
    """

    status: str
    failed: bool
    failure_day: int
    obligation_class: str | None
    counterparty: str | None
    position: str | None
    unmet_amount: float
    numerical: bool
    nav_at_failure: float
    min_headroom: float
    terminal_free_cash: float
    terminal_free_cash_net: float


def scenario_outcome(summary: SummaryArray) -> ScenarioOutcome:
    """Outcome of a deterministic scenario's single path.

    Raises:
        EstimateError: If the array does not hold exactly one row.
    """
    array = check_summary(summary)
    if array.shape[0] != 1:
        raise EstimateError("a deterministic scenario has exactly one path")
    item = array[0]
    failed = bool(failure_mask(array)[0])
    valid = bool(_valid_mask(array)[0])
    status = next(str(s) for s, code in STATUS_CODES.items() if code == int(item["status"]))
    return ScenarioOutcome(
        status=status,
        failed=failed,
        failure_day=int(item["failure_day"]),
        obligation_class=str(obligation_class_of(int(item["failure_class"]))) if failed else None,
        counterparty=party_of(int(item["failure_counterparty"])) if failed else None,
        position=position_of(int(item["failure_position"])).name.lower() if failed else None,
        unmet_amount=float(item["unmet_amount"]),
        numerical=bool(item["numerical_unmet"] == 1),
        nav_at_failure=float(item["nav_at_failure"]),
        min_headroom=float(item["min_headroom"]),
        terminal_free_cash=float(item["terminal_free_cash"]) if valid else math.nan,
        terminal_free_cash_net=float(item["terminal_free_cash_net"]) if valid else math.nan,
    )


class FlatPathOutcome(enum.StrEnum):
    """Label of a cell from its flat-market path."""

    NO_FAILURE = "no failure on the flat path"
    FLAT_PATH_FAILURE = "flat-path failure"
    DETERMINISTIC_BOUNDARY = "deterministic boundary"
    UNAVAILABLE = "result unavailable"


@dataclass(frozen=True, slots=True)
class FlatPathLabel:
    """Flat-path label of a policy in a configuration and funding scenario, with the
    stochastic incidence of the matching cell when it belongs to a stochastic design.

    A flat-path failure is a contractual result, never a certainty. It is a deterministic
    boundary only if every simulated path of the stochastic cell fails, or if the failure
    precedes the first day on which a market-dependent inflow can settle.

    Attributes:
        label: The label.
        flat: Outcome of the flat path.
        stochastic_key: Key of the stochastic cell; None outside a stochastic design.
        stochastic: Incidence of the stochastic cell; None outside a stochastic design.
        every_path_fails: True when every financial path of the stochastic cell fails.
        before_market_inflow: True when the failure precedes the first moment at which a
            market-dependent inflow can settle.
        first_market_inflow_day: Day of that moment.
        first_market_inflow_position: Event position of that moment.
    """

    label: FlatPathOutcome
    flat: ScenarioOutcome
    stochastic_key: str | None
    stochastic: IncidenceEstimate | None
    every_path_fails: bool | None
    before_market_inflow: bool
    first_market_inflow_day: int
    first_market_inflow_position: str

    def as_record(self) -> dict[str, object]:
        """Plain-data record."""
        record = plain_record(self)
        record["stochastic"] = None if self.stochastic is None else self.stochastic.as_record()
        return record


def flat_path_label(
    flat_cell: Cell,
    flat: SummaryArray,
    stochastic_cell: Cell | None = None,
    stochastic: SummaryArray | None = None,
    *,
    first_market_inflow: Moment = FIRST_MARKET_INFLOW,
) -> FlatPathLabel:
    """Label a policy's flat-market outcome and, for a regime of a stochastic design, add
    the incidence of the stochastic cell with the same configuration, regime, standby
    limit, terms and policy.

    Raises:
        EstimateError: If the flat cell is not a flat deterministic cell, or the stochastic
            cell does not match it.
    """
    if flat_cell.shock is None or not flat_cell.shock.is_flat:
        raise EstimateError("a flat-path label is taken from a flat-market cell")
    outcome = scenario_outcome(flat)
    incidence: IncidenceEstimate | None = None
    every: bool | None = None
    if (stochastic_cell is None) != (stochastic is None):
        raise EstimateError("a stochastic cell is given with its paths")
    if stochastic_cell is not None and stochastic is not None:
        if not isinstance(flat_cell.funding, FundingRegimeRef):
            raise EstimateError("only a funding regime has a stochastic design")
        same = (
            stochastic_cell.configuration == flat_cell.configuration
            and stochastic_cell.funding == flat_cell.funding
            and stochastic_cell.standby_limit == flat_cell.standby_limit
            and stochastic_cell.policy == flat_cell.policy
            and stochastic_cell.terms == flat_cell.terms
            and stochastic_cell.sensitivity == flat_cell.sensitivity
            and stochastic_cell.stochastic
            and stochastic_cell.default.mode is DefaultMode.NONE
        )
        if not same:
            raise EstimateError("the stochastic cell does not match the flat cell")
        incidence = failure_incidence(stochastic)
        if incidence.contractual is not None:
            every = incidence.contractual.events == incidence.contractual.trials
    before = (
        outcome.failed
        and outcome.position is not None
        and Moment(outcome.failure_day, EventPosition[outcome.position.upper()])
        < first_market_inflow
    )
    if outcome.status not in (str(PathStatus.VALID), str(PathStatus.LIQUIDITY_FAILURE)):
        label = FlatPathOutcome.UNAVAILABLE
    elif not outcome.failed:
        label = FlatPathOutcome.NO_FAILURE
    elif before or every is True:
        label = FlatPathOutcome.DETERMINISTIC_BOUNDARY
    else:
        label = FlatPathOutcome.FLAT_PATH_FAILURE
    return FlatPathLabel(
        label=label,
        flat=outcome,
        stochastic_key=None if stochastic_cell is None else stochastic_cell.key,
        stochastic=incidence,
        every_path_fails=every,
        before_market_inflow=before,
        first_market_inflow_day=first_market_inflow.day,
        first_market_inflow_position=first_market_inflow.position.name.lower(),
    )


# Cell aggregate ------------------------------------------------------------------------------


AGGREGATE_SECTIONS: Final = (
    "failure_incidence",
    "survival",
    "shortfall",
    "headroom",
    "solvency_at_failure",
    "nav",
    "terminal_liquidity",
    "costs",
    "tail_attribution",
    "conditional",
)
"""Sections of the aggregate of a stochastic cell."""


def cell_aggregate(
    cell: Cell,
    summary: SummaryArray,
    *,
    opening_nav: float,
    horizon: int = HORIZON_DAYS,
) -> dict[str, object]:
    """Aggregate of one cell from its final paths in path-identifier order: every per-cell
    estimate with its context, path counts and status.

    Raises:
        EstimateError: If the paths are not in identifier order, or an estimate cannot be
            formed.
    """
    array = check_summary(summary)
    ids = array["path_id"]
    if array.shape[0] > 1 and np.any(np.diff(ids) <= 0):
        raise EstimateError("paths are in increasing identifier order")
    counts = path_counts(array)
    record: dict[str, object] = {
        "context": plain_record(CellContext.of(cell)),
        "counts": counts.as_record(),
        "status": counts.status,
        "numerical_unmet_threshold": NUMERICAL_UNMET_AMOUNT,
    }
    if not cell.stochastic:
        record["scenario"] = plain_record(scenario_outcome(array))
        return record
    surv = survival(array, horizon)
    tail = tail_attribution(array)
    conditional = conditional_estimate(cell, array)
    record.update(
        {
            "failure_incidence": failure_incidence(array).as_record(),
            "survival": None if surv is None else plain_record(surv),
            "shortfall": plain_record(shortfall(array, opening_nav)),
            "headroom": plain_record(headroom(array)),
            "solvency_at_failure": plain_record(solvency_at_failure(array, opening_nav)),
            "nav": plain_record(nav_outcomes(array, opening_nav)),
            "terminal_liquidity": plain_record(terminal_liquidity(array)),
            "costs": plain_record(costs(array)),
            "tail_attribution": None if tail is None else plain_record(tail),
            "conditional": None if conditional is None else plain_record(conditional),
        }
    )
    return record


# Exposure ------------------------------------------------------------------------------------


def _finite_list(values: FloatArray) -> list[float | None]:
    return [float(v) if math.isfinite(float(v)) else None for v in np.asarray(values).tolist()]


def exposure_profile_record(profile: ExposureProfile) -> dict[str, object]:
    """Record of one exposure profile: expected exposure with its standard error, EPE and
    effective EPE, potential future exposure at each level with its order-statistic
    interval and whether the precision target (interval no wider than 10% of the estimate,
    or the point mass at zero reported) is met, and the probability of positive exposure."""
    key = profile.key
    return {
        "netting_set": key.netting_set,
        "measure": str(key.measure),
        "margin_period": key.margin_period,
        "move": key.jump,
        "n_paths": profile.n_paths,
        "expected": _finite_list(profile.expected),
        "expected_standard_error": _finite_list(profile.expected_standard_error),
        "epe": profile.epe,
        "effective_epe": profile.effective_epe,
        "potential_future_exposure": [
            {
                "level": q.level,
                "confidence": q.confidence,
                "coverage": q.coverage,
                "value": _finite_list(q.value),
                "lower": _finite_list(q.lower),
                "upper": _finite_list(q.upper),
                "precision_met": [bool(v) for v in q.precision_met().tolist()],
                "precision_target": PFE_RELATIVE_WIDTH_TARGET,
                "days_target_not_met": int(np.count_nonzero(~q.precision_met()[1:])),
            }
            for q in profile.quantiles
        ],
        "positive_share": _finite_list(profile.positive.share),
        "zero_mass": _finite_list(profile.positive.zero_mass),
        "positive_lower": _finite_list(profile.positive.clopper_pearson_lower),
        "positive_upper": _finite_list(profile.positive.clopper_pearson_upper),
    }


def exposure_record(result: ExposureResult) -> dict[str, object]:
    """Record of every exposure profile of an exposure-only run, per netting set and in
    aggregate, current and close-out, the close-out measures split into replacement cost
    and posted collateral."""
    ids = np.asarray(result.path_ids)
    return {
        "n_paths": result.n_paths,
        "first_path_id": int(ids.min()) if ids.size else None,
        "last_path_id": int(ids.max()) if ids.size else None,
        "horizon": result.horizon,
        "netting_sets": [*result.dealers, _AGGREGATE_LABEL],
        "margin_periods": list(result.margin_periods),
        "moves": list(result.moves),
        "levels": list(result.levels),
        "profiles": [exposure_profile_record(result.profiles[k]) for k in result.profiles],
    }


__all__ = [
    "AGGREGATE_SECTIONS",
    "DISTRIBUTION_LEVELS",
    "FIRST_MARKET_INFLOW",
    "HEADROOM_LEVELS",
    "HORIZON_DAYS",
    "LEVEL",
    "NET_TERMINAL_NOTE",
    "NONE_OBSERVED",
    "NOT_VERIFIED",
    "NO_FAILURE_OBSERVED",
    "NO_TARGET",
    "PAIRED_TARGET_FLOOR",
    "PAIRED_TARGET_RULE",
    "PAIRED_TARGET_SHARE",
    "REPORTED",
    "RESOLUTION_NOTE",
    "CauseCount",
    "CellContext",
    "CloseOutEffect",
    "ConditionalEstimate",
    "CostEstimate",
    "DistributionEstimate",
    "EstimateError",
    "FlatPathLabel",
    "FlatPathOutcome",
    "HeadroomBound",
    "HeadroomEstimate",
    "IncidenceEstimate",
    "NavEstimate",
    "PathCounts",
    "Precision",
    "Proportion",
    "QuantileEstimate",
    "ScenarioOutcome",
    "ShortfallEstimate",
    "SolvencyAtFailure",
    "SurvivalEstimate",
    "TailAttribution",
    "TerminalLiquidity",
    "WeightedEstimate",
    "cell_aggregate",
    "close_out_effect",
    "conditional_estimate",
    "costs",
    "default_weights",
    "distribution",
    "exposure_profile_record",
    "exposure_record",
    "failure_causes",
    "failure_incidence",
    "flat_path_label",
    "headroom",
    "nav_outcomes",
    "paired_target",
    "path_counts",
    "plain",
    "plain_record",
    "precision_of",
    "proportion",
    "quantiles",
    "scenario_outcome",
    "shortfall",
    "solvency_at_failure",
    "survival",
    "tail_attribution",
    "terminal_liquidity",
    "total_cost",
    "weighted_mean",
    "wilson_interval",
    "zero_event_bound",
]
