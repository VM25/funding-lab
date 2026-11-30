"""Default sampling: unit-exponential thresholds, unconditional default days, defaults
forced conditional on occurring within the horizon, and the default-timing check at
independence.

* **Thresholds.** One unit-exponential threshold ``E`` per dealer per path from the
  dealer's threshold stream, ``default_thresholds(root seed, dealer, block)``. A threshold
  depends only on the root seed, the dealer and the global path identifier, so the same
  thresholds serve every ``beta``, intensity preset, policy, recovery rate, close-out
  period, default-contingent move and funding scenario.
* **Unconditional default.** ``tau = min{t in 1..H : Lambda(t) >= E}``; no default when
  ``Lambda(H) < E``. Since ``E`` is unit-exponential and independent of the market,
  ``P(tau <= t | path) = 1 - exp(-Lambda(t))``.
* **Default forced conditional on occurring.** With ``F_n = 1 - exp(-Lambda_n(H))`` and
  ``U = F_n (1 - exp(-E))``, ``tau = min{t : 1 - exp(-Lambda(t)) >= U}``. As
  ``1 - exp(-E)`` is uniform, ``P(tau <= t | path, default) = (1 - exp(-Lambda(t))) / F_n``:
  the forced day has its correct distribution given default and the path. Each path
  carries the weight ``F_n``; the no-default arm of a paired comparison uses the same
  weights.
* **Paired arms.** ``arm_outcomes`` runs the forced-default arm and the no-default arm of
  each path on the same market path, each with the default-contingent move of its own
  schedule applied after sampling.
* **Default timing at independence.** At ``beta = 0`` the intensity is the target
  ``lambda*`` on every path, so the default day has the law
  ``P(tau = t) = S*(t - 1) - S*(t)``, ``S*(t) = exp(-lambda* sum_{s <= t} delta_s)``, and
  ``P(no default) = S*(H)``. The histogram of sampled days 1..H and survival is tested by
  one chi-square goodness-of-fit test per preset, adjacent cells with an expected count
  below 5 pooled, Holm-corrected across presets.

Intensities enter only as ``IntensityPaths``; every array is in the row order of its path
identifiers.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import stats

from marginbound.counterparty.jump import DefaultContingentMove, shifted_market_states
from marginbound.counterparty.types import (
    DEALER_A,
    DEALERS,
    DEFAULT_TIMING_LEVEL,
    DEFAULT_TIMING_PATHS,
    HORIZON_DAYS,
    INTENSITY_PRESETS,
    POOLING_MIN_EXPECTED,
    CounterpartyError,
    CounterpartyTimeline,
    DealerDefault,
    DefaultSchedule,
    FloatArray,
    IntArray,
    IntensityPaths,
    IntensityPreset,
)
from marginbound.market.state import MarketState
from marginbound.market.streams import (
    ROOT_SEED,
    VERIFICATION,
    PathBlock,
    Purpose,
    default_thresholds,
    purpose_of,
)

BoolArray = npt.NDArray[np.bool_]

NO_DEFAULT: Final = 0
"""Default day recorded for a path on which the dealer does not default."""


def _ids(path_ids: IntArray) -> IntArray:
    ids = np.asarray(path_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or ids.shape[0] == 0:
        raise CounterpartyError("path identifiers are a non-empty one-dimensional integer array")
    return ids.astype(np.int64)


def _thresholds(values: FloatArray, rows: int) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (rows,):
        raise CounterpartyError(f"thresholds must have shape ({rows},)")
    if not np.all(np.isfinite(array)) or np.any(array <= 0.0):
        raise CounterpartyError("a threshold is finite and positive")
    return array


def block_of(path_ids: IntArray) -> PathBlock:
    """The block of consecutive paths of one purpose with these identifiers, in order.

    Raises:
        CounterpartyError: If the identifiers are not consecutive paths of one purpose.
    """
    ids = _ids(path_ids)
    purpose, start = purpose_of(int(ids[0]))
    block = PathBlock(purpose, start, int(ids.shape[0]))
    if not np.array_equal(block.path_ids, ids):
        raise CounterpartyError("path identifiers are not consecutive paths of one purpose")
    return block


# Thresholds ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThresholdSet:
    """Unit-exponential default thresholds of each dealer on a block of paths.

    Attributes:
        path_ids: Global path identifiers, shape (paths,).
        values: Threshold ``E`` of each dealer, each of shape (paths,).

    Raises:
        CounterpartyError: If a threshold array has the wrong shape or a value that is not
            finite and positive.
    """

    path_ids: IntArray
    values: Mapping[str, FloatArray]

    def __post_init__(self) -> None:
        ids = _ids(self.path_ids)
        if not self.values:
            raise CounterpartyError("a threshold set holds at least one dealer")
        checked = {
            dealer: _thresholds(array, ids.shape[0]) for dealer, array in self.values.items()
        }
        object.__setattr__(self, "path_ids", ids)
        object.__setattr__(self, "values", checked)

    @classmethod
    def for_block(
        cls,
        block: PathBlock,
        dealers: Sequence[str] = DEALERS,
        *,
        root_seed: int = ROOT_SEED,
    ) -> ThresholdSet:
        """Thresholds of the dealers on a block, from their threshold streams."""
        if not dealers or len(set(dealers)) != len(dealers):
            raise CounterpartyError("dealers are distinct and at least one")
        return cls(
            block.path_ids,
            {dealer: default_thresholds(root_seed, dealer, block) for dealer in dealers},
        )

    @classmethod
    def for_paths(
        cls,
        path_ids: IntArray,
        dealers: Sequence[str] = DEALERS,
        *,
        root_seed: int = ROOT_SEED,
    ) -> ThresholdSet:
        """Thresholds of the dealers on the consecutive paths with these identifiers, the
        same block as their market paths."""
        return cls.for_block(block_of(path_ids), dealers, root_seed=root_seed)

    @property
    def n_paths(self) -> int:
        """Number of paths."""
        return int(self.path_ids.shape[0])

    @property
    def dealers(self) -> tuple[str, ...]:
        """Dealers of the set."""
        return tuple(self.values)

    def of(self, dealer: str) -> FloatArray:
        """Thresholds of one dealer.

        Raises:
            CounterpartyError: If the set has no thresholds for the dealer.
        """
        if dealer not in self.values:
            raise CounterpartyError(f"no thresholds for {dealer!r}")
        return self.values[dealer]


# Unconditional defaults ---------------------------------------------------------------------


def _check_alignment(intensity: IntensityPaths, path_ids: IntArray) -> None:
    if not np.array_equal(np.asarray(intensity.path_ids), path_ids):
        raise CounterpartyError(
            f"the intensity of {intensity.dealer} and the thresholds are not on the same paths "
            "in the same order"
        )


def first_passage_days(cumulative: FloatArray, thresholds: FloatArray) -> IntArray:
    """``tau = min{t >= 1 : cumulative(t) >= threshold}`` by path, ``NO_DEFAULT`` when no
    day reaches it.

    Args:
        cumulative: Non-decreasing quantity by path and day, shape (paths, days + 1),
            column 0 for day 0 and not used.
        thresholds: Level to reach by path, shape (paths,).
    """
    values = np.asarray(cumulative, dtype=np.float64)
    levels = np.asarray(thresholds, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2 or levels.shape != (values.shape[0],):
        raise CounterpartyError("cumulative values (paths, days + 1) and levels (paths,)")
    reached = values[:, 1:] >= levels[:, None]
    days: IntArray = np.argmax(reached, axis=1).astype(np.int64) + 1
    days[~reached[:, -1]] = NO_DEFAULT
    return days


def default_days(intensity: IntensityPaths, thresholds: FloatArray) -> IntArray:
    """Default day of a dealer by path: the first day on which cumulative intensity
    reaches the threshold, ``NO_DEFAULT`` when ``Lambda(H) < E``.

    Raises:
        CounterpartyError: If the shapes disagree or a threshold is invalid.
    """
    cumulative = np.asarray(intensity.cumulative)
    levels = _thresholds(thresholds, int(cumulative.shape[0]))
    return first_passage_days(cumulative, levels)


@dataclass(frozen=True, slots=True)
class DefaultDraws:
    """Sampled default days of the dealers on a block of paths.

    Attributes:
        path_ids: Global path identifiers, shape (paths,).
        days: Default day of each dealer by path, ``NO_DEFAULT`` for none, shape (paths,).
        thresholds: Threshold of each dealer by path, shape (paths,).
    """

    path_ids: IntArray
    days: Mapping[str, IntArray]
    thresholds: Mapping[str, FloatArray]

    def __post_init__(self) -> None:
        ids = _ids(self.path_ids)
        if set(self.days) != set(self.thresholds) or not self.days:
            raise CounterpartyError("default days and thresholds name the same dealers")
        for dealer, array in self.days.items():
            days = np.asarray(array)
            if days.shape != ids.shape or days.dtype.kind not in "iu":
                raise CounterpartyError(f"default days of {dealer} must be integers by path")
            if np.any(days < 0) or np.any(days > HORIZON_DAYS):
                raise CounterpartyError(f"a default day is 0 (none) or in 1..{HORIZON_DAYS}")
            _thresholds(self.thresholds[dealer], ids.shape[0])

    @property
    def n_paths(self) -> int:
        """Number of paths."""
        return int(np.asarray(self.path_ids).shape[0])

    @property
    def dealers(self) -> tuple[str, ...]:
        """Dealers sampled."""
        return tuple(self.days)

    def defaulted(self, dealer: str) -> BoolArray:
        """True on the paths where the dealer defaults within the horizon."""
        if dealer not in self.days:
            raise CounterpartyError(f"no default draws for {dealer!r}")
        flags: BoolArray = np.asarray(self.days[dealer]) > NO_DEFAULT
        return flags

    def joint(self) -> BoolArray:
        """True on the paths where every sampled dealer defaults within the horizon."""
        flags = np.ones(self.n_paths, dtype=bool)
        for dealer in self.days:
            flags &= self.defaulted(dealer)
        return flags

    def schedule(self, row: int, *, exclude: Iterable[str] = ()) -> DefaultSchedule:
        """Default schedule of one path, leaving out the dealers in ``exclude``."""
        left_out = set(exclude)
        return DefaultSchedule(
            tuple(
                DealerDefault(dealer, int(days[row]), float(self.thresholds[dealer][row]))
                for dealer, days in self.days.items()
                if dealer not in left_out and int(days[row]) != NO_DEFAULT
            ),
            int(np.asarray(self.path_ids)[row]),
        )

    def schedules(self) -> tuple[DefaultSchedule, ...]:
        """Default schedule of every path, in row order."""
        return tuple(self.schedule(row) for row in range(self.n_paths))


def sample_defaults(
    intensities: Sequence[IntensityPaths], thresholds: ThresholdSet
) -> DefaultDraws:
    """Unconditional default days of each dealer from its intensity and its threshold.

    Raises:
        CounterpartyError: If a dealer appears twice, has no thresholds, or its intensity
            is on other paths than the thresholds.
    """
    if not intensities:
        raise CounterpartyError("at least one intensity is needed")
    dealers = [item.dealer for item in intensities]
    if len(set(dealers)) != len(dealers):
        raise CounterpartyError("each dealer's intensity is given once")
    days: dict[str, IntArray] = {}
    used: dict[str, FloatArray] = {}
    for intensity in intensities:
        _check_alignment(intensity, thresholds.path_ids)
        levels = thresholds.of(intensity.dealer)
        days[intensity.dealer] = default_days(intensity, levels)
        used[intensity.dealer] = levels
    return DefaultDraws(thresholds.path_ids, days, used)


# Defaults conditional on occurring ----------------------------------------------------------


def conditional_default_days(intensity: IntensityPaths, thresholds: FloatArray) -> IntArray:
    """Default day forced conditional on a default within the horizon:
    ``tau = min{t : 1 - exp(-Lambda(t)) >= F_n (1 - exp(-E))}``. ``NO_DEFAULT`` only on
    paths with ``F_n = 0``, whose weight is zero.

    Raises:
        CounterpartyError: If the shapes disagree or a threshold is invalid.
    """
    cumulative = np.asarray(intensity.cumulative, dtype=np.float64)
    levels = _thresholds(thresholds, int(cumulative.shape[0]))
    probability = -np.expm1(-cumulative)
    horizon = intensity.horizon_probability()
    target = horizon * -np.expm1(-levels)
    days = first_passage_days(probability, target)
    possible = horizon > 0.0
    if np.any(days[possible] == NO_DEFAULT):
        raise CounterpartyError("a forced default fell outside the horizon")
    days[~possible] = NO_DEFAULT
    return days


@dataclass(frozen=True, slots=True)
class ConditionalDefaults:
    """Defaults of one dealer forced conditional on occurring within the horizon.

    Attributes:
        dealer: Dealer forced to default.
        path_ids: Global path identifiers, shape (paths,).
        days: Forced default day by path; ``NO_DEFAULT`` only where the weight is 0.
        weights: ``F_n = 1 - exp(-Lambda_n(H))``, the probability given the path of a
            default within the horizon, shape (paths,).
        thresholds: Threshold ``E`` by path, shape (paths,).
        annual_intensity: Target ``lambda*`` of the intensity.
        beta: Dependence parameter of the intensity.
    """

    dealer: str
    path_ids: IntArray
    days: IntArray
    weights: FloatArray
    thresholds: FloatArray
    annual_intensity: float
    beta: float

    def __post_init__(self) -> None:
        ids = _ids(self.path_ids)
        days = np.asarray(self.days)
        weights = np.asarray(self.weights, dtype=np.float64)
        if days.shape != ids.shape or days.dtype.kind not in "iu":
            raise CounterpartyError("forced default days are integers by path")
        if weights.shape != ids.shape or not np.all((weights >= 0.0) & (weights <= 1.0)):
            raise CounterpartyError("weights are probabilities by path")
        if np.any((days == NO_DEFAULT) != (weights == 0.0)):
            raise CounterpartyError("a forced default exists exactly where the weight is positive")
        if np.any(days < 0) or np.any(days > HORIZON_DAYS):
            raise CounterpartyError(f"a default day is 0 (none) or in 1..{HORIZON_DAYS}")
        _thresholds(self.thresholds, ids.shape[0])

    @property
    def n_paths(self) -> int:
        """Number of paths."""
        return int(np.asarray(self.path_ids).shape[0])

    @property
    def effective_sample_size(self) -> float:
        """``(sum F_n)^2 / sum F_n^2``; 0 when every weight is 0."""
        weights = np.asarray(self.weights)
        square = float(np.sum(weights * weights))
        return 0.0 if square == 0.0 else float(np.sum(weights)) ** 2 / square

    def _others(self, row: int, others: DefaultDraws | None) -> tuple[DealerDefault, ...]:
        if others is None:
            return ()
        if not np.array_equal(np.asarray(others.path_ids), np.asarray(self.path_ids)):
            raise CounterpartyError("the other dealers' draws are on other paths")
        return others.schedule(row, exclude=(self.dealer,)).defaults

    def forced_schedule(self, row: int, others: DefaultDraws | None = None) -> DefaultSchedule:
        """Schedule of the forced-default arm of one path; the other dealers' unconditional
        defaults are kept when ``others`` is given, otherwise they do not default.

        Raises:
            CounterpartyError: If the path's weight is zero, so no default can be forced.
        """
        day = int(np.asarray(self.days)[row])
        if day == NO_DEFAULT:
            raise CounterpartyError("no default can be forced on a path with zero weight")
        forced = DealerDefault(self.dealer, day, float(np.asarray(self.thresholds)[row]), True)
        return DefaultSchedule(
            (forced, *self._others(row, others)), int(np.asarray(self.path_ids)[row])
        )

    def no_default_schedule(self, row: int, others: DefaultDraws | None = None) -> DefaultSchedule:
        """Schedule of the no-default arm of one path: the dealer's intensity is zero; the
        other dealers' unconditional defaults are kept when ``others`` is given."""
        return DefaultSchedule(self._others(row, others), int(np.asarray(self.path_ids)[row]))

    def arms(
        self, others: DefaultDraws | None = None
    ) -> tuple[tuple[DefaultSchedule, DefaultSchedule] | None, ...]:
        """(forced, no-default) schedules of every path in row order; None for a path with
        zero weight."""
        return tuple(
            None
            if int(np.asarray(self.days)[row]) == NO_DEFAULT
            else (self.forced_schedule(row, others), self.no_default_schedule(row, others))
            for row in range(self.n_paths)
        )


def sample_conditional_defaults(
    intensity: IntensityPaths, thresholds: ThresholdSet | FloatArray
) -> ConditionalDefaults:
    """Defaults of a dealer forced conditional on occurring within the horizon, from its
    intensity and its threshold stream, with the weights ``F_n``.

    Raises:
        CounterpartyError: If the intensity and the thresholds are on other paths.
    """
    ids = np.asarray(intensity.path_ids, dtype=np.int64)
    if isinstance(thresholds, ThresholdSet):
        _check_alignment(intensity, thresholds.path_ids)
        levels = thresholds.of(intensity.dealer)
    else:
        levels = _thresholds(thresholds, int(ids.shape[0]))
    return ConditionalDefaults(
        dealer=intensity.dealer,
        path_ids=ids,
        days=conditional_default_days(intensity, levels),
        weights=intensity.horizon_probability(),
        thresholds=levels,
        annual_intensity=intensity.annual_intensity,
        beta=intensity.beta,
    )


type ArmRunner = Callable[[DefaultSchedule, tuple[MarketState, ...]], float]
"""Runs one path of the integrated institution with a default schedule on market states
and returns its outcome (NaN for a non-financial status)."""


@dataclass(frozen=True, slots=True)
class ArmOutcomes:
    """Outcomes of the two arms of a paired default comparison, in row order.

    Attributes:
        with_default: Outcome with the dealer's default forced.
        without_default: Outcome with the dealer's intensity set to zero.
        move: Default-contingent move ``J`` applied to the market states.
    """

    with_default: FloatArray
    without_default: FloatArray
    move: float


def arm_outcomes(
    sample: ConditionalDefaults,
    states_of: Callable[[int], Sequence[MarketState]],
    run: ArmRunner,
    *,
    move: float | DefaultContingentMove = 0.0,
    others: DefaultDraws | None = None,
) -> ArmOutcomes:
    """Run both arms of every path of a conditional sample on the same market path.

    Each arm's market states carry the default-contingent move for the defaults of its own
    schedule; the schedules were sampled from the path without the move. On a path with
    zero weight no default can be forced: its no-default outcome is used for both arms,
    so it enters the unweighted no-default mean and contributes nothing to the weighted
    quantities.

    Args:
        sample: Forced defaults with their weights.
        states_of: Market states of a row of the sample, unshifted, from day 0.
        run: Runner of one path with a fresh institution and fresh components.
        move: Default-contingent move ``J``.
        others: Unconditional defaults of the other dealers, kept in both arms.
    """
    level = move if isinstance(move, DefaultContingentMove) else DefaultContingentMove(move)
    with_default = np.empty(sample.n_paths)
    without_default = np.empty(sample.n_paths)
    for row in range(sample.n_paths):
        states = tuple(states_of(row))
        none = sample.no_default_schedule(row, others)
        without_default[row] = run(none, shifted_market_states(states, none, level))
        if int(np.asarray(sample.days)[row]) == NO_DEFAULT:
            with_default[row] = without_default[row]
            continue
        forced = sample.forced_schedule(row, others)
        with_default[row] = run(forced, shifted_market_states(states, forced, level))
    return ArmOutcomes(with_default, without_default, level.move)


# Default timing at independence -------------------------------------------------------------


def independent_default_probabilities(
    timeline: CounterpartyTimeline, annual_intensity: float, horizon: int = HORIZON_DAYS
) -> tuple[FloatArray, float]:
    """Law of the default day at independence: ``P(tau = t)`` for days 0 to the horizon
    (0 at day 0), and ``P(no default within the horizon)``.

    Raises:
        CounterpartyError: If the intensity or the horizon is invalid.
    """
    if not 1 <= horizon <= timeline.horizon:
        raise CounterpartyError("the horizon lies within the timeline's")
    cumulative = timeline.target_cumulative_probability(annual_intensity)[: horizon + 1]
    survival = 1.0 - cumulative
    probability = np.zeros(horizon + 1)
    probability[1:] = cumulative[1:] - cumulative[:-1]
    return probability, float(survival[-1])


def independent_default_days(
    thresholds: FloatArray,
    timeline: CounterpartyTimeline,
    annual_intensity: float,
    horizon: int = HORIZON_DAYS,
) -> IntArray:
    """Default days at ``beta = 0``, where cumulative intensity is
    ``lambda* sum_{s <= t} delta_s`` on every path; ``NO_DEFAULT`` when it stays below the
    threshold.

    Raises:
        CounterpartyError: If a threshold or the intensity is invalid.
    """
    array = np.asarray(thresholds, dtype=np.float64)
    if array.ndim != 1:
        raise CounterpartyError("thresholds are one-dimensional by path")
    levels = _thresholds(array, int(array.shape[0]))
    if not (math.isfinite(annual_intensity) and annual_intensity >= 0.0):
        raise CounterpartyError("an intensity is finite and non-negative")
    elapsed = np.cumsum(timeline.intensity_year_fractions()[: horizon + 1])
    cumulative = annual_intensity * elapsed
    days: IntArray = np.searchsorted(cumulative[1:], levels, side="left").astype(np.int64) + 1
    days[days > horizon] = NO_DEFAULT
    return days


def pooled_cells(expected: FloatArray, minimum: float = POOLING_MIN_EXPECTED) -> list[list[int]]:
    """Adjacent cells merged in order until each group's expected count reaches
    ``minimum``; a short last group joins the one before it.

    Raises:
        CounterpartyError: If the total expected count is below the minimum.
    """
    values = np.asarray(expected, dtype=np.float64)
    if float(values.sum()) < minimum:
        raise CounterpartyError("the expected counts are too small to form one cell")
    groups: list[list[int]] = []
    current: list[int] = []
    total = 0.0
    for index, value in enumerate(values):
        current.append(index)
        total += float(value)
        if total >= minimum:
            groups.append(current)
            current, total = [], 0.0
    if current:
        if groups:
            groups[-1].extend(current)
        else:
            groups.append(current)
    return groups


@dataclass(frozen=True, slots=True)
class DefaultTimingTest:
    """Chi-square goodness-of-fit test of the default-day histogram at independence.

    Attributes:
        annual_intensity: ``lambda*``.
        n_paths: Paths sampled.
        counts: Defaults by day, days 0 to the horizon (0 at day 0).
        survivors: Paths with no default within the horizon.
        expected: Expected defaults by day, same shape.
        expected_survivors: Expected survivors.
        cells: Cells after pooling, survival included.
        statistic: Pearson chi-square statistic.
        degrees_of_freedom: Cells less one.
        p_value: Upper-tail probability of the statistic.
        preset: Name of the intensity preset, if any.
    """

    annual_intensity: float
    n_paths: int
    counts: IntArray
    survivors: int
    expected: FloatArray
    expected_survivors: float
    cells: int
    statistic: float
    degrees_of_freedom: int
    p_value: float
    preset: str | None = None


def default_timing_test(
    days: IntArray,
    timeline: CounterpartyTimeline,
    annual_intensity: float,
    horizon: int = HORIZON_DAYS,
    *,
    min_expected: float = POOLING_MIN_EXPECTED,
    preset: str | None = None,
) -> DefaultTimingTest:
    """Chi-square test of sampled default days against their law at independence: cells
    for days 1 to the horizon and survival, adjacent day cells pooled until each expected
    count reaches ``min_expected``.

    Raises:
        CounterpartyError: If the days are invalid or too few paths give a test.
    """
    sampled = np.asarray(days)
    if sampled.ndim != 1 or sampled.dtype.kind not in "iu" or sampled.shape[0] == 0:
        raise CounterpartyError("default days are a non-empty integer array")
    if np.any(sampled < 0) or np.any(sampled > horizon):
        raise CounterpartyError(f"a default day is 0 (none) or in 1..{horizon}")
    n_paths = int(sampled.shape[0])
    probability, survival = independent_default_probabilities(timeline, annual_intensity, horizon)
    counts = np.bincount(sampled, minlength=horizon + 1).astype(np.int64)
    survivors = int(counts[NO_DEFAULT])
    counts[NO_DEFAULT] = 0
    expected = probability * n_paths
    expected_survivors = survival * n_paths
    if expected_survivors < min_expected:
        raise CounterpartyError("the survival cell's expected count is below the minimum")
    observed_cells = [float(survivors)]
    expected_cells = [expected_survivors]
    if float(expected[1:].sum()) >= min_expected:
        for group in pooled_cells(expected[1:], min_expected):
            columns = [index + 1 for index in group]
            observed_cells.append(float(counts[columns].sum()))
            expected_cells.append(float(expected[columns].sum()))
    else:
        observed_cells[0] += float(counts[1:].sum())
        expected_cells[0] += float(expected[1:].sum())
    observed = np.asarray(observed_cells)
    expect = np.asarray(expected_cells)
    cells = int(observed.shape[0])
    if cells < 2:
        raise CounterpartyError("too few paths: fewer than two cells after pooling")
    statistic = float(np.sum((observed - expect) ** 2 / expect))
    dof = cells - 1
    return DefaultTimingTest(
        annual_intensity=float(annual_intensity),
        n_paths=n_paths,
        counts=counts,
        survivors=survivors,
        expected=expected,
        expected_survivors=expected_survivors,
        cells=cells,
        statistic=statistic,
        degrees_of_freedom=dof,
        p_value=float(stats.chi2.sf(statistic, dof)),
        preset=preset,
    )


def holm_rejections(p_values: Sequence[float], level: float) -> tuple[bool, ...]:
    """Holm step-down decisions at family-wise ``level``: True where the hypothesis is
    rejected.

    Raises:
        CounterpartyError: If the level or a p-value is outside (0, 1] or [0, 1].
    """
    if not 0.0 < level < 1.0:
        raise CounterpartyError("a test level is in (0, 1)")
    values = [float(p) for p in p_values]
    if any(not 0.0 <= p <= 1.0 for p in values):
        raise CounterpartyError("p-values are in [0, 1]")
    count = len(values)
    rejected = [False] * count
    for rank, index in enumerate(sorted(range(count), key=lambda i: (values[i], i))):
        if values[index] > level / (count - rank):
            break
        rejected[index] = True
    return tuple(rejected)


@dataclass(frozen=True, slots=True)
class DefaultTimingCheck:
    """Default-timing check at independence across intensity presets.

    Attributes:
        tests: One test per preset.
        level: Family-wise level.
        rejected: Holm decision per test.
        dealer: Dealer whose threshold stream was sampled.
        purpose: Label of the path set sampled.
    """

    tests: tuple[DefaultTimingTest, ...]
    level: float
    rejected: tuple[bool, ...]
    dealer: str
    purpose: str

    @property
    def passed(self) -> bool:
        """True when no preset's test is rejected."""
        return not any(self.rejected)


def default_timing_check(
    timeline: CounterpartyTimeline,
    presets: Sequence[IntensityPreset] = INTENSITY_PRESETS,
    *,
    n_paths: int = DEFAULT_TIMING_PATHS,
    purpose: Purpose = VERIFICATION,
    dealer: str = DEALER_A,
    level: float = DEFAULT_TIMING_LEVEL,
    root_seed: int = ROOT_SEED,
    horizon: int = HORIZON_DAYS,
) -> DefaultTimingCheck:
    """Default-timing check at independence on the dealer's thresholds of ``n_paths``
    paths of ``purpose``: one chi-square test per preset, Holm-corrected at ``level``.

    Raises:
        CounterpartyError: If no preset is given or a test cannot be formed.
    """
    if not presets:
        raise CounterpartyError("at least one preset is tested")
    thresholds = default_thresholds(root_seed, dealer, PathBlock(purpose, 0, n_paths))
    tests = tuple(
        default_timing_test(
            independent_default_days(thresholds, timeline, preset.annual_intensity, horizon),
            timeline,
            preset.annual_intensity,
            horizon,
            preset=preset.name,
        )
        for preset in presets
    )
    rejected = holm_rejections([test.p_value for test in tests], level)
    return DefaultTimingCheck(tests, level, rejected, dealer, purpose.label)
