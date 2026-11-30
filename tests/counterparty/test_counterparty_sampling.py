"""Tests of default sampling: thresholds, unconditional and conditional default days, and
the default-timing check at independence."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))

from counterparty_testing import (
    ScheduleProbe,
    conditions,
    configuration,
    engine_path,
    model,
    opened,
    run_with_defaults,
    sample,
)

from marginbound.calibration.parameters import DistributionName
from marginbound.counterparty.estimators import (
    conditional_effect,
    conditional_estimate,
    path_outcome,
    self_normalised,
)
from marginbound.counterparty.sampling import (
    NO_DEFAULT,
    ArmOutcomes,
    ConditionalDefaults,
    DefaultDraws,
    ThresholdSet,
    arm_outcomes,
    block_of,
    conditional_default_days,
    default_days,
    default_timing_check,
    default_timing_test,
    first_passage_days,
    holm_rejections,
    independent_default_days,
    independent_default_probabilities,
    pooled_cells,
    sample_conditional_defaults,
    sample_defaults,
)
from marginbound.counterparty.types import (
    DEALER_A,
    DEALER_B,
    DEFAULT_TIMING_LEVEL,
    DEFAULT_TIMING_PATHS,
    DISTRESS_HORIZON_DAYS,
    INTENSITY_PRESETS,
    CounterpartyError,
    CounterpartyTimeline,
    DefaultSchedule,
    DistressIndex,
    FloatArray,
    IntensityPaths,
    ScaleCurve,
    intensity_paths,
    intensity_preset,
)
from marginbound.market.paths import EquityPaths, MarketModel, simulate_equity
from marginbound.market.state import MarketState
from marginbound.market.streams import (
    PILOT,
    PRODUCTION,
    ROOT_SEED,
    VERIFICATION,
    PathBlock,
    Purpose,
    calibration_set,
    default_thresholds,
)

LAW: DistributionName = "gaussian"
REGIME = "full"


def equity(n_paths: int, purpose: Purpose = PRODUCTION) -> tuple[MarketModel, EquityPaths]:
    """Gaussian equity paths of the reference model."""
    market = model("reference", REGIME, LAW)
    return market, simulate_equity(market, PathBlock(purpose, 0, n_paths))


def distress_of(market: MarketModel, paths: EquityPaths) -> DistressIndex:
    """Distress index under Gaussian innovations, ``Z_t = G_t / (sigma sqrt(H))``."""
    sigma = float(market.factor[0, 0])
    values = -np.asarray(paths.equity_innovation_sum) / (sigma * math.sqrt(DISTRESS_HORIZON_DAYS))
    return DistressIndex(LAW, REGIME, paths.path_ids, values)


def matched_curve(
    lam: float, beta: float, distress: DistressIndex, timeline: CounterpartyTimeline
) -> ScaleCurve:
    """Scale matched day by day to the target on the given paths."""
    target = timeline.target_cumulative_probability(lam)
    delta = timeline.intensity_year_fractions()
    z = np.asarray(distress.values)
    scale = np.zeros(31)
    cumulative = np.zeros(z.shape[0])
    for day in range(1, 31):
        tilt = np.exp(beta * z[:, day - 1]) * delta[day]

        def gap(
            a: float, tilt: FloatArray = tilt, day: int = day, base: FloatArray = cumulative
        ) -> float:
            return float(np.mean(-np.expm1(-base - a * tilt))) - float(target[day])

        upper = 2.0 * lam
        while gap(upper) < 0.0:
            upper *= 2.0
        scale[day] = optimize.brentq(gap, 0.0, upper, xtol=1e-18, rtol=1e-15)
        cumulative = cumulative + scale[day] * tilt
    return ScaleCurve(LAW, REGIME, lam, beta, scale, 0, z.shape[0], 0.0)


def constructed(cumulative: list[list[float]], dealer: str = DEALER_A) -> IntensityPaths:
    """Intensity paths with a given cumulative intensity, one day per unit of time."""
    lam = np.asarray(cumulative, dtype=np.float64)
    steps = np.diff(lam, axis=1, prepend=0.0)
    intensity = steps.copy()
    probability = -np.expm1(-steps)
    rows = lam.shape[0]
    return IntensityPaths(
        dealer, 0.1, 0.0, np.arange(rows, dtype=np.int64), intensity, probability, lam
    )


def timeline() -> CounterpartyTimeline:
    return CounterpartyTimeline.from_grid(model("reference", REGIME, LAW).grid)


# Thresholds ---------------------------------------------------------------------------------


def test_thresholds_come_from_each_dealers_stream() -> None:
    block = PathBlock(PRODUCTION, 0, 1000)
    thresholds = ThresholdSet.for_block(block)
    assert thresholds.dealers == (DEALER_A, DEALER_B)
    assert np.array_equal(thresholds.of(DEALER_A), default_thresholds(ROOT_SEED, DEALER_A, block))
    assert np.array_equal(thresholds.of(DEALER_B), default_thresholds(ROOT_SEED, DEALER_B, block))
    assert not np.array_equal(thresholds.of(DEALER_A), thresholds.of(DEALER_B))
    again = ThresholdSet.for_paths(block.path_ids)
    assert np.array_equal(again.of(DEALER_A), thresholds.of(DEALER_A))
    chunked = np.concatenate(
        [ThresholdSet.for_block(chunk).of(DEALER_A) for chunk in block.chunks(77)]
    )
    assert np.array_equal(chunked, thresholds.of(DEALER_A))
    later = ThresholdSet.for_block(PathBlock(PRODUCTION, 500, 500))
    assert np.array_equal(later.of(DEALER_B), thresholds.of(DEALER_B)[500:])
    with pytest.raises(CounterpartyError):
        thresholds.of("dealer_c")


def test_thresholds_are_unit_exponential() -> None:
    values = ThresholdSet.for_block(PathBlock(VERIFICATION, 0, 200_000)).of(DEALER_A)
    result = stats.kstest(values, "expon")
    assert result.pvalue > 0.001
    assert abs(values.mean() - 1.0) <= 4.0 / math.sqrt(values.shape[0])


def test_threshold_inputs_are_checked() -> None:
    ids = np.arange(3, dtype=np.int64)
    with pytest.raises(CounterpartyError):
        ThresholdSet(ids, {DEALER_A: np.array([1.0, 0.0, 1.0])})
    with pytest.raises(CounterpartyError):
        ThresholdSet(ids, {DEALER_A: np.array([1.0, math.nan, 1.0])})
    with pytest.raises(CounterpartyError):
        ThresholdSet(ids, {DEALER_A: np.array([1.0, 1.0])})
    with pytest.raises(CounterpartyError):
        ThresholdSet(ids, {})
    with pytest.raises(CounterpartyError):
        ThresholdSet.for_block(PathBlock(PRODUCTION, 0, 3), (DEALER_A, DEALER_A))
    with pytest.raises(CounterpartyError):
        block_of(np.array([0, 2], dtype=np.int64))
    assert block_of(PathBlock(PILOT, 5, 4).path_ids) == PathBlock(PILOT, 5, 4)


# Unconditional default days -----------------------------------------------------------------


def test_default_on_the_first_day_cumulative_intensity_reaches_the_threshold() -> None:
    cumulative = [[0.0, 0.1, 0.3, 0.6]] * 6
    intensity = constructed(cumulative)
    thresholds = np.array([0.05, 0.1, 0.2, 0.3000001, 0.6, 0.7])
    assert default_days(intensity, thresholds).tolist() == [1, 1, 2, 3, 3, NO_DEFAULT]


def test_first_passage_inputs_are_checked() -> None:
    with pytest.raises(CounterpartyError):
        first_passage_days(np.zeros((2, 1)), np.ones(2))
    with pytest.raises(CounterpartyError):
        first_passage_days(np.zeros((2, 3)), np.ones(3))
    with pytest.raises(CounterpartyError):
        default_days(constructed([[0.0, 1.0]]), np.array([-1.0]))


def test_defaults_on_day_one_and_day_thirty_and_censored_survival() -> None:
    lam = [[0.0, *np.linspace(0.01, 0.30, 30)]]
    intensity = constructed(lam * 3)
    thresholds = np.array([0.005, 0.30, 0.31])
    days = default_days(intensity, thresholds)
    assert days.tolist() == [1, 30, NO_DEFAULT]


def test_zero_intensity_never_defaults_and_cannot_be_forced() -> None:
    intensity = constructed([[0.0] * 31] * 4)
    thresholds = np.array([1e-12, 0.5, 1.0, 5.0])
    assert default_days(intensity, thresholds).tolist() == [NO_DEFAULT] * 4
    forced = sample_conditional_defaults(intensity, thresholds)
    assert forced.days.tolist() == [NO_DEFAULT] * 4
    assert forced.weights.tolist() == [0.0] * 4
    assert forced.effective_sample_size == 0.0
    assert forced.arms() == (None, None, None, None)
    with pytest.raises(CounterpartyError):
        forced.forced_schedule(0)
    with pytest.raises(CounterpartyError):
        conditional_estimate(forced, np.zeros(4), batches=2)


def test_sample_defaults_and_schedules() -> None:
    market, paths = equity(4000)
    tl = timeline()
    distress = distress_of(market, paths)
    curve = matched_curve(0.10, 1.0, distress, tl)
    first = intensity_paths(DEALER_A, curve, distress, tl)
    second = intensity_paths(DEALER_B, curve, distress, tl)
    thresholds = ThresholdSet.for_block(PathBlock(PRODUCTION, 0, 4000))
    draws = sample_defaults((first, second), thresholds)
    assert np.array_equal(draws.days[DEALER_A], default_days(first, thresholds.of(DEALER_A)))
    schedules = draws.schedules()
    assert len(schedules) == 4000
    for row in np.flatnonzero(draws.defaulted(DEALER_A) | draws.defaulted(DEALER_B)):
        schedule = schedules[row]
        assert schedule.path_id == int(paths.path_ids[row])
        for dealer in (DEALER_A, DEALER_B):
            day = int(draws.days[dealer][row])
            assert schedule.default_day(dealer) == (None if day == NO_DEFAULT else day)
        for item in schedule.defaults:
            assert item.threshold == float(thresholds.of(item.dealer)[row])
            assert not item.forced
            cumulative = np.asarray((first if item.dealer == DEALER_A else second).cumulative)[row]
            assert cumulative[item.day] >= item.threshold
            assert cumulative[item.day - 1] < item.threshold
    assert np.array_equal(draws.joint(), draws.defaulted(DEALER_A) & draws.defaulted(DEALER_B))
    with pytest.raises(CounterpartyError):
        sample_defaults((first, first), thresholds)
    with pytest.raises(CounterpartyError):
        sample_defaults((), thresholds)
    with pytest.raises(CounterpartyError):
        sample_defaults((first,), ThresholdSet.for_block(PathBlock(PRODUCTION, 1, 4000)))


def test_same_thresholds_for_every_beta_and_preset_give_monotone_defaults() -> None:
    """The thresholds of a path are shared by every sensitivity; a larger intensity can
    only bring a default forward."""
    market, paths = equity(4000)
    tl = timeline()
    distress = distress_of(market, paths)
    thresholds = ThresholdSet.for_block(PathBlock(PRODUCTION, 0, 4000))
    previous = None
    for preset in INTENSITY_PRESETS:
        scale = np.zeros(31)
        scale[1:] = preset.annual_intensity
        curve = ScaleCurve(LAW, REGIME, preset.annual_intensity, 0.0, scale, 0, 0, 0.0)
        days = sample_defaults((intensity_paths(DEALER_A, curve, distress, tl),), thresholds).days[
            DEALER_A
        ]
        assert np.array_equal(
            days, independent_default_days(thresholds.of(DEALER_A), tl, preset.annual_intensity)
        )
        if previous is not None:
            earlier = np.where(days == NO_DEFAULT, 99, days)
            before = np.where(previous == NO_DEFAULT, 99, previous)
            assert np.all(earlier <= before)
        previous = days
    for beta in (-2.0, 0.5, 2.0):
        curve = matched_curve(0.02, beta, distress, tl)
        draws = sample_defaults((intensity_paths(DEALER_A, curve, distress, tl),), thresholds)
        assert np.array_equal(draws.thresholds[DEALER_A], thresholds.of(DEALER_A))


def test_no_default_outcome_depends_on_later_market() -> None:
    """A default by day t depends on the market only up to the close of t - 1."""
    market, paths = equity(2000)
    tl = timeline()
    distress = distress_of(market, paths)
    curve = matched_curve(0.10, 2.0, distress, tl)
    thresholds = ThresholdSet.for_block(PathBlock(PRODUCTION, 0, 2000))
    base = default_days(intensity_paths(DEALER_A, curve, distress, tl), thresholds.of(DEALER_A))
    for cut in (1, 7, 19, 30):
        values = np.asarray(distress.values).copy()
        values[:, cut:] = -values[:, cut:] + 3.0
        changed = DistressIndex(LAW, REGIME, paths.path_ids, values)
        days = default_days(intensity_paths(DEALER_A, curve, changed, tl), thresholds.of(DEALER_A))
        censor = cut + 1
        assert np.array_equal(
            np.where((days == NO_DEFAULT) | (days > cut), censor, days),
            np.where((base == NO_DEFAULT) | (base > cut), censor, base),
        )


def test_sampled_days_do_not_depend_on_chunking() -> None:
    market = model("reference", REGIME, LAW)
    tl = timeline()
    whole = simulate_equity(market, PathBlock(PRODUCTION, 0, 3000))
    curve = matched_curve(0.10, 1.0, distress_of(market, whole), tl)
    reference = default_days(
        intensity_paths(DEALER_A, curve, distress_of(market, whole), tl),
        ThresholdSet.for_block(PathBlock(PRODUCTION, 0, 3000)).of(DEALER_A),
    )
    pieces = []
    for chunk in PathBlock(PRODUCTION, 0, 3000).chunks(700):
        part = simulate_equity(market, chunk)
        pieces.append(
            default_days(
                intensity_paths(DEALER_A, curve, distress_of(market, part), tl),
                ThresholdSet.for_block(chunk).of(DEALER_A),
            )
        )
    assert np.array_equal(np.concatenate(pieces), reference)


# Conditional default days -------------------------------------------------------------------


def test_forced_day_hand_case() -> None:
    cumulative = [[0.0, 0.1, 0.3, 0.6]] * 4
    intensity = constructed(cumulative)
    horizon = 1.0 - math.exp(-0.6)
    probability = [1.0 - math.exp(-x) for x in (0.1, 0.3, 0.6)]
    thresholds = np.array([0.01, 0.5, 1.5, 20.0])
    expected = []
    for e in thresholds:
        u = horizon * (1.0 - math.exp(-e))
        expected.append(next(t + 1 for t, p in enumerate(probability) if p >= u))
    assert conditional_default_days(intensity, thresholds).tolist() == expected == [1, 2, 3, 3]


def test_forced_day_has_its_law_given_default_and_path() -> None:
    """For one fixed path, ``P(tau = t | default) = (S(t - 1) - S(t)) / F_n``."""
    tl = timeline()
    delta = tl.intensity_year_fractions()[:31]
    rates = 0.10 * np.exp(0.8 * np.sin(np.arange(31) / 4.0))
    rates[0] = 0.0
    cumulative = np.cumsum(rates * delta)
    n = 400_000
    lam = np.tile(cumulative, (n, 1))
    intensity = IntensityPaths(
        DEALER_A,
        0.10,
        1.0,
        PathBlock(VERIFICATION, 0, n).path_ids,
        np.tile(rates, (n, 1)),
        np.tile(-np.expm1(-rates * delta), (n, 1)),
        lam,
    )
    thresholds = ThresholdSet.for_block(PathBlock(VERIFICATION, 0, n))
    forced = sample_conditional_defaults(intensity, thresholds)
    survival = np.exp(-cumulative)
    law = (survival[:-1] - survival[1:]) / (1.0 - survival[-1])
    counts = np.bincount(forced.days, minlength=31)[1:]
    assert counts.sum() == n
    statistic, p_value = stats.chisquare(counts, law * n)
    assert p_value > 0.001, (statistic, p_value)
    assert np.allclose(forced.weights, 1.0 - survival[-1], rtol=1e-12, atol=0.0)


def test_conditional_sample_and_arms() -> None:
    market, paths = equity(3000)
    tl = timeline()
    distress = distress_of(market, paths)
    curve = matched_curve(0.10, 1.0, distress, tl)
    first = intensity_paths(DEALER_A, curve, distress, tl)
    second = intensity_paths(DEALER_B, curve, distress, tl)
    thresholds = ThresholdSet.for_block(PathBlock(PRODUCTION, 0, 3000))
    forced = sample_conditional_defaults(first, thresholds)
    assert isinstance(forced, ConditionalDefaults)
    assert np.array_equal(forced.weights, first.horizon_probability())
    assert np.all((forced.days >= 1) & (forced.days <= 30))
    assert forced.beta == 1.0 and forced.annual_intensity == 0.10
    weights = forced.weights
    assert forced.effective_sample_size == pytest.approx(
        weights.sum() ** 2 / np.sum(weights**2), rel=1e-12
    )
    others = sample_defaults((second,), thresholds)
    arms = forced.arms(others)
    for row in (0, 17, 2999):
        arm = arms[row]
        assert arm is not None
        with_default, without_default = arm
        assert with_default.default_day(DEALER_A) == int(forced.days[row])
        assert with_default.defaults[0].forced or with_default.defaults[-1].forced
        assert without_default.default_day(DEALER_A) is None
        assert with_default.default_day(DEALER_B) == without_default.default_day(DEALER_B)
        assert with_default.path_id == without_default.path_id == int(paths.path_ids[row])
    lone = forced.arms()
    assert all(arm is not None and not arm[1].any_default for arm in lone)
    with pytest.raises(CounterpartyError):
        forced.forced_schedule(
            0,
            DefaultDraws(
                paths.path_ids[::-1].copy(),
                {DEALER_B: others.days[DEALER_B]},
                {DEALER_B: thresholds.of(DEALER_B)},
            ),
        )


def test_conditional_sampler_agrees_with_brute_force_at_the_distressed_preset() -> None:
    """Self-normalised estimates on forced defaults against plain frequencies among the
    defaults of unconditional sampling, at lambda* = 0.10 and beta = 1 and 2 on 400,000
    paths. Tolerance: four standard errors of the difference, the two standard errors
    combined as if independent."""
    n = 400_000
    market, paths = equity(n)
    tl = timeline()
    distress = distress_of(market, paths)
    z = np.asarray(distress.values)
    thresholds = ThresholdSet.for_block(PathBlock(PRODUCTION, 0, n))
    rows = np.arange(n)
    for beta in (1.0, 2.0):
        curve = matched_curve(intensity_preset("high").annual_intensity, beta, distress, tl)
        intensity = intensity_paths(DEALER_A, curve, distress, tl)
        crude = sample_defaults((intensity,), thresholds).days[DEALER_A]
        forced = sample_conditional_defaults(intensity, thresholds)
        hit = crude != NO_DEFAULT
        events = int(hit.sum())
        assert events > 3000
        outcomes = {
            "early": (forced.days <= 10).astype(float),
            "sell_off": (z[rows, forced.days - 1] > 0.0).astype(float),
        }
        brute = {
            "early": (crude[hit] <= 10).astype(float),
            "sell_off": (z[rows[hit], crude[hit] - 1] > 0.0).astype(float),
        }
        for name, outcome in outcomes.items():
            estimate = conditional_estimate(forced, outcome)
            frequency = float(brute[name].mean())
            error = math.sqrt(frequency * (1.0 - frequency) / events)
            gap = abs(estimate.estimate - frequency)
            assert gap <= 4.0 * math.hypot(error, estimate.standard_error), (
                beta,
                name,
                estimate.estimate,
                frequency,
            )
        day_estimate = self_normalised(
            forced.weights, forced.days.astype(float), forced.path_ids, bounds=None
        )
        day_mean = float(crude[hit].mean())
        day_error = float(crude[hit].std(ddof=1)) / math.sqrt(events)
        assert abs(day_estimate.estimate - day_mean) <= 4.0 * math.hypot(
            day_error, day_estimate.standard_error
        )
        assert forced.effective_sample_size > events


def test_paired_arms_run_on_the_same_path_with_their_own_move() -> None:
    paths = sample("reference", REGIME, LAW, 3)
    market = model("reference", REGIME, LAW)
    tl = timeline()
    sigma = float(market.factor[0, 0])
    values = -np.asarray(paths.equity_innovation_sum) / (sigma * math.sqrt(DISTRESS_HORIZON_DAYS))
    distress = DistressIndex(LAW, REGIME, paths.path_ids, values)
    scale = np.zeros(31)
    scale[1:] = 0.10
    curve = ScaleCurve(LAW, REGIME, 0.10, 0.0, scale, 0, 0, 0.0)
    forced = sample_conditional_defaults(
        intensity_paths(DEALER_A, curve, distress, tl), ThresholdSet.for_paths(paths.path_ids)
    )
    config = configuration("reference")
    seen: list[tuple[DefaultSchedule, tuple[MarketState, ...]]] = []

    def run(schedule: DefaultSchedule, states: tuple[MarketState, ...]) -> float:
        seen.append((schedule, states))
        record = run_with_defaults(
            opened("reference"),
            conditions("normal", config),
            schedule,
            ScheduleProbe,
            path=states,
            event_log=False,
        ).record
        return path_outcome(record)

    def states_of(row: int) -> tuple[MarketState, ...]:
        return engine_path(paths, row, "reference", REGIME, LAW)

    plain = arm_outcomes(forced, states_of, run)
    assert isinstance(plain, ArmOutcomes) and plain.move == 0.0
    assert np.array_equal(plain.with_default, plain.without_default)
    assert np.all(np.isfinite(plain.with_default))
    assert (
        conditional_effect(forced, plain.with_default, plain.without_default, batches=3).effect
        == 0.0
    )
    seen.clear()
    moved = arm_outcomes(forced, states_of, run, move=-0.10)
    assert moved.move == -0.10
    for row in range(3):
        without_schedule, without_states = seen[2 * row]
        with_schedule, with_states = seen[2 * row + 1]
        assert not without_schedule.any_default
        assert without_states == states_of(row)
        tau = with_schedule.default_day(DEALER_A)
        assert tau == int(forced.days[row])
        for day, state in enumerate(with_states):
            base = states_of(row)[day].equity_index
            assert state.equity_index == (base * 0.9 if day >= tau else base)


# Default timing at independence -------------------------------------------------------------


def test_independent_law_hand_values() -> None:
    tl = timeline()
    probability, survival = independent_default_probabilities(tl, 0.10)
    elapsed = np.cumsum(tl.intensity_year_fractions()[:31])
    assert elapsed[30] == pytest.approx(44.0 / 365.0, abs=1e-15)
    assert probability[0] == 0.0
    assert probability[1] == pytest.approx(1.0 - math.exp(-0.10 * 2.0 / 365.0), rel=1e-12)
    assert survival == pytest.approx(math.exp(-0.10 * 44.0 / 365.0), rel=1e-12)
    assert probability.sum() + survival == pytest.approx(1.0, abs=1e-15)


def test_pooling_of_small_cells() -> None:
    assert pooled_cells(np.array([6.0, 1.0, 2.0, 3.0, 7.0, 1.0])) == [[0], [1, 2, 3], [4, 5]]
    assert pooled_cells(np.array([2.0, 2.0, 2.0])) == [[0, 1, 2]]
    with pytest.raises(CounterpartyError):
        pooled_cells(np.array([1.0, 1.0]))


def test_timing_test_hand_case() -> None:
    tl = timeline()
    probability, survival = independent_default_probabilities(tl, 0.10)
    n = 500
    days = np.zeros(n, dtype=np.int64)
    days[:12] = 5
    result = default_timing_test(days, tl, 0.10)
    expected = probability[1:].sum() * n
    assert result.cells == 2 and result.degrees_of_freedom == 1
    observed = np.array([n - 12.0, 12.0])
    cells = np.array([survival * n, expected])
    assert result.statistic == pytest.approx(float(np.sum((observed - cells) ** 2 / cells)))
    assert result.p_value == pytest.approx(float(stats.chi2.sf(result.statistic, 1)))
    with pytest.raises(CounterpartyError):
        default_timing_test(np.array([31]), tl, 0.10)
    with pytest.raises(CounterpartyError):
        default_timing_test(np.zeros(10, dtype=np.int64), tl, 0.10)


def test_holm_step_down() -> None:
    assert holm_rejections([0.001, 0.04, 0.03], 0.05) == (True, False, False)
    assert holm_rejections([0.001, 0.02, 0.04], 0.05) == (True, True, True)
    assert holm_rejections([0.5, 0.001, 0.009], 0.01) == (False, True, False)
    with pytest.raises(CounterpartyError):
        holm_rejections([0.1], 0.0)
    with pytest.raises(CounterpartyError):
        holm_rejections([1.5], 0.05)


def test_default_timing_check_at_full_size() -> None:
    """For each preset, 4,000,000 verification paths, one chi-square test at
    1%, Holm-corrected across presets."""
    check = default_timing_check(timeline())
    assert check.purpose == VERIFICATION.label and check.dealer == DEALER_A
    assert check.level == DEFAULT_TIMING_LEVEL
    assert len(check.tests) == 3
    for test, preset in zip(check.tests, INTENSITY_PRESETS, strict=True):
        assert test.n_paths == DEFAULT_TIMING_PATHS
        assert test.preset == preset.name
        assert test.counts.sum() + test.survivors == DEFAULT_TIMING_PATHS
        assert test.cells >= 2
    assert check.passed, [(t.preset, t.statistic, t.p_value) for t in check.tests]


def test_timing_check_detects_a_wrong_intensity() -> None:
    """Positive control: days sampled at 0.11 tested against 0.10 at full size."""
    tl = timeline()
    thresholds = default_thresholds(
        ROOT_SEED, DEALER_A, PathBlock(calibration_set(3), 0, 4_000_000)
    )
    days = independent_default_days(thresholds, tl, 0.11)
    assert default_timing_test(days, tl, 0.10).p_value < 1e-6
