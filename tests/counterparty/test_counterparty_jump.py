"""Tests of the default-contingent equity move."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize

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
    default_weighted_exposure,
    dependence_measure,
    expected_credit_loss,
)
from marginbound.counterparty.jump import (
    MOVE_LEVELS,
    REFERENCE_MOVE,
    DefaultContingentMove,
    MoveComparison,
    assumption_label,
    close_out_exposure_with_move,
    compare_move,
    default_count_by_day,
    equity_shift_factors,
    shifted_equity_index,
    shifted_market_states,
)
from marginbound.counterparty.sampling import ThresholdSet, sample_defaults
from marginbound.counterparty.types import (
    DEALER_A,
    DEALER_B,
    DEFAULT_MOVES,
    DISTRESS_HORIZON_DAYS,
    CloseOutTiming,
    CounterpartyError,
    CounterpartyTimeline,
    DefaultSchedule,
    DistressIndex,
    FloatArray,
    IntensityPaths,
    NettingSetPaths,
    ScaleCurve,
    close_out_exposure,
    intensity_paths,
)
from marginbound.institution.positions import EventPosition
from marginbound.market.paths import EquityPaths, MarketModel, simulate_equity
from marginbound.market.streams import PRODUCTION, PathBlock, Purpose, calibration_set
from marginbound.simulation import PathStatus

LAW: DistributionName = "gaussian"
REGIME = "full"


def equity(n_paths: int, purpose: Purpose = PRODUCTION) -> tuple[MarketModel, EquityPaths]:
    """Gaussian equity paths of the reference model."""
    market = model("reference", REGIME, LAW)
    return market, simulate_equity(market, PathBlock(purpose, 0, n_paths))


def distress_of(market: MarketModel, innovation_sum: FloatArray, ids: np.ndarray) -> DistressIndex:
    """Distress index under Gaussian innovations: ``Z_t = G_t / (sigma sqrt(H))`` with
    ``G_t = -sum_{s <= t} e_s``, exactly normal with variance ``t / H``."""
    sigma = float(market.factor[0, 0])
    values = -np.asarray(innovation_sum) / (sigma * math.sqrt(DISTRESS_HORIZON_DAYS))
    return DistressIndex(LAW, REGIME, ids, values)


def matched_curve(
    lam: float, beta: float, distress: DistressIndex, timeline: CounterpartyTimeline
) -> ScaleCurve:
    """Scale matched day by day to the target cumulative default probability on the given
    paths."""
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


def short_forward(market: MarketModel, paths: EquityPaths, units: float = 0.3) -> NettingSetPaths:
    """Stylised daily-margined short forward: ``V(t) = -n (S_t - S_0)``, cash variation
    margin ``C(t) = V(t - 1)`` after the settlements of day ``t``."""
    level = np.asarray(paths.equity_index)
    value = -units * (level - level[:, :1])
    collateral = np.zeros(value.shape)
    collateral[:, 1:] = value[:, :-1]
    posted = np.maximum(-collateral, 0.0)
    return NettingSetPaths(
        DEALER_A,
        paths.path_ids,
        value,
        collateral,
        posted,
        np.zeros(value.shape),
        -units * level,
    )


# Declared parameter -------------------------------------------------------------------------


def test_levels_are_the_declared_ones() -> None:
    assert tuple(level.move for level in MOVE_LEVELS) == DEFAULT_MOVES == (0.0, -0.05, -0.10)
    assert REFERENCE_MOVE == 0.0
    assert not MOVE_LEVELS[0].synthetic
    assert MOVE_LEVELS[0].label is None
    for level in MOVE_LEVELS[1:]:
        assert level.synthetic
        assert level.log_shift == math.log1p(level.move)
        assert level.factor == 1.0 + level.move
        label = level.label
        assert label is not None and label.startswith("Synthetic assumption")
        assert f"{abs(level.move):.1%}" in label


@pytest.mark.parametrize("bad", [-1.0, -1.5, math.nan, math.inf, True, "0.1"])
def test_invalid_move_is_refused(bad: object) -> None:
    with pytest.raises(CounterpartyError):
        DefaultContingentMove(bad)  # type: ignore[arg-type]
    with pytest.raises(CounterpartyError):
        assumption_label(bad)  # type: ignore[arg-type]


# Shift of the equity level ------------------------------------------------------------------


def test_shift_factors_count_each_dealer_default() -> None:
    days = {DEALER_A: np.array([0, 3, 2, 5]), DEALER_B: np.array([0, 0, 2, 4])}
    count = default_count_by_day(days, 6)
    assert count.tolist() == [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 1],
        [0, 0, 2, 2, 2, 2, 2],
        [0, 0, 0, 0, 1, 2, 2],
    ]
    factors = equity_shift_factors(days, 6, -0.10)
    assert factors[0].tolist() == [1.0] * 7
    assert factors[1, 3] == 0.9
    assert factors[2, 2] == 0.9**2.0
    assert factors[3, 4] == 0.9 and factors[3, 5] == 0.9**2.0
    assert np.array_equal(equity_shift_factors(days, 6, 0.0), np.ones((4, 7)))
    level = np.full((4, 7), 100.0)
    assert np.array_equal(shifted_equity_index(level, days, -0.10), 100.0 * factors)


def test_shift_factor_inputs_are_checked() -> None:
    with pytest.raises(CounterpartyError):
        default_count_by_day({}, 5)
    with pytest.raises(CounterpartyError):
        default_count_by_day({DEALER_A: np.array([31])}, 5)
    with pytest.raises(CounterpartyError):
        default_count_by_day({DEALER_A: np.array([1]), DEALER_B: np.array([1, 2])}, 5)
    with pytest.raises(CounterpartyError):
        default_count_by_day({DEALER_A: np.array([1.0])}, 5)
    with pytest.raises(CounterpartyError):
        shifted_equity_index(np.ones(5), {DEALER_A: np.array([1])}, -0.05)


def test_market_states_shift_from_the_default_close_on() -> None:
    paths = sample("reference", REGIME, LAW, 4)
    states = engine_path(paths, 1, "reference", REGIME, LAW)
    schedule = DefaultSchedule.from_days({DEALER_A: 7, DEALER_B: 12}, int(paths.path_ids[1]))
    moved = shifted_market_states(states, schedule, -0.05)
    assert len(moved) == len(states)
    for before, after in zip(states, moved, strict=True):
        assert after.date == before.date and after.day == before.day
        assert after.node_rates == before.node_rates
        assert after.base_overnight_rate == before.base_overnight_rate
        assert after.overnight_addon == before.overnight_addon
        if before.day < 7:
            assert after is before
        elif before.day < 12:
            assert after.equity_index == before.equity_index * 0.95
        else:
            assert after.equity_index == before.equity_index * 0.95**2.0
    assert shifted_market_states(states, schedule, 0.0) == states
    assert shifted_market_states(states, DefaultSchedule.none(), -0.10) == states
    vector = shifted_equity_index(
        np.asarray(paths.equity_index)[1:2],
        {DEALER_A: np.array([7]), DEALER_B: np.array([12])},
        -0.05,
    )
    assert vector[0].tolist() == [state.equity_index for state in moved]


def test_market_states_must_be_consecutive_from_day_zero() -> None:
    paths = sample("reference", REGIME, LAW, 4)
    states = engine_path(paths, 0, "reference", REGIME, LAW)
    schedule = DefaultSchedule.from_days({DEALER_A: 3})
    with pytest.raises(CounterpartyError):
        shifted_market_states(states[1:], schedule, -0.05)
    with pytest.raises(CounterpartyError):
        shifted_market_states((), schedule, -0.05)


# Exposure-only run --------------------------------------------------------------------------


def test_close_out_exposure_with_and_without_the_move() -> None:
    market, paths = equity(256)
    netting = short_forward(market, paths)
    timing = CloseOutTiming()
    pair = close_out_exposure_with_move(netting, timing, -0.10)
    assert isinstance(pair, MoveComparison)
    assert pair.move == -0.10 and pair.label is not None
    assert pair.reference.jump == 0.0 and pair.shifted.jump == -0.10
    reference = close_out_exposure(netting, timing)
    assert np.array_equal(pair.reference.collateralised, reference.collateralised)
    tau = np.arange(1, 31)
    valuation = timing.valuation_days(tau)
    value = np.asarray(netting.value)[:, valuation]
    shift = -0.10 * np.asarray(netting.equity_exposure)[:, valuation]
    expected = np.maximum(value + shift - np.asarray(netting.collateral)[:, tau - 1], 0.0)
    assert np.array_equal(pair.shifted.collateralised[:, 1:], expected)
    assert np.all(pair.shifted.collateralised >= pair.reference.collateralised)
    assert np.any(pair.shifted.collateralised > pair.reference.collateralised)


def test_one_day_close_out_period_makes_the_move_irrelevant() -> None:
    market, paths = equity(256)
    netting = short_forward(market, paths)
    timing = CloseOutTiming(margin_period=1)
    assert all(timing.dates(tau).fixed_at_open for tau in range(2, 31))
    pair = close_out_exposure_with_move(netting, timing, -0.10)
    for name in ("collateralised", "posted_part", "replacement_part", "uncollateralised"):
        assert np.array_equal(
            getattr(pair.reference, name)[:, 2:], getattr(pair.shifted, name)[:, 2:]
        )


def test_results_with_a_move_carry_the_label_beside_the_reference() -> None:
    market, paths = equity(512)
    netting = short_forward(market, paths)
    timeline = CounterpartyTimeline.from_grid(market.grid)
    distress = distress_of(market, paths.equity_innovation_sum, paths.path_ids)
    curve = matched_curve(0.10, 1.0, distress, timeline)
    intensity = intensity_paths(DEALER_A, curve, distress, timeline)
    timing = CloseOutTiming()

    def loss(move: float) -> float:
        return expected_credit_loss(
            intensity, close_out_exposure(netting, timing, jump=move)
        ).expected_loss

    pair = compare_move(loss, -0.05)
    assert pair.reference < pair.shifted
    assert pair.label == assumption_label(-0.05)
    exposures = close_out_exposure_with_move(netting, timing, -0.05)
    for estimator in (expected_credit_loss, default_weighted_exposure, dependence_measure):
        reference = estimator(intensity, exposures.reference)
        shifted = estimator(intensity, exposures.shifted)
        assert reference.move == 0.0 and reference.assumption is None
        assert shifted.move == -0.05 and shifted.assumption == assumption_label(-0.05)


# Distress, intensities and thresholds never see the move ------------------------------------


def _intensity(
    curve: ScaleCurve, distress: DistressIndex, timeline: CounterpartyTimeline, dealer: str
) -> IntensityPaths:
    return intensity_paths(dealer, curve, distress, timeline)


def test_matched_marginals_and_defaults_hold_at_every_move() -> None:
    market, calibration = equity(20_000, calibration_set(0))
    timeline = CounterpartyTimeline.from_grid(market.grid)
    distress = distress_of(market, calibration.equity_innovation_sum, calibration.path_ids)
    curve = matched_curve(0.10, 1.0, distress, timeline)
    target = timeline.target_cumulative_probability(0.10)
    thresholds = ThresholdSet.for_block(PathBlock(calibration_set(0), 0, 20_000))
    reference_days = None
    for level in MOVE_LEVELS:
        index = shifted_equity_index(
            calibration.equity_index,
            {DEALER_A: np.zeros(20_000, dtype=np.int64)},
            level,
        )
        assert np.array_equal(index, calibration.equity_index)
        first = _intensity(curve, distress, timeline, DEALER_A)
        second = _intensity(curve, distress, timeline, DEALER_B)
        draws = sample_defaults((first, second), thresholds)
        achieved = np.mean(-np.expm1(-np.asarray(first.cumulative)), axis=0)
        assert np.max(np.abs(achieved - target)) <= 1e-12
        shifted = shifted_equity_index(calibration.equity_index, draws.days, level)
        if level.synthetic:
            defaulted = draws.defaulted(DEALER_A) | draws.defaulted(DEALER_B)
            assert np.all(shifted[defaulted, -1] < calibration.equity_index[defaulted, -1])
        if reference_days is None:
            reference_days = {dealer: days.copy() for dealer, days in draws.days.items()}
        for dealer in (DEALER_A, DEALER_B):
            assert np.array_equal(draws.days[dealer], reference_days[dealer])


def test_an_index_rebuilt_from_shifted_levels_would_let_defaults_cause_defaults() -> None:
    """Positive control: had the distress index included the move, dealer A's default
    would raise dealer B's intensity and move B's default days."""
    market, paths = equity(20_000)
    timeline = CounterpartyTimeline.from_grid(market.grid)
    distress = distress_of(market, paths.equity_innovation_sum, paths.path_ids)
    curve = matched_curve(0.10, 2.0, distress, timeline)
    thresholds = ThresholdSet.for_block(PathBlock(PRODUCTION, 0, 20_000))
    first = intensity_paths(DEALER_A, curve, distress, timeline)
    draws = sample_defaults((first,), thresholds)
    count = default_count_by_day({DEALER_A: draws.days[DEALER_A]}, 40)
    contaminated = np.asarray(paths.equity_innovation_sum) + count * math.log1p(-0.10)
    wrong = distress_of(market, contaminated, paths.path_ids)
    right_b = sample_defaults((intensity_paths(DEALER_B, curve, distress, timeline),), thresholds)
    wrong_b = sample_defaults((intensity_paths(DEALER_B, curve, wrong, timeline),), thresholds)
    assert not np.array_equal(right_b.days[DEALER_B], wrong_b.days[DEALER_B])
    assert np.sum(wrong_b.defaulted(DEALER_B)) > np.sum(right_b.defaulted(DEALER_B))


# Integrated run -----------------------------------------------------------------------------


def test_engine_runs_the_shifted_path_and_sees_the_default_day() -> None:
    paths = sample("reference", REGIME, LAW, 4)
    states = engine_path(paths, 2, "reference", REGIME, LAW)
    schedule = DefaultSchedule.from_days({DEALER_A: 6}, int(paths.path_ids[2]), forced=True)
    config = configuration("reference")
    runs = {}
    for level in (0.0, -0.10):
        moved = shifted_market_states(states, schedule, level)
        runs[level] = run_with_defaults(
            opened("reference"),
            conditions("normal", config),
            schedule,
            ScheduleProbe,
            path=moved,
            event_log=False,
        )
    for run in runs.values():
        assert run.record.status in (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE)
        probe = run.default_component
        assert isinstance(probe, ScheduleProbe)
        seen = [entry for entry in probe.seen if entry[2]]
        assert seen == [(6, int(EventPosition.DEFAULT_AND_TERMINATION), (DEALER_A,))]
    nav = {level: {day.day: day.nav for day in run.record.daily} for level, run in runs.items()}
    assert all(nav[0.0][day] == nav[-0.10][day] for day in range(1, 6))
    assert nav[0.0][6] != nav[-0.10][6]
