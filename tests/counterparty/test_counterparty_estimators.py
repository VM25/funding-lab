"""Tests of the counterparty estimators: expected credit loss, default-weighted close-out
exposure, the dependence measure, self-normalised estimates, the paired effect of a
default and the joint default of two dealers."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))

from counterparty_testing import model

from marginbound.calibration.parameters import DistributionName
from marginbound.counterparty.estimators import (
    AGGREGATE,
    BATCH_COUNT,
    COMPUTATIONAL_SHARE_LIMIT,
    BatchedSums,
    CalibrationSpread,
    ConvergenceInput,
    DependenceAccumulator,
    batch_sums,
    calibration_spread,
    clopper_pearson,
    conditional_effect,
    conditional_estimate,
    convergence_checks,
    default_effect,
    default_weighted_exposure,
    dependence_measure,
    expected_credit_loss,
    homogeneity_test,
    jackknife,
    joint_default,
    normal_interval,
    path_outcome,
    self_normalised,
)
from marginbound.counterparty.sampling import (
    ThresholdSet,
    sample_conditional_defaults,
    sample_defaults,
)
from marginbound.counterparty.types import (
    DEALER_A,
    DEALER_B,
    DEPENDENCE_TOLERANCE,
    DISTRESS_HORIZON_DAYS,
    EXPOSURE_TOLERANCE,
    CloseOutExposure,
    CloseOutTiming,
    CounterpartyError,
    CounterpartyTimeline,
    DistressIndex,
    ExposureBasis,
    FloatArray,
    IntensityPaths,
    NettingSetPaths,
    ScaleCurve,
    close_out_exposure,
    intensity_paths,
)
from marginbound.market.paths import EquityPaths, MarketModel, simulate_equity
from marginbound.market.streams import PRODUCTION, PathBlock
from marginbound.simulation.records import PathStatus

LAW: DistributionName = "gaussian"
REGIME = "full"
COLLATERALISED = ExposureBasis.COLLATERALISED
UNCOLLATERALISED = ExposureBasis.UNCOLLATERALISED


# Inputs -------------------------------------------------------------------------------------


def equity(n_paths: int, start: int = 0) -> tuple[MarketModel, EquityPaths]:
    """Gaussian equity paths of the reference model."""
    market = model("reference", REGIME, LAW)
    return market, simulate_equity(market, PathBlock(PRODUCTION, start, n_paths))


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


def flat_curve(lam: float) -> ScaleCurve:
    """Scale at independence, ``a(t) = lambda*``."""
    scale = np.zeros(31)
    scale[1:] = lam
    return ScaleCurve(LAW, REGIME, lam, 0.0, scale, 0, 0, 0.0)


def short_forward(paths: EquityPaths, units: float = 0.3) -> NettingSetPaths:
    """Stylised daily-margined short forward: ``V(t) = -n (S_t - S_0)``, cash variation
    margin ``C(t) = V(t - 1)`` after the settlements of day ``t``."""
    level = np.asarray(paths.equity_index)
    value = -units * (level - level[:, :1])
    collateral = np.zeros(value.shape)
    collateral[:, 1:] = value[:, :-1]
    return NettingSetPaths(
        DEALER_A,
        paths.path_ids,
        value,
        collateral,
        np.maximum(-collateral, 0.0),
        np.zeros(value.shape),
        -units * level,
    )


def stochastic(
    n_paths: int, beta: float, lam: float = 0.10, margin_period: int = 10
) -> tuple[IntensityPaths, CloseOutExposure]:
    market, paths = equity(n_paths)
    timeline = CounterpartyTimeline.from_grid(market.grid)
    distress = distress_of(market, paths)
    curve = flat_curve(lam) if beta == 0.0 else matched_curve(lam, beta, distress, timeline)
    intensity = intensity_paths(DEALER_A, curve, distress, timeline)
    exposure = close_out_exposure(short_forward(paths), CloseOutTiming(margin_period))
    return intensity, exposure


def constructed_intensity(
    probabilities: list[list[float]], dealer: str = DEALER_A, ids: list[int] | None = None
) -> IntensityPaths:
    """Intensity paths with given step default probabilities, column 0 for day 0."""
    p = np.asarray(probabilities, dtype=np.float64)
    step = -np.log1p(-p)
    cumulative = np.cumsum(step, axis=1)
    rows = p.shape[0]
    path_ids = np.arange(rows, dtype=np.int64) if ids is None else np.asarray(ids, dtype=np.int64)
    return IntensityPaths(dealer, 0.10, 1.0, path_ids, step, p, cumulative)


def constructed_exposure(
    collateralised: list[list[float]],
    posted: list[list[float]],
    uncollateralised: list[list[float]],
    ids: list[int] | None = None,
    jump: float = 0.0,
) -> CloseOutExposure:
    x = np.asarray(collateralised, dtype=np.float64)
    q = np.asarray(posted, dtype=np.float64)
    path_ids = np.arange(x.shape[0], dtype=np.int64) if ids is None else np.asarray(ids)
    return CloseOutExposure(
        DEALER_A,
        10,
        jump,
        path_ids.astype(np.int64),
        x,
        q,
        x - q,
        np.asarray(uncollateralised, dtype=np.float64),
    )


# Hand case: two paths, two default days.
#
# Path 1: p = (0.5, 0.5), so w = (0.5, 0.25); XE = (2, 4), XE_Q = (0.5, 1).
# Path 2: p = (0.2, 0.5), so w = (0.2, 0.4);  XE = (1, 3), XE_Q = (0, 3).
# E[w XE] = (0.6, 1.1); E[w] = (0.35, 0.325); E[XE] = (1.5, 3.5).
HAND_P = [[0.0, 0.5, 0.5], [0.0, 0.2, 0.5]]
HAND_XE = [[0.0, 2.0, 4.0], [0.0, 1.0, 3.0]]
HAND_Q = [[0.0, 0.5, 1.0], [0.0, 0.0, 3.0]]
HAND_U = [[0.0, 3.0, 5.0], [0.0, 1.0, 3.0]]


def hand_case(jump: float = 0.0) -> tuple[IntensityPaths, CloseOutExposure]:
    return constructed_intensity(HAND_P), constructed_exposure(HAND_XE, HAND_Q, HAND_U, jump=jump)


def test_expected_credit_loss_hand_case() -> None:
    intensity, exposure = hand_case()
    assert np.allclose(intensity.default_weights(), [[0.0, 0.5, 0.25], [0.0, 0.2, 0.4]])
    loss = expected_credit_loss(intensity, exposure, 0.40)
    tol = 1e-12
    assert loss.expected_loss == pytest.approx(0.6 * (0.6 + 1.1), abs=tol)
    assert loss.by_day[1] == pytest.approx(0.6 * 0.6, abs=tol)
    assert loss.by_day[2] == pytest.approx(0.6 * 1.1, abs=tol)
    assert loss.by_day[0] == 0.0
    posted = 0.6 * ((0.5 * 0.5 + 0.2 * 0.0) / 2 + (0.25 * 1.0 + 0.4 * 3.0) / 2)
    assert loss.posted_collateral_loss == pytest.approx(posted, abs=tol)
    assert loss.replacement_cost_loss == pytest.approx(1.02 - posted, abs=tol)
    totals = [0.6 * (0.5 * 2 + 0.25 * 4), 0.6 * (0.2 * 1 + 0.4 * 3)]
    assert loss.standard_error == pytest.approx(
        float(np.std(totals, ddof=1)) / math.sqrt(2), abs=tol
    )
    assert loss.relative_standard_error == pytest.approx(loss.standard_error / 1.02)
    assert loss.n_paths == 2 and loss.recovery_rate == 0.40 and loss.margin_period == 10
    uncollateralised = expected_credit_loss(intensity, exposure, 0.40, UNCOLLATERALISED)
    expected = 0.6 * ((0.5 * 3 + 0.2 * 1) / 2 + (0.25 * 5 + 0.4 * 3) / 2)
    assert uncollateralised.expected_loss == pytest.approx(expected, abs=tol)
    assert uncollateralised.posted_collateral_loss is None
    low, high = loss.interval()
    assert low < loss.expected_loss < high


@pytest.mark.parametrize(("rate", "share"), [(0.0, 1.0), (0.15, 0.85), (0.55, 0.45), (1.0, 0.0)])
def test_recovery_rates_including_the_bounds(rate: float, share: float) -> None:
    intensity, exposure = hand_case()
    loss = expected_credit_loss(intensity, exposure, rate)
    assert loss.expected_loss == pytest.approx(share * 1.7, abs=1e-12)
    if rate == 1.0:
        assert loss.expected_loss == 0.0
        assert math.isnan(loss.relative_standard_error)


@pytest.mark.parametrize("rate", [-0.01, 1.01, math.nan, True])
def test_invalid_recovery_rate_is_refused(rate: float) -> None:
    intensity, exposure = hand_case()
    with pytest.raises(CounterpartyError):
        expected_credit_loss(intensity, exposure, rate)


def test_weighted_exposure_hand_case() -> None:
    intensity, exposure = hand_case()
    profile = default_weighted_exposure(intensity, exposure, batches=2)
    assert profile.profile[0] == 0.0
    assert profile.profile[1] == pytest.approx(0.6 / 0.35, abs=1e-12)
    assert profile.profile[2] == pytest.approx(1.1 / 0.325, abs=1e-12)
    assert profile.default_probability.tolist() == pytest.approx([0.0, 0.35, 0.325])
    assert profile.independent_profile.tolist() == pytest.approx([0.0, 1.5, 3.5])
    loo_day1 = [0.2 * 1 / 0.2, 0.5 * 2 / 0.5]
    centred = np.asarray(loo_day1) - np.mean(loo_day1)
    assert profile.standard_error[1] == pytest.approx(
        math.sqrt(0.5 * float(np.sum(centred**2))), abs=1e-12
    )


def test_dependence_measure_hand_case() -> None:
    intensity, exposure = hand_case()
    measure = dependence_measure(intensity, exposure, batches=2)
    assert measure.numerator == pytest.approx(1.7, abs=1e-12)
    assert measure.denominator == pytest.approx(0.35 * 1.5 + 0.325 * 3.5, abs=1e-12)
    assert measure.value == pytest.approx(1.7 / 1.6625, abs=1e-12)
    assert measure.daily_ratio[1] == pytest.approx(0.6 / (0.35 * 1.5), abs=1e-12)
    assert measure.daily_ratio[2] == pytest.approx(1.1 / (0.325 * 3.5), abs=1e-12)
    assert np.sum(measure.daily_weight * measure.daily_ratio) / np.sum(
        measure.daily_weight
    ) == pytest.approx(measure.value, abs=1e-12)
    # Leave one path out: the measure of a single path is one.
    assert measure.standard_error == pytest.approx(0.0, abs=1e-12)


def test_zero_exposure_and_zero_intensity_give_no_measure() -> None:
    intensity, _ = hand_case()
    zero = constructed_exposure([[0.0] * 3] * 2, [[0.0] * 3] * 2, [[0.0] * 3] * 2)
    assert expected_credit_loss(intensity, zero).expected_loss == 0.0
    assert math.isnan(dependence_measure(intensity, zero, batches=2).value)
    silent = constructed_intensity([[0.0] * 3] * 2)
    _, exposure = hand_case()
    assert expected_credit_loss(silent, exposure).expected_loss == 0.0
    profile = default_weighted_exposure(silent, exposure, batches=2)
    assert math.isnan(profile.profile[1]) and math.isnan(profile.profile[2])
    assert math.isnan(dependence_measure(silent, exposure, batches=2).value)


def test_estimator_inputs_are_checked() -> None:
    intensity, exposure = hand_case()
    other = constructed_intensity(HAND_P, DEALER_B)
    with pytest.raises(CounterpartyError):
        expected_credit_loss(other, exposure)
    moved = constructed_exposure(HAND_XE, HAND_Q, HAND_U, ids=[0, 5])
    with pytest.raises(CounterpartyError):
        dependence_measure(intensity, moved, batches=2)
    short = constructed_exposure(
        [row[:2] for row in HAND_XE], [row[:2] for row in HAND_Q], [row[:2] for row in HAND_U]
    )
    with pytest.raises(CounterpartyError):
        expected_credit_loss(intensity, short)
    with pytest.raises(CounterpartyError):
        dependence_measure(intensity, exposure, batches=3)
    with pytest.raises(CounterpartyError):
        dependence_measure(intensity, exposure, batches=1)
    with pytest.raises(CounterpartyError):
        default_weighted_exposure(intensity, exposure, "collateralised")  # type: ignore[arg-type]
    twice = constructed_intensity(HAND_P, ids=[3, 3])
    with pytest.raises(CounterpartyError):
        expected_credit_loss(twice, constructed_exposure(HAND_XE, HAND_Q, HAND_U, ids=[3, 3]))


def test_rows_are_aligned_by_path_identifier() -> None:
    intensity, exposure = hand_case()
    reversed_exposure = constructed_exposure(HAND_XE[::-1], HAND_Q[::-1], HAND_U[::-1], ids=[1, 0])
    a = dependence_measure(intensity, exposure, batches=2)
    b = dependence_measure(intensity, reversed_exposure, batches=2)
    assert a.value == b.value
    assert expected_credit_loss(intensity, reversed_exposure).expected_loss == (
        expected_credit_loss(intensity, exposure).expected_loss
    )


# Stochastic paths: brute force, independence, determinism -----------------------------------


def brute_force(
    intensity: IntensityPaths, exposure: CloseOutExposure, basis: ExposureBasis, rho: float
) -> tuple[float, list[float], float]:
    """ECL, EE* and W by explicit loops with exactly rounded sums."""
    weights = intensity.default_weights().tolist()
    values = exposure.exposure(basis).tolist()
    n = len(weights)
    loss = 0.0
    profile = [0.0]
    top: list[float] = []
    bottom: list[float] = []
    for day in range(1, 31):
        wx = math.fsum(weights[i][day] * values[i][day] for i in range(n)) / n
        w = math.fsum(weights[i][day] for i in range(n)) / n
        x = math.fsum(values[i][day] for i in range(n)) / n
        loss += (1.0 - rho) * wx
        profile.append(wx / w)
        top.append(wx)
        bottom.append(w * x)
    return loss, profile, math.fsum(top) / math.fsum(bottom)


@pytest.mark.parametrize("beta", [-1.0, 0.0, 1.0, 2.0])
@pytest.mark.parametrize("basis", [COLLATERALISED, UNCOLLATERALISED])
def test_statistics_equal_a_brute_force_recomputation(beta: float, basis: ExposureBasis) -> None:
    intensity, exposure = stochastic(500, beta)
    loss, profile, measure = brute_force(intensity, exposure, basis, 0.40)
    ecl = expected_credit_loss(intensity, exposure, 0.40, basis)
    weighted = default_weighted_exposure(intensity, exposure, basis, batches=50)
    dependence = dependence_measure(intensity, exposure, basis, batches=50)
    assert abs(ecl.expected_loss - loss) <= EXPOSURE_TOLERANCE
    assert np.max(np.abs(weighted.profile - np.asarray(profile))) <= EXPOSURE_TOLERANCE
    assert abs(dependence.value - measure) <= DEPENDENCE_TOLERANCE


def test_batched_errors_equal_a_brute_force_jackknife() -> None:
    intensity, exposure = stochastic(300, 1.0)
    measure = dependence_measure(intensity, exposure, UNCOLLATERALISED, batches=10)
    weights = intensity.default_weights()[:, 1:]
    values = exposure.uncollateralised[:, 1:]
    estimates = []
    for batch in range(10):
        keep = np.ones(300, dtype=bool)
        keep[batch * 30 : (batch + 1) * 30] = False
        w, x = weights[keep], values[keep]
        estimates.append(
            float(np.sum((w * x).mean(axis=0)) / np.sum(w.mean(axis=0) * x.mean(axis=0)))
        )
    centred = np.asarray(estimates) - np.mean(estimates)
    expected = math.sqrt(0.9 * float(np.sum(centred**2)))
    assert measure.standard_error == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("basis", [COLLATERALISED, UNCOLLATERALISED])
@pytest.mark.parametrize("margin_period", [1, 5, 10])
def test_dependence_is_exactly_one_at_independence(
    basis: ExposureBasis, margin_period: int
) -> None:
    for lam in (0.001, 0.02, 0.10):
        intensity, exposure = stochastic(2000, 0.0, lam, margin_period)
        measure = dependence_measure(intensity, exposure, basis)
        assert measure.value == 1.0
        assert abs(measure.value - 1.0) <= DEPENDENCE_TOLERANCE
        assert measure.standard_error == 0.0
        assert np.all(measure.daily_ratio[1:] == 1.0)


def test_weighted_exposure_at_independence_is_the_plain_profile() -> None:
    intensity, exposure = stochastic(2000, 0.0)
    weighted = default_weighted_exposure(intensity, exposure)
    assert np.max(np.abs(weighted.profile - weighted.independent_profile)) <= 1e-12


def test_results_do_not_depend_on_path_order() -> None:
    intensity, exposure = stochastic(1000, 1.0)
    order = (np.arange(1000, dtype=np.int64) * 7919) % 1000
    assert np.unique(order).shape[0] == 1000
    permuted_intensity = IntensityPaths(
        intensity.dealer,
        intensity.annual_intensity,
        intensity.beta,
        intensity.path_ids[order],
        intensity.intensity[order],
        intensity.step_probability[order],
        intensity.cumulative[order],
    )
    permuted_exposure = CloseOutExposure(
        exposure.dealer,
        exposure.margin_period,
        exposure.jump,
        exposure.path_ids[order],
        exposure.collateralised[order],
        exposure.posted_part[order],
        exposure.replacement_part[order],
        exposure.uncollateralised[order],
    )
    for basis in (COLLATERALISED, UNCOLLATERALISED):
        a = dependence_measure(intensity, exposure, basis)
        b = dependence_measure(permuted_intensity, permuted_exposure, basis)
        assert (a.value, a.standard_error) == (b.value, b.standard_error)
        c = expected_credit_loss(intensity, exposure, basis=basis)
        d = expected_credit_loss(permuted_intensity, permuted_exposure, basis=basis)
        assert (c.expected_loss, c.standard_error) == (d.expected_loss, d.standard_error)
        e = default_weighted_exposure(intensity, exposure, basis)
        f = default_weighted_exposure(permuted_intensity, permuted_exposure, basis)
        assert np.array_equal(e.profile, f.profile)


def test_paths_produced_in_chunks_give_identical_results() -> None:
    market = model("reference", REGIME, LAW)
    timeline = CounterpartyTimeline.from_grid(market.grid)
    whole = simulate_equity(market, PathBlock(PRODUCTION, 0, 1200))
    curve = matched_curve(0.10, 1.0, distress_of(market, whole), timeline)
    parts = [simulate_equity(market, chunk) for chunk in PathBlock(PRODUCTION, 0, 1200).chunks(500)]

    def measure(paths_list: list[EquityPaths]) -> tuple[float, float]:
        intensities = [
            intensity_paths(DEALER_A, curve, distress_of(market, p), timeline) for p in paths_list
        ]
        exposures = [close_out_exposure(short_forward(p), CloseOutTiming()) for p in paths_list]
        intensity = IntensityPaths(
            DEALER_A,
            0.10,
            1.0,
            np.concatenate([i.path_ids for i in intensities]),
            np.concatenate([i.intensity for i in intensities]),
            np.concatenate([i.step_probability for i in intensities]),
            np.concatenate([i.cumulative for i in intensities]),
        )
        exposure = CloseOutExposure(
            DEALER_A,
            10,
            0.0,
            np.concatenate([e.path_ids for e in exposures]),
            np.concatenate([e.collateralised for e in exposures]),
            np.concatenate([e.posted_part for e in exposures]),
            np.concatenate([e.replacement_part for e in exposures]),
            np.concatenate([e.uncollateralised for e in exposures]),
        )
        result = dependence_measure(intensity, exposure, UNCOLLATERALISED)
        return result.value, result.standard_error

    assert measure([whole]) == measure(parts) == measure(parts[::-1])


# Batching -----------------------------------------------------------------------------------


def test_batch_sums_and_jackknife() -> None:
    values = np.arange(10.0)
    assert batch_sums(values, 3).tolist() == [6.0, 15.0, 24.0]
    assert batch_sums(values, 10).tolist() == values.tolist()
    with pytest.raises(CounterpartyError):
        batch_sums(values, 11)
    sums = batch_sums(np.stack((np.ones(10), values), axis=1), 10)

    def mean(totals: FloatArray) -> FloatArray:
        result: FloatArray = totals[:, 1] / totals[:, 0]
        return result

    estimate, error = jackknife(sums, mean)
    assert estimate == pytest.approx(4.5)
    assert error == pytest.approx(float(np.std(values, ddof=1)) / math.sqrt(10), rel=1e-12)
    assert BATCH_COUNT == 100
    low, high = normal_interval(1.0, 0.1)
    assert (low, high) == pytest.approx((1.0 - 0.1959963984540054, 1.0 + 0.1959963984540054))


def test_batched_sums_in_blocks_equal_the_batch_sums_of_all_rows() -> None:
    rng = np.random.default_rng(7)
    values = rng.normal(size=(103, 3))
    for blocks in ([103], [1, 102], [10, 10, 83], [50, 3, 3, 47]):
        sums = BatchedSums(103, 7, (3,))
        start = 0
        for count in blocks:
            sums.add(values[start : start + count])
            start += count
        assert sums.complete
        np.testing.assert_allclose(sums.sums, batch_sums(values, 7), rtol=1e-13, atol=1e-13)
    partial = BatchedSums(103, 7, (3,))
    partial.add(values[:20])
    assert not partial.complete
    with pytest.raises(CounterpartyError):
        partial.add(values)
    with pytest.raises(CounterpartyError):
        partial.add(np.zeros((2, 4)))
    with pytest.raises(CounterpartyError):
        BatchedSums(5, 6, (1,))


def _rows(
    intensity: IntensityPaths, exposure: CloseOutExposure, start: int, stop: int
) -> tuple[IntensityPaths, CloseOutExposure]:
    part = slice(start, stop)
    return (
        IntensityPaths(
            intensity.dealer,
            intensity.annual_intensity,
            intensity.beta,
            intensity.path_ids[part],
            intensity.intensity[part],
            intensity.step_probability[part],
            intensity.cumulative[part],
        ),
        CloseOutExposure(
            exposure.dealer,
            exposure.margin_period,
            exposure.jump,
            exposure.path_ids[part],
            exposure.collateralised[part],
            exposure.posted_part[part],
            exposure.replacement_part[part],
            exposure.uncollateralised[part],
        ),
    )


@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("basis", [COLLATERALISED, UNCOLLATERALISED])
def test_streamed_dependence_equals_the_measure_on_all_paths(
    beta: float, basis: ExposureBasis
) -> None:
    intensity, exposure = stochastic(600, beta)
    whole = dependence_measure(intensity, exposure, basis, batches=20)
    accumulator = DependenceAccumulator((DEALER_A,), 600, basis, batches=20)
    for start, stop in ((0, 170), (170, 171), (171, 600)):
        accumulator.add(*_rows(intensity, exposure, start, stop))
    streamed = accumulator.result(DEALER_A)
    assert streamed.value == pytest.approx(whole.value, rel=1e-12)
    assert streamed.standard_error == pytest.approx(whole.standard_error, rel=1e-9, abs=1e-15)
    np.testing.assert_allclose(streamed.daily_ratio, whole.daily_ratio, rtol=1e-12)
    if beta == 0.0:
        assert streamed.value == 1.0 and streamed.standard_error == 0.0
    pooled = accumulator.result(AGGREGATE)
    assert pooled.value == streamed.value and pooled.dealer == AGGREGATE


def test_pooled_dependence_sums_numerators_and_denominators() -> None:
    first, exposure = stochastic(400, 1.0)
    second = IntensityPaths(
        DEALER_B,
        first.annual_intensity,
        first.beta,
        first.path_ids,
        first.intensity,
        first.step_probability,
        first.cumulative,
    )
    other = CloseOutExposure(
        DEALER_B,
        exposure.margin_period,
        exposure.jump,
        exposure.path_ids,
        0.5 * exposure.collateralised,
        0.5 * exposure.posted_part,
        0.5 * exposure.replacement_part,
        0.5 * exposure.uncollateralised,
    )
    accumulator = DependenceAccumulator((DEALER_A, DEALER_B), 400, COLLATERALISED, batches=8)
    accumulator.add(first, exposure)
    assert not accumulator.complete
    with pytest.raises(CounterpartyError):
        accumulator.result()
    accumulator.add(second, other)
    a = dependence_measure(first, exposure, COLLATERALISED, batches=8)
    b = dependence_measure(second, other, COLLATERALISED, batches=8)
    pooled = accumulator.result()
    expected = (a.numerator + b.numerator) / (a.denominator + b.denominator)
    assert pooled.value == pytest.approx(expected, rel=1e-12)
    with pytest.raises(CounterpartyError):
        accumulator.add(first, exposure)  # beyond the declared paths and out of order
    with pytest.raises(CounterpartyError):
        DependenceAccumulator((), 400, COLLATERALISED)
    late = DependenceAccumulator((DEALER_A,), 400, COLLATERALISED, batches=8)
    late.add(*_rows(first, exposure, 200, 400))
    with pytest.raises(CounterpartyError):
        late.add(*_rows(first, exposure, 0, 200))
    stranger = DependenceAccumulator((DEALER_A,), 400, COLLATERALISED, batches=8)
    with pytest.raises(CounterpartyError):
        stranger.add(second, other)


def test_calibration_spread() -> None:
    spread = calibration_spread({1: 1.2, 0: 1.0, 2: 1.1})
    assert spread.sets == (0, 1, 2) and spread.production == 1.0
    assert (spread.minimum, spread.maximum) == (1.0, 1.2)
    assert spread.standard_deviation == pytest.approx(0.1, rel=1e-12)
    single = calibration_spread({0: 3.0})
    assert math.isnan(single.standard_deviation)
    with pytest.raises(CounterpartyError):
        CalibrationSpread((1, 0), (1.0, 2.0))
    without_production = CalibrationSpread((1,), (1.0,))
    with pytest.raises(CounterpartyError):
        _ = without_production.production


# Self-normalised estimates and the effect of a default ---------------------------------------


def test_self_normalised_hand_case() -> None:
    weights = np.array([0.1, 0.3, 0.6])
    outcomes = np.array([1.0, 0.0, 1.0])
    result = self_normalised(weights, outcomes, np.arange(3), batches=3)
    assert result.estimate == pytest.approx(0.7, abs=1e-12)
    assert result.effective_sample_size == pytest.approx(1.0 / 0.46, abs=1e-12)
    assert result.weight_sum == pytest.approx(1.0)
    loo = np.array([0.6 / 0.9, 0.7 / 0.7, 0.1 / 0.4])
    expected = math.sqrt(2.0 / 3.0 * float(np.sum((loo - loo.mean()) ** 2)))
    assert result.standard_error == pytest.approx(expected, abs=1e-12)
    assert result.computational_paths == 0 and result.verified
    assert result.lower_bound == pytest.approx(0.7) and result.upper_bound == pytest.approx(0.7)
    assert result.events == 2


def test_non_financial_paths_are_excluded_and_bound_the_estimate() -> None:
    weights = np.array([0.1, 0.3, 0.6, 0.5])
    outcomes = np.array([1.0, 0.0, 1.0, math.nan])
    result = self_normalised(weights, outcomes, np.arange(4), batches=3)
    assert result.estimate == pytest.approx(0.7)
    assert result.n_paths == 3 and result.computational_paths == 1
    assert result.lower_bound == pytest.approx(0.7 / 1.5)
    assert result.upper_bound == pytest.approx(1.2 / 1.5)
    assert result.computational_share == 0.25 and not result.verified
    assert result.events == 2
    assert COMPUTATIONAL_SHARE_LIMIT == 0.001
    free = self_normalised(
        weights, np.array([2.0, -1.0, 0.5, math.nan]), np.arange(4), batches=3, bounds=None
    )
    assert free.lower_bound is None and free.upper_bound is None
    with pytest.raises(CounterpartyError):
        self_normalised(weights, np.array([2.0, 0.0, 0.0, 0.0]), np.arange(4), batches=2)
    with pytest.raises(CounterpartyError):
        self_normalised(np.array([-0.1, 0.3, 0.6, 0.5]), outcomes, np.arange(4), batches=2)
    with pytest.raises(CounterpartyError):
        self_normalised(np.zeros(4), np.zeros(4), np.arange(4), batches=2)
    with pytest.raises(CounterpartyError):
        self_normalised(weights, np.array([0.0, math.inf, 0.0, 0.0]), np.arange(4), batches=2)


def test_path_outcome_of_each_status() -> None:
    class Stub:
        def __init__(self, status: PathStatus) -> None:
            self.status = status

    assert path_outcome(Stub(PathStatus.LIQUIDITY_FAILURE)) == 1.0  # type: ignore[arg-type]
    assert path_outcome(Stub(PathStatus.VALID)) == 0.0  # type: ignore[arg-type]
    for status in (
        PathStatus.INVALID_INPUT,
        PathStatus.OPTIMISER_ERROR,
        PathStatus.COMPUTATIONAL_ERROR,
    ):
        assert math.isnan(path_outcome(Stub(status)))  # type: ignore[arg-type]


def test_default_effect_hand_case() -> None:
    weights = np.array([0.2, 0.3, 0.5])
    with_default = np.array([1.0, 1.0, 0.0])
    without_default = np.array([0.0, 1.0, 0.0])
    effect = default_effect(weights, with_default, without_default, np.arange(3), batches=3)
    assert effect.effect == pytest.approx(0.2, abs=1e-12)
    assert effect.with_default == pytest.approx(0.5, abs=1e-12)
    assert effect.without_default == pytest.approx(0.3, abs=1e-12)
    assert effect.unweighted_without_default == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert effect.market_selection == pytest.approx(0.3 - 1.0 / 3.0, abs=1e-12)
    loo = np.array([0.0 / 0.8, 0.2 / 0.7, 0.2 / 0.5])
    assert effect.standard_error == pytest.approx(
        math.sqrt(2.0 / 3.0 * float(np.sum((loo - loo.mean()) ** 2))), abs=1e-12
    )
    loo_m = np.array([0.3 / 0.8 - 0.5, 0.0 / 0.7 - 0.0, 0.3 / 0.5 - 0.5])
    assert effect.market_selection_error == pytest.approx(
        math.sqrt(2.0 / 3.0 * float(np.sum((loo_m - loo_m.mean()) ** 2))), abs=1e-12
    )
    assert effect.effective_sample_size == pytest.approx(1.0 / 0.38)
    assert effect.lower_bound == pytest.approx(0.2) and effect.upper_bound == pytest.approx(0.2)
    assert (effect.events_with_default, effect.events_without_default) == (2, 1)
    assert (effect.discordant_higher, effect.discordant_lower) == (1, 0)


def test_default_effect_pairs_the_arms() -> None:
    weights = np.array([0.2, 0.3, 0.5, 0.4])
    with_default = np.array([1.0, 1.0, 0.0, math.nan])
    without_default = np.array([0.0, 1.0, 0.0, 0.0])
    effect = default_effect(weights, with_default, without_default, np.arange(4), batches=3)
    assert effect.n_paths == 3 and effect.computational_paths == 1
    assert effect.effect == pytest.approx(0.2)
    assert effect.lower_bound == pytest.approx((0.2 - 0.4 * 0.0) / 1.4)
    assert effect.upper_bound == pytest.approx((0.2 + 0.4 * 1.0) / 1.4)
    # The excluded fourth path counts in neither arm.
    assert (effect.events_with_default, effect.events_without_default) == (2, 1)
    saved = default_effect(
        weights[:3], np.array([0.0, 1.0, 0.0]), np.array([1.0, 1.0, 0.0]), np.arange(3), batches=3
    )
    assert (saved.discordant_higher, saved.discordant_lower) == (0, 1)
    same = default_effect(
        weights[:3], without_default[:3], without_default[:3], np.arange(3), batches=3
    )
    assert same.effect == 0.0 and same.standard_error == 0.0


def test_market_selection_at_independence_is_zero_and_tilts_with_beta() -> None:
    market, paths = equity(20_000)
    timeline = CounterpartyTimeline.from_grid(market.grid)
    distress = distress_of(market, paths)
    thresholds = ThresholdSet.for_block(PathBlock(PRODUCTION, 0, 20_000))
    sell_off = (np.asarray(distress.values)[:, 30] > 1.0).astype(float)
    selection = {}
    for beta in (0.0, 2.0):
        curve = flat_curve(0.10) if beta == 0.0 else matched_curve(0.10, beta, distress, timeline)
        forced = sample_conditional_defaults(
            intensity_paths(DEALER_A, curve, distress, timeline), thresholds
        )
        effect = conditional_effect(forced, np.maximum(sell_off, 0.0), sell_off)
        assert effect.effect == 0.0
        selection[beta] = effect
    assert abs(selection[0.0].market_selection) <= 1e-12
    assert selection[0.0].market_selection_error <= 1e-12
    assert selection[2.0].market_selection > 10.0 * selection[2.0].market_selection_error
    estimate = conditional_estimate(
        sample_conditional_defaults(
            intensity_paths(DEALER_A, flat_curve(0.10), distress, timeline), thresholds
        ),
        sell_off,
    )
    assert estimate.estimate == pytest.approx(float(sell_off.mean()), abs=1e-12)


# Joint default ------------------------------------------------------------------------------


def test_joint_default_hand_case() -> None:
    first = constructed_intensity([[0.0, 0.1], [0.0, 0.3]], DEALER_A)
    second = constructed_intensity([[0.0, 0.2], [0.0, 0.4]], DEALER_B)
    joint = joint_default(first, second, batches=2)
    assert joint.probability_first == pytest.approx(0.2, abs=1e-12)
    assert joint.probability_second == pytest.approx(0.3, abs=1e-12)
    assert joint.probability_joint == pytest.approx(0.07, abs=1e-12)
    assert joint.ratio == pytest.approx(0.07 / 0.06, abs=1e-12)
    assert joint.variation_first == pytest.approx(0.1 / 0.2, abs=1e-12)
    assert joint.cumulative_joint[1] == pytest.approx(0.07, abs=1e-12)
    assert joint.sampled_joint is None and joint.sampled_ratio is None
    with pytest.raises(CounterpartyError):
        joint_default(first, first, batches=2)


def test_joint_default_ratio_is_one_plus_squared_variation_for_equal_dealers() -> None:
    market, paths = equity(20_000)
    timeline = CounterpartyTimeline.from_grid(market.grid)
    distress = distress_of(market, paths)
    thresholds = ThresholdSet.for_block(PathBlock(PRODUCTION, 0, 20_000))
    for beta in (0.0, 1.0, -1.0):
        curve = flat_curve(0.10) if beta == 0.0 else matched_curve(0.10, beta, distress, timeline)
        first = intensity_paths(DEALER_A, curve, distress, timeline)
        second = intensity_paths(DEALER_B, curve, distress, timeline)
        draws = sample_defaults((first, second), thresholds)
        joint = joint_default(first, second, draws)
        assert joint.ratio == pytest.approx(1.0 + joint.variation_first**2, rel=1e-10)
        if beta == 0.0:
            assert joint.ratio == pytest.approx(1.0, abs=1e-12)
            assert joint.variation_first == pytest.approx(0.0, abs=1e-12)
        else:
            assert joint.ratio > 1.0 + 5.0 * joint.ratio_error
        assert joint.sampled_first is not None and joint.sampled_joint is not None
        assert joint.sampled_first.events == int(draws.defaulted(DEALER_A).sum())
        assert joint.sampled_joint.events == int(draws.joint().sum())
    opposite = intensity_paths(
        DEALER_B, matched_curve(0.10, -1.0, distress, timeline), distress, timeline
    )
    positive = intensity_paths(
        DEALER_A, matched_curve(0.10, 1.0, distress, timeline), distress, timeline
    )
    negative = joint_default(positive, opposite)
    assert negative.ratio < 1.0 - 5.0 * negative.ratio_error


# Proportions and comparisons ----------------------------------------------------------------


def test_clopper_pearson_interval() -> None:
    interval = clopper_pearson(10, 100)
    assert interval.estimate == 0.1 and not interval.one_sided
    assert interval.lower == pytest.approx(float(stats.beta.ppf(0.025, 10, 91)))
    assert interval.upper == pytest.approx(float(stats.beta.ppf(0.975, 11, 90)))
    zero = clopper_pearson(0, 1000)
    assert zero.one_sided and zero.lower == 0.0 and zero.estimate == 0.0
    assert zero.upper == pytest.approx(1.0 - 0.05 ** (1.0 / 1000.0))
    assert zero.upper > 0.0
    full = clopper_pearson(5, 5)
    assert full.upper == 1.0
    for bad in ((-1, 10), (11, 10), (0, 0)):
        with pytest.raises(CounterpartyError):
            clopper_pearson(*bad)


def test_homogeneity_test() -> None:
    two = homogeneity_test([1.0, 1.3], [0.1, 0.1])
    z = 0.3 / math.sqrt(0.02)
    assert two.statistic == pytest.approx(z**2)
    assert two.p_value == pytest.approx(2.0 * float(stats.norm.sf(z)))
    three = homogeneity_test([1.0, 1.0, 1.0], [0.1, 0.2, 0.3])
    assert three.statistic == 0.0 and three.p_value == 1.0 and three.degrees_of_freedom == 2
    with pytest.raises(CounterpartyError):
        homogeneity_test([1.0], [0.1])
    with pytest.raises(CounterpartyError):
        homogeneity_test([1.0, 2.0], [0.1, 0.0])


def test_convergence_checks() -> None:
    """Two halves and three seeds per quantity, Holm across the eligible ones: an agreeing
    quantity passes, a drifting one fails, one with too few events makes no claim."""
    agree = ConvergenceInput("agree", ((1.00, 0.01), (1.01, 0.01)), ((1.0, 0.01),) * 3, 500)
    drift = ConvergenceInput("drift", ((1.00, 0.01), (1.20, 0.01)), ((1.0, 0.01),) * 3, 500)
    rare = ConvergenceInput("rare", ((0.0, 0.01), (0.5, 0.01)), ((0.0, 0.01),) * 3, 12)
    smooth = ConvergenceInput("smooth", ((2.0, 0.1), (2.1, 0.1)), ((2.0, 0.1),) * 3)
    results = {r.name: r for r in convergence_checks((agree, drift, rare, smooth))}
    assert results["agree"].passed is True and results["smooth"].passed is True
    assert results["drift"].passed is False
    assert results["rare"].eligible is False and results["rare"].passed is None
    single = homogeneity_test([1.00, 1.20], [0.01, 0.01]).p_value
    assert results["drift"].halves_adjusted == pytest.approx(min(1.0, 3 * single), rel=1e-12)
    with pytest.raises(CounterpartyError):
        convergence_checks(())
    with pytest.raises(CounterpartyError):
        convergence_checks((agree, agree))
    with pytest.raises(CounterpartyError):
        convergence_checks((ConvergenceInput("few", agree.halves, agree.seeds[:2], 500),))
