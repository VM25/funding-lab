"""Default probabilities of matched intensities and the quantities reported with them:
scale profile and its approximation, default-day distributions, coefficient of variation,
joint-default ratio, and the batch accumulators."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pytest
from counterparty_testing import model
from scipy import special

from marginbound.counterparty.intensity import (
    MomentAccumulator,
    ProductAccumulator,
    coefficient_of_variation,
    coefficient_of_variation_vector,
    cumulative_default_probability,
    default_day_distribution,
    joint_default_ratio,
    joint_ratio_matrix,
    mean_default_day,
    scale_approximation,
    scale_profile,
    target_default_day_distribution,
    total_variation,
)
from marginbound.counterparty.types import (
    CounterpartyError,
    CounterpartyTimeline,
    DistressIndex,
    ScaleCurve,
    intensity_paths,
)
from marginbound.market.streams import PILOT, ROOT_SEED, PathBlock, Source, raw_words, to_uniform

FloatArray = npt.NDArray[np.float64]


def timeline() -> CounterpartyTimeline:
    return CounterpartyTimeline(model().dates)


def curve(lam: float, beta: float, scale: FloatArray | None = None) -> ScaleCurve:
    values = np.full(31, lam) if scale is None else scale
    values = np.array(values, dtype=np.float64)
    values[0] = 0.0
    return ScaleCurve("gaussian", "full", lam, beta, values, 0, 1, 0.0)


def distress(values: FloatArray) -> DistressIndex:
    return DistressIndex("gaussian", "full", np.arange(values.shape[0]), values)


def normals(n: int, width: int, start: int) -> FloatArray:
    """Standard normals from the keyed pilot stream, shape (n, width)."""
    words = raw_words(ROOT_SEED, Source.MARKET_RATES, PathBlock(PILOT, start, n), 512, width)
    values: FloatArray = special.ndtri(to_uniform(words))
    return values


def random_index(n: int, start: int) -> FloatArray:
    z = np.zeros((n, 41))
    z[:, 1:] = np.cumsum(normals(n, 40, start) / math.sqrt(30.0), axis=1)
    return z


def test_scale_approximation_is_the_inverse_mean_of_the_driver() -> None:
    for beta in (-2.0, -0.5, 0.0, 1.0):
        approximation = scale_approximation(beta)
        assert approximation[0] == 0.0 and approximation[1] == 1.0
        for day in (2, 15, 30):
            expected = 1.0 / math.exp(beta**2 * (day - 1) / 60.0)
            assert approximation[day] == pytest.approx(expected, rel=1e-15)
    np.testing.assert_array_equal(scale_approximation(0.0)[1:], 1.0)
    with pytest.raises(CounterpartyError):
        scale_approximation(math.inf)
    with pytest.raises(CounterpartyError):
        scale_approximation(1.0, horizon=0)


def test_scale_profile() -> None:
    profile = scale_profile(curve(0.02, 1.0, np.linspace(0.0, 0.03, 31)))
    np.testing.assert_allclose(profile, np.linspace(0.0, 0.03, 31) / 0.02, rtol=1e-15)
    assert profile[0] == 0.0
    with pytest.raises(CounterpartyError):
        scale_profile(curve(0.0, 1.0))


def test_constant_intensity_gives_the_target_default_day_distribution() -> None:
    tl = timeline()
    lam = 0.1
    paths = intensity_paths("dealer_a", curve(lam, 0.0), distress(random_index(5, 1)), tl)
    target = tl.target_cumulative_probability(lam)
    np.testing.assert_allclose(
        cumulative_default_probability(paths), np.tile(target, (5, 1)), rtol=0, atol=1e-16
    )
    weights = paths.default_weights().mean(axis=0)
    # w_t = S(t - 1) p(t) = F*(t) - F*(t - 1) for a constant intensity.
    np.testing.assert_allclose(weights[1:], np.diff(target), rtol=1e-12, atol=0)
    matched = default_day_distribution(weights)
    expected = target_default_day_distribution(target)
    np.testing.assert_allclose(matched, expected, rtol=1e-12, atol=0)
    assert total_variation(matched, expected) <= 1e-12
    hand = sum(t * (target[t] - target[t - 1]) for t in range(1, 31)) / target[30]
    assert mean_default_day(expected) == pytest.approx(hand, rel=1e-14)
    assert float(np.sum(expected)) == pytest.approx(1.0, abs=1e-15)


def test_distribution_helpers() -> None:
    p = np.array([0.0, 0.5, 0.5])
    q = np.array([0.0, 0.0, 1.0])
    assert total_variation(p, q) == pytest.approx(0.5)
    assert total_variation(p, p) == 0.0
    assert mean_default_day(q) == 2.0
    assert mean_default_day(p) == 1.5
    with pytest.raises(CounterpartyError):
        total_variation(p, q[:2])
    with pytest.raises(CounterpartyError):
        default_day_distribution(np.zeros(31))
    with pytest.raises(CounterpartyError):
        default_day_distribution(np.array([0.0, -1.0, 2.0]))
    with pytest.raises(CounterpartyError):
        target_default_day_distribution(np.zeros(31))
    with pytest.raises(CounterpartyError):
        target_default_day_distribution(np.array([0.0, 0.2, 0.1]))


def test_coefficient_of_variation_and_joint_ratio_scalars() -> None:
    assert coefficient_of_variation(2.0, 1.0) == 0.5
    assert coefficient_of_variation(0.0, 0.0) == 0.0
    assert joint_default_ratio(0.1, 0.2, 0.03) == pytest.approx(1.5)
    with pytest.raises(CounterpartyError):
        coefficient_of_variation(1.0, -1.0)
    with pytest.raises(CounterpartyError):
        coefficient_of_variation(0.0, 1.0)
    with pytest.raises(CounterpartyError):
        joint_default_ratio(0.0, 0.1, 0.0)


def test_joint_ratio_is_one_plus_squared_cv_at_equal_beta_and_one_at_independence() -> None:
    tl = timeline()
    index = distress(random_index(4_000, 7))
    betas = (-1.0, 0.0, 1.0, 2.0)
    horizon = np.column_stack(
        [
            intensity_paths("dealer_a", curve(0.02, b), index, tl).horizon_probability()
            for b in betas
        ]
    )
    accumulator = ProductAccumulator(len(betas))
    for first in range(0, 4_000, 500):
        accumulator.add(horizon[first : first + 500])
    means, products = accumulator.means()
    ratio = joint_ratio_matrix(means, products)
    cv = coefficient_of_variation_vector(means, products)
    np.testing.assert_allclose(np.diag(ratio), 1.0 + cv**2, rtol=1e-12)
    np.testing.assert_allclose(ratio[1], 1.0, rtol=1e-12)
    np.testing.assert_allclose(ratio, ratio.T, rtol=0, atol=0)
    # Brute force on the whole sample.
    brute = np.mean(horizon[:, 3] * horizon[:, 0]) / (
        np.mean(horizon[:, 3]) * np.mean(horizon[:, 0])
    )
    assert ratio[3, 0] == pytest.approx(brute, rel=1e-12)
    assert ratio[0, 3] < 1.0 < ratio[3, 2]
    estimate, error = accumulator.jackknife(joint_ratio_matrix)
    np.testing.assert_array_equal(estimate, ratio)
    assert np.all(error[[0, 2, 3]][:, [0, 2, 3]] > 0.0)
    assert np.all(error[1] < 1e-12)


def test_moment_accumulator_matches_the_whole_sample() -> None:
    values = np.exp(normals(1_003, 4, 9_000))
    accumulator = MomentAccumulator(4)
    for first in range(0, 1_003, 100):
        accumulator.add(values[first : first + 100])
    assert accumulator.count == 1_003 and accumulator.batches == 11
    np.testing.assert_allclose(accumulator.mean(), values.mean(axis=0), rtol=1e-14)
    np.testing.assert_allclose(accumulator.variance(), values.var(axis=0, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(
        accumulator.standard_error(), values.std(axis=0, ddof=1) / math.sqrt(1_003), rtol=1e-12
    )
    head, tail = MomentAccumulator(4), MomentAccumulator(4)
    for start in range(0, 500, 100):
        head.add(values[start : start + 100])
    for start in range(500, 1_003, 100):
        tail.add(values[start : start + 100])
    head.extend(tail)
    np.testing.assert_array_equal(head.mean(), accumulator.mean())
    np.testing.assert_array_equal(head.variance(), accumulator.variance())
    with pytest.raises(CounterpartyError):
        accumulator.add(values[:, :3])
    with pytest.raises(CounterpartyError):
        MomentAccumulator(4).mean()
    with pytest.raises(CounterpartyError):
        head.extend(MomentAccumulator(3))
    with pytest.raises(CounterpartyError):
        MomentAccumulator(0)


def test_jackknife_of_a_mean_is_the_standard_error_of_batch_means() -> None:
    values = normals(2_000, 2, 20_000)
    accumulator = ProductAccumulator(2)
    for first in range(0, 2_000, 200):
        accumulator.add(values[first : first + 200])
    estimate, error = accumulator.jackknife(lambda means, products: means)
    batch_means = values.reshape(10, 200, 2).mean(axis=1)
    np.testing.assert_allclose(estimate, values.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(error, batch_means.std(axis=0, ddof=1) / math.sqrt(10), rtol=1e-10)
    single = ProductAccumulator(2)
    single.add(values)
    with pytest.raises(CounterpartyError):
        single.jackknife(lambda means, products: means)
    with pytest.raises(CounterpartyError):
        ProductAccumulator(2).means()
