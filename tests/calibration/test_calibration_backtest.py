"""Kupiec statistic, Holm procedure and model quantiles."""

import math

import numpy as np
import pytest
from scipy import stats

from marginbound.calibration.backtest import (
    COVERAGE_LEVELS,
    BacktestError,
    coverage_test,
    exceedance_count,
    expected_rate,
    gaussian_quantile,
    holm,
    keyed_generator,
    kupiec,
    simulate_t_sum_quantiles,
    student_t_quantile,
)


def test_kupiec_hand_computed() -> None:
    """n = 250, x = 5, a = 0.01, so pi_hat = 0.02.

    ln L0 = 245 ln 0.99 + 5 ln 0.01 = -2.462332 - 23.025851 = -25.488183
    ln L1 = 245 ln 0.98 + 5 ln 0.02 = -4.949663 - 19.560115 = -24.509778
    LR = -2 ln L0 + 2 ln L1 = 50.976366 - 49.019557 = 1.956810
    p = P(chi2(1) > 1.956810) = 0.161855
    """
    result = kupiec(250, 5, 0.01)
    assert result.statistic == pytest.approx(1.956810, abs=1e-6)
    assert result.p_value == pytest.approx(0.161855, abs=1e-6)
    assert result.binomial_p_value == pytest.approx(stats.binomtest(5, 250, 0.01).pvalue)


def test_kupiec_zero_exceedances() -> None:
    """x = 0: LR = -2 n ln(1 - a) = -500 ln 0.99 = 5.025168."""
    assert kupiec(250, 0, 0.01).statistic == pytest.approx(-500 * math.log(0.99), abs=1e-9)


def test_kupiec_at_expected_rate_is_zero() -> None:
    assert kupiec(1000, 10, 0.01).statistic == pytest.approx(0.0, abs=1e-12)


def test_kupiec_rejects_invalid_input() -> None:
    with pytest.raises(BacktestError):
        kupiec(10, 11, 0.01)
    with pytest.raises(BacktestError):
        kupiec(10, 1, 0.0)


def test_holm_known_vector() -> None:
    """p = (0.01, 0.04, 0.03, 0.005), m = 4, level 0.05.

    Ordered: 0.005 <= 0.05/4 reject; 0.01 <= 0.05/3 reject; 0.03 > 0.05/2 stop.
    Adjusted: 4*0.005 = 0.02; 3*0.01 = 0.03; 2*0.03 = 0.06; max(0.06, 1*0.04) = 0.06.
    """
    reject, adjusted = holm([0.01, 0.04, 0.03, 0.005], 0.05)
    assert reject == [True, False, False, True]
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_stops_at_first_non_rejection() -> None:
    """0.001 <= 0.05/3 rejects; 0.03 > 0.05/2 stops, so 0.04 <= 0.05/1 is not rejected."""
    reject, _ = holm([0.001, 0.03, 0.04], 0.05)
    assert reject == [True, False, False]


def test_expected_rate_and_exceedances() -> None:
    assert expected_rate(0.01) == 0.01
    assert expected_rate(0.99) == pytest.approx(0.01)
    values = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    assert exceedance_count(values, -2.0, 0.01) == 1
    assert exceedance_count(values, 2.0, 0.99) == 1
    test = coverage_test("s", values, 1, 0.99, 2.0)
    assert test.result.exceedances == 1
    assert test.result.n_obs == 5


def test_gaussian_and_t_quantiles() -> None:
    assert gaussian_quantile(0.99, 2.0, 5) == pytest.approx(
        math.sqrt(5) * 2.0 * stats.norm.ppf(0.99)
    )
    nu = 5.0
    sd = 1.5
    q = student_t_quantile(0.01, sd, nu)
    assert q == pytest.approx(sd * math.sqrt(3.0 / 5.0) * stats.t.ppf(0.01, nu))


def test_simulated_one_day_t_quantiles_match_exact() -> None:
    nu = 4.0
    sim = simulate_t_sum_quantiles(nu, 1, COVERAGE_LEVELS, 1, "test", n_sums=2_000_000)
    exact = np.array([student_t_quantile(p, 1.0, nu) for p in COVERAGE_LEVELS])
    assert np.all(np.abs(sim.quantiles - exact) < 5 * sim.standard_errors)
    assert np.all(sim.standard_errors > 0)


def test_simulation_is_reproducible_and_keyed() -> None:
    a = simulate_t_sum_quantiles(4.0, 5, COVERAGE_LEVELS, 3, "x", n_sums=100_000)
    b = simulate_t_sum_quantiles(4.0, 5, COVERAGE_LEVELS, 3, "x", n_sums=100_000)
    c = simulate_t_sum_quantiles(4.0, 5, COVERAGE_LEVELS, 3, "y", n_sums=100_000)
    assert np.array_equal(a.quantiles, b.quantiles)
    assert not np.array_equal(a.quantiles, c.quantiles)
    first = keyed_generator(3, "x").standard_normal(4)
    assert np.array_equal(first, keyed_generator(3, "x").standard_normal(4))
