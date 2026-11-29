"""Profile-likelihood fit of the Student-t degrees of freedom."""

import numpy as np
import pytest
from scipy import stats

from marginbound.calibration.factors import sample_covariance
from marginbound.calibration.student_t import (
    LR_CRITICAL,
    StudentTError,
    fit_student_t,
    gaussian_log_likelihood,
    profile_interval,
    t_log_likelihood,
)

SIGMA = np.array(
    [
        [1.0, 0.3, 0.0, 0.002],
        [0.3, 1.0, 0.1, -0.001],
        [0.0, 0.1, 1.0, 0.0005],
        [0.002, -0.001, 0.0005, 0.0002],
    ]
)
N_OBS = 20_000
NU_TOLERANCE = 0.5
"""About five standard deviations of the estimate at n = 20,000 and nu = 5 (0.09 over 30 seeds)."""


def simulate_t(nu: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(SIGMA * (nu - 2.0) / nu)
    g = rng.standard_normal((n, 4)) @ chol.T
    w = rng.chisquare(nu, n)
    sample: np.ndarray = g * np.sqrt(nu / w)[:, None]
    return sample


def test_recovers_nu_near_five() -> None:
    x = simulate_t(5.0, N_OBS, 2024)
    fit = fit_student_t(x, sample_covariance(x))
    assert abs(fit.nu - 5.0) < NU_TOLERANCE
    assert not fit.at_bound
    assert fit.lr_statistic > LR_CRITICAL
    assert fit.log_likelihood >= float(np.max(fit.profile)) - 1e-9


def test_gaussian_data_gives_small_statistic() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal((N_OBS, 4)) @ np.linalg.cholesky(SIGMA).T
    fit = fit_student_t(x, sample_covariance(x))
    assert fit.nu > 15.0
    assert fit.lr_statistic < 10.0


def test_log_likelihoods_match_scipy() -> None:
    x = simulate_t(6.0, 50, 1)
    nu = 6.0
    expected_t = stats.multivariate_t(loc=np.zeros(4), shape=SIGMA * (nu - 2) / nu, df=nu)
    assert t_log_likelihood(x, SIGMA, nu) == pytest.approx(float(np.sum(expected_t.logpdf(x))))
    expected_g = stats.multivariate_normal(mean=np.zeros(4), cov=SIGMA)
    assert gaussian_log_likelihood(x, SIGMA) == pytest.approx(float(np.sum(expected_g.logpdf(x))))


def test_boundary_mixture_p_value() -> None:
    x = simulate_t(5.0, 2_000, 9)
    fit = fit_student_t(x, sample_covariance(x))
    assert fit.lr_p_value == pytest.approx(0.5 * stats.chi2.sf(fit.lr_statistic, 1))
    assert pytest.approx(2.7055, abs=1e-4) == LR_CRITICAL


def test_invalid_bounds() -> None:
    x = simulate_t(5.0, 100, 3)
    with pytest.raises(StudentTError):
        fit_student_t(x, SIGMA, nu_min=2.0)


def test_profile_interval_ends_lie_at_the_threshold() -> None:
    """Each end of the 95% interval lies 1.92 below the maximum log-likelihood."""
    x = simulate_t(5.0, 5_000, 11)
    sigma = sample_covariance(x)
    fit = fit_student_t(x, sigma)
    interval = profile_interval(x, sigma, fit)
    assert interval.threshold == pytest.approx(0.5 * stats.chi2.ppf(0.95, 1))
    assert interval.lower < fit.nu < interval.upper
    assert not interval.lower_at_bound and not interval.upper_at_bound
    for end in (interval.lower, interval.upper):
        drop = fit.log_likelihood - t_log_likelihood(x, sigma, end)
        assert drop == pytest.approx(interval.threshold, abs=1e-6)
    wider = profile_interval(x, sigma, fit, confidence=0.99)
    assert wider.lower < interval.lower and wider.upper > interval.upper


def test_profile_interval_open_at_the_upper_bound() -> None:
    """Gaussian data: the profile is flat for large nu, so the upper end is the bound."""
    rng = np.random.default_rng(8)
    x = rng.standard_normal((500, 4)) @ np.linalg.cholesky(SIGMA).T
    sigma = sample_covariance(x)
    fit = fit_student_t(x, sigma)
    interval = profile_interval(x, sigma, fit)
    assert interval.upper_at_bound and interval.upper == 200.0
    with pytest.raises(StudentTError):
        profile_interval(x[:10], sigma, fit)
    with pytest.raises(StudentTError):
        profile_interval(x, sigma, fit, confidence=1.0)
