"""Truncated chi-square mixing: truncation point, scale adjustment and simulation."""

import itertools

import numpy as np
import pytest
from scipy import integrate, stats

from marginbound.calibration.backtest import keyed_generator
from marginbound.calibration.mixing import (
    TRUNCATION_QUANTILE,
    MixingError,
    conditional_inverse_moment,
    draw_truncated_chi2,
    mixing_excess_kurtosis,
    mixing_factor,
    truncated_mixing,
)

OMEGA = np.array(
    [
        [4.0e-8, 1.5e-8, 1.0e-6],
        [1.5e-8, 2.5e-8, -5.0e-7],
        [1.0e-6, -5.0e-7, 1.6e-4],
    ]
)


def direct_quadrature(nu: float, lower: float) -> float:
    """``E[nu / W | W >= lower]`` by quadrature of the chi-square density in ``w``."""
    pieces = [lower, max(lower, nu), max(lower, 10.0 * nu), np.inf]
    total = 0.0
    for a, b in itertools.pairwise(pieces):
        if b > a:
            value, _ = integrate.quad(
                lambda w: nu / w * stats.chi2.pdf(w, nu), a, b, epsabs=0.0, epsrel=1e-12, limit=500
            )
            total += value
    return total / float(stats.chi2.sf(lower, nu))


@pytest.mark.parametrize("nu", [2.5, 2.86, 3.5, 4.38, 10.0, 150.0])
@pytest.mark.parametrize("q", [1e-7, 1e-3, 0.2])
def test_scale_adjustment_matches_quadrature(nu: float, q: float) -> None:
    m = truncated_mixing(nu, q)
    assert stats.chi2.cdf(m.truncation_point, nu) == pytest.approx(q, rel=1e-9)
    assert m.scale_adjustment == pytest.approx(direct_quadrature(nu, m.truncation_point), rel=1e-9)
    assert m.scale_adjustment == pytest.approx(
        conditional_inverse_moment(nu, m.truncation_point, 1), rel=1e-10
    )
    assert m.scale_adjustment < nu / (nu - 2.0)


def test_default_quantile_and_untruncated_limit() -> None:
    """The relative deficit of ``k`` against ``nu / (nu - 2)`` is ``1 - S_{nu-2}(w_q) /
    S_nu(w_q)``, about ``F_3(w_q)`` = 4e-9 at nu = 5 and q = 1e-14."""
    m = truncated_mixing(5.0)
    assert m.truncation_quantile == TRUNCATION_QUANTILE == 1e-7
    assert truncated_mixing(5.0, 1e-14).scale_adjustment == pytest.approx(5.0 / 3.0, rel=1e-8)


def test_truncated_draws_follow_the_conditional_law() -> None:
    """With q = 0.05 the truncation is material; the draws lie above w_q, their
    distribution is ``(F(w) - q) / (1 - q)`` and the mean of ``nu / W`` is ``k``."""
    nu, q, n = 3.0, 0.05, 2_000_000
    m = truncated_mixing(nu, q)
    w = draw_truncated_chi2(keyed_generator(7, "test.mixing.chi2"), nu, m.truncation_point, (n,))
    assert float(w.min()) >= m.truncation_point
    v = nu / w
    se = float(v.std(ddof=1)) / np.sqrt(n)
    assert abs(float(v.mean()) - m.scale_adjustment) < 5.0 * se
    probe = np.quantile(w, [0.01, 0.1, 0.5, 0.9, 0.99])
    conditional = (stats.chi2.cdf(probe, nu) - q) / (1.0 - q)
    assert conditional == pytest.approx([0.01, 0.1, 0.5, 0.9, 0.99], abs=5e-4)


@pytest.mark.parametrize(("nu", "q"), [(3.0, 0.05), (5.0, 1e-7)])
def test_simulated_covariance_is_omega(nu: float, q: float) -> None:
    """``x = C g sqrt(nu / (W k))`` with ``C C' = Omega`` has covariance ``Omega``; each
    entry of the sample second-moment matrix lies within five standard errors."""
    n = 2_000_000
    m = truncated_mixing(nu, q)
    g = keyed_generator(11, "test.mixing.normal").standard_normal((n, 3))
    factor = mixing_factor(keyed_generator(11, "test.mixing.chi2"), m, (n,))
    x = (g @ np.linalg.cholesky(OMEGA).T) * factor[:, None]
    for i in range(3):
        for j in range(3):
            prod = x[:, i] * x[:, j]
            se = float(prod.std(ddof=1)) / np.sqrt(n)
            assert abs(float(prod.mean()) - OMEGA[i, j]) < 5.0 * se, (i, j)


@pytest.mark.parametrize(("nu", "q"), [(4.5, 1e-7), (8.0, 1e-3), (40.0, 0.1)])
def test_second_inverse_moment_closed_form(nu: float, q: float) -> None:
    """For ``nu > 4``, ``E[(nu / W)^2 | W >= w] = nu^2 / ((nu - 2)(nu - 4)) S_{nu-4}(w) /
    S_nu(w)``."""
    w = truncated_mixing(nu, q).truncation_point
    expected = nu**2 / ((nu - 2.0) * (nu - 4.0)) * stats.chi2.sf(w, nu - 4.0) / (1.0 - q)
    assert conditional_inverse_moment(nu, w, 2) == pytest.approx(expected, rel=1e-9)


def test_excess_kurtosis() -> None:
    """For ``nu > 4`` and small truncation the kurtosis is close to ``6 / (nu - 4)``; it
    is finite for ``nu <= 4`` and decreases as ``1 / h``."""
    assert mixing_excess_kurtosis(truncated_mixing(8.0, 1e-12)) == pytest.approx(1.5, rel=1e-4)
    low = truncated_mixing(3.0)
    one = mixing_excess_kurtosis(low)
    assert np.isfinite(one) and one > 10.0
    assert mixing_excess_kurtosis(low, 5) == pytest.approx(one / 5)
    with pytest.raises(MixingError):
        mixing_excess_kurtosis(low, 0)


@pytest.mark.parametrize(("nu", "q"), [(2.0, 1e-7), (np.inf, 1e-7), (5.0, 0.0), (5.0, 1.0)])
def test_invalid_parameters(nu: float, q: float) -> None:
    with pytest.raises(MixingError):
        truncated_mixing(nu, q)


def test_invalid_moment_arguments() -> None:
    with pytest.raises(MixingError):
        conditional_inverse_moment(5.0, 0.0, 1)
    with pytest.raises(MixingError):
        conditional_inverse_moment(5.0, 1.0, -1)
