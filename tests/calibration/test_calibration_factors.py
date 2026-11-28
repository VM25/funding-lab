"""Principal components on a planted three-factor structure."""

import numpy as np
import pytest

from marginbound.calibration.factors import (
    NODE_MATURITIES_YEARS,
    FactorError,
    fit_factors,
    project,
    sample_covariance,
)

N_OBS = 50_000
FACTOR_SD_BP = np.array([6.0, 2.0, 1.0])
NOISE_SD_BP = 0.05


def planted_loadings() -> np.ndarray:
    """Orthogonal columns with standard deviations 6, 2 and 1 bp, signed by convention."""
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.standard_normal((8, 3)))
    for k, row in enumerate((5, 7, 3)):
        if q[row, k] < 0:
            q[:, k] = -q[:, k]
    loadings: np.ndarray = q * FACTOR_SD_BP * 1e-4
    return loadings


def planted_sample() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    loadings = planted_loadings()
    factors = rng.standard_normal((N_OBS, 3))
    noise = rng.standard_normal((N_OBS, 8)) * NOISE_SD_BP * 1e-4
    return factors @ loadings.T + noise, loadings, factors


def test_recovers_planted_loadings() -> None:
    changes, loadings, _ = planted_sample()
    model = fit_factors(changes)
    # Sampling error of each loading is of order 6 bp / sqrt(50,000), about 0.03 bp.
    assert np.max(np.abs(model.loadings - loadings)) < 0.2e-4
    column_error = np.linalg.norm(model.loadings - loadings, axis=0) / FACTOR_SD_BP / 1e-4
    assert np.all(column_error < 0.03)


def test_sign_convention() -> None:
    changes, _, _ = planted_sample()
    model = fit_factors(-changes)
    idx = [NODE_MATURITIES_YEARS.index(m) for m in (5.0, 10.0, 2.0)]
    assert model.loadings[idx[0], 0] > 0
    assert model.loadings[idx[1], 1] > 0
    assert model.loadings[idx[2], 2] > 0


def test_explained_and_residual_variance() -> None:
    changes, _, _ = planted_sample()
    model = fit_factors(changes)
    total = np.sum(FACTOR_SD_BP**2) + 8 * NOISE_SD_BP**2
    expected = FACTOR_SD_BP**2 / total
    assert np.allclose(model.explained_variance, expected, rtol=0.03)
    noise_var = (NOISE_SD_BP * 1e-4) ** 2
    assert np.allclose(model.residual_variance, noise_var * 5 / 8, rtol=0.15)
    s = sample_covariance(changes)
    assert np.allclose(model.node_variance, np.diag(s))


def test_projection_has_unit_covariance_and_recovers_factors() -> None:
    changes, _, factors = planted_sample()
    model = fit_factors(changes)
    projected = project(changes, model.loadings)
    assert np.allclose(np.cov(projected, rowvar=False), np.eye(3), atol=1e-10)
    corr = [abs(np.corrcoef(projected[:, k], factors[:, k])[0, 1]) for k in range(3)]
    assert min(corr) > 0.99


def test_rejects_wrong_shape() -> None:
    with pytest.raises(FactorError):
        fit_factors(np.zeros((10, 7)))
    with pytest.raises(FactorError):
        sample_covariance(np.array([[np.nan, 1.0], [1.0, 2.0]]))
