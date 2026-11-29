"""Degrees of freedom of the multivariate Student-t innovation distribution.

The innovations have location zero and covariance ``Sigma``; under the Student-t the
scale matrix is ``Sigma (nu - 2) / nu``, so the covariance is held at ``Sigma`` for every
``nu``. The degrees of freedom maximise the profile log-likelihood over ``[2.5, 200]``:
a grid search followed by bounded scalar refinement between the neighbours of the best
grid point. Log-likelihoods are in natural-log units.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy import optimize, special, stats

from marginbound.calibration.factors import FloatArray

NU_MIN: Final = 2.5
NU_MAX: Final = 200.0
GRID_STEP: Final = 0.01
GRID_CHUNK: Final = 512
"""Grid points evaluated per block, bounding memory at ``GRID_CHUNK * n_obs`` floats."""
LR_LEVEL: Final = 0.05
LR_CRITICAL: Final = float(stats.chi2.isf(2.0 * LR_LEVEL, 1))
"""Critical value of the boundary likelihood-ratio test at 5%: 0.5 chi2(0) + 0.5 chi2(1)."""


class StudentTError(ValueError):
    """Raised when the fit cannot be performed."""


@dataclass(frozen=True, slots=True)
class StudentTFit:
    """Profile-likelihood fit of the degrees of freedom.

    Attributes:
        nu: Maximising degrees of freedom.
        log_likelihood: Student-t log-likelihood at ``nu``.
        gaussian_log_likelihood: Gaussian log-likelihood with the same covariance.
        grid: Degrees-of-freedom grid of the profile.
        profile: Log-likelihood at each grid point.
        at_bound: Whether ``nu`` lies at a bound of the search interval.
        n_obs: Number of observations.
        dimension: Dimension of the innovations.
    """

    nu: float
    log_likelihood: float
    gaussian_log_likelihood: float
    grid: FloatArray
    profile: FloatArray
    at_bound: bool
    n_obs: int
    dimension: int

    @property
    def gain(self) -> float:
        """Log-likelihood gain of the Student-t over the Gaussian."""
        return self.log_likelihood - self.gaussian_log_likelihood

    @property
    def lr_statistic(self) -> float:
        """Likelihood-ratio statistic ``2 max(gain, 0)``.

        The Gaussian is the limit of the family as ``nu`` grows; a negative gain within
        the bounded search interval means the Gaussian maximises the likelihood.
        """
        return 2.0 * max(self.gain, 0.0)

    @property
    def lr_p_value(self) -> float:
        """p-value under the equal mixture of a point mass at zero and chi-square(1)."""
        if self.lr_statistic <= 0.0:
            return 1.0
        return float(0.5 * stats.chi2.sf(self.lr_statistic, 1))


def _mahalanobis(x: FloatArray, sigma: FloatArray) -> tuple[FloatArray, float]:
    chol = np.linalg.cholesky(sigma)
    z = np.linalg.solve(chol, x.T)
    q: FloatArray = np.sum(z**2, axis=0)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    return q, log_det


def gaussian_log_likelihood(x: FloatArray, sigma: FloatArray) -> float:
    """Log-likelihood of zero-mean Gaussian innovations with covariance ``sigma``."""
    n, d = x.shape
    q, log_det = _mahalanobis(x, sigma)
    return float(-0.5 * (n * d * np.log(2.0 * np.pi) + n * log_det + np.sum(q)))


def _t_log_likelihood(q: FloatArray, log_det: float, d: int, nu: FloatArray) -> FloatArray:
    """Student-t log-likelihood for each ``nu``; ``q`` and ``log_det`` refer to ``Sigma``."""
    n = q.shape[0]
    nu_col = nu[:, None]
    c = (nu - 2.0) / nu
    const = (
        special.gammaln((nu + d) / 2.0)
        - special.gammaln(nu / 2.0)
        - 0.5 * d * np.log(nu * np.pi)
        - 0.5 * (log_det + d * np.log(c))
    )
    kernel = np.empty(nu.shape[0], dtype=np.float64)
    for start in range(0, nu.shape[0], GRID_CHUNK):
        block = nu_col[start : start + GRID_CHUNK]
        kernel[start : start + GRID_CHUNK] = np.sum(np.log1p(q[None, :] / (block - 2.0)), axis=1)
    out: FloatArray = n * const - 0.5 * (nu + d) * kernel
    return out


def t_log_likelihood(x: FloatArray, sigma: FloatArray, nu: float) -> float:
    """Log-likelihood of zero-mean multivariate Student-t innovations with covariance
    ``sigma`` and ``nu > 2`` degrees of freedom."""
    if nu <= 2.0:
        raise StudentTError(f"nu must exceed 2, got {nu}")
    q, log_det = _mahalanobis(x, sigma)
    return float(_t_log_likelihood(q, log_det, x.shape[1], np.array([nu]))[0])


def fit_student_t(
    x: FloatArray,
    sigma: FloatArray,
    nu_min: float = NU_MIN,
    nu_max: float = NU_MAX,
    grid_step: float = GRID_STEP,
) -> StudentTFit:
    """Fit ``nu`` by profile likelihood with scale ``sigma (nu - 2) / nu``.

    Args:
        x: Innovations, shape (observations, dimension).
        sigma: Covariance held fixed, shape (dimension, dimension).
        nu_min: Lower bound, above 2.
        nu_max: Upper bound.
        grid_step: Grid spacing of the profile.

    Raises:
        StudentTError: If the bounds or inputs are invalid.
    """
    if not 2.0 < nu_min < nu_max:
        raise StudentTError(f"invalid bounds [{nu_min}, {nu_max}]")
    if x.ndim != 2 or sigma.shape != (x.shape[1], x.shape[1]):
        raise StudentTError(f"shapes {x.shape} and {sigma.shape} are incompatible")
    n, d = x.shape
    q, log_det = _mahalanobis(x, sigma)
    n_grid = round((nu_max - nu_min) / grid_step) + 1
    grid = np.linspace(nu_min, nu_max, n_grid)
    profile = _t_log_likelihood(q, log_det, d, grid)
    best = int(np.argmax(profile))
    lo = grid[max(best - 1, 0)]
    hi = grid[min(best + 1, n_grid - 1)]

    def negative(nu: float) -> float:
        return -float(_t_log_likelihood(q, log_det, d, np.array([nu]))[0])

    result = optimize.minimize_scalar(
        negative, bounds=(lo, hi), method="bounded", options={"xatol": 1e-8}
    )
    nu_hat = float(result.x)
    ll_hat = -float(result.fun)
    if ll_hat < float(profile[best]):
        nu_hat, ll_hat = float(grid[best]), float(profile[best])
    at_bound = bool(
        np.isclose(nu_hat, nu_min, atol=grid_step) or np.isclose(nu_hat, nu_max, atol=grid_step)
    )
    return StudentTFit(
        nu=nu_hat,
        log_likelihood=ll_hat,
        gaussian_log_likelihood=gaussian_log_likelihood(x, sigma),
        grid=grid,
        profile=profile,
        at_bound=at_bound,
        n_obs=n,
        dimension=d,
    )


def standardized_t_scale(nu: float) -> float:
    """Factor ``sqrt((nu - 2) / nu)`` that gives a Student-t variable unit variance."""
    if nu <= 2.0:
        raise StudentTError(f"nu must exceed 2, got {nu}")
    return float(np.sqrt((nu - 2.0) / nu))
