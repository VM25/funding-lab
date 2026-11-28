"""Principal components of daily zero-rate changes.

The loadings matrix ``L`` (nodes x 3) holds the first three eigenvectors of the sample
covariance of the node changes, each scaled by the square root of its eigenvalue, so
that ``dz = L f`` with unit-variance, uncorrelated factors over the estimation sample.
Rates and their changes are decimals per annum; a loading is the decimal change of a
node per unit of factor.

Sign convention: the first factor has a positive loading at the 5-year node, the second
at the 10-year node and the third at the 2-year node.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

NODE_MATURITIES_YEARS: Final = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0)
"""Maturities of the zero-rate nodes, years, in the column order of the change matrix."""

N_FACTORS: Final = 3
SIGN_NODES_YEARS: Final = (5.0, 10.0, 2.0)
"""Node at which factor ``k`` has a positive loading."""


class FactorError(ValueError):
    """Raised when the principal components cannot be computed as specified."""


@dataclass(frozen=True, slots=True)
class FactorModel:
    """Principal-component decomposition of node changes.

    Attributes:
        loadings: ``L``, shape (nodes, 3), decimal rate change per unit factor.
        eigenvalues: All eigenvalues of the sample covariance, descending, decimal^2.
        explained_variance: Share of total variance of each of the three factors.
        residual_variance: Diagonal of ``S - L L'`` by node, decimal^2.
        node_variance: Diagonal of the sample covariance ``S`` by node, decimal^2.
    """

    loadings: FloatArray
    eigenvalues: FloatArray
    explained_variance: FloatArray
    residual_variance: FloatArray
    node_variance: FloatArray

    @property
    def residual_share(self) -> FloatArray:
        """Residual variance as a share of node variance."""
        share: FloatArray = self.residual_variance / self.node_variance
        return share


def sample_covariance(x: FloatArray) -> FloatArray:
    """Sample covariance of the columns of ``x`` (rows are observations), divisor n - 1.

    Raises:
        FactorError: If ``x`` is not two-dimensional, has fewer than two rows or contains
            a non-finite value.
    """
    if x.ndim != 2 or x.shape[0] < 2:
        raise FactorError(f"need a two-dimensional array with at least two rows, got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise FactorError("non-finite value in the sample")
    cov: FloatArray = np.cov(x, rowvar=False, ddof=1)
    return np.atleast_2d(cov)


def fit_factors(
    changes: FloatArray,
    maturities: tuple[float, ...] = NODE_MATURITIES_YEARS,
    sign_nodes: tuple[float, ...] = SIGN_NODES_YEARS,
) -> FactorModel:
    """Fit the three-factor principal-component model to node changes.

    Args:
        changes: Node changes, shape (observations, nodes), decimals.
        maturities: Maturity of each column, years.
        sign_nodes: Node at which each factor's loading is made positive.

    Raises:
        FactorError: If shapes disagree, a sign node is not a column, the three leading
            eigenvalues are not strictly positive, or a sign-node loading is zero.
    """
    if changes.ndim != 2 or changes.shape[1] != len(maturities):
        raise FactorError(f"changes shape {changes.shape} does not match {len(maturities)} nodes")
    if len(sign_nodes) != N_FACTORS:
        raise FactorError(f"need {N_FACTORS} sign nodes, got {len(sign_nodes)}")
    s = sample_covariance(changes)
    eigenvalues, eigenvectors = np.linalg.eigh(s)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    leading = eigenvalues[:N_FACTORS]
    if np.any(leading <= 0.0):
        raise FactorError(f"leading eigenvalues not strictly positive: {leading}")
    loadings = eigenvectors[:, :N_FACTORS] * np.sqrt(leading)
    for k, node in enumerate(sign_nodes):
        try:
            row = maturities.index(node)
        except ValueError as exc:
            raise FactorError(f"sign node {node} is not a model node") from exc
        value = loadings[row, k]
        if value == 0.0:
            raise FactorError(f"factor {k + 1} has a zero loading at its sign node {node}")
        if value < 0.0:
            loadings[:, k] = -loadings[:, k]
    node_variance = np.diag(s).copy()
    residual = node_variance - np.sum(loadings**2, axis=1)
    return FactorModel(
        loadings=loadings,
        eigenvalues=eigenvalues,
        explained_variance=leading / np.sum(eigenvalues),
        residual_variance=residual,
        node_variance=node_variance,
    )


def project(changes: FloatArray, loadings: FloatArray) -> FloatArray:
    """Factor series by least-squares projection, ``f = (L'L)^{-1} L' dz``.

    Args:
        changes: Node changes, shape (observations, nodes), decimals.
        loadings: ``L``, shape (nodes, factors).

    Returns:
        Factor values, shape (observations, factors), dimensionless.
    """
    if changes.ndim != 2 or changes.shape[1] != loadings.shape[0]:
        raise FactorError(f"changes {changes.shape} incompatible with loadings {loadings.shape}")
    gram = loadings.T @ loadings
    factors: FloatArray = np.linalg.solve(gram, loadings.T @ changes.T).T
    return factors
