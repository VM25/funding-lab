"""Market paths for liquidity sizing.

Dynamics per business day ``t`` (one draw per business day, whatever the calendar gap):

- rate factors and equity: ``x_t = (f1, f2, f3, e)`` with mean zero and covariance
  ``Sigma`` of the covariance regime; Gaussian ``x = C G`` with ``C C' = Sigma``, or
  multivariate Student-t ``x = A G / sqrt(W / nu)`` with ``A A' = Sigma (nu - 2) / nu`` and
  ``W`` chi-square with ``nu`` degrees of freedom, so the covariance is ``Sigma``;
- node changes: ``dz_t = L f_t + eta_t``, with ``L`` the loadings and ``eta`` an
  independent normal residual per node with the regime's residual variance;
- equity: ``ln(S_t / S_{t-1}) = e_t``. The overnight carry is omitted, consistently with
  a first-order model that carries no interest.

Random numbers come from a counter-based Philox stream keyed by the root seed and the
source label. Path ``n`` occupies its own block of the counter space, starting at
``n * words_per_path``, so path ``n`` is identical for any path count, starting path or
chunking. Within a block, day ``t`` uses words ``13 (t - 1)`` to ``13 t - 1``: four normals
for ``G``, eight normals for the residuals and one uniform for ``W``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import special

from marginbound.calibration.backtest import stream_key
from marginbound.calibration.parameters import (
    REGIME_NAMES,
    DistributionName,
    ParameterFile,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

MARKET_SOURCE: Final = "sizing.market"
DEFAULT_ROOT_SEED: Final = 20251231
"""Root seed of the sizing runs: the as-of date."""
WORDS_PER_DAY: Final = 13
"""Raw 64-bit words per path and day: 4 factor normals, 8 residual normals, 1 uniform."""
WORDS_PER_COUNTER: Final = 4
"""Philox produces four 64-bit words per counter increment."""
DEFAULT_NODES: Final = (2.0, 5.0, 10.0)
"""Nodes kept by default: those of the Treasury lines and of the swaps."""
_N_FACTORS: Final = 3
_UNIFORM_SCALE: Final = 2.0**-53


class PathError(ValueError):
    """Raised when paths cannot be generated from the inputs."""


@dataclass(frozen=True, slots=True)
class MarketPaths:
    """Cumulative market moves from the as-of close.

    Attributes:
        path_ids: Identifier of each path, shape (paths,).
        equity_ratio: ``S_t / S0``, shape (paths, days + 1); column 0 is one.
        node_change: Cumulative zero-rate change in decimals, shape (paths, days + 1,
            nodes); column 0 is zero.
        node_years: Maturities of the node columns.
    """

    path_ids: IntArray
    equity_ratio: FloatArray
    node_change: FloatArray
    node_years: tuple[float, ...]

    @property
    def n_paths(self) -> int:
        """Number of paths."""
        return int(self.equity_ratio.shape[0])

    @property
    def n_days(self) -> int:
        """Number of simulated days."""
        return int(self.equity_ratio.shape[1]) - 1


@dataclass(frozen=True, slots=True)
class PathModel:
    """Parameters of the daily dynamics for one covariance regime."""

    regime: str
    distribution: DistributionName
    nu: float
    factor_matrix: FloatArray
    """``C`` (Gaussian) or ``A`` (Student-t), 4 x 4 lower triangular."""
    loadings: FloatArray
    """Loadings of the kept nodes, shape (nodes, 3)."""
    residual_sd: FloatArray
    """Residual standard deviation of the kept nodes, decimals."""
    node_years: tuple[float, ...]
    all_node_years: tuple[float, ...]


def path_model(
    parameters: ParameterFile,
    regime: str,
    distribution: DistributionName | None = None,
    nodes: tuple[float, ...] = DEFAULT_NODES,
) -> PathModel:
    """Daily dynamics of a covariance regime.

    Args:
        parameters: Parameter file.
        regime: One of ``full``, ``equity_stressed``, ``rate_stressed``, ``calm``.
        distribution: Innovation law; the selected one when ``None``.
        nodes: Node maturities to keep.

    Raises:
        PathError: If the regime or a node is unknown, or the covariance is not positive
            definite.
    """
    regimes = parameters.regimes.by_name()
    if regime not in regimes:
        raise PathError(f"unknown covariance regime {regime!r}; expected one of {REGIME_NAMES}")
    all_nodes = tuple(parameters.node_maturities_years)
    missing = [node for node in nodes if node not in all_nodes]
    if missing:
        raise PathError(f"nodes {missing} are not in the parameter file")
    law: DistributionName = (
        parameters.distribution.selected if distribution is None else distribution
    )
    nu = parameters.distribution.nu
    sigma = np.array(regimes[regime].sigma, dtype=np.float64)
    scale = sigma * ((nu - 2.0) / nu) if law == "student_t" else sigma
    try:
        factor_matrix = np.linalg.cholesky(scale)
    except np.linalg.LinAlgError as exc:
        raise PathError(f"covariance of regime {regime} is not positive definite") from exc
    columns = [all_nodes.index(node) for node in nodes]
    loadings = np.array(parameters.loadings, dtype=np.float64)[columns, :]
    residual = np.array(regimes[regime].node_residual_variance, dtype=np.float64)[columns]
    return PathModel(
        regime=regime,
        distribution=law,
        nu=nu,
        factor_matrix=factor_matrix,
        loadings=loadings,
        residual_sd=np.sqrt(residual),
        node_years=nodes,
        all_node_years=all_nodes,
    )


def words_per_path(n_days: int) -> int:
    """Raw words reserved per path, a multiple of the Philox output block."""
    words = WORDS_PER_DAY * n_days
    return -(-words // WORDS_PER_COUNTER) * WORDS_PER_COUNTER


def raw_words(root_seed: int, path_start: int, n_paths: int, n_days: int) -> npt.NDArray[np.uint64]:
    """Raw words of paths ``path_start .. path_start + n_paths - 1``, shape (paths, words)."""
    if path_start < 0 or n_paths < 1 or n_days < 1:
        raise PathError("path start must be non-negative and counts positive")
    per_path = words_per_path(n_days)
    generator = np.random.Philox(key=stream_key(root_seed, MARKET_SOURCE))
    generator.advance(path_start * per_path // WORDS_PER_COUNTER)
    words = generator.random_raw(n_paths * per_path)
    return np.asarray(words, dtype=np.uint64).reshape(n_paths, per_path)


def _uniform(words: npt.NDArray[np.uint64]) -> FloatArray:
    """Uniform on the open interval (0, 1) from the top 53 bits of each word."""
    top = (words >> np.uint64(11)).astype(np.float64)
    return (top + 0.5) * _UNIFORM_SCALE


def simulate_paths(
    model: PathModel,
    *,
    root_seed: int,
    path_start: int,
    n_paths: int,
    n_days: int,
) -> MarketPaths:
    """Cumulative market moves of a block of paths.

    Raises:
        PathError: If the counts are not positive.
    """
    words = raw_words(root_seed, path_start, n_paths, n_days)
    block = words[:, : WORDS_PER_DAY * n_days].reshape(n_paths, n_days, WORDS_PER_DAY)
    uniforms = _uniform(block)
    normals = special.ndtri(uniforms[:, :, :12])
    gaussian = normals[:, :, :4]
    residual_normals = normals[:, :, 4:12]
    innovations = np.einsum("ij,ptj->pti", model.factor_matrix, gaussian)
    if model.distribution == "student_t":
        chi2 = 2.0 * special.gammaincinv(model.nu / 2.0, uniforms[:, :, 12])
        innovations = innovations / np.sqrt(chi2 / model.nu)[:, :, None]
    factors = innovations[:, :, :_N_FACTORS]
    equity_log = innovations[:, :, _N_FACTORS]
    kept = [model.all_node_years.index(node) for node in model.node_years]
    eta = residual_normals[:, :, kept] * model.residual_sd[None, None, :]
    dz = np.einsum("jf,ptf->ptj", model.loadings, factors) + eta

    equity_ratio = np.ones((n_paths, n_days + 1))
    equity_ratio[:, 1:] = np.exp(np.cumsum(equity_log, axis=1))
    node_change = np.zeros((n_paths, n_days + 1, len(model.node_years)))
    node_change[:, 1:, :] = np.cumsum(dz, axis=1)
    return MarketPaths(
        path_ids=np.arange(path_start, path_start + n_paths, dtype=np.int64),
        equity_ratio=equity_ratio,
        node_change=node_change,
        node_years=model.node_years,
    )


def path_blocks(
    model: PathModel, *, root_seed: int, n_paths: int, n_days: int, chunk: int
) -> Iterator[MarketPaths]:
    """Paths ``0 .. n_paths - 1`` in consecutive blocks of at most ``chunk`` paths."""
    if chunk < 1:
        raise PathError("chunk must be positive")
    for start in range(0, n_paths, chunk):
        yield simulate_paths(
            model,
            root_seed=root_seed,
            path_start=start,
            n_paths=min(chunk, n_paths - start),
            n_days=n_days,
        )


def deterministic_paths(
    equity_ratio: FloatArray,
    node_change: FloatArray,
    node_years: tuple[float, ...] = DEFAULT_NODES,
) -> MarketPaths:
    """Paths from given cumulative moves, for scenarios and tests.

    Args:
        equity_ratio: ``S_t / S0`` for days 0..n, shape (paths, days + 1).
        node_change: Cumulative node changes, shape (paths, days + 1, nodes).
        node_years: Maturities of the node columns.

    Raises:
        PathError: If shapes disagree or day 0 is not the as-of state.
    """
    if equity_ratio.ndim != 2 or node_change.shape != (*equity_ratio.shape, len(node_years)):
        raise PathError("equity ratios and node changes must share paths and days")
    if not (np.all(equity_ratio[:, 0] == 1.0) and np.all(node_change[:, 0, :] == 0.0)):
        raise PathError("day 0 must be the as-of state")
    return MarketPaths(
        path_ids=np.arange(equity_ratio.shape[0], dtype=np.int64),
        equity_ratio=np.asarray(equity_ratio, dtype=np.float64),
        node_change=np.asarray(node_change, dtype=np.float64),
        node_years=node_years,
    )


def flat_paths(
    n_days: int, n_paths: int = 1, node_years: tuple[float, ...] = DEFAULT_NODES
) -> MarketPaths:
    """Paths with no market move."""
    return deterministic_paths(
        np.ones((n_paths, n_days + 1)), np.zeros((n_paths, n_days + 1, len(node_years))), node_years
    )
