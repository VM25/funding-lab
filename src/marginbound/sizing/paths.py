"""Market paths for liquidity sizing.

Dynamics per business day ``t`` (one draw per business day, whatever the calendar gap).
The nine-dimensional innovation ``x_t = (dz_t, e_t)`` holds the eight zero-rate node
changes (decimals) and the equity log-return innovation, with mean zero and the
covariance ``Omega`` of the covariance regime:

- Gaussian: ``x = C G`` with ``C C' = Omega`` and ``G`` standard normal;
- multivariate Student-t: ``x = A G / sqrt(W / nu)`` with ``A A' = Omega / k``, ``W``
  chi-square with ``nu`` degrees of freedom shared by all nine components and truncated
  below at ``w_q``, and ``k`` the scale adjustment of the truncated mixing variable, so the
  covariance of ``x`` is exactly ``Omega``. ``W`` is drawn by inverse transform,
  ``W = F^{-1}(q + (1 - q) U)`` with ``F`` the chi-square distribution function, ``q`` the
  truncation quantile and ``U`` uniform.

``Omega`` is that of the regime; ``nu``, ``q``, ``w_q`` and ``k`` are the tail parameter of
the parameter file, one value for every regime. The innovation law is the parameter
file's selected law unless the Gaussian or the Student-t is requested explicitly, as for a
tail-law sensitivity.

Node changes cumulate directly: ``z_t - z_0 = sum_{s <= t} dz_s``. Equity:
``ln(S_t / S_{t-1}) = e_t``; the overnight carry is omitted, consistently with a
first-order model that carries no interest.

Random numbers come from a counter-based Philox stream keyed by the root seed and the
source label. Path ``n`` occupies its own block of the counter space, starting at
``n * words_per_path``, so path ``n`` is identical for any path count, starting path or
chunking. Within a block, day ``t`` uses words ``10 (t - 1)`` to ``10 t - 1``: nine normals
for ``G`` and one uniform for ``W``; under the Gaussian the uniform is not used, so the two
laws share their normals path by path.

Tail attribution: a simulated day lies beyond the window range when its equity log-return
innovation, or its change at the 5-year node, is outside the range of one-day values over
the regime's calibration window (above the largest or below the smallest). Each path
records the first such day for equity, for the 5-year node and for either; the first day
is 0 when there is none. Equity is compared only when the parameter file states an equity
range.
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
    INNOVATION_COMPONENTS,
    NODE_COMPONENTS,
    REFERENCE_NODE_COMPONENT,
    REGIME_NAMES,
    DistributionName,
    ParameterFile,
    WindowRange,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

MARKET_SOURCE: Final = "sizing.market"
DEFAULT_ROOT_SEED: Final = 20251231
"""Root seed of the sizing runs: the as-of date."""
N_COMPONENTS: Final = len(INNOVATION_COMPONENTS)
N_NODES: Final = len(NODE_COMPONENTS)
EQUITY_COLUMN: Final = N_NODES
"""Column of the equity log-return innovation in the innovation vector."""
REFERENCE_NODE_COLUMN: Final = NODE_COMPONENTS.index(REFERENCE_NODE_COMPONENT)
"""Column of the 5-year node change compared with the window range."""
WORDS_PER_DAY: Final = N_COMPONENTS + 1
"""Raw 64-bit words per path and day: nine normals and one uniform."""
WORDS_PER_COUNTER: Final = 4
"""Philox produces four 64-bit words per counter increment."""
DEFAULT_NODES: Final = (2.0, 5.0, 10.0)
"""Nodes kept by default: those of the Treasury lines and of the swaps."""
DISTRIBUTIONS: Final[tuple[DistributionName, ...]] = ("gaussian", "student_t")
_UNIFORM_SCALE: Final = 2.0**-53


class PathError(ValueError):
    """Raised when paths cannot be generated from the inputs."""


@dataclass(frozen=True, slots=True)
class WindowBounds:
    """One-day range over a regime's calibration window.

    Node bounds are decimal changes at the 5-year node; equity bounds are log returns, or
    ``None`` when the parameter file states no equity range, in which case equity is not
    compared.
    """

    node_smallest: float
    node_largest: float
    equity_smallest: float | None
    equity_largest: float | None

    @property
    def equity_compared(self) -> bool:
        """Whether equity innovations are compared with a stated range."""
        return self.equity_smallest is not None and self.equity_largest is not None


def window_bounds(window_range: WindowRange) -> WindowBounds:
    """Bounds of a regime's window range from the parameter file."""
    return WindowBounds(
        node_smallest=window_range.node_smallest,
        node_largest=window_range.node_largest,
        equity_smallest=window_range.equity_smallest,
        equity_largest=window_range.equity_largest,
    )


@dataclass(frozen=True, slots=True)
class MarketPaths:
    """Cumulative market moves from the as-of close.

    Attributes:
        path_ids: Identifier of each path, shape (paths,).
        equity_ratio: ``S_t / S0``, shape (paths, days + 1); column 0 is one.
        node_change: Cumulative zero-rate change in decimals, shape (paths, days + 1,
            nodes); column 0 is zero.
        node_years: Maturities of the node columns.
        first_beyond_day: First day whose equity innovation or 5-year change lies outside
            the window range, 0 when none, shape (paths,).
        first_equity_beyond_day: First day whose equity innovation lies outside the range.
        first_node_beyond_day: First day whose 5-year change lies outside the range.
    """

    path_ids: IntArray
    equity_ratio: FloatArray
    node_change: FloatArray
    node_years: tuple[float, ...]
    first_beyond_day: IntArray
    first_equity_beyond_day: IntArray
    first_node_beyond_day: IntArray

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
    """Parameters of the daily dynamics for one covariance regime.

    Attributes:
        regime: Covariance regime name.
        distribution: Innovation law.
        nu: Degrees of freedom of the Student-t, the same for every regime.
        truncation_quantile: Lower truncation quantile ``q`` of the mixing variable.
        truncation_point: ``w_q``, the ``q`` quantile of chi-square(``nu``).
        scale_adjustment: ``k`` with ``A A' = Omega / k``.
        matrix: ``C`` (Gaussian) or ``A`` (Student-t), 9 x 9 lower triangular.
        node_years: Node maturities kept in the paths.
        all_node_years: Maturities of the eight nodes of the innovation vector.
        window: One-day range over the regime's calibration window.
    """

    regime: str
    distribution: DistributionName
    nu: float
    truncation_quantile: float
    truncation_point: float
    scale_adjustment: float
    matrix: FloatArray
    node_years: tuple[float, ...]
    all_node_years: tuple[float, ...]
    window: WindowBounds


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
        distribution: ``gaussian`` or ``student_t``; the parameter file's selected law when
            ``None``.
        nodes: Node maturities to keep.

    Raises:
        PathError: If the regime, the law or a node is unknown, or the covariance is not
            positive definite.
    """
    regimes = parameters.regimes.by_name()
    if regime not in regimes:
        raise PathError(f"unknown covariance regime {regime!r}; expected one of {REGIME_NAMES}")
    law: DistributionName = (
        parameters.distribution.selected if distribution is None else distribution
    )
    if law not in DISTRIBUTIONS:
        raise PathError(f"unknown innovation law {law!r}; expected one of {DISTRIBUTIONS}")
    all_nodes = tuple(parameters.node_maturities_years)
    missing = [node for node in nodes if node not in all_nodes]
    if missing:
        raise PathError(f"nodes {missing} are not in the parameter file")
    spec = regimes[regime]
    tail = parameters.distribution.tail
    omega = np.array(spec.omega, dtype=np.float64)
    k = tail.mixing.scale_adjustment
    scale = omega / k if law == "student_t" else omega
    try:
        matrix = np.linalg.cholesky(scale)
    except np.linalg.LinAlgError as exc:
        raise PathError(f"covariance of regime {regime} is not positive definite") from exc
    return PathModel(
        regime=regime,
        distribution=law,
        nu=tail.nu,
        truncation_quantile=tail.mixing.truncation_quantile,
        truncation_point=tail.mixing.truncation_point,
        scale_adjustment=k,
        matrix=matrix,
        node_years=nodes,
        all_node_years=all_nodes,
        window=window_bounds(spec.window_range),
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


def truncated_chi2_inverse(
    uniform: FloatArray, nu: float, truncation_quantile: float, truncation_point: float
) -> FloatArray:
    """Chi-square(``nu``) conditioned on ``W >= w_q``, by inverse transform.

    ``W = F^{-1}(q + (1 - q) U)``; the result is floored at ``w_q`` against rounding.
    """
    probability = truncation_quantile + (1.0 - truncation_quantile) * uniform
    w: FloatArray = np.maximum(2.0 * special.gammaincinv(nu / 2.0, probability), truncation_point)
    return w


def _first_day(mask: BoolArray) -> IntArray:
    """First day (1-based) on which ``mask`` holds, 0 when it never does; mask (paths, days)."""
    day: IntArray = np.where(np.any(mask, axis=1), np.argmax(mask, axis=1) + 1, 0).astype(np.int64)
    return day


def beyond_window(innovations: FloatArray, window: WindowBounds) -> tuple[BoolArray, BoolArray]:
    """Days whose equity innovation, or 5-year node change, lies outside the window range.

    Args:
        innovations: Daily innovations, shape (paths, days, 9).
        window: Window range of the regime.

    Returns:
        Equity flags and 5-year node flags, each of shape (paths, days).
    """
    node = innovations[:, :, REFERENCE_NODE_COLUMN]
    node_out = (node > window.node_largest) | (node < window.node_smallest)
    if window.equity_smallest is None or window.equity_largest is None:
        return np.zeros(node.shape, dtype=np.bool_), node_out
    equity = innovations[:, :, EQUITY_COLUMN]
    equity_out = (equity > window.equity_largest) | (equity < window.equity_smallest)
    return equity_out, node_out


def first_beyond_days(
    innovations: FloatArray, window: WindowBounds
) -> tuple[IntArray, IntArray, IntArray]:
    """First day beyond the window range: either component, equity, 5-year node."""
    equity_out, node_out = beyond_window(innovations, window)
    return _first_day(equity_out | node_out), _first_day(equity_out), _first_day(node_out)


def innovations(
    model: PathModel, *, root_seed: int, path_start: int, n_paths: int, n_days: int
) -> FloatArray:
    """Daily innovations of a block of paths, shape (paths, days, 9).

    Raises:
        PathError: If the counts are not positive.
    """
    words = raw_words(root_seed, path_start, n_paths, n_days)
    block = words[:, : WORDS_PER_DAY * n_days].reshape(n_paths, n_days, WORDS_PER_DAY)
    uniforms = _uniform(block)
    gaussian = special.ndtri(uniforms[:, :, :N_COMPONENTS])
    x: FloatArray = np.einsum("ij,ptj->pti", model.matrix, gaussian)
    if model.distribution == "student_t":
        w = truncated_chi2_inverse(
            uniforms[:, :, N_COMPONENTS],
            model.nu,
            model.truncation_quantile,
            model.truncation_point,
        )
        x = x / np.sqrt(w / model.nu)[:, :, None]
    return x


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
    x = innovations(
        model, root_seed=root_seed, path_start=path_start, n_paths=n_paths, n_days=n_days
    )
    first_any, first_equity, first_node = first_beyond_days(x, model.window)
    kept = [model.all_node_years.index(node) for node in model.node_years]
    equity_ratio = np.ones((n_paths, n_days + 1))
    equity_ratio[:, 1:] = np.exp(np.cumsum(x[:, :, EQUITY_COLUMN], axis=1))
    node_change = np.zeros((n_paths, n_days + 1, len(model.node_years)))
    node_change[:, 1:, :] = np.cumsum(x[:, :, kept], axis=1)
    return MarketPaths(
        path_ids=np.arange(path_start, path_start + n_paths, dtype=np.int64),
        equity_ratio=equity_ratio,
        node_change=node_change,
        node_years=model.node_years,
        first_beyond_day=first_any,
        first_equity_beyond_day=first_equity,
        first_node_beyond_day=first_node,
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

    No day is marked beyond a window range.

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
    n = equity_ratio.shape[0]
    none = np.zeros(n, dtype=np.int64)
    return MarketPaths(
        path_ids=np.arange(n, dtype=np.int64),
        equity_ratio=np.asarray(equity_ratio, dtype=np.float64),
        node_change=np.asarray(node_change, dtype=np.float64),
        node_years=node_years,
        first_beyond_day=none,
        first_equity_beyond_day=none.copy(),
        first_node_beyond_day=none.copy(),
    )


def flat_paths(
    n_days: int, n_paths: int = 1, node_years: tuple[float, ...] = DEFAULT_NODES
) -> MarketPaths:
    """Paths with no market move."""
    return deterministic_paths(
        np.ones((n_paths, n_days + 1)), np.zeros((n_paths, n_days + 1, len(node_years))), node_years
    )
