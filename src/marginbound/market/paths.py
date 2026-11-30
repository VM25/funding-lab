"""Market factor paths under the calibrated real-world model.

State: the Treasury zero rates at the eight curve nodes and the equity total-return index.
On business day ``t`` the innovation ``x_t = (dz_t, e_t)`` holds the eight node changes
(decimals) and the equity log-return innovation, independent across days, with mean zero
and covariance ``Omega`` of the covariance regime:

* Gaussian: ``x = C g`` with ``C C' = Omega`` and ``g`` standard normal;
* multivariate Student-t: ``x = A g / sqrt(W / nu)`` with ``A A' = Omega / k`` and ``W``
  chi-square with ``nu`` degrees of freedom, shared by the nine components and truncated
  below at its ``q`` quantile ``w_q``; ``k = E[nu / W]`` under the truncation, so the
  covariance of ``x`` is exactly ``Omega``. ``W = F^{-1}(q + (1 - q) U)`` by inverse
  transform, floored at ``w_q``.

``C`` and ``A`` are lower Cholesky factors taken with the equity component first, so the
equity innovation is ``e = L_00 g_0`` (Gaussian) or ``L_00 g_0 / sqrt(W / nu)``: it depends
on one normal and the mixing variable only. The law of ``x`` is that of any square root of
``Omega``. ``nu``, ``q``, ``w_q`` and ``k`` are the tail parameter of the parameter file,
one value for every regime; the law is the file's selected law unless the Gaussian or the
Student-t is requested, as for the tail-law sensitivity.

Dynamics on the business-day grid, ``g_t`` calendar days from day ``t - 1`` to day ``t``:

* ``z_t = z_{t-1} + dz_t`` at every node; no drift, no floor;
* ``ln S_t = ln S_{t-1} + (r_cc(t - 1) + mu) g_t / 365 + e_t``, with ``r_cc(t - 1)`` the
  continuously compounded equivalent of the overnight rate in force on day ``t - 1`` (base
  rate plus the funding-spread add-on in force that day) and ``mu`` the equity risk
  premium, zero in the reference and 5% a year as a declared sensitivity.

A gap across a weekend or holiday is one draw. The paths cover the whole grid: the horizon
and the close-out extension.

Random numbers come from ``market.streams``: per path and day, the equity source gives the
normal ``g_0`` and the mixing uniform, the rate source the eight node normals. Under the
Gaussian the mixing uniform is not used, so the two laws share their normals path by path.
Every operation that combines draws is elementwise and in a fixed order, so the equity
component of a full path and of the equity-only generation with the same identifier are
bit-identical, and no value depends on the block, chunk or worker that computed it.

Day indexing: every day-indexed array has the grid day as its column, column 0 being the
as-of close; quantities that start on day 1 hold zero in column 0.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import special, stats

from marginbound.calibration.parameters import (
    EQUITY_COMPONENT,
    INNOVATION_COMPONENTS,
    NODE_COMPONENTS,
    REFERENCE_NODE_COMPONENT,
    REGIME_NAMES,
    DistributionName,
    ParameterFile,
)
from marginbound.config.schema import FundConfig
from marginbound.config.timegrid import TimeGrid
from marginbound.market.calendar import simulation_grid
from marginbound.market.daycount import CALENDAR_YEAR_DAYS
from marginbound.market.state import INITIAL_EQUITY_INDEX, MarketState, continuous_overnight_rate
from marginbound.market.streams import (
    ROOT_SEED,
    STREAM_DAYS,
    PathBlock,
    Purpose,
    Source,
    market_uniforms,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

LAWS: Final[tuple[DistributionName, ...]] = ("student_t", "gaussian")
"""Innovation laws: the adopted Student-t and the Gaussian sensitivity."""
EQUITY_PREMIUM_SENSITIVITY: Final = 0.05
"""Declared equity risk premium sensitivity, continuously compounded decimal per year."""
N_NODES: Final = len(NODE_COMPONENTS)
N_COMPONENTS: Final = len(INNOVATION_COMPONENTS)
EQUITY_COLUMN: Final = INNOVATION_COMPONENTS.index(EQUITY_COMPONENT)
"""Column of the equity innovation in the innovation vector (nodes first, then equity)."""
REFERENCE_NODE_COLUMN: Final = NODE_COMPONENTS.index(REFERENCE_NODE_COMPONENT)
"""Column of the 5-year node change, compared with the window range."""
DRAW_ORDER: Final = (EQUITY_COLUMN, *range(N_NODES))
"""Innovation components in the order of the Cholesky factor: equity, then the nodes."""
COVARIANCE_LEVEL: Final = 0.999
"""Level of the Wishart bound on a simulated sample covariance."""
MIXING_KS_LEVEL: Final = 0.01
"""Significance level of the Kolmogorov-Smirnov test of the mixing variable."""


class PathError(ValueError):
    """Raised when paths cannot be generated from the inputs."""


@dataclass(frozen=True, slots=True)
class WindowBounds:
    """One-day ranges over a regime's calibration window, for tail attribution.

    Attributes:
        node_smallest: Smallest one-day change at the 5-year node, decimal.
        node_largest: Largest one-day change at the 5-year node, decimal.
        equity_smallest: Smallest one-day equity log return; None when not stated.
        equity_largest: Largest one-day equity log return; None when not stated.
    """

    node_smallest: float
    node_largest: float
    equity_smallest: float | None
    equity_largest: float | None


@dataclass(frozen=True, slots=True)
class MarketModel:
    """Daily dynamics of one covariance regime on a business-day grid.

    Attributes:
        regime: Covariance regime.
        law: Innovation law.
        nu: Degrees of freedom of the Student-t.
        truncation_quantile: ``q``, lower truncation quantile of the mixing variable.
        truncation_point: ``w_q``, the ``q`` quantile of chi-square(``nu``).
        scale_adjustment: ``k = E[nu / W]`` under the truncation.
        covariance: ``Omega``, 9 x 9, in the order of ``INNOVATION_COMPONENTS``.
        factor: Lower Cholesky factor in ``DRAW_ORDER`` (equity first): ``C`` with
            ``C C' = Omega`` permuted, or ``A`` with ``A A' = Omega / k`` permuted.
        grid: Business-day grid; day 0 the as-of date.
        initial: Market state at the as-of close (day 0).
        equity_premium: Equity risk premium, continuously compounded decimal per year.
        overnight_addon: Funding-spread add-on in force on each grid day, a level relative
            to the base overnight rate, simple ACT/360 decimal; length ``grid.last_day + 1``.
        window: One-day ranges of the regime's calibration window.
    """

    regime: str
    law: DistributionName
    nu: float
    truncation_quantile: float
    truncation_point: float
    scale_adjustment: float
    covariance: FloatArray
    factor: FloatArray
    grid: TimeGrid
    initial: MarketState
    equity_premium: float
    overnight_addon: tuple[float, ...]
    window: WindowBounds

    @property
    def n_days(self) -> int:
        """Last grid day."""
        return self.grid.last_day

    @property
    def dates(self) -> tuple[dt.date, ...]:
        """Grid dates, day 0 to the last day."""
        return self.grid.dates

    @property
    def node_years(self) -> tuple[float, ...]:
        """Node maturities of the zero rates, years."""
        return self.initial.node_maturities_years

    def carry_increments(self) -> FloatArray:
        """``(r_cc(t - 1) + mu) g_t / 365`` for each day ``t``, shape (days + 1,); 0 at day 0."""
        carry = np.zeros(self.n_days + 1)
        for day in range(1, self.n_days + 1):
            rate = self.initial.base_overnight_rate + self.overnight_addon[day - 1]
            years = self.grid.calendar_gap(day) / CALENDAR_YEAR_DAYS
            carry[day] = (continuous_overnight_rate(rate) + self.equity_premium) * years
        return carry


def _window(parameters: ParameterFile, regime: str) -> WindowBounds:
    spec = parameters.regimes.by_name()[regime].window_range
    return WindowBounds(
        node_smallest=spec.node_smallest,
        node_largest=spec.node_largest,
        equity_smallest=spec.equity_smallest,
        equity_largest=spec.equity_largest,
    )


def _addon(grid: TimeGrid, overnight_addon: Sequence[float] | None) -> tuple[float, ...]:
    if overnight_addon is None:
        return (0.0,) * (grid.last_day + 1)
    addon = tuple(float(value) for value in overnight_addon)
    if len(addon) != grid.last_day + 1:
        raise PathError(f"one add-on is needed per grid day 0..{grid.last_day}")
    if not all(math.isfinite(value) for value in addon):
        raise PathError("add-ons must be finite")
    if addon[0] != 0.0:
        raise PathError("the as-of state carries no add-on: the day-0 add-on must be zero")
    return addon


def market_model(
    parameters: ParameterFile,
    grid: TimeGrid,
    regime: str,
    law: DistributionName | None = None,
    *,
    equity_index: float = INITIAL_EQUITY_INDEX,
    equity_premium: float = 0.0,
    overnight_addon: Sequence[float] | None = None,
) -> MarketModel:
    """Dynamics of a covariance regime under an innovation law.

    Args:
        parameters: Calibrated parameter file; its as-of state is day 0.
        grid: Business-day grid starting at the parameter file's as-of date.
        regime: ``full``, ``equity_stressed``, ``rate_stressed`` or ``calm``.
        law: ``student_t`` or ``gaussian``; the parameter file's selected law when None.
        equity_index: Index level at the as-of close.
        equity_premium: Equity risk premium, continuously compounded decimal per year.
        overnight_addon: Add-on in force on each grid day, zero on day 0; zero when None.

    Raises:
        PathError: If the regime or law is unknown, the grid does not start at the as-of
            date or exceeds the reserved stream days, an input is not finite, or the
            covariance is not positive definite.
    """
    regimes = parameters.regimes.by_name()
    if regime not in regimes:
        raise PathError(f"unknown covariance regime {regime!r}; expected one of {REGIME_NAMES}")
    chosen: DistributionName = parameters.distribution.selected if law is None else law
    if chosen not in LAWS:
        raise PathError(f"unknown innovation law {chosen!r}; expected one of {LAWS}")
    if grid.date_of(0) != parameters.as_of.as_of:
        raise PathError("the grid must start at the parameter file's as-of date")
    if grid.last_day > STREAM_DAYS:
        raise PathError(f"the grid has {grid.last_day} days; at most {STREAM_DAYS} are reserved")
    if not math.isfinite(equity_premium):
        raise PathError("the equity premium must be finite")
    tail = parameters.distribution.tail
    omega = np.array(regimes[regime].omega, dtype=np.float64)
    k = tail.mixing.scale_adjustment
    target = omega / k if chosen == "student_t" else omega
    order = list(DRAW_ORDER)
    try:
        factor = np.linalg.cholesky(target[np.ix_(order, order)])
    except np.linalg.LinAlgError as exc:
        raise PathError(f"covariance of regime {regime} is not positive definite") from exc
    initial = MarketState.from_parameters(parameters, equity_index)
    return MarketModel(
        regime=regime,
        law=chosen,
        nu=tail.nu,
        truncation_quantile=tail.mixing.truncation_quantile,
        truncation_point=tail.mixing.truncation_point,
        scale_adjustment=k,
        covariance=omega,
        factor=factor,
        grid=grid,
        initial=initial,
        equity_premium=float(equity_premium),
        overnight_addon=_addon(grid, overnight_addon),
        window=_window(parameters, regime),
    )


def configured_market_model(
    configuration: FundConfig,
    parameters: ParameterFile,
    regime: str,
    law: DistributionName | None = None,
    *,
    equity_premium: float = 0.0,
    overnight_addon: Sequence[float] | None = None,
) -> MarketModel:
    """Dynamics on a configuration's grid (horizon and close-out extension) and opening
    index level; day 0 then equals the opened institution's market state.

    Raises:
        PathError: As ``market_model``.
    """
    return market_model(
        parameters,
        simulation_grid(configuration.time),
        regime,
        law,
        equity_index=configuration.equity.index_level,
        equity_premium=equity_premium,
        overnight_addon=overnight_addon,
    )


# Draws -------------------------------------------------------------------------------------


def truncated_chi2_inverse(
    uniform: FloatArray, nu: float, truncation_quantile: float, truncation_point: float
) -> FloatArray:
    """Chi-square(``nu``) conditioned on ``W >= w_q`` by inverse transform,
    ``F^{-1}(q + (1 - q) U)``, floored at ``w_q`` against rounding."""
    probability = truncation_quantile + (1.0 - truncation_quantile) * uniform
    w: FloatArray = np.maximum(2.0 * special.gammaincinv(nu / 2.0, probability), truncation_point)
    return w


def truncated_chi2_cdf(
    w: FloatArray, nu: float, truncation_quantile: float, truncation_point: float
) -> FloatArray:
    """Distribution function of the truncated mixing variable: 0 below ``w_q``, then
    ``(F(w) - q) / (1 - q)``."""
    raw = special.gammainc(nu / 2.0, np.asarray(w, dtype=np.float64) / 2.0)
    cdf: FloatArray = np.clip((raw - truncation_quantile) / (1.0 - truncation_quantile), 0.0, 1.0)
    cdf = np.where(np.asarray(w) < truncation_point, 0.0, cdf)
    return cdf


@dataclass(frozen=True, slots=True)
class InnovationDraws:
    """Primitive draws of a block of paths over days 1..``n_days``.

    Attributes:
        path_ids: Global path identifiers, shape (paths,).
        normals: Standard normals in ``DRAW_ORDER`` (equity first), shape
            (paths, days, 9); day ``t`` at index ``t - 1``.
        mixing: Truncated chi-square mixing variable ``W``, shape (paths, days); None under
            the Gaussian.
    """

    path_ids: IntArray
    normals: FloatArray
    mixing: FloatArray | None


def _check_days(model: MarketModel, n_days: int | None) -> int:
    days = model.n_days if n_days is None else n_days
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= model.n_days:
        raise PathError(f"days must be an integer in [1, {model.n_days}], got {days!r}")
    return days


def _equity_draws(
    model: MarketModel, block: PathBlock, n_days: int, root_seed: int
) -> tuple[FloatArray, FloatArray | None]:
    uniforms = market_uniforms(root_seed, Source.MARKET_EQUITY, block, n_days)
    normal: FloatArray = special.ndtri(uniforms[:, :, 0])
    if model.law == "gaussian":
        return normal, None
    mixing = truncated_chi2_inverse(
        uniforms[:, :, 1], model.nu, model.truncation_quantile, model.truncation_point
    )
    return normal, mixing


def innovation_draws(
    model: MarketModel, block: PathBlock, n_days: int | None = None, *, root_seed: int = ROOT_SEED
) -> InnovationDraws:
    """Normals and mixing variable of a block of paths.

    Raises:
        PathError: If ``n_days`` is outside the grid.
    """
    days = _check_days(model, n_days)
    equity_normal, mixing = _equity_draws(model, block, days, root_seed)
    rate_uniforms = market_uniforms(root_seed, Source.MARKET_RATES, block, days)
    normals = np.empty((block.count, days, N_COMPONENTS))
    normals[:, :, 0] = equity_normal
    normals[:, :, 1:] = special.ndtri(rate_uniforms)
    return InnovationDraws(block.path_ids, normals, mixing)


def _scale(model: MarketModel, mixing: FloatArray | None) -> FloatArray | None:
    if mixing is None:
        return None
    scale: FloatArray = np.sqrt(mixing / model.nu)
    return scale


def _equity_innovation(
    model: MarketModel, normal: FloatArray, scale: FloatArray | None
) -> FloatArray:
    """``L_00 g_0``, divided by ``sqrt(W / nu)`` under the Student-t; shared by the full and
    the equity-only generation so that both give the same numbers."""
    value: FloatArray = model.factor[0, 0] * normal
    if scale is not None:
        value = value / scale
    return value


def innovations(model: MarketModel, draws: InnovationDraws) -> FloatArray:
    """Innovations ``x_t`` in the order of ``INNOVATION_COMPONENTS`` (nodes, then equity),
    shape (paths, days, 9); day ``t`` at index ``t - 1``."""
    scale = _scale(model, draws.mixing)
    normals = draws.normals
    x = np.empty(normals.shape)
    x[:, :, EQUITY_COLUMN] = _equity_innovation(model, normals[:, :, 0], scale)
    factor = model.factor
    for row in range(1, N_COMPONENTS):
        acc = factor[row, 0] * normals[:, :, 0]
        for col in range(1, row + 1):
            acc = acc + factor[row, col] * normals[:, :, col]
        if scale is not None:
            acc = acc / scale
        x[:, :, DRAW_ORDER[row]] = acc
    return x


# Paths -------------------------------------------------------------------------------------


def _beyond(values: FloatArray, smallest: float | None, largest: float | None) -> BoolArray:
    if smallest is None or largest is None:
        return np.zeros(values.shape, dtype=np.bool_)
    flags: BoolArray = (values > largest) | (values < smallest)
    return flags


def _day_indexed(daily: FloatArray) -> FloatArray:
    """Prepend a zero day-0 column to an array of days 1..n along axis 1."""
    shape = (daily.shape[0], daily.shape[1] + 1, *daily.shape[2:])
    full = np.zeros(shape)
    full[:, 1:] = daily
    return full


def _day_indexed_flags(daily: BoolArray) -> BoolArray:
    """Prepend a False day-0 column to flags of days 1..n."""
    full = np.zeros((daily.shape[0], daily.shape[1] + 1), dtype=np.bool_)
    full[:, 1:] = daily
    return full


def _equity_levels(
    model: MarketModel, equity: FloatArray, n_days: int
) -> tuple[FloatArray, FloatArray]:
    """Cumulative innovation and index level, each (paths, days + 1)."""
    cumulative = _day_indexed(np.cumsum(equity, axis=1))
    carry = model.carry_increments()[1 : n_days + 1]
    log_ratio = np.cumsum(equity + carry, axis=1)
    level = np.empty(cumulative.shape)
    level[:, 0] = model.initial.equity_index
    level[:, 1:] = model.initial.equity_index * np.exp(log_ratio)
    return cumulative, level


@dataclass(frozen=True, slots=True)
class MarketPaths:
    """Market factor paths of a block of paths, day-indexed from the as-of close.

    Attributes:
        path_ids: Global path identifiers, shape (paths,).
        dates: Grid dates of days 0..days.
        node_years: Node maturities, years.
        node_rates: Treasury zero rate at each node, continuously compounded decimals,
            shape (paths, days + 1, 8); column 0 the as-of curve.
        equity_index: Equity total-return index level, shape (paths, days + 1).
        equity_innovation_sum: ``sum_{s <= t} e_s``, the cumulative equity innovation
            excluding carry and premium, shape (paths, days + 1); 0 at day 0. The
            cumulative equity sell-off of the distress index is its negative.
        equity_beyond_range: Day ``t``'s equity innovation outside the window range,
            shape (paths, days + 1); False at day 0.
        node_beyond_range: Day ``t``'s 5-year node change outside the window range.
    """

    path_ids: IntArray
    dates: tuple[dt.date, ...]
    node_years: tuple[float, ...]
    node_rates: FloatArray
    equity_index: FloatArray
    equity_innovation_sum: FloatArray
    equity_beyond_range: BoolArray
    node_beyond_range: BoolArray

    @property
    def n_paths(self) -> int:
        """Number of paths."""
        return int(self.path_ids.shape[0])

    @property
    def n_days(self) -> int:
        """Last day of the paths."""
        return len(self.dates) - 1

    @property
    def beyond_range(self) -> BoolArray:
        """Day ``t`` beyond the window range in equity or at the 5-year node."""
        flags: BoolArray = self.equity_beyond_range | self.node_beyond_range
        return flags

    def row(self, path_id: int) -> int:
        """Row of a path identifier.

        Raises:
            PathError: If the path is not in the block.
        """
        rows = np.flatnonzero(self.path_ids == path_id)
        if rows.size != 1:
            raise PathError(f"path {path_id} is not in the block")
        return int(rows[0])


@dataclass(frozen=True, slots=True)
class EquityPaths:
    """Equity component of a block of paths, generated alone; equal, number for number, to
    the equity columns of ``MarketPaths`` of the same paths.

    Attributes:
        path_ids: Global path identifiers, shape (paths,).
        dates: Grid dates of days 0..days.
        equity_index: Index level, shape (paths, days + 1).
        equity_innovation_sum: ``sum_{s <= t} e_s``, shape (paths, days + 1).
        equity_beyond_range: Equity innovation outside the window range, shape
            (paths, days + 1).
    """

    path_ids: IntArray
    dates: tuple[dt.date, ...]
    equity_index: FloatArray
    equity_innovation_sum: FloatArray
    equity_beyond_range: BoolArray

    @property
    def n_paths(self) -> int:
        """Number of paths."""
        return int(self.path_ids.shape[0])

    @property
    def n_days(self) -> int:
        """Last day of the paths."""
        return len(self.dates) - 1


def paths_from_innovations(model: MarketModel, path_ids: IntArray, x: FloatArray) -> MarketPaths:
    """Market paths from innovations of days 1..n, shape (paths, n, 9) in the order of
    ``INNOVATION_COMPONENTS``; also used for deterministic scenarios.

    Raises:
        PathError: If the shapes disagree or the days exceed the grid.
    """
    if x.ndim != 3 or x.shape[2] != N_COMPONENTS or x.shape[0] != path_ids.shape[0]:
        raise PathError("innovations must have shape (paths, days, 9) matching the identifiers")
    n_days = _check_days(model, int(x.shape[1]))
    if not np.all(np.isfinite(x)):
        raise PathError("innovations must be finite")
    equity = x[:, :, EQUITY_COLUMN]
    cumulative, level = _equity_levels(model, equity, n_days)
    initial = np.asarray(model.initial.node_rates, dtype=np.float64)
    node_rates = np.empty((x.shape[0], n_days + 1, N_NODES))
    node_rates[:, 0, :] = initial
    node_rates[:, 1:, :] = initial + np.cumsum(x[:, :, :N_NODES], axis=1)
    window = model.window
    equity_flags = _beyond(equity, window.equity_smallest, window.equity_largest)
    node_flags = _beyond(x[:, :, REFERENCE_NODE_COLUMN], window.node_smallest, window.node_largest)
    return MarketPaths(
        path_ids=np.asarray(path_ids, dtype=np.int64),
        dates=model.dates[: n_days + 1],
        node_years=model.node_years,
        node_rates=node_rates,
        equity_index=level,
        equity_innovation_sum=cumulative,
        equity_beyond_range=_day_indexed_flags(equity_flags),
        node_beyond_range=_day_indexed_flags(node_flags),
    )


def simulate(
    model: MarketModel, block: PathBlock, n_days: int | None = None, *, root_seed: int = ROOT_SEED
) -> MarketPaths:
    """Full market paths of a block of paths, vectorised.

    Raises:
        PathError: If ``n_days`` is outside the grid.
    """
    draws = innovation_draws(model, block, n_days, root_seed=root_seed)
    return paths_from_innovations(model, draws.path_ids, innovations(model, draws))


def simulate_equity(
    model: MarketModel, block: PathBlock, n_days: int | None = None, *, root_seed: int = ROOT_SEED
) -> EquityPaths:
    """Equity component alone, for very large samples: draws only the equity normal and
    the mixing variable of each day and reproduces exactly the equity columns of
    ``simulate`` for the same paths.

    Raises:
        PathError: If ``n_days`` is outside the grid.
    """
    days = _check_days(model, n_days)
    normal, mixing = _equity_draws(model, block, days, root_seed)
    equity = _equity_innovation(model, normal, _scale(model, mixing))
    cumulative, level = _equity_levels(model, equity, days)
    window = model.window
    flags = _beyond(equity, window.equity_smallest, window.equity_largest)
    return EquityPaths(
        path_ids=block.path_ids,
        dates=model.dates[: days + 1],
        equity_index=level,
        equity_innovation_sum=cumulative,
        equity_beyond_range=_day_indexed_flags(flags),
    )


def market_states(model: MarketModel, paths: MarketPaths, row: int) -> tuple[MarketState, ...]:
    """Market state of every close of one path, day 0 to the paths' last day, built from
    the same numbers as the arrays; the sequence the event engine consumes.

    Day 0 is the model's as-of state. Day ``t`` carries the node rates and index level of
    column ``t``, the base overnight rate and the add-on in force on day ``t``.

    Raises:
        PathError: If the row is outside the block.
    """
    if not 0 <= row < paths.n_paths:
        raise PathError(f"row {row} is outside the block of {paths.n_paths} paths")
    initial = model.initial
    states = [initial]
    for day in range(1, paths.n_days + 1):
        states.append(
            MarketState(
                date=paths.dates[day],
                day=day,
                node_rates=tuple(float(v) for v in paths.node_rates[row, day]),
                equity_index=float(paths.equity_index[row, day]),
                base_overnight_rate=initial.base_overnight_rate,
                node_maturities_years=initial.node_maturities_years,
                overnight_addon=model.overnight_addon[day],
            )
        )
    return tuple(states)


def path_states(
    model: MarketModel, purpose: Purpose, index: int, *, root_seed: int = ROOT_SEED
) -> tuple[MarketState, ...]:
    """Market states of path ``index`` of a purpose over the whole grid.

    Raises:
        StreamError: If the path is outside the purpose's range.
    """
    paths = simulate(model, PathBlock(purpose, index, 1), root_seed=root_seed)
    return market_states(model, paths, 0)


# Statistical checks ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CovarianceTest:
    """Likelihood-ratio test of a sample covariance with known zero mean against a stated
    covariance, under the Wishart law of ``N S``.

    ``T = N (tr(M) - ln det(M) - p)`` with ``M = Sigma^{-1} S``, compared with the
    ``level`` quantile of chi-square with ``p (p + 1) / 2`` degrees of freedom.

    Attributes:
        n_draws: Draws ``N``.
        dimension: ``p``.
        statistic: ``T``.
        degrees_of_freedom: ``p (p + 1) / 2``.
        critical_value: Chi-square quantile at ``level``.
        level: Level of the bound.
    """

    n_draws: int
    dimension: int
    statistic: float
    degrees_of_freedom: int
    critical_value: float
    level: float

    @property
    def passed(self) -> bool:
        """True when the statistic is within the bound."""
        return self.statistic <= self.critical_value


def covariance_test(
    draws: FloatArray, covariance: FloatArray, level: float = COVARIANCE_LEVEL
) -> CovarianceTest:
    """Wishart bound on the sample covariance of zero-mean draws of shape (N, p).

    Raises:
        PathError: If the shapes disagree, there are fewer draws than dimensions, or the
            level is not in (0, 1).
    """
    sample = np.asarray(draws, dtype=np.float64)
    sigma = np.asarray(covariance, dtype=np.float64)
    if sample.ndim != 2 or sigma.shape != (sample.shape[1], sample.shape[1]):
        raise PathError("draws must be (N, p) and the covariance p x p")
    n, p = sample.shape
    if n <= p:
        raise PathError("a covariance test needs more draws than dimensions")
    if not 0.0 < level < 1.0:
        raise PathError("the level must be in (0, 1)")
    s = sample.T @ sample / n
    m = np.linalg.solve(sigma, s)
    sign, logdet = np.linalg.slogdet(m)
    if sign <= 0:
        raise PathError("the sample covariance is not positive definite")
    statistic = float(n * (np.trace(m) - logdet - p))
    dof = p * (p + 1) // 2
    return CovarianceTest(
        n_draws=n,
        dimension=p,
        statistic=statistic,
        degrees_of_freedom=dof,
        critical_value=float(stats.chi2.ppf(level, dof)),
        level=level,
    )


@dataclass(frozen=True, slots=True)
class MixingTest:
    """Kolmogorov-Smirnov test of mixing draws against the truncated chi-square law.

    Attributes:
        n_draws: Draws.
        statistic: Kolmogorov-Smirnov distance.
        p_value: Two-sided p-value.
        level: Significance level.
    """

    n_draws: int
    statistic: float
    p_value: float
    level: float

    @property
    def passed(self) -> bool:
        """True when the law is not rejected at the level."""
        return self.p_value >= self.level


def mixing_test(
    model: MarketModel, mixing: FloatArray, level: float = MIXING_KS_LEVEL
) -> MixingTest:
    """Kolmogorov-Smirnov test of mixing draws against their truncated chi-square law.

    Raises:
        PathError: If the model is Gaussian or the level is not in (0, 1).
    """
    if model.law != "student_t":
        raise PathError("the Gaussian law has no mixing variable")
    if not 0.0 < level < 1.0:
        raise PathError("the level must be in (0, 1)")
    values = np.asarray(mixing, dtype=np.float64).ravel()

    def cdf(w: FloatArray) -> FloatArray:
        return truncated_chi2_cdf(w, model.nu, model.truncation_quantile, model.truncation_point)

    result = stats.kstest(values, cdf)
    return MixingTest(
        n_draws=int(values.size),
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        level=level,
    )


@dataclass(frozen=True, slots=True)
class InnovationChecks:
    """Statistical checks of simulated innovations.

    Gaussian: the sample covariance of the innovations against the regime covariance.
    Student-t: the normal component against the identity and the mixing variable against
    its truncated law; the Student-t innovations themselves get no covariance check, since
    their sample covariance does not have the Wishart law.

    Attributes:
        law: Innovation law.
        covariance: Gaussian innovations against ``Omega``, or the Student-t normals
            against the identity.
        mixing: Mixing variable test; None under the Gaussian.
    """

    law: DistributionName
    covariance: CovarianceTest
    mixing: MixingTest | None

    @property
    def passed(self) -> bool:
        """True when every check made passes."""
        return self.covariance.passed and (self.mixing is None or self.mixing.passed)


def innovation_checks(model: MarketModel, draws: InnovationDraws) -> InnovationChecks:
    """The statistical checks of the simulated innovations of a block of paths.

    Raises:
        PathError: If the draws do not match the model's law.
    """
    if model.law == "gaussian":
        x = innovations(model, draws).reshape(-1, N_COMPONENTS)
        return InnovationChecks("gaussian", covariance_test(x, model.covariance), None)
    if draws.mixing is None:
        raise PathError("Student-t draws carry the mixing variable")
    normals = draws.normals.reshape(-1, N_COMPONENTS)
    return InnovationChecks(
        law="student_t",
        covariance=covariance_test(normals, np.eye(N_COMPONENTS)),
        mixing=mixing_test(model, draws.mixing),
    )
