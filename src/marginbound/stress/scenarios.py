"""Deterministic market scenarios, the scenario library, flat-market outcomes and the
resolution of study cells into engine inputs.

**Market shock.** A shock is a total move ``(f1, f2, f3, e)`` in the three rate factors and
equity, applied as a linear ramp over ``r`` business days from the onset day (``r`` = 1 or
5) and then held. The factor moves are in the units of the calibrated loadings ``L`` (8 x
3; each column an eigenvector of the full-sample covariance of zero-rate changes scaled by
the square root of its eigenvalue), so the total move of the zero-rate nodes is ``L f``.
The equity coordinate is the total equity log-return innovation; the carry at the overnight
rate (and the equity premium of its sensitivity) still accrues every day, exactly as on a
simulated path, so the zero shock is the flat market. On day ``t`` the innovation is

    x_t = (L f, e) / r   for onset <= t < onset + r,   and 0 otherwise,

and the path is built by the same function as simulated paths
(``market.paths.paths_from_innovations``), so the engine consumes it like any other market
path. Its path identifier in a summary is ``DETERMINISTIC_PATH_ID``.

**Severity** of a shock is the Mahalanobis distance ``d = sqrt(D' (r S)^-1 D)`` of the total
move ``D`` under ``r`` times the full-sample covariance ``S`` of ``(f1, f2, f3, e)``.

**Scenario library.** Deterministic shocks fixed before any engine result, from the
parameter file alone, in five directions: equity rise, equity fall, rate fall, rate rise,
and an equity rise with a rate fall (the margin outflows of the short forwards and the
pay-fixed swaps compound). Rate moves are moves of the first (level) factor alone, signed so
that the 5-year node moves as named.

* Historical, one-day ramp: the largest one-day moves of each covariance regime's window
  (the window's one-day range of the equity log return and of the 5-year node change); the
  combined shock takes both extremes on one day.
* Severity, one-day and five-day ramps: each direction at severities 2, 4 and 6 under the
  ramp's covariance. The combined direction is one standard deviation of the level factor
  and of equity, scaled to the severity.

Each library shock is run at every named funding-lattice point and standby level, for each
configuration and policy requested (``scenario_design``, group ``scenarios``).

**Flat-market outcomes.** The flat path of a configuration at a funding scenario under a
policy either survives or fails; ``first_market_inflow`` gives the first moment at which a
market-dependent inflow can settle, which the flat-path label of
``reporting.estimate.flat_path_label`` compares with the failure.

**Resolver.** ``StudyResolver`` gives the engine inputs of a cell: the configuration with
its contract-term variant, the parameter file with its sensitivity, the funding conditions,
the market model or the scenario path, and a fresh policy with its forecasting choices.
Units: USD millions; rates, moves and haircuts decimals; days are grid day indices.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.calibration.parameters import (
    FACTOR_COMPONENTS,
    NODE_COMPONENTS,
    REFERENCE_NODE_COMPONENT,
    DistributionName,
    ParameterFile,
    read_parameters,
)
from marginbound.config.lattice import FundingLattice, load_funding_lattice
from marginbound.config.schema import FundConfig, RegimeSet, load_regime_set
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.opening import open_institution
from marginbound.institution.positions import EventPosition, Moment
from marginbound.market.paths import (
    EQUITY_COLUMN,
    LAWS,
    N_COMPONENTS,
    N_NODES,
    MarketModel,
    MarketPaths,
    configured_market_model,
    market_states,
    paths_from_innovations,
)
from marginbound.market.state import MarketState
from marginbound.policies.marginforecast import FULL_SAMPLE
from marginbound.policies.optimised import RollingHorizonSettings
from marginbound.policies.rules import UncommittedForecast
from marginbound.simulation.policy import Policy
from marginbound.simulation.records import PathRecord
from marginbound.simulation.standard import run_standard, standard_policy
from marginbound.stress.cells import (
    CONFIGURATION_FAMILY,
    CONSTRUCTIBLE_CONFIGURATIONS,
    COVARIANCE_REGIMES,
    DETERMINISTIC_PATH_ID,
    POLICY_NAMES,
    RAMP_LENGTHS,
    SENSITIVITY_LEVELS,
    SHOCK_COORDINATES,
    STANDBY_HEADLINE_LEVELS,
    Cell,
    DesignGroup,
    LatticePoint,
    MarketShock,
    Sensitivity,
    SensitivityName,
    named_lattice_points,
)
from marginbound.stress.family import load_configurations
from marginbound.stress.lattice import funding_conditions
from marginbound.stress.summary import (
    PathSummary,
    summarise,
)
from marginbound.stress.variants import apply_term

FloatArray = npt.NDArray[np.float64]

SEVERITY_LEVELS: Final = (2.0, 4.0, 6.0)
"""Severities of the library's severity scenarios (dimensionless Mahalanobis distance)."""
SHOCK_DIRECTIONS: Final = (
    "equity_rise",
    "equity_fall",
    "rate_fall",
    "rate_rise",
    "equity_rise_rate_fall",
)
"""Directions of the library's shocks."""
PARAMETER_FILE: Final = Path("data") / "calibration" / "parameters.json"
REGIME_FILE: Final = Path("config") / "regimes.json"
LATTICE_FILE: Final = Path("config") / "lattice.json"
"""Inputs of the study, relative to the repository root."""

_NODE_INDEX: Final = NODE_COMPONENTS.index(REFERENCE_NODE_COMPONENT)


class ScenarioError(ValueError):
    """Raised for a shock, scenario or cell that cannot be resolved into engine inputs."""


# Shock mechanics --------------------------------------------------------------------------


def factor_loadings(parameters: ParameterFile) -> FloatArray:
    """Loadings ``L`` of the three rate factors, shape (8, 3): the decimal change of each
    zero-rate node per unit factor move."""
    loadings = np.array(parameters.factors.loadings, dtype=np.float64)
    if loadings.shape != (N_NODES, len(SHOCK_COORDINATES) - 1):
        raise ScenarioError(f"loadings must be {N_NODES} x 3, got {loadings.shape}")
    return loadings


def factor_covariance(parameters: ParameterFile) -> FloatArray:
    """Full-sample covariance of ``(f1, f2, f3, e)`` (daily), 4 x 4."""
    if tuple(parameters.factors.components) != FACTOR_COMPONENTS:
        raise ScenarioError("the factor covariance is not in the order of the shock")
    return np.array(parameters.factors.covariance, dtype=np.float64)


def _moves(moves: Sequence[float] | MarketShock) -> FloatArray:
    raw = moves.moves if isinstance(moves, MarketShock) else tuple(moves)
    values = np.array([float(v) for v in raw], dtype=np.float64)
    if values.shape != (len(SHOCK_COORDINATES),) or not np.all(np.isfinite(values)):
        raise ScenarioError(f"a shock has {len(SHOCK_COORDINATES)} finite coordinates")
    return values


def node_moves(parameters: ParameterFile, moves: Sequence[float] | MarketShock) -> FloatArray:
    """Total move of each zero-rate node, ``L f``, decimals, shape (8,)."""
    total: FloatArray = factor_loadings(parameters) @ _moves(moves)[:3]
    return total


def ramp_fractions(shock: MarketShock, n_days: int) -> FloatArray:
    """Share of the total move in place at the close of each day 0..``n_days``: 0 before
    the onset day, ``(t - onset + 1) / r`` during the ramp, then 1.

    Raises:
        ScenarioError: If the ramp does not end within the days.
    """
    last = shock.onset_day + shock.ramp_days - 1
    if n_days < last:
        raise ScenarioError(f"the ramp ends on day {last}, after the last day {n_days}")
    days = np.arange(n_days + 1)
    fractions: FloatArray = np.clip(days - shock.onset_day + 1, 0, shock.ramp_days) / float(
        shock.ramp_days
    )
    return fractions


def shock_innovations(parameters: ParameterFile, shock: MarketShock, n_days: int) -> FloatArray:
    """Innovations of a shock on days 1..``n_days``, shape (``n_days``, 9) in the order of
    the innovation components (eight node changes, then equity); day ``t`` at row
    ``t - 1``.

    Raises:
        ScenarioError: If the ramp does not end within the days.
    """
    ramp_fractions(shock, n_days)
    daily = np.zeros(N_COMPONENTS)
    daily[:N_NODES] = node_moves(parameters, shock) / shock.ramp_days
    daily[EQUITY_COLUMN] = shock.moves[3] / shock.ramp_days
    x = np.zeros((n_days, N_COMPONENTS))
    first = shock.onset_day - 1
    x[first : first + shock.ramp_days] = daily
    return x


def scenario_paths(
    model: MarketModel, parameters: ParameterFile, shock: MarketShock
) -> MarketPaths:
    """The shock's market path over the model's whole grid, as a block of one path with
    identifier ``DETERMINISTIC_PATH_ID``."""
    x = shock_innovations(parameters, shock, model.n_days)
    return paths_from_innovations(
        model, np.array([DETERMINISTIC_PATH_ID], dtype=np.int64), x[np.newaxis]
    )


def scenario_model(
    configuration: FundConfig, parameters: ParameterFile, *, equity_premium: float = 0.0
) -> MarketModel:
    """Dynamics on the configuration's grid used to build deterministic paths: carry, the
    equity premium and the as-of state. The covariance plays no part in a shock path."""
    return configured_market_model(
        configuration, parameters, COVARIANCE_REGIMES[0], equity_premium=equity_premium
    )


def scenario_path(
    configuration: FundConfig,
    parameters: ParameterFile,
    shock: MarketShock,
    *,
    equity_premium: float = 0.0,
) -> tuple[MarketState, ...]:
    """Market state of every close, day 0 to the configuration's last grid day, of a shock
    ramped in from its onset day and then held."""
    model = scenario_model(configuration, parameters, equity_premium=equity_premium)
    return market_states(model, scenario_paths(model, parameters, shock), 0)


def shock_severity(
    parameters: ParameterFile, moves: Sequence[float] | MarketShock, ramp_days: int | None = None
) -> float:
    """Mahalanobis severity ``sqrt(D' (r S)^-1 D)`` of a total move; ``r`` is the shock's
    ramp, or ``ramp_days`` for bare moves.

    Raises:
        ScenarioError: If no ramp is known or it is not a declared ramp length.
    """
    ramp = moves.ramp_days if isinstance(moves, MarketShock) else ramp_days
    if ramp not in RAMP_LENGTHS:
        raise ScenarioError(f"the ramp is one of {RAMP_LENGTHS}, got {ramp!r}")
    total = _moves(moves)
    scaled = ramp * factor_covariance(parameters)
    return float(math.sqrt(float(total @ np.linalg.solve(scaled, total))))


def _rate_sign(parameters: ParameterFile) -> float:
    loading = float(factor_loadings(parameters)[_NODE_INDEX, 0])
    if loading == 0.0:
        raise ScenarioError("the level factor does not move the 5-year node")
    return 1.0 if loading > 0.0 else -1.0


def direction_vector(parameters: ParameterFile, direction: str) -> FloatArray:
    """Unscaled direction of a library shock in ``(f1, f2, f3, e)``.

    Raises:
        ScenarioError: If the direction is unknown.
    """
    sign = _rate_sign(parameters)
    cov = factor_covariance(parameters)
    vectors = {
        "equity_rise": (0.0, 0.0, 0.0, 1.0),
        "equity_fall": (0.0, 0.0, 0.0, -1.0),
        "rate_fall": (-sign, 0.0, 0.0, 0.0),
        "rate_rise": (sign, 0.0, 0.0, 0.0),
        "equity_rise_rate_fall": (-sign * math.sqrt(cov[0, 0]), 0.0, 0.0, math.sqrt(cov[3, 3])),
    }
    if direction not in vectors:
        raise ScenarioError(f"unknown shock direction {direction!r}")
    return np.array(vectors[direction], dtype=np.float64)


def moves_at_severity(
    parameters: ParameterFile, direction: str, severity: float, ramp_days: int
) -> tuple[float, float, float, float]:
    """Total move along a direction whose severity under the ramp's covariance is
    ``severity``.

    Raises:
        ScenarioError: If the direction or ramp is unknown or the severity is negative.
    """
    if not (math.isfinite(severity) and severity >= 0.0):
        raise ScenarioError(f"a severity is finite and non-negative, got {severity}")
    unit = direction_vector(parameters, direction)
    scale = shock_severity(parameters, tuple(float(v) for v in unit), ramp_days)
    a, b, c, d = (float(v) for v in unit * (severity / scale))
    return (a, b, c, d)


def historical_moves(
    parameters: ParameterFile, direction: str, window: str
) -> tuple[float, float, float, float]:
    """Total one-day move of a direction at the extremes of a covariance regime's
    calibration window: the largest one-day equity log return (rise) or the smallest
    (fall), and the level-factor move that gives the window's smallest (fall) or largest
    (rise) one-day change at the 5-year node.

    Raises:
        ScenarioError: If the direction or window is unknown or the window states no
            equity range.
    """
    regimes = parameters.regimes.by_name()
    if window not in regimes:
        raise ScenarioError(f"unknown covariance regime window {window!r}")
    bounds = regimes[window].window_range
    loading = float(factor_loadings(parameters)[_NODE_INDEX, 0])
    rise, fall = bounds.equity_largest, bounds.equity_smallest
    if rise is None or fall is None:
        raise ScenarioError(f"the {window} window states no equity range")
    level_fall = bounds.node_smallest / loading
    level_rise = bounds.node_largest / loading
    table = {
        "equity_rise": (0.0, 0.0, 0.0, rise),
        "equity_fall": (0.0, 0.0, 0.0, fall),
        "rate_fall": (level_fall, 0.0, 0.0, 0.0),
        "rate_rise": (level_rise, 0.0, 0.0, 0.0),
        "equity_rise_rate_fall": (level_fall, 0.0, 0.0, rise),
    }
    if direction not in table:
        raise ScenarioError(f"unknown shock direction {direction!r}")
    a, b, c, d = (float(v) for v in table[direction])
    return (a, b, c, d)


# Scenario library -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScenarioDefinition:
    """A named deterministic market scenario of the library.

    Attributes:
        name: Identifier, lower-case.
        kind: ``historical`` or ``severity``.
        direction: One of ``SHOCK_DIRECTIONS``.
        shock: The market shock.
        severity: Its severity under its ramp's covariance.
        window: Covariance regime window of a historical shock; None otherwise.
    """

    name: str
    kind: str
    direction: str
    shock: MarketShock
    severity: float
    window: str | None

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "name": self.name,
            "kind": self.kind,
            "direction": self.direction,
            "shock": self.shock.key,
            "moves": list(self.shock.moves),
            "ramp_days": self.shock.ramp_days,
            "onset_day": self.shock.onset_day,
            "severity": self.severity,
            "window": self.window,
        }


def scenario_library(
    parameters: ParameterFile,
    *,
    windows: Sequence[str] = COVARIANCE_REGIMES,
    severities: Sequence[float] = SEVERITY_LEVELS,
    ramps: Sequence[int] = RAMP_LENGTHS,
) -> tuple[ScenarioDefinition, ...]:
    """The library: historical one-day shocks of each window, then severity shocks at each
    ramp and severity, each in every direction. Distinct names; two definitions may share
    a shock (the full-sample window contains the stressed windows' extremes)."""
    out: list[ScenarioDefinition] = []
    for window in windows:
        for direction in SHOCK_DIRECTIONS:
            shock = MarketShock(historical_moves(parameters, direction, window), 1)
            out.append(
                ScenarioDefinition(
                    f"historical_{direction}_{window}",
                    "historical",
                    direction,
                    shock,
                    shock_severity(parameters, shock),
                    window,
                )
            )
    for ramp in ramps:
        for severity in severities:
            for direction in SHOCK_DIRECTIONS:
                moves = moves_at_severity(parameters, direction, severity, ramp)
                out.append(
                    ScenarioDefinition(
                        f"severity_{severity:g}_{direction}_r{ramp}",
                        "severity",
                        direction,
                        MarketShock(moves, ramp),
                        float(severity),
                        None,
                    )
                )
    return tuple(out)


def library_shocks(library: Iterable[ScenarioDefinition]) -> tuple[MarketShock, ...]:
    """Distinct shocks of a library, in first-seen order."""
    seen: dict[str, MarketShock] = {}
    for definition in library:
        seen.setdefault(definition.shock.key, definition.shock)
    return tuple(seen.values())


def scenario_design(
    lattice: FundingLattice,
    parameters: ParameterFile,
    *,
    configurations: Sequence[str] = CONFIGURATION_FAMILY,
    policies: Sequence[str] = POLICY_NAMES,
    points: Sequence[LatticePoint] | None = None,
    standby_limits: Sequence[float] = STANDBY_HEADLINE_LEVELS,
    library: Sequence[ScenarioDefinition] | None = None,
) -> DesignGroup:
    """Deterministic cells of the scenario library: every distinct library shock at every
    named lattice point (or the points given) and standby limit, for each configuration and
    policy."""
    chosen = scenario_library(parameters) if library is None else tuple(library)
    fundings = named_lattice_points(lattice) if points is None else tuple(points)
    cells = tuple(
        Cell(cfg, point, float(limit), policy, shock=shock)
        for cfg in configurations
        for shock in library_shocks(chosen)
        for point in fundings
        for limit in standby_limits
        for policy in policies
    )
    return DesignGroup(
        "scenarios",
        "Named market scenarios at each funding condition and decision rule",
        cells,
    )


# Flat-market outcomes ---------------------------------------------------------------------


def first_market_inflow(configuration: FundConfig) -> Moment:
    """Earliest moment at which a market-dependent inflow can settle: the proceeds of a
    sale or unwind decided on day 1 (at the securities window, or the unwinds position, of
    the settlement day) or variation margin called on day 1's move (at the cash deadline of
    the call day)."""
    sale_day = 1 + configuration.sales.settlement_lag_days
    unwind_day = 1 + configuration.repo.unwind_settlement_lag_days
    margin_days = [1 + a.variation_margin.call_lag_days for a in configuration.agreements]
    moments = [
        Moment(sale_day, EventPosition.SECURITIES_INFLOWS),
        *(Moment(day, EventPosition.CASH_DEADLINE) for day in margin_days),
    ]
    if configuration.repo.dvp_unwind_allowed:
        moments.append(Moment(unwind_day, EventPosition.UNWINDS))
    return min(moments)


# Resolution of cells ----------------------------------------------------------------------


def _level(sensitivity: Sensitivity, name: SensitivityName) -> str | None:
    return sensitivity.level if sensitivity.name is name else None


def sensitivity_parameters(parameters: ParameterFile, sensitivity: Sensitivity) -> ParameterFile:
    """The parameter file under a market-model sensitivity: the SOFR spread at maturities of
    a year and more replaced (0 or -0.50%), or the overnight rate at the as-of fixing (with
    ``r_cc`` and the short spread ``r_cc - z(0.25)`` that follow from it). Other
    sensitivities leave the file unchanged.

    Raises:
        ScenarioError: If the file's reference values differ from the declared reference
            levels.
    """
    spread = _level(sensitivity, SensitivityName.SWAP_SPREAD)
    overnight = _level(sensitivity, SensitivityName.OVERNIGHT_RATE)
    if spread is None and overnight is None:
        return parameters
    reference = float(SENSITIVITY_LEVELS[SensitivityName.SWAP_SPREAD][0])
    if parameters.swap_spread.long_spread != reference:
        raise ScenarioError("the parameter file's long spread is not the reference level")
    data = parameters.model_dump(mode="json")
    if spread is not None:
        data["swap_spread"]["long_spread"] = float(spread)
    if overnight is not None:
        terms = parameters.as_of.overnight
        state = MarketState.from_parameters(parameters)
        short_rate = state.treasury_curve().zero_rate(parameters.swap_spread.short_to_years)
        data["as_of"]["overnight"]["r_on"] = terms.sensitivity_fixing
        data["as_of"]["overnight"]["r_cc"] = terms.sensitivity_r_cc
        data["as_of"]["short_spread"] = terms.sensitivity_r_cc - short_rate
    try:
        return ParameterFile.model_validate(data)
    except ValueError as exc:
        raise ScenarioError(f"{sensitivity.key}: the parameter file is not valid: {exc}") from exc


def equity_premium(sensitivity: Sensitivity) -> float:
    """Equity risk premium of a sensitivity, continuously compounded decimal a year."""
    level = _level(sensitivity, SensitivityName.EQUITY_PREMIUM)
    return float(SENSITIVITY_LEVELS[SensitivityName.EQUITY_PREMIUM][0] if level is None else level)


def policy_settings(cell: Cell) -> tuple[UncommittedForecast, RollingHorizonSettings]:
    """Forecasting choices of a cell's policy: the uncommitted funding forecast of every
    policy, and the rolling-horizon policy's margin quantile and forecast covariance."""
    sensitivity = cell.sensitivity
    forecast = (
        UncommittedForecast.NO_ROLLOVER
        if _level(sensitivity, SensitivityName.FUNDING_FORECAST) is not None
        else UncommittedForecast.AS_TODAY
    )
    settings = RollingHorizonSettings()
    quantile = _level(sensitivity, SensitivityName.FORECAST_QUANTILE)
    if quantile is not None:
        settings = dataclasses.replace(settings, margin_quantile=float(quantile))
    if _level(sensitivity, SensitivityName.FORECAST_COVARIANCE) is not None:
        if cell.covariance is None:
            raise ScenarioError("the scenario covariance needs a stochastic cell")
        settings = dataclasses.replace(settings, covariance_regime=cell.covariance)
    elif settings.covariance_regime != FULL_SAMPLE:
        raise ScenarioError("the reference forecast covariance is the full sample")
    return forecast, settings


class StudyResolver:
    """Engine inputs of study cells (a ``CellResolver``).

    Configurations, parameter files and conditions are built once per distinct input and
    reused; every method returns equal inputs for equal cells.

    Args:
        configurations: Fund configuration of each grid identifier used.
        parameters: The calibrated parameter file.
        regimes: The funding regimes.
        lattice: The funding lattice.
    """

    def __init__(
        self,
        configurations: Mapping[str, FundConfig],
        parameters: ParameterFile,
        regimes: RegimeSet,
        lattice: FundingLattice,
    ) -> None:
        self._configurations = dict(configurations)
        self._parameters = parameters
        self.regimes = regimes
        self.lattice = lattice
        self._variants: dict[tuple[str, str], FundConfig] = {}
        self._sensitive: dict[str, ParameterFile] = {}

    @classmethod
    def from_root(
        cls, root: Path, identifiers: Sequence[str] = CONSTRUCTIBLE_CONFIGURATIONS
    ) -> StudyResolver:
        """Resolver of the repository's inputs: the grid configurations, the calibrated
        parameter file, the funding regimes and the lattice."""
        return cls(
            load_configurations(root, identifiers),
            read_parameters(root / PARAMETER_FILE),
            load_regime_set(root / REGIME_FILE),
            load_funding_lattice(root / LATTICE_FILE),
        )

    @property
    def base_parameters(self) -> ParameterFile:
        """The calibrated parameter file."""
        return self._parameters

    def base_configuration(self, identifier: str) -> FundConfig:
        """The configuration of a grid identifier at the reference terms.

        Raises:
            ScenarioError: If the resolver has no such configuration.
        """
        try:
            return self._configurations[identifier]
        except KeyError:
            raise ScenarioError(f"no configuration {identifier!r} is loaded") from None

    def configuration(self, cell: Cell) -> FundConfig:
        """The cell's grid configuration with its contract-term variant applied."""
        key = (cell.configuration, cell.terms.key)
        if key not in self._variants:
            self._variants[key] = apply_term(
                self.base_configuration(cell.configuration), cell.terms
            )
        return self._variants[key]

    def parameters(self, cell: Cell) -> ParameterFile:
        """The parameter file with the cell's market-model sensitivity applied."""
        key = cell.sensitivity.key
        if key not in self._sensitive:
            self._sensitive[key] = sensitivity_parameters(self._parameters, cell.sensitivity)
        return self._sensitive[key]

    def conditions(self, cell: Cell, configuration: FundConfig) -> FundingConditions:
        """Funding conditions of the cell's regime or lattice point, with its standby limit
        and the configuration's renewal notice."""
        return funding_conditions(
            cell.funding,
            configuration,
            lattice=self.lattice,
            regimes=self.regimes,
            standby_limit=cell.standby_limit,
            renewal_notice_days=configuration.repo.term_renewal_notice_days,
        )

    def market_model(
        self, cell: Cell, configuration: FundConfig, parameters: ParameterFile
    ) -> MarketModel:
        """Market model of a stochastic cell: covariance regime, law and equity premium.

        Raises:
            ScenarioError: If the cell is deterministic or its law is unknown.
        """
        if not cell.stochastic or cell.covariance is None or cell.law not in LAWS:
            raise ScenarioError("a market model belongs to a stochastic cell")
        law: DistributionName = "student_t" if cell.law == "student_t" else "gaussian"
        return configured_market_model(
            configuration,
            parameters,
            cell.covariance,
            law,
            equity_premium=equity_premium(cell.sensitivity),
        )

    def scenario_path(
        self, cell: Cell, configuration: FundConfig, parameters: ParameterFile
    ) -> tuple[MarketState, ...]:
        """Market states of a deterministic cell, day 0 to the last grid day.

        Raises:
            ScenarioError: If the cell is stochastic.
        """
        if cell.shock is None:
            raise ScenarioError("a scenario path belongs to a deterministic cell")
        return scenario_path(
            configuration, parameters, cell.shock, equity_premium=equity_premium(cell.sensitivity)
        )

    def policy(self, cell: Cell, configuration: FundConfig, parameters: ParameterFile) -> Policy:
        """A fresh policy of the cell's name with its forecasting choices."""
        forecast, settings = policy_settings(cell)
        return standard_policy(
            cell.policy,
            configuration,
            uncommitted_forecast=forecast,
            parameters=parameters,
            planning=settings,
        )


@dataclass(frozen=True, slots=True)
class ResolverFactory:
    """Picklable builder of the study's cell resolver from a repository root, called once
    in every worker process.

    Attributes:
        root: Repository root.
    """

    root: Path

    def __call__(self) -> StudyResolver:
        """The resolver."""
        return StudyResolver.from_root(self.root)


@dataclass(frozen=True, slots=True)
class DeterministicRun:
    """Engine run of a deterministic cell.

    Attributes:
        cell: The cell.
        summary: Its summary row.
        record: Its path record.
        opening_nav: NAV of the opened institution, USD millions.
    """

    cell: Cell
    summary: PathSummary
    record: PathRecord
    opening_nav: float


def run_deterministic(resolver: StudyResolver, cell: Cell) -> DeterministicRun:
    """Run a deterministic cell's path from a freshly opened institution and summarise it.

    Raises:
        ScenarioError: If the cell is stochastic.
    """
    if cell.stochastic:
        raise ScenarioError("run_deterministic runs a deterministic cell")
    configuration = resolver.configuration(cell)
    parameters = resolver.parameters(cell)
    conditions = resolver.conditions(cell, configuration)
    path = resolver.scenario_path(cell, configuration, parameters)
    opened = open_institution(configuration, parameters)
    opening_nav = opened.state.nav()
    policy = resolver.policy(cell, configuration, parameters)
    record = run_standard(opened, path, conditions, policy)
    summary = summarise(
        record,
        path_id=DETERMINISTIC_PATH_ID,
        opening_nav=opening_nav,
        beyond_range=None,
        policy=policy,
    )
    return DeterministicRun(cell, summary, record, opening_nav)


__all__ = [
    "LATTICE_FILE",
    "PARAMETER_FILE",
    "REGIME_FILE",
    "SEVERITY_LEVELS",
    "SHOCK_DIRECTIONS",
    "DeterministicRun",
    "ResolverFactory",
    "ScenarioDefinition",
    "ScenarioError",
    "StudyResolver",
    "direction_vector",
    "equity_premium",
    "factor_covariance",
    "factor_loadings",
    "first_market_inflow",
    "historical_moves",
    "library_shocks",
    "moves_at_severity",
    "node_moves",
    "policy_settings",
    "ramp_fractions",
    "run_deterministic",
    "scenario_design",
    "scenario_library",
    "scenario_model",
    "scenario_path",
    "scenario_paths",
    "sensitivity_parameters",
    "shock_innovations",
    "shock_severity",
]
