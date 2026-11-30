"""The rolling-horizon policy: the linear program of the planning days, solved at every
decision, of which only planning day 0 is executed.

At each decision the policy

1. derives the planning inputs from the observation alone (``planning.planning_inputs``),
   under the forecasting rules common to every policy that looks ahead;
2. builds the program (``program.build_program``) for every day-0 coverage variant: the
   base variant, in which a deficit below the call threshold at a draw location is left
   uncured, and each set of such locations that free eligible Treasuries can cure jointly
   (``program.jointly_curable``); solves each by sequential cold solves
   (``lexicographic.solve_lexicographic``), accepting a solution only after the
   independent check of every constraint; and keeps the variant that is best
   lexicographically, stage by stage, beyond the hold tolerance of each stage (the
   earlier variant on a tie);
3. reads the day-0 decisions of that solution and rounds them on the grid towards
   feasibility: sales, unwinds, substitutions out, borrowing and draws down; pledges,
   substitutions in and cash delivered against a deficit up, subject to the free
   inventory left by the sales. Amounts are rounded on ``ROUNDING_GRID`` USD millions and
   quantities on the grid of their line (``quantity_grid_steps``: ``ROUNDING_GRID`` units
   for a note, a grid worth ``ROUNDING_GRID`` for the equity unit). Values at or below
   ``ACTION_FLOOR`` are solver noise and are not acted on. The day-0 rows of the program
   already carry the ``CUSHION``;
4. proposes the actions to the common validator in event order, each validated after
   those before it and clipped to every contractual bound it exceeds by at most the clip
   tolerance (a larger excess is a rejection, recorded and omitted):

   * at each location, the pledge of the securities the program moves there; where a
     deficit is called, the pledge is the election of the coverage-deficit rule and the
     program's own split is executed unchanged: the securities elected are the deficit
     less the cash the program delivers against it, the cash part follows at the cash
     deadline, and securities pledged beyond the securities part are delivered as the
     collateral of the borrowing or draw made at that location the same day;
   * the substitution of repo collateral, then new borrowing (repo pool) and the standby
     draw (standby pool);
   * unwinds of repo collateral, then sales of free securities;
5. applies the post-decision rules common to every policy: no repayment of principal the
   lender rolls (only amounts not rolled are repaid, as the obligations the lender
   notifies), and a release request for the excess above 2% of each location's
   requirement at the more conservative of today's terms and any change notified for the
   next business day (the rule policies' ``release_excess``), its quantities and cash
   rounded down on the grid like every other executed action.

Planned unmet amounts are never executed. Inputs the program cannot value, a program
that cannot be built, or a solve that is not optimal or fails its independent check
raise a ``PlanningError``, an ``OptimiserError``: the path gets ``optimiser_error``. Any
other exception raised while planning is a failure to compute, raised as a
``PlanComputationError``, a ``ComputationalError``: the path gets
``computational_error``. Either way the status is not financial. Whether the fund fails
is decided only by the event engine at a deadline.

The policy is a pure function of the observation, the configuration, the margin-forecast
model and its settings. It keeps the record of every decision it takes for reporting; the
record never enters a later decision. Amounts are USD millions; quantities are line units.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from types import MappingProxyType
from typing import ClassVar, Final

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.schema import FundConfig, RoundingDirection
from marginbound.funding.actions import (
    ReleaseIndependentAmount,
    ReleaseRepo,
    ReleaseStandby,
    SecurityQuantity,
    Sell,
    Unwind,
    borrow,
    draw_standby,
    location_of,
    pledge,
    release,
    substitute,
)
from marginbound.institution.inventory import FREE, REPO_POOL, STANDBY_POOL, Location
from marginbound.policies.forecast import UncommittedForecast
from marginbound.policies.lexicographic import (
    LexicographicRun,
    require_accepted,
    solve_lexicographic,
)
from marginbound.policies.marginforecast import FULL_SAMPLE, MarginForecastModel
from marginbound.policies.planning import PlanningSettings, planning_inputs
from marginbound.policies.plantypes import (
    CUSHION,
    GRID_STEPS,
    HOLD_ABSOLUTE,
    MARGIN_QUANTILE,
    PLANNING_DAYS,
    DayZeroCoverage,
    DayZeroDecision,
    ObjectiveSense,
    PlanningInputs,
    PlanSolution,
    cure_candidates,
    day_zero_modes,
    hold_tolerance,
    location_token,
    quantity_grid_steps,
    round_to_grid,
)
from marginbound.policies.program import build_program, jointly_curable
from marginbound.policies.rules import DecisionDraft, WaterfallPolicy
from marginbound.policies.solver import DEFAULT_OPTIONS, SolverOptions
from marginbound.policies.validator import (
    ActionValidator,
    DecisionValidation,
    ValidatedAction,
)
from marginbound.simulation.errors import ComputationalError, SimulationError
from marginbound.simulation.plain import PlainValue
from marginbound.simulation.policy import Action, Observation

__all__ = [
    "ACTION_FLOOR",
    "ROLLING_HORIZON",
    "PlanComputationError",
    "PlanVariant",
    "PlannedDecision",
    "RollingHorizonPolicy",
    "RollingHorizonSettings",
    "RoundedDecision",
    "better_solution",
    "cure_variants",
    "day_zero_actions",
    "round_decision",
    "rounded_release",
]

ROLLING_HORIZON: Final = "rolling_horizon"
"""Name of the rolling-horizon policy among the standard policies."""
ACTION_FLOOR: Final = 1e-9
"""Day-0 values at or below this, USD millions or line units, are solver noise and are not
acted on; well inside the solver's feasibility tolerance."""

_DOWN: Final = RoundingDirection.DOWN
_UP: Final = RoundingDirection.UP

type ReleaseAction = ReleaseRepo | ReleaseStandby | ReleaseIndependentAmount


class PlanComputationError(ComputationalError):
    """Raised when computing a plan fails for a reason other than its inputs, its program
    or its solve: an exception the planning code does not declare. The path gets
    ``computational_error``."""


@dataclass(frozen=True, slots=True)
class RollingHorizonSettings:
    """Declared choices of the rolling-horizon policy.

    Attributes:
        planning_days: Planning length, the decision day included (5; sensitivities 3
            and 10), truncated at the horizon.
        uncommitted_forecast: Rollover of uncommitted funding after today: as notified
            today, or the sensitivity of no rollover beyond today.
        margin_quantile: Quantile of the cumulative net margin flow (0.95; sensitivities
            0.50 and 0.99).
        covariance_regime: Covariance regime of the margin forecast: the full sample in
            every scenario, or a scenario's own regime as the declared sensitivity.
        solver: Options of every solve.

    Raises:
        PlanningInputError: If a forecasting choice is invalid.
    """

    planning_days: int = PLANNING_DAYS
    uncommitted_forecast: UncommittedForecast = UncommittedForecast.AS_TODAY
    margin_quantile: float = MARGIN_QUANTILE
    covariance_regime: str = FULL_SAMPLE
    solver: SolverOptions = DEFAULT_OPTIONS

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "uncommitted_forecast", UncommittedForecast(self.uncommitted_forecast)
        )
        self.planning()

    def planning(self) -> PlanningSettings:
        """The forecasting choices of the planning inputs."""
        return PlanningSettings(
            uncommitted_forecast=self.uncommitted_forecast,
            margin_quantile=self.margin_quantile,
            planning_days=self.planning_days,
        )

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "planning_days": self.planning_days,
            "uncommitted_forecast": self.uncommitted_forecast.value,
            "margin_quantile": self.margin_quantile,
            "covariance_regime": self.covariance_regime,
            "solver": dict(self.solver.as_record()),
        }


@dataclass(frozen=True, slots=True)
class PlanVariant:
    """One day-0 coverage variant solved at a decision.

    Attributes:
        cure: Locations whose deficit below the call threshold the variant cures today.
        modes: Day-0 coverage mode of every location.
        solution: The accepted solution.
        seconds: Wall-clock time of the stage solves.
        solves: Stages solved, those of a repeat with refined tolerances included.
        diagnostics: Plain-data diagnostics of the lexicographic solve
            (``LexicographicRun.diagnostics``): every stage solve with its status and
            iterations, the reconciliation gap of every stage, the largest residual of
            every stage's point and of the final point, the options and any first attempt.
    """

    cure: tuple[Location, ...]
    modes: Mapping[Location, DayZeroCoverage]
    solution: PlanSolution
    seconds: float
    solves: int
    diagnostics: Mapping[str, PlainValue] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))

    @classmethod
    def from_run(
        cls,
        cure: tuple[Location, ...],
        modes: Mapping[Location, DayZeroCoverage],
        run: LexicographicRun,
    ) -> PlanVariant:
        """The variant of an accepted lexicographic solve.

        Raises:
            SolverError: If the solve is not accepted.
        """
        solution = require_accepted(run.solution)
        return cls(cure, modes, solution, run.seconds, run.solves, run.diagnostics())


@dataclass(frozen=True, slots=True)
class RoundedDecision:
    """Day-0 decisions as executed: rounded on the grid towards feasibility.

    Attributes:
        pledges: Quantity pledged by ``(location, line)``, line units.
        sales: Free quantity sold by line.
        unwinds: Repo-pool quantity unwound by line.
        substitute_in: Quantity delivered to the repo pool by substitution, by line.
        substitute_out: Quantity released from the repo pool by substitution, by line.
        cash_delivered: Cash the program delivers against the deficit called at a
            location, USD millions; paid by the engine at the cash deadline as the cash
            part of the deficit.
        borrow: New incremental borrowing, USD millions.
        draw: New standby draw, USD millions.
    """

    pledges: Mapping[tuple[Location, str], float]
    sales: Mapping[str, float]
    unwinds: Mapping[str, float]
    substitute_in: Mapping[str, float]
    substitute_out: Mapping[str, float]
    cash_delivered: Mapping[Location, float]
    borrow: float
    draw: float

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "pledges": [[location_token(loc), line, q] for (loc, line), q in self.pledges.items()],
            "sales": dict(self.sales),
            "unwinds": dict(self.unwinds),
            "substitute_in": dict(self.substitute_in),
            "substitute_out": dict(self.substitute_out),
            "cash_delivered": {location_token(k): v for k, v in self.cash_delivered.items()},
            "borrow": self.borrow,
            "draw": self.draw,
        }


@dataclass(frozen=True, slots=True)
class PlannedDecision:
    """Everything the policy computed at one decision.

    Attributes:
        day: Decision day.
        inputs: Planning inputs.
        variants: Every day-0 coverage variant solved, in the order solved.
        chosen: Index of the variant executed.
        decision: Day-0 decisions of its solution, before rounding.
        rounded: Day-0 decisions as executed.
        validation: The validation of every action proposed, in the order proposed.
        seconds: Wall-clock time of the whole decision.
    """

    day: int
    inputs: PlanningInputs
    variants: tuple[PlanVariant, ...]
    chosen: int
    decision: DayZeroDecision
    rounded: RoundedDecision
    validation: DecisionValidation
    seconds: float = field(compare=False)

    @property
    def solution(self) -> PlanSolution:
        """Solution of the variant executed."""
        return self.variants[self.chosen].solution

    @property
    def actions(self) -> tuple[Action, ...]:
        """Accepted actions in their executed form, in the order proposed."""
        return self.validation.accepted

    @property
    def solve_seconds(self) -> float:
        """Wall-clock time of every stage solve of the decision."""
        return math.fsum(v.seconds for v in self.variants)

    @property
    def planned_shortfall(self) -> Mapping[str, float]:
        """What the plan cannot meet today, by class or ``cover:`` location token: the
        day-0 unmet amount less the cushion by which the program raised the amount due,
        where that exceeds the absolute hold tolerance. Smaller unmet amounts are left by
        the stage tolerances inside the cushion and are not a shortfall."""
        items: dict[str, float] = {}
        for kind, amount in self.decision.unmet.items():
            if amount - CUSHION > HOLD_ABSOLUTE:
                items[kind.value] = amount - CUSHION
        for location, amount in self.decision.unmet_cover.items():
            if amount - CUSHION > HOLD_ABSOLUTE:
                items[f"cover:{location_token(location)}"] = amount - CUSHION
        return MappingProxyType(items)

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form, without the planning inputs."""
        return {
            "day": self.day,
            "variants": [
                {
                    "cure": [location_token(loc) for loc in v.cure],
                    "solution": v.solution.as_record(),
                    "seconds": v.seconds,
                    "solves": v.solves,
                    "solve": dict(v.diagnostics),
                }
                for v in self.variants
            ],
            "chosen": self.chosen,
            "decision": self.decision.as_record(),
            "rounded": self.rounded.as_record(),
            "validation": self.validation.as_record(),
            "planned_shortfall": dict(self.planned_shortfall),
            "seconds": self.seconds,
        }


# Variants -------------------------------------------------------------------------------


def cure_variants(inputs: PlanningInputs) -> tuple[tuple[Location, ...], ...]:
    """Sets of locations cured today in the variants of a decision: none first, then every
    non-empty set of cure candidates the free eligible Treasuries can cure jointly, smaller
    sets first, each in location order."""
    candidates = cure_candidates(inputs)
    variants: list[tuple[Location, ...]] = [()]
    for size in range(1, len(candidates) + 1):
        for chosen in combinations(candidates, size):
            if jointly_curable(inputs, chosen):
                variants.append(chosen)
    return tuple(variants)


def better_solution(
    candidate: PlanSolution, incumbent: PlanSolution, senses: Mapping[str, ObjectiveSense]
) -> bool:
    """Whether ``candidate`` is lexicographically better than ``incumbent``: at the first
    stage, in solve order, where the two differ by more than the hold tolerance of the
    incumbent's value, the candidate's value is the better one."""
    for stage, sense in senses.items():
        a, b = candidate.stage_values[stage], incumbent.stage_values[stage]
        tolerance = hold_tolerance(b)
        if abs(a - b) <= tolerance:
            continue
        return a < b if sense is ObjectiveSense.MINIMISE else a > b
    return False


# Rounding -------------------------------------------------------------------------------


def _rounded(value: float, direction: RoundingDirection, steps: int = GRID_STEPS) -> float:
    if not value > ACTION_FLOOR:
        return 0.0
    return round_to_grid(value, direction, steps)


def _grids(inputs: PlanningInputs) -> Mapping[str, int]:
    """Quantity grid of every line at the decision's last close."""
    return {
        line: quantity_grid_steps(price)
        for line, price in zip(inputs.securities, inputs.prices, strict=True)
    }


def _positive(items: Iterable[tuple[str, float]]) -> Mapping[str, float]:
    return MappingProxyType({key: value for key, value in items if value > 0.0})


def round_decision(
    inputs: PlanningInputs, decision: DayZeroDecision, free: Mapping[str, float]
) -> RoundedDecision:
    """Day-0 decisions rounded on the grid towards feasibility.

    Sales, unwinds, substitutions out, borrowing and draws are rounded down; cash
    delivered against a deficit up; substitutions in and pledges up, subject to the free
    quantity left by the sales. Unwinds and substitutions out are taken from the repo-pool
    quantity held at the decision, as the program's ``unwind_source`` rows require. Amounts
    are rounded on ``ROUNDING_GRID`` and quantities on
    the grid of their line (``quantity_grid_steps``). Deliveries of a line are allocated in
    declared order (substitutions in, then pledges by location); where the free quantity
    does not allow every delivery of the line to be rounded up, each keeps at least its
    unrounded quantity (the program's deliveries fit the free quantity) and the rest of the
    line is rounded up in order.

    Args:
        inputs: Planning inputs of the decision.
        decision: Day-0 decisions of the solution.
        free: Free quantity of each line available at the decision.
    """
    grid = _grids(inputs)
    sales = {
        line: _rounded(decision.sales.get(line, 0.0), _DOWN, grid[line])
        for line in inputs.securities
    }
    sales = {line: min(q, max(free.get(line, 0.0), 0.0)) for line, q in sales.items()}
    remaining = {line: max(free.get(line, 0.0) - sales[line], 0.0) for line in inputs.securities}
    unwinds: dict[str, float] = {}
    pooled: dict[str, float] = {}
    pool = inputs.location_index(REPO_POOL) if inputs.has_location(REPO_POOL) else None
    for i, line in enumerate(inputs.treasuries):
        held = inputs.pledged_quantity[i][pool] if pool is not None else 0.0
        unwinds[line] = min(_rounded(decision.unwinds.get(line, 0.0), _DOWN, grid[line]), held)
        pooled[line] = max(held - unwinds[line], 0.0)
    out = {
        line: min(_rounded(decision.substitute_out.get(line, 0.0), _DOWN, grid[line]), pooled[line])
        for line in inputs.treasuries
    }
    into: dict[str, float] = {}
    pledges: dict[tuple[Location, str], float] = {}
    for line in inputs.securities:
        deliveries: list[tuple[Location | None, float]] = []
        if line in inputs.treasuries:
            deliveries.append((None, decision.substitute_in.get(line, 0.0)))
        deliveries.extend(
            (location, decision.pledges.get((location, line), 0.0)) for location in inputs.locations
        )
        raw = [value if value > ACTION_FLOOR else 0.0 for _, value in deliveries]
        for k, (location, _) in enumerate(deliveries):
            later = math.fsum(raw[k + 1 :])
            quantity = min(_rounded(raw[k], _UP, grid[line]), max(remaining[line] - later, raw[k]))
            quantity = min(quantity, remaining[line])
            remaining[line] -= quantity
            if location is None:
                into[line] = quantity
            elif quantity > 0.0:
                pledges[(location, line)] = quantity
    cash = {
        location: _rounded(decision.cash_delivered.get(location, 0.0), _UP)
        for location in inputs.locations
    }
    return RoundedDecision(
        pledges=MappingProxyType(pledges),
        sales=_positive(sales.items()),
        unwinds=_positive(unwinds.items()),
        substitute_in=_positive(into.items()),
        substitute_out=_positive(out.items()),
        cash_delivered=MappingProxyType({k: v for k, v in cash.items() if v > 0.0}),
        borrow=_rounded(decision.borrow, _DOWN),
        draw=_rounded(decision.draw, _DOWN),
    )


# Actions --------------------------------------------------------------------------------


def _split(
    quantities: Sequence[tuple[str, float]],
    unit_values: Mapping[str, float],
    value: float,
    grid: Mapping[str, int],
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """The quantities whose value at ``unit_values`` first reaches ``value``, in order,
    each rounded up on the grid of its line within its quantity, and the rest."""
    first: list[tuple[str, float]] = []
    rest: list[tuple[str, float]] = []
    remaining = value
    for line, quantity in quantities:
        unit = unit_values[line]
        take = 0.0
        if remaining > ACTION_FLOOR and unit > 0.0:
            take = min(round_to_grid(remaining / unit, _UP, grid[line]), quantity)
            remaining -= take * unit
        if take > 0.0:
            first.append((line, take))
        if quantity - take > ACTION_FLOOR:
            rest.append((line, quantity - take))
    return first, rest


def day_zero_actions(
    inputs: PlanningInputs, rounded: RoundedDecision, deficit_cash: Mapping[Location, float]
) -> tuple[Action, ...]:
    """Actions executing the rounded day-0 decisions, in the order they are validated.

    At each location in turn: the pledge of the securities moved there; at the repo pool
    then the substitution and new borrowing, at the standby pool the draw. Where a deficit
    is called and the location also secures new borrowing or a draw, the pledge is split:
    the securities elected are worth the deficit called less the cash the program delivers
    against it, valued at the day-0 haircuts of the location, and the remainder is
    delivered as the collateral of the borrowing or draw. Then unwinds and sales.

    Args:
        inputs: Planning inputs of the decision.
        rounded: Rounded day-0 decisions.
        deficit_cash: Cash obligation of the deficit called today at each location.
    """
    actions: list[Action] = []
    substitution_in = list(rounded.substitute_in.items())
    substitution_out = list(rounded.substitute_out.items())
    if substitution_in and not substitution_out:
        substitution_in, extra = [], substitution_in
    else:
        extra = []
    for j, location in enumerate(inputs.locations):
        moved: dict[str, float] = {}
        for line in inputs.securities:
            quantity = rounded.pledges.get((location, line), 0.0)
            if location == REPO_POOL:
                quantity += dict(extra).get(line, 0.0)
            if quantity > 0.0:
                moved[line] = quantity
        quantities = list(moved.items())
        new_money = (
            rounded.borrow
            if location == REPO_POOL
            else rounded.draw
            if location == STANDBY_POOL
            else 0.0
        )
        elected: list[tuple[str, float]] = quantities
        collateral: list[tuple[str, float]] = []
        if inputs.called[j] and new_money > 0.0:
            cash = rounded.cash_delivered.get(location, 0.0)
            part = max(deficit_cash.get(location, 0.0) - cash, 0.0)
            values = {line: inputs.unit_collateral_value(line, location, 0) for line in moved}
            elected, collateral = _split(quantities, values, part, _grids(inputs))
        if elected:
            actions.append(pledge(location, elected))
        if location == REPO_POOL:
            if substitution_in and substitution_out:
                actions.append(substitute(substitution_in, substitution_out))
            if rounded.borrow > 0.0:
                actions.append(borrow(rounded.borrow, collateral))
        elif location == STANDBY_POOL and rounded.draw > 0.0:
            actions.append(draw_standby(rounded.draw, collateral))
    actions.extend(Unwind(line, q) for line, q in rounded.unwinds.items())
    actions.extend(Sell(line, q) for line, q in rounded.sales.items())
    return tuple(actions)


def rounded_release(action: ReleaseAction, grid: Mapping[str, int]) -> ReleaseAction | None:
    """A release with every quantity rounded down on the grid of its line and the cash
    rounded down on ``ROUNDING_GRID``, items that round to zero left out; None when
    nothing is left.

    Args:
        action: The release proposed.
        grid: Grid points per unit of each line (``quantity_grid_steps``).
    """
    items = tuple(
        SecurityQuantity(item.line, quantity)
        for item in action.securities
        if (quantity := _rounded(item.quantity, _DOWN, grid[item.line])) > 0.0
    )
    cash = _rounded(action.cash, _DOWN)
    if not items and cash <= 0.0:
        return None
    return release(location_of(action), items, cash)


class _RecordingDraft(DecisionDraft):
    """A decision draft that records the validation of every proposal; releases are
    rounded down on the grid before they are proposed (``rounded_release``), once
    ``grid`` is set."""

    def __init__(self, validator: ActionValidator, observation: Observation) -> None:
        super().__init__(validator, observation)
        self.entries: list[ValidatedAction] = []
        self.grid: Mapping[str, int] | None = None

    def propose(self, action: Action) -> bool:
        if self.grid is not None and isinstance(
            action, ReleaseRepo | ReleaseStandby | ReleaseIndependentAmount
        ):
            rounded = rounded_release(action, self.grid)
            if rounded is None:
                return False
            action = rounded
        checked = self.validator.check_action(action, self.view)
        self.entries.append(
            ValidatedAction(
                len(self.entries), action, checked.validation, checked.executed, checked.clips
            )
        )
        if checked.accepted:
            self.actions.append(checked.executed)
        return checked.accepted


# Policy ---------------------------------------------------------------------------------


class RollingHorizonPolicy:
    """The rolling-horizon linear program as a decision policy.

    Args:
        config: The fund configuration.
        margin_model: Variation-margin forecast model, holding the covariance of the
            forecast (the full sample, or a scenario's own as the declared sensitivity).
        settings: Declared choices; the reference choices when omitted.
        validator: The common validator; the contract rules of ``config`` when omitted.
    """

    name: ClassVar[str] = ROLLING_HORIZON

    def __init__(
        self,
        config: FundConfig,
        margin_model: MarginForecastModel,
        settings: RollingHorizonSettings | None = None,
        validator: ActionValidator | None = None,
    ) -> None:
        self.config = config
        self.margin_model = margin_model
        self.settings = RollingHorizonSettings() if settings is None else settings
        self.validator = ActionValidator(config) if validator is None else validator
        self._planning = self.settings.planning()
        self._post_decision = WaterfallPolicy(config, self.validator)
        self._decisions: list[PlannedDecision] = []

    @classmethod
    def from_parameters(
        cls,
        config: FundConfig,
        parameters: ParameterFile,
        settings: RollingHorizonSettings | None = None,
        validator: ActionValidator | None = None,
    ) -> RollingHorizonPolicy:
        """The policy of a configuration, its margin forecast built from the parameter
        file with the covariance regime of the settings.

        Raises:
            PlanningInputError: If the regime is unknown or the instruments cannot be built.
        """
        chosen = RollingHorizonSettings() if settings is None else settings
        model = MarginForecastModel.from_parameters(
            config, parameters, regime=chosen.covariance_regime
        )
        return cls(config, model, chosen, validator)

    @property
    def decisions(self) -> tuple[PlannedDecision, ...]:
        """Every decision taken, in order."""
        return tuple(self._decisions)

    def decide(self, observation: Observation) -> tuple[Action, ...]:
        """Accepted actions of today's plan, in their executed form.

        Raises:
            PlanningError: If the plan cannot be accepted (``optimiser_error``).
            PlanComputationError: If the plan cannot be computed (``computational_error``).
        """
        planned = self.plan(observation)
        self._decisions.append(planned)
        return planned.actions

    def plan(self, observation: Observation) -> PlannedDecision:
        """Today's plan and the actions executing its planning day 0, as a pure function
        of the observation.

        Raises:
            PlanningError: If the inputs cannot be valued, the program cannot be built or a
                solve is not accepted (``optimiser_error``).
            PlanComputationError: For any other exception raised while planning
                (``computational_error``).
        """
        started = time.perf_counter()
        try:
            return self._plan(observation, started)
        except SimulationError:
            raise
        except Exception as error:
            raise PlanComputationError(
                f"the plan of day {observation.day} cannot be computed: "
                f"{type(error).__name__}: {error}"
            ) from error

    def _plan(self, observation: Observation, started: float) -> PlannedDecision:
        draft = _RecordingDraft(self.validator, observation)
        view = draft.view
        inputs = planning_inputs(
            observation,
            self.config,
            view,
            margin_model=self.margin_model,
            settings=self._planning,
        )
        variants: list[PlanVariant] = []
        chosen = 0
        for cure in cure_variants(inputs):
            modes = day_zero_modes(inputs, cure)
            program = build_program(inputs, modes)
            run = solve_lexicographic(program, self.settings.solver)
            variant = PlanVariant.from_run(cure, modes, run)
            solution = variant.solution
            senses = {stage: program.objective(stage).sense for stage in program.stage_names}
            if variants and better_solution(solution, variants[chosen].solution, senses):
                chosen = len(variants)
            variants.append(variant)
        decision = DayZeroDecision.from_values(inputs, variants[chosen].solution.values)
        free = {line: view.available(line, FREE) for line in inputs.securities}
        rounded = round_decision(inputs, decision, free)
        deficits = {loc: view.deficit_cash_due(loc) for loc in inputs.locations}
        for action in day_zero_actions(inputs, rounded, deficits):
            draft.propose(action)
        draft.grid = _grids(inputs)
        self._post_decision.release_excess(draft)
        validation = DecisionValidation(observation.day, tuple(draft.entries))
        return PlannedDecision(
            day=observation.day,
            inputs=inputs,
            variants=tuple(variants),
            chosen=chosen,
            decision=decision,
            rounded=rounded,
            validation=validation,
            seconds=time.perf_counter() - started,
        )
