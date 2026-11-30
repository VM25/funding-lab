"""Shared helpers of the end-to-end tests of the rolling-horizon policy.

* ``setting`` gives the configuration, parameter file and opening of the plain or the
  reference setting (``funding_testing``).
* ``generated_path`` is one stochastic market path of the production stream, on the
  configuration's grid, under the full-sample covariance and the selected innovation law.
* ``RecordingRollingHorizon`` is the rolling-horizon policy keeping the observation of each
  decision beside its record of the decision; ``StopAfter`` wraps a policy and ends the
  path, with a computational status, at the decision after a given day.
* ``run_optimised`` runs one path with the standard components, optionally with a default
  schedule, and ``check_run`` asserts the properties every run must have: a financial
  status, the accounting identities at every position, every solve optimal with its
  independent check passed, every executed action accepted unchanged by a fresh common
  validator and by the contract handlers, new borrowing and draws covered by collateral
  once executed, every executed quantity and amount on its rounding grid (deliveries capped
  by the inventory left excepted), and no liquidity failure with an unmet amount below 1e-5.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "funding"))

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

from funding_testing import (
    conditions,
    flat,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    plain_parameters,
    reference_config,
    reference_parameters,
)

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.schema import FundConfig
from marginbound.counterparty.types import DefaultSchedule
from marginbound.funding.actions import (
    Borrow,
    DrawStandby,
    PledgeIndependentAmount,
    PledgeRepo,
    PledgeStandby,
    ReleaseIndependentAmount,
    ReleaseRepo,
    ReleaseStandby,
    SecurityQuantity,
    Sell,
    Substitute,
    Unwind,
)
from marginbound.institution.inventory import REPO_POOL
from marginbound.institution.opening import OpenedInstitution
from marginbound.market.paths import configured_market_model, market_states, simulate
from marginbound.market.state import MarketState
from marginbound.market.streams import PRODUCTION, PathBlock
from marginbound.policies.marginforecast import MarginForecastModel
from marginbound.policies.optimised import (
    PlannedDecision,
    RollingHorizonPolicy,
    RollingHorizonSettings,
)
from marginbound.policies.plantypes import (
    CHECK_TOLERANCE,
    GRID_STEPS,
    ROUNDING_GRID,
    SolveStatus,
    quantity_grid_steps,
)
from marginbound.policies.validator import VALIDATION_TOLERANCE, ActionValidator
from marginbound.simulation import (
    ComputationalError,
    PathRecord,
    PathStatus,
    Policy,
    run_standard,
    run_with_defaults,
)
from marginbound.simulation.policy import Action, Observation

__all__ = [
    "SMALL_UNMET",
    "RecordingRollingHorizon",
    "Setting",
    "StopAfter",
    "StoppedError",
    "check_run",
    "cut_from_pool",
    "generated_path",
    "off_grid",
    "recording_policy",
    "run_optimised",
    "setting",
]

SMALL_UNMET = 1e-5
"""No benchmark path may fail with an unmet amount below this, USD millions."""


@dataclass(frozen=True)
class Setting:
    """A configuration, its parameter file and a fresh opening."""

    name: str
    config: FundConfig
    parameters: ParameterFile

    def open(self) -> OpenedInstitution:
        """A freshly opened institution."""
        return open_plain_funding() if self.name == "plain" else open_reference_funding()


def setting(name: str) -> Setting:
    """The plain or the reference setting."""
    if name == "plain":
        return Setting(name, plain_config(), plain_parameters())
    return Setting(name, reference_config(), reference_parameters())


@cache
def generated_path(name: str, row: int) -> tuple[MarketState, ...]:
    """Market states of path ``row`` of the production stream of a setting."""
    chosen = setting(name)
    model = configured_market_model(chosen.config, chosen.parameters, "full")
    paths = simulate(model, PathBlock(PRODUCTION, row, 1))
    return market_states(model, paths, 0)


class RecordingRollingHorizon(RollingHorizonPolicy):
    """The rolling-horizon policy that keeps the observation of every decision."""

    def __init__(
        self,
        config: FundConfig,
        margin_model: MarginForecastModel,
        settings: RollingHorizonSettings | None = None,
        validator: ActionValidator | None = None,
    ) -> None:
        super().__init__(config, margin_model, settings, validator)
        self.observations: dict[int, Observation] = {}

    def decide(self, observation: Observation) -> tuple[Action, ...]:
        self.observations[observation.day] = observation
        return super().decide(observation)


class StoppedError(ComputationalError):
    """Raised by ``StopAfter`` to end a path once the decisions of interest are taken."""


class StopAfter:
    """A policy that ends the path at the decision after ``last_day``."""

    def __init__(self, policy: Policy, last_day: int) -> None:
        self.policy = policy
        self.last_day = last_day

    def decide(self, observation: Observation) -> Sequence[Action]:
        if observation.day > self.last_day:
            raise StoppedError(f"stopped after day {self.last_day}")
        return self.policy.decide(observation)


def recording_policy(
    chosen: Setting, settings: RollingHorizonSettings | None = None
) -> RecordingRollingHorizon:
    """A fresh recording rolling-horizon policy of a setting."""
    policy = RecordingRollingHorizon.from_parameters(chosen.config, chosen.parameters, settings)
    assert isinstance(policy, RecordingRollingHorizon)
    return policy


def run_optimised(
    name: str,
    regime: str,
    path: Sequence[MarketState] | None = None,
    schedule: DefaultSchedule | None = None,
    settings: RollingHorizonSettings | None = None,
    *,
    last_day: int | None = None,
) -> tuple[PathRecord, RecordingRollingHorizon]:
    """Run one path of a setting with the rolling-horizon policy and the standard
    components of a funding scenario (the flat path when ``path`` is None); with
    ``last_day``, the path is stopped at the decision after it."""
    chosen = setting(name)
    opened = chosen.open()
    states = tuple(path) if path is not None else flat(opened)
    policy = recording_policy(chosen, settings)
    run_policy: Policy = policy if last_day is None else StopAfter(policy, last_day)
    funding = conditions(regime, chosen.config)
    if schedule is None:
        return run_standard(opened, states, funding, run_policy), policy
    result = run_with_defaults(opened, states, funding, run_policy, schedule)
    return result.record, policy


_GRID_SLACK = 1e-6
"""Fraction of a grid step within which a value counts as on the grid: covers the last
bits of a difference of two grid values."""


def _on_grid(value: float, steps: int) -> bool:
    scaled = value * steps
    return abs(scaled - round(scaled)) <= max(_GRID_SLACK, 1e-12 * abs(scaled))


def off_grid(decision: PlannedDecision) -> list[tuple[str, str, float]]:
    """Executed quantities and amounts of a decision that are not on their rounding grid:
    amounts on ``ROUNDING_GRID`` USD millions, quantities on the grid of their line. A
    delivery (pledge or substitution in) of a line whose deliveries and sales use all of
    its free quantity at the decision is capped by the inventory and is not counted, nor is
    an unwind or substitution out of a line's whole repo-pool holding."""
    inputs = decision.inputs
    grid = {
        line: quantity_grid_steps(price)
        for line, price in zip(inputs.securities, inputs.prices, strict=True)
    }
    free = dict(zip(inputs.securities, inputs.free_quantity, strict=True))
    used: dict[str, float] = {}
    for action in decision.actions:
        delivered: tuple[SecurityQuantity, ...] = ()
        if isinstance(action, PledgeRepo | PledgeStandby | PledgeIndependentAmount):
            delivered = action.securities
        elif isinstance(action, Borrow | DrawStandby):
            delivered = action.collateral
        elif isinstance(action, Substitute):
            delivered = action.deliver
        elif isinstance(action, Sell):
            delivered = (SecurityQuantity(action.line, action.quantity),)
        for item in delivered:
            used[item.line] = used.get(item.line, 0.0) + item.quantity
    capped = {line for line, total in used.items() if abs(total - free[line]) <= 1e-9}
    pooled: dict[str, float] = {}
    if REPO_POOL in inputs.locations:
        j = inputs.location_index(REPO_POOL)
        pooled = {line: inputs.pledged_quantity[i][j] for i, line in enumerate(inputs.securities)}
    taken: dict[str, float] = {}
    for action in decision.actions:
        if isinstance(action, Unwind):
            taken[action.line] = taken.get(action.line, 0.0) + action.quantity
        elif isinstance(action, Substitute):
            for item in action.release:
                taken[item.line] = taken.get(item.line, 0.0) + item.quantity
    whole = {line for line, q in taken.items() if abs(q - pooled.get(line, math.nan)) <= 1e-9}
    found: list[tuple[str, str, float]] = []

    def check(kind: str, line: str | None, value: float) -> None:
        steps = GRID_STEPS if line is None else grid[line]
        if not _on_grid(value, steps):
            found.append((kind, line or "cash", value))

    for action in decision.actions:
        kind = action.kind
        if isinstance(action, Borrow | DrawStandby):
            check(kind, None, action.amount)
            for item in action.collateral:
                if item.line not in capped:
                    check(kind, item.line, item.quantity)
        elif isinstance(action, PledgeRepo | PledgeStandby | PledgeIndependentAmount):
            for item in action.securities:
                if item.line not in capped:
                    check(kind, item.line, item.quantity)
        elif isinstance(action, ReleaseRepo | ReleaseStandby | ReleaseIndependentAmount):
            check(kind, None, action.cash)
            for item in action.securities:
                check(kind, item.line, item.quantity)
        elif isinstance(action, Substitute):
            for item in action.deliver:
                if item.line not in capped:
                    check(kind, item.line, item.quantity)
            for item in action.release:
                if item.line not in whole:
                    check(kind, item.line, item.quantity)
        elif (isinstance(action, Unwind) and action.line not in whole) or (
            isinstance(action, Sell) and action.line not in capped
        ):
            check(kind, action.line, action.quantity)
    return found


def cut_from_pool(decision: PlannedDecision) -> list[tuple[str, str, float, float]]:
    """Unwinds and substitutions out of the plan that the executed decision does not carry
    out to within one grid step: the plan's choice must be executable from the repo-pool
    quantity held at the decision."""
    found: list[tuple[str, str, float, float]] = []
    pairs = (
        ("unwind", decision.decision.unwinds, decision.rounded.unwinds),
        ("substitute_out", decision.decision.substitute_out, decision.rounded.substitute_out),
    )
    for kind, planned, executed in pairs:
        for line, quantity in planned.items():
            done = executed.get(line, 0.0)
            if quantity - done > 1.5 * ROUNDING_GRID:
                found.append((kind, line, quantity, done))
    return found


def check_run(
    record: PathRecord, policy: RecordingRollingHorizon, config: FundConfig
) -> dict[str, int]:
    """Assert the properties of a run of the rolling-horizon policy; counts of what was
    checked."""
    assert record.status in (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE), record.error
    assert record.reconciliation_violations == 0
    assert record.reconciliation_runs > 0
    assert all(action.accepted for action in record.actions), [
        (a.day, a.kind, a.reason) for a in record.actions if not a.accepted
    ]
    if record.failure is not None:
        assert record.failure.unmet_amount >= SMALL_UNMET, record.failure
    counts = {"decisions": 0, "solves": 0, "actions": 0, "borrowings": 0}
    validator = ActionValidator(config)
    for decision in policy.decisions:
        counts["decisions"] += 1
        for variant in decision.variants:
            counts["solves"] += 1
            assert variant.solution.status is SolveStatus.OPTIMAL
            assert variant.solution.max_residual <= CHECK_TOLERANCE
        assert not decision.validation.rejected, [
            (e.action, e.validation.reason) for e in decision.validation.rejected
        ]
        assert not decision.validation.clips
        assert not off_grid(decision), (decision.day, off_grid(decision))
        assert not cut_from_pool(decision), (decision.day, cut_from_pool(decision))
        view = validator.view(policy.observations[decision.day])
        for action in decision.actions:
            checked = validator.check_action(action, view)
            assert checked.accepted, checked.validation.reason
            assert checked.executed == action and not checked.clips
            counts["actions"] += 1
            if isinstance(action, Borrow):
                counts["borrowings"] += 1
                surplus = view.repo_coverage(view.repo_haircut).surplus
                assert surplus >= -VALIDATION_TOLERANCE, surplus
            elif isinstance(action, DrawStandby):
                counts["borrowings"] += 1
                assert view.standby_coverage().surplus >= -VALIDATION_TOLERANCE
    executed = [a for a in record.actions if a.accepted]
    assert len(executed) == sum(len(d.actions) for d in policy.decisions)
    return counts
