"""The rolling-horizon policy end to end through the event engine with the standard
components, in the plain and the reference settings.

Every run (``optimised_testing.check_run``): a financial status; the accounting identity
and the inventory identities hold after every state-changing position (the engine checks
them there to 1e-9); every solve optimal with its independent check of every constraint
within 1e-6; every executed action accepted unchanged by a fresh common validator and by
the contract handlers; after every new borrowing or draw the location covers the amount
secured; no liquidity failure with an unmet amount below 1e-5.

Properties: no lookahead over 1,000 perturbations of what follows a decision; rounded
day-0 actions identical under permutation of the variables and constraints; determinism
in the process and across fresh processes; a solver error gives a computational status.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "funding"))

import dataclasses
import hashlib
import json
import math
import random
import subprocess
from collections.abc import Sequence

import pytest
from optimised_testing import (
    SMALL_UNMET,
    StoppedError,
    check_run,
    generated_path,
    run_optimised,
    setting,
)

from marginbound.counterparty.types import DealerDefault, DefaultSchedule
from marginbound.market.state import MarketState
from marginbound.policies.lexicographic import require_accepted, solve_plan
from marginbound.policies.optimised import (
    PlannedDecision,
    RollingHorizonSettings,
    round_decision,
)
from marginbound.policies.plantypes import DayZeroDecision
from marginbound.policies.program import build_program
from marginbound.policies.solver import SolverOptions
from marginbound.simulation import PathRecord, PathStatus
from marginbound.simulation.obligations import ObligationKind

ROOT = Path(__file__).resolve().parents[2]
REGIMES = ("normal", "tightened", "severe", "complete_withdrawal")
SETTINGS = ("plain", "reference")
DEFAULT_A = DefaultSchedule((DealerDefault("dealer_a", 8),))
DEFAULT_B = DefaultSchedule((DealerDefault("dealer_b", 12),))
GENERATED_ROWS = 5
"""Generated paths per setting, regime and default arm."""


def _schedule(default: str) -> DefaultSchedule | None:
    return {"none": None, "dealer_a": DEFAULT_A, "dealer_b": DEFAULT_B}[default]


# Flat path ------------------------------------------------------------------------------


@pytest.mark.parametrize("default", ["none", "dealer_a"])
@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("name", SETTINGS)
def test_flat_path(name: str, regime: str, default: str) -> None:
    """The thirty-day flat path: survival in the normal, tightened and severe regimes, with
    and without the default of dealer A on day 8; the complete withdrawal of overnight
    funding fails on day 5 at the overnight payment, as the contract terms imply."""
    record, policy = run_optimised(name, regime, schedule=_schedule(default))
    counts = check_run(record, policy, setting(name).config)
    if regime == "complete_withdrawal":
        assert record.status is PathStatus.LIQUIDITY_FAILURE
        assert record.failure is not None and record.failure.day == 5
        assert record.failure.kind is ObligationKind.OVERNIGHT_REPO
        assert counts["decisions"] == 5
    else:
        assert record.status is PathStatus.VALID
        assert counts["decisions"] == 30


# Generated paths --------------------------------------------------------------------------


@pytest.mark.parametrize("default", ["none", "dealer_b"])
@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("name", SETTINGS)
def test_generated_paths(name: str, regime: str, default: str) -> None:
    """Generated paths of the production stream (full-sample covariance, the selected
    innovation law): every run has the properties of every run."""
    totals = {"decisions": 0, "solves": 0, "actions": 0}
    for row in range(GENERATED_ROWS):
        path = generated_path(name, row)
        record, policy = run_optimised(name, regime, path, _schedule(default))
        counts = check_run(record, policy, setting(name).config)
        for key in totals:
            totals[key] += counts[key]
    assert totals["solves"] >= totals["decisions"] >= GENERATED_ROWS * 5
    assert totals["actions"] > 0


@pytest.mark.parametrize("regime", ("tightened", "severe"))
def test_stressed_generated_paths_borrow_and_draw_against_collateral(regime: str) -> None:
    """On stressed generated paths the plan borrows or draws; every new borrowing and draw
    leaves its location covered when executed (counted by ``check_run``)."""
    borrowings = 0
    for row in range(GENERATED_ROWS):
        record, policy = run_optimised("reference", regime, generated_path("reference", row))
        borrowings += check_run(record, policy, setting("reference").config)["borrowings"]
    assert borrowings > 0


# No lookahead -----------------------------------------------------------------------------


def _perturbed_marks(
    path: Sequence[MarketState], first: int, rng: random.Random
) -> tuple[MarketState, ...]:
    """The path with every close from ``first`` on moved: the index by a random factor and
    each node by a random shift."""
    factor = math.exp(rng.gauss(0.0, 0.04))
    shift = tuple(rng.gauss(0.0, 0.003) for _ in path[0].node_rates)
    moved: list[MarketState] = []
    for state in path:
        if state.day < first:
            moved.append(state)
            continue
        rates = tuple(r + d for r, d in zip(state.node_rates, shift, strict=True))
        moved.append(
            dataclasses.replace(state, equity_index=state.equity_index * factor, node_rates=rates)
        )
    return tuple(moved)


def _decisions(policy_decisions: Sequence[PlannedDecision]) -> dict[int, tuple[object, ...]]:
    return {
        d.day: (
            tuple(a.as_record() for a in d.actions),
            d.rounded.as_record(),
            tuple(sorted(d.solution.values.items())),
            d.chosen,
        )
        for d in policy_decisions
    }


def _stopped(record: PathRecord, last_day: int) -> None:
    """The run ended at the decision after ``last_day``, or earlier by a liquidity failure
    after the unperturbed decisions (whose path survives), or ran to the horizon."""
    if record.failure is not None:
        assert record.status is PathStatus.LIQUIDITY_FAILURE
        assert record.failure.unmet_amount >= SMALL_UNMET
        return
    if last_day >= record.horizon_days:
        assert record.status is PathStatus.VALID
        return
    assert record.status is PathStatus.COMPUTATIONAL_ERROR
    assert record.error is not None and record.error.error_type == StoppedError.__name__
    assert record.error.day == last_day + 1


def test_no_lookahead_over_one_thousand_perturbations() -> None:
    """1,000 perturbations of what follows the decision of day ``t`` (``t`` = 1 to 29 in
    turn) on a generated path under severe funding: the closes from day ``t`` on (seen
    from the decision of ``t + 1``), a dealer default from day ``t + 1``, or, for ``t``
    before the onset, the funding regime notified from day 5. Each perturbed path is run
    to the decision of ``t + 1``: every decision up to day ``t`` is bit-identical to the
    unperturbed one (actions, rounded actions, every value of the solution and the variant
    chosen). Positive control: perturbed closes visible at ``t + 1`` change that day's
    decision on most perturbations."""
    name, regime = "reference", "severe"
    path = generated_path(name, 0)
    _, base_policy = run_optimised(name, regime, path)
    base = _decisions(base_policy.decisions)
    _, normal_policy = run_optimised(name, "normal", path)
    normal = _decisions(normal_policy.decisions)
    rng = random.Random(20261130)
    perturbations = compared = changed = marks = 0
    for k in range(1000):
        t = 1 + k % 29
        kind = ("marks", "default", "regime")[k % 3]
        if kind == "regime" and t >= 5:
            kind = "marks"
        if kind == "marks":
            record, policy = run_optimised(
                name, regime, _perturbed_marks(path, t, rng), last_day=t + 1
            )
            reference = base
        elif kind == "default":
            dealer = ("dealer_a", "dealer_b")[k % 2]
            schedule = DefaultSchedule((DealerDefault(dealer, t + 1),))
            record, policy = run_optimised(name, regime, path, schedule, last_day=t)
            reference = base
        else:
            other = ("tightened", "complete_withdrawal")[k % 2]
            record, policy = run_optimised(name, other, path, last_day=t)
            reference = normal
        perturbations += 1
        decided = _decisions(policy.decisions)
        stop = t + 1 if kind == "marks" else t
        _stopped(record, stop)
        assert record.failure is None or record.failure.day > t
        for day in range(1, t + 1):
            assert decided[day] == reference[day], (k, kind, t, day)
            compared += 1
        if kind == "marks" and t + 1 in decided:
            marks += 1
            changed += decided[t + 1] != reference[t + 1]
    assert perturbations >= 1000
    assert compared >= 10_000
    assert changed >= 0.9 * marks


# Permutation --------------------------------------------------------------------------------


def _permuted_rounded(decision: PlannedDecision, rng: random.Random) -> object:
    variant = decision.variants[decision.chosen]
    program = build_program(decision.inputs, variant.modes)
    columns = list(range(len(program.variables)))
    rows = list(range(len(program.constraints)))
    rng.shuffle(columns)
    rng.shuffle(rows)
    solution = require_accepted(solve_plan(program.permuted(columns, rows)))
    day0 = DayZeroDecision.from_values(decision.inputs, solution.values)
    free = dict(zip(decision.inputs.securities, decision.inputs.free_quantity, strict=True))
    return round_decision(decision.inputs, day0, free)


def test_rounded_actions_are_invariant_to_permutation() -> None:
    """Every decision of four runs (the severe flat path, two generated paths under severe
    and tightened funding, one under the complete withdrawal), re-solved twice with its
    variables and constraints in random orders: the rounded day-0 actions are identical."""
    rng = random.Random(7)
    runs = [
        run_optimised("reference", "severe"),
        run_optimised("reference", "severe", generated_path("reference", 1)),
        run_optimised("reference", "tightened", generated_path("reference", 2)),
        run_optimised("plain", "complete_withdrawal", generated_path("plain", 3)),
    ]
    compared = 0
    for _, policy in runs:
        for decision in policy.decisions:
            for _ in range(2):
                assert _permuted_rounded(decision, rng) == decision.rounded, decision.day
                compared += 1
    assert compared >= 150


# Determinism --------------------------------------------------------------------------------


def _digest(record: PathRecord) -> str:
    content = {
        "status": record.status.value,
        "actions": [a.action for a in record.actions],
        "daily": [(d.day, d.free_cash.hex(), d.nav.hex()) for d in record.daily],
        "failure": None if record.failure is None else record.failure.unmet_amount.hex(),
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=repr).encode()).hexdigest()


_SCRIPT = """
import sys
sys.path.insert(0, {tests!r})
from optimised_testing import generated_path, run_optimised
from test_simulation_optimised_paths import _digest
record, _ = run_optimised("reference", "severe", generated_path("reference", 4))
print(_digest(record))
"""


def test_runs_are_deterministic_in_the_process_and_across_processes() -> None:
    path = generated_path("reference", 4)
    first, _ = run_optimised("reference", "severe", path)
    second, _ = run_optimised("reference", "severe", path)
    assert first.actions == second.actions and first.daily == second.daily
    digest = _digest(first)
    script = _SCRIPT.format(tests=str(Path(__file__).resolve().parent))
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip().splitlines()[-1] == digest


# Errors -------------------------------------------------------------------------------------


def test_an_injected_solver_error_is_a_computational_status_on_a_generated_path() -> None:
    """A generated path under severe funding with the default of dealer A on day 8 and the
    solver's iteration limit set to zero: the path's status is ``optimiser_error`` with no
    failure record; the same path without the injected error has a financial status."""
    path = generated_path("reference", 1)
    settings = RollingHorizonSettings(solver=SolverOptions(iteration_limit=0))
    record, _ = run_optimised("reference", "severe", path, DEFAULT_A, settings)
    assert record.status is PathStatus.OPTIMISER_ERROR
    assert record.failure is None
    clean, policy = run_optimised("reference", "severe", path, DEFAULT_A)
    check_run(clean, policy, setting("reference").config)
