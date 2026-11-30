"""The rolling-horizon policy end to end through the event engine with the standard
components, in the plain and the reference settings.

Every run (``optimised_testing.check_run``): a financial status; the accounting identity
and the inventory identities hold after every state-changing position (the engine checks
them there to 1e-9); every solve optimal with its independent check of every constraint
within 1e-6; every executed action accepted unchanged by a fresh common validator and by
the contract handlers; after every new borrowing or draw the location covers the amount
secured; no liquidity failure with an unmet amount below 1e-5.

Properties: no lookahead over 1,000 perturbations of what follows a decision, with the
positive controls that later closes, a dealer default and a funding term each change the
decision of the day they are seen; rounded day-0 actions identical under permutation of the
variables and constraints; determinism in the process and across fresh processes; a solver
error and an exception raised while planning give non-financial statuses.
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
import multiprocessing
import os
import random
import subprocess
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor

import pytest
from funding_testing import conditions, funding_lattice
from optimised_testing import (
    SMALL_UNMET,
    StopAfter,
    StoppedError,
    check_run,
    generated_path,
    recording_policy,
    run_optimised,
    setting,
)

import marginbound.policies.optimised as optimised_module
from marginbound.counterparty.types import DealerDefault, DefaultSchedule
from marginbound.funding.regimes import FundingConditions
from marginbound.market.state import MarketState
from marginbound.policies.lexicographic import require_accepted, solve_plan
from marginbound.policies.optimised import (
    PlannedDecision,
    RollingHorizonSettings,
    round_decision,
)
from marginbound.policies.planning import planning_inputs
from marginbound.policies.plantypes import DayZeroDecision
from marginbound.policies.program import build_program
from marginbound.policies.solver import SolverOptions
from marginbound.simulation import PathRecord, PathStatus, compare_policies, run_standard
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


@pytest.mark.parametrize("row", [300, 303, 306])
def test_unwinds_before_a_coupon_are_executed_as_planned(row: int) -> None:
    """Generated paths under severe funding on which, from day 6, the plan values free
    notes ex-coupon ahead of a coupon on day 10: the plan unwinds only repo-pool
    collateral held at the decision, never units it delivers the same day, so every
    unwind it plans is executed and the path survives the term maturity of day 10."""
    record, policy = run_optimised("reference", "severe", generated_path("reference", row))
    check_run(record, policy, setting("reference").config)
    assert record.status is PathStatus.VALID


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
    path: Sequence[MarketState], first: int, factor: float, shift: Sequence[float]
) -> tuple[MarketState, ...]:
    """The path with every close from ``first`` on moved: the index by ``factor`` and each
    node by ``shift``."""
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


type Decided = dict[int, tuple[object, ...]]


def _decisions(policy_decisions: Sequence[PlannedDecision]) -> Decided:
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


LOOKAHEAD_SETTING = "reference"
LOOKAHEAD_ROWS = 4
"""Generated paths of the no-lookahead test."""
LOOKAHEAD_REGIMES = ("severe", "tightened")
"""Funding regimes of the perturbations of closes and defaults."""
NORMAL_POINT: Mapping[str, float | bool] = {
    "overnight_rollover": 1.0,
    "repo_haircut": 0.05,
    "uncommitted_availability": 1.0,
    "term_renewal": True,
    "ia_multiplier": 1.0,
    "standby_limit": 5.0,
}
"""The normal point of the funding lattice."""
TERM_CHANGES: tuple[tuple[str, float | bool], ...] = (
    ("overnight_rollover", 0.25),
    ("repo_haircut", 0.10),
    ("uncommitted_availability", 0.0),
    ("ia_multiplier", 1.5),
    ("term_renewal", False),
)
"""Single funding terms changed from the normal point, each notified on some day."""


def _lattice_conditions(change: tuple[str, float | bool] | None) -> FundingConditions:
    terms = dict(NORMAL_POINT)
    if change is not None:
        terms[change[0]] = change[1]
    return FundingConditions.from_lattice(
        funding_lattice(),
        setting(LOOKAHEAD_SETTING).config,
        overnight_rollover=float(terms["overnight_rollover"]),
        repo_haircut=float(terms["repo_haircut"]),
        uncommitted_availability=float(terms["uncommitted_availability"]),
        term_renewal=bool(terms["term_renewal"]),
        ia_multiplier=float(terms["ia_multiplier"]),
        standby_limit=float(terms["standby_limit"]),
    )


def _notified_day(change: tuple[str, float | bool]) -> int:
    """First day on which the funding notices of the changed point differ from those of
    the normal point."""
    normal, changed = _lattice_conditions(None), _lattice_conditions(change)
    for day in range(1, 31):
        if normal.notices(day) != changed.notices(day):
            return day
    raise AssertionError(f"{change} is never notified")


@dataclasses.dataclass(frozen=True)
class Perturbation:
    """One perturbation of what follows the decision of day ``t``: closes from ``t`` on
    (seen at ``t + 1``), a dealer default on ``t + 1``, or a funding term changed from the
    normal point and notified on ``t``. The run stops after ``last_day``."""

    k: int
    kind: str
    row: int
    regime: str
    t: int
    last_day: int
    factor: float = 1.0
    shift: tuple[float, ...] = ()
    dealer: str = ""
    change: tuple[str, float | bool] | None = None


def _perturbations(count: int, last: Mapping[tuple[int, str], int]) -> list[Perturbation]:
    """``count`` perturbations; ``last`` is the last decision day of each unperturbed run
    (the horizon, or the day of a liquidity failure), so that every perturbation can be
    seen at a decision of the unperturbed run."""
    rng = random.Random(20261130)
    nodes = len(generated_path(LOOKAHEAD_SETTING, 0)[0].node_rates)
    days = {change: _notified_day(change) for change in TERM_CHANGES}
    items: list[Perturbation] = []
    for k in range(count):
        row = (k // 5) % LOOKAHEAD_ROWS
        regime = LOOKAHEAD_REGIMES[(k // (5 * LOOKAHEAD_ROWS)) % len(LOOKAHEAD_REGIMES)]
        t = 1 + (k * 7) % max(last[(row, regime)] - 1, 1)
        kind = ("marks", "default", "marks", "default", "term")[k % 5]
        if kind == "marks":
            factor = math.exp(rng.gauss(0.0, 0.04))
            shift = tuple(rng.gauss(0.0, 0.003) for _ in range(nodes))
            items.append(Perturbation(k, kind, row, regime, t, t + 1, factor, shift))
        elif kind == "default":
            dealer = ("dealer_a", "dealer_b")[(k // 5) % 2]
            items.append(Perturbation(k, kind, row, regime, t, t + 1, dealer=dealer))
        else:
            change = TERM_CHANGES[(k // 5) % len(TERM_CHANGES)]
            day = days[change]
            items.append(Perturbation(k, kind, row, "normal_point", day, day, change=change))
    return items


def _run_perturbation(item: Perturbation) -> tuple[int, Decided]:
    """Decisions of the perturbed run, up to its last day, after checking how it ended."""
    path = generated_path(LOOKAHEAD_SETTING, item.row)
    if item.kind == "term":
        chosen = setting(LOOKAHEAD_SETTING)
        policy = recording_policy(chosen)
        record = run_standard(
            chosen.open(),
            path,
            _lattice_conditions(item.change),
            StopAfter(policy, item.last_day),
        )
    elif item.kind == "marks":
        moved = _perturbed_marks(path, item.t, item.factor, item.shift)
        record, policy = run_optimised(
            LOOKAHEAD_SETTING, item.regime, moved, last_day=item.last_day
        )
    else:
        schedule = DefaultSchedule((DealerDefault(item.dealer, item.t + 1),))
        record, policy = run_optimised(
            LOOKAHEAD_SETTING, item.regime, path, schedule, last_day=item.last_day
        )
    _stopped(record, item.last_day)
    assert record.failure is None or record.failure.day >= item.t
    return item.k, _decisions(policy.decisions)


def _base_decisions(key: tuple[int, str]) -> tuple[tuple[int, str], Decided]:
    row, regime = key
    path = generated_path(LOOKAHEAD_SETTING, row)
    if regime == "normal_point":
        chosen = setting(LOOKAHEAD_SETTING)
        policy = recording_policy(chosen)
        run_standard(chosen.open(), path, _lattice_conditions(None), policy)
        return key, _decisions(policy.decisions)
    _, recorded = run_optimised(LOOKAHEAD_SETTING, regime, path)
    return key, _decisions(recorded.decisions)


def test_no_lookahead_over_one_thousand_perturbations() -> None:
    """1,000 perturbations spread over four generated paths and two funding regimes (and
    the normal lattice point for the terms), each run up to the decision after which it
    could first be seen:

    * the closes from day ``t`` on (seen from the decision of ``t + 1``);
    * a dealer default on day ``t + 1`` (notified that day);
    * one funding term changed from the normal point (the overnight rollover, the repo
      haircut, the uncommitted availability, the independent-amount multiplier or the
      renewal of a term tranche), run to the day ``t`` its notice first differs.

    Every decision before the perturbation can be seen is bit-identical to the unperturbed
    one (actions, rounded actions, every value of the solution and the variant chosen).
    Positive controls: perturbed closes change the decision of ``t + 1`` on most
    perturbations; a default changes the decision of its day on many; a term notified on
    day ``t`` changes the decision of day ``t`` on every path for every term. The runs are
    spread over worker processes; each is a pure function of its perturbation."""
    keys = [(row, regime) for row in range(LOOKAHEAD_ROWS) for regime in LOOKAHEAD_REGIMES]
    keys += [(row, "normal_point") for row in range(LOOKAHEAD_ROWS)]
    workers = max(1, min(8, os.cpu_count() or 1))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        base = dict(pool.map(_base_decisions, keys))
        items = _perturbations(1000, {key: max(decided) for key, decided in base.items()})
        results = dict(pool.map(_run_perturbation, items, chunksize=8))
    compared = 0
    seen = {"marks": [0, 0], "default": [0, 0], "term": [0, 0]}
    changed_terms: dict[tuple[str, float | bool], int] = {}
    for item in items:
        decided, reference = results[item.k], base[(item.row, item.regime)]
        visible = item.t if item.kind == "term" else item.t + 1
        for day in range(1, visible):
            assert decided[day] == reference[day], (item, day)
            compared += 1
        if visible in decided and visible in reference:
            seen[item.kind][0] += 1
            differs = decided[visible] != reference[visible]
            seen[item.kind][1] += differs
            if item.kind == "term" and item.change is not None:
                assert differs, item
                changed_terms[item.change] = changed_terms.get(item.change, 0) + 1
    assert len(items) >= 1000
    assert compared >= 10_000
    assert seen["marks"][1] >= 0.9 * seen["marks"][0]
    assert seen["default"][1] >= 0.5 * seen["default"][0]
    assert seen["term"][0] >= 150
    assert set(changed_terms) == set(TERM_CHANGES)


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


@pytest.mark.parametrize("error", [RuntimeError, AttributeError], ids=lambda e: e.__name__)
def test_an_exception_while_planning_mid_path_is_a_computational_status(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    """An exception the planning code does not declare, raised at the decision of day 6 of
    a generated path under severe funding: the path ends there with
    ``computational_error`` and no failure record, the five earlier decisions taken; a
    comparison of several policies on the same path runs every policy to its status."""
    original = planning_inputs

    def faulty(observation: object, *args: object, **kwargs: object) -> object:
        if getattr(observation, "day", None) == 6:
            raise error("injected")
        return original(observation, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(optimised_module, "planning_inputs", faulty)
    path = generated_path("reference", 1)
    record, policy = run_optimised("reference", "severe", path)
    assert record.status is PathStatus.COMPUTATIONAL_ERROR
    assert record.failure is None
    assert record.error is not None and record.error.day == 6
    assert error.__name__ in record.error.message
    assert len(policy.decisions) == 5
    chosen = setting("reference")
    comparison = compare_policies(
        chosen.config,
        chosen.parameters,
        path,
        conditions("severe", chosen.config),
        ("waterfall", "rolling_horizon"),
    )
    assert comparison.records["rolling_horizon"].status is PathStatus.COMPUTATIONAL_ERROR
    assert comparison.records["waterfall"].status in (
        PathStatus.VALID,
        PathStatus.LIQUIDITY_FAILURE,
    )
