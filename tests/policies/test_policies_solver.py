"""Tests of the single-stage HiGHS solve."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from scipy.optimize import linprog

from marginbound.policies import solver as solver_module
from marginbound.policies.lexicographic import solve_lexicographic
from marginbound.policies.plantypes import (
    LinearProgram,
    ObjectiveSense,
    ProgramBuilder,
    ProgramError,
    RowSense,
    SolveStatus,
    stage_names,
    tie_break_weights,
)
from marginbound.policies.solver import (
    DEFAULT_OPTIONS,
    DUAL_SIMPLEX,
    REFINED_TOLERANCE,
    OptionValue,
    SolverOptions,
    StageSolve,
    highs_version,
    solve_stage,
)

AGREEMENT = 1e-9
"""Agreement with SciPy's interface to HiGHS and with known optima."""


# Program generators ----------------------------------------------------------------------


def random_program(
    seed: int,
    variables: int = 40,
    rows: int = 25,
    *,
    terms_per_row: tuple[int, int] = (1, 5),
    stages: int = 4,
) -> LinearProgram:
    """A random feasible bounded program with ``stages`` stage objectives named as a
    one-day plan, the last a strictly ordered tie-break over every variable.

    Every variable has finite bounds, so every stage is bounded; every row holds at a
    random interior point, so the program is feasible.
    """
    rng = np.random.default_rng(seed)
    builder = ProgramBuilder()
    names = [f"v[{k}]" for k in range(variables)]
    lower = np.where(rng.random(variables) < 0.2, rng.uniform(0.0, 1.0, variables), 0.0)
    upper = lower + rng.uniform(0.5, 10.0, variables)
    point = rng.uniform(lower, upper)
    for name, lo, up in zip(names, lower, upper, strict=True):
        builder.add_variable(name, float(lo), float(up))
    for r in range(rows):
        count = int(rng.integers(terms_per_row[0], terms_per_row[1] + 1))
        columns = sorted(int(k) for k in rng.choice(variables, size=count, replace=False))
        coefficients = rng.uniform(0.2, 3.0, count) * rng.choice([-1.0, 1.0], count)
        activity = math.fsum(
            float(c) * float(point[k]) for c, k in zip(coefficients, columns, strict=True)
        )
        draw = rng.random()
        terms = [(names[k], float(c)) for k, c in zip(columns, coefficients, strict=True)]
        if draw < 0.45:
            builder.add_constraint(
                f"r[{r}]", terms, RowSense.LE, activity + float(rng.uniform(0.0, 2.0))
            )
        elif draw < 0.9:
            builder.add_constraint(
                f"r[{r}]", terms, RowSense.GE, activity - float(rng.uniform(0.0, 2.0))
            )
        else:
            builder.add_constraint(f"r[{r}]", terms, RowSense.EQ, activity)
    names_of_stages = (
        stage_names(stages - 3) if stages >= 4 else tuple(f"stage_{s}" for s in range(stages))
    )
    for stage in names_of_stages[:-1]:
        support = rng.random(variables) < 0.5
        costs = rng.uniform(-2.0, 2.0, variables)
        sense = ObjectiveSense.MAXIMISE if rng.random() < 0.4 else ObjectiveSense.MINIMISE
        builder.add_objective(
            stage,
            sense,
            [(names[k], float(costs[k])) for k in range(variables) if support[k]],
        )
    weights = tie_break_weights(names)
    builder.add_objective(
        names_of_stages[-1], ObjectiveSense.MINIMISE, [(n, weights[n]) for n in names]
    )
    return builder.build()


def corner_program() -> LinearProgram:
    """``min x + y`` subject to ``x + 2y >= 4`` and ``3x + y >= 6`` on ``[0, 10]^2``: the
    optimum is ``x = 1.6``, ``y = 1.2``, value ``2.8``."""
    builder = ProgramBuilder()
    builder.add_variable("x[0]", 0.0, 10.0)
    builder.add_variable("y[0]", 0.0, 10.0)
    builder.add_constraint("r[0]", [("x[0]", 1.0), ("y[0]", 2.0)], RowSense.GE, 4.0)
    builder.add_constraint("r[1]", [("x[0]", 3.0), ("y[0]", 1.0)], RowSense.GE, 6.0)
    builder.add_objective("min", ObjectiveSense.MINIMISE, [("x[0]", 1.0), ("y[0]", 1.0)])
    builder.add_objective(
        "max", ObjectiveSense.MAXIMISE, [("x[0]", 3.0), ("y[0]", 2.0)], constant=0.5
    )
    return builder.build()


def scipy_stage(program: LinearProgram, stage: str) -> tuple[float, np.ndarray]:
    """Objective and solution of one stage by SciPy's interface to HiGHS."""
    objective = program.objective(stage)
    sign = -1.0 if objective.sense is ObjectiveSense.MAXIMISE else 1.0
    cost = sign * program.objective_vector(stage)
    count = len(program.variables)
    upper_rows: list[np.ndarray] = []
    upper_rhs: list[float] = []
    equal_rows: list[np.ndarray] = []
    equal_rhs: list[float] = []
    for constraint in program.constraints:
        row = np.zeros(count)
        for k, v in constraint.terms:
            row[k] = v
        if constraint.sense is RowSense.LE:
            upper_rows.append(row)
            upper_rhs.append(constraint.rhs)
        elif constraint.sense is RowSense.GE:
            upper_rows.append(-row)
            upper_rhs.append(-constraint.rhs)
        else:
            equal_rows.append(row)
            equal_rhs.append(constraint.rhs)
    lower, upper = program.column_bounds()
    result = linprog(
        cost,
        A_ub=np.array(upper_rows) if upper_rows else None,
        b_ub=np.array(upper_rhs) if upper_rows else None,
        A_eq=np.array(equal_rows) if equal_rows else None,
        b_eq=np.array(equal_rhs) if equal_rows else None,
        bounds=[
            (float(lo), None if math.isinf(up) else float(up))
            for lo, up in zip(lower, upper, strict=True)
        ],
        method="highs",
    )
    assert result.status == 0, result.message
    x = np.asarray(result.x, dtype=np.float64)
    return program.objective_value(stage, [float(v) for v in x]), x


def digest(seed: int) -> str:
    """SHA-256 over the exact bits of the values and stage values of the lexicographic solve
    of ``random_program(seed, 255, 135)``."""
    run = solve_lexicographic(random_program(seed, 255, 135))
    hasher = hashlib.sha256()
    for name, value in run.solution.values.items():
        hasher.update(f"{name}={float(value).hex()};".encode())
    for name, value in run.solution.stage_values.items():
        hasher.update(f"{name}={float(value).hex()};".encode())
    hasher.update(run.solution.status.value.encode())
    return hasher.hexdigest()


# Options ----------------------------------------------------------------------------------


def test_default_options_are_fixed() -> None:
    assert dict(DEFAULT_OPTIONS.highs_options()) == {
        "output_flag": False,
        "log_to_console": False,
        "threads": 1,
        "random_seed": 0,
        "presolve": "on",
        "solver": "simplex",
        "simplex_strategy": DUAL_SIMPLEX,
    }
    assert DUAL_SIMPLEX == 1
    record = DEFAULT_OPTIONS.as_record()
    assert record["highs_version"] == highs_version()
    assert highs_version().count(".") == 2


def test_limits_enter_the_options() -> None:
    options = SolverOptions(time_limit=2.5, iteration_limit=100)
    settings = options.highs_options()
    assert settings["time_limit"] == 2.5
    assert settings["simplex_iteration_limit"] == 100


@pytest.mark.parametrize(
    "kwargs",
    [
        {"random_seed": -1},
        {"random_seed": True},
        {"random_seed": 2**31},
        {"presolve": "choose"},
        {"time_limit": -1.0},
        {"time_limit": math.nan},
        {"iteration_limit": -1},
        {"iteration_limit": 1.5},
        {"feasibility_tolerance": 0.0},
        {"feasibility_tolerance": -1e-9},
        {"feasibility_tolerance": math.inf},
        {"feasibility_tolerance": True},
    ],
)
def test_invalid_options_are_refused(kwargs: Mapping[str, OptionValue]) -> None:
    with pytest.raises(ProgramError):
        SolverOptions(**kwargs)  # type: ignore[arg-type]


# Known solutions ---------------------------------------------------------------------------


def test_known_minimum() -> None:
    result = solve_stage(corner_program(), "min")
    assert result.status is SolveStatus.OPTIMAL
    assert result.optimal and result.message == ""
    assert result.values == pytest.approx((1.6, 1.2), abs=AGREEMENT)
    assert result.objective == pytest.approx(2.8, abs=AGREEMENT)
    assert result.iterations >= 0
    assert result.seconds >= 0.0
    assert result.as_record()["status"] == "optimal"


def test_known_maximum_with_constant() -> None:
    builder = ProgramBuilder()
    builder.add_variable("x[0]", 0.0, 3.0)
    builder.add_variable("y[0]", 0.0, 10.0)
    builder.add_constraint("r[0]", [("x[0]", 1.0), ("y[0]", 1.0)], RowSense.LE, 4.0)
    builder.add_constraint("r[1]", [("x[0]", 1.0), ("y[0]", 3.0)], RowSense.LE, 6.0)
    builder.add_objective(
        "max", ObjectiveSense.MAXIMISE, [("x[0]", 3.0), ("y[0]", 2.0)], constant=0.5
    )
    result = solve_stage(builder.build(), "max")
    assert result.status is SolveStatus.OPTIMAL
    assert result.values == pytest.approx((3.0, 1.0), abs=AGREEMENT)
    assert result.objective == pytest.approx(11.5, abs=AGREEMENT)


def test_program_without_constraints() -> None:
    builder = ProgramBuilder()
    builder.add_variable("x[0]", 1.0, 4.0)
    builder.add_variable("y[0]", 0.0, 2.0)
    builder.add_objective("s", ObjectiveSense.MAXIMISE, [("x[0]", 1.0), ("y[0]", -1.0)])
    result = solve_stage(builder.build(), "s")
    assert result.status is SolveStatus.OPTIMAL
    assert result.values == pytest.approx((4.0, 0.0), abs=AGREEMENT)


def test_unknown_stage_is_a_program_error() -> None:
    with pytest.raises(ProgramError):
        solve_stage(corner_program(), "missing")


# Agreement with SciPy ----------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_agrees_with_scipy_on_random_programs(seed: int) -> None:
    program = random_program(seed, 60, 35)
    for stage in program.stage_names:
        result = solve_stage(program, stage)
        assert result.status is SolveStatus.OPTIMAL
        expected, _ = scipy_stage(program, stage)
        assert abs(program.objective_value(stage, result.values) - expected) <= AGREEMENT
        assert abs(result.objective - expected) <= AGREEMENT


def test_agrees_with_scipy_on_the_known_programs() -> None:
    program = corner_program()
    for stage in program.stage_names:
        result = solve_stage(program, stage)
        expected, x = scipy_stage(program, stage)
        assert abs(result.objective - expected) <= AGREEMENT
        assert np.max(np.abs(np.asarray(result.values) - x)) <= AGREEMENT


# Statuses ------------------------------------------------------------------------------------


def infeasible_program() -> LinearProgram:
    """``x >= 1`` for ``x`` in ``[0, 0.5]``."""
    builder = ProgramBuilder()
    builder.add_variable("x[0]", 0.0, 0.5)
    builder.add_constraint("r[0]", [("x[0]", 1.0)], RowSense.GE, 1.0)
    builder.add_objective("s", ObjectiveSense.MINIMISE, [("x[0]", 1.0)])
    return builder.build()


def unbounded_program() -> LinearProgram:
    """``min -x`` for ``x >= 0`` with ``x - y >= 0``."""
    builder = ProgramBuilder()
    builder.add_variable("x[0]")
    builder.add_variable("y[0]")
    builder.add_constraint("r[0]", [("x[0]", 1.0), ("y[0]", -1.0)], RowSense.GE, 0.0)
    builder.add_objective("s", ObjectiveSense.MINIMISE, [("x[0]", -1.0)])
    return builder.build()


@pytest.mark.parametrize("presolve", ["on", "off"])
def test_infeasible_status(presolve: str) -> None:
    result = solve_stage(infeasible_program(), "s", SolverOptions(presolve=presolve))
    assert result.status is SolveStatus.INFEASIBLE
    assert result.values == ()
    assert math.isnan(result.objective)
    assert "Infeasible" in result.message


@pytest.mark.parametrize("presolve", ["on", "off"])
def test_unbounded_status(presolve: str) -> None:
    result = solve_stage(unbounded_program(), "s", SolverOptions(presolve=presolve))
    assert result.status is SolveStatus.UNBOUNDED
    assert result.values == ()


def test_iteration_limit_is_a_solver_failure() -> None:
    result = solve_stage(corner_program(), "min", SolverOptions(iteration_limit=0))
    assert result.status is SolveStatus.SOLVER_FAILURE
    assert "Iteration limit" in result.message
    assert result.values == ()


def test_time_limit_is_a_solver_failure() -> None:
    result = solve_stage(corner_program(), "min", SolverOptions(time_limit=0.0))
    assert result.status is SolveStatus.SOLVER_FAILURE
    assert "Time limit" in result.message


def test_refined_options_set_the_feasibility_tolerances() -> None:
    """The refined options differ from the default only in the primal and dual feasibility
    tolerances, at ``REFINED_TOLERANCE``; the default options leave HiGHS's own."""
    refined = DEFAULT_OPTIONS.refined()
    assert refined.feasibility_tolerance == REFINED_TOLERANCE <= 1e-9
    settings = dict(refined.highs_options())
    assert settings.pop("primal_feasibility_tolerance") == REFINED_TOLERANCE
    assert settings.pop("dual_feasibility_tolerance") == REFINED_TOLERANCE
    assert settings == dict(DEFAULT_OPTIONS.highs_options())
    assert refined.refined() == refined
    result = solve_stage(corner_program(), "min", refined)
    assert result.optimal and result.objective == pytest.approx(2.8, abs=AGREEMENT)


def _presolve_reports(status: SolveStatus, text: str) -> object:
    original = solver_module._run

    def run(model: object, settings: Mapping[str, OptionValue]) -> object:
        if settings["presolve"] == "on":
            return solver_module._Run(
                status, (), math.nan, text, 0, f"HiGHS model status {text}", True
            )
        return original(model, settings)  # type: ignore[arg-type]

    return run


@pytest.mark.parametrize(
    ("status", "text"),
    [(SolveStatus.INFEASIBLE, "Infeasible"), (SolveStatus.UNBOUNDED, "Unbounded")],
)
def test_a_definite_status_with_presolve_is_checked_without_it(
    monkeypatch: pytest.MonkeyPatch, status: SolveStatus, text: str
) -> None:
    """Presolve declaring a feasible, bounded stage infeasible or unbounded does not give a
    computational status: the stage is solved again, cold, without presolve, and that
    solve's optimum is reported with the first status kept beside it."""
    monkeypatch.setattr(solver_module, "_run", _presolve_reports(status, text))
    result = solve_stage(corner_program(), "min")
    assert result.optimal
    assert result.objective == pytest.approx(2.8, abs=AGREEMENT)
    assert result.presolved_status == text
    assert result.as_record()["presolved_status"] == text


def test_a_confirmed_infeasibility_keeps_both_statuses() -> None:
    """A program that is infeasible stays infeasible without presolve; the presolved status
    is recorded. With presolve off there is no second solve."""
    result = solve_stage(infeasible_program(), "s")
    assert result.status is SolveStatus.INFEASIBLE
    assert result.presolved_status != ""
    off = solve_stage(infeasible_program(), "s", SolverOptions(presolve="off"))
    assert off.status is SolveStatus.INFEASIBLE and off.presolved_status == ""
    optimal = solve_stage(corner_program(), "min")
    assert optimal.presolved_status == ""


def test_ambiguous_status_is_resolved_without_presolve(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[OptionValue] = []
    original = solver_module._run

    def run(model: object, settings: Mapping[str, OptionValue]) -> object:
        calls.append(settings["presolve"])
        if settings["presolve"] == "on":
            return solver_module._Run(
                SolveStatus.SOLVER_FAILURE,
                (),
                math.nan,
                "Primal infeasible or unbounded",
                0,
                "ambiguous",
                True,
            )
        return original(model, settings)  # type: ignore[arg-type]

    monkeypatch.setattr(solver_module, "_run", run)
    result = solve_stage(infeasible_program(), "s")
    assert calls == ["on", "off"]
    assert result.status is SolveStatus.INFEASIBLE
    assert result.presolved_status == "Primal infeasible or unbounded"


def test_solver_exception_is_a_solver_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(model: object, settings: Mapping[str, OptionValue]) -> object:
        raise RuntimeError("solver crashed")

    monkeypatch.setattr(solver_module, "_run", run)
    result = solve_stage(corner_program(), "min")
    assert result.status is SolveStatus.SOLVER_FAILURE
    assert "solver crashed" in result.message


def test_stage_solve_invariants() -> None:
    with pytest.raises(ProgramError):
        StageSolve("s", SolveStatus.CHECK_FAILURE, (), math.nan, "", -1, 0.0)
    with pytest.raises(ProgramError):
        StageSolve("s", SolveStatus.OPTIMAL, (1.0,), 1.0, "Optimal", 1, 0.0, "note")


# Determinism ---------------------------------------------------------------------------------


def test_repeated_solves_are_bit_identical() -> None:
    program = random_program(3, 120, 70)
    first = [solve_stage(program, s) for s in program.stage_names]
    second = [solve_stage(program, s) for s in program.stage_names]
    for a, b in zip(first, second, strict=True):
        assert [v.hex() for v in a.values] == [v.hex() for v in b.values]
        assert a.objective.hex() == b.objective.hex()
    assert digest(11) == digest(11)


def _module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("solver_digest", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fresh_processes_are_bit_identical() -> None:
    path = Path(__file__).resolve()
    script = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('solver_digest', {str(path)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        f"sys.path.insert(0, {str(path.parent)!r})\n"
        "spec.loader.exec_module(module)\n"
        "print('digest=' + ','.join(module.digest(s) for s in (11, 12)))\n"
    )
    digests = []
    for _ in range(2):
        completed = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        )
        line = [x for x in completed.stdout.splitlines() if x.startswith("digest=")]
        assert len(line) == 1
        digests.append(line[0].removeprefix("digest="))
    assert digests[0] == digests[1]
    assert digests[0] == ",".join((digest(11), digest(12)))
    assert _module(path).digest(12) == digest(12)
