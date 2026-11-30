"""Tests of the lexicographic solve by sequential cold solves."""

from __future__ import annotations

import dataclasses
import math
import statistics
import time
from collections.abc import Sequence

import numpy as np
import pytest
from test_policies_solver import (
    AGREEMENT,
    corner_program,
    infeasible_program,
    random_program,
    scipy_stage,
    unbounded_program,
)

from marginbound.config.schema import RoundingDirection
from marginbound.institution.inventory import REPO_POOL, custodian
from marginbound.policies.lexicographic import (
    LexicographicRun,
    StageSolver,
    day_zero_unmet_holds,
    require_accepted,
    solve_lexicographic,
    solve_plan,
    stage_hold,
    variable_hold,
    with_rows,
)
from marginbound.policies.plantypes import (
    CHECK_TOLERANCE,
    COST_STAGE,
    LIQUIDITY_BUFFER_STAGE,
    TIE_BREAK_STAGE,
    UNMET_CLASSES,
    LinearProgram,
    ObjectiveSense,
    ProgramBuilder,
    ProgramError,
    RowSense,
    SolverError,
    SolveStatus,
    hold_row,
    hold_tolerance,
    hold_unmet_cover_row,
    hold_unmet_row,
    round_to_grid,
    stage_names,
    tie_break_weights,
    unmet_cover_name,
    unmet_name,
    unmet_stage,
    unmet_weight,
)
from marginbound.policies.solver import REFINED_TOLERANCE, SolverOptions, StageSolve, solve_stage
from marginbound.simulation.errors import OptimiserError
from marginbound.simulation.obligations import ObligationKind

DEALER_A_CUSTODIAN = custodian("dealer_a")


def two_variable_program(
    lower: tuple[float, float],
    upper: tuple[float, float],
    row: tuple[RowSense, float],
    senses: tuple[ObjectiveSense, ObjectiveSense],
    constant: float = 0.0,
) -> LinearProgram:
    """Stage 1 optimises ``x``, stage 2 optimises ``y``, subject to one row on ``x + y``."""
    builder = ProgramBuilder()
    builder.add_variable("x[0]", lower[0], upper[0])
    builder.add_variable("y[0]", lower[1], upper[1])
    builder.add_constraint("r[0]", [("x[0]", 1.0), ("y[0]", 1.0)], row[0], row[1])
    builder.add_objective("first", senses[0], [("x[0]", 1.0)], constant)
    builder.add_objective("second", senses[1], [("y[0]", 1.0)])
    return builder.build()


# Known solutions ----------------------------------------------------------------------------


def test_three_stage_known_solution() -> None:
    builder = ProgramBuilder()
    builder.add_variable("a[0]", 0.0, 4.0)
    builder.add_variable("b[0]", 0.0, 3.0)
    builder.add_variable("c[0]", 0.0, 10.0)
    builder.add_constraint("r[0]", [("a[0]", 1.0), ("b[0]", 1.0), ("c[0]", 1.0)], RowSense.EQ, 6.0)
    builder.add_objective("unmet_0", ObjectiveSense.MINIMISE, [("c[0]", 1.0)])
    builder.add_objective(LIQUIDITY_BUFFER_STAGE, ObjectiveSense.MAXIMISE, [("b[0]", 1.0)])
    builder.add_objective(TIE_BREAK_STAGE, ObjectiveSense.MINIMISE, [("a[0]", 1.0), ("c[0]", 2.0)])
    run = solve_lexicographic(builder.build())
    solution = run.solution
    assert solution.status is SolveStatus.OPTIMAL and solution.accepted
    assert solution.message == ""
    assert solution.values["a[0]"] == pytest.approx(3.0, abs=AGREEMENT)
    assert solution.values["b[0]"] == pytest.approx(3.0, abs=AGREEMENT)
    assert solution.values["c[0]"] == pytest.approx(0.0, abs=AGREEMENT)
    assert dict(solution.stage_values) == pytest.approx(
        {"unmet_0": 0.0, LIQUIDITY_BUFFER_STAGE: 3.0, TIE_BREAK_STAGE: 3.0}, abs=AGREEMENT
    )
    assert run.program.constraint_names == (
        "r[0]",
        hold_row("unmet_0"),
        hold_row(LIQUIDITY_BUFFER_STAGE),
    )
    assert solution.max_residual <= CHECK_TOLERANCE
    assert set(solution.residuals) == {
        "r[0]",
        hold_row("unmet_0"),
        hold_row(LIQUIDITY_BUFFER_STAGE),
        "a[0]",
        "b[0]",
        "c[0]",
    }
    assert require_accepted(solution) is solution


def test_known_single_stage_programs() -> None:
    program = corner_program()
    first = dataclasses.replace(program, objectives=(program.objective("min"),))
    solution = solve_plan(first)
    assert solution.accepted
    assert solution.values["x[0]"] == pytest.approx(1.6, abs=AGREEMENT)
    assert solution.values["y[0]"] == pytest.approx(1.2, abs=AGREEMENT)
    assert solution.stage_values["min"] == pytest.approx(2.8, abs=AGREEMENT)
    run = solve_lexicographic(program)
    assert run.solution.accepted
    # Holding x + y <= h = 2.8 + 1e-6, the maximum of 3x + 2y + 0.5 lies where the hold
    # meets x + 2y = 4: x = 2h - 4, y = 4 - h.
    hold = 2.8 + hold_tolerance(2.8)
    x = 2.0 * hold - 4.0
    y = 4.0 - hold
    assert run.solution.values["x[0]"] == pytest.approx(x, abs=AGREEMENT)
    assert run.solution.values["y[0]"] == pytest.approx(y, abs=AGREEMENT)
    assert run.solution.stage_values["max"] == pytest.approx(3 * x + 2 * y + 0.5, abs=AGREEMENT)


# Hold tolerances --------------------------------------------------------------------------------


def test_absolute_hold_tolerance() -> None:
    program = two_variable_program(
        (0.0, 0.0),
        (100.0, 100.0),
        (RowSense.GE, 10.0),
        (ObjectiveSense.MINIMISE, ObjectiveSense.MINIMISE),
    )
    solution = solve_plan(program)
    assert solution.accepted
    assert solution.stage_values["first"] == pytest.approx(0.0, abs=AGREEMENT)
    assert solution.values["x[0]"] == pytest.approx(1e-6, abs=AGREEMENT)
    assert solution.stage_values["second"] == pytest.approx(10.0 - 1e-6, abs=AGREEMENT)


def test_relative_hold_tolerance() -> None:
    program = two_variable_program(
        (1000.0, 0.0),
        (2000.0, 100.0),
        (RowSense.GE, 1010.0),
        (ObjectiveSense.MINIMISE, ObjectiveSense.MINIMISE),
    )
    solution = solve_plan(program)
    assert solution.accepted
    assert hold_tolerance(1000.0) == pytest.approx(1e-4)
    assert solution.values["x[0]"] == pytest.approx(1000.0 + 1e-4, abs=AGREEMENT)
    assert solution.stage_values["second"] == pytest.approx(10.0 - 1e-4, abs=AGREEMENT)


def test_maximised_stage_hold() -> None:
    program = two_variable_program(
        (0.0, 0.0),
        (20.0, 100.0),
        (RowSense.LE, 30.0),
        (ObjectiveSense.MAXIMISE, ObjectiveSense.MAXIMISE),
    )
    run = solve_lexicographic(program)
    assert run.solution.accepted
    held = run.program.constraint(hold_row("first"))
    assert held.sense is RowSense.GE
    assert held.rhs == 20.0 - hold_tolerance(20.0)
    assert hold_tolerance(20.0) == pytest.approx(2e-6)
    assert run.solution.stage_values["second"] == pytest.approx(10.0 + 2e-6, abs=AGREEMENT)


def test_stage_constant_moves_to_the_hold_right_hand_side() -> None:
    program = two_variable_program(
        (2.0, 0.0),
        (50.0, 100.0),
        (RowSense.GE, 30.0),
        (ObjectiveSense.MINIMISE, ObjectiveSense.MINIMISE),
        constant=5.0,
    )
    run = solve_lexicographic(program)
    assert run.solution.stage_values["first"] == pytest.approx(7.0, abs=AGREEMENT)
    held = run.program.constraint(hold_row("first"))
    assert held.sense is RowSense.LE
    assert (
        held.rhs
        == run.solution.stage_values["first"]
        + hold_tolerance(run.solution.stage_values["first"])
        - 5.0
    )
    assert run.solution.stage_values["second"] == pytest.approx(
        30.0 - 2.0 - hold_tolerance(7.0), abs=AGREEMENT
    )


def test_hold_helpers_refuse_non_finite_values() -> None:
    program = corner_program()
    with pytest.raises(ProgramError):
        stage_hold(program, "min", math.nan)
    with pytest.raises(ProgramError):
        variable_hold(program, "hold_x", "x[0]", math.inf)
    with pytest.raises(ProgramError):
        variable_hold(program, "hold_x", "missing[0]", 1.0)
    with pytest.raises(ProgramError):
        with_rows(program, [program.constraints[0]])


# Day-0 unmet holds ----------------------------------------------------------------------------


def unmet_program(stages: Sequence[str]) -> LinearProgram:
    """A shortage of 1 that the first stage places on variation margin (the class with the
    smaller weight); a later stage maximises spare cash ``z``, which each extra unit of
    unmet amount releases."""
    on = unmet_name(ObligationKind.OVERNIGHT_REPO, 0)
    vm = unmet_name(ObligationKind.VARIATION_MARGIN, 0)
    cover_repo = unmet_cover_name(REPO_POOL, 0)
    cover_a = unmet_cover_name(DEALER_A_CUSTODIAN, 0)
    builder = ProgramBuilder()
    builder.add_variable("c[1]", 0.0, 10.0)
    builder.add_variable("c[2]", 0.0, 10.0)
    builder.add_variable("z[0]", 0.0, 10.0)
    builder.add_variable(on, 0.0, 2.0)
    builder.add_variable(vm, 0.0, 2.0)
    builder.add_variable(cover_repo, 0.0, 0.0)
    builder.add_variable(cover_a, 0.0, 0.0)
    builder.add_constraint("r[0]", [("c[1]", 1.0), (on, 1.0)], RowSense.GE, 2.0)
    builder.add_constraint("r[1]", [("c[2]", 1.0), (vm, 1.0)], RowSense.GE, 2.0)
    builder.add_constraint("r[2]", [("c[1]", 1.0), ("c[2]", 1.0), ("z[0]", 1.0)], RowSense.EQ, 3.0)
    builder.add_objective(
        stages[0],
        ObjectiveSense.MINIMISE,
        [
            (on, unmet_weight(ObligationKind.OVERNIGHT_REPO)),
            (vm, unmet_weight(ObligationKind.VARIATION_MARGIN)),
            (cover_repo, unmet_weight(ObligationKind.REPO_DEFICIT_CASH)),
            (cover_a, unmet_weight(ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH)),
        ],
    )
    builder.add_objective(stages[1], ObjectiveSense.MAXIMISE, [("z[0]", 1.0)])
    builder.add_objective(stages[2], ObjectiveSense.MINIMISE, [("c[1]", 1.0)])
    names = ["c[1]", "c[2]", "z[0]"]
    weights = tie_break_weights(names)
    builder.add_objective(stages[3], ObjectiveSense.MINIMISE, [(n, weights[n]) for n in names])
    return builder.build()


def test_day_zero_unmet_amounts_are_held_individually() -> None:
    run = solve_lexicographic(unmet_program(stage_names(1)))
    solution = run.solution
    assert solution.accepted
    on = unmet_name(ObligationKind.OVERNIGHT_REPO, 0)
    vm = unmet_name(ObligationKind.VARIATION_MARGIN, 0)
    first = run.stage_values_by_solve[unmet_stage(0)]
    assert first[on] == pytest.approx(0.0, abs=AGREEMENT)
    assert first[vm] == pytest.approx(1.0, abs=AGREEMENT)
    w_on = unmet_weight(ObligationKind.OVERNIGHT_REPO)
    w_vm = unmet_weight(ObligationKind.VARIATION_MARGIN)
    assert solution.stage_values[unmet_stage(0)] == pytest.approx(w_vm, abs=AGREEMENT)
    assert run.program.constraint_names[3:] == (
        hold_row(unmet_stage(0)),
        hold_unmet_row(ObligationKind.OVERNIGHT_REPO),
        hold_unmet_row(ObligationKind.VARIATION_MARGIN),
        hold_unmet_cover_row(REPO_POOL),
        hold_unmet_cover_row(DEALER_A_CUSTODIAN),
        hold_row(LIQUIDITY_BUFFER_STAGE),
        hold_row(COST_STAGE),
    )
    row = run.program.constraint(hold_unmet_row(ObligationKind.VARIATION_MARGIN))
    assert row.sense is RowSense.LE
    assert row.rhs == first[vm] + hold_tolerance(first[vm])
    assert row.terms == ((run.program.index(vm), 1.0),)
    # Spare cash at the buffer stage: variation margin at its held bound 1 + 1e-6 and the
    # rest of the weighted hold taken by the overnight class.
    tol = hold_tolerance(w_vm)
    expected = hold_tolerance(1.0) + (tol - w_vm * hold_tolerance(1.0)) / w_on
    assert solution.stage_values[LIQUIDITY_BUFFER_STAGE] == pytest.approx(expected, abs=1e-12)
    assert solution.values[vm] <= first[vm] + hold_tolerance(first[vm]) + CHECK_TOLERANCE


def test_without_individual_holds_the_tolerance_moves_to_the_cheaper_class() -> None:
    run = solve_lexicographic(unmet_program(("first", "second", "third", "fourth")))
    assert run.solution.accepted
    assert run.program.constraint_names[3:] == (
        hold_row("first"),
        hold_row("second"),
        hold_row("third"),
    )
    w_vm = unmet_weight(ObligationKind.VARIATION_MARGIN)
    assert run.solution.stage_values["second"] == pytest.approx(
        hold_tolerance(w_vm) / w_vm, abs=1e-12
    )


def test_day_zero_unmet_hold_order_follows_settlement_order() -> None:
    builder = ProgramBuilder()
    for kind in reversed(UNMET_CLASSES):
        builder.add_variable(unmet_name(kind, 0), 0.0, 1.0)
        builder.add_variable(unmet_name(kind, 1), 0.0, 1.0)
    builder.add_variable(unmet_cover_name(DEALER_A_CUSTODIAN, 0), 0.0, 1.0)
    builder.add_variable(unmet_cover_name(REPO_POOL, 0), 0.0, 1.0)
    builder.add_variable(unmet_cover_name(REPO_POOL, 1), 0.0, 1.0)
    builder.add_objective("unmet_0", ObjectiveSense.MINIMISE, [])
    program = builder.build()
    holds = day_zero_unmet_holds(program)
    assert holds == (
        *((hold_unmet_row(k), unmet_name(k, 0)) for k in UNMET_CLASSES),
        (hold_unmet_cover_row(DEALER_A_CUSTODIAN), unmet_cover_name(DEALER_A_CUSTODIAN, 0)),
        (hold_unmet_cover_row(REPO_POOL), unmet_cover_name(REPO_POOL, 0)),
    )
    assert day_zero_unmet_holds(corner_program()) == ()


# Agreement with SciPy and permutation invariance -----------------------------------------------


def scipy_lexicographic(program: LinearProgram) -> dict[str, float]:
    """Stage values of the same sequential procedure solved with SciPy's interface."""
    current = program
    values: dict[str, float] = {}
    stages = program.stage_names
    for position, stage in enumerate(stages):
        value, _ = scipy_stage(current, stage)
        values[stage] = value
        if position < len(stages) - 1:
            current = with_rows(current, [stage_hold(current, stage, value)])
    return values


@pytest.mark.parametrize("seed", range(10))
def test_stage_values_agree_with_scipy(seed: int) -> None:
    program = random_program(100 + seed, 120, 70, stages=6)
    solution = solve_plan(program)
    assert solution.accepted
    expected = scipy_lexicographic(program)
    assert solution.stage_values.keys() == expected.keys()
    for stage, value in expected.items():
        assert abs(solution.stage_values[stage] - value) <= AGREEMENT


def rounded(values: dict[str, float], direction: RoundingDirection) -> dict[str, float]:
    return {name: round_to_grid(v, direction) for name, v in values.items()}


@pytest.mark.parametrize("seed", range(20))
def test_rounded_solution_is_invariant_to_permutation(seed: int) -> None:
    program = random_program(500 + seed, 255, 135, stages=8)
    base = solve_plan(program)
    assert base.accepted
    rng = np.random.default_rng(seed)
    for _ in range(2):
        columns = [int(k) for k in rng.permutation(len(program.variables))]
        rows = [int(k) for k in rng.permutation(len(program.constraints))]
        permuted = solve_plan(program.permuted(columns, rows))
        assert permuted.accepted
        for direction in (RoundingDirection.UP, RoundingDirection.DOWN):
            assert rounded(dict(permuted.values), direction) == rounded(
                dict(base.values), direction
            )
        for stage, value in base.stage_values.items():
            assert abs(permuted.stage_values[stage] - value) <= CHECK_TOLERANCE


def test_unmet_program_is_invariant_to_permutation() -> None:
    program = unmet_program(stage_names(1))
    base = solve_plan(program)
    rng = np.random.default_rng(1)
    for _ in range(5):
        columns = [int(k) for k in rng.permutation(len(program.variables))]
        rows = [int(k) for k in rng.permutation(len(program.constraints))]
        permuted = solve_plan(program.permuted(columns, rows))
        assert rounded(dict(permuted.values), RoundingDirection.DOWN) == rounded(
            dict(base.values), RoundingDirection.DOWN
        )


# Error paths ----------------------------------------------------------------------------------


def test_infeasible_program_has_a_computational_status() -> None:
    solution = solve_plan(infeasible_program())
    assert solution.status is SolveStatus.INFEASIBLE
    assert not solution.accepted
    assert solution.values == {}
    assert solution.stage_values == {}
    assert "stage s" in solution.message
    with pytest.raises(SolverError) as raised:
        require_accepted(solution)
    assert isinstance(raised.value, OptimiserError)
    assert "infeasible" in str(raised.value)


def test_unbounded_program_has_a_computational_status() -> None:
    solution = solve_plan(unbounded_program())
    assert solution.status is SolveStatus.UNBOUNDED
    with pytest.raises(SolverError):
        require_accepted(solution)


def test_iteration_limit_has_a_computational_status() -> None:
    solution = solve_plan(corner_program(), SolverOptions(iteration_limit=0))
    assert solution.status is SolveStatus.SOLVER_FAILURE
    with pytest.raises(SolverError):
        require_accepted(solution)


def test_failure_at_a_later_stage_keeps_the_earlier_stages() -> None:
    def failing(program: LinearProgram, stage: str, options: SolverOptions) -> StageSolve:
        if stage == "max":
            return StageSolve(
                stage,
                SolveStatus.INFEASIBLE,
                (),
                math.nan,
                "Infeasible",
                3,
                0.0,
                "HiGHS model status Infeasible",
            )
        return solve_stage(program, stage, options)

    run = solve_lexicographic(corner_program(), stage_solver=failing)
    solution = run.solution
    assert solution.status is SolveStatus.INFEASIBLE
    assert list(solution.stage_values) == ["min"]
    assert solution.values["x[0]"] == pytest.approx(1.6, abs=AGREEMENT)
    assert hold_row("min") in solution.residuals
    assert len(run.stage_solves) == 2


def corrupting(name: str, shift: float) -> StageSolver:
    """A stage solver that shifts one value of the last stage's solution before the check,
    reporting the objective of the shifted point so that the stage value reconciles."""

    def solve(program: LinearProgram, stage: str, options: SolverOptions) -> StageSolve:
        result = solve_stage(program, stage, options)
        if stage != program.stage_names[-1]:
            return result
        values = list(result.values)
        values[program.index(name)] += shift
        objective = program.objective_value(stage, values)
        return dataclasses.replace(result, values=tuple(values), objective=objective)

    return solve


def test_an_earlier_stage_point_is_checked_before_it_is_held() -> None:
    """A first-stage point that breaks a row by 1e-4, with an objective consistent with
    it, fails the independent check of that stage: the solve stops there with a check
    failure naming the stage, before its value is held or compared."""

    def corrupt_first(program: LinearProgram, stage: str, options: SolverOptions) -> StageSolve:
        result = solve_stage(program, stage, options)
        if stage != "min":
            return result
        values = list(result.values)
        values[program.index("x[0]")] -= 1e-4
        objective = program.objective_value(stage, values)
        return dataclasses.replace(result, values=tuple(values), objective=objective)

    run = solve_lexicographic(corner_program(), stage_solver=corrupt_first)
    solution = run.solution
    assert solution.status is SolveStatus.CHECK_FAILURE
    assert "stage min: independent check" in solution.message
    assert "r[1]" in solution.message
    assert len(run.stage_solves) == 1
    assert hold_row("min") not in run.program.constraint_names
    assert run.stage_checks["min"] > CHECK_TOLERANCE
    assert run.first_attempt is not None
    assert run.first_attempt.solution.status is SolveStatus.CHECK_FAILURE


def test_every_stage_point_is_checked_on_an_accepted_solve() -> None:
    run = solve_lexicographic(corner_program())
    assert run.solution.accepted and run.first_attempt is None
    assert set(run.stage_checks) == {"min", "max"}
    assert all(r <= CHECK_TOLERANCE for r in run.stage_checks.values())
    record = run.as_record()
    assert record["stage_residuals"] == dict(run.stage_checks)
    gaps = record["reconciliation_gaps"]
    assert isinstance(gaps, dict) and set(gaps) == {"min", "max"}
    assert record["first_attempt"] is None


def _infeasible_with_default_tolerances(stage_name: str) -> StageSolver:
    """A stage solver that reports ``stage_name`` infeasible unless the feasibility
    tolerances are refined, as HiGHS does when an earlier stage optimum computed at its
    default tolerances lies more than the hold tolerance below the true optimum."""

    def solve(program: LinearProgram, stage: str, options: SolverOptions) -> StageSolve:
        if stage == stage_name and options.feasibility_tolerance is None:
            return StageSolve(
                stage,
                SolveStatus.INFEASIBLE,
                (),
                math.nan,
                "Infeasible",
                5,
                0.0,
                "HiGHS model status Infeasible",
            )
        return solve_stage(program, stage, options)

    return solve


def test_a_held_stage_reported_infeasible_is_solved_again_with_refined_tolerances() -> None:
    """The program is feasible by construction, so a held stage reported infeasible is
    followed by one repeat of the whole sequence with the feasibility tolerances refined;
    the repeat is accepted and the first attempt is kept in the run and its record. The
    hold and check tolerances are unchanged."""
    run = solve_lexicographic(
        corner_program(), stage_solver=_infeasible_with_default_tolerances("max")
    )
    assert run.solution.accepted
    assert run.repeated and run.first_attempt is not None
    assert run.options.feasibility_tolerance == REFINED_TOLERANCE
    assert run.first_attempt.solution.status is SolveStatus.INFEASIBLE
    assert run.first_attempt.options == SolverOptions()
    assert run.solves == 4
    assert run.solution.max_residual <= CHECK_TOLERANCE
    record = run.as_record()
    first = record["first_attempt"]
    assert isinstance(first, dict) and "stage max" in str(first["message"])


def test_only_tolerance_failures_are_repeated() -> None:
    """A first stage reported infeasible (the program itself), an iteration limit and an
    unbounded stage are not repeated; options already refined are not refined again."""
    assert solve_lexicographic(infeasible_program()).first_attempt is None
    assert solve_lexicographic(unbounded_program()).first_attempt is None
    limited = solve_lexicographic(corner_program(), SolverOptions(iteration_limit=0))
    assert limited.solution.status is SolveStatus.SOLVER_FAILURE
    assert limited.first_attempt is None
    refined = SolverOptions().refined()

    def always_infeasible(program: LinearProgram, stage: str, options: SolverOptions) -> StageSolve:
        default_tolerances = dataclasses.replace(options, feasibility_tolerance=None)
        return _infeasible_with_default_tolerances("max")(program, stage, default_tolerances)

    failing = solve_lexicographic(corner_program(), refined, stage_solver=always_infeasible)
    assert failing.solution.status is SolveStatus.INFEASIBLE
    assert failing.first_attempt is None


def test_corrupted_solution_fails_the_check() -> None:
    run = solve_lexicographic(corner_program(), stage_solver=corrupting("x[0]", -1e-3))
    solution = run.solution
    assert solution.status is SolveStatus.CHECK_FAILURE
    assert not solution.accepted
    x, y = solution.values["x[0]"], solution.values["y[0]"]
    assert solution.residuals["r[1]"] == pytest.approx(6.0 - (3.0 * x + y), abs=1e-12)
    assert solution.residuals["r[1]"] > 2.9e-3
    assert "r[1]" in solution.message
    assert run.check is not None and not run.check.passed
    with pytest.raises(SolverError):
        require_accepted(solution)


def test_corruption_within_the_tolerance_passes() -> None:
    solution = solve_lexicographic(
        corner_program(), stage_solver=corrupting("x[0]", -2e-7)
    ).solution
    assert solution.accepted
    assert 0.0 < solution.max_residual <= CHECK_TOLERANCE


def test_bound_violation_fails_the_check() -> None:
    solution = solve_lexicographic(corner_program(), stage_solver=corrupting("y[0]", 20.0)).solution
    assert solution.status is SolveStatus.CHECK_FAILURE
    assert solution.residuals["y[0]"] == pytest.approx(solution.values["y[0]"] - 10.0, abs=1e-12)


def test_stage_value_that_does_not_reconcile_fails() -> None:
    def misreporting(program: LinearProgram, stage: str, options: SolverOptions) -> StageSolve:
        result = solve_stage(program, stage, options)
        return dataclasses.replace(result, objective=result.objective + 2e-6)

    solution = solve_lexicographic(corner_program(), stage_solver=misreporting).solution
    assert solution.status is SolveStatus.CHECK_FAILURE
    assert "stage min" in solution.message
    assert list(solution.stage_values) == ["min"]


def test_non_finite_value_fails() -> None:
    builder = ProgramBuilder()
    builder.add_variable("x[0]", 0.0, 1.0)
    builder.add_variable("y[0]", 0.0, 1.0)
    builder.add_objective("s", ObjectiveSense.MINIMISE, [("x[0]", 1.0)])
    builder.add_objective("t", ObjectiveSense.MINIMISE, [("y[0]", 1.0)])

    def nan_solver(program: LinearProgram, stage: str, options: SolverOptions) -> StageSolve:
        result = solve_stage(program, stage, options)
        return dataclasses.replace(result, values=(result.values[0], math.nan))

    solution = solve_lexicographic(builder.build(), stage_solver=nan_solver).solution
    assert solution.status is SolveStatus.CHECK_FAILURE
    assert solution.residuals["y[0]"] == math.inf


def test_wrong_number_of_values_is_a_solver_failure() -> None:
    def short(program: LinearProgram, stage: str, options: SolverOptions) -> StageSolve:
        result = solve_stage(program, stage, options)
        return dataclasses.replace(result, values=result.values[:-1])

    solution = solve_lexicographic(corner_program(), stage_solver=short).solution
    assert solution.status is SolveStatus.SOLVER_FAILURE


def test_malformed_stage_lists_are_program_errors() -> None:
    program = corner_program()
    with pytest.raises(ProgramError):
        solve_plan(dataclasses.replace(program, objectives=()))
    builder = ProgramBuilder()
    builder.add_variable("x[0]", 0.0, 1.0)
    builder.add_objective(TIE_BREAK_STAGE, ObjectiveSense.MINIMISE, [("x[0]", 1.0)])
    builder.add_objective("later", ObjectiveSense.MINIMISE, [("x[0]", 1.0)])
    with pytest.raises(ProgramError):
        solve_plan(builder.build())
    assert issubclass(ProgramError, OptimiserError)


def test_run_record() -> None:
    run = solve_lexicographic(corner_program())
    assert isinstance(run, LexicographicRun)
    record = run.as_record()
    solution, stages, options = record["solution"], record["stages"], record["options"]
    assert isinstance(solution, dict) and solution["status"] == "optimal"
    assert isinstance(stages, list)
    assert [s["stage"] for s in stages if isinstance(s, dict)] == ["min", "max"]
    assert isinstance(options, dict) and options["threads"] == 1
    assert record["max_residual"] == run.solution.max_residual
    assert run.seconds > 0.0


# Time per solve ---------------------------------------------------------------------------------


def test_four_stage_solve_time_on_a_prototype_sized_program() -> None:
    program = random_program(7, 255, 135, terms_per_row=(2, 7), stages=4)
    assert len(program.variables) == 255 and len(program.constraints) == 135
    times = []
    for _ in range(15):
        start = time.perf_counter()
        solution = solve_plan(program)
        times.append(time.perf_counter() - start)
        assert solution.accepted
    assert statistics.median(times) < 0.5
