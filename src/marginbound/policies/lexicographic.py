"""Lexicographic solve of a staged linear program by sequential cold solves.

The stages of a ``LinearProgram`` are solved in order, each by a cold solve
(``marginbound.policies.solver.solve_stage``) of the program with every hold row appended so
far. After each stage but the last, the stage is held at its optimum ``v*``, recomputed
exactly from the stage's solution: a minimised stage by ``terms <= v* + tol(v*)`` and a
maximised one by ``terms >= v* - tol(v*)``, with ``tol(v) = max(1e-6, 1e-7 |v|)``
(``hold_tolerance``). Directly after the hold of the day-0 unmet stage, every day-0 unmet
amount ``u`` is held individually by ``u <= u* + tol(u*)``: each cash obligation class in
settlement order, then each location's unmet coverage in the program's variable order.

A solution is accepted (``SolveStatus.OPTIMAL``) only when every stage is reported optimal,
every stage value recomputed from its solution agrees with the solver's value within
``CHECK_TOLERANCE``, and the independent check (``marginbound.policies.checker``) finds
every constraint of the program solved at that stage, hold rows included, and every bound
satisfied within ``CHECK_TOLERANCE`` at the values of every stage: an earlier stage's point
is checked before its value is held, so that every stage value recorded, held and compared
comes from a checked point. Any other outcome is a computational status;
``require_accepted`` turns it into a ``SolverError``.

The program is feasible by construction, so a held stage reported infeasible, or a point
outside ``CHECK_TOLERANCE``, can come from a stage optimum computed at the solver's default
feasibility tolerances: a hold of ``1e-6`` is only as good as the optimum it holds. Such an
outcome is followed by one repeat of the whole sequence, cold, with the primal and dual
feasibility tolerances at ``REFINED_TOLERANCE``; the repeat's outcome is the result and the
first attempt is kept in the run. The hold and check tolerances are never changed.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from marginbound.institution.inventory import REPO_POOL, STANDBY_POOL, Location, custodian
from marginbound.policies.checker import (
    CheckReport,
    StageReconciliation,
    check_point,
    reconcile_stage,
)
from marginbound.policies.plantypes import (
    TIE_BREAK_STAGE,
    UNMET_CLASSES,
    Constraint,
    LinearProgram,
    ObjectiveSense,
    PlanSolution,
    ProgramError,
    RowSense,
    SolverError,
    SolveStatus,
    VariableFamily,
    hold_row,
    hold_tolerance,
    hold_unmet_cover_row,
    hold_unmet_row,
    location_token,
    parse_name,
    unmet_name,
    unmet_stage,
)
from marginbound.policies.solver import (
    DEFAULT_OPTIONS,
    SolverOptions,
    StageSolve,
    solve_stage,
)
from marginbound.simulation.plain import PlainValue

type StageSolver = Callable[[LinearProgram, str, SolverOptions], StageSolve]
"""Function solving one stage of a program: ``solve_stage`` or a substitute with the same
contract."""

_CUSTODIAN_PREFIX = "custodian."


def _location(token: str) -> Location:
    if token == location_token(REPO_POOL):
        return REPO_POOL
    if token == location_token(STANDBY_POOL):
        return STANDBY_POOL
    if token.startswith(_CUSTODIAN_PREFIX):
        location = custodian(token[len(_CUSTODIAN_PREFIX) :])
        if location_token(location) == token:
            return location
    raise ProgramError(f"{token!r} is not a location token")


def day_zero_unmet_holds(program: LinearProgram) -> tuple[tuple[str, str], ...]:
    """``(hold row name, variable name)`` of every day-0 unmet amount of ``program`` that is
    held individually after the day-0 unmet stage: ``unmet[class,0]`` for each class in
    settlement order, then ``unmet_cover[location,0]`` in the program's variable order.
    A program without such variables has none.

    Raises:
        ProgramError: If an ``unmet_cover`` name does not name a location.
    """
    present = set(program.variable_names)
    pairs = [
        (hold_unmet_row(kind), unmet_name(kind, 0))
        for kind in UNMET_CLASSES
        if unmet_name(kind, 0) in present
    ]
    prefix = f"{VariableFamily.UNMET_COVER.value}["
    for name in program.variable_names:
        if not name.startswith(prefix):
            continue
        _, keys = parse_name(name)
        if len(keys) == 2 and keys[1] == "0":
            pairs.append((hold_unmet_cover_row(_location(keys[0])), name))
    return tuple(pairs)


def stage_hold(program: LinearProgram, stage: str, value: float) -> Constraint:
    """``hold[stage]``: the stage's terms at most ``value + hold_tolerance(value)`` for a
    minimised stage, at least ``value - hold_tolerance(value)`` for a maximised one, the
    stage constant moved to the right-hand side.

    Raises:
        ProgramError: If the stage is unknown or ``value`` is not finite.
    """
    if not math.isfinite(value):
        raise ProgramError(f"cannot hold stage {stage} at {value!r}")
    objective = program.objective(stage)
    tolerance = hold_tolerance(value)
    if objective.sense is ObjectiveSense.MINIMISE:
        return Constraint(
            hold_row(stage), RowSense.LE, value + tolerance - objective.constant, objective.terms
        )
    return Constraint(
        hold_row(stage), RowSense.GE, value - tolerance - objective.constant, objective.terms
    )


def variable_hold(program: LinearProgram, row: str, variable: str, value: float) -> Constraint:
    """``row``: ``variable <= value + hold_tolerance(value)``.

    Raises:
        ProgramError: If the variable is unknown or ``value`` is not finite.
    """
    if not math.isfinite(value):
        raise ProgramError(f"cannot hold {variable} at {value!r}")
    return Constraint(
        row, RowSense.LE, value + hold_tolerance(value), ((program.index(variable), 1.0),)
    )


def with_rows(program: LinearProgram, rows: Sequence[Constraint]) -> LinearProgram:
    """``program`` with ``rows`` appended in order.

    Raises:
        ProgramError: If a name repeats or a row refers to a variable out of range.
    """
    return program.with_rows(rows)


@dataclass(frozen=True, slots=True)
class LexicographicRun:
    """Every stage of one lexicographic solve.

    Attributes:
        solution: The result.
        program: The program with every hold row appended before the last stage solved.
        stage_solves: Outcome of each stage solved, in order.
        reconciliations: Stage value recomputed against the solver's, for each stage
            solved optimally, in order.
        check: Independent check of ``solution.values`` against ``program``; ``None`` when
            no stage produced values.
        options: Solver options.
        stage_checks: Largest residual of the independent check of each stage's point
            against the program it was solved on, by stage, for each stage checked.
        first_attempt: The first attempt, when the sequence was repeated with refined
            tolerances; ``None`` otherwise.
    """

    solution: PlanSolution
    program: LinearProgram
    stage_solves: tuple[StageSolve, ...]
    reconciliations: tuple[StageReconciliation, ...]
    check: CheckReport | None
    options: SolverOptions = field(default=DEFAULT_OPTIONS)
    stage_checks: Mapping[str, float] = field(default_factory=dict)
    first_attempt: LexicographicRun | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage_checks", MappingProxyType(dict(self.stage_checks)))

    @property
    def seconds(self) -> float:
        """Wall-clock time of the stage solves, those of a first attempt included."""
        first = self.first_attempt.seconds if self.first_attempt is not None else 0.0
        return math.fsum((first, *(s.seconds for s in self.stage_solves)))

    @property
    def solves(self) -> int:
        """Stage solves, those of a first attempt included."""
        first = self.first_attempt.solves if self.first_attempt is not None else 0
        return first + len(self.stage_solves)

    @property
    def repeated(self) -> bool:
        """Whether the sequence was repeated with refined tolerances."""
        return self.first_attempt is not None

    @property
    def stage_values_by_solve(self) -> Mapping[str, Mapping[str, float]]:
        """Values of every variable by name at the solution of each stage solved
        optimally."""
        return MappingProxyType(
            {
                s.stage: self.program.values_by_name(s.values)
                for s in self.stage_solves
                if s.optimal and len(s.values) == len(self.program.variables)
            }
        )

    def diagnostics(self) -> dict[str, PlainValue]:
        """Plain-data form of the diagnostics, the solution excluded: every stage solve,
        the reconciliation gap of every stage, the largest residual of every stage's point
        and of the final point, the options, the time and any first attempt."""
        first = self.first_attempt
        return {
            "stages": [dict(s.as_record()) for s in self.stage_solves],
            "reconciliation_gaps": {r.stage: r.gap for r in self.reconciliations},
            "stage_residuals": dict(self.stage_checks),
            "max_residual": self.check.max_residual if self.check is not None else None,
            "worst_residual": self.check.worst if self.check is not None else "",
            "options": dict(self.options.as_record()),
            "seconds": self.seconds,
            "first_attempt": None
            if first is None
            else {"message": first.solution.message, **first.diagnostics()},
        }

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form of the solution and the diagnostics."""
        return {"solution": self.solution.as_record(), **self.diagnostics()}


def _validate_stages(program: LinearProgram) -> tuple[str, ...]:
    stages = program.stage_names
    if not stages:
        raise ProgramError("the program has no stage objective")
    if TIE_BREAK_STAGE in stages and stages[-1] != TIE_BREAK_STAGE:
        raise ProgramError("the tie-break stage must be the last stage")
    return stages


def _finish(
    program: LinearProgram,
    solves: Sequence[StageSolve],
    reconciliations: Sequence[StageReconciliation],
    values: tuple[float, ...],
    stage_values: Mapping[str, float],
    options: SolverOptions,
    status: SolveStatus | None,
    message: str,
    stage_checks: Mapping[str, float],
    check: CheckReport | None = None,
) -> LexicographicRun:
    if check is None and values:
        check = check_point(program, values)
    if status is None:
        if check is not None and check.passed:
            status, message = SolveStatus.OPTIMAL, ""
        else:
            status = SolveStatus.CHECK_FAILURE
            message = "independent check: " + (
                check.describe() if check is not None else "no values"
            )
    solution = PlanSolution(
        status=status,
        values=program.values_by_name(values) if values else {},
        stage_values=stage_values,
        residuals=check.residuals if check is not None else {},
        message=message,
    )
    return LexicographicRun(
        solution=solution,
        program=program,
        stage_solves=tuple(solves),
        reconciliations=tuple(reconciliations),
        check=check,
        options=options,
        stage_checks=stage_checks,
    )


def _repeatable(run: LexicographicRun) -> bool:
    """Whether the outcome may come from a stage optimum computed at the solver's default
    feasibility tolerances: a held stage reported infeasible, or a point outside the check
    tolerance."""
    status = run.solution.status
    if status is SolveStatus.CHECK_FAILURE:
        return True
    return status is SolveStatus.INFEASIBLE and len(run.stage_solves) > 1


def _sequence(
    program: LinearProgram, stages: Sequence[str], options: SolverOptions, stage_solver: StageSolver
) -> LexicographicRun:
    current = program
    solves: list[StageSolve] = []
    reconciliations: list[StageReconciliation] = []
    stage_values: dict[str, float] = {}
    stage_checks: dict[str, float] = {}
    values: tuple[float, ...] = ()

    def stop(status: SolveStatus, message: str) -> LexicographicRun:
        return _finish(
            current,
            solves,
            reconciliations,
            values,
            stage_values,
            options,
            status,
            message,
            stage_checks,
        )

    for position, stage in enumerate(stages):
        result = stage_solver(current, stage, options)
        solves.append(result)
        if not result.optimal:
            return stop(result.status, f"stage {stage}: {result.message}")
        if len(result.values) != len(current.variables):
            return stop(
                SolveStatus.SOLVER_FAILURE,
                f"stage {stage}: {len(result.values)} values for "
                f"{len(current.variables)} variables",
            )
        values = result.values
        reconciliation = reconcile_stage(current, stage, values, result.objective)
        reconciliations.append(reconciliation)
        stage_values[stage] = reconciliation.recomputed
        if not reconciliation.passed:
            return stop(SolveStatus.CHECK_FAILURE, reconciliation.describe())
        if not all(math.isfinite(v) for v in values):
            return stop(SolveStatus.CHECK_FAILURE, f"stage {stage}: a value is not finite")
        check = check_point(current, values)
        stage_checks[stage] = check.max_residual
        if position == len(stages) - 1:
            return _finish(
                current,
                solves,
                reconciliations,
                values,
                stage_values,
                options,
                None,
                "",
                stage_checks,
                check,
            )
        if not check.passed:
            return stop(
                SolveStatus.CHECK_FAILURE, f"stage {stage}: independent check: {check.describe()}"
            )
        holds = [stage_hold(current, stage, reconciliation.recomputed)]
        if stage == unmet_stage(0):
            holds.extend(
                variable_hold(current, row, variable, values[current.index(variable)])
                for row, variable in day_zero_unmet_holds(current)
            )
        current = with_rows(current, holds)
    raise ProgramError("the program has no stage objective")


def solve_lexicographic(
    program: LinearProgram,
    options: SolverOptions = DEFAULT_OPTIONS,
    *,
    stage_solver: StageSolver = solve_stage,
) -> LexicographicRun:
    """Solve the stages of ``program`` in order by sequential cold solves, holding each
    earlier stage and the day-0 unmet amounts, checking each stage's point independently
    before it is held and the final point at the end.

    A stage that is not solved optimally ends the solve with its status; the solution then
    holds the values of the last stage solved, if any. A stage value that does not
    reconcile, a non-finite value, or a failed independent check gives
    ``SolveStatus.CHECK_FAILURE``. A held stage reported infeasible or a failed check is
    followed by one repeat of the sequence with ``options.refined()``, unless the options
    are already refined; the repeat's outcome is returned with the first attempt in
    ``first_attempt``.

    Raises:
        ProgramError: If the program has no stage, or the tie-break stage is not last.
    """
    stages = _validate_stages(program)
    run = _sequence(program, stages, options, stage_solver)
    refined = options.refined()
    if not _repeatable(run) or refined == options:
        return run
    repeat = _sequence(program, stages, refined, stage_solver)
    return dataclasses.replace(repeat, first_attempt=run)


def solve_plan(program: LinearProgram, options: SolverOptions = DEFAULT_OPTIONS) -> PlanSolution:
    """The ``PlanSolution`` of ``solve_lexicographic``.

    Raises:
        ProgramError: If the program has no stage, or the tie-break stage is not last.
    """
    return solve_lexicographic(program, options).solution


def require_accepted(solution: PlanSolution) -> PlanSolution:
    """``solution`` when it is accepted.

    Raises:
        SolverError: For any status other than ``OPTIMAL``; the decision has a
            computational status and is never a financial failure.
    """
    if not solution.accepted:
        raise SolverError(f"plan not accepted ({solution.status.value}): {solution.message}")
    return solution
