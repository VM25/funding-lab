"""Single-stage solve of a linear program with HiGHS.

One stage objective of a ``LinearProgram`` is solved with HiGHS through its own Python
interface (``highspy``). Every solve is cold: a fresh solver instance receives the whole
program, with the variables and constraints in the program's declared order, and is
discarded afterwards, so no basis, factorisation or option carries from one solve to the
next. The options are fixed (``SolverOptions``): one thread, a fixed random seed, presolve
on, the dual simplex method and no solver output.

The solver's outcome is mapped to a ``SolveStatus``. ``OPTIMAL`` here means only that HiGHS
reports an optimal model status; whether the point is accepted is decided by the
independent check (``marginbound.policies.checker``) and the lexicographic procedure
(``marginbound.policies.lexicographic``). Presolve can declare a feasible program
infeasible or unbounded, so a solve with presolve on that reports infeasible, unbounded or
either is repeated, cold, without presolve, and the repeat's status is reported with the
first one recorded beside it.

HiGHS writes a one-time copyright banner to standard output when the first solver instance
of a process is created; solve logs are switched off by the options.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import highspy
import numpy as np
from highspy.highs import HighsError

from marginbound.policies.plantypes import (
    LinearProgram,
    ObjectiveSense,
    ProgramError,
    SolveStatus,
)

type OptionValue = bool | int | float | str
"""Value of a HiGHS option."""

DUAL_SIMPLEX: Final = 1
"""HiGHS ``simplex_strategy`` code of the dual simplex method."""


@dataclass(frozen=True, slots=True)
class SolverOptions:
    """Fixed options of every HiGHS solve.

    Attributes:
        random_seed: HiGHS random seed.
        presolve: HiGHS presolve setting, ``"on"`` or ``"off"``.
        time_limit: Wall-clock limit of one solve, seconds; ``math.inf`` for none.
        iteration_limit: Simplex iteration limit of one solve; ``None`` for the HiGHS
            default.
        feasibility_tolerance: HiGHS primal and dual feasibility tolerance; ``None`` for
            the HiGHS defaults.

    Raises:
        ProgramError: If an option is out of range.
    """

    random_seed: int = 0
    presolve: str = "on"
    time_limit: float = math.inf
    iteration_limit: int | None = None
    feasibility_tolerance: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise ProgramError(f"random_seed must be an integer, got {self.random_seed!r}")
        if not 0 <= self.random_seed <= 2_147_483_647:
            raise ProgramError(f"random_seed {self.random_seed} out of range")
        if self.presolve not in ("on", "off"):
            raise ProgramError(f"presolve must be 'on' or 'off', got {self.presolve!r}")
        if math.isnan(self.time_limit) or self.time_limit < 0.0:
            raise ProgramError(f"time_limit must be non-negative, got {self.time_limit!r}")
        if self.iteration_limit is not None and (
            isinstance(self.iteration_limit, bool)
            or not isinstance(self.iteration_limit, int)
            or self.iteration_limit < 0
        ):
            raise ProgramError(f"invalid iteration_limit {self.iteration_limit!r}")
        tolerance = self.feasibility_tolerance
        if tolerance is not None and (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, int | float)
            or not (math.isfinite(tolerance) and tolerance > 0.0)
        ):
            raise ProgramError(f"invalid feasibility_tolerance {tolerance!r}")

    def refined(self) -> SolverOptions:
        """The same options with the feasibility tolerances at ``REFINED_TOLERANCE``, the
        options of the one repeat of a lexicographic solve that a solver tolerance may have
        made fail."""
        return dataclasses.replace(self, feasibility_tolerance=REFINED_TOLERANCE)

    def highs_options(self) -> Mapping[str, OptionValue]:
        """Every HiGHS option set on a solver instance, in the order it is set."""
        options: dict[str, OptionValue] = {
            "output_flag": False,
            "log_to_console": False,
            "threads": 1,
            "random_seed": self.random_seed,
            "presolve": self.presolve,
            "solver": "simplex",
            "simplex_strategy": DUAL_SIMPLEX,
        }
        if math.isfinite(self.time_limit):
            options["time_limit"] = float(self.time_limit)
        if self.iteration_limit is not None:
            options["simplex_iteration_limit"] = self.iteration_limit
        if self.feasibility_tolerance is not None:
            options["primal_feasibility_tolerance"] = float(self.feasibility_tolerance)
            options["dual_feasibility_tolerance"] = float(self.feasibility_tolerance)
        return MappingProxyType(options)

    def as_record(self) -> dict[str, OptionValue]:
        """Plain-data form: the HiGHS options and the HiGHS version."""
        record = dict(self.highs_options())
        record["highs_version"] = highs_version()
        return record


REFINED_TOLERANCE: Final = 1e-10
"""Primal and dual feasibility tolerance of a repeated lexicographic solve: four orders of
magnitude inside the hold tolerance ``HOLD_ABSOLUTE``, so that a stage optimum is accurate
well within the tolerance at which the next stage holds it."""

DEFAULT_OPTIONS: Final = SolverOptions()
"""Options of every production solve."""


def highs_version() -> str:
    """Version of the HiGHS library, ``major.minor.patch``."""
    return (
        f"{highspy.HIGHS_VERSION_MAJOR}.{highspy.HIGHS_VERSION_MINOR}.{highspy.HIGHS_VERSION_PATCH}"
    )


@dataclass(frozen=True, slots=True)
class StageSolve:
    """Outcome of one cold solve of one stage objective.

    Attributes:
        stage: Stage name.
        status: ``OPTIMAL``, ``INFEASIBLE``, ``UNBOUNDED`` or ``SOLVER_FAILURE``; never
            ``CHECK_FAILURE``, which only the independent check assigns.
        values: Value of every variable in the program's order when the status is
            ``OPTIMAL``; empty otherwise.
        objective: Objective value reported by the solver, the stage constant included;
            ``nan`` unless the status is ``OPTIMAL``.
        model_status: HiGHS model status text.
        iterations: Simplex iterations reported by HiGHS; ``-1`` when none is available.
        seconds: Wall-clock time of the solve, model transfer included.
        message: Diagnostics for a status other than ``OPTIMAL``; empty otherwise.
        presolved_status: HiGHS model status text of the first solve, with presolve,
            when it reported infeasible, unbounded or either and the stage was solved
            again without presolve; empty otherwise.
    """

    stage: str
    status: SolveStatus
    values: tuple[float, ...]
    objective: float
    model_status: str
    iterations: int
    seconds: float
    message: str = ""
    presolved_status: str = ""

    def __post_init__(self) -> None:
        if self.status is SolveStatus.CHECK_FAILURE:
            raise ProgramError("a stage solve reports no check failure")
        if self.status is SolveStatus.OPTIMAL and self.message:
            raise ProgramError("an optimal stage solve carries no message")

    @property
    def optimal(self) -> bool:
        """True when HiGHS reported an optimal solution."""
        return self.status is SolveStatus.OPTIMAL

    def as_record(self) -> dict[str, str | int | float]:
        """Plain-data form, values excluded."""
        return {
            "stage": self.stage,
            "status": self.status.value,
            "objective": self.objective,
            "model_status": self.model_status,
            "iterations": self.iterations,
            "seconds": self.seconds,
            "message": self.message,
            "presolved_status": self.presolved_status,
        }


_STATUS: Final[Mapping[highspy.HighsModelStatus, SolveStatus]] = MappingProxyType(
    {
        highspy.HighsModelStatus.kOptimal: SolveStatus.OPTIMAL,
        highspy.HighsModelStatus.kModelEmpty: SolveStatus.OPTIMAL,
        highspy.HighsModelStatus.kInfeasible: SolveStatus.INFEASIBLE,
        highspy.HighsModelStatus.kUnbounded: SolveStatus.UNBOUNDED,
    }
)
"""HiGHS model statuses with a definite outcome; every other status is a solver failure,
except ``kUnboundedOrInfeasible``. A solve with presolve on that reports infeasible,
unbounded or either is repeated without presolve."""


def _model(program: LinearProgram, stage: str) -> highspy.HighsLp:
    objective = program.objective(stage)
    starts, rows, values = program.to_csc()
    column_lower, column_upper = program.column_bounds()
    row_lower, row_upper = program.row_bounds()
    if np.iinfo(np.int32).max < max(len(rows), len(program.constraints)):
        raise ProgramError("the program is too large for 32-bit HiGHS indices")
    model = highspy.HighsLp()
    model.num_col_ = len(program.variables)
    model.num_row_ = len(program.constraints)
    model.sense_ = (
        highspy.ObjSense.kMaximize
        if objective.sense is ObjectiveSense.MAXIMISE
        else highspy.ObjSense.kMinimize
    )
    model.offset_ = objective.constant
    model.col_cost_ = program.objective_vector(stage)
    model.col_lower_ = column_lower
    model.col_upper_ = column_upper
    model.row_lower_ = row_lower
    model.row_upper_ = row_upper
    model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    model.a_matrix_.num_col_ = len(program.variables)
    model.a_matrix_.num_row_ = len(program.constraints)
    model.a_matrix_.start_ = starts.astype(np.int32)
    model.a_matrix_.index_ = rows.astype(np.int32)
    model.a_matrix_.value_ = values
    return model


@dataclass(frozen=True, slots=True)
class _Run:
    status: SolveStatus
    values: tuple[float, ...]
    objective: float
    model_status: str
    iterations: int
    message: str
    retry: bool


def _run(model: highspy.HighsLp, settings: Mapping[str, OptionValue]) -> _Run:
    highs = highspy.Highs()  # type: ignore[no-untyped-call]
    try:
        for name, value in settings.items():
            if highs.setOptionValue(name, value) == highspy.HighsStatus.kError:
                return _Run(
                    SolveStatus.SOLVER_FAILURE, (), math.nan, "", -1, f"option {name}", False
                )
        if highs.passModel(model) == highspy.HighsStatus.kError:
            return _Run(SolveStatus.SOLVER_FAILURE, (), math.nan, "", -1, "model rejected", False)
        run_status = highs.run()
        model_status = highs.getModelStatus()
        text = highs.modelStatusToString(model_status)
        info = highs.getInfo()
        iterations = int(info.simplex_iteration_count)
        if run_status == highspy.HighsStatus.kError:
            return _Run(
                SolveStatus.SOLVER_FAILURE,
                (),
                math.nan,
                text,
                iterations,
                f"HiGHS run returned an error (model status {text})",
                False,
            )
        if model_status == highspy.HighsModelStatus.kUnboundedOrInfeasible:
            return _Run(
                SolveStatus.SOLVER_FAILURE,
                (),
                math.nan,
                text,
                iterations,
                "HiGHS reported the program unbounded or infeasible",
                True,
            )
        status = _STATUS.get(model_status, SolveStatus.SOLVER_FAILURE)
        if status is not SolveStatus.OPTIMAL:
            message = f"HiGHS model status {text}"
            retry = status in (SolveStatus.INFEASIBLE, SolveStatus.UNBOUNDED)
            return _Run(status, (), math.nan, text, iterations, message, retry)
        solution = highs.getSolution()
        values = tuple(float(v) for v in solution.col_value)
        if model.num_col_ and (not solution.value_valid or len(values) != model.num_col_):
            return _Run(
                SolveStatus.SOLVER_FAILURE,
                (),
                math.nan,
                text,
                iterations,
                "HiGHS reported optimal without a primal solution",
                False,
            )
        return _Run(
            SolveStatus.OPTIMAL,
            values,
            float(info.objective_function_value),
            text,
            iterations,
            "",
            False,
        )
    finally:
        highs.clear()


def solve_stage(
    program: LinearProgram, stage: str, options: SolverOptions = DEFAULT_OPTIONS
) -> StageSolve:
    """Solve one stage objective of ``program`` with a cold HiGHS solve.

    The program is passed with its variables and constraints in declared order and the
    stage's sense and constant. When a solve with presolve on reports the program
    infeasible, unbounded, or one of the two without telling which, the stage is solved
    again, cold, without presolve: that solve's status is reported and the first one is
    kept in ``presolved_status``.

    Raises:
        ProgramError: If the program has no such stage or is too large for HiGHS.
    """
    model = _model(program, stage)
    start = time.perf_counter()
    presolved = ""
    try:
        settings = options.highs_options()
        result = _run(model, settings)
        if result.retry and settings["presolve"] != "off":
            presolved = result.model_status
            result = _run(model, {**settings, "presolve": "off"})
    except (RuntimeError, ValueError, TypeError, HighsError) as error:
        return StageSolve(
            stage=stage,
            status=SolveStatus.SOLVER_FAILURE,
            values=(),
            objective=math.nan,
            model_status="",
            iterations=-1,
            seconds=time.perf_counter() - start,
            message=f"HiGHS raised {type(error).__name__}: {error}",
            presolved_status=presolved,
        )
    return StageSolve(
        stage=stage,
        status=result.status,
        values=result.values,
        objective=result.objective,
        model_status=result.model_status,
        iterations=result.iterations,
        seconds=time.perf_counter() - start,
        message=result.message,
        presolved_status=presolved,
    )
