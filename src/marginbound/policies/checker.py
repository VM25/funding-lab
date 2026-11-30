"""Independent arithmetic check of a solution of a linear program.

The check recomputes, from the program's own coefficients and the returned values and
without any quantity reported by the solver, the violation of every constraint and of every
variable bound, and the value of a stage objective. Sums are exact (``math.fsum``). A
non-finite value or activity is a violation of infinite size.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from marginbound.policies.plantypes import (
    CHECK_TOLERANCE,
    Constraint,
    LinearProgram,
    ProgramError,
    RowSense,
    StageObjective,
    Variable,
)


def _point(program: LinearProgram, values: Sequence[float]) -> tuple[float, ...]:
    if len(values) != len(program.variables):
        raise ProgramError(f"{len(values)} values for {len(program.variables)} variables")
    return tuple(float(v) for v in values)


def _sum(terms: Sequence[tuple[int, float]], x: Sequence[float]) -> float:
    products = [coefficient * x[k] for k, coefficient in terms]
    if not all(math.isfinite(p) for p in products):
        return math.nan
    return math.fsum(products)


def constraint_violation(constraint: Constraint, x: Sequence[float]) -> float:
    """Distance of the activity of ``constraint`` at ``x`` outside its bound; zero when it
    holds and ``inf`` when the activity is not finite."""
    activity = _sum(constraint.terms, x)
    if not math.isfinite(activity):
        return math.inf
    if constraint.sense is RowSense.LE:
        return max(activity - constraint.rhs, 0.0)
    if constraint.sense is RowSense.GE:
        return max(constraint.rhs - activity, 0.0)
    return abs(activity - constraint.rhs)


def bound_violation(variable: Variable, value: float) -> float:
    """Distance of ``value`` outside the bounds of ``variable``; zero within them and
    ``inf`` for a value that is not finite."""
    if not math.isfinite(value):
        return math.inf
    return max(variable.lower - value, value - variable.upper, 0.0)


def objective_value(objective: StageObjective, x: Sequence[float]) -> float:
    """Value of a stage objective at ``x``, the constant included, summed exactly;
    ``nan`` when a term is not finite."""
    total = _sum(objective.terms, x)
    if not math.isfinite(total):
        return math.nan
    return math.fsum((objective.constant, total))


@dataclass(frozen=True, slots=True)
class CheckReport:
    """Violations of every constraint and bound at one point.

    Attributes:
        constraint_residuals: Violation of each constraint, by constraint name.
        bound_residuals: Violation of each variable's bounds, by variable name.
        tolerance: Largest violation accepted.
    """

    constraint_residuals: Mapping[str, float]
    bound_residuals: Mapping[str, float]
    tolerance: float = CHECK_TOLERANCE
    _residuals: Mapping[str, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "constraint_residuals", MappingProxyType(dict(self.constraint_residuals))
        )
        object.__setattr__(self, "bound_residuals", MappingProxyType(dict(self.bound_residuals)))
        if not self.constraint_residuals.keys().isdisjoint(self.bound_residuals.keys()):
            raise ProgramError("a constraint and a variable share a name")
        if not (math.isfinite(self.tolerance) and self.tolerance >= 0.0):
            raise ProgramError(f"invalid tolerance {self.tolerance!r}")
        object.__setattr__(
            self,
            "_residuals",
            MappingProxyType({**self.constraint_residuals, **self.bound_residuals}),
        )

    @property
    def residuals(self) -> Mapping[str, float]:
        """Every violation, constraints first, by name."""
        return self._residuals

    @property
    def max_residual(self) -> float:
        """Largest violation; zero for an empty program."""
        return max(self.residuals.values(), default=0.0)

    @property
    def worst(self) -> str:
        """Name of the largest violation (the first in order on a tie); empty when there is
        none."""
        residuals = self.residuals
        if not residuals:
            return ""
        return max(residuals, key=lambda name: residuals[name])

    @property
    def failures(self) -> tuple[str, ...]:
        """Names whose violation exceeds the tolerance, in order."""
        return tuple(name for name, r in self.residuals.items() if not r <= self.tolerance)

    @property
    def passed(self) -> bool:
        """True when every violation is within the tolerance."""
        return not self.failures

    def describe(self) -> str:
        """One-line summary of the failures."""
        failures = self.failures
        if not failures:
            return f"every residual within {self.tolerance:g}"
        shown = ", ".join(f"{name}={self.residuals[name]:.3e}" for name in failures[:5])
        more = f" and {len(failures) - 5} more" if len(failures) > 5 else ""
        return f"{len(failures)} residuals above {self.tolerance:g}: {shown}{more}"


def check_point(
    program: LinearProgram, values: Sequence[float], tolerance: float = CHECK_TOLERANCE
) -> CheckReport:
    """Violation of every constraint and every bound of ``program`` at ``values`` (in the
    program's variable order).

    Raises:
        ProgramError: If the number of values does not match the program, or a constraint
            and a variable share a name.
    """
    x = _point(program, values)
    return CheckReport(
        constraint_residuals=_constraint_residuals(program, x),
        bound_residuals=_bound_residuals(program, x),
        tolerance=tolerance,
    )


def _constraint_residuals(program: LinearProgram, x: tuple[float, ...]) -> dict[str, float]:
    """``constraint_violation`` of every constraint at ``x``, by name, in order.

    The products ``coefficient * x[k]`` are formed for every coefficient of the matrix at
    once; each row's activity is then the exact sum of its own products, as in
    ``constraint_violation``, so every residual is the same number."""
    constraints = program.constraints
    if not constraints:
        return {}
    rows, cols, vals = program.coefficient_triplets()
    point = np.asarray(x, dtype=np.float64)
    with np.errstate(all="ignore"):
        products = vals * point[cols]
    ends = np.cumsum(np.bincount(rows, minlength=len(constraints))).tolist()
    broken = set(rows[~np.isfinite(products)].tolist())
    terms = products.tolist()
    residuals: dict[str, float] = {}
    start = 0
    for k, constraint in enumerate(constraints):
        end = ends[k]
        if k in broken:
            residuals[constraint.name] = math.inf
        else:
            residuals[constraint.name] = _violation(constraint, math.fsum(terms[start:end]))
        start = end
    return residuals


def _violation(constraint: Constraint, activity: float) -> float:
    if not math.isfinite(activity):
        return math.inf
    if constraint.sense is RowSense.LE:
        return max(activity - constraint.rhs, 0.0)
    if constraint.sense is RowSense.GE:
        return max(constraint.rhs - activity, 0.0)
    return abs(activity - constraint.rhs)


def _bound_residuals(program: LinearProgram, x: tuple[float, ...]) -> dict[str, float]:
    """``bound_violation`` of every variable at ``x``, by name, in order: ``max(lower - x,
    x - upper, 0.0)`` evaluated element-wise with the comparisons of ``max``, so that the
    first of equal values is kept as ``max`` keeps it, and ``inf`` for a value that is not
    finite."""
    variables = program.variables
    if not variables:
        return {}
    lower, upper = program.column_bounds()
    point = np.asarray(x, dtype=np.float64)
    with np.errstate(all="ignore"):
        below = lower - point
        above = point - upper
        worst = np.where(above > below, above, below)
        worst = np.where(worst < 0.0, 0.0, worst)
    worst = np.where(np.isfinite(point), worst, math.inf)
    return dict(zip((v.name for v in variables), worst.tolist(), strict=True))


@dataclass(frozen=True, slots=True)
class StageReconciliation:
    """Comparison of a stage value recomputed from the solution with the solver's value.

    Attributes:
        stage: Stage name.
        recomputed: Objective at the solution, summed exactly.
        reported: Objective reported by the solver.
        tolerance: Largest gap accepted.
    """

    stage: str
    recomputed: float
    reported: float
    tolerance: float = CHECK_TOLERANCE

    @property
    def gap(self) -> float:
        """``|recomputed - reported|``; ``inf`` when either is not finite."""
        if not (math.isfinite(self.recomputed) and math.isfinite(self.reported)):
            return math.inf
        return abs(self.recomputed - self.reported)

    @property
    def passed(self) -> bool:
        """True when the gap is within the tolerance."""
        return self.gap <= self.tolerance

    def describe(self) -> str:
        """One-line summary."""
        return (
            f"stage {self.stage}: recomputed {self.recomputed!r}, solver {self.reported!r}, "
            f"gap {self.gap:.3e} (tolerance {self.tolerance:g})"
        )


def reconcile_stage(
    program: LinearProgram,
    stage: str,
    values: Sequence[float],
    reported: float,
    tolerance: float = CHECK_TOLERANCE,
) -> StageReconciliation:
    """Recompute the objective of ``stage`` at ``values`` and compare it with the value the
    solver reported.

    Raises:
        ProgramError: If the stage is unknown or the number of values does not match.
    """
    x = _point(program, values)
    return StageReconciliation(
        stage=stage,
        recomputed=objective_value(program.objective(stage), x),
        reported=float(reported),
        tolerance=tolerance,
    )
