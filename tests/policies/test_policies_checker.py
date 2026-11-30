"""Tests of the independent arithmetic check of a solution."""

from __future__ import annotations

import math

import pytest

from marginbound.policies.checker import (
    CheckReport,
    StageReconciliation,
    bound_violation,
    check_point,
    constraint_violation,
    objective_value,
    reconcile_stage,
)
from marginbound.policies.plantypes import (
    CHECK_TOLERANCE,
    Constraint,
    LinearProgram,
    ObjectiveSense,
    ProgramBuilder,
    ProgramError,
    RowSense,
    Variable,
)


def small_program() -> LinearProgram:
    """Three variables, one row of each sense and a stage with a constant."""
    builder = ProgramBuilder()
    builder.add_variable("x[0]", 0.0, 4.0)
    builder.add_variable("y[0]", -1.0, 2.0)
    builder.add_variable("z[0]")
    builder.add_constraint("le[0]", [("x[0]", 1.0), ("y[0]", 2.0)], RowSense.LE, 5.0)
    builder.add_constraint("ge[0]", [("x[0]", 3.0), ("z[0]", -1.0)], RowSense.GE, 2.0)
    builder.add_constraint("eq[0]", [("y[0]", 1.0), ("z[0]", 1.0)], RowSense.EQ, 1.5)
    builder.add_objective(
        "s", ObjectiveSense.MINIMISE, [("x[0]", 2.0), ("z[0]", -0.5)], constant=1.25
    )
    return builder.build()


def test_feasible_point_has_zero_residuals() -> None:
    report = check_point(small_program(), (1.0, 0.5, 1.0))
    assert report.passed
    assert report.max_residual == 0.0
    assert report.failures == ()
    assert report.worst == "le[0]"
    assert dict(report.constraint_residuals) == {"le[0]": 0.0, "ge[0]": 0.0, "eq[0]": 0.0}
    assert dict(report.bound_residuals) == {"x[0]": 0.0, "y[0]": 0.0, "z[0]": 0.0}
    assert report.describe() == "every residual within 1e-06"


def test_hand_computed_violations() -> None:
    # le: 4 + 2*1.5 = 7 > 5 by 2; ge: 3*4 - 0.25 = 11.75 >= 2 holds;
    # eq: 1.5 + 0.25 = 1.75, off by 0.25; x at its bound; y = 1.5 within [-1, 2].
    report = check_point(small_program(), (4.0, 1.5, 0.25))
    assert report.constraint_residuals["le[0]"] == 2.0
    assert report.constraint_residuals["ge[0]"] == 0.0
    assert report.constraint_residuals["eq[0]"] == 0.25
    assert report.worst == "le[0]"
    assert report.failures == ("le[0]", "eq[0]")
    assert not report.passed
    # ge violated below: 3*0 - 3 = -3 < 2 by 5; y below its lower bound by 0.5; z = 3.
    report = check_point(small_program(), (0.0, -1.5, 3.0))
    assert report.constraint_residuals["ge[0]"] == 5.0
    assert report.bound_residuals["y[0]"] == 0.5
    assert report.bound_residuals["x[0]"] == 0.0
    # Upper bound exceeded: x = 4.5 over 4.
    report = check_point(small_program(), (4.5, 0.5, 1.0))
    assert report.bound_residuals["x[0]"] == 0.5


def test_tolerance_boundary() -> None:
    below = 2.0**-20  # 9.54e-7, within 1e-6
    above = 2.0**-19  # 1.91e-6, outside it
    assert below <= CHECK_TOLERANCE < above
    report = check_point(small_program(), (4.0 + below, 0.25, 1.25))
    assert report.bound_residuals["x[0]"] == below
    assert report.passed
    report = check_point(small_program(), (4.0 + above, 0.25, 1.25))
    assert report.bound_residuals["x[0]"] == above
    assert report.failures == ("x[0]",)


def test_sums_are_exact() -> None:
    builder = ProgramBuilder()
    for name in ("a[0]", "b[0]", "c[0]"):
        builder.add_variable(name, 0.0, 10.0)
    builder.add_constraint(
        "eq[0]", [("a[0]", 1e16), ("b[0]", 1.0), ("c[0]", -1e16)], RowSense.EQ, 1.0
    )
    builder.add_objective(
        "s", ObjectiveSense.MINIMISE, [("a[0]", 1e16), ("b[0]", 1.0), ("c[0]", -1e16)]
    )
    program = builder.build()
    assert 1e16 + 1.0 - 1e16 == 0.0  # naive left-to-right summation loses the unit
    report = check_point(program, (1.0, 1.0, 1.0))
    assert report.constraint_residuals["eq[0]"] == 0.0
    assert objective_value(program.objective("s"), (1.0, 1.0, 1.0)) == 1.0


def test_non_finite_values_are_infinite_violations() -> None:
    report = check_point(small_program(), (math.nan, 0.5, 1.0))
    assert report.bound_residuals["x[0]"] == math.inf
    assert report.constraint_residuals["le[0]"] == math.inf
    assert report.constraint_residuals["ge[0]"] == math.inf
    assert report.constraint_residuals["eq[0]"] == 0.0
    assert not report.passed
    report = check_point(small_program(), (1.0, 0.5, math.inf))
    assert report.bound_residuals["z[0]"] == math.inf
    assert report.max_residual == math.inf


def test_element_functions() -> None:
    row = Constraint("r[0]", RowSense.GE, 1.0, ((0, 2.0), (1, -1.0)))
    assert constraint_violation(row, (0.25, 0.0)) == 0.5
    assert constraint_violation(row, (1.0, 0.0)) == 0.0
    variable = Variable("v[0]", 1.0, 2.0)
    assert bound_violation(variable, 0.75) == 0.25
    assert bound_violation(variable, 2.5) == 0.5
    assert bound_violation(variable, 1.5) == 0.0
    assert bound_violation(Variable("w[0]"), 1e300) == 0.0


def test_wrong_length_is_a_program_error() -> None:
    with pytest.raises(ProgramError):
        check_point(small_program(), (1.0, 0.5))
    with pytest.raises(ProgramError):
        reconcile_stage(small_program(), "s", (1.0,), 0.0)


def test_shared_names_are_refused() -> None:
    with pytest.raises(ProgramError):
        CheckReport({"x[0]": 0.0}, {"x[0]": 0.0})
    with pytest.raises(ProgramError):
        CheckReport({}, {}, tolerance=-1.0)


def test_report_description_lists_failures() -> None:
    report = CheckReport({f"r[{k}]": 1.0 for k in range(7)}, {"x[0]": 0.0})
    text = report.describe()
    assert text.startswith("7 residuals above 1e-06: r[0]=1.000e+00")
    assert text.endswith("and 2 more")
    assert dict(report.residuals) == {**{f"r[{k}]": 1.0 for k in range(7)}, "x[0]": 0.0}


def test_reconciliation() -> None:
    program = small_program()
    # 2*1 - 0.5*1 + 1.25 = 2.75
    exact = reconcile_stage(program, "s", (1.0, 0.5, 1.0), 2.75)
    assert exact.recomputed == 2.75
    assert exact.gap == 0.0 and exact.passed
    near = reconcile_stage(program, "s", (1.0, 0.5, 1.0), 2.75 + 2.0**-20)
    assert near.passed
    far = reconcile_stage(program, "s", (1.0, 0.5, 1.0), 2.75 + 2.0**-19)
    assert not far.passed
    assert "stage s" in far.describe()
    missing = reconcile_stage(program, "s", (math.nan, 0.5, 1.0), 2.75)
    assert math.isnan(missing.recomputed)
    assert missing.gap == math.inf and not missing.passed
    assert not StageReconciliation("s", 1.0, math.inf).passed
    with pytest.raises(ProgramError):
        reconcile_stage(program, "unknown", (1.0, 0.5, 1.0), 0.0)
