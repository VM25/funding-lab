"""Tests of the formulation of the rolling-horizon program.

The programs are solved here stage by stage with SciPy's linear-programming interface to
HiGHS, following the lexicographic protocol of the program: one cold solve per stage in
stage order; after every stage but the tie-break a row holding the stage within
``max(1e-6, 1e-7 |v|)`` of its optimum ``v``; after the first unmet stage, rows holding each
day-0 unmet amount and each day-0 unmet coverage amount within the same tolerance.

Hand-derived benchmark optima account for that protocol: a later stage may use the
tolerance of an earlier one, which moves some day-0 actions by about 1e-6. Each docstring
states where.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from optimiser_testing import (
    CUSTODIAN_A,
    CUSTODIAN_B,
    EQUITY,
    LOCATIONS,
    SECURITIES,
    TREASURIES,
    reference_inputs,
    replaced,
    truncated,
    with_called_deficit,
    with_coupon,
    with_equity_limit,
    with_free,
    with_haircut,
    with_obligation,
    with_requirement,
)
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, vstack

from marginbound.institution.inventory import REPO_POOL, STANDBY_POOL, Location, custodian
from marginbound.policies import plantypes as pt
from marginbound.policies.lexicographic import require_accepted, solve_lexicographic
from marginbound.policies.planning import DEALER_CLASSES
from marginbound.policies.plantypes import (
    CUSHION,
    FAMILY_ROUNDING,
    GENERATED_CLASSES,
    UNMET_CAP_CLASSES,
    UNMET_CLASSES,
    WINDOW_CLASSES,
    CouponFlow,
    DayZeroCoverage,
    InflowPosition,
    KnownInflow,
    KnownObligation,
    LinearProgram,
    ObjectiveSense,
    PlanningInputError,
    PlanningInputs,
    RowSense,
    SolveStatus,
    VariableFamily,
    hold_tolerance,
)
from marginbound.policies.program import (
    FEASIBILITY_SLACK,
    NETTED,
    buffer_unit_value,
    build_program,
    due_amount,
    jointly_curable,
)
from marginbound.policies.solver import SolverOptions, StageSolve, solve_stage
from marginbound.simulation.engine import NETTED_CLASSES
from marginbound.simulation.obligations import ObligationKind

ON = ObligationKind.OVERNIGHT_REPO
TERM = ObligationKind.TERM_REPO
VM = ObligationKind.VARIATION_MARGIN
T_COST = 0.00015
"""Normal Treasury liquidation cost of the reference state."""
EQ_COST = 0.00075
"""Normal equity liquidation cost of the reference state."""
T_NET = 1.0 - T_COST
"""Net sale value of one note unit priced at 1.00."""
EQ_NET = 100.0 * (1.0 - EQ_COST)
"""Net sale value of one equity index unit priced at 100."""
ACTION_FAMILIES = frozenset(
    {
        VariableFamily.PLEDGE,
        VariableFamily.SELL,
        VariableFamily.UNWIND,
        VariableFamily.SUBSTITUTE_IN,
        VariableFamily.SUBSTITUTE_OUT,
        VariableFamily.CASH_DELIVERED,
        VariableFamily.BORROW,
        VariableFamily.DRAW,
    }
)


# Staged solve with SciPy ----------------------------------------------------------------

_OPTIONS: Mapping[str, Any] = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


def _linprog(program: LinearProgram, cost: np.ndarray) -> np.ndarray:
    """Minimise ``cost . x`` over the program's rows and bounds; the solution."""
    starts, rows, values = program.to_csc()
    shape = (len(program.constraints), len(program.variables))
    matrix = csc_matrix((values, rows, starts), shape=shape).tocsr()
    lower, upper = program.row_bounds()
    senses = [c.sense for c in program.constraints]
    le = [k for k, s in enumerate(senses) if s is RowSense.LE]
    ge = [k for k, s in enumerate(senses) if s is RowSense.GE]
    eq = [k for k, s in enumerate(senses) if s is RowSense.EQ]
    blocks = [matrix[le]] if le else []
    if ge:
        blocks.append(-matrix[ge])
    a_ub = vstack(blocks) if blocks else None
    b_ub = np.concatenate([upper[le], -lower[ge]]) if blocks else None
    a_eq = matrix[eq] if eq else None
    b_eq = lower[eq] if eq else None
    col_lower, col_upper = program.column_bounds()
    bounds = [
        (lo, None if math.isinf(up) else up) for lo, up in zip(col_lower, col_upper, strict=True)
    ]
    result = linprog(
        cost,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options=dict(_OPTIONS),
    )
    assert result.status == 0, result.message
    return np.asarray(result.x, dtype=np.float64)


@dataclass(frozen=True)
class Staged:
    """Result of a staged solve."""

    stage_values: Mapping[str, float]
    values: Mapping[str, float]
    program: LinearProgram

    def __getitem__(self, name: str) -> float:
        return self.values[name]


def solve_stages(
    program: LinearProgram, inputs: PlanningInputs, *, through: str | None = None
) -> Staged:
    """Lexicographic solve of the program of ``inputs``, stage by stage, up to and
    including ``through`` (every stage when None)."""
    current = program
    stage_values: dict[str, float] = {}
    x = np.zeros(len(program.variables))
    for stage in pt.stage_names(inputs.n):
        objective = current.objective(stage)
        vector = current.objective_vector(stage)
        if objective.sense is ObjectiveSense.MAXIMISE:
            vector = -vector
        x = _linprog(current, vector)
        value = current.objective_value(stage, list(x))
        stage_values[stage] = value
        if stage == through:
            break
        if stage == pt.TIE_BREAK_STAGE:
            continue
        terms = {current.variables[k].name: coef for k, coef in objective.terms}
        if objective.sense is ObjectiveSense.MINIMISE:
            current = current.with_constraint(
                pt.hold_row(stage), terms, RowSense.LE, value + hold_tolerance(value)
            )
        else:
            current = current.with_constraint(
                pt.hold_row(stage), terms, RowSense.GE, value - hold_tolerance(value)
            )
        if stage == pt.unmet_stage(0):
            named = current.values_by_name(list(x))
            held = [(pt.hold_unmet_row(k), pt.unmet_name(k, 0)) for k in UNMET_CLASSES]
            held.extend(
                (pt.hold_unmet_cover_row(loc), pt.unmet_cover_name(loc, 0))
                for loc in inputs.locations
            )
            for row, name in held:
                current = current.with_constraint(
                    row, {name: 1.0}, RowSense.LE, named[name] + hold_tolerance(named[name])
                )
    return Staged(stage_values, current.values_by_name(list(x)), current)


def worst_residual(program: LinearProgram, values: Mapping[str, float]) -> float:
    """Largest violation of a row or bound at ``values``, recomputed exactly."""
    x = program.values_in_order(values)
    worst = 0.0
    for k, constraint in enumerate(program.constraints):
        worst = max(worst, constraint.violation(program.row_activity(k, x)))
    for variable, value in zip(program.variables, x, strict=True):
        worst = max(worst, variable.lower - value, value - variable.upper)
    return worst


def day_zero_actions(inputs: PlanningInputs, values: Mapping[str, float]) -> dict[str, float]:
    return {name: values[name] for name in pt.day_zero_action_names(inputs)}


def assert_actions(
    inputs: PlanningInputs, values: Mapping[str, float], expected: Mapping[str, float]
) -> None:
    """Every day-0 action within 1e-6 of ``expected`` (zero where not listed)."""
    for name in expected:
        assert name in pt.day_zero_action_names(inputs), name
    for name, value in day_zero_actions(inputs, values).items():
        assert value == pytest.approx(expected.get(name, 0.0), abs=1e-6), name


def tie_break_value(inputs: PlanningInputs, actions: Mapping[str, float]) -> float:
    weights = pt.tie_break_weights(pt.day_zero_action_names(inputs))
    return math.fsum(weights[name] * value for name, value in actions.items())


# Shape and declared order ---------------------------------------------------------------


def test_reference_program_has_the_declared_names_and_size() -> None:
    """At the standard plan length the reference program has 73 variables per day plus
    one buffer quantity per security (369), and 36 rows on day 0 (the unwind acceptance
    test is imposed, its credit unbounded, so one row), 41 on each later day and 8 buffer
    rows (208).

    Non-zeros, counted by hand for the reference (zero rates, so interest terms drop out):
    day 0 has 41 location, 27 inventory, 6 unwind source, 6 substitution, 2 + 2 equity, 2 +
    2 balance, 26 coverage, 9 unwind acceptance (3 held, 3 unwinds, cash delivered,
    incremental balance and unmet coverage at the repo pool; the interest on new borrowing
    is zero) and 8 + 9 + 10 cash coefficients (150); day ``h >= 1`` has ``186 + 5h`` (57
    location, 34 inventory, 9 unwind source, 6 substitution, 4 equity, 6 balance, 2
    capacity, ``h + 1`` standby limit, 3 unwind application, ``26 + 4h`` coverage, 16 + 9 +
    10 cash and 3 cap coefficients); the buffer rows have 16. Total 150 + 794 + 16 = 960.
    No deficit and no netting credit, so no ``new_funding`` or ``deadline_own_cash`` row."""
    inputs = reference_inputs()
    program = build_program(inputs)
    assert program.variable_names == pt.variable_names(inputs)
    assert program.constraint_names == pt.constraint_names(inputs)
    assert program.stage_names == pt.stage_names(5)
    assert len(program.variables) == 369
    assert len(program.constraints) == 208
    assert sum(len(c.terms) for c in program.constraints) == 960
    for h in range(5):
        assert len(pt.day_variable_names(inputs, h)) == 73


def test_truncated_plan_has_no_sellable_rows_and_no_buffer_units() -> None:
    inputs = truncated(reference_inputs(), 1)
    program = build_program(inputs)
    assert program.constraint_names == pt.constraint_names(inputs)
    assert not any(name.startswith("buffer_sellable") for name in program.constraint_names)
    for line in SECURITIES:
        assert program.variable(pt.buffer_units_name(line)).upper == 0.0


def test_bounds_of_the_reference_program() -> None:
    """Day-0 bounds carry the cushion; ineligible pledges, the last day's unwinds and the
    deliveries of cash where nothing is called are fixed at zero."""
    inputs = reference_inputs()
    program = build_program(inputs)

    def upper(name: str) -> float:
        return program.variable(name).upper

    assert upper(pt.borrow_name(0)) == pytest.approx(20.0 - CUSHION, abs=1e-15)
    assert upper(pt.draw_name(0)) == pytest.approx(5.0 - CUSHION, abs=1e-15)
    assert math.isinf(upper(pt.borrow_name(1))) and math.isinf(upper(pt.draw_name(3)))
    assert upper(pt.unmet_name(VM, 0)) == 1.0 + CUSHION
    assert upper(pt.unmet_name(ON, 0)) == 0.0
    assert upper(pt.unmet_name(VM, 2)) == 0.0
    for kind in UNMET_CAP_CLASSES:
        assert math.isinf(upper(pt.unmet_name(kind, 1)))
    assert upper(pt.pledge_name(EQUITY, REPO_POOL, 2)) == 0.0
    assert math.isinf(upper(pt.pledge_name(EQUITY, STANDBY_POOL, 2)))
    assert upper(pt.unwind_name("T5", 4)) == 0.0
    assert math.isinf(upper(pt.unwind_name("T5", 3)))
    for location in LOCATIONS:
        assert upper(pt.cash_delivered_name(location, 0)) == 0.0
        assert math.isinf(upper(pt.cash_delivered_name(location, 1)))
        assert upper(pt.unmet_cover_name(location, 0)) == 0.0
        assert upper(pt.unmet_cover_name(location, 1)) == 0.0
    assert math.isinf(upper(pt.sell_name(EQUITY, 0)))
    assert all(v.lower == 0.0 for v in program.variables)


def test_equity_limit_bounds_sales_and_the_buffer() -> None:
    inputs = with_equity_limit(reference_inputs(), 0.15, 0.20)
    program = build_program(inputs)
    assert program.variable(pt.sell_name(EQUITY, 0)).upper == pytest.approx(0.15 - CUSHION)
    assert program.variable(pt.sell_name(EQUITY, 2)).upper == 0.20
    row = program.constraint(pt.buffer_sale_limit_row(EQUITY))
    assert row.sense is RowSense.LE
    assert row.rhs == pytest.approx(0.15 - CUSHION + 3 * 0.20, abs=1e-15)
    names = {program.variables[k].name for k, _ in row.terms}
    assert names == {pt.buffer_units_name(EQUITY), *(pt.sell_name(EQUITY, s) for s in range(4))}


def test_release_lag_frees_substituted_collateral() -> None:
    """A Treasury substituted out of the pool on day ``h`` is free from ``h + lag``."""
    for lag in (0, 1, 2):
        inputs = replaced(reference_inputs(), release_lag=lag)
        program = build_program(inputs)
        for h in range(5):
            row = program.constraint(pt.inventory_row("T5", h))
            terms = {program.variables[k].name: v for k, v in row.terms}
            outs = {name: v for name, v in terms.items() if name.startswith("substitute_out")}
            if h - lag >= 0:
                assert outs == {pt.substitute_out_name("T5", h - lag): -1.0}
            else:
                assert outs == {}


def test_coverage_row_of_the_repo_pool() -> None:
    """Units unwound on a day still count that day; cash delivered counts cumulatively;
    the incremental balance is secured; the unmet part is the only slack."""
    inputs = reference_inputs()
    program = build_program(inputs)
    row = program.constraint(pt.coverage_row(REPO_POOL, 2))
    terms = {program.variables[k].name: v for k, v in row.terms}
    expected = {
        **{pt.held_name(line, REPO_POOL, 2): 0.95 for line in TREASURIES},
        **{pt.unwind_name(line, 2): 0.95 for line in TREASURIES},
        **{pt.cash_delivered_name(REPO_POOL, s): 1.0 for s in range(3)},
        pt.incremental_balance_name(2): -1.0,
        pt.unmet_cover_name(REPO_POOL, 2): 1.0,
    }
    assert terms.keys() == expected.keys()
    for name, value in expected.items():
        assert terms[name] == pytest.approx(value, abs=1e-15)
    assert row.sense is RowSense.GE
    assert row.rhs == 40.0
    day_zero = program.constraint(pt.coverage_row(REPO_POOL, 0))
    assert day_zero.rhs == 40.0 + CUSHION


def test_equity_counts_in_the_standby_pool_only_through_its_share() -> None:
    inputs = reference_inputs()
    program = build_program(inputs)
    coverage = program.constraint(pt.coverage_row(STANDBY_POOL, 1))
    names = {program.variables[k].name for k, _ in coverage.terms}
    assert pt.held_name(EQUITY, STANDBY_POOL, 1) not in names
    assert pt.equity_counted_name(1) in names
    value = program.constraint(pt.equity_value_row(1))
    terms = {program.variables[k].name: v for k, v in value.terms}
    assert terms[pt.held_name(EQUITY, STANDBY_POOL, 1)] == pytest.approx(-75.0)
    share = program.constraint(pt.equity_share_row(1))
    terms = {program.variables[k].name: v for k, v in share.terms}
    assert terms[pt.standby_balance_name(1)] == -0.5


def test_coupon_forgone_by_a_sale_before_its_record() -> None:
    """A coupon on day 3 forgone by sales up to day 1: the window row of day 3 receives
    the coupon on every entitled unit less the units sold or unwound on days 0 and 1."""
    inputs = with_coupon(reference_inputs(), "T5", 3, 0.0125, forgone_through=1)
    program = build_program(inputs)
    row = program.constraint(pt.window_cash_row(3))
    terms = {program.variables[k].name: v for k, v in row.terms}
    for s in (0, 1):
        assert terms[pt.sell_name("T5", s)] == 0.0125
        assert terms[pt.unwind_name("T5", s)] == 0.0125
    assert terms[pt.sell_name("T5", 2)] == pytest.approx(-T_NET, abs=1e-15)
    assert pt.unwind_name("T5", 3) not in terms
    assert row.rhs == pytest.approx(0.0125 * 40.0, abs=1e-15)


def test_due_amount_raises_day_zero_obligations_by_the_cushion() -> None:
    inputs = with_obligation(reference_inputs(), TERM, 2, 12.0)
    assert due_amount(inputs, VM, 0) == 1.0 + CUSHION
    assert due_amount(inputs, ON, 0) == 0.0
    assert due_amount(inputs, TERM, 2) == 12.0
    with pytest.raises(pt.ProgramError):
        due_amount(inputs, ObligationKind.REPO_DEFICIT_CASH, 0)


# Benchmarks with hand-derived optima ----------------------------------------------------

LENDER = "lender"
W_UNMET_1 = 1e-6
"""Hold tolerance of a stage whose optimum is zero (``max(1e-6, 0)``)."""


def _weights(inputs: PlanningInputs) -> Mapping[str, float]:
    return pt.tie_break_weights(pt.day_zero_action_names(inputs))


def _check_benchmark(
    inputs: PlanningInputs,
    stages: Mapping[str, float],
    actions: Mapping[str, float],
) -> Staged:
    """The benchmark's stage optima and day-0 actions, within 1e-6, both from the staged
    SciPy solve here (every row and bound within 1e-9) and from the production path the
    policy executes (``solve_lexicographic`` with HiGHS, accepted after its independent
    check within ``CHECK_TOLERANCE``)."""
    program = build_program(inputs)
    result = solve_stages(program, inputs)
    assert worst_residual(result.program, result.values) <= 1e-9
    assert set(result.stage_values) == set(pt.stage_names(inputs.n))
    production = solve_lexicographic(program)
    solution = require_accepted(production.solution)
    assert solution.max_residual <= pt.CHECK_TOLERANCE
    assert production.check is not None and production.check.passed
    assert set(solution.stage_values) == set(pt.stage_names(inputs.n))
    tie_break = tie_break_value(inputs, actions)
    for found in (result.stage_values, solution.stage_values):
        for stage, value in stages.items():
            assert found[stage] == pytest.approx(value, abs=1e-6), stage
        assert found[pt.TIE_BREAK_STAGE] == pytest.approx(tie_break, abs=1e-6)
    assert_actions(inputs, result.values, actions)
    assert_actions(inputs, solution.values, actions)
    return result


def test_benchmark_quiet_day() -> None:
    """Reference state, five days: nothing needs doing on day 0.

    Day 0 pays the variation margin of 1.00 (1.00001 with the cushion) from free cash of
    10. No unmet amount on any day: every unmet stage is 0.

    Buffer. Free securities count at net sale value: T2 23 x 0.99985, T5 15 x 0.99985, EQ
    0.40 x 99.925 (77.9643 in all). From day 1 the plan borrows the repo surplus of 2.75
    and draws the standby surplus of 0.93 without new collateral (the day-0 rows keep the
    cushion, the later rows do not); pledging free securities to borrow more loses
    ``(1 - c) / (1 - h) - 1`` per unit drawn. The day-0 margin may be left unmet within the
    hold of the first stage, 1e-6, which adds 1e-6 of cash. Buffer = 10 - 1.00001 + 1e-6 +
    2.75 + 0.93 + 77.9643 = 90.644291.

    Cost 0 at zero rates with no sale. Every borrowing is on a later day, so the tie-break
    leaves every day-0 action at 0, value 0.
    """
    inputs = reference_inputs()
    securities = 23.0 * T_NET + 15.0 * T_NET + 0.40 * EQ_NET
    buffer = 10.0 - 1.0 - CUSHION + W_UNMET_1 + 2.75 + 0.93 + securities
    stages = {**{pt.unmet_stage(h): 0.0 for h in range(5)}, "liquidity_buffer": buffer}
    result = _check_benchmark(inputs, {**stages, "cost": 0.0}, {})
    assert result.stage_values["liquidity_buffer"] == pytest.approx(90.644291, abs=1e-9)


def _withdrawal() -> PlanningInputs:
    one = truncated(reference_inputs(), 1)
    return replaced(
        one,
        obligations=(KnownObligation(ON, 0, 16.0, LENDER),),
        incremental_capacity_today=0.0,
        availability=(0.0,),
        rollover=(0.0,),
        overnight_principal=(0.0,),
        secured_requirement=((24.0,), (0.0,), (3.60,), (2.10,)),
    )


def test_benchmark_withdrawal_of_overnight_funding_on_the_last_plan_day() -> None:
    """One planning day; the lender rolls none of the 16.00 overnight tranche and offers
    no uncommitted borrowing; free cash 10, standby limit 5 undrawn.

    Stage 1. Sales and unwinds settle after the plan, so the only resource is the standby
    draw, at most 5 - 1e-5. Unmet overnight = 16.00001 - 10 - 4.99999 = 1.00002, weighted
    0.95: unmet_0 = 0.950019.

    Stage 2 (one day: the buffer is free cash after the deadline). The draw stays at its
    bound and the overnight amount may be left unmet by 1e-6 more (its hold): buffer =
    1e-6. Stage 3: cost 0.

    Tie-break. With the buffer held only at ``1e-6 - 1e-6 = 0``, the draw falls to
    ``16.00001 - 10 - 1.000021 = 4.999989``. Collateral for it at the standby pool (cushion
    1e-5 on the existing surplus of 0.93): ``0.93 q_T2 + e >= D - 0.92999`` with the equity
    counted ``e <= D / 2`` and worth 75 per index unit. Per unit of value the equity's
    weight (1.390/75) is far below the T2 weight (1.035/0.93), so equity covers half the
    draw: EQ = D / 150 = 0.03333326; T2 = (D / 2 - 0.92999) / 0.93 = 1.68817688.
    """
    inputs = _withdrawal()
    draw = 16.0 + CUSHION - 10.0 - (1.00002 + W_UNMET_1)
    actions = {
        pt.draw_name(0): draw,
        pt.pledge_name(EQUITY, STANDBY_POOL, 0): draw / 150.0,
        pt.pledge_name("T2", STANDBY_POOL, 0): (draw / 2.0 - 0.93 + CUSHION) / 0.93,
    }
    stages = {"unmet_0": 0.95 * 1.00002, "liquidity_buffer": W_UNMET_1, "cost": 0.0}
    result = _check_benchmark(inputs, stages, actions)
    assert actions[pt.draw_name(0)] == pytest.approx(4.999989, abs=1e-12)
    assert result[pt.unmet_name(ON, 0)] == pytest.approx(1.000021, abs=1e-9)


def test_benchmark_independent_amount_call_met_in_securities() -> None:
    """One planning day; a deficit of 0.30 is called at dealer A's custodian; no
    uncommitted capacity and no standby, so nothing can raise cash on the last day.

    Stage 1: free T2 covers the call, nothing unmet. Stage 2: free cash 10 - 1.00001 for
    the margin plus 1e-6 of margin left unmet within the hold: 8.999991; a cash delivery
    against the call would lower it, so the call is met in securities. Cost 0.

    Tie-break. The call is covered when ``0.98 q_T2 + 0.96 q_T5 + w + u >= 0.30001``; the
    unmet coverage may be 1e-6 (its hold), and per unit of value T2 is the cheapest
    (1.0815/0.98 against 1.1808/0.96 for T5 and 1.908 for cash). T2 = 0.300009 / 0.98.
    """
    one = truncated(reference_inputs(), 1)
    inputs = replaced(
        with_called_deficit(one, CUSTODIAN_A, 0.30),
        incremental_capacity_today=0.0,
        standby_available=0.0,
    )
    pledge = (0.30 + CUSHION - W_UNMET_1) / 0.98
    actions = {pt.pledge_name("T2", CUSTODIAN_A, 0): pledge}
    stages = {"unmet_0": 0.0, "liquidity_buffer": 10.0 - 1.0 - CUSHION + W_UNMET_1, "cost": 0.0}
    _check_benchmark(inputs, stages, actions)
    assert pledge == pytest.approx(0.30613163265306, abs=1e-12)


def _maturity() -> PlanningInputs:
    two = truncated(reference_inputs(), 2)
    return replaced(
        with_requirement(two, REPO_POOL, 28.0, from_day=1),
        obligations=(KnownObligation(TERM, 1, 12.0, LENDER),),
        availability=(1.0, 0.0),
        incremental_capacity_today=0.0,
        standby_available=0.0,
        unwind_allowed=False,
    )


def test_benchmark_sale_for_a_term_maturity_tomorrow() -> None:
    """Two planning days; a term tranche of 12.00 matures tomorrow with no renewal; free
    cash 10; no uncommitted borrowing, no standby, no unwind. A sale decided today settles
    tomorrow at the securities window, before the payment.

    Stage 1: no unmet amount on either day (sales of free T2 suffice). Stage 2: a sale
    settling within the plan leaves the buffer unchanged; tomorrow's term amount may be
    left unmet within the hold of unmet_1, ``1e-6 / 0.85``. Buffer = 10 - 12 + 1e-6/0.85 +
    77.9643.

    Stage 3. Sale cost per USD of proceeds: 0.00015/0.99985 for a note, 0.075/99.925 for
    equity, so notes are sold: ``0.99985 s = P`` with ``P = 2 - 1e-6/0.85``; cost
    ``c* = 0.00015 P / 0.99985``.

    Tie-break. Per USD of proceeds the equity weight (1.553/99.925) is far below the T2
    weight (1.472/0.99985), so the tie-break moves proceeds to equity until the cost hold
    ``c* + 1e-6`` binds: ``s_EQ (0.075 - 0.00015 x 99.925 / 0.99985) = 1e-6``, and
    ``s_T2 = (P - 99.925 s_EQ) / 0.99985``; T2 rather than T5 by weight.
    """
    inputs = _maturity()
    proceeds = 2.0 - W_UNMET_1 / 0.85
    cost = T_COST * proceeds / T_NET
    equity = W_UNMET_1 / (100.0 * EQ_COST - T_COST * EQ_NET / T_NET)
    actions = {
        pt.sell_name(EQUITY, 0): equity,
        pt.sell_name("T2", 0): (proceeds - EQ_NET * equity) / T_NET,
    }
    buffer = 10.0 - 12.0 + W_UNMET_1 / 0.85 + 38.0 * T_NET + 0.40 * EQ_NET
    stages = {"unmet_0": 0.0, "unmet_1": 0.0, "liquidity_buffer": buffer, "cost": cost}
    _check_benchmark(inputs, stages, actions)
    assert equity == pytest.approx(1.66642e-5, rel=1e-4)


def test_benchmark_unwind_for_a_term_maturity_tomorrow() -> None:
    """As the sale benchmark, but with no free securities and unwinds allowed: pool
    collateral sold today settles tomorrow and its proceeds pay the maturing tranche.

    Stage 1: nothing unmet; the pool covers 28 tomorrow with up to 15.5 units unwound.
    Stage 2: pool units do not count in the buffer, so the plan unwinds until the proceeds
    reach the lender's dues of tomorrow (12), the application limit; the term amount may
    be left unmet by ``1e-6 / 0.85``. Buffer = 10 + 1e-6/0.85.

    Stage 3 trades the buffer tolerance ``tol = max(1e-6, 1e-7 x buffer)`` for unwind cost:
    proceeds ``12 - tol``, unwind ``(12 - tol) / 0.99985`` of T5 (T5 before T10 by weight);
    cost 0.00015 per unit. The tie-break has nothing left to reduce.
    """
    inputs = with_free(
        with_free(with_free(replaced(_maturity(), unwind_allowed=True), "T2", 0.0), "T5", 0.0),
        EQUITY,
        0.0,
    )
    buffer = 10.0 + W_UNMET_1 / 0.85
    unwind = (12.0 - hold_tolerance(buffer)) / T_NET
    actions = {pt.unwind_name("T5", 0): unwind}
    stages = {
        "unmet_0": 0.0,
        "unmet_1": 0.0,
        "liquidity_buffer": buffer,
        "cost": T_COST * unwind,
    }
    _check_benchmark(inputs, stages, actions)
    assert unwind == pytest.approx(12.00179927, abs=1e-8)


def test_benchmark_repo_call_met_in_cash() -> None:
    """One planning day; a repo deficit of 0.40 is called; no free Treasury and no new
    funding. The equity line is not eligible at the pool, so the call is met in cash,
    paid at the cash deadline ahead of the margin.

    Stage 1: free cash 10 covers 0.40001 and 1.00001, nothing unmet. Stage 2: the unmet
    coverage and the margin may each be left unmet by 1e-6 within their holds (weighted
    0.55 and 0.40, together within the stage hold): ``w = 0.400009``, buffer = 10 -
    0.400009 - 1.00001 + 1e-6 = 8.599982. Cost 0. The tie-break has no cheaper collateral.
    """
    one = truncated(reference_inputs(), 1)
    inputs = with_free(
        with_free(
            replaced(
                with_called_deficit(one, REPO_POOL, 0.40),
                incremental_capacity_today=0.0,
                standby_available=0.0,
            ),
            "T2",
            0.0,
        ),
        "T5",
        0.0,
    )
    cash = 0.40 + CUSHION - W_UNMET_1
    actions = {pt.cash_delivered_name(REPO_POOL, 0): cash}
    buffer = 10.0 - cash - 1.0 - CUSHION + W_UNMET_1
    stages = {"unmet_0": 0.0, "liquidity_buffer": buffer, "cost": 0.0}
    _check_benchmark(inputs, stages, actions)
    assert buffer == pytest.approx(8.599982, abs=1e-12)


def test_benchmark_last_plan_day_draws_every_facility() -> None:
    """Reference state with one planning day left. Securities cannot settle within the
    plan, so the buffer is free cash alone, and the plan borrows the uncommitted capacity
    and draws the standby facility to their cushioned bounds against free collateral.

    Stage 1: nothing unmet. Stage 2: 10 - 1.00001 + 1e-6 + 19.99999 + 4.99999 = 33.999971.
    Cost 0 at zero rates.

    Tie-break. The buffer hold leaves ``tol = 1e-7 x 33.999971`` of cash to give up. Per
    unit forgone, the borrowing saves its weight 1.9432 plus 1.0177/0.95 of T2 pledged to
    the pool; the draw saves 1.9895 plus half a unit of T2 per 0.93 and 1/150 of equity
    (its share), less in total. So the borrowing falls by ``tol``: B = 19.99999 - tol,
    pledged T2 at the pool ``(B - 2.74999) / 0.95`` (the existing surplus of 2.75 less the
    cushion covers the rest); the draw stays at 4.99999 with EQ ``D / 150`` and T2
    ``(D / 2 - 0.92999) / 0.93`` at the standby pool.
    """
    inputs = truncated(reference_inputs(), 1)
    buffer = 10.0 - 1.0 - CUSHION + W_UNMET_1 + (20.0 - CUSHION) + (5.0 - CUSHION)
    borrow = 20.0 - CUSHION - hold_tolerance(buffer)
    draw = 5.0 - CUSHION
    actions = {
        pt.borrow_name(0): borrow,
        pt.pledge_name("T2", REPO_POOL, 0): (borrow - 2.75 + CUSHION) / 0.95,
        pt.draw_name(0): draw,
        pt.pledge_name(EQUITY, STANDBY_POOL, 0): draw / 150.0,
        pt.pledge_name("T2", STANDBY_POOL, 0): (draw / 2.0 - 0.93 + CUSHION) / 0.93,
    }
    weights = _weights(inputs)
    saving_borrow = weights[pt.borrow_name(0)] + weights[pt.pledge_name("T2", REPO_POOL, 0)] / 0.95
    saving_draw = (
        weights[pt.draw_name(0)]
        + weights[pt.pledge_name("T2", STANDBY_POOL, 0)] * 0.5 / 0.93
        + weights[pt.pledge_name(EQUITY, STANDBY_POOL, 0)] / 150.0
    )
    assert saving_borrow > saving_draw
    stages = {"unmet_0": 0.0, "liquidity_buffer": buffer, "cost": 0.0}
    _check_benchmark(inputs, stages, actions)
    assert buffer == pytest.approx(33.999971, abs=1e-12)


# Stage-2 effect of each conversion ------------------------------------------------------


def _buffer_with_actions(
    inputs: PlanningInputs, actions: Mapping[str, float], *, later_days_free: bool
) -> float:
    """Stage-2 optimum with the given action variables fixed and every other action of
    day 0 (of every day, unless ``later_days_free``) fixed at zero."""
    program = build_program(inputs)
    fixed: dict[str, tuple[float, float]] = {}
    for name in program.variable_names:
        family, keys = pt.parse_name(name)
        if family not in ACTION_FAMILIES:
            continue
        if later_days_free and keys[-1] != "0":
            continue
        value = actions.get(name, 0.0)
        fixed[name] = (value, value)
    unknown = set(actions) - set(fixed)
    assert not unknown, unknown
    result = solve_stages(program.with_bounds(fixed), inputs, through="liquidity_buffer")
    return result.stage_values["liquidity_buffer"]


def _conversions() -> list[tuple[str, PlanningInputs, dict[str, float], float, bool]]:
    """(label, inputs, day-0 actions, stated effect, holds with later days free)."""
    ref = reference_inputs()
    draw_repo = 3.0
    draw_standby = 2.0
    out_units = 3.0
    in_units = out_units * 0.95 / 0.92
    return [
        ("sale of T2", ref, {pt.sell_name("T2", 0): 5.0}, 0.0, True),
        ("sale of equity", ref, {pt.sell_name(EQUITY, 0): 0.10}, 0.0, True),
        (
            "borrowing against T2",
            ref,
            {pt.borrow_name(0): draw_repo, pt.pledge_name("T2", REPO_POOL, 0): draw_repo / 0.95},
            -draw_repo * (T_NET / 0.95 - 1.0),
            True,
        ),
        (
            "standby draw against T5",
            ref,
            {
                pt.draw_name(0): draw_standby,
                pt.pledge_name("T5", STANDBY_POOL, 0): draw_standby / 0.93,
            },
            -draw_standby * (T_NET / 0.93 - 1.0),
            False,
        ),
        (
            "pledge to a custodian",
            ref,
            {pt.pledge_name("T2", CUSTODIAN_B, 0): 4.0},
            -T_NET * 4.0,
            True,
        ),
        (
            "pledge of equity to the standby pool",
            ref,
            {pt.pledge_name(EQUITY, STANDBY_POOL, 0): 0.25},
            -EQ_NET * 0.25,
            False,
        ),
        (
            "value-neutral substitution",
            with_haircut(ref, "T2", REPO_POOL, 0.08),
            {pt.substitute_out_name("T5", 0): out_units, pt.substitute_in_name("T2", 0): in_units},
            T_NET * out_units - T_NET * in_units,
            False,
        ),
        (
            "substitution with more value delivered",
            ref,
            {pt.substitute_out_name("T10", 0): 2.0, pt.substitute_in_name("T5", 0): 3.0},
            T_NET * 2.0 - T_NET * 3.0,
            False,
        ),
    ]


@pytest.mark.parametrize(
    ("label", "inputs", "actions", "effect", "later_free"),
    _conversions(),
    ids=[c[0] for c in _conversions()],
)
def test_stage_two_effect_of_each_conversion(
    label: str,
    inputs: PlanningInputs,
    actions: Mapping[str, float],
    effect: float,
    later_free: bool,
) -> None:
    """Each conversion proposed alone on the reference state (five days, zero rates)
    changes the stage-2 objective by the stated amount, to 1e-9: zero for a sale settling
    within the plan; ``-D [(1 - c)/(1 - h) - 1]`` for a draw ``D`` against a security;
    ``-p (1 - c) q`` for a pledge with no draw; net sale value freed less net sale value
    delivered for a substitution.

    Proposed alone: every other action of every day is held at zero. Where the conversion
    cannot be undone on a later day (a sale, a pledge, a borrowing: no release or
    prepayment is a variable) and leaves the collateral surplus of every pool unchanged,
    the same effect also holds when the later days are free to act, since the plan then
    borrows the existing surpluses either way. A substitution can be reversed by another
    substitution on day 1, so with later days free its effect is zero."""
    base = _buffer_with_actions(inputs, {}, later_days_free=False)
    converted = _buffer_with_actions(inputs, actions, later_days_free=False)
    assert converted - base == pytest.approx(effect, abs=1e-9), label
    if later_free:
        base_free = _buffer_with_actions(inputs, {}, later_days_free=True)
        converted_free = _buffer_with_actions(inputs, actions, later_days_free=True)
        assert converted_free - base_free == pytest.approx(effect, abs=1e-9), label


# Permutation ----------------------------------------------------------------------------


def _permutation(rng: random.Random, size: int) -> list[int]:
    order = list(range(size))
    rng.shuffle(order)
    return order


def test_permuted_program_has_the_same_meaning() -> None:
    """Under any permutation of variables and constraints every named row has the same
    activity, sense and right-hand side at the same named values, every named variable
    the same bounds and every stage the same value."""
    inputs = with_coupon(with_equity_limit(reference_inputs(), 0.15, 0.2), "T5", 3, 0.01, 1)
    program = build_program(inputs)
    rng = random.Random(20261130)
    permuted = program.permuted(
        _permutation(rng, len(program.variables)), _permutation(rng, len(program.constraints))
    )
    assert permuted.variable_names != program.variable_names
    for _ in range(5):
        values = {name: rng.uniform(0.0, 50.0) for name in program.variable_names}
        x = program.values_in_order(values)
        y = permuted.values_in_order(values)
        for constraint in program.constraints:
            other = permuted.constraint(constraint.name)
            assert other.sense is constraint.sense and other.rhs == constraint.rhs
            assert permuted.row_activity(constraint.name, y) == program.row_activity(
                constraint.name, x
            )
        for stage in program.stage_names:
            assert permuted.objective(stage).sense is program.objective(stage).sense
            assert permuted.objective_value(stage, y) == program.objective_value(stage, x)
    for variable in program.variables:
        assert permuted.variable(variable.name) == variable


def _rounded_actions(inputs: PlanningInputs, values: Mapping[str, float]) -> dict[str, float]:
    rounded: dict[str, float] = {}
    for name in pt.day_zero_action_names(inputs):
        family = VariableFamily(pt.parse_name(name)[0])
        rounded[name] = pt.round_to_grid(max(values[name], 0.0), FAMILY_ROUNDING[family])
    return rounded


def _benchmark_inputs() -> list[PlanningInputs]:
    one = truncated(reference_inputs(), 1)
    return [
        reference_inputs(),
        _withdrawal(),
        _maturity(),
        one,
        with_called_deficit(reference_inputs(), REPO_POOL, 0.5),
        with_obligation(reference_inputs(), ON, 1, 16.0),
    ]


@pytest.mark.parametrize("case", range(6))
def test_permutation_leaves_the_rounded_day_zero_action_unchanged(case: int) -> None:
    inputs = _benchmark_inputs()[case]
    program = build_program(inputs)
    rng = random.Random(7 + case)
    permuted = program.permuted(
        _permutation(rng, len(program.variables)), _permutation(rng, len(program.constraints))
    )
    first = solve_stages(program, inputs)
    second = solve_stages(permuted, inputs)
    for stage, value in first.stage_values.items():
        assert second.stage_values[stage] == pytest.approx(value, abs=1e-9), stage
    assert _rounded_actions(inputs, first.values) == _rounded_actions(inputs, second.values)
    for name in pt.day_zero_action_names(inputs):
        assert second[name] == pytest.approx(first[name], abs=1e-9), name


def test_substitution_is_reversible_when_later_days_are_free() -> None:
    """With later days free the plan substitutes back on day 1 a value-neutral
    substitution made on day 0, so the stage-2 optimum is unchanged."""
    inputs = with_haircut(reference_inputs(), "T2", REPO_POOL, 0.08)
    actions = {
        pt.substitute_out_name("T5", 0): 3.0,
        pt.substitute_in_name("T2", 0): 3.0 * 0.95 / 0.92,
    }
    base = _buffer_with_actions(inputs, {}, later_days_free=True)
    converted = _buffer_with_actions(inputs, actions, later_days_free=True)
    assert converted == pytest.approx(base, abs=1e-9)


# Generated planning inputs --------------------------------------------------------------


def generated_inputs(seed: int) -> PlanningInputs:
    """Valid planning inputs drawn at random: any plan length, any subset of locations,
    time-varying haircuts, deficits called or not, every flow type, rates and fees. The
    state respects the contractual invariants of a path: incremental principal within the
    lender cap, tranche principal not rising, standby principal repaid at most the amount
    drawn."""
    rng = random.Random(seed)
    n = rng.randint(1, 5)
    day = rng.randint(1, 31 - n)
    treasuries = tuple(f"T{k}" for k in range(1, rng.randint(1, 3) + 1))
    securities = (*treasuries, "EQ")
    locations: list[Location] = []
    if rng.random() < 0.85:
        locations.append(REPO_POOL)
    if rng.random() < 0.75:
        locations.append(STANDBY_POOL)
    locations.extend(custodian(d) for d in ("dealer_a", "dealer_b") if rng.random() < 0.7)
    ns, nl = len(securities), len(locations)

    def maybe(value: float, chance: float = 0.6) -> float:
        return value if rng.random() < chance else 0.0

    eligible = tuple(
        tuple(
            (loc == STANDBY_POOL and rng.random() < 0.8) if i == ns - 1 else rng.random() < 0.9
            for loc in locations
        )
        for i in range(ns)
    )
    haircuts = tuple(
        tuple(
            tuple(rng.uniform(0.0, 0.3) if eligible[i][j] else 1.0 for _ in range(n))
            for j in range(nl)
        )
        for i in range(ns)
    )
    prices = (*(rng.uniform(0.8, 1.2) for _ in treasuries), rng.uniform(50.0, 150.0))
    costs = (*(rng.uniform(0.0, 0.01) for _ in treasuries), rng.uniform(0.0, 0.02))
    free = (*(maybe(rng.uniform(0.0, 30.0)) for _ in treasuries), maybe(0.5))
    pledged = tuple(
        tuple(maybe(rng.uniform(0.0, 40.0)) if eligible[i][j] else 0.0 for j in range(nl))
        for i in range(ns)
    )
    tranche = [rng.uniform(0.0, 50.0)]
    for _ in range(n - 1):
        tranche.append(tranche[-1] * (1.0 if rng.random() < 0.6 else rng.uniform(0.3, 1.0)))
    availability = tuple(rng.choice([0.0, 0.5, 1.0, rng.random()]) for _ in range(n))
    existing_incremental = maybe(rng.uniform(0.0, 10.0), 0.5)
    cap = tranche[0] + existing_incremental + maybe(rng.uniform(0.0, 30.0))
    existing_standby = maybe(rng.uniform(0.0, 5.0), 0.5)
    in_force = rng.random() < 0.8
    obligations: list[KnownObligation] = []
    for _ in range(rng.randint(0, 8)):
        kind = rng.choice([k for k in UNMET_CLASSES if k is not ObligationKind.STANDBY_PRINCIPAL])
        h = rng.randint(0, n - 1)
        if h >= 1 and kind in GENERATED_CLASSES:
            continue
        obligations.append(KnownObligation(kind, h, rng.uniform(0.0, 20.0), "counterparty"))
    if existing_standby > 0.0 and rng.random() < 0.5:
        amount = existing_standby * rng.uniform(0.1, 1.0)
        obligations.append(
            KnownObligation(ObligationKind.STANDBY_PRINCIPAL, rng.randint(0, n - 1), amount, LENDER)
        )
    inflows = [
        KnownInflow(
            rng.choice(list(InflowPosition)), rng.randint(0, n - 1), rng.uniform(0.0, 5.0), "flow"
        )
        for _ in range(rng.randint(0, 3))
    ]
    coupons: list[CouponFlow] = []
    for _ in range(rng.randint(0, 2)):
        i = rng.randrange(len(treasuries))
        h = rng.randint(0, n - 1)
        entitled = free[i] + sum(pledged[i])
        coupons.append(
            CouponFlow(treasuries[i], h, rng.uniform(0.0, 0.03), entitled, rng.randint(-1, h - 1))
        )
    limit = rng.random() < 0.3
    inputs = PlanningInputs(
        day=day,
        days=tuple(range(day, day + n)),
        calendar_days=tuple(rng.randint(1, 4) for _ in range(n)),
        securities=securities,
        equity_line="EQ",
        locations=tuple(locations),
        prices=prices,
        haircuts=haircuts,
        eligible=eligible,
        cash_valuation=tuple(rng.choice([1.0, rng.uniform(0.9, 1.0)]) for _ in range(nl)),
        equity_max_share=rng.random(),
        free_quantity=free,
        pledged_quantity=pledged,
        becoming_free=tuple(
            tuple(maybe(rng.uniform(0.0, 5.0), 0.2) for _ in range(n)) for _ in securities
        ),
        release_lag=rng.randint(0, 2),
        secured_requirement=tuple(
            tuple(rng.uniform(0.0, 50.0) for _ in range(n)) for _ in locations
        ),
        cash_collateral=tuple(maybe(rng.uniform(0.0, 3.0), 0.3) for _ in locations),
        call_threshold=tuple(0.10 for _ in locations),
        called=tuple(False for _ in locations),
        existing_incremental=existing_incremental,
        existing_standby=existing_standby,
        rollover=tuple(rng.choice([0.0, 0.25, 0.5, 1.0]) for _ in range(n)),
        availability=availability,
        overnight_principal=tuple(rng.uniform(0.0, t) for t in tranche),
        tranche_principal_at_decision=tuple(tranche),
        lender_cap=cap,
        incremental_capacity_today=availability[0]
        * max(cap - tranche[0] - existing_incremental, 0.0),
        standby_in_force=in_force,
        standby_available=rng.uniform(0.0, 5.0) if in_force else 0.0,
        liquidation_cost=costs,
        sale_proceeds=tuple(
            tuple(p * (1.0 - c) for _ in range(n)) for p, c in zip(prices, costs, strict=True)
        ),
        unwind_proceeds=(
            *(
                tuple(p * (1.0 - c) for _ in range(n))
                for p, c in zip(prices[:-1], costs[:-1], strict=True)
            ),
            tuple(0.0 for _ in range(n)),
        ),
        sale_cost=tuple(tuple(p * c for _ in range(n)) for p, c in zip(prices, costs, strict=True)),
        equity_sale_room_today=rng.uniform(0.0, 0.3) if limit else None,
        equity_daily_limit=rng.uniform(0.0, 0.3) if limit else None,
        unwind_allowed=rng.random() < 0.7,
        substitution_allowed=rng.random() < 0.7,
        unwind_due_classes=frozenset(k for k in WINDOW_CLASSES if rng.random() < 0.7),
        obligations=tuple(obligations),
        inflows=tuple(inflows),
        coupons=tuple(coupons),
        margin_outflow=(0.0, *(maybe(rng.uniform(0.0, 5.0)) for _ in range(n - 1))),
        margin_quantile=0.95,
        netting_credit=tuple(maybe(rng.uniform(0.0, 2.0), 0.2) for _ in range(n)),
        incremental_interest=tuple(rng.uniform(0.0, 1e-3) for _ in range(n)),
        standby_interest=tuple(rng.uniform(0.0, 1e-3) for _ in range(n)),
        commitment_fee_accrual=tuple(rng.uniform(0.0, 1e-4) for _ in range(n)),
        commitment_fee_reduction=tuple(
            tuple(rng.uniform(0.0, 1e-4) if s < h else 0.0 for s in range(n)) for h in range(n)
        ),
        opening_free_cash=rng.uniform(0.0, 20.0),
    )
    called = tuple(
        inputs.topup_bound(loc, 0) > 0.0 and rng.random() < 0.5 for loc in inputs.locations
    )
    return replaced(inputs, called=called)


def cure_variants(inputs: PlanningInputs) -> list[tuple[Location, ...]]:
    """Every subset of the cure candidates, the empty set first."""
    candidates = pt.cure_candidates(inputs)
    return [
        combo
        for size in range(len(candidates) + 1)
        for combo in itertools.combinations(candidates, size)
    ]


def _cure_allocation(
    inputs: PlanningInputs, cure: Sequence[Location]
) -> dict[tuple[int, int], float]:
    """Free Treasuries pledged on day 0 to cure each location of ``cure``: for two
    locations the lines with the highest ratio of value at the first to value at the second
    go to the first."""
    allocation: dict[tuple[int, int], float] = {}
    left = list(inputs.free_quantity[: len(inputs.treasuries)])
    order = [loc for loc in inputs.locations if loc in cure]

    def value(i: int, j: int) -> float:
        if not inputs.eligible[i][j]:
            return 0.0
        return inputs.prices[i] * (1.0 - inputs.haircuts[i][j][0])

    for position, location in enumerate(order):
        j = inputs.location_index(location)
        need = inputs.topup_bound(location, 0) + CUSHION
        lines = list(range(len(inputs.treasuries)))
        if position == 0 and len(order) == 2:
            other = inputs.location_index(order[1])
            lines.sort(
                key=lambda i: (
                    -math.inf if value(i, other) == 0.0 else -value(i, j) / value(i, other)
                )
            )
        for i in lines:
            if need <= 0.0 or value(i, j) <= 0.0 or left[i] <= 0.0:
                continue
            quantity = min(left[i], need / value(i, j))
            allocation[(i, j)] = allocation.get((i, j), 0.0) + quantity
            left[i] -= quantity
            need -= quantity * value(i, j)
    return allocation


def constructive_point(
    inputs: PlanningInputs, modes: Mapping[Location, DayZeroCoverage]
) -> dict[str, float]:
    """A feasible point of every program: no action but the pledges that cure, every
    position held, balances rolled at the availability fractions, every amount that is
    due left unmet in full, every unmet coverage at its bound."""
    n, ns = inputs.n, len(inputs.securities)
    x = {name: 0.0 for name in pt.variable_names(inputs)}
    cure = [loc for loc in inputs.locations if modes[loc] is DayZeroCoverage.CURE]
    allocation = _cure_allocation(inputs, cure)
    for (i, j), quantity in allocation.items():
        x[pt.pledge_name(inputs.securities[i], inputs.locations[j], 0)] = quantity
    sb = inputs.location_index(STANDBY_POOL) if inputs.has_location(STANDBY_POOL) else None
    deadline_prev = 0.0
    for h in range(n):
        for i, line in enumerate(inputs.securities):
            for j, loc in enumerate(inputs.locations):
                x[pt.held_name(line, loc, h)] = inputs.pledged_quantity[i][j] + allocation.get(
                    (i, j), 0.0
                )
            pledged_today = sum(allocation.get((i, j), 0.0) for j in range(len(inputs.locations)))
            x[pt.free_name(line, h)] = (
                inputs.free_quantity[i]
                - pledged_today
                + math.fsum(inputs.becoming_free[i][s] for s in range(h + 1))
            )
        x[pt.incremental_balance_name(h)] = inputs.incremental_runoff(h)
        standby = inputs.existing_standby - math.fsum(
            inputs.standby_repaid(s) for s in range(h + 1)
        )
        x[pt.standby_balance_name(h)] = standby
        if sb is not None and inputs.eligible[ns - 1][sb]:
            equity = (
                inputs.prices[-1]
                * (1.0 - inputs.haircuts[-1][sb][h])
                * inputs.pledged_quantity[-1][sb]
            )
            x[pt.equity_counted_name(h)] = max(min(equity, inputs.equity_max_share * standby), 0.0)
        for kind in UNMET_CLASSES:
            if h >= 1 and kind is ObligationKind.INCREMENTAL_BORROWING:
                amount = (1.0 - inputs.availability[h] + inputs.incremental_interest[h - 1]) * x[
                    pt.incremental_balance_name(h - 1)
                ]
            elif h >= 1 and kind is ObligationKind.STANDBY_INTEREST:
                amount = inputs.standby_interest[h - 1] * x[pt.standby_balance_name(h - 1)]
            else:
                amount = due_amount(inputs, kind, h)
                if kind is VM:
                    amount += inputs.margin_outflow[h]
            x[pt.unmet_name(kind, h)] = amount
        for loc in inputs.locations:
            x[pt.unmet_cover_name(loc, h)] = pt.cover_unmet_bound(inputs, loc, h, modes[loc])
        coupons = math.fsum(c.per_unit * c.entitled_units for c in inputs.coupons if c.day == h)
        window = math.fsum(
            (
                deadline_prev,
                inputs.opening_free_cash if h == 0 else 0.0,
                inputs.inflow_amount(InflowPosition.SECURITIES_WINDOW, h),
                coupons,
            )
        )
        x[pt.cash_window_name(h)] = window
        deadline_prev = window + inputs.inflow_amount(InflowPosition.CASH_DEADLINE, h)
        x[pt.cash_deadline_name(h)] = deadline_prev
    return x


SEEDS = st.integers(min_value=0, max_value=2**32 - 1)


@settings(max_examples=300, deadline=None, derandomize=True)
@given(seed=SEEDS)
def test_every_program_is_feasible_by_construction(seed: int) -> None:
    """For generated inputs and every day-0 variant (no cure, and each set of cure
    candidates the free Treasuries can cure together) the constructive point satisfies
    every row and bound of the program to 1e-9; a cure set that cannot be cured together is
    refused before any program is built."""
    inputs = generated_inputs(seed)
    for cure in cure_variants(inputs):
        modes = pt.day_zero_modes(inputs, cure)
        if not jointly_curable(inputs, cure):
            with pytest.raises(PlanningInputError, match="cannot cure"):
                build_program(inputs, modes)
            continue
        program = build_program(inputs, modes)
        point = constructive_point(inputs, modes)
        assert worst_residual(program, point) <= 1e-9


@pytest.mark.parametrize("seed", range(40))
def test_generated_programs_solve_in_every_stage(seed: int) -> None:
    """Every stage of every variant of generated inputs solves to optimality (the program is
    feasible and every stage bounded) and the final values satisfy every row, hold rows
    included, and every bound."""
    inputs = generated_inputs(1000 + seed)
    for cure in cure_variants(inputs):
        if not jointly_curable(inputs, cure):
            continue
        program = build_program(inputs, pt.day_zero_modes(inputs, cure))
        result = solve_stages(program, inputs)
        assert set(result.stage_values) == set(pt.stage_names(inputs.n))
        assert worst_residual(result.program, result.values) <= 1e-7


def _maximise(program: LinearProgram, names: Sequence[str]) -> Mapping[str, float]:
    cost = np.zeros(len(program.variables))
    for name in names:
        cost[program.index(name)] = -1.0
    return program.values_by_name(list(_linprog(program, cost)))


def _deficit_after(
    inputs: PlanningInputs, values: Mapping[str, float], location: Location, h: int
) -> float:
    """Amount secured less collateral counted at ``location`` on day ``h`` after the
    plan's actions, recomputed from quantities: equity in the standby pool counted at most
    its share of the standby balance."""
    j = inputs.location_index(location)
    e = len(inputs.securities) - 1
    collateral: list[float] = []
    for i, line in enumerate(inputs.securities):
        if not inputs.eligible[i][j]:
            continue
        unit = inputs.prices[i] * (1.0 - inputs.haircuts[i][j][h])
        quantity = values[pt.held_name(line, location, h)]
        if location == REPO_POOL and i < e:
            quantity += values[pt.unwind_name(line, h)]
        if location == STANDBY_POOL and i == e:
            share = inputs.equity_max_share * values[pt.standby_balance_name(h)]
            collateral.append(min(unit * quantity, share))
        else:
            collateral.append(unit * quantity)
    cash = inputs.cash_collateral[j] + math.fsum(
        values[pt.cash_delivered_name(location, s)] for s in range(h + 1)
    )
    collateral.append(inputs.cash_valuation[j] * cash)
    secured = inputs.secured_requirement[j][h]
    if location == REPO_POOL:
        secured += values[pt.incremental_balance_name(h)]
    if location == STANDBY_POOL:
        secured += values[pt.standby_balance_name(h)]
    return secured - math.fsum(collateral)


@pytest.mark.parametrize("seed", range(60))
def test_new_borrowing_is_always_fully_collateralised(seed: int) -> None:
    """Pushing the program to borrow and draw as much as it can on every day, the deficit
    at every location after the plan's actions never exceeds the deficit with no new
    action: every unit of new borrowing is covered by new collateral (or by an existing
    surplus), and the unmet coverage represents only a top-up the fund cannot meet."""
    inputs = generated_inputs(5000 + seed)
    for cure in cure_variants(inputs):
        if not jointly_curable(inputs, cure):
            continue
        program = build_program(inputs, pt.day_zero_modes(inputs, cure))
        names = [pt.borrow_name(h) for h in range(inputs.n)]
        names += [pt.draw_name(h) for h in range(inputs.n)]
        values = _maximise(program, names)
        for location in inputs.locations:
            for h in range(inputs.n):
                deficit = _deficit_after(inputs, values, location, h)
                assert deficit <= inputs.topup_bound(location, h) + 1e-7, (location, h)


@pytest.mark.parametrize("seed", range(60))
def test_unmet_amounts_never_exceed_what_is_due(seed: int) -> None:
    """Pushing every unmet amount up, each stays within the amount due of its class on its
    day (generated amounts recomputed from the balances, the commitment fee net of the
    reduction from draws): unmet amounts are obligations, never financing."""
    inputs = generated_inputs(9000 + seed)
    program = build_program(inputs)
    names = [pt.unmet_name(k, h) for h in range(inputs.n) for k in UNMET_CLASSES]
    names += [pt.unmet_cover_name(loc, h) for h in range(inputs.n) for loc in inputs.locations]
    values = _maximise(program, names)
    modes = pt.day_zero_modes(inputs)
    for h in range(inputs.n):
        for kind in UNMET_CLASSES:
            if h >= 1 and kind is ObligationKind.INCREMENTAL_BORROWING:
                due = (1.0 - inputs.availability[h] + inputs.incremental_interest[h - 1]) * values[
                    pt.incremental_balance_name(h - 1)
                ]
            elif h >= 1 and kind is ObligationKind.STANDBY_INTEREST:
                due = inputs.standby_interest[h - 1] * values[pt.standby_balance_name(h - 1)]
            elif h >= 1 and kind is ObligationKind.COMMITMENT_FEE:
                reduction = math.fsum(
                    inputs.commitment_fee_reduction[h][s] * values[pt.draw_name(s)]
                    for s in range(inputs.n)
                )
                due = inputs.obligation_amount(kind, h) - reduction
            else:
                due = due_amount(inputs, kind, h)
                if kind is VM:
                    due += inputs.margin_outflow[h]
            assert values[pt.unmet_name(kind, h)] <= due + 1e-7, (kind, h)
        for loc in inputs.locations:
            bound = pt.cover_unmet_bound(inputs, loc, h, modes[loc])
            assert values[pt.unmet_cover_name(loc, h)] <= bound + 1e-7


@settings(max_examples=300, deadline=None, derandomize=True)
@given(seed=SEEDS)
def test_joint_curability_agrees_with_an_allocation_program(seed: int) -> None:
    """``jointly_curable`` for the repo and standby pools agrees with the feasibility of
    the allocation of free Treasuries between them, decided by linear programming (cases
    within 1e-7 of the boundary are skipped); where both can be cured, the constructive
    point of the program curing both is feasible."""
    rng = random.Random(seed)
    inputs = reference_inputs()
    for line in TREASURIES:
        inputs = with_free(inputs, line, rng.choice([0.0, rng.uniform(0.0, 3.0)]))
        inputs = with_haircut(inputs, line, REPO_POOL, rng.uniform(0.0, 0.3))
        inputs = with_haircut(inputs, line, STANDBY_POOL, rng.uniform(0.0, 0.3))
    inputs = with_called_deficit(inputs, REPO_POOL, rng.uniform(0.001, 0.099), called=False)
    inputs = with_called_deficit(inputs, STANDBY_POOL, rng.uniform(0.001, 0.099), called=False)
    pools = (REPO_POOL, STANDBY_POOL)
    k = len(TREASURIES)
    # Variables q[i, pool]; maximise the smallest margin m of the two cure rows.
    cost = np.zeros(2 * k + 1)
    cost[-1] = -1.0
    a_ub, b_ub = [], []
    for i in range(k):
        row = np.zeros(2 * k + 1)
        row[i] = row[k + i] = 1.0
        a_ub.append(row)
        b_ub.append(inputs.free_quantity[i])
    for p, pool in enumerate(pools):
        row = np.zeros(2 * k + 1)
        for i in range(k):
            row[p * k + i] = -inputs.unit_collateral_value(TREASURIES[i], pool, 0)
        row[-1] = 1.0
        a_ub.append(row)
        b_ub.append(-(inputs.topup_bound(pool, 0) + CUSHION))
    result = linprog(
        cost,
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=[(0.0, None)] * (2 * k) + [(None, 10.0)],
        method="highs",
    )
    assert result.status == 0
    margin = -float(result.fun)
    if abs(margin) <= 1e-7:
        return
    assert jointly_curable(inputs, pools) is (margin > 0.0)
    if margin > 0.0:
        modes = pt.day_zero_modes(inputs, pools)
        point = constructive_point(inputs, modes)
        assert worst_residual(build_program(inputs, modes), point) <= 1e-9


# Error behaviour ------------------------------------------------------------------------


def test_modes_must_match_the_inputs() -> None:
    inputs = reference_inputs()
    modes = dict(pt.day_zero_modes(inputs))
    with pytest.raises(PlanningInputError, match="exactly the locations"):
        build_program(inputs, {k: v for k, v in modes.items() if k != CUSTODIAN_B})
    wrong = {**modes, REPO_POOL: DayZeroCoverage.CALLED}
    with pytest.raises(PlanningInputError, match="does not match"):
        build_program(inputs, wrong)
    with pytest.raises(PlanningInputError, match="not a cure candidate"):
        build_program(inputs, {**modes, REPO_POOL: DayZeroCoverage.CURE})


def test_relaxed_and_cured_pools() -> None:
    """A repo deficit below the call threshold: uncured, the day-0 row keeps coverage where
    it is and blocks new borrowing and substitution; cured, the row is imposed with the
    cushion and borrowing is open."""
    inputs = with_called_deficit(reference_inputs(), REPO_POOL, 0.05, called=False)
    assert pt.cure_candidates(inputs) == (REPO_POOL,)
    relaxed = build_program(inputs)
    assert relaxed.variable(pt.borrow_name(0)).upper == 0.0
    for line in TREASURIES:
        assert relaxed.variable(pt.substitute_in_name(line, 0)).upper == 0.0
        assert relaxed.variable(pt.substitute_out_name(line, 0)).upper == 0.0
    secured = inputs.secured_requirement[0][0]
    assert relaxed.constraint(pt.coverage_row(REPO_POOL, 0)).rhs == pytest.approx(secured - 0.05)
    cured = build_program(inputs, pt.day_zero_modes(inputs, (REPO_POOL,)))
    assert cured.variable(pt.borrow_name(0)).upper == pytest.approx(20.0 - CUSHION)
    assert cured.constraint(pt.coverage_row(REPO_POOL, 0)).rhs == pytest.approx(secured + CUSHION)
    result = solve_stages(cured, inputs)
    pledged = math.fsum(0.95 * result[pt.pledge_name(line, REPO_POOL, 0)] for line in TREASURIES)
    assert pledged >= 0.05 + CUSHION - 1e-9


def test_called_deficit_allows_cash_delivery_only_there() -> None:
    inputs = with_called_deficit(reference_inputs(), STANDBY_POOL, 0.5)
    program = build_program(inputs)
    assert math.isinf(program.variable(pt.cash_delivered_name(STANDBY_POOL, 0)).upper)
    assert program.variable(pt.cash_delivered_name(REPO_POOL, 0)).upper == 0.0
    bound = program.variable(pt.unmet_cover_name(STANDBY_POOL, 0)).upper
    assert bound == pytest.approx(0.5 + CUSHION, abs=1e-12)


def test_cure_sets_that_cannot_be_cured_together_are_refused() -> None:
    """Each pool alone can be cured from 0.06 of free T2, both together cannot."""
    inputs = with_free(with_free(reference_inputs(), "T2", 0.06), "T5", 0.0)
    inputs = with_called_deficit(inputs, REPO_POOL, 0.05, called=False)
    inputs = with_called_deficit(inputs, STANDBY_POOL, 0.05, called=False)
    assert pt.cure_candidates(inputs) == (REPO_POOL, STANDBY_POOL)
    assert jointly_curable(inputs, (REPO_POOL,))
    assert jointly_curable(inputs, (STANDBY_POOL,))
    assert not jointly_curable(inputs, (REPO_POOL, STANDBY_POOL))
    assert jointly_curable(inputs, ())
    with pytest.raises(PlanningInputError, match="cannot cure"):
        build_program(inputs, pt.day_zero_modes(inputs, (REPO_POOL, STANDBY_POOL)))
    with pytest.raises(PlanningInputError, match="not a draw location"):
        jointly_curable(inputs, (CUSTODIAN_A,))
    build_program(inputs, pt.day_zero_modes(inputs, (STANDBY_POOL,)))


def test_standby_repaid_beyond_the_amount_drawn_is_refused() -> None:
    inputs = replaced(reference_inputs(), existing_standby=2.0)
    inputs = with_obligation(inputs, ObligationKind.STANDBY_PRINCIPAL, 1, 1.5)
    build_program(inputs)
    excess = with_obligation(inputs, ObligationKind.STANDBY_PRINCIPAL, 3, 0.5 + 1e-6)
    with pytest.raises(PlanningInputError, match="exceeds the amount drawn"):
        build_program(excess)
    within = with_obligation(
        inputs, ObligationKind.STANDBY_PRINCIPAL, 3, 0.5 + FEASIBILITY_SLACK / 2
    )
    build_program(within)


def test_incremental_borrowing_above_the_cap_is_refused() -> None:
    inputs = replaced(reference_inputs(), existing_incremental=20.0, incremental_capacity_today=0.0)
    build_program(inputs)
    raised = replaced(inputs, tranche_principal_at_decision=(40.0, 40.0, 45.0, 45.0, 45.0))
    with pytest.raises(PlanningInputError, match="lender cap"):
        build_program(raised)
    withdrawn = replaced(raised, availability=(1.0, 1.0, 0.0, 0.0, 0.0))
    build_program(withdrawn)


def test_programs_of_the_inputs_are_identical() -> None:
    """The formulation has no hidden state: building twice gives the same program."""
    inputs = generated_inputs(42)
    assert build_program(inputs) == build_program(inputs)


# Terminal buffer with a coupon in the plan ----------------------------------------------

COUPON = 0.01875
"""Semi-annual coupon of the 3.75% note, per unit of face."""


def _with_coupon_in_plan(inputs: PlanningInputs, line: str, day: int) -> PlanningInputs:
    """A coupon on ``line`` paid on planning day ``day``, with sale proceeds and costs built
    as the planning inputs build them: a sale settling before the coupon passes it to the
    buyer (sold on days ``0 ... day - 2``, ``forgone_through = day - 2``); a later sale
    leaves it with the seller and is valued ex-coupon, ``(p - C)(1 - c)``."""
    i = inputs.security_index(line)
    with_flow = with_coupon(inputs, line, day, COUPON, day - 2)
    price, cost = inputs.prices[i], inputs.liquidation_cost[i]
    gross = tuple(price - COUPON if d + 1 >= day else price for d in range(inputs.n))
    proceeds = list(inputs.sale_proceeds)
    proceeds[i] = tuple(g * (1.0 - cost) for g in gross)
    costs = list(inputs.sale_cost)
    costs[i] = tuple(g * cost for g in gross)
    unwind = list(inputs.unwind_proceeds)
    unwind[i] = proceeds[i]
    return replaced(
        with_flow,
        sale_proceeds=tuple(proceeds),
        sale_cost=tuple(costs),
        unwind_proceeds=tuple(unwind),
    )


def test_buffer_unit_value_is_the_net_proceeds_of_a_sale_settling_in_the_plan() -> None:
    """With no coupon in the plan a buffer unit is worth ``p (1 - c)`` exactly; with one it
    is worth the ex-coupon proceeds of a sale on day ``n - 2``; a one-day plan keeps
    ``p (1 - c)`` (no security counts)."""
    inputs = reference_inputs()
    for i in range(len(SECURITIES)):
        expected = inputs.prices[i] * (1.0 - inputs.liquidation_cost[i])
        assert buffer_unit_value(inputs, i) == expected
        assert buffer_unit_value(truncated(inputs, 1), i) == expected
    coupon = _with_coupon_in_plan(inputs, "T5", 3)
    k = coupon.security_index("T5")
    assert buffer_unit_value(coupon, k) == pytest.approx((1.0 - COUPON) * T_NET, abs=1e-15)
    program = build_program(coupon)
    terms = dict(program.objective(pt.LIQUIDITY_BUFFER_STAGE).terms)
    assert terms[program.index(pt.buffer_units_name("T5"))] == buffer_unit_value(coupon, k)


@pytest.mark.parametrize(
    ("label", "actions", "effect"),
    [
        ("T5 sold before the coupon", {pt.sell_name("T5", 0): 5.0}, -5.0 * COUPON * T_COST),
        ("T5 sold after the coupon record", {pt.sell_name("T5", 2): 5.0}, 0.0),
        ("T2 sold, no coupon", {pt.sell_name("T2", 0): 5.0}, 0.0),
    ],
)
def test_stage_two_effect_of_a_sale_with_a_coupon_in_the_plan(
    label: str, actions: Mapping[str, float], effect: float
) -> None:
    """Reference state with a T5 coupon of 0.01875 per unit paid on planning day 3. A sale
    settling within the plan changes the stage-2 objective by at most ``c C`` per unit: a
    sale before the record passes the coupon to the buyer and is valued cum-coupon,
    ``p (1 - c)``, against ``(p - C)(1 - c) + C`` for a unit held through the coupon (an
    effect of ``-c C`` per unit); a sale after the record keeps the coupon and is valued
    ex-coupon, like a unit held (no effect). Valuing held units at the dirty price would
    count the coupon twice and lower the objective by ``C`` per unit sold."""
    inputs = _with_coupon_in_plan(reference_inputs(), "T5", 3)
    base = _buffer_with_actions(inputs, {}, later_days_free=False)
    converted = _buffer_with_actions(inputs, actions, later_days_free=False)
    assert converted - base == pytest.approx(effect, abs=1e-9), label


# New money and the unmet coverage of later days -----------------------------------------


def _deficit_before_new_money(
    inputs: PlanningInputs, values: Mapping[str, float], location: Location, h: int
) -> float:
    """Amount secured less collateral counted at ``location`` on day ``h`` before the
    plan's actions of day ``h``: the quantities counted at the end of day ``h - 1`` (units
    unwound that day included) valued at day ``h``, the cash delivered before day ``h``,
    and the balance less the day's new borrowing or draw."""
    j = inputs.location_index(location)
    e = len(inputs.securities) - 1
    balance = 0.0
    if location == REPO_POOL:
        balance = values[pt.incremental_balance_name(h)] - values[pt.borrow_name(h)]
    if location == STANDBY_POOL:
        balance = values[pt.standby_balance_name(h)] - values[pt.draw_name(h)]
    collateral: list[float] = []
    for i, line in enumerate(inputs.securities):
        if not inputs.eligible[i][j]:
            continue
        unit = inputs.prices[i] * (1.0 - inputs.haircuts[i][j][h])
        if h == 0:
            quantity = inputs.pledged_quantity[i][j]
        else:
            quantity = values[pt.held_name(line, location, h - 1)]
            if location == REPO_POOL and i < e:
                quantity += values[pt.unwind_name(line, h - 1)]
        if location == STANDBY_POOL and i == e:
            collateral.append(min(unit * quantity, inputs.equity_max_share * balance))
        else:
            collateral.append(unit * quantity)
    cash = inputs.cash_collateral[j] + math.fsum(
        values[pt.cash_delivered_name(location, s)] for s in range(h)
    )
    collateral.append(inputs.cash_valuation[j] * cash)
    return inputs.secured_requirement[j][h] + balance - math.fsum(collateral)


@pytest.mark.parametrize("seed", range(60))
def test_new_money_never_leans_on_the_unmet_coverage(seed: int) -> None:
    """Pushing the program to borrow and draw as much as it can on every day, at every
    draw location and day the deficit after the day's actions is no larger than the
    deficit before them, or than zero: a day's new borrowing or draw is covered by the
    collateral delivered with it, never by collateral the plan delivered on an earlier day
    to cure a deficit that the unmet coverage then records again."""
    inputs = generated_inputs(5000 + seed)
    for cure in cure_variants(inputs):
        if not jointly_curable(inputs, cure):
            continue
        program = build_program(inputs, pt.day_zero_modes(inputs, cure))
        names = [pt.borrow_name(h) for h in range(inputs.n)]
        names += [pt.draw_name(h) for h in range(inputs.n)]
        values = _maximise(program, names)
        for location in pt.DRAW_LOCATIONS:
            if not inputs.has_location(location):
                continue
            for h in range(inputs.n):
                after = _deficit_after(inputs, values, location, h)
                before = _deficit_before_new_money(inputs, values, location, h)
                assert after <= max(before, 0.0) + 1e-7, (location, h, after, before)


def _cured_then_borrowed(*, called: bool, free_t2: float) -> PlanningInputs:
    """Two days, no free T5 or equity, no standby, no unwind; a repo deficit (0.5 called
    today, or 0.05 below the threshold) that persists tomorrow; free cash 4 and an
    overnight repo amount of 5 due tomorrow, with uncommitted capacity tomorrow."""
    two = truncated(reference_inputs(), 2)
    inputs = with_free(with_free(with_free(two, "T2", free_t2), "T5", 0.0), EQUITY, 0.0)
    deficit = 0.5 if called else 0.05
    inputs = with_requirement(inputs, REPO_POOL, 40.0 + 2.75 + deficit, from_day=0)
    flags = list(inputs.called)
    flags[inputs.location_index(REPO_POOL)] = called
    return replaced(
        inputs,
        called=tuple(flags),
        standby_available=0.0,
        unwind_allowed=False,
        opening_free_cash=4.0,
        obligations=(*inputs.obligations, KnownObligation(ON, 1, 5.0, LENDER)),
    )


@pytest.mark.parametrize("called", [True, False])
def test_a_deficit_cured_today_is_not_recorded_again_to_fund_a_payment(called: bool) -> None:
    """A repo deficit cured today (in cash when called, by a cure pledge when below the
    threshold) persists with no action tomorrow. The plan cannot borrow tomorrow against
    the cure and record the cured deficit as unmet coverage, which would let a coverage
    shortfall (weight 0.55) fund an overnight payment (weight 0.95): tomorrow's unmet
    stage equals its value with tomorrow's unmet coverage fixed at zero, and the pool is
    covered after tomorrow's borrowing."""
    inputs = _cured_then_borrowed(called=called, free_t2=0.0 if called else 1.0)
    cure = () if called else (REPO_POOL,)
    program = build_program(inputs, pt.day_zero_modes(inputs, cure))
    free = solve_stages(program, inputs)
    pinned = program.with_bounds({pt.unmet_cover_name(REPO_POOL, 1): (0.0, 0.0)})
    fixed = solve_stages(pinned, inputs)
    unmet_1 = pt.unmet_stage(1)
    assert free.stage_values[unmet_1] == pytest.approx(fixed.stage_values[unmet_1], abs=1e-9)
    assert free[pt.unmet_cover_name(REPO_POOL, 1)] <= 1e-6
    assert _deficit_after(inputs, free.values, REPO_POOL, 1) <= 1e-6
    assert pt.new_funding_row(REPO_POOL, 1) in program.constraint_names


def test_new_funding_rows_are_imposed_where_a_deficit_has_no_new_action() -> None:
    """``new_funding`` on days ``h >= 1`` at the draw locations whose deficit with no new
    action is positive, after the coverage rows of the day; ``new_funding_share`` with it
    at the standby pool, where equity is eligible."""
    inputs = with_requirement(reference_inputs(), STANDBY_POOL, 20.0, from_day=2)
    inputs = with_requirement(inputs, REPO_POOL, 60.0, from_day=3)
    names = pt.constraint_names(inputs)
    for h in range(inputs.n):
        repo = h >= 3
        standby = h >= 2
        assert (pt.new_funding_row(REPO_POOL, h) in names) is repo
        assert (pt.new_funding_row(STANDBY_POOL, h) in names) is standby
        assert (pt.new_funding_share_row(STANDBY_POOL, h) in names) is standby
        if standby:
            row = names.index(pt.new_funding_row(STANDBY_POOL, h))
            assert names[row - 1].startswith("coverage[") or names[row - 1].startswith(
                "new_funding"
            )
    assert pt.new_funding_row(REPO_POOL, 0) not in names
    point = constructive_point(inputs, pt.day_zero_modes(inputs))
    assert worst_residual(build_program(inputs), point) <= 1e-9


# Same-cutoff netting --------------------------------------------------------------------


def test_netted_classes_are_the_dealer_classes() -> None:
    assert frozenset(DEALER_CLASSES) == NETTED == NETTED_CLASSES


def _netting_case() -> PlanningInputs:
    """One day, no free cash, no securities and no new funding; a repo deficit of 5.0 is
    called; variation margin of 5.0 is due to dealer A and 5.0 is received from dealer B
    at the deadline, all of which same-cutoff netting may set against the margin."""
    one = truncated(reference_inputs(), 1)
    inputs = with_free(with_free(with_free(one, "T2", 0.0), "T5", 0.0), EQUITY, 0.0)
    inputs = with_called_deficit(inputs, REPO_POOL, 5.0)
    return replaced(
        inputs,
        opening_free_cash=0.0,
        incremental_capacity_today=0.0,
        standby_available=0.0,
        obligations=(KnownObligation(VM, 0, 5.0, "dealer_a"),),
        inflows=(KnownInflow(InflowPosition.CASH_DEADLINE, 0, 5.0, "variation_margin"),),
        netting_credit=(5.0,),
    )


def test_dealer_receipts_fund_only_dealer_payments() -> None:
    """With nothing but dealer receipts at the deadline, the netting credit pays the
    margin to dealer A and cannot pay the cash part of the repo deficit, which is left
    unmet: unmet_0 = 0.55 x 5.00001 plus the margin's cushion, 0.40 x 1e-5."""
    inputs = _netting_case()
    program = build_program(inputs)
    assert pt.deadline_own_cash_row(0) in program.constraint_names
    result = solve_stages(program, inputs)
    expected = 0.55 * (5.0 + CUSHION) + 0.40 * CUSHION
    assert result.stage_values[pt.unmet_stage(0)] == pytest.approx(expected, abs=2e-6)
    assert result[pt.cash_delivered_name(REPO_POOL, 0)] <= 1e-6
    assert result[pt.unmet_name(VM, 0)] <= CUSHION + 1e-6


def test_without_a_netting_credit_the_program_is_unchanged() -> None:
    """The own-cash row is declared only on a day with a netting credit."""
    inputs = reference_inputs()
    assert all(c == 0.0 for c in inputs.netting_credit)
    assert not any(n.startswith("deadline_own_cash") for n in pt.constraint_names(inputs))
    credited = replaced(inputs, netting_credit=(0.0, 0.5, 0.0, 0.0, 0.0))
    names = pt.constraint_names(credited)
    row = names.index(pt.deadline_own_cash_row(1))
    assert names[row - 1] == pt.deadline_payments_row(1)
    assert names[row + 1] == pt.deadline_cash_row(1)


# Speed of the program types: what HiGHS receives is unchanged --------------------------


def _reference_csc(program: LinearProgram) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The constraint matrix column-wise, gathered column by column from the rows."""
    columns: list[list[tuple[int, float]]] = [[] for _ in program.variables]
    for r, c in enumerate(program.constraints):
        for i, v in c.terms:
            columns[i].append((r, v))
    starts = np.zeros(len(program.variables) + 1, dtype=np.int64)
    rows: list[int] = []
    vals: list[float] = []
    for k, column in enumerate(columns):
        for r, v in column:
            rows.append(r)
            vals.append(v)
        starts[k + 1] = len(rows)
    return starts, np.array(rows, dtype=np.int64), np.array(vals, dtype=np.float64)


def _fresh(program: LinearProgram) -> LinearProgram:
    return LinearProgram(program.variables, program.constraints, program.objectives)


def _same_arrays(a: Sequence[np.ndarray], b: Sequence[np.ndarray]) -> bool:
    return all(
        x.dtype == y.dtype and x.shape == y.shape and bool(np.all(x == y))
        for x, y in zip(a, b, strict=True)
    )


@pytest.mark.parametrize("seed", range(40))
def test_solver_inputs_and_rounded_actions_do_not_depend_on_reused_coefficients(
    seed: int,
) -> None:
    """For generated decisions (every day-0 variant), the column-wise matrix of the
    program and of every program with hold rows appended equals the matrix gathered
    afresh from its rows, and a lexicographic solve on programs rebuilt from scratch before
    every stage gives bit-identical values, stage values and rounded day-0 actions."""
    inputs = generated_inputs(20000 + seed)

    def fresh_stage(program: LinearProgram, stage: str, options: SolverOptions) -> StageSolve:
        rebuilt = _fresh(program)
        assert _same_arrays(program.to_csc(), _reference_csc(rebuilt))
        return solve_stage(rebuilt, stage, options)

    for cure in cure_variants(inputs):
        if not jointly_curable(inputs, cure):
            continue
        program = build_program(inputs, pt.day_zero_modes(inputs, cure))
        assert _same_arrays(program.to_csc(), _reference_csc(program))
        fast = solve_lexicographic(program)
        slow = solve_lexicographic(program, stage_solver=fresh_stage)
        assert _same_arrays(fast.program.to_csc(), _reference_csc(fast.program))
        assert fast.solution.status is slow.solution.status
        assert dict(fast.solution.values) == dict(slow.solution.values)
        assert dict(fast.solution.stage_values) == dict(slow.solution.stage_values)
        if fast.solution.accepted:
            assert _rounded_actions(inputs, fast.solution.values) == _rounded_actions(
                inputs, slow.solution.values
            )


@pytest.mark.parametrize("seed", range(40))
def test_unwinds_come_from_the_pool_held_before_the_day(seed: int) -> None:
    """Pushing unwinds and substitutions out up on every day, each Treasury's total is at
    most the repo-pool quantity held before the day's deliveries (at the decision on day
    0): units delivered to the pool on a day are not unwound or released that day."""
    inputs = generated_inputs(30000 + seed)
    if not inputs.has_location(REPO_POOL):
        return
    program = build_program(inputs)
    names = [pt.unwind_name(line, h) for h in range(inputs.n) for line in inputs.treasuries]
    names += [
        pt.substitute_out_name(line, h) for h in range(inputs.n) for line in inputs.treasuries
    ]
    values = _maximise(program, names)
    j = inputs.location_index(REPO_POOL)
    for i, line in enumerate(inputs.treasuries):
        for h in range(inputs.n):
            taken = values[pt.unwind_name(line, h)] + values[pt.substitute_out_name(line, h)]
            if h == 0:
                held = inputs.pledged_quantity[i][j]
            else:
                held = values[pt.held_name(line, REPO_POOL, h - 1)]
            assert taken <= held + 1e-7, (line, h)
            assert pt.unwind_source_row(line, h) in program.constraint_names


def test_a_tolerance_artefact_at_the_tie_break_is_resolved_by_the_repeat() -> None:
    """Generated inputs 33529 (two days, a failing plan): at HiGHS's default feasibility
    tolerances the cost stage comes out 1.2e-6 below its optimum, more than its hold, and
    the tie-break is then reported infeasible. The repeat with refined tolerances is
    accepted, with the cost stage at the staged SciPy value."""
    inputs = generated_inputs(33529)
    program = build_program(inputs)
    run = solve_lexicographic(program)
    assert run.solution.accepted
    assert run.first_attempt is not None
    assert run.first_attempt.solution.status is SolveStatus.INFEASIBLE
    assert "tie_break" in run.first_attempt.solution.message
    staged = solve_stages(program, inputs)
    for stage, value in staged.stage_values.items():
        assert run.solution.stage_values[stage] == pytest.approx(value, abs=1e-6), stage
