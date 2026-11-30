"""Tests of the shared types of the rolling-horizon program."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import random

import numpy as np
import pytest
from optimiser_testing import (
    CUSTODIAN_A,
    CUSTODIAN_B,
    DEALER_A,
    EQUITY,
    LOCATIONS,
    SECURITIES,
    TREASURIES,
    reference_inputs,
    replaced,
    truncated,
    with_called_deficit,
    with_costs,
    with_coupon,
    with_equity_limit,
    with_free,
    with_haircut,
    with_margin,
    with_obligation,
    with_pledged,
    with_price,
    with_requirement,
)
from scipy.optimize import linprog

from marginbound.config.schema import RoundingDirection
from marginbound.institution.inventory import FREE, REPO_POOL, STANDBY_POOL, custodian
from marginbound.policies import plantypes as pt
from marginbound.policies.plantypes import (
    CHECK_TOLERANCE,
    CUSHION,
    DEADLINE_CLASSES,
    PLANNING_DAYS,
    ROUNDING_GRID,
    UNMET_CLASSES,
    WINDOW_CLASSES,
    CouponFlow,
    DayZeroCoverage,
    DayZeroDecision,
    KnownObligation,
    LinearProgram,
    ObjectiveSense,
    PlanningInputError,
    PlanSolution,
    ProgramBuilder,
    ProgramError,
    RowSense,
    SolverError,
    SolveStatus,
)
from marginbound.simulation.errors import OptimiserError
from marginbound.simulation.obligations import ObligationKind

# Constants ------------------------------------------------------------------------------


def test_constants() -> None:
    assert PLANNING_DAYS == 5
    assert CUSHION == 1e-5
    assert ROUNDING_GRID == 1e-6
    assert CHECK_TOLERANCE == 1e-6
    assert pt.HOLD_ABSOLUTE == 1e-6
    assert pt.HOLD_RELATIVE == 1e-7
    assert pt.MARGIN_QUANTILE == 0.95
    assert pt.MARGIN_QUANTILE_SENSITIVITIES == (0.50, 0.99)
    assert pt.SETTLEMENT_LAG == 1


@pytest.mark.parametrize(
    ("value", "tolerance"),
    [(0.0, 1e-6), (3.0, 1e-6), (-10.0, 1e-6), (1000.0, 1e-4), (-2.5e4, 2.5e-3)],
)
def test_hold_tolerance(value: float, tolerance: float) -> None:
    assert pt.hold_tolerance(value) == pytest.approx(tolerance, rel=1e-12)


def test_unmet_weights_follow_settlement_rank() -> None:
    assert pt.unmet_weight(ObligationKind.OVERNIGHT_REPO) == pytest.approx(0.95)
    assert pt.unmet_weight(ObligationKind.REPO_DEFICIT_CASH) == pytest.approx(0.55)
    assert pt.unmet_weight(ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH) == pytest.approx(0.45)
    assert pt.unmet_weight(ObligationKind.COMMITMENT_FEE) == pytest.approx(0.25)
    weights = [pt.unmet_weight(kind) for kind in ObligationKind]
    assert all(a > b for a, b in itertools.pairwise(weights))
    assert all(w > 0.0 for w in weights)


def test_class_lists() -> None:
    assert [k.rank for k in WINDOW_CLASSES] == [1, 2, 3, 4, 5]
    assert [k.rank for k in DEADLINE_CLASSES] == [12, 13, 14, 15]
    assert (*WINDOW_CLASSES, *DEADLINE_CLASSES) == UNMET_CLASSES
    assert pt.coverage_class(REPO_POOL) is ObligationKind.REPO_DEFICIT_CASH
    assert pt.coverage_class(STANDBY_POOL) is ObligationKind.STANDBY_DEFICIT_CASH
    assert pt.coverage_class(CUSTODIAN_B) is ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH
    with pytest.raises(PlanningInputError):
        pt.coverage_class(FREE)


def test_tie_break_weights_strictly_ordered_and_irregular() -> None:
    names = [f"v[{k}]" for k in range(40)]
    weights = pt.tie_break_weights(names)
    values = [weights[name] for name in names]
    assert all(1.0 <= w < 2.0 for w in values)
    assert all(a < b for a, b in itertools.pairwise(values))
    gaps = [b - a for a, b in itertools.pairwise(values)]
    assert max(gaps) - min(gaps) > 1e-3
    assert pt.tie_break_weights(names) == weights
    with pytest.raises(ProgramError):
        pt.tie_break_weights(["a[0]", "a[0]"])


def test_tie_break_weights_follow_names_not_positions() -> None:
    inputs = reference_inputs()
    names = pt.day_zero_action_names(inputs)
    weights = pt.tie_break_weights(names)
    assert set(weights) == set(names)
    assert weights[names[0]] == min(weights.values())


@pytest.mark.parametrize(
    ("value", "direction", "expected"),
    [
        (0.3, RoundingDirection.DOWN, 0.3),
        (0.3, RoundingDirection.UP, 0.3),
        (0.3000004, RoundingDirection.DOWN, 0.3),
        (0.3000004, RoundingDirection.UP, 0.300001),
        (1.2345678, RoundingDirection.DOWN, 1.234567),
        (1.2345671, RoundingDirection.UP, 1.234568),
        (0.0, RoundingDirection.UP, 0.0),
        (-0.0000015, RoundingDirection.DOWN, -0.000002),
    ],
)
def test_round_to_grid(value: float, direction: RoundingDirection, expected: float) -> None:
    rounded = pt.round_to_grid(value, direction)
    assert rounded == pytest.approx(expected, abs=1e-15)
    steps = rounded / ROUNDING_GRID
    assert abs(steps - round(steps)) < 1e-6
    if direction is RoundingDirection.DOWN:
        assert rounded <= value + 1e-15
    else:
        assert rounded >= value - 1e-15


def test_round_to_grid_rejects_non_finite() -> None:
    with pytest.raises(ProgramError):
        pt.round_to_grid(math.nan, RoundingDirection.UP)
    with pytest.raises(ProgramError):
        pt.round_to_grid(1.0, RoundingDirection.UP, 0)
    with pytest.raises(ProgramError):
        pt.round_to_grid(1.0, RoundingDirection.UP, True)


@pytest.mark.parametrize("steps", [pt.GRID_STEPS, 10**8])
def test_grid_points_and_their_neighbours_round_to_the_point(steps: int) -> None:
    """For random grid points ``k / steps`` up to a magnitude of 1,000 (and every point near
    the decimal values where the earlier guard of 1e-9 of a step failed): the double
    nearest to the point rounds to itself in both directions, so does a value one, two or
    three ulps away on either side, and rounding is idempotent. A value one step away
    still moves to its own point."""
    rng = random.Random(20261130)
    points = [rng.randrange(0, 1000 * steps) for _ in range(20_000)]
    points += [rng.randrange(10 * steps, 100 * steps) for _ in range(20_000)]
    for k in points:
        point = k / steps
        for direction in RoundingDirection:
            assert pt.round_to_grid(point, direction, steps) == point
            near = point
            for _ in range(3):
                near = math.nextafter(near, math.inf)
                assert pt.round_to_grid(near, direction, steps) == point
            near = point
            for _ in range(3):
                near = math.nextafter(near, -math.inf)
                assert pt.round_to_grid(near, direction, steps) == point
        half = (k + 0.5) / steps
        assert pt.round_to_grid(half, RoundingDirection.DOWN, steps) == point
        assert pt.round_to_grid(half, RoundingDirection.UP, steps) == (k + 1) / steps
        once = pt.round_to_grid(half, RoundingDirection.UP, steps)
        assert pt.round_to_grid(once, RoundingDirection.DOWN, steps) == once


def test_rounding_keeps_its_direction_beyond_the_snap() -> None:
    """A value further from a grid point than a few ulps keeps its direction: down at or
    below it, up at or above it, within one step."""
    rng = random.Random(7)
    for _ in range(20_000):
        value = rng.uniform(0.0, 500.0)
        down = pt.round_to_grid(value, RoundingDirection.DOWN)
        up = pt.round_to_grid(value, RoundingDirection.UP)
        tolerance = 8.0 * math.ulp(value)
        assert down <= value + tolerance and up >= value - tolerance
        assert value - down < ROUNDING_GRID + tolerance
        assert up - value < ROUNDING_GRID + tolerance


@pytest.mark.parametrize(
    ("price", "steps"),
    [
        (0.9, 10**6),
        (1.0, 10**6),
        (1.01145, 10**6),
        (9.99, 10**6),
        (10.0, 10**7),
        (75.0, 10**7),
        (100.0, 10**8),
        (150.0, 10**8),
        (1000.0, 10**9),
    ],
)
def test_quantity_grid_of_a_line(price: float, steps: int) -> None:
    """Notes near par keep the grid of 1e-6 units; a unit worth 10 or more is rounded on a
    finer power-of-ten grid, one step worth less than ten times 1e-6."""
    assert pt.quantity_grid_steps(price) == steps
    assert price / steps < 10.0 * ROUNDING_GRID


def test_quantity_grid_rejects_an_invalid_price() -> None:
    for price in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ProgramError):
            pt.quantity_grid_steps(price)


def test_family_rounding_directions() -> None:
    up = {f for f, d in pt.FAMILY_ROUNDING.items() if d is RoundingDirection.UP}
    assert up == {
        pt.VariableFamily.PLEDGE,
        pt.VariableFamily.SUBSTITUTE_IN,
        pt.VariableFamily.CASH_DELIVERED,
    }
    assert pt.FAMILY_ROUNDING[pt.VariableFamily.BORROW] is RoundingDirection.DOWN
    assert pt.FAMILY_ROUNDING[pt.VariableFamily.SUBSTITUTE_OUT] is RoundingDirection.DOWN


def test_errors_are_computational() -> None:
    for error in (PlanningInputError, ProgramError, SolverError):
        assert issubclass(error, pt.PlanningError)
        assert issubclass(error, OptimiserError)


# Names ----------------------------------------------------------------------------------


def test_names_follow_the_convention() -> None:
    assert pt.pledge_name("T2", REPO_POOL, 0) == "pledge[T2,repo_pool,0]"
    assert pt.held_name("EQ", STANDBY_POOL, 3) == "held[EQ,standby_pool,3]"
    assert pt.cash_delivered_name(CUSTODIAN_A, 1) == "cash_delivered[custodian.dealer_a,1]"
    assert pt.unmet_name(ObligationKind.TERM_REPO, 2) == "unmet[term_repo,2]"
    assert pt.unmet_cover_name(CUSTODIAN_B, 0) == "unmet_cover[custodian.dealer_b,0]"
    assert pt.borrow_name(4) == "borrow[4]"
    assert pt.buffer_units_name("T10") == "buffer_units[T10]"
    assert pt.coverage_row(REPO_POOL, 0) == "coverage[repo_pool,0]"
    assert pt.unmet_cap_row(ObligationKind.COMMITMENT_FEE, 2) == "unmet_cap[commitment_fee,2]"
    assert pt.hold_row(pt.unmet_stage(1)) == "hold[unmet_1]"
    assert pt.hold_unmet_row(ObligationKind.OVERNIGHT_REPO) == "hold_unmet[overnight_repo,0]"
    assert pt.hold_unmet_cover_row(REPO_POOL) == "hold_unmet_cover[repo_pool,0]"
    assert pt.stage_names(2) == ("unmet_0", "unmet_1", "liquidity_buffer", "cost", "tie_break")


def test_parse_name_round_trip() -> None:
    assert pt.parse_name("pledge[T2,custodian.dealer_a,3]") == (
        "pledge",
        ("T2", "custodian.dealer_a", "3"),
    )
    assert pt.parse_name("hold[liquidity_buffer]") == ("hold", ("liquidity_buffer",))
    for bad in ("pledge", "pledge[T2", "a[b[c]]", "Pledge[x]"):
        with pytest.raises(ProgramError):
            pt.parse_name(bad)


def test_invalid_name_keys_are_refused() -> None:
    with pytest.raises(ProgramError):
        pt.sell_name("T 2", 0)
    with pytest.raises(ProgramError):
        pt.sell_name("T2,T5", 0)
    with pytest.raises(ProgramError):
        pt.location_token(FREE)
    with pytest.raises(ProgramError):
        pt.unmet_name(ObligationKind.REPO_DEFICIT_CASH, 0)
    with pytest.raises(ProgramError):
        pt.unmet_cap_row(ObligationKind.TERM_REPO, 1)
    with pytest.raises(ProgramError):
        pt.unmet_stage(-1)


def test_location_tokens() -> None:
    assert pt.location_token(REPO_POOL) == "repo_pool"
    assert pt.location_token(STANDBY_POOL) == "standby_pool"
    assert pt.location_token(custodian("dealer_b")) == "custodian.dealer_b"


def _families(names: tuple[str, ...]) -> list[str]:
    return [pt.parse_name(name)[0] for name in names]


def test_variable_names_declared_order() -> None:
    inputs = reference_inputs()
    names = pt.variable_names(inputs)
    assert len(names) == len(set(names))
    per_day = 16 + 16 + 4 + 4 + 3 + 3 + 3 + 4 + 7 + len(UNMET_CLASSES) + 4
    assert len(names) == 5 * per_day + 4
    assert names[:per_day] == pt.day_variable_names(inputs, 0)
    assert names[0] == "pledge[T2,repo_pool,0]"
    assert names[per_day] == "pledge[T2,repo_pool,1]"
    assert names[-4:] == tuple(pt.buffer_units_name(line) for line in SECURITIES)
    for h in range(5):
        assert all(pt.parse_name(n)[1][-1] == str(h) for n in pt.day_variable_names(inputs, h))
    families = _families(pt.day_variable_names(inputs, 0))
    for family in set(families):
        positions = [k for k, f in enumerate(families) if f == family]
        assert positions == list(range(positions[0], positions[-1] + 1))
    assert set(families) == {f.value for f in pt.VariableFamily} - {"buffer_units"}


def test_unwind_and_substitution_variables_are_treasuries_only() -> None:
    names = pt.day_variable_names(reference_inputs(), 0)
    assert pt.unwind_name("T10", 0) in names
    assert pt.unwind_name(EQUITY, 0) not in names
    assert pt.substitute_in_name(EQUITY, 0) not in names
    assert pt.sell_name(EQUITY, 0) in names


def test_constraint_names_declared_order() -> None:
    inputs = reference_inputs()
    names = pt.constraint_names(inputs)
    assert len(names) == len(set(names))
    day0, later = 16 + 4 + 3 + 5 + 4 + 1 + 3, 16 + 4 + 3 + 5 + 3 + 4 + 3 + 3
    assert len(pt.day_constraint_names(inputs, 0)) == day0
    assert len(pt.day_constraint_names(inputs, 1)) == later
    assert len(names) == day0 + 4 * later + 4 + 4
    assert pt.borrow_capacity_row(0) not in names
    assert pt.borrow_capacity_row(1) in names
    assert pt.unmet_cap_row(ObligationKind.INCREMENTAL_BORROWING, 0) not in names
    assert pt.buffer_sale_limit_row(EQUITY) not in names
    assert pt.unwind_acceptance_row("proceeds") in names
    assert pt.unwind_acceptance_row("credit") not in names
    limited = with_equity_limit(inputs, 0.2, 0.2)
    assert pt.constraint_names(limited)[-1] == pt.buffer_sale_limit_row(EQUITY)
    single = truncated(inputs, 1)
    assert pt.constraint_names(single) == (
        *pt.day_constraint_names(single, 0),
        *(pt.buffer_end_row(line) for line in SECURITIES),
    )
    assert pt.constraint_names(truncated(limited, 1))[-1] == pt.buffer_end_row(EQUITY)


def test_day_zero_action_names_in_declared_order() -> None:
    inputs = reference_inputs()
    actions = pt.day_zero_action_names(inputs)
    declared = pt.day_variable_names(inputs, 0)
    assert list(actions) == [n for n in declared if n in set(actions)]
    assert set(_families(actions)) == {
        "pledge",
        "sell",
        "unwind",
        "substitute_in",
        "substitute_out",
        "cash_delivered",
        "borrow",
        "draw",
    }
    assert set(pt.FAMILY_ROUNDING) == {pt.VariableFamily(f) for f in _families(actions)}


# Planning inputs ------------------------------------------------------------------------


def test_reference_inputs_shape() -> None:
    inputs = reference_inputs()
    assert inputs.n == 5
    assert inputs.days == (2, 3, 4, 5, 6)
    assert inputs.treasuries == TREASURIES
    assert inputs.locations == LOCATIONS
    assert inputs.haircut("T5", CUSTODIAN_A, 2) == 0.04
    assert inputs.unit_collateral_value("T2", REPO_POOL, 0) == pytest.approx(0.95)
    assert inputs.unit_collateral_value(EQUITY, STANDBY_POOL, 0) == pytest.approx(75.0)
    assert inputs.obligation_amount(ObligationKind.VARIATION_MARGIN, 0) == 1.0
    assert inputs.obligation_amount(ObligationKind.VARIATION_MARGIN, 1) == 0.0
    assert inputs.equity_sale_bound(0) is None


def test_reference_surpluses() -> None:
    inputs = reference_inputs()
    expected = {REPO_POOL: 2.75, STANDBY_POOL: 0.93, CUSTODIAN_A: 0.075, CUSTODIAN_B: 0.105}
    for location, surplus in expected.items():
        for h in range(inputs.n):
            assert inputs.existing_surplus(location, h) == pytest.approx(surplus, abs=1e-12)
            assert inputs.topup_bound(location, h) == 0.0


def test_inputs_are_immutable() -> None:
    inputs = reference_inputs()
    with pytest.raises(dataclasses.FrozenInstanceError):
        inputs.day = 3  # type: ignore[misc]
    assert isinstance(inputs.prices, tuple)
    assert isinstance(inputs.haircuts[0][0], tuple)


def test_inputs_record_is_plain_data() -> None:
    inputs = with_coupon(reference_inputs(), "T5", 3, 0.0125, forgone_through=1)
    record = inputs.as_record()
    text = json.dumps(record)
    assert '"custodian.dealer_a"' in text
    assert record["unwind_due_classes"] == sorted(k.value for k in WINDOW_CLASSES)


def test_runoffs() -> None:
    inputs = replaced(
        reference_inputs(),
        existing_incremental=4.0,
        availability=(1.0, 0.5, 0.5, 1.0, 0.0),
        existing_standby=3.0,
    )
    assert inputs.incremental_runoff(0) == 4.0
    assert inputs.incremental_runoff(2) == 1.0
    assert inputs.incremental_runoff(4) == 0.0
    repaid = with_obligation(inputs, ObligationKind.STANDBY_PRINCIPAL, 1, 3.0)
    assert repaid.standby_runoff(0) == 3.0
    assert repaid.standby_runoff(1) == 0.0
    assert repaid.no_action_secured(STANDBY_POOL, 0) == 3.0
    assert repaid.no_action_secured(REPO_POOL, 2) == pytest.approx(41.0)


def test_standby_equity_counted_within_its_share() -> None:
    inputs = with_pledged(
        replaced(reference_inputs(), existing_standby=4.0), EQUITY, STANDBY_POOL, 0.1
    )
    inputs = with_free(inputs, EQUITY, 0.3)
    # equity 0.1 x 100 x 0.75 = 7.5, counted at most 0.5 x 4.0 = 2.0
    assert inputs.existing_collateral_value(STANDBY_POOL, 0) == pytest.approx(0.93 + 2.0)
    assert inputs.existing_surplus(STANDBY_POOL, 0) == pytest.approx(0.93 + 2.0 - 4.0)
    assert inputs.topup_bound(STANDBY_POOL, 0) == pytest.approx(4.0 - 2.93)


def test_called_deficit_helper_sets_the_deficit_exactly() -> None:
    inputs = with_called_deficit(reference_inputs(), REPO_POOL, 0.40)
    assert inputs.called[0]
    assert inputs.topup_bound(REPO_POOL, 0) == pytest.approx(0.40, abs=1e-12)
    assert inputs.topup_bound(REPO_POOL, 1) == 0.0
    assert inputs.curable(REPO_POOL)


def test_curable_needs_free_eligible_treasuries() -> None:
    inputs = with_called_deficit(reference_inputs(), REPO_POOL, 0.05, called=False)
    assert inputs.curable(REPO_POOL)
    empty = with_free(with_free(inputs, "T2", 0.0), "T5", 0.0)
    assert not empty.curable(REPO_POOL)
    tight = with_free(with_free(inputs, "T2", 0.0), "T5", 0.05 / 0.95)
    assert not tight.curable(REPO_POOL)
    enough = with_free(with_free(inputs, "T2", 0.0), "T5", (0.05 + CUSHION) / 0.95 + 1e-9)
    assert enough.curable(REPO_POOL)


@pytest.mark.parametrize(
    "change",
    [
        {"days": (2, 3, 5, 6, 7)},
        {"days": tuple(range(2, 8)), "calendar_days": (1,) * 6},
        {"calendar_days": (1, 1, 1, 1, 0)},
        {"prices": (1.0, 1.0, 1.0)},
        {"prices": (1.0, -1.0, 1.0, 100.0)},
        {"prices": (1.0, math.inf, 1.0, 100.0)},
        {"equity_line": "T10"},
        {"securities": ("T2", "T5", "T5", "EQ")},
        {"locations": (STANDBY_POOL, REPO_POOL, CUSTODIAN_A, CUSTODIAN_B)},
        {"locations": (REPO_POOL, CUSTODIAN_A, STANDBY_POOL, CUSTODIAN_B)},
        {"cash_valuation": (1.0, 1.0, 1.0, 1.5)},
        {"rollover": (1.0, 1.0, 1.2, 1.0, 1.0)},
        {"margin_outflow": (0.5, 0.0, 0.0, 0.0, 0.0)},
        {"margin_quantile": 1.0},
        {"release_lag": -1},
        {"called": (True, False, False, False)},
        {"equity_sale_room_today": 0.2},
        {"unwind_due_classes": frozenset({ObligationKind.VARIATION_MARGIN})},
        {
            "commitment_fee_reduction": (
                (0.0,) * 5,
                (0.1,) + (0.0,) * 4,
                *((0.0,) * 5,) * 2,
                (0.0, 0.0, 0.0, 0.0, 0.1),
            )
        },
        {"unwind_proceeds": ((1.0,) * 5, (1.0,) * 5, (1.0,) * 5, (1.0,) * 5)},
        {"opening_free_cash": -0.1},
        {"standby_in_force": 1},
    ],
)
def test_malformed_inputs_are_refused(change: dict[str, object]) -> None:
    with pytest.raises(PlanningInputError):
        replaced(reference_inputs(), **change)


def test_eligibility_rules_are_enforced() -> None:
    inputs = reference_inputs()
    with pytest.raises(PlanningInputError):
        with_haircut(inputs, EQUITY, REPO_POOL, 0.5)
    with pytest.raises(PlanningInputError):
        with_haircut(inputs, "T2", REPO_POOL, 1.0)
    eligible = [list(row) for row in inputs.eligible]
    eligible[3][0] = True
    with pytest.raises(PlanningInputError):
        replaced(inputs, eligible=tuple(tuple(r) for r in eligible))
    with pytest.raises(PlanningInputError):
        with_pledged(inputs, EQUITY, CUSTODIAN_A, 0.1)


def test_generated_classes_after_day_zero_are_refused() -> None:
    inputs = reference_inputs()
    with_obligation(inputs, ObligationKind.INCREMENTAL_BORROWING, 0, 0.2)
    for kind in pt.GENERATED_CLASSES:
        with pytest.raises(PlanningInputError):
            with_obligation(inputs, kind, 1, 0.2)
    with pytest.raises(PlanningInputError):
        with_obligation(inputs, ObligationKind.TERM_REPO, 5, 12.0)
    with pytest.raises(PlanningInputError):
        KnownObligation(ObligationKind.REPO_DEFICIT_CASH, 0, 0.3, "lender")
    with pytest.raises(PlanningInputError):
        KnownObligation(ObligationKind.TERM_REPO, 0, -1.0, "lender")


def test_coupon_flow_rules() -> None:
    assert CouponFlow("T5", 3, 0.01, 40.0, 1).forgone_through == 1
    with pytest.raises(PlanningInputError):
        CouponFlow("T5", 3, 0.01, 40.0, 3)
    with pytest.raises(PlanningInputError):
        CouponFlow("T5", 3, -0.01, 40.0)
    with pytest.raises(PlanningInputError):
        with_coupon(reference_inputs(), EQUITY, 2, 0.01)


def test_helpers_keep_prices_and_proceeds_consistent() -> None:
    inputs = with_price(with_costs(reference_inputs(), 0.0025, 0.01), "T10", 0.97)
    i = inputs.security_index("T10")
    assert inputs.sale_proceeds[i][2] == pytest.approx(0.97 * (1 - 0.0025))
    assert inputs.unwind_proceeds[i][0] == pytest.approx(0.97 * (1 - 0.0025))
    assert inputs.sale_cost[i][4] == pytest.approx(0.97 * 0.0025)
    assert inputs.sale_proceeds[3][0] == pytest.approx(100.0 * 0.99)
    assert inputs.unwind_proceeds[3] == (0.0,) * 5
    margin = with_margin(inputs, (0.0, 0.3, 0.2, 0.1, 0.0))
    assert margin.margin_outflow[1] == 0.3
    raised = with_requirement(inputs, CUSTODIAN_A, 5.4, from_day=1)
    assert raised.secured_requirement[2][:2] == (3.60, 5.4)
    assert raised.topup_bound(CUSTODIAN_A, 1) == pytest.approx(5.4 - 3.675)


def test_equity_sale_bound_lowered_by_cushion_today() -> None:
    inputs = with_equity_limit(reference_inputs(), room_today=0.2, daily=0.2)
    assert inputs.equity_sale_bound(0) == pytest.approx(0.2 - CUSHION)
    assert inputs.equity_sale_bound(3) == 0.2
    closed = with_equity_limit(reference_inputs(), room_today=0.0, daily=0.2)
    assert closed.equity_sale_bound(0) == 0.0


def test_truncated_plan() -> None:
    inputs = truncated(with_obligation(reference_inputs(), ObligationKind.TERM_REPO, 3, 12.0), 2)
    assert inputs.n == 2
    assert inputs.days == (2, 3)
    assert all(o.day < 2 for o in inputs.obligations)
    assert len(inputs.commitment_fee_reduction) == 2


# Day-0 coverage modes -------------------------------------------------------------------


def test_reference_modes_are_imposed() -> None:
    inputs = reference_inputs()
    modes = pt.day_zero_modes(inputs)
    assert set(modes.values()) == {DayZeroCoverage.IMPOSED}
    assert pt.cure_candidates(inputs) == ()
    blocked = pt.day_zero_blocked(inputs, modes)
    assert blocked == {pt.cash_delivered_name(loc, 0) for loc in LOCATIONS}
    # surplus above the cushion: the cushion is added in full
    assert pt.coverage_rhs(inputs, REPO_POOL, 0, modes[REPO_POOL]) == pytest.approx(40.0 + CUSHION)
    assert pt.coverage_rhs(inputs, REPO_POOL, 1, modes[REPO_POOL]) == pytest.approx(40.0)
    for loc in LOCATIONS:
        assert pt.cover_unmet_bound(inputs, loc, 0, modes[loc]) == 0.0


def test_imposed_mode_with_a_surplus_below_the_cushion() -> None:
    inputs = with_requirement(reference_inputs(), CUSTODIAN_A, 3.675 - 4e-6, from_day=0)
    mode = pt.day_zero_modes(inputs)[CUSTODIAN_A]
    assert mode is DayZeroCoverage.IMPOSED
    rhs = pt.coverage_rhs(inputs, CUSTODIAN_A, 0, mode)
    # the row holds with no new action
    assert rhs == pytest.approx(3.675, abs=1e-12)
    assert rhs <= inputs.existing_collateral_value(CUSTODIAN_A, 0) + 1e-15


def test_called_mode() -> None:
    inputs = with_called_deficit(reference_inputs(), CUSTODIAN_B, 0.25)
    modes = pt.day_zero_modes(inputs)
    assert modes[CUSTODIAN_B] is DayZeroCoverage.CALLED
    rhs = pt.coverage_rhs(inputs, CUSTODIAN_B, 0, modes[CUSTODIAN_B])
    bound = pt.cover_unmet_bound(inputs, CUSTODIAN_B, 0, modes[CUSTODIAN_B])
    assert bound == pytest.approx(0.25 + CUSHION)
    # with no new action, the unmet part at its bound meets the row exactly
    existing = inputs.existing_collateral_value(CUSTODIAN_B, 0)
    assert existing + bound == pytest.approx(rhs, abs=1e-12)
    assert pt.cash_delivered_name(CUSTODIAN_B, 0) not in pt.day_zero_blocked(inputs, modes)


def test_relaxed_and_cure_modes() -> None:
    inputs = with_called_deficit(reference_inputs(), REPO_POOL, 0.06, called=False)
    assert pt.cure_candidates(inputs) == (REPO_POOL,)
    relaxed = pt.day_zero_modes(inputs)
    assert relaxed[REPO_POOL] is DayZeroCoverage.RELAXED
    rhs = pt.coverage_rhs(inputs, REPO_POOL, 0, relaxed[REPO_POOL])
    assert rhs == pytest.approx(inputs.existing_collateral_value(REPO_POOL, 0), abs=1e-12)
    blocked = pt.day_zero_blocked(inputs, relaxed)
    assert pt.borrow_name(0) in blocked
    assert pt.substitute_out_name("T5", 0) in blocked
    assert pt.substitute_in_name("T2", 0) in blocked
    assert pt.draw_name(0) not in blocked
    cured = pt.day_zero_modes(inputs, cure=(REPO_POOL,))
    assert cured[REPO_POOL] is DayZeroCoverage.CURE
    secured = inputs.secured_requirement[0][0]
    assert pt.coverage_rhs(inputs, REPO_POOL, 0, cured[REPO_POOL]) == pytest.approx(
        secured + CUSHION
    )
    assert pt.cover_unmet_bound(inputs, REPO_POOL, 0, cured[REPO_POOL]) == 0.0
    assert pt.borrow_name(0) not in pt.day_zero_blocked(inputs, cured)
    with pytest.raises(PlanningInputError):
        pt.day_zero_modes(inputs, cure=(STANDBY_POOL,))


def test_relaxed_standby_blocks_draws() -> None:
    inputs = with_called_deficit(reference_inputs(), STANDBY_POOL, 0.03, called=False)
    modes = pt.day_zero_modes(inputs)
    assert modes[STANDBY_POOL] is DayZeroCoverage.RELAXED
    assert pt.draw_name(0) in pt.day_zero_blocked(inputs, modes)
    assert pt.borrow_name(0) not in pt.day_zero_blocked(inputs, modes)


def test_uncurable_deficit_is_not_a_candidate() -> None:
    inputs = with_called_deficit(reference_inputs(), REPO_POOL, 0.06, called=False)
    inputs = with_free(with_free(inputs, "T2", 0.0), "T5", 0.0)
    assert pt.cure_candidates(inputs) == ()
    with pytest.raises(PlanningInputError):
        pt.day_zero_modes(inputs, cure=(REPO_POOL,))


# Linear program -------------------------------------------------------------------------


def _small_program() -> LinearProgram:
    builder = ProgramBuilder()
    builder.add_variable("x[0]")
    builder.add_variable("y[0]", 0.0, 4.0)
    builder.add_variable("z[0]", 1.0, 3.0)
    builder.add_constraint("a[0]", [("x[0]", 1.0), ("y[0]", 2.0), ("x[0]", 0.5)], RowSense.LE, 10.0)
    builder.add_constraint("b[0]", [("y[0]", 1.0), ("z[0]", -1.0)], RowSense.GE, -1.0)
    builder.add_constraint("c[0]", [("x[0]", 1.0), ("z[0]", 1.0)], RowSense.EQ, 5.0)
    builder.add_objective("first", ObjectiveSense.MAXIMISE, [("x[0]", 1.0), ("y[0]", 1.0)], 2.0)
    builder.add_objective("second", ObjectiveSense.MINIMISE, [("z[0]", 1.0)])
    return builder.build()


def test_builder_merges_and_orders_terms() -> None:
    program = _small_program()
    assert program.variable_names == ("x[0]", "y[0]", "z[0]")
    assert program.constraint("a[0]").terms == ((0, 1.5), (1, 2.0))
    assert program.stage_names == ("first", "second")
    builder = ProgramBuilder()
    builder.add_variable("x[0]")
    builder.add_constraint("r[0]", [("x[0]", 1.0), ("x[0]", -1.0)], RowSense.LE, 1.0)
    assert builder.build().constraints[0].terms == ()
    with pytest.raises(ProgramError):
        builder.add_variable("x[0]")
    with pytest.raises(ProgramError):
        builder.add_constraint("r[1]", [("nothing[0]", 1.0)], RowSense.LE, 1.0)


def test_program_evaluation() -> None:
    program = _small_program()
    values = (2.0, 1.5, 3.0)
    assert program.row_activity("a[0]", values) == pytest.approx(6.0)
    assert program.row_activity(1, values) == pytest.approx(-1.5)
    assert program.objective_value("first", values) == pytest.approx(5.5)
    assert program.constraint("b[0]").violation(-1.5) == pytest.approx(0.5)
    assert program.constraint("a[0]").violation(6.0) == 0.0
    assert program.constraint("c[0]").violation(5.25) == pytest.approx(0.25)
    named = program.values_by_name(values)
    assert named["y[0]"] == 1.5
    assert program.values_in_order(named) == values
    with pytest.raises(ProgramError):
        program.row_activity(0, (1.0, 2.0))
    with pytest.raises(ProgramError):
        program.values_in_order({"x[0]": 1.0})
    with pytest.raises(ProgramError):
        program.index("w[0]")
    with pytest.raises(ProgramError):
        program.objective("third")


def test_solver_arrays() -> None:
    program = _small_program()
    starts, rows, vals = program.to_csc()
    dense = np.zeros((3, 3))
    for col in range(3):
        for k in range(starts[col], starts[col + 1]):
            dense[rows[k], col] = vals[k]
    assert dense.tolist() == [[1.5, 2.0, 0.0], [0.0, 1.0, -1.0], [1.0, 0.0, 1.0]]
    lower, upper = program.row_bounds()
    assert lower.tolist() == [-math.inf, -1.0, 5.0]
    assert upper.tolist() == [10.0, math.inf, 5.0]
    col_lower, col_upper = program.column_bounds()
    assert col_lower.tolist() == [0.0, 0.0, 1.0]
    assert col_upper.tolist() == [math.inf, 4.0, 3.0]
    assert program.objective_vector("first").tolist() == [1.0, 1.0, 0.0]


def test_solver_arrays_solve_to_the_program_optimum() -> None:
    program = _small_program()
    starts, rows, vals = program.to_csc()
    lower, upper = program.row_bounds()
    col_lower, col_upper = program.column_bounds()
    matrix = np.zeros((len(program.constraints), len(program.variables)))
    for col in range(len(program.variables)):
        for k in range(starts[col], starts[col + 1]):
            matrix[rows[k], col] = vals[k]
    finite_upper = np.isfinite(upper)
    finite_lower = np.isfinite(lower)
    a_ub = np.vstack([matrix[finite_upper], -matrix[finite_lower]])
    b_ub = np.concatenate([upper[finite_upper], -lower[finite_lower]])
    result = linprog(
        -program.objective_vector("first"),
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=list(zip(col_lower, [None if math.isinf(u) else u for u in col_upper], strict=True)),
        method="highs",
    )
    assert result.status == 0
    # maximise x + y with x + z = 5, z >= 1, 1.5 x + 2 y <= 10, y >= z - 1: x = 4, y = 2
    assert program.objective_value("first", tuple(result.x)) == pytest.approx(2.0 + 6.0)
    assert all(
        c.violation(program.row_activity(k, tuple(result.x))) <= 1e-9
        for k, c in enumerate(program.constraints)
    )


def test_permuted_program_is_equivalent() -> None:
    program = _small_program()
    rng = random.Random(7)
    values = (2.0, 1.5, 3.0)
    for _ in range(10):
        columns = list(range(3))
        rows = list(range(3))
        rng.shuffle(columns)
        rng.shuffle(rows)
        permuted = program.permuted(columns, rows)
        assert set(permuted.variable_names) == set(program.variable_names)
        assert [permuted.variable_names[k] for k in range(3)] == [
            program.variable_names[c] for c in columns
        ]
        moved = permuted.values_in_order(program.values_by_name(values))
        for name in program.constraint_names:
            assert permuted.row_activity(name, moved) == program.row_activity(name, values)
            assert permuted.constraint(name).sense is program.constraint(name).sense
        for stage in program.stage_names:
            assert permuted.objective_value(stage, moved) == program.objective_value(stage, values)
        inverse_columns = [columns.index(k) for k in range(3)]
        inverse_rows = [rows.index(k) for k in range(3)]
        assert permuted.permuted(inverse_columns, inverse_rows) == program
    with pytest.raises(ProgramError):
        program.permuted([0, 0, 1], [0, 1, 2])
    with pytest.raises(ProgramError):
        program.permuted([0, 1, 2], [0, 1])


def test_program_with_rows_and_bounds() -> None:
    program = _small_program()
    held = program.with_constraint(
        pt.hold_row("first"), {"x[0]": 1.0, "y[0]": 1.0, "z[0]": 0.0}, RowSense.GE, 5.999999
    )
    assert held.constraint_names[-1] == "hold[first]"
    assert held.constraint("hold[first]").terms == ((0, 1.0), (1, 1.0))
    assert program.constraint_names == ("a[0]", "b[0]", "c[0]")
    bounded = program.with_bounds({"y[0]": (0.0, 0.0)})
    assert bounded.variable("y[0]").upper == 0.0
    assert program.variable("y[0]").upper == 4.0


@pytest.mark.parametrize(
    "terms",
    [((1, 1.0), (0, 1.0)), ((0, 1.0), (0, 2.0)), ((5, 1.0),), ((0, 0.0),), ((0, math.nan),)],
)
def test_malformed_terms_are_refused(terms: tuple[tuple[int, float], ...]) -> None:
    with pytest.raises(ProgramError):
        LinearProgram(
            (pt.Variable("x[0]"), pt.Variable("y[0]")),
            (pt.Constraint("r[0]", RowSense.LE, 1.0, terms),),
            (),
        )


def test_malformed_programs_are_refused() -> None:
    with pytest.raises(ProgramError):
        pt.Variable("x[0]", 1.0, 0.0)
    with pytest.raises(ProgramError):
        pt.Variable("x[0]", -math.inf)
    with pytest.raises(ProgramError):
        pt.Constraint("r[0]", RowSense.LE, math.inf, ())
    with pytest.raises(ProgramError):
        LinearProgram((pt.Variable("x[0]"), pt.Variable("x[0]")), (), ())
    with pytest.raises(ProgramError):
        LinearProgram(
            (pt.Variable("x[0]"),),
            (),
            (
                pt.StageObjective("s", ObjectiveSense.MINIMISE, ()),
                pt.StageObjective("s", ObjectiveSense.MAXIMISE, ()),
            ),
        )


# Solutions and the day-0 decision -------------------------------------------------------


def test_plan_solution() -> None:
    solution = PlanSolution(
        SolveStatus.OPTIMAL,
        {"x[0]": 1.0},
        {"unmet_0": 0.0},
        {"a[0]": 0.0, "b[0]": 3e-13},
    )
    assert solution.accepted
    assert solution.max_residual == 3e-13
    assert solution.value("x[0]") == 1.0
    with pytest.raises(SolverError):
        solution.value("y[0]")
    with pytest.raises(TypeError):
        solution.values["x[0]"] = 2.0  # type: ignore[index]
    failed = PlanSolution(SolveStatus.CHECK_FAILURE, {}, {}, {"a[0]": 2e-6}, "row a[0]")
    assert not failed.accepted
    assert failed.as_record()["status"] == "check_failure"
    assert PlanSolution(SolveStatus.INFEASIBLE, {}, {}, {}).max_residual == 0.0


def test_day_zero_decision_from_values() -> None:
    inputs = reference_inputs()
    values = dict.fromkeys(pt.variable_names(inputs), 0.0)
    values[pt.pledge_name("T2", STANDBY_POOL, 0)] = 2.5
    values[pt.sell_name(EQUITY, 0)] = 0.1
    values[pt.unwind_name("T10", 0)] = 3.0
    values[pt.substitute_in_name("T2", 0)] = 1.0
    values[pt.substitute_out_name("T5", 0)] = 1.0
    values[pt.cash_delivered_name(CUSTODIAN_A, 0)] = 0.2
    values[pt.borrow_name(0)] = 1.25
    values[pt.draw_name(0)] = 2.0
    values[pt.unmet_name(ObligationKind.VARIATION_MARGIN, 0)] = 0.5
    values[pt.unmet_cover_name(REPO_POOL, 0)] = 0.1
    values[pt.sell_name("T2", 1)] = 9.0
    values[pt.borrow_name(1)] = 9.0
    values[pt.pledge_name("T5", REPO_POOL, 0)] = -1e-12
    decision = DayZeroDecision.from_values(inputs, values)
    assert decision.pledges == {(STANDBY_POOL, "T2"): 2.5}
    assert decision.sales == {EQUITY: 0.1}
    assert decision.unwinds == {"T10": 3.0}
    assert decision.substitute_in == {"T2": 1.0}
    assert decision.substitute_out == {"T5": 1.0}
    assert decision.cash_delivered == {CUSTODIAN_A: 0.2}
    assert decision.borrow == 1.25
    assert decision.draw == 2.0
    assert decision.unmet == {ObligationKind.VARIATION_MARGIN: 0.5}
    assert decision.unmet_cover == {REPO_POOL: 0.1}
    assert not decision.is_empty
    json.dumps(decision.as_record())
    empty = DayZeroDecision.from_values(inputs, dict.fromkeys(pt.variable_names(inputs), 0.0))
    assert empty.is_empty
    del values[pt.draw_name(0)]
    with pytest.raises(SolverError):
        DayZeroDecision.from_values(inputs, values)


def test_reference_counterparty_names() -> None:
    inputs = reference_inputs()
    assert inputs.obligations[0].counterparty == DEALER_A
    assert inputs.obligations[0].rank == 12
    assert not inputs.obligations[0].in_securities_window
