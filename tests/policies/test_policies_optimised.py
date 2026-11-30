"""Tests of the rolling-horizon policy: rounding of the day-0 decisions, their actions, the
day-0 coverage variants, the acceptance test of today's unwinds, and the policy on the
engine's observations, with its error behaviour.

Hand cases use the reference planning state of ``optimiser_testing`` (notes at 1.00 per
unit, equity at 100; repo pool T5 25 and T10 20 against 40 at 5%, surplus 2.75; standby
pool T2 1.00 against nothing at 7%, surplus 0.93; free T2 23, T5 15, equity 0.40; free
cash 10; variation margin of 1.00 due today).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

from types import MappingProxyType

import pytest
from integration_testing import (
    conditions,
    config_with,
    flat,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    plain_parameters,
    reference_config,
    reference_parameters,
)
from optimiser_testing import (
    CUSTODIAN_A,
    EQUITY,
    LENDER,
    TREASURIES,
    reference_inputs,
    replaced,
    truncated,
    with_called_deficit,
    with_free,
    with_haircut,
    with_requirement,
)

import marginbound.policies.optimised as optimised_module
import marginbound.policies.plantypes as pt
from marginbound.config.schema import RoundingDirection
from marginbound.funding.actions import (
    Borrow,
    DrawStandby,
    PledgeIndependentAmount,
    PledgeRepo,
    PledgeStandby,
    ReleaseIndependentAmount,
    ReleaseRepo,
    ReleaseStandby,
    SecurityQuantity,
    Sell,
    Substitute,
    Unwind,
)
from marginbound.institution.inventory import REPO_POOL, STANDBY_POOL
from marginbound.policies.lexicographic import solve_plan
from marginbound.policies.optimised import (
    ACTION_FLOOR,
    ROLLING_HORIZON,
    PlanComputationError,
    RollingHorizonPolicy,
    RollingHorizonSettings,
    RoundedDecision,
    better_solution,
    cure_variants,
    day_zero_actions,
    round_decision,
    rounded_release,
)
from marginbound.policies.plantypes import (
    CUSHION,
    DayZeroDecision,
    ObjectiveSense,
    PlanningInputError,
    PlanSolution,
    SolverError,
    SolveStatus,
)
from marginbound.policies.program import build_program
from marginbound.policies.solver import SolverOptions
from marginbound.simulation import (
    POLICY_NAMES,
    STANDARD_POLICIES,
    ActionError,
    PathStatus,
    run_standard,
    standard_policy,
)
from marginbound.simulation.errors import ComputationalError, OptimiserError
from marginbound.simulation.obligations import ObligationKind
from marginbound.simulation.policy import Action, Observation

TERM = ObligationKind.TERM_REPO


def _decision(**fields: object) -> DayZeroDecision:
    values: dict[str, object] = {
        "pledges": {},
        "sales": {},
        "unwinds": {},
        "substitute_in": {},
        "substitute_out": {},
        "cash_delivered": {},
        "borrow": 0.0,
        "draw": 0.0,
        "unmet": {},
        "unmet_cover": {},
    }
    values.update(fields)
    return DayZeroDecision(**values)  # type: ignore[arg-type]


def _rounded(**fields: object) -> RoundedDecision:
    values: dict[str, object] = {
        "pledges": MappingProxyType({}),
        "sales": MappingProxyType({}),
        "unwinds": MappingProxyType({}),
        "substitute_in": MappingProxyType({}),
        "substitute_out": MappingProxyType({}),
        "cash_delivered": MappingProxyType({}),
        "borrow": 0.0,
        "draw": 0.0,
    }
    values.update(fields)
    return RoundedDecision(**values)  # type: ignore[arg-type]


def _free(inputs: pt.PlanningInputs) -> dict[str, float]:
    return dict(zip(inputs.securities, inputs.free_quantity, strict=True))


# Rounding -------------------------------------------------------------------------------


def test_rounding_directions_on_the_grid() -> None:
    """Sales, unwinds, substitutions out, borrowing and draws down; substitutions in,
    pledges and cash delivered up; values at or below the noise floor are not acted on.
    Notes are rounded on a grid of 1e-6 units; the equity unit, worth 100, on a grid of
    1e-8 units, worth 1e-6."""
    inputs = reference_inputs()
    decision = _decision(
        pledges={(STANDBY_POOL, "T2"): 0.1000004, (CUSTODIAN_A, "T2"): 5e-10},
        sales={"T5": 1.2345675, EQUITY: 0.030000905},
        unwinds={"T10": 2.0000009},
        substitute_in={"T2": 3.0000001},
        substitute_out={"T5": 2.9999999},
        cash_delivered={REPO_POOL: 0.30000001},
        borrow=2.9999995,
        draw=1.0000000004,
    )
    rounded = round_decision(inputs, decision, _free(inputs))
    assert rounded.sales == {"T5": 1.234567, EQUITY: 0.0300009}
    assert rounded.unwinds == {"T10": pytest.approx(2.0, abs=1e-15)}
    assert rounded.substitute_out == {"T5": pytest.approx(2.999999, abs=1e-15)}
    assert rounded.substitute_in == {"T2": pytest.approx(3.000001, abs=1e-15)}
    assert dict(rounded.pledges) == {(STANDBY_POOL, "T2"): pytest.approx(0.100001, abs=1e-15)}
    assert rounded.cash_delivered == {REPO_POOL: pytest.approx(0.300001, abs=1e-15)}
    assert rounded.borrow == pytest.approx(2.999999, abs=1e-15)
    assert rounded.draw == pytest.approx(1.0, abs=1e-15)


def test_pledges_round_up_within_the_inventory_left_by_sales() -> None:
    """Free T2 1.0000005: a sale of 0.5000004 rounds down to 0.5 and leaves 0.5000005; a
    pledge of 0.4999999 to the standby pool rounds up to 0.5; the pledge of 1e-7 to the
    custodian that follows rounds up to 1e-6 but only 5e-7 is left, so 5e-7 is pledged."""
    inputs = with_free(reference_inputs(), "T2", 1.0000005)
    decision = _decision(
        sales={"T2": 0.5000004},
        pledges={(STANDBY_POOL, "T2"): 0.4999999, (CUSTODIAN_A, "T2"): 1e-7},
    )
    rounded = round_decision(inputs, decision, _free(inputs))
    assert rounded.sales["T2"] == pytest.approx(0.5, abs=1e-15)
    assert rounded.pledges[(STANDBY_POOL, "T2")] == pytest.approx(0.5, abs=1e-15)
    assert rounded.pledges[(CUSTODIAN_A, "T2")] == pytest.approx(5e-7, abs=1e-15)
    total = rounded.sales["T2"] + sum(q for (_, line), q in rounded.pledges.items() if line == "T2")
    assert total <= 1.0000005 + 1e-15


def test_a_delivery_never_falls_below_its_unrounded_quantity() -> None:
    """Free T2 3.0000005 delivered in full: 2.0000003 to the repo pool and 1.0000002 to the
    standby pool. Rounding both up would need 3.000001; the repo pledge is rounded up only
    as far as leaves the standby pledge its unrounded 1.0000002, so the repo pool receives
    2.0000003 and the standby pool 1.0000002 (rounding the first up to 2.000001 would leave
    the second short)."""
    inputs = with_free(reference_inputs(), "T2", 3.0000005)
    decision = _decision(pledges={(REPO_POOL, "T2"): 2.0000003, (STANDBY_POOL, "T2"): 1.0000002})
    rounded = round_decision(inputs, decision, _free(inputs))
    assert rounded.pledges[(REPO_POOL, "T2")] == pytest.approx(2.0000003, abs=1e-15)
    assert rounded.pledges[(STANDBY_POOL, "T2")] == pytest.approx(1.0000002, abs=1e-15)
    roomy = with_free(reference_inputs(), "T2", 3.000002)
    both = round_decision(roomy, decision, _free(roomy))
    assert both.pledges[(REPO_POOL, "T2")] == pytest.approx(2.000001, abs=1e-15)
    assert both.pledges[(STANDBY_POOL, "T2")] == pytest.approx(1.000001, abs=1e-15)


def test_unwinds_and_substitutions_out_stay_within_the_pool() -> None:
    inputs = reference_inputs()
    decision = _decision(unwinds={"T10": 15.0}, substitute_out={"T10": 9.0})
    rounded = round_decision(inputs, decision, _free(inputs))
    assert rounded.unwinds["T10"] == 15.0
    assert rounded.substitute_out["T10"] == pytest.approx(5.0, abs=1e-12)


def test_noise_floor_is_inside_the_solver_tolerance() -> None:
    assert ACTION_FLOOR < pt.CHECK_TOLERANCE * 1e-2
    inputs = reference_inputs()
    rounded = round_decision(
        inputs, _decision(pledges={(REPO_POOL, "T2"): ACTION_FLOOR}), _free(inputs)
    )
    assert not rounded.pledges


# Actions --------------------------------------------------------------------------------


def test_actions_in_event_order() -> None:
    """Pledges by location (repo pool, standby pool, custodians), the substitution and
    borrowing after the repo pledge, the draw after the standby pledge, then unwinds and
    sales."""
    inputs = reference_inputs()
    rounded = _rounded(
        pledges={(REPO_POOL, "T2"): 2.0, (STANDBY_POOL, "T5"): 1.0, (CUSTODIAN_A, "T2"): 0.5},
        sales={"T5": 3.0},
        unwinds={"T10": 1.0},
        substitute_in={"T2": 1.0},
        substitute_out={"T5": 1.0},
        borrow=1.5,
        draw=0.8,
    )
    actions = day_zero_actions(inputs, rounded, {})
    assert [type(a) for a in actions] == [
        PledgeRepo,
        Substitute,
        Borrow,
        PledgeStandby,
        DrawStandby,
        PledgeIndependentAmount,
        Unwind,
        Sell,
    ]
    borrow = actions[2]
    assert isinstance(borrow, Borrow) and borrow.collateral == () and borrow.amount == 1.5
    substitution = actions[1]
    assert isinstance(substitution, Substitute)
    assert substitution.deliver == (SecurityQuantity("T2", 1.0),)
    assert substitution.release == (SecurityQuantity("T5", 1.0),)


def test_a_substitution_without_release_is_a_pledge() -> None:
    inputs = reference_inputs()
    rounded = _rounded(pledges={(REPO_POOL, "T2"): 2.0}, substitute_in={"T5": 1.0})
    actions = day_zero_actions(inputs, rounded, {})
    assert actions == (PledgeRepo((SecurityQuantity("T2", 2.0), SecurityQuantity("T5", 1.0))),)


def test_called_deficit_with_borrowing_splits_the_election() -> None:
    """A repo deficit of 0.40 called; the program delivers 0.10 in cash and pledges 5 T2
    with new borrowing of 4. The election is the securities part, 0.30 at 95%:
    ``ceil(0.30 / 0.95)`` on the grid = 0.315790 of T2; the other 4.684210 T2 is the
    borrowing's collateral. With no borrowing the whole pledge is the election."""
    inputs = with_called_deficit(reference_inputs(), REPO_POOL, 0.40)
    rounded = _rounded(
        pledges={(REPO_POOL, "T2"): 5.0},
        cash_delivered={REPO_POOL: 0.10},
        borrow=4.0,
    )
    actions = day_zero_actions(inputs, rounded, {REPO_POOL: 0.40})
    assert len(actions) == 2
    election, borrow = actions
    assert isinstance(election, PledgeRepo) and isinstance(borrow, Borrow)
    elected = election.securities[0].quantity
    assert elected == pytest.approx(0.315790, abs=1e-12)
    assert elected * 0.95 >= 0.30 and (elected - 1e-6) * 0.95 < 0.30
    assert borrow.collateral[0].quantity == pytest.approx(5.0 - 0.315790, abs=1e-12)
    alone = day_zero_actions(inputs, _rounded(pledges={(REPO_POOL, "T2"): 5.0}), {})
    assert alone == (PledgeRepo((SecurityQuantity("T2", 5.0),)),)


def test_called_deficit_met_in_cash_leaves_the_pledge_to_the_borrowing() -> None:
    inputs = with_called_deficit(reference_inputs(), REPO_POOL, 0.40)
    rounded = _rounded(
        pledges={(REPO_POOL, "T2"): 2.0}, cash_delivered={REPO_POOL: 0.400011}, borrow=1.5
    )
    actions = day_zero_actions(inputs, rounded, {REPO_POOL: 0.40})
    assert len(actions) == 1
    borrow = actions[0]
    assert isinstance(borrow, Borrow) and borrow.collateral == (SecurityQuantity("T2", 2.0),)


# Variants ---------------------------------------------------------------------------------


def _solution(stages: dict[str, float]) -> PlanSolution:
    return PlanSolution(SolveStatus.OPTIMAL, {}, stages, {})


def test_lexicographic_comparison_beyond_the_hold_tolerance() -> None:
    senses = {
        "unmet_0": ObjectiveSense.MINIMISE,
        "liquidity_buffer": ObjectiveSense.MAXIMISE,
        "cost": ObjectiveSense.MINIMISE,
    }
    base = _solution({"unmet_0": 0.0, "liquidity_buffer": 50.0, "cost": 0.01})
    within = _solution({"unmet_0": 5e-7, "liquidity_buffer": 50.000004, "cost": 0.0})
    assert better_solution(within, base, senses)
    assert not better_solution(base, within, senses)
    larger = _solution({"unmet_0": 0.0, "liquidity_buffer": 50.00001, "cost": 1.0})
    assert better_solution(larger, base, senses)
    worse = _solution({"unmet_0": 2e-6, "liquidity_buffer": 99.0, "cost": 0.0})
    assert not better_solution(worse, base, senses)
    assert not better_solution(base, base, senses)


def test_cure_variants() -> None:
    """A deficit of 0.05 below the call threshold at both draw locations: free Treasuries
    can cure either and both; with only 0.06 of free T2 and no other free Treasury each
    pool alone can be cured but not both."""
    inputs = with_called_deficit(reference_inputs(), REPO_POOL, 0.05, called=False)
    inputs = with_called_deficit(inputs, STANDBY_POOL, 0.05, called=False)
    assert cure_variants(inputs) == ((), (REPO_POOL,), (STANDBY_POOL,), (REPO_POOL, STANDBY_POOL))
    scarce = with_free(with_free(inputs, "T5", 0.0), "T2", 0.06)
    assert cure_variants(scarce) == ((), (REPO_POOL,), (STANDBY_POOL,))
    assert cure_variants(reference_inputs()) == ((),)


# Unwind acceptance --------------------------------------------------------------------------


def _unwind_inputs() -> pt.PlanningInputs:
    """Two planning days; a term tranche of 12 matures tomorrow; no free securities, no
    new funding; free cash 10; the repo pool 45 at 5% against 40 (28 tomorrow)."""
    two = truncated(reference_inputs(), 2)
    inputs = replaced(
        with_requirement(two, REPO_POOL, 28.0, from_day=1),
        obligations=(pt.KnownObligation(TERM, 1, 12.0, LENDER),),
        availability=(1.0, 0.0),
        incremental_capacity_today=0.0,
        standby_available=0.0,
    )
    for line in (*TREASURIES, EQUITY):
        inputs = with_free(inputs, line, 0.0)
    return inputs


def test_unwind_test_surplus_hand_cases() -> None:
    """With no action the pool covers tomorrow's test by 45 x 0.95 - 40 = 2.75; with the
    day-1 haircut at 12% it is short by 0.40 and today's unwinds are not made; interest
    accruing of 0.30 at an 11% haircut leaves 0.05 - 0.30 short; a called deficit of 0.40
    is counted as delivered with the cushion."""
    inputs = _unwind_inputs()
    assert inputs.unwind_test_surplus() == pytest.approx(2.75, abs=1e-12)
    assert inputs.unwind_acceptance_imposed()
    short = inputs
    for line in ("T5", "T10"):
        short = with_haircut(short, line, REPO_POOL, 0.12, from_day=1)
    assert short.unwind_test_surplus() == pytest.approx(-0.40, abs=1e-12)
    assert not short.unwind_acceptance_imposed()
    program = build_program(short)
    for line in TREASURIES:
        assert program.variable(pt.unwind_name(line, 0)).upper == 0.0
    assert pt.unwind_acceptance_row("proceeds") not in program.constraint_names
    accruing = inputs
    for line in ("T5", "T10"):
        accruing = with_haircut(accruing, line, REPO_POOL, 0.11, from_day=1)
    accruing = replaced(accruing, unwind_accrual=0.30)
    assert accruing.unwind_test_surplus() == pytest.approx(0.05 - 0.30, abs=1e-12)
    called = with_called_deficit(truncated(reference_inputs(), 2), REPO_POOL, 0.40)
    assert called.unwind_test_surplus() == pytest.approx(CUSHION, abs=1e-12)
    assert truncated(reference_inputs(), 1).unwind_test_surplus() is None


def test_unwind_credit_bounds_the_collateral_removed() -> None:
    """With the credit of the proceeds limited to 5, the pool after the unwind must cover
    40 - 5 with the cushion at tomorrow's haircut: ``q <= (42.75 - 35 - 1e-5) / 0.95``.
    The plan unwinds up to that bound (pool units do not count in the buffer, cash does),
    then the cost stage gives back the buffer tolerance of 1e-6 in proceeds, and pays the
    rest of the 12 in cash. Without the credit bound it unwinds against the whole 12."""
    inputs = replaced(_unwind_inputs(), unwind_credit=5.0)
    program = build_program(inputs)
    assert pt.unwind_acceptance_row("credit") in program.constraint_names
    solution = solve_plan(program)
    assert solution.status is SolveStatus.OPTIMAL
    bound = (42.75 - 35.0 - CUSHION) / 0.95
    unwind = solution.values[pt.unwind_name("T5", 0)] + solution.values[pt.unwind_name("T10", 0)]
    assert unwind == pytest.approx(bound - 1e-6 / 0.99985, abs=1e-6)
    assert unwind <= bound + 1e-9
    free = solve_plan(build_program(_unwind_inputs()))
    total = free.values[pt.unwind_name("T5", 0)] + free.values[pt.unwind_name("T10", 0)]
    assert total == pytest.approx((12.0 - 1e-6) / 0.99985, abs=1e-6)


# Settings and registration ----------------------------------------------------------------


def test_settings_validate_the_declared_choices() -> None:
    assert RollingHorizonSettings().planning_days == pt.PLANNING_DAYS == 5
    assert pt.PLANNING_DAY_SENSITIVITIES == (3, 10)
    for days in (3, 10):
        assert RollingHorizonSettings(planning_days=days).planning().planning_days == days
    for days in (0, 11):
        with pytest.raises(PlanningInputError):
            RollingHorizonSettings(planning_days=days)
    with pytest.raises(PlanningInputError):
        RollingHorizonSettings(margin_quantile=1.0)
    with pytest.raises(ValueError):
        RollingHorizonSettings(uncommitted_forecast="sometimes")  # type: ignore[arg-type]


def test_registered_beside_the_rule_policies() -> None:
    assert (*STANDARD_POLICIES, ROLLING_HORIZON) == POLICY_NAMES
    assert STANDARD_POLICIES == ("no_sales", "waterfall", "buffer", "borrowed_buffer")
    config, parameters = reference_config(), reference_parameters()
    policy = standard_policy(
        ROLLING_HORIZON,
        config,
        parameters=parameters,
        uncommitted_forecast="no_rollover",
        planning=RollingHorizonSettings(planning_days=3, margin_quantile=0.99),
    )
    assert isinstance(policy, RollingHorizonPolicy)
    assert policy.settings.planning_days == 3
    assert policy.settings.margin_quantile == 0.99
    assert policy.settings.uncommitted_forecast.value == "no_rollover"
    with pytest.raises(ActionError):
        standard_policy(ROLLING_HORIZON, config)
    with pytest.raises(PlanningInputError):
        standard_policy(
            ROLLING_HORIZON,
            config,
            parameters=parameters,
            planning=RollingHorizonSettings(covariance_regime="nowhere"),
        )
    own = standard_policy(
        ROLLING_HORIZON,
        config,
        parameters=parameters,
        planning=RollingHorizonSettings(covariance_regime="equity_stressed"),
    )
    assert isinstance(own, RollingHorizonPolicy)
    stressed = parameters.regimes.by_name()["equity_stressed"].omega
    assert (own.margin_model.covariance == stressed).all()


# The policy on the engine's observations ----------------------------------------------------


def _policy(setting: str, **kwargs: object) -> RollingHorizonPolicy:
    config = plain_config() if setting == "plain" else reference_config()
    parameters = plain_parameters() if setting == "plain" else reference_parameters()
    settings = RollingHorizonSettings(**kwargs)  # type: ignore[arg-type]
    return RollingHorizonPolicy.from_parameters(config, parameters, settings)


def test_complete_withdrawal_plain_hand_case() -> None:
    """Rollover 0 on day 5 with no uncommitted availability: 16.00 due against 10.00 of
    cash and the 5.00 standby; the plan draws the whole facility less the day-0 cushion and
    rounding (4.999988) and the overnight payment fails with ``16 - 10 - 4.999988 =
    1.000012`` unmet, the contractual 1.00 plus the cushion. The plan records the shortfall
    it cannot meet."""
    opened = open_plain_funding()
    policy = _policy("plain")
    record = run_standard(opened, flat(opened), conditions("complete_withdrawal"), policy)
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    failure = record.failure
    assert failure is not None and failure.day == 5
    assert failure.kind is ObligationKind.OVERNIGHT_REPO
    assert failure.unmet_amount == pytest.approx(1.000012, abs=1e-9)
    day5 = policy.decisions[-1]
    assert day5.day == 5 and day5.rounded.draw == pytest.approx(4.999988, abs=1e-12)
    shortfall = day5.planned_shortfall[ObligationKind.OVERNIGHT_REPO.value]
    assert shortfall == pytest.approx(1.000012, abs=2e-6)


@pytest.mark.parametrize("days", [3, 5, 10])
def test_plan_lengths_on_the_reference_severe_path(days: int) -> None:
    """Every plan length runs the severe flat path: every solve optimal and checked, every
    action accepted by the common validator and the contract handlers, no clip, and the
    plan truncated at the horizon."""
    opened = open_reference_funding()
    policy = _policy("reference", planning_days=days)
    record = run_standard(opened, flat(opened), conditions("severe", reference_config()), policy)
    assert record.status is PathStatus.VALID
    assert record.reconciliation_violations == 0
    assert all(action.accepted for action in record.actions)
    for decision in policy.decisions:
        assert decision.inputs.n == min(days, 30 - decision.day + 1)
        assert all(v.solution.status is SolveStatus.OPTIMAL for v in decision.variants)
        assert all(v.solution.max_residual <= pt.CHECK_TOLERANCE for v in decision.variants)
        assert not decision.validation.rejected and not decision.validation.clips


def test_plan_is_a_pure_function_of_the_observation() -> None:
    opened = open_reference_funding()
    recorder: dict[int, Observation] = {}

    class Recording(RollingHorizonPolicy):
        def decide(self, observation: Observation) -> tuple[Action, ...]:
            recorder[observation.day] = observation
            return super().decide(observation)

    config = reference_config()
    policy = Recording.from_parameters(config, reference_parameters())
    run_standard(opened, flat(opened), conditions("severe", config), policy)
    fresh = _policy("reference")
    for day in (1, 5, 9):
        observation = recorder[day]
        first = fresh.plan(observation)
        second = fresh.plan(observation)
        logged = policy.decisions[day - 1]
        assert first.actions == second.actions == logged.actions
        assert first.rounded == logged.rounded
        assert first.solution.values == logged.solution.values
    assert fresh.decisions == ()


@pytest.mark.parametrize(
    "options",
    [SolverOptions(iteration_limit=0), SolverOptions(time_limit=0.0)],
    ids=["iteration_limit", "time_limit"],
)
def test_a_solver_failure_is_a_computational_status(options: SolverOptions) -> None:
    """A solve stopped by its limit is not accepted: the decision raises ``SolverError``
    and the path ends with ``optimiser_error``, never a liquidity failure."""
    opened = open_plain_funding()
    policy = _policy("plain", solver=options)
    record = run_standard(opened, flat(opened), conditions("normal"), policy)
    assert record.status is PathStatus.OPTIMISER_ERROR
    assert record.failure is None
    assert record.error is not None and "not accepted" in record.error.message
    with pytest.raises(SolverError):
        _policy("plain", solver=options).plan(_first_observation())


def _first_observation() -> Observation:
    opened = open_plain_funding()
    seen: list[Observation] = []

    class Stop(RollingHorizonPolicy):
        def decide(self, observation: Observation) -> tuple[Action, ...]:
            seen.append(observation)
            return ()

    policy = Stop.from_parameters(plain_config(), plain_parameters())
    run_standard(opened, flat(opened), conditions("normal"), policy)
    return seen[0]


def test_planning_input_error_is_a_computational_status() -> None:
    """Inputs the program cannot value (here a sale settlement lag of two days) raise a
    ``PlanningInputError`` at the first decision: status ``optimiser_error``."""
    config = config_with(plain_config(), {"sales.settlement_lag_days": 2})
    opened = open_plain_funding(config)
    policy = RollingHorizonPolicy.from_parameters(config, plain_parameters())
    record = run_standard(opened, flat(opened), conditions("normal", config), policy)
    assert record.status is PathStatus.OPTIMISER_ERROR
    assert record.failure is None


def test_round_to_grid_matches_the_family_directions() -> None:
    assert pt.FAMILY_ROUNDING[pt.VariableFamily.PLEDGE] is RoundingDirection.UP
    assert pt.FAMILY_ROUNDING[pt.VariableFamily.DRAW] is RoundingDirection.DOWN
    zero = DayZeroDecision.from_values(
        reference_inputs(),
        {name: -0.0 for name in pt.variable_names(reference_inputs())},
    )
    assert math.copysign(1.0, zero.borrow) == 1.0 and math.copysign(1.0, zero.draw) == 1.0


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("defect"),
        AttributeError("defect"),
        AssertionError("defect"),
        NotImplementedError("defect"),
        ValueError("defect"),
        KeyError("defect"),
        ZeroDivisionError("defect"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_an_undeclared_exception_while_planning_is_a_computational_error(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Any exception the planning code does not declare is a failure to compute: it is
    raised as a ``PlanComputationError``, a ``ComputationalError`` (status
    ``computational_error``), never escapes the policy untyped and is never reported as an
    optimiser outcome."""
    observation = _first_observation()

    def failing(*args: object, **kwargs: object) -> pt.PlanningInputs:
        raise error

    monkeypatch.setattr(optimised_module, "planning_inputs", failing)
    with pytest.raises(PlanComputationError) as raised:
        _policy("plain").plan(observation)
    assert isinstance(raised.value, ComputationalError)
    assert not isinstance(raised.value, OptimiserError)
    assert type(error).__name__ in str(raised.value)
    assert raised.value.__cause__ is error


def test_a_declared_planning_error_stays_an_optimiser_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observation = _first_observation()

    def failing(*args: object, **kwargs: object) -> pt.PlanningInputs:
        raise pt.PlanningInputError("inputs cannot be valued")

    monkeypatch.setattr(optimised_module, "planning_inputs", failing)
    with pytest.raises(pt.PlanningInputError):
        _policy("plain").plan(observation)


def test_the_decision_record_keeps_the_solve_diagnostics() -> None:
    """Every variant of a decision keeps its stage statuses, iterations, reconciliation
    gaps and the largest residual of every stage's point, in the decision record."""
    decision = _policy("plain").plan(_first_observation())
    record = decision.as_record()
    variants = record["variants"]
    assert isinstance(variants, list) and variants
    for variant, kept in zip(variants, decision.variants, strict=True):
        assert isinstance(variant, dict)
        solve = variant["solve"]
        assert isinstance(solve, dict)
        stages = list(kept.solution.stage_values)
        gaps = solve["reconciliation_gaps"]
        assert isinstance(gaps, dict) and list(gaps) == stages
        assert all(isinstance(g, float) and g <= pt.CHECK_TOLERANCE for g in gaps.values())
        residuals = solve["stage_residuals"]
        assert isinstance(residuals, dict) and list(residuals) == stages
        solves = solve["stages"]
        assert isinstance(solves, list)
        entries = [entry for entry in solves if isinstance(entry, dict)]
        assert [entry["stage"] for entry in entries] == stages
        for entry in entries:
            iterations = entry["iterations"]
            assert entry["status"] == "optimal"
            assert isinstance(iterations, int) and iterations >= 0
        assert solve["max_residual"] == kept.solution.max_residual
        assert solve["first_attempt"] is None


def test_releases_are_rounded_down_on_the_grid() -> None:
    """Notes on 1e-6 units, the equity unit on its grid of 1e-8 units and cash on 1e-6
    USD millions, all down; items rounding to zero are left out; a release with nothing
    left is not proposed."""
    grid = {"T2": pt.GRID_STEPS, "T5": pt.GRID_STEPS, EQUITY: pt.quantity_grid_steps(100.0)}
    proposed = ReleaseRepo(
        (SecurityQuantity("T5", 2.024327751767084), SecurityQuantity("T2", 4e-7)), 0.30000079
    )
    rounded = rounded_release(proposed, grid)
    assert isinstance(rounded, ReleaseRepo)
    assert rounded.securities == (SecurityQuantity("T5", 2.024327),)
    assert rounded.cash == 0.3
    custodian_release = ReleaseIndependentAmount(
        "dealer_a", (SecurityQuantity("T2", 0.003061383262853464),)
    )
    rounded_ia = rounded_release(custodian_release, grid)
    assert isinstance(rounded_ia, ReleaseIndependentAmount) and rounded_ia.dealer == "dealer_a"
    assert rounded_ia.securities == (SecurityQuantity("T2", 0.003061),)
    standby = ReleaseStandby((SecurityQuantity(EQUITY, 0.0123456789),))
    rounded_standby = rounded_release(standby, grid)
    assert isinstance(rounded_standby, ReleaseStandby)
    assert rounded_standby.securities == (SecurityQuantity(EQUITY, 0.01234567),)
    assert rounded_release(ReleaseRepo((SecurityQuantity("T2", 9e-7),), 5e-7), grid) is None
