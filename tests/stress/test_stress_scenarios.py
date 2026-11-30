"""Deterministic market shocks, the scenario library, flat-market outcomes and the cell
resolver.

Shock paths are checked against hand formulae: the total node move is ``L f``; the ramp
puts ``(t - onset + 1) / r`` of the move in place at the close of day ``t`` and then holds
it; the index is ``S_0 exp(sum of carry + e x fraction)``. Flat-market outcomes of the
reference fund at the named lattice points are checked against the hand cases already
established for the engine (reference setting, overnight rate ``r``):

* complete withdrawal of overnight funding: 16.00 plus the day-5 interest due against 10.00
  of cash less the interest of days 1-4 and the standby limit: failure on day 5 with
  ``1 + 16 (r + 0.10%) 8 / 360`` unmet (about 1.0135) with standby 5 and ``6 + ...``
  (about 6.0135) with standby 0, for the policies that hold their free cash;
* normal and tightened funding: no failure under any rule policy;
* severe funding: failure at the first term maturity (day 10, about 8.3 unmet) if the fund
  never sells; no failure under the selling policies.
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import math

import numpy as np
import pytest
from stress_testing import ROOT, reference_config, reference_parameters, summaries_identical

from marginbound.calibration.parameters import NODE_COMPONENTS
from marginbound.institution.opening import open_institution
from marginbound.institution.positions import EventPosition, Moment
from marginbound.market.daycount import CALENDAR_YEAR_DAYS
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.state import continuous_overnight_rate, flat_path
from marginbound.policies.optimised import RollingHorizonPolicy
from marginbound.policies.rules import UncommittedForecast
from marginbound.reporting.estimate import EstimateError, FlatPathOutcome, flat_path_label
from marginbound.simulation.records import PathStatus
from marginbound.stress.cells import (
    CONFIGURATION_FAMILY,
    DETERMINISTIC_PATH_ID,
    POLICY_NAMES,
    REFERENCE_CONFIGURATION,
    Cell,
    FundingRegimeRef,
    LatticePoint,
    MarketShock,
    Sensitivity,
    SensitivityName,
)
from marginbound.stress.scenarios import (
    SEVERITY_LEVELS,
    SHOCK_DIRECTIONS,
    ScenarioError,
    StudyResolver,
    factor_loadings,
    first_market_inflow,
    historical_moves,
    library_shocks,
    moves_at_severity,
    node_moves,
    policy_settings,
    ramp_fractions,
    run_deterministic,
    scenario_design,
    scenario_library,
    scenario_path,
    shock_innovations,
    shock_severity,
)
from marginbound.stress.summary import NUMERICAL_UNMET_AMOUNT, STATUS_CODES, summary_array

TOLERANCE = 1e-9
RULE_POLICIES = ("no_sales", "waterfall", "buffer", "borrowed_buffer")
FIVE_YEAR = NODE_COMPONENTS.index("d_y5")


@cache
def resolver() -> StudyResolver:
    return StudyResolver.from_root(ROOT, CONFIGURATION_FAMILY)


def _flat(point: str, policy: str, standby: float = 5.0) -> Cell:
    return Cell(
        REFERENCE_CONFIGURATION,
        LatticePoint.named(resolver().lattice, point),
        standby,
        policy,
        shock=MarketShock.flat(),
    )


# Shock paths ------------------------------------------------------------------------------


@pytest.mark.parametrize("ramp", [1, 5])
def test_shock_path_against_hand_formulae(ramp: int) -> None:
    """Node moves ``L f`` ramped linearly from day 5 over ``ramp`` days, then held; the
    index carries the overnight rate every day and the equity move along the ramp."""
    config, parameters = reference_config(), reference_parameters()
    moves = (-2.0, 0.7, -0.3, 0.08)
    shock = MarketShock(moves, ramp)
    path = scenario_path(config, parameters, shock)
    loadings = np.array(parameters.factors.loadings)
    total_nodes = loadings @ np.array(moves[:3])
    initial = path[0]
    assert len(path) == config.time.horizon_days + config.time.closeout_extension_days + 1
    log_index = math.log(initial.equity_index)
    for day in range(1, len(path)):
        fraction = min(max(day - 5 + 1, 0), ramp) / ramp
        gap = (path[day].date - path[day - 1].date).days
        log_index += (
            continuous_overnight_rate(initial.base_overnight_rate) * gap / CALENDAR_YEAR_DAYS
        )
        expected_index = math.exp(log_index + moves[3] * fraction)
        assert path[day].day == day
        assert path[day].equity_index == pytest.approx(expected_index, rel=1e-13)
        for node, base in enumerate(initial.node_rates):
            expected = base + total_nodes[node] * fraction
            assert path[day].node_rates[node] == pytest.approx(expected, abs=1e-15)
    held = path[5 + ramp - 1]
    assert np.allclose(np.array(path[-1].node_rates) - np.array(held.node_rates), 0.0, atol=1e-15)


def test_ramp_fractions_and_innovations() -> None:
    parameters = reference_parameters()
    shock = MarketShock((1.0, 0.0, 0.0, -0.05), 5)
    assert ramp_fractions(shock, 12).tolist() == [0, 0, 0, 0, 0, 0.2, 0.4, 0.6, 0.8, 1, 1, 1, 1]
    x = shock_innovations(parameters, shock, 12)
    assert x.shape == (12, 9)
    assert np.all(x[:4] == 0.0) and np.all(x[9:] == 0.0)
    assert np.allclose(x[4:9, 8], -0.01, rtol=0, atol=1e-17)
    assert np.allclose(x[4:9, :8].sum(axis=0), factor_loadings(parameters)[:, 0], atol=1e-17)
    with pytest.raises(ScenarioError):
        ramp_fractions(shock, 8)


def test_node_moves_follow_the_loadings() -> None:
    parameters = reference_parameters()
    loadings = factor_loadings(parameters)
    for f in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.5, -2.0, 3.0)):
        assert np.allclose(node_moves(parameters, (*f, 0.0)), loadings @ np.array(f), atol=0)


def test_flat_shock_is_the_flat_market() -> None:
    """The zero shock is the carry-only path of the engine's flat market."""
    config, parameters = reference_config(), reference_parameters()
    opened = open_institution(config, parameters)
    expected = flat_path(opened.state.market_state, opened.state.grid)
    path = scenario_path(config, parameters, MarketShock.flat())
    assert len(path) == len(expected)
    for ours, theirs in zip(path, expected, strict=True):
        assert (ours.date, ours.day, ours.node_rates) == (
            theirs.date,
            theirs.day,
            theirs.node_rates,
        )
        assert ours.equity_index == pytest.approx(theirs.equity_index, rel=1e-14)


def test_equity_premium_sensitivity_adds_its_drift() -> None:
    config, parameters = reference_config(), reference_parameters()
    base = scenario_path(config, parameters, MarketShock.flat())
    premium = scenario_path(config, parameters, MarketShock.flat(), equity_premium=0.05)
    for a, b in zip(base[1:], premium[1:], strict=True):
        days = (a.date - base[0].date).days
        assert math.log(b.equity_index / a.equity_index) == pytest.approx(
            0.05 * days / CALENDAR_YEAR_DAYS, rel=1e-12
        )


# Severity and library ---------------------------------------------------------------------


@pytest.mark.parametrize("direction", SHOCK_DIRECTIONS)
@pytest.mark.parametrize("ramp", [1, 5])
def test_moves_at_severity(direction: str, ramp: int) -> None:
    parameters = reference_parameters()
    covariance = np.array(parameters.factors.covariance)
    moves = np.array(moves_at_severity(parameters, direction, 4.0, ramp))
    by_hand = math.sqrt(moves @ np.linalg.inv(ramp * covariance) @ moves)
    assert by_hand == pytest.approx(4.0, rel=1e-12)
    assert shock_severity(parameters, MarketShock(tuple(moves), ramp)) == pytest.approx(
        4.0, rel=1e-12
    )
    five_year = node_moves(parameters, tuple(moves))[FIVE_YEAR]
    if "rate_fall" in direction:
        assert five_year < 0.0
    if "equity_rise" in direction:
        assert moves[3] > 0.0


def test_severity_scales_with_the_ramp() -> None:
    parameters = reference_parameters()
    moves = (1.0, -0.5, 0.2, 0.03)
    one = shock_severity(parameters, moves, 1)
    assert shock_severity(parameters, moves, 5) == pytest.approx(one / math.sqrt(5), rel=1e-12)


def test_historical_moves_reach_the_window_extremes() -> None:
    parameters = reference_parameters()
    for window, regime in parameters.regimes.by_name().items():
        if window == "calm":
            continue
        bounds = regime.window_range
        fall = historical_moves(parameters, "rate_fall", window)
        rise = historical_moves(parameters, "rate_rise", window)
        assert node_moves(parameters, fall)[FIVE_YEAR] == pytest.approx(bounds.node_smallest)
        assert node_moves(parameters, rise)[FIVE_YEAR] == pytest.approx(bounds.node_largest)
        assert historical_moves(parameters, "equity_rise", window)[3] == bounds.equity_largest
        assert historical_moves(parameters, "equity_fall", window)[3] == bounds.equity_smallest


def test_scenario_library_and_design() -> None:
    parameters = reference_parameters()
    library = scenario_library(parameters)
    assert len(library) == 3 * 5 + 2 * len(SEVERITY_LEVELS) * 5
    assert len({d.name for d in library}) == len(library)
    shocks = library_shocks(library)
    assert all(not shock.is_flat for shock in shocks)
    assert len(shocks) == len({s.key for s in shocks})
    for definition in library:
        assert definition.severity == pytest.approx(shock_severity(parameters, definition.shock))
    design = scenario_design(resolver().lattice, parameters)
    assert design.id == "scenarios"
    assert not design.stochastic_cells
    assert len(design.cells) == len(CONFIGURATION_FAMILY) * len(shocks) * 4 * 2 * len(POLICY_NAMES)
    assert scenario_library(parameters) == library


# Flat-market outcomes ---------------------------------------------------------------------


def _interest(days: int) -> float:
    rate = reference_parameters().as_of.overnight.r_on
    return 16.0 * (rate + 0.001) * days / 360


@pytest.mark.parametrize("standby", [5.0, 0.0])
@pytest.mark.parametrize("policy", ["no_sales", "waterfall"])
def test_complete_withdrawal_flat_path(policy: str, standby: float) -> None:
    cell = _flat("complete_withdrawal", policy, standby)
    run = run_deterministic(resolver(), cell)
    summary = run.summary
    expected = (6.0 - standby) + _interest(8)
    assert summary.path_id == DETERMINISTIC_PATH_ID
    assert summary.status == STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]
    assert summary.failure_day == 5
    assert summary.failure_position == EventPosition.SECURED_FUNDING_PAYMENTS
    assert summary.unmet_amount == pytest.approx(expected, abs=TOLERANCE)
    assert summary.failure_amount == pytest.approx(16.0 + _interest(1), abs=TOLERANCE)
    result = flat_path_label(cell, summary_array([summary]))
    assert result.label is FlatPathOutcome.FLAT_PATH_FAILURE
    assert result.stochastic is None and not result.flat.numerical
    assert (result.flat.obligation_class, result.flat.counterparty) == (
        "overnight_repo",
        "repo_lender",
    )


@pytest.mark.parametrize("point", ["normal", "tightened"])
@pytest.mark.parametrize("standby", [5.0, 0.0])
@pytest.mark.parametrize("policy", RULE_POLICIES)
def test_no_flat_failure_under_normal_and_tightened(
    point: str, policy: str, standby: float
) -> None:
    cell = _flat(point, policy, standby)
    run = run_deterministic(resolver(), cell)
    assert run.summary.status == STATUS_CODES[PathStatus.VALID]
    assert run.summary.reconciliation_violations == 0
    label = flat_path_label(cell, summary_array([run.summary])).label
    assert label is FlatPathOutcome.NO_FAILURE


@pytest.mark.parametrize("policy", RULE_POLICIES)
def test_severe_flat_path(policy: str) -> None:
    run = run_deterministic(resolver(), _flat("severe", policy))
    if policy == "no_sales":
        assert run.summary.status == STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]
        assert run.summary.failure_day == 10
        assert 8.2 < run.summary.unmet_amount < 8.4
    else:
        assert run.summary.status == STATUS_CODES[PathStatus.VALID]


def test_regime_and_named_point_give_identical_flat_paths() -> None:
    """The named point of the severe regime runs exactly as the regime."""
    point = _flat("severe", "no_sales")
    regime = point.but(funding=FundingRegimeRef("severe"))
    first = summary_array([run_deterministic(resolver(), point).summary])
    second = summary_array([run_deterministic(resolver(), regime).summary])
    assert summaries_identical(first, second)


def test_flat_path_labels() -> None:
    cell = _flat("complete_withdrawal", "no_sales")
    configuration = resolver().configuration(cell)
    summary = run_deterministic(resolver(), cell).summary
    inflow = first_market_inflow(configuration)
    assert inflow == Moment(2, EventPosition.SECURITIES_INFLOWS)
    early = summary._replace(failure_day=1)
    label = flat_path_label(cell, summary_array([early]), first_market_inflow=inflow)
    assert label.label is FlatPathOutcome.DETERMINISTIC_BOUNDARY and label.before_market_inflow
    late = summary._replace(failure_day=2, failure_position=int(EventPosition.CASH_DEADLINE))
    label = flat_path_label(cell, summary_array([late]), first_market_inflow=inflow)
    assert label.label is FlatPathOutcome.FLAT_PATH_FAILURE and not label.before_market_inflow
    small = summary._replace(unmet_amount=0.5 * NUMERICAL_UNMET_AMOUNT, numerical_unmet=1)
    small_label = flat_path_label(cell, summary_array([small]), first_market_inflow=inflow)
    assert small_label.flat.numerical
    assert small_label.label is FlatPathOutcome.FLAT_PATH_FAILURE
    with pytest.raises(EstimateError):
        flat_path_label(
            cell.but(shock=MarketShock((0.0, 0.0, 0.0, 0.01), 1)), summary_array([summary])
        )


# Resolver ---------------------------------------------------------------------------------


def test_resolver_sensitivities_of_the_parameter_file() -> None:
    base = resolver().base_parameters
    stochastic = Cell(
        REFERENCE_CONFIGURATION, FundingRegimeRef("normal"), 5.0, "waterfall", "full", "student_t"
    )
    assert resolver().parameters(stochastic) is base
    zero = resolver().parameters(
        stochastic.but(sensitivity=Sensitivity(SensitivityName.SWAP_SPREAD, "0.0"))
    )
    assert zero.swap_spread.long_spread == 0.0
    fixing = resolver().parameters(
        stochastic.but(sensitivity=Sensitivity(SensitivityName.OVERNIGHT_RATE, "t0_fixing"))
    )
    overnight = fixing.as_of.overnight
    assert overnight.r_on == base.as_of.overnight.sensitivity_fixing
    assert overnight.r_cc == pytest.approx(continuous_overnight_rate(overnight.r_on), abs=1e-15)
    sofr_spread_from_parameters(fixing)
    open_institution(resolver().base_configuration(REFERENCE_CONFIGURATION), fixing)
    model = resolver().market_model(
        stochastic.but(sensitivity=Sensitivity(SensitivityName.EQUITY_PREMIUM, "0.05")),
        resolver().base_configuration(REFERENCE_CONFIGURATION),
        base,
    )
    assert model.equity_premium == 0.05
    assert model.regime == "full" and model.law == "student_t"


def test_resolver_policy_choices() -> None:
    cell = Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef("tightened"),
        5.0,
        "rolling_horizon",
        "rate_stressed",
        "student_t",
    )
    forecast, settings = policy_settings(cell)
    assert forecast is UncommittedForecast.AS_TODAY
    assert (settings.margin_quantile, settings.covariance_regime) == (0.95, "full")
    _, quantile = policy_settings(
        cell.but(sensitivity=Sensitivity(SensitivityName.FORECAST_QUANTILE, "0.99"))
    )
    assert quantile.margin_quantile == 0.99
    _, own = policy_settings(
        cell.but(sensitivity=Sensitivity(SensitivityName.FORECAST_COVARIANCE, "scenario"))
    )
    assert own.covariance_regime == "rate_stressed"
    no_roll, _ = policy_settings(
        cell.but(sensitivity=Sensitivity(SensitivityName.FUNDING_FORECAST, "no_rollover"))
    )
    assert no_roll is UncommittedForecast.NO_ROLLOVER
    config = resolver().configuration(cell)
    policy = resolver().policy(cell, config, resolver().parameters(cell))
    assert isinstance(policy, RollingHorizonPolicy)
    assert resolver().policy(cell, config, resolver().parameters(cell)) is not policy


def test_resolver_refuses_the_wrong_kind_of_cell() -> None:
    stochastic = Cell(
        REFERENCE_CONFIGURATION, FundingRegimeRef("normal"), 5.0, "waterfall", "full", "gaussian"
    )
    deterministic = _flat("normal", "waterfall")
    config = resolver().configuration(stochastic)
    parameters = resolver().base_parameters
    with pytest.raises(ScenarioError):
        resolver().scenario_path(stochastic, config, parameters)
    with pytest.raises(ScenarioError):
        resolver().market_model(deterministic, config, parameters)
    with pytest.raises(ScenarioError):
        run_deterministic(resolver(), stochastic)
    assert resolver().market_model(stochastic, config, parameters).law == "gaussian"
