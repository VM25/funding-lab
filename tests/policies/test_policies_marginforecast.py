"""Tests of the variation-margin forecast of the rolling-horizon program.

Hand cases: the outflow of day ``h`` is ``max(z (sqrt h - sqrt(h - 1)) sigma, 0)`` with ``z``
the standard normal quantile; at the 50% quantile it is zero on every day. On the plain
flat path the netting sets' equity deltas are ``-N S / S0`` (dealer A -20, dealer B -10 per
unit log return), so under an equity-only covariance ``sigma = 30 sigma_e``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

import numpy as np
import pytest
from integration_testing import (
    Recorder,
    conditions,
    integrated,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
    reference_parameters,
)

from marginbound.instruments.context import OvernightFixings
from marginbound.policies.marginforecast import (
    MarginForecastModel,
    NettingSetSensitivity,
    check_covariance,
    cumulative_outflow_quantile,
    daily_outflow_std,
    margin_outflows,
)
from marginbound.policies.plantypes import (
    MARGIN_QUANTILE,
    MARGIN_QUANTILE_SENSITIVITIES,
    PlanningError,
    PlanningInputError,
)
from marginbound.simulation.errors import OptimiserError

Z95 = 1.6448536269514722
Z99 = 2.3263478740408408
TOLERANCE = 1e-12


def test_outflows_are_increments_of_the_cumulative_quantile() -> None:
    outflows = margin_outflows(2.0, 5, MARGIN_QUANTILE)
    expected = [0.0] + [Z95 * 2.0 * (math.sqrt(h) - math.sqrt(h - 1)) for h in range(1, 5)]
    assert outflows[0] == 0.0
    assert outflows == pytest.approx(expected, abs=TOLERANCE)
    assert outflows[1] == pytest.approx(3.289707253902944, abs=TOLERANCE)
    assert outflows[2] == pytest.approx(1.3626413608037504, abs=TOLERANCE)


def test_cumulative_quantile_sums_the_outflows() -> None:
    outflows = margin_outflows(0.7, 5, 0.99)
    for h in range(5):
        cumulative = cumulative_outflow_quantile(0.7, h, 0.99)
        assert math.fsum(outflows[: h + 1]) == pytest.approx(cumulative, abs=TOLERANCE)
    assert outflows[1] == pytest.approx(Z99 * 0.7, abs=TOLERANCE)


def test_median_and_lower_quantiles_give_no_outflow() -> None:
    assert MARGIN_QUANTILE_SENSITIVITIES == (0.50, 0.99)
    assert margin_outflows(3.0, 5, 0.50) == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert margin_outflows(3.0, 5, 0.20) == (0.0, 0.0, 0.0, 0.0, 0.0)


def test_one_day_plan_has_no_forecast() -> None:
    assert margin_outflows(5.0, 1) == (0.0,)


def test_daily_std_of_the_net_gradient() -> None:
    a = NettingSetSensitivity("a", (2.0, 0.0), -20.0)
    b = NettingSetSensitivity("b", (1.0, 1.0), -10.0)
    omega = np.array([[1e-6, 2e-7, 0.0], [2e-7, 4e-6, 0.0], [0.0, 0.0, 1e-4]])
    g = np.array([3.0, 1.0, -30.0])
    expected = math.sqrt(float(g @ omega @ g))
    assert daily_outflow_std((a, b), omega) == pytest.approx(expected, abs=TOLERANCE)
    assert daily_outflow_std((), omega) == 0.0


def test_covariance_is_checked() -> None:
    with pytest.raises(PlanningInputError):
        check_covariance(np.eye(3), 9)
    with pytest.raises(PlanningInputError):
        check_covariance(np.array([[1.0, 0.5], [0.0, 1.0]]), 2)
    with pytest.raises(PlanningInputError):
        check_covariance(np.array([[-1.0, 0.0], [0.0, 1.0]]), 2)
    with pytest.raises(PlanningInputError):
        check_covariance(np.array([[math.nan, 0.0], [0.0, 1.0]]), 2)


def test_quantile_and_days_are_checked() -> None:
    for quantile in (0.0, 1.0, 1.5, -0.1):
        with pytest.raises(PlanningInputError):
            margin_outflows(1.0, 3, quantile)
    with pytest.raises(PlanningInputError):
        margin_outflows(1.0, 0)
    with pytest.raises(PlanningInputError):
        cumulative_outflow_quantile(-1.0, 2, 0.95)


def test_errors_are_computational() -> None:
    assert issubclass(PlanningInputError, PlanningError)
    assert issubclass(PlanningError, OptimiserError)


def _plain_day(day: int) -> tuple[MarginForecastModel, Recorder]:
    opened = open_plain_funding()
    run = integrated(opened, conditions("normal", plain_config()))
    omega = np.zeros((9, 9))
    omega[8, 8] = 0.012**2
    return MarginForecastModel.from_state(opened.state, omega), run.recorder


def test_plain_equity_only_hand_case() -> None:
    model, recorder = _plain_day(2)
    prior = recorder.observations[2].prior_close
    sensitivities = model.sensitivities(prior, ("dealer_a", "dealer_b"))
    assert sensitivities[0].equity_delta == pytest.approx(-20.0, abs=TOLERANCE)
    assert sensitivities[1].equity_delta == pytest.approx(-10.0, abs=TOLERANCE)
    forecast = model.forecast(prior, ("dealer_a", "dealer_b"), 5)
    assert forecast.daily_std == pytest.approx(30.0 * 0.012, abs=TOLERANCE)
    assert forecast.outflows[1] == pytest.approx(Z95 * 0.36, abs=TOLERANCE)
    assert forecast.outflows[4] == pytest.approx(Z95 * 0.36 * (2.0 - math.sqrt(3.0)), abs=TOLERANCE)
    only_b = model.forecast(prior, ("dealer_b",), 5)
    assert only_b.daily_std == pytest.approx(10.0 * 0.012, abs=TOLERANCE)
    assert model.forecast(prior, (), 5).outflows == (0.0, 0.0, 0.0, 0.0, 0.0)


def test_reference_sensitivities_match_the_first_order_book() -> None:
    opened = open_reference_funding()
    run = integrated(opened, conditions("normal", reference_config()))
    model = MarginForecastModel.from_parameters(reference_config(), reference_parameters())
    same = MarginForecastModel.from_state(opened.state, reference_parameters().regimes.full.omega)
    prior = run.recorder.observations[2].prior_close
    sensitivities = model.sensitivities(prior, ("dealer_a", "dealer_b"))
    for item in sensitivities:
        # 5-year node: about 0.0136 per basis point per dealer (fund pays fixed on 30).
        assert 0.012 < item.node_deltas[5] * 1e-4 < 0.015
    assert sensitivities[0].equity_delta == pytest.approx(-20.0, rel=1e-2)
    assert model.forecast(prior, ("dealer_a", "dealer_b"), 5) == same.forecast(
        prior, ("dealer_a", "dealer_b"), 5
    )


def test_covariance_regime_is_a_declared_sensitivity() -> None:
    config, parameters = reference_config(), reference_parameters()
    opened = open_reference_funding()
    run = integrated(opened, conditions("normal", config))
    prior = run.recorder.observations[3].prior_close
    full = MarginForecastModel.from_parameters(config, parameters)
    stressed = MarginForecastModel.from_parameters(config, parameters, regime="equity_stressed")
    dealers = ("dealer_a", "dealer_b")
    assert (
        stressed.forecast(prior, dealers, 5).daily_std > full.forecast(prior, dealers, 5).daily_std
    )
    with pytest.raises(PlanningInputError):
        MarginForecastModel.from_parameters(config, parameters, regime="unknown")


def test_only_fixings_published_by_the_previous_close_are_read() -> None:
    model, recorder = _plain_day(4)
    prior = recorder.observations[4].prior_close
    calendar = model.calendar
    start, end = model.portfolio.as_of, prior.date
    published = OvernightFixings.constant(prior.overnight_rate, start, end, calendar)
    later = dict(published.rates)
    for offset in range(1, 30):
        later[end.fromordinal(end.toordinal() + offset)] = 0.25
    base = MarginForecastModel(
        model.portfolio, model.spread, calendar, model.covariance, fixings=published
    )
    leaked = MarginForecastModel(
        model.portfolio, model.spread, calendar, model.covariance, fixings=OvernightFixings(later)
    )
    dealers = ("dealer_a", "dealer_b")
    assert base.forecast(prior, dealers, 5) == leaked.forecast(prior, dealers, 5)
    assert base.forecast(prior, dealers, 5) == model.forecast(prior, dealers, 5)
