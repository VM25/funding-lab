"""Equity holding and equity index forward."""

import dataclasses
import datetime as dt
import math

import pytest
from instruments_testing import (
    AS_OF,
    ZERO_SPREAD,
    calendar,
    flat_context,
    flat_state,
    reference_config,
    reference_context,
    reference_portfolio,
)

from marginbound.config.schema import ForwardPosition
from marginbound.instruments.context import BASIS_POINT, InstrumentError, ValuationContext
from marginbound.instruments.equity import EquityHolding
from marginbound.instruments.forward import EquityForward
from marginbound.instruments.portfolio import build_portfolio
from marginbound.market.calendar import simulation_grid
from marginbound.market.state import continuous_overnight_rate, flat_path

D = dt.date
SETTLEMENT = D(2026, 4, 2)


def test_equity_holding_value() -> None:
    """Opening equity 40 at index 100: 0.4 units; at index 103.5 worth 41.4."""
    holding = reference_portfolio().equity
    assert holding.units == pytest.approx(0.4, abs=1e-15)
    assert holding.value(reference_context()) == pytest.approx(40.0, abs=1e-12)
    moved = flat_context(0.03, equity_index=103.5)
    assert holding.value(moved) == pytest.approx(41.4, abs=1e-12)
    assert EquityHolding.unit_value(moved) == 103.5
    with pytest.raises(InstrumentError):
        EquityHolding("EQ", -1.0)


def test_zero_rates_strike_and_ten_percent_rise() -> None:
    """Plain setting: zero rates and zero spread, so P_S = 1 and K = S_0 = 100.

    n = 20 / 100 = 0.2 (dealer A) and 10 / 100 = 0.1 (dealer B). After a 10% rise to 110
    the short forwards are worth -0.2 x (110 - 100) = -2.00 and -0.1 x 10 = -1.00.
    """
    portfolio = build_portfolio(reference_config(), flat_state(0.0), ZERO_SPREAD, calendar())
    by_dealer = {f.dealer: f for f in portfolio.forwards}
    assert by_dealer["dealer_a"].strike == 100.0
    assert by_dealer["dealer_b"].strike == 100.0
    assert by_dealer["dealer_a"].units == pytest.approx(0.2, abs=1e-15)
    moved = flat_context(0.0, day=D(2026, 1, 2), equity_index=110.0)
    assert by_dealer["dealer_a"].value(moved) == pytest.approx(-2.0, abs=1e-12)
    assert by_dealer["dealer_b"].value(moved) == pytest.approx(-1.0, abs=1e-12)


def test_forward_stays_at_zero_along_a_zero_innovation_path() -> None:
    """With the SOFR zero rate equal to r_cc at every maturity (Treasury nodes at r_cc,
    zero spread), K P_S(t, T_F) = S_0 e^(r_cc (t - t_0)/365), which is the index on the
    zero-innovation path, so the value stays at zero on every grid day."""
    r_on = 0.03685
    r_cc = continuous_overnight_rate(r_on)
    initial = flat_state(r_cc, overnight_rate=r_on)
    context = ValuationContext(initial, ZERO_SPREAD, calendar())
    portfolio = build_portfolio(reference_config(), initial, ZERO_SPREAD, calendar())
    path = flat_path(initial, simulation_grid(reference_config().time))
    assert len(path) == 41
    for state in path:
        for forward in portfolio.forwards:
            assert abs(forward.value(context.with_state(state))) <= 1e-12
    forward = portfolio.forwards[0]
    assert forward.strike == pytest.approx(100.0 * math.exp(r_cc * 92 / 365), rel=1e-15)


def test_reference_strike_and_inception_value() -> None:
    """K = S_0 / P_S(t_0, T_F), with the 92-day SOFR discount factor."""
    context = reference_context()
    discount = context.sofr_curve().discount_between(AS_OF, SETTLEMENT)
    for forward in reference_portfolio().forwards:
        assert forward.strike == pytest.approx(100.0 / discount, rel=1e-15)
        assert forward.settlement_date == SETTLEMENT
        assert abs(forward.value(context)) <= 1e-10


def test_delta_sensitivities_and_settlement() -> None:
    forward = reference_portfolio().forwards[0]
    context = reference_context()
    assert forward.equity_delta(context) == pytest.approx(-0.2, abs=1e-15)
    up = context.with_state(dataclasses.replace(context.state, equity_index=101.0))
    assert forward.value(up) - forward.value(context) == pytest.approx(-0.2, abs=1e-12)
    sensitivities = forward.node_sensitivities(context)
    discount = context.sofr_curve().discount_between(AS_OF, SETTLEMENT)
    years = 92 / 365
    # The 92-day maturity lies between the 0.25 and 0.5 nodes; their weights are
    # (0.5 - m) / 0.25 and (m - 0.25) / 0.25 of the rate change.
    weight_short = (0.5 - years) / 0.25
    bumped = math.expm1(-weight_short * BASIS_POINT * years)
    assert sensitivities[0] == pytest.approx(0.2 * forward.strike * discount * bumped, rel=1e-12)
    assert sensitivities[1] < 0.0
    assert sensitivities[2:] == (0.0,) * 6
    settle = flat_context(0.03, day=SETTLEMENT, equity_index=104.0)
    assert forward.value(settle) == 0.0
    assert forward.equity_delta(settle) == 0.0
    assert forward.cash_flow_on(SETTLEMENT, settle) == pytest.approx(
        -0.2 * (104.0 - forward.strike), abs=1e-12
    )
    assert forward.cash_flow_on(D(2026, 4, 1), settle) == 0.0
    with pytest.raises(InstrumentError):
        forward.cash_flow_on(SETTLEMENT, context)


def test_reversed_forward_and_validation() -> None:
    forward = reference_portfolio().forwards[0]
    context = flat_context(0.02, day=D(2026, 2, 13), equity_index=97.0)
    assert forward.reversed().position is ForwardPosition.LONG
    assert forward.reversed().value(context) == -forward.value(context)
    with pytest.raises(InstrumentError):
        EquityForward.at_inception(
            "X", "dealer_a", ForwardPosition.SHORT, 10.0, AS_OF, reference_context()
        )
    with pytest.raises(InstrumentError):
        dataclasses.replace(forward, units=0.0)
