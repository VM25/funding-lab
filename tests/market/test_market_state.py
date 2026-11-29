"""Market state at the as-of date, the one-day step and the SOFR spread cases."""

import dataclasses
import datetime as dt
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st
from market_testing import calibrated_parameters, reference_time, synthetic_parameters

from marginbound.market.calendar import simulation_grid
from marginbound.market.spread import (
    LONG_SPREAD_SENSITIVITIES,
    SpreadParameterError,
    sofr_spread_cases,
    sofr_spread_from_parameters,
)
from marginbound.market.state import (
    TREASURY_NODE_YEARS,
    MarketState,
    MarketStateError,
    continuous_overnight_rate,
    flat_path,
    step,
)

D = dt.date
ZERO = (0.0,) * 8


def as_of_state() -> MarketState:
    return MarketState.from_parameters(calibrated_parameters())


def test_r_cc_conversion() -> None:
    assert continuous_overnight_rate(0.03685) == pytest.approx(0.0373598935, abs=1e-10)
    assert continuous_overnight_rate(0.0) == 0.0


def test_as_of_state() -> None:
    state = as_of_state()
    params = calibrated_parameters()
    assert state.date == D(2025, 12, 31)
    assert state.day == 0
    assert state.equity_index == 100.0
    assert state.overnight_rate == 0.03685
    assert state.r_cc == pytest.approx(params.as_of.overnight.r_cc, abs=1e-15)
    assert state.node_rates == tuple(params.as_of.node_values)
    assert state.node_maturities_years == TREASURY_NODE_YEARS
    assert state.treasury_curve().zero_rate(3.0) == params.as_of.node_values[4]


def test_as_of_state_rejects_inconsistent_r_cc() -> None:
    params = calibrated_parameters()
    overnight = params.as_of.overnight.model_copy(update={"r_cc": 0.0374})
    bad = params.model_copy(
        update={"as_of": params.as_of.model_copy(update={"overnight": overnight})}
    )
    with pytest.raises(MarketStateError, match="r_cc"):
        MarketState.from_parameters(bad)


def test_state_validation() -> None:
    state = as_of_state()
    with pytest.raises(MarketStateError):
        dataclasses.replace(state, node_rates=(0.01,) * 7)
    with pytest.raises(MarketStateError):
        dataclasses.replace(state, equity_index=0.0)
    with pytest.raises(MarketStateError):
        dataclasses.replace(state, day=-1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.day = 1  # type: ignore[misc]


def test_zero_innovation_step_grows_index_by_carry() -> None:
    state = as_of_state()
    nxt = step(state, ZERO, 0.0, D(2026, 1, 2))
    assert nxt.day == 1
    assert nxt.date == D(2026, 1, 2)
    assert nxt.node_rates == state.node_rates
    assert nxt.overnight_rate == state.overnight_rate
    assert nxt.equity_index == pytest.approx(100.0 * math.exp(state.r_cc * 2 / 365), rel=1e-15)
    after_weekend = step(
        dataclasses.replace(state, date=D(2026, 1, 16), day=11), ZERO, 0.0, D(2026, 1, 20)
    )
    assert after_weekend.equity_index == pytest.approx(
        100.0 * math.exp(state.r_cc * 4 / 365), rel=1e-15
    )


def test_step_with_innovations_premium_and_addon() -> None:
    state = as_of_state()
    changes = (0.001, -0.0005, 0.0, 0.0, 0.0002, 0.0, 0.0, -0.001)
    nxt = step(state, changes, -0.02, D(2026, 1, 2), equity_premium=0.05, overnight_addon=0.005)
    for after, before, dz in zip(nxt.node_rates, state.node_rates, changes, strict=True):
        assert after == pytest.approx(before + dz, abs=1e-17)
    log_return = (state.r_cc + 0.05) * 2 / 365 - 0.02
    assert math.log(nxt.equity_index / 100.0) == pytest.approx(log_return, abs=1e-15)
    assert nxt.overnight_rate == pytest.approx(0.04185, abs=1e-17)
    later = step(nxt, ZERO, 0.0, D(2026, 1, 5))
    assert later.equity_index == pytest.approx(
        nxt.equity_index * math.exp(continuous_overnight_rate(0.04185) * 3 / 365), rel=1e-15
    )


def test_overnight_addon_is_a_level_over_the_base_rate() -> None:
    """Two days at a 50 bp add-on stay at 3.685% + 0.50% = 4.185%, not 4.685%; a day
    without an add-on returns to the base 3.685%. Carry over each gap uses the rate in
    force on the earlier date."""
    state = as_of_state()
    first = step(state, ZERO, 0.0, D(2026, 1, 2), overnight_addon=0.005)
    second = step(first, ZERO, 0.0, D(2026, 1, 5), overnight_addon=0.005)
    third = step(second, ZERO, 0.0, D(2026, 1, 6))
    assert first.overnight_rate == pytest.approx(0.04185, abs=1e-17)
    assert second.overnight_rate == pytest.approx(0.04185, abs=1e-17)
    assert second.overnight_addon == 0.005
    assert second.base_overnight_rate == 0.03685
    assert third.overnight_rate == 0.03685
    assert third.overnight_addon == 0.0
    assert third.equity_index == pytest.approx(
        second.equity_index * math.exp(continuous_overnight_rate(0.04185) / 365), rel=1e-15
    )
    with pytest.raises(MarketStateError):
        dataclasses.replace(state, overnight_addon=math.nan)


def test_step_rejects_bad_inputs() -> None:
    state = as_of_state()
    with pytest.raises(MarketStateError):
        step(state, ZERO, 0.0, D(2025, 12, 31))
    with pytest.raises(MarketStateError):
        step(state, (0.0,) * 7, 0.0, D(2026, 1, 2))
    with pytest.raises(MarketStateError):
        step(state, ZERO, math.inf, D(2026, 1, 2))


def test_flat_path() -> None:
    grid = simulation_grid(reference_time())
    state = as_of_state()
    path = flat_path(state, grid)
    assert len(path) == 41
    assert [s.day for s in path] == list(range(41))
    assert all(s.date == grid.date_of(s.day) for s in path)
    assert all(s.node_rates == state.node_rates for s in path)
    days = (D(2026, 3, 2) - D(2025, 12, 31)).days
    assert path[-1].equity_index == pytest.approx(
        100.0 * math.exp(state.r_cc * days / 365), rel=1e-13
    )
    with pytest.raises(MarketStateError):
        flat_path(path[1], grid)


def test_curves_from_state() -> None:
    state = as_of_state()
    spread = sofr_spread_from_parameters(calibrated_parameters())
    sofr = state.sofr_curve(spread)
    assert sofr.zero_rate(0.25) == pytest.approx(state.r_cc, abs=1e-15)
    params = calibrated_parameters()
    for year, stored in zip((1, 2, 3, 4, 5), params.as_of.swap_discount_factors, strict=True):
        assert sofr.discount(float(year)) == pytest.approx(stored, abs=1e-15)


def test_spread_from_parameters() -> None:
    params = calibrated_parameters()
    spread = sofr_spread_from_parameters(params)
    assert spread.synthetic
    assert spread.long_spread == -0.0025
    assert spread.short_to_years == 0.25
    assert spread.long_from_years == 1.0
    expected = params.as_of.overnight.r_cc - params.as_of.node_values[0]
    assert spread.short_spread == pytest.approx(expected, abs=1e-15)
    assert spread.short_spread == pytest.approx(params.as_of.short_spread, abs=1e-15)


def test_spread_rejects_inconsistent_short_spread() -> None:
    params = calibrated_parameters()
    bad = params.model_copy(
        update={"as_of": params.as_of.model_copy(update={"short_spread": 0.0009})}
    )
    with pytest.raises(SpreadParameterError):
        sofr_spread_from_parameters(bad)


def test_spread_sensitivity_cases() -> None:
    cases = sofr_spread_cases(calibrated_parameters())
    assert set(cases) == {"base", "long_spread_zero", "long_spread_minus_50bp"}
    assert LONG_SPREAD_SENSITIVITIES == {
        "long_spread_zero": 0.0,
        "long_spread_minus_50bp": -0.005,
    }
    base = cases["base"]
    assert cases["long_spread_zero"].long_spread == 0.0
    assert cases["long_spread_minus_50bp"].long_spread == -0.005
    for case in cases.values():
        assert case.short_spread == base.short_spread
        assert case.synthetic


def test_synthetic_fixture_builds() -> None:
    params = synthetic_parameters()
    state = MarketState.from_parameters(params)
    spread = sofr_spread_from_parameters(params)
    assert state.sofr_curve(spread).zero_rate(0.25) == pytest.approx(state.r_cc, abs=1e-15)


STEP_CHANGES = st.lists(
    st.floats(min_value=-0.01, max_value=0.01, allow_nan=False), min_size=8, max_size=8
)


@given(st.lists(STEP_CHANGES, min_size=1, max_size=10))
def test_node_rates_add_across_days(daily: list[list[float]]) -> None:
    state = as_of_state()
    grid = simulation_grid(reference_time())
    current = state
    for day, changes in enumerate(daily, start=1):
        current = step(current, changes, 0.0, grid.date_of(day))
    for i, rate in enumerate(current.node_rates):
        total = math.fsum(changes[i] for changes in daily)
        assert rate == pytest.approx(state.node_rates[i] + total, abs=1e-15)
    assert current.day == len(daily)
