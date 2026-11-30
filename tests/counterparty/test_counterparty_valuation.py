"""Vectorised netting-set valuation against the scalar instrument valuation, path by path."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))

import numpy as np
import pytest
from counterparty_testing import (
    DEALER_A,
    DEALER_B,
    Setting,
    configuration,
    engine_path,
    flat,
    opened,
    parameters,
    sample,
)

from marginbound.config.control import right_way_control
from marginbound.counterparty.exposure import ExposureConfiguration
from marginbound.counterparty.types import CounterpartyError
from marginbound.counterparty.valuation import (
    CouponStage,
    NettingSetValuation,
    discount_term,
)
from marginbound.instruments.context import OvernightFixings, ValuationContext
from marginbound.market.state import MarketState

VALUATION_TOLERANCE = 1e-10
"""Vectorised against scalar valuation, USD millions."""
ROWS = 4


def _setting(name: Setting, control: bool = False) -> ExposureConfiguration:
    config = configuration(name)
    if control:
        config = right_way_control(config)
    return ExposureConfiguration.build(config, parameters(name))


def _scalar_values(
    setting: ExposureConfiguration, states: tuple[MarketState, ...], dealer: str
) -> list[float]:
    fixings = OvernightFixings.from_states(states)
    return [
        setting.portfolio.netting_set_value(
            dealer, ValuationContext(state, setting.spread, setting.calendar, fixings)
        )
        for state in states
    ]


@pytest.mark.parametrize("name", ["reference", "plain"])
@pytest.mark.parametrize("control", [False, True])
def test_netting_set_values_match_scalar_valuation(name: Setting, control: bool) -> None:
    setting = _setting(name, control)
    paths = sample(name, "full", None)
    for dealer in (DEALER_A, DEALER_B):
        valuation = setting.valuation(dealer)
        values = valuation.values(paths.node_rates[:ROWS], paths.equity_index[:ROWS])
        assert values.shape == (ROWS, 41)
        for row in range(ROWS):
            states = engine_path(paths, row, name)
            expected = _scalar_values(setting, states, dealer)
            gap = np.max(np.abs(values[row] - np.array(expected)))
            assert gap <= VALUATION_TOLERANCE, (dealer, row, gap)


@pytest.mark.parametrize("name", ["reference", "plain"])
def test_trade_values_match_scalar_valuation(name: Setting) -> None:
    setting = _setting(name)
    paths = sample(name, "equity_stressed", "gaussian")
    states = engine_path(paths, 0, name, "equity_stressed", "gaussian")
    fixings = OvernightFixings.from_states(states)
    for dealer in (DEALER_A, DEALER_B):
        valuation = setting.valuation(dealer)
        for trade in setting.portfolio.netting_set_trades(dealer):
            vector = valuation.trade_values(
                trade.trade_id, paths.node_rates[:1], paths.equity_index[:1]
            )[0]
            for day, state in enumerate(states):
                context = ValuationContext(state, setting.spread, setting.calendar, fixings)
                assert abs(vector[day] - trade.value(context)) <= VALUATION_TOLERANCE


def test_values_at_inception_are_zero() -> None:
    setting = _setting("reference")
    paths = sample("reference")
    for dealer in (DEALER_A, DEALER_B):
        values = setting.valuation(dealer).values(paths.node_rates, paths.equity_index)
        assert np.max(np.abs(values[:, 0])) <= 1e-10


def test_flat_reference_path_drifts_only_by_carry() -> None:
    """With no innovation the forward moves only through cost of carry along the curve:
    the vectorised and scalar values agree on the flat reference path."""
    setting = _setting("reference")
    states = flat(opened("reference"))
    node_rates = np.array([[s.node_rates for s in states]])
    equity = np.array([[s.equity_index for s in states]])
    for dealer in (DEALER_A, DEALER_B):
        vector = setting.valuation(dealer).values(node_rates, equity)[0]
        expected = _scalar_values(setting, states, dealer)
        assert np.max(np.abs(vector - np.array(expected))) <= VALUATION_TOLERANCE
        assert abs(vector[1]) > 1e-6


def test_plain_flat_path_values_are_zero() -> None:
    setting = _setting("plain")
    states = flat(opened("plain"))
    node_rates = np.array([[s.node_rates for s in states]])
    equity = np.array([[s.equity_index for s in states]])
    for dealer in (DEALER_A, DEALER_B):
        values = setting.valuation(dealer).values(node_rates, equity)
        assert np.max(np.abs(values)) <= 1e-12


@pytest.mark.parametrize("name", ["reference", "plain"])
def test_equity_exposure_is_the_value_change_per_relative_index_move(name: Setting) -> None:
    """``V(S (1 + J)) - V(S) = J E`` against the scalar valuation with the index scaled."""
    setting = _setting(name)
    paths = sample(name)
    states = engine_path(paths, 1, name)
    fixings = OvernightFixings.from_states(states)
    move = -0.10
    for dealer in (DEALER_A, DEALER_B):
        exposure = setting.valuation(dealer).equity_exposure(paths.equity_index[1:2])[0]
        for day, state in enumerate(states):
            moved = dataclasses.replace(state, equity_index=state.equity_index * (1.0 + move))
            base = setting.portfolio.netting_set_value(
                dealer, ValuationContext(state, setting.spread, setting.calendar, fixings)
            )
            shifted = setting.portfolio.netting_set_value(
                dealer, ValuationContext(moved, setting.spread, setting.calendar, fixings)
            )
            assert abs((shifted - base) - move * exposure[day]) <= VALUATION_TOLERANCE


def test_equity_exposure_of_the_reference_book() -> None:
    """Both forwards are short: ``E = -n S`` with ``n = N / S_0``."""
    setting = _setting("reference")
    paths = sample("reference")
    for dealer, notional in ((DEALER_A, 20.0), (DEALER_B, 10.0)):
        exposure = setting.valuation(dealer).equity_exposure(paths.equity_index)
        expected = -(notional / 100.0) * paths.equity_index
        assert np.max(np.abs(exposure - expected)) <= 1e-12


def test_control_book_reverses_every_value() -> None:
    reference = _setting("reference")
    control = _setting("reference", control=True)
    paths = sample("reference")
    for dealer in (DEALER_A, DEALER_B):
        a = reference.valuation(dealer).values(paths.node_rates, paths.equity_index)
        b = control.valuation(dealer).values(paths.node_rates, paths.equity_index)
        assert np.max(np.abs(a + b)) <= 1e-10


def test_a_path_value_does_not_depend_on_the_other_paths() -> None:
    setting = _setting("reference")
    paths = sample("reference")
    valuation = setting.valuation(DEALER_A)
    whole = valuation.values(paths.node_rates, paths.equity_index)
    for start, stop in ((0, 1), (5, 17), (63, 64)):
        part = valuation.values(paths.node_rates[start:stop], paths.equity_index[start:stop])
        assert np.array_equal(part, whole[start:stop])


def test_swap_periods_are_valued_by_stage() -> None:
    """Before the effective date (days 0 and 1) the first period is unstarted; from day 2 it
    is the current period with the fixings compounded up to the valuation date."""
    setting = _setting("reference")
    valuation = setting.valuation(DEALER_A)
    (swap,) = valuation.swaps
    assert swap.coupons[0][0].stage is CouponStage.UNSTARTED
    assert swap.coupons[1][0].stage is CouponStage.UNSTARTED
    assert swap.coupons[2][0].stage is CouponStage.CURRENT
    assert swap.coupons[2][0].accrued == 1.0
    rate = setting.initial.base_overnight_rate
    assert swap.coupons[3][0].accrued == pytest.approx(1.0 + rate / 360.0, abs=1e-15)
    assert all(term.stage is CouponStage.UNSTARTED for term in swap.coupons[3][1:])


def test_discount_term_interpolates_like_the_curve() -> None:
    setting = _setting("reference")
    state = setting.initial
    curve = state.sofr_curve(setting.spread)
    for payment in (
        state.date,
        *setting.dates[1:],
        *(p.payment for p in setting.portfolio.swaps[0].periods),
    ):
        term = discount_term(state.date, payment, state.node_maturities_years, setting.spread)
        vector = term.discount(np.array([state.node_rates]))[0]
        assert abs(vector - curve.discount_between(state.date, payment)) <= 1e-15


def test_valuation_rejects_inconsistent_inputs() -> None:
    setting = _setting("reference")
    paths = sample("reference")
    valuation = setting.valuation(DEALER_A)
    with pytest.raises(CounterpartyError):
        valuation.values(paths.node_rates[:, :30], paths.equity_index)
    with pytest.raises(CounterpartyError):
        valuation.values(paths.node_rates[:, :, :7], paths.equity_index)
    with pytest.raises(CounterpartyError):
        valuation.equity_exposure(paths.equity_index[:, :12])
    with pytest.raises(CounterpartyError):
        valuation.trade_values("B-EQF", paths.node_rates, paths.equity_index)
    with pytest.raises(CounterpartyError):
        NettingSetValuation.build(
            setting.portfolio,
            "dealer_z",
            setting.dates,
            setting.initial.node_maturities_years,
            setting.spread,
            setting.calendar,
            setting.fixings(),
        )
    with pytest.raises(CounterpartyError):
        NettingSetValuation.build(
            setting.portfolio,
            DEALER_A,
            (setting.dates[1], setting.dates[0]),
            setting.initial.node_maturities_years,
            setting.spread,
            setting.calendar,
            setting.fixings(),
        )
