"""Properties of the valuations on generated market states."""

import dataclasses
import datetime as dt

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from instruments_testing import as_of_state, calendar, reference_context, reference_portfolio

from marginbound.instruments.context import OvernightFixings, ValuationContext

D = dt.date
NODE_CHANGE = st.floats(min_value=-0.02, max_value=0.02, allow_nan=False)
NODE_CHANGES = st.lists(NODE_CHANGE, min_size=8, max_size=8)
INDEX = st.floats(min_value=50.0, max_value=200.0, allow_nan=False)
DAY = st.sampled_from(calendar().business_days(D(2025, 12, 31), D(2026, 3, 2)))
SCALE = st.floats(min_value=0.01, max_value=100.0, allow_nan=False)


def market(changes: list[float], index: float, day: dt.date) -> ValuationContext:
    base = reference_context()
    fixings = OvernightFixings.constant(0.03685, D(2026, 1, 5), day, calendar())
    state = dataclasses.replace(
        as_of_state(),
        date=day,
        node_rates=tuple(r + dz for r, dz in zip(as_of_state().node_rates, changes, strict=True)),
        equity_index=index,
    )
    return ValuationContext(state, base.spread, base.calendar, fixings)


@settings(max_examples=60, deadline=None)
@given(NODE_CHANGES, INDEX, DAY)
def test_netting_set_value_is_the_sum_of_its_trades(
    changes: list[float], index: float, day: dt.date
) -> None:
    portfolio = reference_portfolio()
    context = market(changes, index, day)
    total = 0.0
    for dealer in portfolio.netting_sets:
        trades = portfolio.netting_set_trades(dealer)
        expected = sum(trade.value(context) for trade in trades)
        assert portfolio.netting_set_value(dealer, context) == pytest.approx(expected, abs=1e-12)
        total += portfolio.netting_set_value(dealer, context)
    assert total == pytest.approx(sum(t.value(context) for t in portfolio.trades), abs=1e-12)


@settings(max_examples=60, deadline=None)
@given(NODE_CHANGES, INDEX, DAY)
def test_reversing_a_position_reverses_its_value_exactly(
    changes: list[float], index: float, day: dt.date
) -> None:
    context = market(changes, index, day)
    for trade in reference_portfolio().trades:
        assert trade.reversed().value(context) == -trade.value(context)
        assert trade.reversed().reversed() == trade


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.floats(min_value=1e-5, max_value=0.02, allow_nan=False), min_size=8, max_size=8),
    NODE_CHANGES,
    DAY,
)
def test_note_dirty_value_falls_when_every_node_rises(
    rises: list[float], start: list[float], day: dt.date
) -> None:
    context = market(start, 100.0, day)
    risen = context.with_node_changes(rises)
    for note in reference_portfolio().notes:
        assert note.dirty_price(risen) < note.dirty_price(context)


@settings(max_examples=60, deadline=None)
@given(NODE_CHANGES, INDEX, DAY, SCALE)
def test_scaling_notional_scales_value(
    changes: list[float], index: float, day: dt.date, scale: float
) -> None:
    context = market(changes, index, day)
    portfolio = reference_portfolio()
    for forward in portfolio.forwards:
        scaled_forward = dataclasses.replace(
            forward, notional=scale * forward.notional, units=scale * forward.units
        )
        value = forward.value(context)
        assert scaled_forward.value(context) == pytest.approx(
            scale * value, rel=1e-12, abs=1e-13 * scale * forward.notional
        )
    for swap in portfolio.swaps:
        scaled_swap = dataclasses.replace(swap, notional=scale * swap.notional)
        value = swap.value(context)
        assert scaled_swap.value(context) == pytest.approx(
            scale * value, rel=1e-12, abs=1e-13 * scale * swap.notional
        )
