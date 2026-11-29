"""Variation-margin transfer arithmetic: the minimum-transfer and rounding cases, the
threshold, and the properties of calls on generated inputs.

Reference terms: threshold 0, minimum transfer amount 0.25 on the unrounded total transfer,
rounding 0.01, a return of the opposite balance rounded down and a new delivery rounded up.
"""

from __future__ import annotations

import datetime as dt
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from margin_testing import DEALER_A, TOLERANCE, reference_config

from marginbound.config.schema import RoundingDirection
from marginbound.margin import (
    MarginError,
    call_for,
    margin_transfer,
    month_segments,
    payment_through,
    required_balance,
    round_to_increment,
    shift_month,
)

MTA = 0.25
STEP = 0.01


def _transfer(
    value: float, received: float = 0.0, posted: float = 0.0
) -> tuple[float, float, bool]:
    t = margin_transfer(
        value, received, posted, threshold=0.0, minimum_transfer_amount=MTA, rounding=STEP
    )
    return t.returned, t.delivered, t.to_fund


def test_reference_terms_are_the_ones_used() -> None:
    terms = reference_config().agreement(DEALER_A).variation_margin
    assert (terms.threshold, terms.minimum_transfer_amount, terms.rounding) == (0.0, MTA, STEP)
    assert terms.return_rounding is RoundingDirection.DOWN
    assert terms.delivery_rounding is RoundingDirection.UP
    assert call_for(terms, -0.2549, 0.0, 0.0).delivered == pytest.approx(0.26, abs=TOLERANCE)


def test_unrounded_020_is_no_transfer() -> None:
    """|X| = 0.20 < 0.25: no transfer, either direction."""
    assert _transfer(-0.20) == (0.0, 0.0, False)
    assert _transfer(0.20)[:2] == (0.0, 0.0)


def test_unrounded_02451_is_below_the_minimum() -> None:
    """0.2451 would round up to 0.25, but the minimum is tested on the unrounded amount."""
    returned, delivered, _ = _transfer(-0.2451)
    assert (returned, delivered) == (0.0, 0.0)


def test_unrounded_02549_is_transferred_as_026() -> None:
    returned, delivered, to_fund = _transfer(-0.2549)
    assert returned == 0.0
    assert delivered == pytest.approx(0.26, abs=TOLERANCE)
    assert not to_fund
    returned, delivered, to_fund = _transfer(0.2549)
    assert delivered == pytest.approx(0.26, abs=TOLERANCE) and to_fund


def test_transfer_crossing_zero_returns_then_delivers() -> None:
    """1.00 held (R = 1.00), new requirement -0.50: X = -0.50 - 1.00 = -1.50; the fund
    returns the 1.00 held in full and delivers 0.50; afterwards R = 0 and Q = 0.50."""
    t = margin_transfer(-0.50, 1.00, 0.0, threshold=0.0, minimum_transfer_amount=MTA, rounding=STEP)
    assert t.unrounded == pytest.approx(-1.50, abs=TOLERANCE)
    assert t.returned == pytest.approx(1.00, abs=TOLERANCE)
    assert t.delivered == pytest.approx(0.50, abs=TOLERANCE)
    assert not t.to_fund
    assert t.received_after == pytest.approx(0.0, abs=TOLERANCE)
    assert t.posted_after == pytest.approx(0.50, abs=TOLERANCE)
    assert t.signed == pytest.approx(-1.50, abs=TOLERANCE)


def test_partial_return_is_rounded_down() -> None:
    """Q = 2.00 posted, requirement -1.4321: X = +0.5679, returned 0.56 (down)."""
    t = margin_transfer(
        -1.4321, 0.0, 2.00, threshold=0.0, minimum_transfer_amount=MTA, rounding=STEP
    )
    assert t.to_fund
    assert t.returned == pytest.approx(0.56, abs=TOLERANCE)
    assert t.delivered == 0.0
    assert t.posted_after == pytest.approx(1.44, abs=TOLERANCE)


def test_amount_on_the_grid_is_not_moved_by_rounding() -> None:
    assert round_to_increment(0.26, STEP, RoundingDirection.UP) == pytest.approx(0.26)
    assert round_to_increment(0.26, STEP, RoundingDirection.DOWN) == pytest.approx(0.26)
    assert round_to_increment(2.0, STEP, RoundingDirection.UP) == pytest.approx(2.0)


def test_threshold_is_applied_towards_zero() -> None:
    """Threshold 1.00: V = -3.00 requires -2.00; V = 0.60 requires nothing."""
    assert required_balance(-3.0, 1.0) == pytest.approx(-2.0)
    assert required_balance(0.6, 1.0) == 0.0
    t = margin_transfer(-3.0, 0.0, 0.0, threshold=1.0, minimum_transfer_amount=MTA, rounding=STEP)
    assert t.delivered == pytest.approx(2.0)


def test_both_balances_non_zero_is_refused() -> None:
    with pytest.raises(MarginError):
        margin_transfer(0.0, 1.0, 1.0, threshold=0.0, minimum_transfer_amount=MTA, rounding=STEP)
    with pytest.raises(MarginError):
        margin_transfer(
            math.nan, 0.0, 0.0, threshold=0.0, minimum_transfer_amount=MTA, rounding=STEP
        )


def test_month_split_of_an_accrual_period() -> None:
    """The accrual at the open of 2026-02-02 covers the nights of 30 and 31 January
    (January) and 1 February (February); the January interest is paid on 2026-02-04."""
    segments = month_segments(dt.date(2026, 1, 30), dt.date(2026, 2, 2))
    assert segments == (
        ("2026-01", dt.date(2026, 1, 30), dt.date(2026, 2, 1)),
        ("2026-02", dt.date(2026, 2, 1), dt.date(2026, 2, 2)),
    )
    assert payment_through(dt.date(2026, 2, 4), 1) == "2026-01"
    assert shift_month("2026-01", -1) == "2025-12"


def _near_grid(amount: float) -> bool:
    """True within 1e-6 increments of a rounding boundary, where scaling may flip it."""
    units = amount / STEP
    return abs(units - round(units)) < 1e-6


values = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False)
balances = st.floats(min_value=0.0, max_value=50.0, allow_nan=False)


@settings(max_examples=400, deadline=None)
@given(value=values, held=balances, sign=st.booleans())
def test_calls_never_below_the_minimum_and_on_the_grid(
    value: float, held: float, sign: bool
) -> None:
    """A transfer is made only when the unrounded total is at least the minimum; its new
    delivery is on the 0.01 grid and at least the unrounded remainder; a partial return
    is on the grid and at most the unrounded amount; after it at most one balance is
    non-zero."""
    received, posted = (held, 0.0) if sign else (0.0, held)
    received = round_to_increment(received, STEP, RoundingDirection.DOWN)
    posted = round_to_increment(posted, STEP, RoundingDirection.DOWN)
    t = margin_transfer(
        value, received, posted, threshold=0.0, minimum_transfer_amount=MTA, rounding=STEP
    )
    if t.amount > 0.0:
        assert abs(t.unrounded) >= MTA - 1e-12
        assert t.amount >= MTA - STEP
    else:
        assert abs(t.unrounded) < MTA + 1e-12
    for part in (t.returned, t.delivered):
        assert abs(part / STEP - round(part / STEP)) < 1e-6
    opposite = posted if t.to_fund else received
    if t.delivered > 0.0:
        assert t.delivered >= abs(t.unrounded) - opposite - 1e-12
        assert t.delivered < abs(t.unrounded) - opposite + STEP + 1e-12
    if 0.0 < t.returned < opposite:
        assert t.returned <= abs(t.unrounded) + 1e-12
    assert min(t.received_after, t.posted_after) <= 1e-12


@settings(max_examples=200, deadline=None)
@given(value=values, held=balances, sign=st.booleans(), scale=st.floats(0.1, 20.0))
def test_scaling_every_amount_scales_the_transfer(
    value: float, held: float, sign: bool, scale: float
) -> None:
    """Scaling the value, the balances, the minimum and the increment by one constant
    scales the transfer (rounding grid and minimum scaled with it)."""
    received, posted = (held, 0.0) if sign else (0.0, held)
    base = margin_transfer(
        value, received, posted, threshold=0.0, minimum_transfer_amount=MTA, rounding=STEP
    )
    opposite = base.posted if base.to_fund else base.received
    size = abs(base.unrounded)
    if abs(size - MTA) < 1e-6 or _near_grid(size) or _near_grid(size - opposite):
        return
    scaled = margin_transfer(
        value * scale,
        received * scale,
        posted * scale,
        threshold=0.0,
        minimum_transfer_amount=MTA * scale,
        rounding=STEP * scale,
    )
    assert scaled.to_fund == base.to_fund
    assert scaled.returned == pytest.approx(base.returned * scale, rel=1e-9, abs=1e-12)
    assert scaled.delivered == pytest.approx(base.delivered * scale, rel=1e-9, abs=1e-12)
