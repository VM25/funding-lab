"""Treasury note: schedule, accrued interest, dirty value, coupons, proceeds, par coupon."""

import dataclasses
import datetime as dt
import math

import pytest
from instruments_testing import (
    as_of_state,
    calendar,
    flat_context,
    reference_config,
    reference_context,
    reference_portfolio,
)

from marginbound.instruments.context import BASIS_POINT, InstrumentError
from marginbound.instruments.treasury import TreasuryNote, par_coupon, round_down_coupon
from marginbound.market.calendar import simulation_grid
from marginbound.market.state import flat_path

D = dt.date


def hand_note() -> TreasuryNote:
    return TreasuryNote("H", D(2027, 7, 15), 0.04)


def test_coupon_dates_backwards_from_maturity() -> None:
    """15 July 2027 less multiples of six months: 2027-01-15, 2026-07-15, 2026-01-15."""
    note = hand_note()
    assert note.coupon_dates_after(D(2026, 4, 15)) == (
        D(2026, 7, 15),
        D(2027, 1, 15),
        D(2027, 7, 15),
    )
    assert note.previous_coupon_date(D(2026, 4, 15)) == D(2026, 1, 15)
    assert note.previous_coupon_date(D(2026, 1, 15)) == D(2026, 1, 15)
    assert note.next_coupon_date(D(2026, 1, 15)) == D(2026, 7, 15)


def test_month_end_maturity_keeps_month_ends() -> None:
    """A 31 December maturity gives 30 June and 31 December coupons."""
    note = TreasuryNote("T2", D(2027, 12, 31), 0.035)
    assert note.coupon_dates_after(D(2025, 12, 30)) == (
        D(2025, 12, 31),
        D(2026, 6, 30),
        D(2026, 12, 31),
        D(2027, 6, 30),
        D(2027, 12, 31),
    )


def test_weekend_coupon_paid_next_business_day_unadjusted_amount() -> None:
    """The 15 November 2026 coupon of the 10-year note falls on a Sunday: paid Monday the
    16th, amount 100 c / 2 unchanged, discounted to the payment date."""
    note = TreasuryNote("T10", D(2035, 11, 15), 0.04125)
    cal = calendar()
    assert TreasuryNote.payment_date(D(2026, 11, 15), cal) == D(2026, 11, 16)
    assert note.coupon_on(D(2026, 11, 16), cal) == pytest.approx(2.0625, abs=1e-15)
    assert note.coupon_on(D(2026, 11, 15), cal) == 0.0
    context = flat_context(0.03)
    flows = dict(note.cash_flows(context))
    assert D(2026, 11, 16) in flows
    assert D(2026, 11, 15) not in flows
    value = note.coupon_value(context, D(2026, 11, 16))
    assert value == pytest.approx(2.0625 * math.exp(-0.03 * 320 / 365), abs=1e-14)


def test_accrued_dirty_and_clean_on_a_flat_curve() -> None:
    """Note 4% maturing 2027-07-15, valued 2026-04-15 on a flat 3% continuously
    compounded curve.

    Accrued: period 2026-01-15 to 2026-07-15 has 181 days, 90 elapsed:
    2 x 90 / 181 = 0.994475138.
    Dirty: payments in 91, 275 and 456 days:
    2 e^(-0.03 x 91/365) + 2 e^(-0.03 x 275/365) + 102 e^(-0.03 x 456/365)
    = 1.985096899 + 1.955301577 + 98.247849378 = 102.188247854.
    Clean = 102.188247854 - 0.994475138 = 101.193772716.
    """
    note = hand_note()
    context = flat_context(0.03, day=D(2026, 4, 15))
    expected_dirty = (
        2 * math.exp(-0.03 * 91 / 365)
        + 2 * math.exp(-0.03 * 275 / 365)
        + 102 * math.exp(-0.03 * 456 / 365)
    )
    assert note.accrued_interest(context) == pytest.approx(2 * 90 / 181, abs=1e-14)
    assert note.dirty_price(context) == pytest.approx(expected_dirty, abs=1e-12)
    assert note.dirty_price(context) == pytest.approx(102.188247854, abs=1e-9)
    assert note.clean_price(context) == pytest.approx(101.193772716, abs=1e-9)


def test_accrued_is_zero_on_a_coupon_date_and_coupon_excluded() -> None:
    """At the as-of close the 31 December 2025 coupon of the 2-year note is paid that day:
    it is not in the value and accrued interest restarts at zero."""
    note = reference_portfolio().note("T2")
    context = reference_context()
    assert note.accrued_interest(context) == 0.0
    assert min(payment for payment, _ in note.cash_flows(context)) == D(2026, 6, 30)


def test_five_year_note_day_ten_coupon() -> None:
    """The 5-year note pays 100 x 3.625% / 2 = 1.8125 on day 10 (2026-01-15).

    At the close of day 9 (2026-01-14) the coupon is worth 1.8125 x P_T(1/365) with the
    flat-extrapolated 0.25-year zero rate z = 0.0365327: 1.8125 e^(-z/365) = 1.812318597.
    The day-9 dirty value contains it; the day-10 dirty value no longer does.
    """
    portfolio = reference_portfolio()
    note = portfolio.note("T5")
    assert note.coupon_rate == 0.03625
    cal = calendar()
    assert note.coupon_on(D(2026, 1, 15), cal) == pytest.approx(1.8125, abs=1e-15)
    assert portfolio.security_cash_flows(D(2026, 1, 15), cal)[0].amount_per_unit == (
        pytest.approx(0.018125, abs=1e-15)
    )
    grid = simulation_grid(reference_config().time)
    path = flat_path(as_of_state(), grid)
    day9 = reference_context().with_state(path[9])
    day10 = reference_context().with_state(path[10])
    assert day9.date == D(2026, 1, 14)
    assert day10.date == D(2026, 1, 15)
    z = as_of_state().node_rates[0]
    value = note.coupon_value(day9, D(2026, 1, 15))
    assert value == pytest.approx(1.8125 * math.exp(-z / 365), abs=1e-14)
    assert value == pytest.approx(1.812318597, abs=1e-9)
    assert D(2026, 1, 15) in dict(note.cash_flows(day9))
    assert D(2026, 1, 15) not in dict(note.cash_flows(day10))
    assert note.accrued_interest(day10) == 0.0
    accrued9 = note.accrued_interest(day9)
    assert accrued9 == pytest.approx(1.8125 * 183 / 184, abs=1e-14)


def test_ex_coupon_proceeds_for_sale_across_the_coupon() -> None:
    """Sale of the 5-year note at the close of day 9 (2026-01-14) settling on day 10:
    proceeds = dirty(day 9) - 1.8125 P_T(day 9, 2026-01-15); proceeds plus the coupon
    receivable equal the dirty value, so the coupon is counted once."""
    note = reference_portfolio().note("T5")
    grid = simulation_grid(reference_config().time)
    day9 = reference_context().with_state(flat_path(as_of_state(), grid)[9])
    dirty = note.dirty_price(day9)
    receivable = note.coupon_value(day9, D(2026, 1, 15))
    proceeds = note.ex_coupon_proceeds(day9, D(2026, 1, 15))
    assert proceeds == pytest.approx(dirty - receivable, abs=1e-12)
    assert proceeds + receivable == pytest.approx(dirty, abs=1e-12)
    assert note.ex_coupon_proceeds(day9, D(2026, 1, 14)) == pytest.approx(dirty, abs=1e-15)
    with pytest.raises(InstrumentError):
        note.ex_coupon_proceeds(day9, D(2026, 1, 13))
    with pytest.raises(InstrumentError):
        note.coupon_value(day9, D(2026, 1, 16))


def test_par_coupon_prices_at_par_and_rounds_down() -> None:
    context = reference_context()
    for note in reference_portfolio().notes:
        par = par_coupon(note.line_id, note.maturity, context)
        assert note.with_coupon_rate(par).clean_price(context) == pytest.approx(100.0, abs=1e-12)
        assert note.coupon_rate <= par < note.coupon_rate + 0.00125
        assert note.coupon_rate * 800 == pytest.approx(round(note.coupon_rate * 800), abs=1e-9)


def test_round_down_to_an_eighth() -> None:
    assert round_down_coupon(0.0350270) == 0.035
    assert round_down_coupon(0.0373882) == 0.03625
    assert round_down_coupon(0.03625) == 0.03625
    assert round_down_coupon(0.03625 - 1e-15) == 0.03625
    assert round_down_coupon(0.0362499) == 0.035
    assert round_down_coupon(0.0) == 0.0
    with pytest.raises(InstrumentError):
        round_down_coupon(math.nan)


def test_zero_rates_par_coupon_is_zero() -> None:
    context = flat_context(0.0)
    assert par_coupon("T5", D(2031, 1, 15), context) == pytest.approx(0.0, abs=1e-15)


def test_node_sensitivities_and_duration() -> None:
    """Node sensitivities sum to the value change of a parallel 1 bp shift up to the
    cross-node second-order terms (relative size about D x 1 bp / 2, below 1e-3), and the
    parallel change is -D x dirty x 1 bp to first order."""
    context = reference_context()
    for note in reference_portfolio().notes:
        sensitivities = note.node_sensitivities(context)
        assert all(s <= 0.0 for s in sensitivities)
        dirty = note.dirty_price(context)
        parallel = note.dirty_price(context.with_parallel_shift(BASIS_POINT)) - dirty
        duration = note.modified_duration(context)
        assert parallel == pytest.approx(-duration * dirty * BASIS_POINT, rel=1e-3)
        assert sum(sensitivities) == pytest.approx(parallel, rel=1e-3)
        down = note.dirty_price(context.with_parallel_shift(-BASIS_POINT))
        central = -(dirty + parallel - down) / (2 * BASIS_POINT * dirty)
        assert central == pytest.approx(duration, rel=1e-6)


def test_two_year_note_depends_only_on_nodes_up_to_two_years() -> None:
    sensitivities = reference_portfolio().note("T2").node_sensitivities(reference_context())
    assert sensitivities[4:] == (0.0, 0.0, 0.0, 0.0)


def test_valuation_after_maturity_rejected() -> None:
    note = hand_note()
    with pytest.raises(InstrumentError):
        note.dirty_price(flat_context(0.03, day=D(2027, 7, 15)))
    with pytest.raises(InstrumentError):
        TreasuryNote("X", D(2027, 7, 15), -0.01)
    with pytest.raises(InstrumentError):
        note.next_coupon_date(D(2027, 7, 15))
    with pytest.raises(dataclasses.FrozenInstanceError):
        note.coupon_rate = 0.05  # type: ignore[misc]
