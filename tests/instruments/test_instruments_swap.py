"""SOFR overnight-index swap: schedule, par rate, value, fixings and cash flows."""

import datetime as dt
import math

import pytest
from instruments_testing import (
    AS_OF,
    calendar,
    flat_context,
    reference_context,
    reference_portfolio,
)

from marginbound.config.schema import SwapPosition
from marginbound.instruments.context import (
    BASIS_POINT,
    FixingError,
    InstrumentError,
    OvernightFixings,
)
from marginbound.instruments.swap import (
    OvernightIndexSwap,
    ScheduleError,
    SwapLeg,
    swap_schedule,
)

D = dt.date
EFFECTIVE = D(2026, 1, 5)
MATURITY = D(2031, 1, 5)
R_ON = 0.03685


def reference_swap() -> OvernightIndexSwap:
    return reference_portfolio().swaps[0]


def test_schedule() -> None:
    """Unadjusted 5 January dates; 2030-01-05 is a Saturday and 2031-01-05 a Sunday, both
    moved forward within the month (modified following) to 2030-01-07 and 2031-01-06.
    Payments two business days later. Accruals ACT/360 between adjusted dates:
    365, 365, 366, 367 and 364 days."""
    periods = swap_schedule(EFFECTIVE, MATURITY, calendar())
    assert [p.start for p in periods] == [
        D(2026, 1, 5),
        D(2027, 1, 5),
        D(2028, 1, 5),
        D(2029, 1, 5),
        D(2030, 1, 7),
    ]
    assert [p.end for p in periods] == [
        D(2027, 1, 5),
        D(2028, 1, 5),
        D(2029, 1, 5),
        D(2030, 1, 7),
        D(2031, 1, 6),
    ]
    assert [p.payment for p in periods] == [
        D(2027, 1, 7),
        D(2028, 1, 7),
        D(2029, 1, 9),
        D(2030, 1, 9),
        D(2031, 1, 8),
    ]
    days = [365, 365, 366, 367, 364]
    for period, n in zip(periods, days, strict=True):
        assert period.accrual == pytest.approx(n / 360, abs=1e-15)
    assert reference_swap().periods == periods


def test_schedule_rejects_off_cycle_maturity() -> None:
    with pytest.raises(ScheduleError):
        swap_schedule(EFFECTIVE, D(2031, 3, 5), calendar())
    with pytest.raises(ScheduleError):
        swap_schedule(EFFECTIVE, EFFECTIVE, calendar())


def test_par_rate_on_a_flat_curve() -> None:
    """Flat 4% continuously compounded SOFR curve at 2025-12-31: each unstarted period
    grows by P(start)/P(end) = e^(0.04 d/365) over its d days, so

    par = sum (e^(0.04 d_i/365) - 1) P(pay_i) / sum (d_i/360) P(pay_i)
        = 0.181301587 / 4.504094698 = 0.040252614.
    """
    context = flat_context(0.04)
    swap = reference_swap()

    def p(day: dt.date) -> float:
        return math.exp(-0.04 * (day - AS_OF).days / 365)

    floating = sum(
        math.expm1(0.04 * (q.end - q.start).days / 365) * p(q.payment) for q in swap.periods
    )
    annuity = sum((q.end - q.start).days / 360 * p(q.payment) for q in swap.periods)
    assert swap.annuity(context) == pytest.approx(annuity, rel=1e-14)
    assert swap.floating_leg_value(context) == pytest.approx(30 * floating, rel=1e-13)
    assert swap.par_rate(context) == pytest.approx(floating / annuity, abs=1e-15)
    assert swap.par_rate(context) == pytest.approx(0.040252614, abs=1e-9)


def test_reference_par_rate_gives_zero_value() -> None:
    swap = reference_swap()
    context = reference_context()
    assert swap.fixed_rate == swap.par_rate(context)
    assert abs(swap.value(context)) <= 1e-10
    assert swap.notional == 30.0
    assert swap.position is SwapPosition.PAY_FIXED


def test_parallel_basis_point_against_notional_times_annuity() -> None:
    """V = PV_float - N K A = N A (K_par - K) holds exactly at any curve. After a parallel
    1 bp rise of the continuously compounded zero rates the par rate rises by slightly
    more than 1 bp, because each period's annual ACT/360 rate is (e^(z m) - 1) / alpha
    with m / alpha = 360 / 365 and the growth factor e^(z m) about 1.035: the value is
    within 0 to 3% above N x A x 1 bp (about 0.0138 for 30 of notional)."""
    swap = reference_swap()
    context = reference_context()
    up = context.with_parallel_shift(BASIS_POINT)
    value = swap.value(up)
    exact = swap.notional * swap.annuity(up) * (swap.par_rate(up) - swap.fixed_rate)
    assert value == pytest.approx(exact, abs=1e-14)
    first_order = swap.notional * swap.annuity(context) * BASIS_POINT
    assert first_order == pytest.approx(0.0138, abs=5e-5)
    assert 1.0 < value / first_order < 1.03
    receiver = swap.reversed()
    assert receiver.value(up) == -value


def test_current_period_with_constant_fixings() -> None:
    """Valuation at 2026-01-30 inside the first period with every fixing at r_on from
    2026-01-05. A_t = prod (1 + r_on n_d/360) over business days 5 to 29 January with the
    2026-01-19 holiday covered by the Friday fixing: 18 fixings over 25 nights."""
    cal = calendar()
    t = D(2026, 1, 30)
    fixings = OvernightFixings.constant(R_ON, EFFECTIVE, D(2026, 1, 29), cal)
    context = flat_context(0.035, day=t, fixings=fixings)
    factor = fixings.compound_factor(EFFECTIVE, t, cal)
    days = cal.business_days(EFFECTIVE, D(2026, 1, 29))
    assert len(days) == 18
    nights = [(cal.next_business_day(d) - d).days for d in days]
    assert sum(nights) == 25
    assert factor == pytest.approx(math.prod(1 + R_ON * n / 360 for n in nights), rel=1e-15)
    swap = reference_swap()
    first = swap.periods[0]
    curve = context.sofr_curve()
    expected = (
        30
        * (factor / curve.discount_between(t, first.end) - 1)
        * curve.discount_between(t, first.payment)
    )
    assert swap.floating_coupon_value(first, context) == pytest.approx(expected, rel=1e-14)
    with pytest.raises(FixingError):
        swap.value(flat_context(0.035, day=t))


def test_compound_factor_edges() -> None:
    cal = calendar()
    fixings = OvernightFixings.constant(R_ON, EFFECTIVE, D(2026, 1, 9), cal)
    assert fixings.compound_factor(EFFECTIVE, EFFECTIVE, cal) == 1.0
    assert fixings.compound_factor(D(2026, 1, 9), D(2026, 1, 11), cal) == pytest.approx(
        1 + R_ON * 2 / 360, rel=1e-15
    )
    with pytest.raises(InstrumentError):
        fixings.compound_factor(D(2026, 1, 9), EFFECTIVE, cal)
    with pytest.raises(FixingError):
        OvernightFixings({EFFECTIVE: math.inf})
    with pytest.raises(FixingError):
        fixings.rate(D(2026, 1, 12))


def test_cash_flows_on_payment_date() -> None:
    """At 2027-01-07 the first period pays N K alpha fixed (fund pays) against
    N (A - 1) floating (fund receives), A compounding the fixings over 2026-01-05 to
    2027-01-05."""
    cal = calendar()
    swap = reference_swap()
    first = swap.periods[0]
    fixings = OvernightFixings.constant(R_ON, EFFECTIVE, D(2027, 1, 4), cal)
    context = flat_context(0.035, day=first.payment, fixings=fixings)
    flows = swap.cash_flows_on(first.payment, context)
    by_leg = {f.leg: f.amount for f in flows}
    assert by_leg[SwapLeg.FIXED] == pytest.approx(-30 * swap.fixed_rate * 365 / 360, rel=1e-15)
    growth = fixings.compound_factor(first.start, first.end, cal)
    assert by_leg[SwapLeg.FLOATING] == pytest.approx(30 * (growth - 1), rel=1e-15)
    assert swap.cash_flows_on(D(2027, 1, 6), context) == ()
    after = flat_context(0.035, day=D(2027, 1, 7), fixings=fixings)
    assert first not in swap.remaining_periods(after)


def test_period_ended_but_unpaid() -> None:
    """At 2027-01-06, after the first period end and before its payment, the floating
    coupon is the fixed amount N (A_end - 1) discounted one day."""
    cal = calendar()
    swap = reference_swap()
    first = swap.periods[0]
    fixings = OvernightFixings.constant(R_ON, EFFECTIVE, D(2027, 1, 5), cal)
    context = flat_context(0.035, day=D(2027, 1, 6), fixings=fixings)
    growth = fixings.compound_factor(first.start, first.end, cal)
    assert swap.floating_coupon_value(first, context) == pytest.approx(
        30 * (growth - 1) * math.exp(-0.035 / 365), rel=1e-14
    )


def test_fixed_leg_duration_and_sensitivities() -> None:
    """The fixed leg as a fixed-rate bond (coupons plus notional at the final payment)
    has a modified duration of about 4.7 years at the as-of date, inside the 2 to 5 year
    bucket. The 5-year node carries most of the rate sensitivity."""
    swap = reference_swap()
    context = reference_context()
    duration = swap.fixed_leg_modified_duration(context)
    assert 2.0 <= duration <= 5.0
    flows = swap.fixed_leg_flows(context)
    assert flows[-1][1] == pytest.approx(30 * (1 + swap.fixed_rate * 364 / 360), rel=1e-15)
    sensitivities = swap.node_sensitivities(context)
    assert max(sensitivities) == sensitivities[5]
    assert sensitivities[7] == 0.0


def test_matured_swap_has_no_value() -> None:
    swap = reference_swap()
    context = flat_context(0.03, day=D(2031, 1, 8))
    assert swap.value(context) == 0.0
    with pytest.raises(InstrumentError):
        swap.par_rate(context)
