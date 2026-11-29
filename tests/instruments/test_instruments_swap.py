"""SOFR overnight-index swap: schedule, par rate, value, fixings and cash flows."""

import dataclasses
import datetime as dt
import math
from dataclasses import dataclass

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
    ValuationContext,
    duration_of_flows,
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


def test_fixed_leg_duration_is_the_annuity_style_measure() -> None:
    """The bucket duration is that of the fixed coupons alone, without the notional:
    D = sum m_i alpha_i P(pay_i) / sum alpha_i P(pay_i) = 2.9533 years at the as-of date
    (4.6952 with the notional at the final payment), inside the 2-to-5-year bucket. The
    fixed rate cancels, so a zero-rate swap has the same measure; it is -(1/A) dA/dy, which
    a central difference of the repriced annuity reproduces to O(h^2)."""
    swap = reference_swap()
    context = reference_context()
    curve = context.sofr_curve()
    times = [(p.payment - AS_OF).days / 365 for p in swap.periods]
    weights = [p.accrual * curve.discount_between(AS_OF, p.payment) for p in swap.periods]
    expected = math.fsum(m * w for m, w in zip(times, weights, strict=True)) / math.fsum(weights)
    duration = swap.fixed_leg_modified_duration(context)
    assert duration == pytest.approx(expected, rel=1e-14)
    assert duration == pytest.approx(2.9533, abs=1e-4)
    assert 2.0 <= duration <= 5.0
    assert swap.with_fixed_rate(0.0).fixed_leg_modified_duration(context) == duration
    flows = swap.fixed_leg_flows(context)
    assert len(flows) == len(swap.periods)
    assert flows[-1][1] == pytest.approx(30 * swap.fixed_rate * 364 / 360, rel=1e-15)
    with_notional = [*flows[:-1], (flows[-1][0], flows[-1][1] + swap.notional)]
    assert duration_of_flows(curve, AS_OF, with_notional) == pytest.approx(4.6952, abs=1e-4)
    annuity = swap.annuity(context)
    up = swap.annuity(context.with_parallel_shift(BASIS_POINT))
    down = swap.annuity(context.with_parallel_shift(-BASIS_POINT))
    third = math.fsum(m**3 * w for m, w in zip(times, weights, strict=True)) / annuity
    bound = third * BASIS_POINT**2 / 6 * math.exp(max(times) * BASIS_POINT)
    assert abs((down - up) / (2 * BASIS_POINT * annuity) - duration) <= bound
    expired = flat_context(0.03, day=D(2031, 1, 8))
    with pytest.raises(InstrumentError):
        swap.fixed_leg_modified_duration(expired)


# Repricing verification ---------------------------------------------------------------
#
# On the model curve the SOFR zero rate is linear in the Treasury node rates, so every
# discount factor is exp(-L(z)) with L(z) = z_S(m) m linear in z, gradient m w_k(m) for
# the linear-interpolation weights w_k(m) >= 0 that sum to one. At the as-of date every
# period is unstarted and the swap value is a sum of such terms:
#
#   V = sign N sum_i [P(s_i) P(pay_i) / P(e_i) - P(pay_i) - K alpha_i P(pay_i)].
#
# Along a node move u h the value is exactly sum_t c_t P_t exp(-a_t h), a_t = g_t . u, so
# the first-order term is -h sum c a P, the second-order term (h^2 / 2) sum c a^2 P, and
# the Taylor remainder after it is at most (h^3 / 6) sum |c| |a|^3 P exp(|a| h).


@dataclass(frozen=True)
class _Term:
    coefficient: float
    discount: float
    gradient: tuple[float, ...]


def _node_weights(maturity: float, nodes: tuple[float, ...]) -> list[float]:
    weights = [0.0] * len(nodes)
    if maturity <= nodes[0]:
        weights[0] = 1.0
    elif maturity >= nodes[-1]:
        weights[-1] = 1.0
    else:
        k = next(i for i in range(1, len(nodes)) if maturity < nodes[i])
        share = (maturity - nodes[k - 1]) / (nodes[k] - nodes[k - 1])
        weights[k - 1], weights[k] = 1.0 - share, share
    return weights


def _terms(swap: OvernightIndexSwap, context: ValuationContext) -> list[_Term]:
    nodes = context.state.node_maturities_years
    curve = context.sofr_curve()

    def leg(day: dt.date) -> tuple[float, list[float]]:
        m = (day - context.date).days / 365
        return curve.discount(m), [m * w for w in _node_weights(m, nodes)]

    terms: list[_Term] = []
    for period in swap.periods:
        assert context.date < period.start
        (ps, gs), (pe, ge), (pp, gp) = leg(period.start), leg(period.end), leg(period.payment)
        growth = tuple(a + c - b for a, b, c in zip(gs, ge, gp, strict=True))
        terms.append(_Term(swap.sign * swap.notional, ps * pp / pe, growth))
        fixed = 1.0 + swap.fixed_rate * period.accrual
        terms.append(_Term(-swap.sign * swap.notional * fixed, pp, tuple(gp)))
    return terms


@dataclass(frozen=True)
class _Taylor:
    first: float
    second: float
    remainder: float


def _taylor(terms: list[_Term], direction: tuple[float, ...], h: float) -> _Taylor:
    slopes = [math.fsum(g * u for g, u in zip(t.gradient, direction, strict=True)) for t in terms]
    return _Taylor(
        first=-h
        * math.fsum(t.coefficient * a * t.discount for t, a in zip(terms, slopes, strict=True)),
        second=h**2
        / 2
        * math.fsum(t.coefficient * a**2 * t.discount for t, a in zip(terms, slopes, strict=True)),
        remainder=h**3
        / 6
        * math.fsum(
            abs(t.coefficient * a**3) * t.discount * math.exp(abs(a) * h)
            for t, a in zip(terms, slopes, strict=True)
        ),
    )


ROUND_OFF = 1e-13
"""Floating-point allowance on differences of values of order 30, USD millions."""


def _unit(k: int) -> tuple[float, ...]:
    return tuple(1.0 if j == k else 0.0 for j in range(8))


def test_value_decomposition_reproduces_the_swap() -> None:
    """The exponential terms sum to the swap value, and their value along any node move
    is the full repricing: exact up to floating-point round-off."""
    swap = reference_swap()
    context = reference_context()
    terms = _terms(swap, context)
    assert math.fsum(t.coefficient * t.discount for t in terms) == pytest.approx(
        swap.value(context), abs=ROUND_OFF
    )
    move = (0.0003, -0.0002, 0.0001, 0.0004, -0.0001, 0.0002, 0.0005, -0.0003)
    exact = math.fsum(
        t.coefficient
        * t.discount
        * math.exp(-math.fsum(g * u for g, u in zip(t.gradient, move, strict=True)))
        for t in terms
    )
    assert swap.value(context.with_node_changes(move)) == pytest.approx(exact, abs=ROUND_OFF)


def test_node_sensitivities_match_full_repricing() -> None:
    """For each node, a one-basis-point rise repriced in full gives the reported node
    sensitivity, and it equals the first-order term plus the second-order term
    (h^2/2) Gamma_kk to within the third-order remainder (at most 6.1e-10, at the 5-year
    node). The second-order term is at most 3.3e-6 in size (2.5e-4 of the 5-year
    sensitivity of 0.0132), so a 1 bp bump is first-order accurate to that size. A fall of
    one basis point gives the negative of the rise up to twice the second-order term."""
    h = BASIS_POINT
    for swap in (reference_swap(), reference_swap().reversed()):
        context = reference_context()
        base = swap.value(context)
        terms = _terms(swap, context)
        reported = swap.node_sensitivities(context)
        for k in range(8):
            rates = list(context.state.node_rates)
            rates[k] += h
            bumped = context.with_state(dataclasses.replace(context.state, node_rates=tuple(rates)))
            repriced = swap.value(bumped) - base
            assert repriced == pytest.approx(reported[k], abs=ROUND_OFF)
            taylor = _taylor(terms, _unit(k), h)
            assert abs(repriced - taylor.first - taylor.second) <= taylor.remainder + ROUND_OFF
            assert abs(taylor.second) <= 4e-6
            down = swap.value(context.with_node_changes(tuple(-h * u for u in _unit(k)))) - base
            assert abs(down + repriced - 2 * taylor.second) <= 2 * taylor.remainder + ROUND_OFF
            assert abs(down + repriced) <= 2 * abs(taylor.second) + 2 * taylor.remainder + ROUND_OFF
        assert max(reported, key=abs) == reported[5]
        assert abs(reported[5]) == pytest.approx(0.0132, abs=1e-4)
        assert reported[7] == 0.0


def test_parallel_shift_against_node_sensitivities_and_annuity() -> None:
    """A parallel 1 bp shift, up and down, repriced in full.

    Against the sum of node sensitivities: the first-order terms are equal (the node
    weights of every maturity sum to one), so the repriced parallel change less the sum of
    node sensitivities is (h^2/2) (Gamma_par - sum_k Gamma_kk), the cross second-order
    terms. Tolerance: the absolute second-order terms (h^2/2) (|Gamma_par| + sum |Gamma_kk|)
    plus the third-order remainders: 6.8e-6 against a change of 0.0140 (5e-4 relative). The
    parallel second-order term is -3.4e-6 and the 5-year node's -3.2e-6, so the cross terms
    are about -1e-7; they are reproduced to within the remainders.

    Against N A 1 bp: V = N A(y) (K_par(y) - K) holds exactly, so with dK the repriced
    par-rate move, V(+-h) - N A_0 dK = N (A(+-h) - A_0) dK, a second-order term bounded by
    N A_0 D h e^(m h) |dK| with D the annuity-style duration (2.95 years) and m the last
    payment time, since A_0 - A(h) <= A_0 D h and A(-h) - A_0 <= A_0 D h e^(m h): 4.1e-6,
    3e-4 of N A_0 x 1 bp = 0.0138. A 1 bp parallel move of the continuously compounded
    ACT/365 zero rates moves the ACT/360 par rate by 1.018 bp (360/365 times the period
    growth factor), a first-order convention ratio, not an approximation error."""
    h = BASIS_POINT
    context = reference_context()
    for swap in (reference_swap(), reference_swap().reversed()):
        base = swap.value(context)
        terms = _terms(swap, context)
        nodes = swap.node_sensitivities(context)
        node_taylor = [_taylor(terms, _unit(k), h) for k in range(8)]
        parallel = _taylor(terms, (1.0,) * 8, h)
        cross = parallel.second - math.fsum(t.second for t in node_taylor)
        remainders = parallel.remainder + math.fsum(t.remainder for t in node_taylor)
        second_order = abs(parallel.second) + math.fsum(abs(t.second) for t in node_taylor)
        assert parallel.first == pytest.approx(math.fsum(t.first for t in node_taylor), rel=1e-12)
        assert second_order <= 1e-5
        annuity = swap.annuity(context)
        duration = swap.fixed_leg_modified_duration(context)
        last = (swap.final_payment_date - AS_OF).days / 365
        first_order = swap.notional * annuity * h
        assert first_order == pytest.approx(0.0138, abs=5e-5)
        for sign in (1.0, -1.0):
            shifted = context.with_parallel_shift(sign * h)
            change = swap.value(shifted) - base
            expected = sign * parallel.first + parallel.second
            assert abs(change - expected) <= parallel.remainder + ROUND_OFF
            node_sum = sign * math.fsum(nodes)
            assert abs(change - node_sum) <= second_order + remainders + ROUND_OFF
            if sign > 0:
                assert abs(change - node_sum - cross) <= remainders + ROUND_OFF
            par_move = swap.par_rate(shifted) - swap.par_rate(context)
            assert 1.0 < par_move / (sign * h) < 1.03
            direction = swap.sign * swap.notional * annuity * par_move
            gap = swap.notional * annuity * duration * h * math.exp(last * h) * abs(par_move)
            assert gap <= 5e-6
            assert abs(change - direction) <= gap + ROUND_OFF
            assert 1.0 < change / (swap.sign * sign * first_order) < 1.03


def test_matured_swap_has_no_value() -> None:
    swap = reference_swap()
    context = flat_context(0.03, day=D(2031, 1, 8))
    assert swap.value(context) == 0.0
    with pytest.raises(InstrumentError):
        swap.par_rate(context)
