"""External benchmark: QuantLib values of the swap, forward and notes on identical curves.

The swap's parallel-shift repricing and its annuity-style fixed-leg duration are also
reproduced with QuantLib.

QuantLib dates its curve nodes; the 0.25- and 0.5-year nodes are not whole days at
Actual/365 (91.25 and 182.5 days). The benchmark curve therefore has a node on every
calendar day from the valuation date, each carrying the zero rate given by QuantLib's
own linear interpolation of the model nodes in continuously compounded zero rate against
Actual/365 time, flat outside the first and last node. Every payment falls on a whole
day, where QuantLib's daily curve returns exactly that interpolated rate. The SOFR curve
is the same construction on the SOFR node rates z(m) + s(m): the spread's knots are
Treasury nodes, so the SOFR zero rate is linear between those nodes.

Schedules, calendars, accruals, compounding and discounting are QuantLib's own: the swap
is an ``OvernightIndexedSwap`` with the bespoke business calendar; the note a
``FixedRateBond`` with an unadjusted backward schedule and following payment adjustment;
the forward is valued as a European call less a European put at the strike (put-call
parity under QuantLib's Black-Scholes engine, no dividend yield on the total-return
index).
"""

import datetime as dt
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

import pytest
import QuantLib as ql  # noqa: N813
from instruments_testing import (
    as_of_state,
    calendar,
    reference_context,
    reference_portfolio,
)

from marginbound.instruments.context import OvernightFixings, ValuationContext
from marginbound.instruments.forward import EquityForward
from marginbound.instruments.swap import OvernightIndexSwap
from marginbound.instruments.treasury import TreasuryNote
from marginbound.market.state import MarketState

D = dt.date
R_ON = 0.03685
CURVE_DAYS = 4200
"""Calendar days covered by the daily benchmark curve, beyond the last payment."""
SWAP_ABSOLUTE = 1e-10
"""Swap and forward tolerance per unit of notional."""
VALUE_RELATIVE = 1e-8
"""Swap and forward tolerance relative to the benchmark value."""
PAR_RATE_TOLERANCE = 1e-10
NOTE_PRICE_TOLERANCE = 1e-6
"""Per 100 face."""
SHORT_NODES = 4
"""Nodes 0.25, 0.5, 1 and 2 years move down in the twist; 3, 5, 7 and 10 years move up."""


def qdate(day: dt.date) -> ql.Date:
    return ql.Date(day.day, day.month, day.year)


@cache
def bespoke_calendar() -> ql.Calendar:
    """QuantLib calendar with the model calendar's weekends and holidays, 2025 to 2036."""
    cal = ql.BespokeCalendar("model-business-days")
    cal.addWeekend(ql.Saturday)
    cal.addWeekend(ql.Sunday)
    model = calendar()
    probe = D(2025, 1, 1)
    while probe <= D(2036, 12, 31):
        if probe.weekday() < 5 and not model.is_business_day(probe):
            cal.addHoliday(qdate(probe))
        probe += dt.timedelta(days=1)
    return cal


def daily_curve(
    valuation: dt.date, nodes: tuple[float, ...], rates: tuple[float, ...]
) -> ql.YieldTermStructureHandle:
    """Zero curve with a node every day, rates from QuantLib's linear interpolation."""
    interpolation = ql.LinearInterpolation(list(nodes), list(rates))
    base = qdate(valuation)
    dates = []
    zeros = []
    for k in range(CURVE_DAYS + 1):
        years = min(max(k / 365.0, nodes[0]), nodes[-1])
        dates.append(base + k)
        zeros.append(interpolation(years))
    curve = ql.ZeroCurve(
        dates, zeros, ql.Actual365Fixed(), ql.NullCalendar(), ql.Linear(), ql.Continuous
    )
    return ql.YieldTermStructureHandle(curve)


@dataclass(frozen=True)
class Case:
    name: str
    context: ValuationContext

    @property
    def state(self) -> MarketState:
        return self.context.state

    def treasury_handle(self) -> ql.YieldTermStructureHandle:
        state = self.state
        return daily_curve(state.date, state.node_maturities_years, state.node_rates)

    def sofr_handle(self) -> ql.YieldTermStructureHandle:
        state = self.state
        sofr = self.context.sofr_curve().as_zero_curve()
        return daily_curve(state.date, sofr.maturities_years, sofr.zero_rates)


def cases() -> Iterator[Case]:
    base = reference_context()
    yield Case("inception", base)
    yield Case("parallel_up_100bp", base.with_parallel_shift(0.01))
    yield Case("parallel_down_100bp", base.with_parallel_shift(-0.01))
    twist = (-0.005,) * SHORT_NODES + (0.005,) * (8 - SHORT_NODES)
    yield Case("twist", base.with_node_changes(twist))
    cal = calendar()
    inside = D(2026, 1, 30)
    fixings = OvernightFixings.constant(R_ON, D(2026, 1, 5), D(2026, 1, 29), cal)
    state = MarketState(
        date=inside,
        day=20,
        node_rates=as_of_state().node_rates,
        equity_index=100.0 * 1.02,
        base_overnight_rate=R_ON,
    )
    yield Case(
        "inside_first_swap_period",
        ValuationContext(state, base.spread, cal, fixings),
    )
    day30 = D(2026, 2, 13)
    fixings30 = OvernightFixings.constant(R_ON, D(2026, 1, 5), D(2026, 2, 12), cal)
    moved = MarketState(
        date=day30,
        day=30,
        node_rates=tuple(r + 0.002 for r in as_of_state().node_rates),
        equity_index=108.0,
        base_overnight_rate=R_ON,
    )
    yield Case(
        "forward_30_days_on_index_moved", ValuationContext(moved, base.spread, cal, fixings30)
    )


CASES = tuple(cases())
CASE_IDS = [case.name for case in CASES]


def ql_swap(swap: OvernightIndexSwap, case: Case) -> ql.OvernightIndexedSwap:
    ql.Settings.instance().evaluationDate = qdate(case.state.date)
    handle = case.sofr_handle()
    cal = bespoke_calendar()
    index = ql.OvernightIndex("SOFR-model", 0, ql.USDCurrency(), cal, ql.Actual360(), handle)
    for day, rate in case.context.fixings.rates.items():
        index.addFixing(qdate(day), rate, True)
    schedule = ql.Schedule(
        qdate(D(2026, 1, 5)),
        qdate(D(2031, 1, 5)),
        ql.Period(1, ql.Years),
        cal,
        ql.ModifiedFollowing,
        ql.ModifiedFollowing,
        ql.DateGeneration.Forward,
        False,
    )
    kind = ql.Swap.Payer if swap.sign > 0 else ql.Swap.Receiver
    instrument = ql.OvernightIndexedSwap(
        kind,
        swap.notional,
        schedule,
        swap.fixed_rate,
        ql.Actual360(),
        index,
        0.0,
        2,
        ql.ModifiedFollowing,
        cal,
    )
    instrument.setPricingEngine(ql.DiscountingSwapEngine(handle))
    return instrument


def ql_note_dirty(note: TreasuryNote, case: Case) -> float:
    ql.Settings.instance().evaluationDate = qdate(case.state.date)
    first = note.previous_coupon_date(D(2025, 12, 31) - dt.timedelta(days=200))
    month_end = (note.maturity + dt.timedelta(days=1)).day == 1
    schedule = ql.Schedule(
        qdate(first),
        qdate(note.maturity),
        ql.Period(6, ql.Months),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        month_end,
    )
    bond = ql.FixedRateBond(
        0,
        100.0,
        schedule,
        [note.coupon_rate],
        ql.ActualActual(ql.ActualActual.ISMA, schedule),
        ql.Following,
        100.0,
        qdate(first),
        bespoke_calendar(),
    )
    bond.setPricingEngine(ql.DiscountingBondEngine(case.treasury_handle()))
    dirty: float = bond.dirtyPrice()
    return dirty


def ql_forward_value(forward: EquityForward, case: Case) -> float:
    ql.Settings.instance().evaluationDate = qdate(case.state.date)
    expiry = qdate(forward.settlement_date)
    spot = ql.QuoteHandle(ql.SimpleQuote(case.state.equity_index))
    dividends = ql.YieldTermStructureHandle(
        ql.FlatForward(qdate(case.state.date), 0.0, ql.Actual365Fixed())
    )
    volatility = ql.BlackVolTermStructureHandle(
        ql.BlackConstantVol(qdate(case.state.date), ql.NullCalendar(), 0.2, ql.Actual365Fixed())
    )
    process = ql.BlackScholesMertonProcess(spot, dividends, case.sofr_handle(), volatility)
    engine = ql.AnalyticEuropeanEngine(process)
    prices: list[float] = []
    for option_type in (ql.Option.Call, ql.Option.Put):
        option = ql.EuropeanOption(
            ql.PlainVanillaPayoff(option_type, forward.strike), ql.EuropeanExercise(expiry)
        )
        option.setPricingEngine(engine)
        prices.append(option.NPV())
    return forward.sign * forward.units * (prices[0] - prices[1])


def _value_tolerance(notional: float, reference: float) -> float:
    return SWAP_ABSOLUTE * notional + VALUE_RELATIVE * abs(reference)


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_swap_against_quantlib(case: Case) -> None:
    for swap in (reference_portfolio().swaps[0], reference_portfolio().swaps[0].reversed()):
        instrument = ql_swap(swap, case)
        reference = instrument.NPV()
        value = swap.value(case.context)
        tolerance = _value_tolerance(swap.notional, reference)
        assert abs(value - reference) <= tolerance
        par = swap.par_rate(case.context)
        assert abs(par - instrument.fairRate()) <= PAR_RATE_TOLERANCE
    fixed = [ql.as_coupon(c).date() for c in instrument.fixedLeg()]
    assert fixed == [qdate(p.payment) for p in swap.periods]


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_forward_against_quantlib(case: Case) -> None:
    for forward in reference_portfolio().forwards:
        for trade in (forward, forward.reversed()):
            reference = ql_forward_value(trade, case)
            value = trade.value(case.context)
            tolerance = _value_tolerance(trade.notional, reference)
            assert abs(value - reference) <= tolerance


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_note_dirty_price_against_quantlib(case: Case) -> None:
    for note in reference_portfolio().notes:
        reference = ql_note_dirty(note, case)
        value = note.dirty_price(case.context)
        assert abs(value - reference) <= NOTE_PRICE_TOLERANCE


def test_inception_par_rate_matches_quantlib() -> None:
    swap = reference_portfolio().swaps[0]
    instrument = ql_swap(swap, CASES[0])
    assert abs(swap.fixed_rate - instrument.fairRate()) <= PAR_RATE_TOLERANCE
    assert abs(instrument.NPV()) <= SWAP_ABSOLUTE * swap.notional


def test_payment_dates_match_quantlib_government_bond_calendar() -> None:
    """Swap and note dates against QuantLib's own US government bond holiday rules.

    The valuation benchmarks above use a calendar built from the model's business days;
    this case checks those dates against an independent holiday source.
    """
    external = ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    swap = reference_portfolio().swaps[0]
    schedule = ql.Schedule(
        qdate(D(2026, 1, 5)),
        qdate(D(2031, 1, 5)),
        ql.Period(1, ql.Years),
        external,
        ql.ModifiedFollowing,
        ql.ModifiedFollowing,
        ql.DateGeneration.Forward,
        False,
    )
    ends = list(schedule)[1:]
    assert ends == [qdate(p.end) for p in swap.periods]
    payments = [external.advance(end, 2, ql.Days, ql.ModifiedFollowing) for end in ends]
    assert payments == [qdate(p.payment) for p in swap.periods]
    model = calendar()
    for note in reference_portfolio().notes:
        for coupon in note.coupon_dates_after(D(2025, 12, 31)):
            expected = external.adjust(qdate(coupon), ql.Following)
            assert qdate(note.payment_date(coupon, model)) == expected


def test_parallel_basis_point_repricing_matches_quantlib() -> None:
    """Full repricing under a parallel 1 bp shift of the zero curve, up and down, against
    QuantLib repricing the same swap on the same shifted curves.

    Each value agrees with QuantLib's within the value tolerance, so each value change
    agrees within the sum of the tolerances of the two values it differences. The annuity
    agrees with QuantLib's fixed-leg BPS over notional times 1 bp, and QuantLib's central
    difference -(A(+h) - A(-h)) / (2 h A_0) reproduces the annuity-style fixed-leg duration
    to its O(h^2) term, (h^2 / 6) sum m^3 alpha P / A_0 (below 2e-7 years; the measured
    gap is 7.3e-8). The 1e-10 allowance covers round-off: the annuities agree to 1e-14
    relative, which the central difference divides by 2 h."""
    h = 1e-4
    base = reference_context()
    for swap in (reference_portfolio().swaps[0], reference_portfolio().swaps[0].reversed()):
        reference = ql_swap(swap, Case("base", base)).NPV()
        value = swap.value(base)
        base_tolerance = _value_tolerance(swap.notional, reference)
        annuities: dict[float, float] = {}
        for sign in (1.0, -1.0):
            shifted = base.with_parallel_shift(sign * h)
            instrument = ql_swap(swap, Case("shifted", shifted))
            ql_change = instrument.NPV() - reference
            change = swap.value(shifted) - value
            tolerance = base_tolerance + _value_tolerance(swap.notional, instrument.NPV())
            assert abs(change - ql_change) <= tolerance
            assert sign * swap.sign * ql_change > 0.0
            annuity = abs(instrument.fixedLegBPS()) / (swap.notional * h)
            assert annuity == pytest.approx(swap.annuity(shifted), rel=1e-14)
            annuities[sign] = annuity
        instrument = ql_swap(swap, Case("base", base))
        annuity = abs(instrument.fixedLegBPS()) / (swap.notional * h)
        duration = swap.fixed_leg_modified_duration(base)
        curve = base.sofr_curve()
        third = sum(
            ((p.payment - base.date).days / 365) ** 3
            * p.accrual
            * curve.discount_between(base.date, p.payment)
            for p in swap.periods
        )
        bound = h**2 / 6 * third / annuity * 1.001
        assert bound < 2e-7
        central = (annuities[-1.0] - annuities[1.0]) / (2 * h * annuity)
        assert abs(central - duration) <= bound + 1e-10
