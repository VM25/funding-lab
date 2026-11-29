"""Treasury note: schedule, accrued interest, dirty value, coupons, proceeds, par coupon,
and coupon dates that are not business days."""

import dataclasses
import datetime as dt
import math

import pytest
import QuantLib as ql  # noqa: N813
from hypothesis import given, settings
from hypothesis import strategies as st
from instruments_testing import (
    as_of_state,
    calendar,
    flat_context,
    reference_config,
    reference_context,
    reference_portfolio,
)

from marginbound.config.schema import BusinessDayConvention
from marginbound.instruments.context import BASIS_POINT, InstrumentError
from marginbound.instruments.treasury import TreasuryNote, par_coupon, round_down_coupon
from marginbound.market.calendar import BusinessCalendar, simulation_grid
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


# Coupon dates that are not business days ---------------------------------------------


@dataclasses.dataclass(frozen=True)
class AdjustedCoupon:
    """A note whose 2026 coupon falls on a non-business day, with hand-counted days.

    ``cum`` is the last business day before the coupon date, ``pay`` the payment date and
    ``after`` the business day after it; ``days_*`` are calendar days of the ACT/ACT counts.
    """

    name: str
    note: TreasuryNote
    coupon: dt.date
    cum: dt.date
    pay: dt.date
    after: dt.date
    days_to_cum: int
    days_in_previous_period: int
    days_to_pay: int
    days_to_after: int
    days_in_next_period: int


ADJUSTED = (
    AdjustedCoupon(
        "saturday",
        TreasuryNote("SAT", D(2031, 1, 17), 0.04),
        coupon=D(2026, 1, 17),
        cum=D(2026, 1, 16),
        pay=D(2026, 1, 20),
        after=D(2026, 1, 21),
        days_to_cum=183,
        days_in_previous_period=184,
        days_to_pay=3,
        days_to_after=4,
        days_in_next_period=181,
    ),
    AdjustedCoupon(
        "sunday",
        TreasuryNote("SUN", D(2030, 2, 1), 0.045),
        coupon=D(2026, 2, 1),
        cum=D(2026, 1, 30),
        pay=D(2026, 2, 2),
        after=D(2026, 2, 3),
        days_to_cum=182,
        days_in_previous_period=184,
        days_to_pay=1,
        days_to_after=2,
        days_in_next_period=181,
    ),
    AdjustedCoupon(
        "holiday",
        TreasuryNote("HOL", D(2032, 2, 16), 0.0375),
        coupon=D(2026, 2, 16),
        cum=D(2026, 2, 13),
        pay=D(2026, 2, 17),
        after=D(2026, 2, 18),
        days_to_cum=181,
        days_in_previous_period=184,
        days_to_pay=1,
        days_to_after=2,
        days_in_next_period=181,
    ),
)
ADJUSTED_IDS = [case.name for case in ADJUSTED]
FLAT_RATE = 0.035


@pytest.mark.parametrize("case", ADJUSTED, ids=ADJUSTED_IDS)
def test_non_business_coupon_date_payment_amount_and_accrual(case: AdjustedCoupon) -> None:
    """Paid on the following business day at 100 c / 2, no extra interest; accrued interest
    is ACT/ACT on unadjusted dates and restarts at zero on the coupon date:

    cum day:  (100 c / 2) days_to_cum / days_in_previous_period;
    payment:  (100 c / 2) days_to_pay / days_in_next_period;
    day after: (100 c / 2) days_to_after / days_in_next_period."""
    note, cal = case.note, calendar()
    regular = 100.0 * note.coupon_rate / 2.0
    assert not cal.is_business_day(case.coupon)
    assert TreasuryNote.payment_date(case.coupon, cal) == case.pay
    assert TreasuryNote.last_cum_coupon_date(case.coupon, cal) == case.cum
    assert cal.next_business_day(case.pay) == case.after
    assert note.coupon_date_paid_on(case.pay, cal) == case.coupon
    assert note.coupon_date_paid_on(case.coupon, cal) is None
    assert note.coupon_on(case.pay, cal) == regular
    assert note.coupon_on(case.coupon, cal) == 0.0
    assert note.coupon_on(case.cum, cal) == 0.0
    assert note.coupon_on(case.after, cal) == 0.0
    expected = {
        case.cum: regular * case.days_to_cum / case.days_in_previous_period,
        case.coupon: 0.0,
        case.pay: regular * case.days_to_pay / case.days_in_next_period,
        case.after: regular * case.days_to_after / case.days_in_next_period,
    }
    for day, accrued in expected.items():
        assert note.accrued_interest_at(day) == pytest.approx(accrued, abs=1e-12)
        context = flat_context(FLAT_RATE, day=day)
        assert note.accrued_interest(context) == pytest.approx(accrued, abs=1e-12)


def _discount(start: dt.date, end: dt.date) -> float:
    return math.exp(-FLAT_RATE * (end - start).days / 365.0)


@pytest.mark.parametrize("case", ADJUSTED, ids=ADJUSTED_IDS)
def test_prices_agree_and_dirty_price_is_continuous_across_the_window(
    case: AdjustedCoupon,
) -> None:
    """Every calendar day from ten days before the coupon date to ten days after payment,
    on a flat 3.5% curve (``P(t, x) = exp(-0.035 (x - t) / 365)``):

    * clean = dirty - accrued;
    * the coupon is in the dirty price, at ``(100 c / 2) P(t, pay)``, before the coupon date
      and is a receivable at face ``100 c / 2`` from the coupon date to payment;
    * with no payment leaving, dirty(t + 1) = dirty(t) exp(0.035 / 365); on the coupon date
      dirty(U) = (dirty(U - 1) - (100 c / 2) P(U - 1, pay)) exp(0.035 / 365): the only drop
      is the coupon itself, and nothing moves on the payment date;
    * clean price, and dirty price plus receivable plus coupons paid, never jump."""
    note = case.note
    regular = 100.0 * note.coupon_rate / 2.0
    first = case.coupon - dt.timedelta(days=10)
    last = case.pay + dt.timedelta(days=10)
    day, previous = first, None
    growth = math.exp(FLAT_RATE / 365.0)
    paid = 0.0
    while day <= last:
        context = flat_context(FLAT_RATE, day=day)
        dirty, clean = note.dirty_price(context), note.clean_price(context)
        accrued = note.accrued_interest(context)
        assert clean == pytest.approx(dirty - accrued, abs=1e-12)
        flows = dict(note.cash_flows(context))
        receivables = note.coupon_receivables(context)
        if day < case.coupon:
            assert flows[case.pay] == regular
            assert receivables == ()
            assert note.coupon_value(context, case.pay) == pytest.approx(
                regular * _discount(day, case.pay), abs=1e-12
            )
        elif day < case.pay:
            assert case.pay not in flows
            assert receivables == ((case.pay, regular),)
            assert note.coupon_value(context, case.pay) == regular
        else:
            assert case.pay not in flows
            assert receivables == ()
        if day >= case.pay:
            paid = regular
        total = dirty + math.fsum(amount for _, amount in receivables) + paid
        if previous is not None:
            before, before_clean, before_total = previous
            if day == case.coupon:
                ex = regular * _discount(day - dt.timedelta(days=1), case.pay)
                assert dirty == pytest.approx((before - ex) * growth, abs=1e-12)
            else:
                assert dirty == pytest.approx(before * growth, abs=1e-12)
            assert abs(clean - before_clean) < 0.02
            assert abs(total - before_total) < 0.02
        previous = (dirty, clean, total)
        day += dt.timedelta(days=1)


@pytest.mark.parametrize("case", ADJUSTED, ids=ADJUSTED_IDS)
def test_sale_across_a_non_business_coupon_date(case: AdjustedCoupon) -> None:
    """Sale executed at the close of the business day before the cum day, flat 3.5% curve.

    Settling before the coupon date the buyer takes the coupon: proceeds are the dirty
    price. Settling on or after the coupon date the seller keeps it, worth
    ``(100 c / 2) P(t, pay)`` at the close: proceeds = dirty - that value. In every case
    proceeds = P(t, s) (clean(s) + accrued(s)), with accrued(s) counted from the previous
    coupon date before the coupon date and from the coupon date on or after it."""
    note, cal = case.note, calendar()
    regular = 100.0 * note.coupon_rate / 2.0
    execution = cal.previous_business_day(case.cum)
    context = flat_context(FLAT_RATE, day=execution)
    dirty = note.dirty_price(context)
    accrued = {
        case.cum: regular * case.days_to_cum / case.days_in_previous_period,
        case.coupon: 0.0,
        case.pay: regular * case.days_to_pay / case.days_in_next_period,
    }
    for settlement, accrued_at_settlement in accrued.items():
        retained = note.coupons_retained_on_sale(context, settlement)
        proceeds = note.ex_coupon_proceeds(context, settlement)
        if settlement < case.coupon:
            assert retained == ()
            assert proceeds == dirty
        else:
            value = regular * _discount(execution, case.pay)
            ((payment, kept),) = retained
            assert payment == case.pay
            assert kept == pytest.approx(value, abs=1e-12)
            assert proceeds == pytest.approx(dirty - value, abs=1e-12)
        forward = flat_context(FLAT_RATE, day=settlement)
        assert note.accrued_interest(forward) == pytest.approx(accrued_at_settlement, abs=1e-12)
        invoice = note.clean_price(forward) + accrued_at_settlement
        assert proceeds == pytest.approx(_discount(execution, settlement) * invoice, abs=1e-12)
    on_payment = flat_context(FLAT_RATE, day=case.pay)
    after = note.coupons_retained_on_sale(on_payment, case.after)
    assert after == ()
    assert note.ex_coupon_proceeds(on_payment, case.after) == note.dirty_price(on_payment)


def _bespoke_quantlib_calendar() -> ql.Calendar:
    cal = ql.BespokeCalendar("model-business-days")
    cal.addWeekend(ql.Saturday)
    cal.addWeekend(ql.Sunday)
    model = calendar()
    probe = D(2024, 1, 1)
    while probe <= D(2033, 12, 31):
        if probe.weekday() < 5 and not model.is_business_day(probe):
            cal.addHoliday(_qdate(probe))
        probe += dt.timedelta(days=1)
    return cal


def _qdate(day: dt.date) -> ql.Date:
    return ql.Date(day.day, day.month, day.year)


def _quantlib_bond(note: TreasuryNote, ex_coupon_days: int = 0) -> ql.FixedRateBond:
    """QuantLib fixed-rate bond: unadjusted backward schedule, following payment."""
    qcal = _bespoke_quantlib_calendar()
    schedule = ql.Schedule(
        _qdate(note.previous_coupon_date(D(2025, 1, 1))),
        _qdate(note.maturity),
        ql.Period(6, ql.Months),
        qcal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    day_count = ql.ActualActual(ql.ActualActual.ISMA, schedule)
    if ex_coupon_days == 0:
        return ql.FixedRateBond(
            0, 100.0, schedule, [note.coupon_rate], day_count, ql.Following, 100.0, ql.Date(), qcal
        )
    return ql.FixedRateBond(
        0,
        100.0,
        schedule,
        [note.coupon_rate],
        day_count,
        ql.Following,
        100.0,
        ql.Date(),
        qcal,
        ql.Period(ex_coupon_days, ql.Days),
        ql.NullCalendar(),
        ql.Unadjusted,
        False,
    )


@pytest.mark.parametrize("case", ADJUSTED, ids=ADJUSTED_IDS)
def test_non_business_coupon_against_quantlib(case: AdjustedCoupon) -> None:
    """QuantLib ``FixedRateBond`` on the model's business days: accrual end dates are the
    unadjusted coupon dates, payment dates the following business day, amounts unchanged,
    and accrued interest equal on every business day of the window. QuantLib has no
    ex-coupon period by default, so on the coupon date it still accrues the full coupon;
    with an ex-coupon period ending on the coupon date it gives zero there, as the model
    does."""
    note, cal = case.note, calendar()
    ql.Settings.instance().evaluationDate = _qdate(D(2025, 12, 31))
    bond = _quantlib_bond(note)
    coupons = [ql.as_coupon(flow) for flow in bond.cashflows() if ql.as_coupon(flow) is not None]
    horizon = D(2027, 12, 31)
    model = [c for c in note.coupon_dates_after(D(2025, 12, 31)) if c <= horizon]
    reference = [c for c in coupons if _qdate(D(2025, 12, 31)) < c.accrualEndDate()]
    reference = [c for c in reference if c.accrualEndDate() <= _qdate(horizon)]
    assert [c.accrualEndDate() for c in reference] == [_qdate(c) for c in model]
    assert [c.date() for c in reference] == [_qdate(note.payment_date(c, cal)) for c in model]
    for coupon in reference:
        assert coupon.amount() == pytest.approx(note.coupon_amount, abs=1e-12)
    day = cal.previous_business_day(case.cum - dt.timedelta(days=10))
    while day <= case.pay + dt.timedelta(days=15):
        if cal.is_business_day(day):
            expected = bond.accruedAmount(_qdate(day))
            assert note.accrued_interest_at(day) == pytest.approx(expected, abs=1e-12)
        day += dt.timedelta(days=1)
    assert bond.accruedAmount(_qdate(case.coupon)) == pytest.approx(note.coupon_amount, abs=1e-12)
    ex_coupon = _quantlib_bond(note, (case.pay - case.coupon).days)
    assert ex_coupon.accruedAmount(_qdate(case.coupon)) == pytest.approx(0.0, abs=1e-12)
    assert note.accrued_interest_at(case.coupon) == 0.0
    for day in (case.cum, case.pay, case.after):
        expected = ex_coupon.accruedAmount(_qdate(day))
        assert note.accrued_interest_at(day) == pytest.approx(expected, abs=1e-12)


HOLIDAY_WINDOW = (D(2026, 1, 1), D(2026, 12, 31))
WEEKDAYS_2026 = [
    D(2026, 1, 1) + dt.timedelta(days=offset)
    for offset in range(365)
    if (D(2026, 1, 1) + dt.timedelta(days=offset)).weekday() < 5
]


def _coupon_income(note: TreasuryNote, start: dt.date, end: dt.date) -> float:
    """``sum (100 c / 2) |(start, end] & (U_i, U_i+1]| / |(U_i, U_i+1]|`` over periods."""
    total = []
    period_end = note.next_coupon_date(start)
    period_start = note.previous_coupon_date(start)
    while period_start < end:
        overlap = (min(end, period_end) - max(start, period_start)).days
        length = (period_end - period_start).days
        total.append(note.coupon_amount * overlap / length)
        period_start, period_end = period_end, note.next_coupon_date(period_end)
    return math.fsum(total)


@given(
    month=st.integers(min_value=1, max_value=6),
    day_of_month=st.integers(min_value=1, max_value=28),
    year=st.integers(min_value=2028, max_value=2034),
    coupon_rate=st.floats(min_value=0.0, max_value=0.08, allow_nan=False),
    holidays=st.sets(st.sampled_from(WEEKDAYS_2026), max_size=30),
    start=st.integers(min_value=0, max_value=200),
    length=st.integers(min_value=1, max_value=150),
)
@settings(max_examples=200, deadline=None)
def test_coupons_received_plus_change_in_accrued_is_coupon_income(
    month: int,
    day_of_month: int,
    year: int,
    coupon_rate: float,
    holidays: set[dt.date],
    start: int,
    length: int,
) -> None:
    """Between business days t1 < t2, coupons paid in (t1, t2] plus accrued(t2) -
    accrued(t1) equal the coupon income of the window, whatever the coupon dates and the
    holidays: income ``= sum (100 c / 2) overlap / period length`` on unadjusted periods."""
    note = TreasuryNote("R", D(year, month, day_of_month), coupon_rate)
    cal = BusinessCalendar(frozenset(holidays), *HOLIDAY_WINDOW)
    first = cal.adjust(
        HOLIDAY_WINDOW[0] + dt.timedelta(days=start), BusinessDayConvention.FOLLOWING
    )
    last = cal.adjust(first + dt.timedelta(days=length), BusinessDayConvention.FOLLOWING)
    received = []
    day = first + dt.timedelta(days=1)
    while day <= last:
        if cal.is_business_day(day):
            received.append(note.coupon_on(day, cal))
        else:
            assert note.coupon_on(day, cal) == 0.0
        day += dt.timedelta(days=1)
    change = note.accrued_interest_at(last) - note.accrued_interest_at(first)
    income = _coupon_income(note, first, last)
    assert math.fsum(received) + change == pytest.approx(income, abs=1e-12)
