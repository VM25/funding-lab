"""A Treasury coupon whose unadjusted date is not a business day, through the opening and a
full path run.

T5 matures on Friday 2031-01-17, so its 2026 coupon date, 17 January, is a Saturday; the
Sunday and the 19 January holiday follow. The configuration lists the payment on Tuesday 20
January (day 12). The fund opens at the calibrated as-of inputs and runs the flat path with
no components and a policy that holds.
"""

from __future__ import annotations

import datetime as dt
import math

import pytest
from simulation_testing import TOLERANCE, reference_config, reference_parameters

from marginbound.config.schema import BusinessDayConvention, FundConfig, TreasuryLine
from marginbound.institution.accounts import AttributionCategory
from marginbound.institution.opening import open_institution
from marginbound.instruments.context import OvernightFixings, ValuationContext
from marginbound.instruments.treasury import PRICE_BASIS, par_coupon, round_down_coupon
from marginbound.market.calendar import BusinessCalendar
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.state import MarketState, flat_path
from marginbound.simulation import HoldPolicy, PathStatus, run_path

MATURITY = dt.date(2031, 1, 17)
COUPON_DATE = dt.date(2026, 1, 17)
PAYMENT_DATE = dt.date(2026, 1, 20)
PAYMENT_DAY = 12


def _config() -> FundConfig:
    data = reference_config().model_dump(mode="json")
    (line,) = [item for item in data["treasuries"] if item["line_id"] == "T5"]
    line["maturity"] = MATURITY.isoformat()
    line["description"] = f"Treasury note maturing {MATURITY.isoformat()}"
    line["coupon_month_days"] = ["01-17", "07-17"]
    line["coupon_payments"] = [{"date": PAYMENT_DATE.isoformat(), "day": PAYMENT_DAY}]
    return FundConfig.model_validate(data)


def _unadjusted_coupons(line: TreasuryLine, after: dt.date) -> list[dt.date]:
    """Coupon dates of the line's configured month-days, strictly after ``after``."""
    return sorted(
        date
        for year in range(after.year, line.maturity.year + 1)
        for month, day in line.coupon_month_pairs
        if after < (date := dt.date(year, month, day)) <= line.maturity
    )


def _hand_dirty(
    line: TreasuryLine, rate: float, market: MarketState, calendar: BusinessCalendar
) -> float:
    """``sum (100 c / 2) P_T(t, pay_i) + 100 P_T(t, pay_maturity)`` over the coupons with an
    unadjusted date after ``t``, each paid on the following business day; per 100 face."""
    curve, terms = market.treasury_curve(), []
    for coupon in _unadjusted_coupons(line, market.date):
        amount = PRICE_BASIS * rate / 2.0 + (PRICE_BASIS if coupon == line.maturity else 0.0)
        payment = calendar.adjust(coupon, BusinessDayConvention.FOLLOWING)
        terms.append(amount * curve.discount_between(market.date, payment))
    return math.fsum(terms)


def test_weekend_coupon_opens_and_pays_on_the_following_business_day() -> None:
    """Free cash rises by ``F c / 2`` on 20 January and on no other day; each day's NAV
    change equals the carry recomputed from the hand Treasury prices, the index change on
    the equity units and the trade values at the two closing markets, so NAV does not jump
    at the coupon date or at payment. Tolerance 1e-9."""
    config, parameters = _config(), reference_parameters()
    opened = open_institution(config, parameters)
    state = opened.state
    calendar = BusinessCalendar.from_time_settings(config.time)
    spread = sofr_spread_from_parameters(parameters)
    assert not calendar.is_business_day(COUPON_DATE)
    assert state.grid.date_of(PAYMENT_DAY) == PAYMENT_DATE
    path = flat_path(state.market_state, state.grid)
    as_of = ValuationContext(path[0], spread, calendar)
    notes = {line.line_id: line for line in config.treasuries}
    rates = {
        line_id: round_down_coupon(par_coupon(line_id, line.maturity, as_of))
        for line_id, line in notes.items()
    }
    for note in state.portfolio.notes:
        assert note.coupon_rate == rates[note.line_id]
    faces = {
        line_id: line.opening_market_value
        / (_hand_dirty(line, rates[line_id], path[0], calendar) / PRICE_BASIS)
        for line_id, line in notes.items()
    }
    coupon_cash = faces["T5"] * rates["T5"] / 2.0
    trades = state.portfolio.trades
    nav = state.nav()
    record = run_path(opened, path, HoldPolicy())
    assert record.status is PathStatus.VALID
    assert record.reconciliation_violations == 0
    assert [daily.day for daily in record.daily] == list(range(1, config.time.horizon_days + 1))
    for daily in record.daily:
        day = daily.day
        before, after = path[day - 1], path[day]
        cash = config.opening_cash + (coupon_cash if day >= PAYMENT_DAY else 0.0)
        assert daily.free_cash == pytest.approx(cash, abs=TOLERANCE)
        terms = []
        for line_id, line in notes.items():
            paid = (
                PRICE_BASIS * rates[line_id] / 2.0
                if line_id == "T5" and after.date == PAYMENT_DATE
                else 0.0
            )
            change = (
                _hand_dirty(line, rates[line_id], after, calendar)
                + paid
                - _hand_dirty(line, rates[line_id], before, calendar)
            )
            terms.append(faces[line_id] * change / PRICE_BASIS)
        units = config.equity.opening_market_value / config.equity.index_level
        terms.append(units * (after.equity_index - before.equity_index))
        contexts = [
            ValuationContext(market, spread, calendar, OvernightFixings.from_states(path[: d + 1]))
            for d, market in ((day - 1, before), (day, after))
        ]
        terms.extend(trade.value(contexts[1]) - trade.value(contexts[0]) for trade in trades)
        carry = math.fsum(terms)
        assert daily.nav - nav == pytest.approx(carry, abs=TOLERANCE)
        coupons = daily.attribution[AttributionCategory.COUPONS]
        assert coupons == pytest.approx(coupon_cash if day == PAYMENT_DAY else 0.0, abs=TOLERANCE)
        nav = daily.nav
    (coupon,) = state.coupon_records()
    assert (coupon.line_id, coupon.coupon_date, coupon.payment_date) == (
        "T5",
        COUPON_DATE,
        PAYMENT_DATE,
    )
