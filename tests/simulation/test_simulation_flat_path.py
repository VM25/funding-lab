"""Thirty days on the flat path in the reference setting with the hold policy.

The expected values are recomputed from the configuration, the calibrated as-of inputs and
instruments built afresh from them, never from the state or the market path under test.
With ``q_i`` the opening face of note ``i`` (its opening market value over its as-of dirty
price per unit), ``u`` the equity units, ``D_i(t)``, ``P_i(t)``, ``A_i(t)`` its dirty
price, clean price and accrued interest per 100 at the close of day ``t``, ``S_t`` the
index, ``V_k(t)`` the value of netting set ``k``, ``r`` the continuously compounded
overnight rate and ``d`` the calendar days from the as-of date to day 30:

    index, day 30          S_30 = S_0 exp(r d / 365)
    coupon on day 10       c = q_T5 x coupon per 100 on its payment date / 100
    free cash, day 30      B = 10 + c
    NAV, day 30            B + sum_i q_i D_i(30) / 100 + u S_30 + sum_k V_k(30) - L
    clean price, total     sum_i q_i (P_i(30) - P_i(0)) / 100 + u (S_30 - S_0)
    accrued, total         sum_i q_i (A_i(30) - A_i(0)) / 100
    coupons, total         c
    derivative, total      sum_k (V_k(30) - V_k(0))

where ``L`` is the opening repo principal and accrued interest; no funding interest is
accrued without a repo component. The day-30 market state has the as-of node rates and
overnight rate, and every business day from the as-of date fixes at that rate. Every value
is asserted to 1e-9.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
from simulation_testing import reference_config, reference_parameters

from marginbound.institution.ledger import EntryCategory
from marginbound.institution.opening import open_institution
from marginbound.institution.positions import EventPosition, Moment
from marginbound.instruments.context import OvernightFixings, ValuationContext
from marginbound.instruments.portfolio import build_portfolio
from marginbound.instruments.treasury import PRICE_BASIS
from marginbound.market.calendar import BusinessCalendar, simulation_grid
from marginbound.market.daycount import CALENDAR_YEAR_DAYS, calendar_days
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.state import MarketState, flat_path
from marginbound.simulation import HoldPolicy, PathStatus, RunOptions, run_path

TOLERANCE = 1e-9
HORIZON = 30
COUPON_DAY = 10


def _expected() -> dict[str, float]:
    config = reference_config()
    parameters = reference_parameters()
    calendar = BusinessCalendar.from_time_settings(config.time)
    grid = simulation_grid(config.time)
    spread = sofr_spread_from_parameters(parameters)
    as_of = MarketState.from_parameters(parameters, config.equity.index_level)
    portfolio = build_portfolio(config, as_of, spread, calendar)
    years = calendar_days(grid.date_of(0), grid.date_of(HORIZON)) / CALENDAR_YEAR_DAYS
    index_30 = as_of.equity_index * math.exp(parameters.as_of.overnight.r_cc * years)
    day_30 = dataclasses.replace(
        as_of, date=grid.date_of(HORIZON), day=HORIZON, equity_index=index_30
    )
    rate = parameters.as_of.overnight.r_on
    start = ValuationContext(as_of, spread, calendar, OvernightFixings({as_of.date: rate}))
    end = ValuationContext(
        day_30,
        spread,
        calendar,
        OvernightFixings.constant(rate, grid.date_of(0), grid.date_of(HORIZON), calendar),
    )
    notes = {line.line_id: portfolio.note(line.line_id) for line in config.treasuries}
    faces = {
        line.line_id: line.opening_market_value
        / (notes[line.line_id].dirty_price(start) / PRICE_BASIS)
        for line in config.treasuries
    }
    units = config.equity.opening_market_value / config.equity.index_level
    coupon = faces["T5"] * notes["T5"].coupon_on(grid.date_of(COUPON_DAY), calendar) / PRICE_BASIS
    assert coupon > 0.0
    notes_end = math.fsum(
        q * notes[line].dirty_price(end) / PRICE_BASIS for line, q in faces.items()
    )
    clean = math.fsum(
        q * (notes[line].clean_price(end) - notes[line].clean_price(start))
        for line, q in faces.items()
    ) / PRICE_BASIS + units * (index_30 - as_of.equity_index)
    accrued = (
        math.fsum(
            q * (notes[line].accrued_interest(end) - notes[line].accrued_interest(start))
            for line, q in faces.items()
        )
        / PRICE_BASIS
    )
    derivatives_end = math.fsum(trade.value(end) for trade in portfolio.trades)
    derivatives_start = math.fsum(trade.value(start) for trade in portfolio.trades)
    liabilities = math.fsum(
        tranche.principal + tranche.opening_accrued_interest for tranche in config.repo.tranches
    )
    cash = config.opening_cash + coupon
    return {
        "coupon": coupon,
        "free_cash": cash,
        "nav": cash + notes_end + units * index_30 + derivatives_end - liabilities,
        "clean_price": clean,
        "accrued_interest": accrued,
        "coupons": coupon,
        "derivative_value": derivatives_end - derivatives_start,
        "opening_nav": config.opening_cash
        + math.fsum(line.opening_market_value for line in config.treasuries)
        + config.equity.opening_market_value
        + derivatives_start
        - liabilities,
    }


def test_thirty_days_on_the_flat_path() -> None:
    expected = _expected()
    opened = open_institution(reference_config(), reference_parameters())
    path = flat_path(opened.state.market_state, opened.state.grid)
    record = run_path(opened, path, HoldPolicy(), (), RunOptions(event_log=True))

    assert record.status is PathStatus.VALID
    assert record.failure is None
    assert record.error is None
    assert record.survival_days == HORIZON
    assert record.censored
    assert [daily.day for daily in record.daily] == list(range(1, HORIZON + 1))
    assert record.reconciliation_runs == HORIZON
    assert record.reconciliation_violations == 0
    assert record.reconciliation_checks > record.reconciliation_runs
    assert not record.insolvent

    final = record.day(HORIZON)
    assert final.nav == pytest.approx(expected["nav"], abs=TOLERANCE)
    assert final.free_cash == pytest.approx(expected["free_cash"], abs=TOLERANCE)
    assert final.nav == pytest.approx(final.total_assets - final.total_liabilities, abs=1e-12)
    for category in ("clean_price", "accrued_interest", "coupons", "derivative_value"):
        total = math.fsum(daily.attribution[category] for daily in record.daily)
        assert total == pytest.approx(expected[category], abs=TOLERANCE), category
    for category in ("collateral_interest", "funding_cost", "transaction_cost", "credit_loss"):
        assert all(daily.attribution[category] == 0.0 for daily in record.daily)
    assert final.nav - expected["opening_nav"] == pytest.approx(
        math.fsum(math.fsum(daily.attribution.values()) for daily in record.daily),
        abs=TOLERANCE,
    )


def test_the_day_ten_coupon_arrives_in_the_securities_window() -> None:
    """The T5 coupon c is received at 6a of day 10 and is cash from then: free cash is 10
    on day 9 and 10 + c from day 10."""
    expected = _expected()
    opened = open_institution(reference_config(), reference_parameters())
    path = flat_path(opened.state.market_state, opened.state.grid)
    record = run_path(opened, path, HoldPolicy(), (), RunOptions(event_log=True))

    receipts = [
        entry
        for entry in opened.state.ledger.entries
        if entry.category is EntryCategory.COUPON_RECEIVED
    ]
    assert len(receipts) == 1
    (receipt,) = receipts
    assert receipt.moment == Moment(COUPON_DAY, EventPosition.SECURITIES_INFLOWS)
    assert receipt.amount == pytest.approx(expected["coupon"], abs=1e-12)
    assert record.events is not None
    coupon_events = [event for event in record.events if event.event == "coupon_received"]
    assert [(event.day, event.position) for event in coupon_events] == [
        (COUPON_DAY, EventPosition.SECURITIES_INFLOWS)
    ]
    assert record.day(COUPON_DAY - 1).free_cash == 10.0
    assert record.day(COUPON_DAY).free_cash == pytest.approx(expected["free_cash"], abs=1e-12)
    assert record.day(COUPON_DAY).attribution["coupons"] == pytest.approx(
        expected["coupon"], abs=1e-12
    )
