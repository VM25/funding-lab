"""Reconciliation: daily path, insolvency and breach detection."""

from __future__ import annotations

import dataclasses
import math

import pytest
from institution_settings import (
    DEALER_A,
    TOLERANCE,
    market_state_on,
    open_plain,
    open_reference,
    reference_config,
    reference_parameters,
)

from marginbound.institution.accounts import Account, AccountType, AttributionCategory, pnl_account
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.institution.postings import revalue_netting_set, revalue_security
from marginbound.institution.reconciliation import (
    MarkMismatchError,
    MarkValuationError,
    ReconciliationBreachError,
    reconcile,
)
from marginbound.institution.revaluation import receive_coupons, revalue
from marginbound.instruments.context import OvernightFixings, ValuationContext
from marginbound.instruments.portfolio import build_portfolio
from marginbound.instruments.treasury import PRICE_BASIS
from marginbound.market.calendar import BusinessCalendar, simulation_grid
from marginbound.market.daycount import CALENDAR_YEAR_DAYS, calendar_days
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.state import MarketState, flat_path

HORIZON = 30
COUPON_DAY = 10


def _flat_path_expectations() -> dict[str, float]:
    """Day-30 values on the flat path, recomputed from the as-of inputs.

    The instruments are built afresh from the configuration and the calibrated as-of
    inputs; nothing is read from the state under test or from the market path it is given.
    With ``q_i`` the opening face of note ``i`` (opening market value over the as-of dirty
    price per unit), ``u`` the equity units, ``D_i(t)``, ``P_i(t)``, ``A_i(t)`` its dirty
    price, clean price and accrued interest per 100 at the close of day ``t``, ``S_t`` the
    index, ``V_k(t)`` the value of netting set ``k``, ``r`` the continuously compounded
    overnight rate, ``d`` the calendar days from the as-of date to day 30 and ``L`` the
    opening repo principal and accrued interest:

        S_30 = S_0 exp(r d / 365)
        c = q_T5 x coupon per 100 on its day-10 payment date / 100
        free cash = 10 + c
        NAV(30) = 10 + c + sum_i q_i D_i(30) / 100 + u S_30 + sum_k V_k(30) - L
        clean price = sum_i q_i (P_i(30) - P_i(0)) / 100 + u (S_30 - S_0)
        accrued interest = sum_i q_i (A_i(30) - A_i(0)) / 100
        coupons = c
        derivative value = sum_k (V_k(30) - V_k(0))

    The day-30 market state keeps the as-of node rates and overnight rate, and every
    business day from the as-of date fixes at that overnight rate.
    """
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
    liabilities = math.fsum(
        tranche.principal + tranche.opening_accrued_interest for tranche in config.repo.tranches
    )
    derivatives_end = math.fsum(trade.value(end) for trade in portfolio.trades)
    derivatives_start = math.fsum(trade.value(start) for trade in portfolio.trades)
    notes_end = math.fsum(
        q * notes[line].dirty_price(end) / PRICE_BASIS for line, q in faces.items()
    )
    return {
        "index": index_30,
        "coupon": coupon,
        "free_cash": config.opening_cash + coupon,
        "nav": config.opening_cash
        + coupon
        + notes_end
        + units * index_30
        + derivatives_end
        - liabilities,
        "clean_price": math.fsum(
            q * (notes[line].clean_price(end) - notes[line].clean_price(start))
            for line, q in faces.items()
        )
        / PRICE_BASIS
        + units * (index_30 - as_of.equity_index),
        "accrued_interest": math.fsum(
            q * (notes[line].accrued_interest(end) - notes[line].accrued_interest(start))
            for line, q in faces.items()
        )
        / PRICE_BASIS,
        "derivative_value": derivatives_end - derivatives_start,
    }


def test_thirty_days_on_the_flat_path() -> None:
    """Reference setting, zero innovations: each day the coupons at 6a, revaluation at the
    close, reconciliation at the end. Every day reconciles with a zero attribution residual,
    and the day-30 NAV, free cash and attribution totals equal the expectations recomputed
    from the as-of inputs to 1e-9. Funding interest is not accrued by revaluation, so
    funding cost is zero."""
    expected = _flat_path_expectations()
    state = open_reference().state
    path = flat_path(state.market_state, state.grid)
    totals = dict.fromkeys(AttributionCategory, 0.0)
    for day in range(1, HORIZON + 1):
        receive_coupons(state, day)
        revalue(state, path[day], day)
        report = reconcile(state, path[day])
        assert report.passed
        assert report.day == day
        assert abs(report.attribution_residual) <= TOLERANCE
        for category, amount in report.attribution.items():
            totals[category] += amount
        summary = state.daily_summary(day)
        assert summary.nav == pytest.approx(report.nav, abs=0.0)
    nav = state.nav()
    assert nav - 100.0 == pytest.approx(math.fsum(totals.values()), abs=TOLERANCE)
    assert state.market_state.equity_index == pytest.approx(expected["index"], abs=TOLERANCE)
    assert nav == pytest.approx(expected["nav"], abs=TOLERANCE)
    assert state.free_cash() == pytest.approx(expected["free_cash"], abs=TOLERANCE)
    assert totals[AttributionCategory.COUPONS] == pytest.approx(expected["coupon"], abs=TOLERANCE)
    for category in (
        AttributionCategory.CLEAN_PRICE,
        AttributionCategory.ACCRUED_INTEREST,
        AttributionCategory.DERIVATIVE_VALUE,
    ):
        assert totals[category] == pytest.approx(expected[str(category)], abs=TOLERANCE), category
    for category in (
        AttributionCategory.COLLATERAL_INTEREST,
        AttributionCategory.FUNDING_COST,
        AttributionCategory.TRANSACTION_COST,
        AttributionCategory.CREDIT_LOSS,
    ):
        assert totals[category] == 0.0
    assert len(state.nav_history()) == HORIZON + 1
    assert not state.insolvent


CRASH_SHIFT = (0.0, 0.0, 0.0, 0.0, 0.0, -0.40, 0.0, 0.0)


def _crash_nav_expectation() -> float:
    """NAV at the day-1 close with the 5-year node 40 points lower, from the as-of inputs.

    The instruments are built afresh from the configuration and the calibrated as-of
    inputs. With ``q_i`` the opening face of note ``i``, ``D_i`` its dirty price per 100 on
    the moved curve at day 1, ``u`` the equity units, ``S_0`` the index (unchanged),
    ``V_k`` the value of netting set ``k`` on the moved curve with the day-1 fixing at the
    as-of overnight rate, and ``L`` the opening repo principal and accrued interest:

        NAV(1) = 10 + sum_i q_i D_i / 100 + u S_0 + sum_k V_k - L
    """
    config = reference_config()
    parameters = reference_parameters()
    calendar = BusinessCalendar.from_time_settings(config.time)
    grid = simulation_grid(config.time)
    spread = sofr_spread_from_parameters(parameters)
    as_of = MarketState.from_parameters(parameters, config.equity.index_level)
    portfolio = build_portfolio(config, as_of, spread, calendar)
    crash = dataclasses.replace(
        as_of,
        date=grid.date_of(1),
        day=1,
        node_rates=tuple(r + dr for r, dr in zip(as_of.node_rates, CRASH_SHIFT, strict=True)),
    )
    rate = parameters.as_of.overnight.r_on
    start = ValuationContext(as_of, spread, calendar, OvernightFixings({as_of.date: rate}))
    end = ValuationContext(
        crash,
        spread,
        calendar,
        OvernightFixings.constant(rate, grid.date_of(0), grid.date_of(1), calendar),
    )
    notes = {line.line_id: portfolio.note(line.line_id) for line in config.treasuries}
    faces = {
        line.line_id: line.opening_market_value
        / (notes[line.line_id].dirty_price(start) / PRICE_BASIS)
        for line in config.treasuries
    }
    units = config.equity.opening_market_value / config.equity.index_level
    liabilities = math.fsum(
        tranche.principal + tranche.opening_accrued_interest for tranche in config.repo.tranches
    )
    return math.fsum(
        [
            config.opening_cash,
            *(q * notes[line].dirty_price(end) / PRICE_BASIS for line, q in faces.items()),
            units * as_of.equity_index,
            *(trade.value(end) for trade in portfolio.trades),
            -liabilities,
        ]
    )


def test_insolvency_without_failure() -> None:
    """A constructed path: on day 1 the 5-year Treasury node falls by 40 percentage points.

    The pay-fixed swaps, discounted near five years, lose more than T5 and the 5-year
    coupons of the other notes gain: NAV falls from 100 to the value recomputed from the
    as-of inputs (about -15.49), at or below zero, so the path is flagged insolvent with no
    liquidity failure. On day 2 the curve returns to its as-of level; the state revalues
    and reconciles, NAV is positive again and the flag stays recorded with day 1.
    Tolerance 1e-9."""
    expected = _crash_nav_expectation()
    assert expected < 0.0
    state = open_reference().state
    as_of = state.market_state
    crash = market_state_on(state, as_of, 1, node_changes=CRASH_SHIFT)
    revalue(state, crash, 1)
    report = reconcile(state, crash)
    assert report.passed
    assert report.insolvent
    assert report.nav == pytest.approx(expected, abs=TOLERANCE)
    assert report.attribution_residual == pytest.approx(0.0, abs=TOLERANCE)
    assert state.insolvent
    assert state.first_insolvent_day == 1
    assert state.liquidity_failure is None

    recovery = market_state_on(state, as_of, 2)
    revalue(state, recovery, 2)
    later = reconcile(state, recovery)
    assert later.passed
    assert not later.insolvent
    assert later.nav > 99.0
    assert state.insolvent
    assert state.first_insolvent_day == 1
    assert state.daily_summary(2).insolvent


def test_insolvency_without_failure_plain_setting() -> None:
    """Plain setting, flat path: a loss of 101.00 accrued at the day-1 open (funding cost
    against an accrued payable) takes NAV from 100.00 to -1.00 exactly; free cash stays
    10.00, so the state is insolvent with no liquidity failure. Tolerance 1e-9."""
    state = open_plain().state
    path = flat_path(state.market_state, state.grid)
    state.ledger.post(
        Entry(
            day=1,
            position=EventPosition.OPEN,
            category=EntryCategory.ACCRUAL,
            debit=pnl_account(AttributionCategory.FUNDING_COST),
            credit=Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "overnight"),
            amount=101.00,
            contract="test_loss",
        )
    )
    revalue(state, path[1], 1)
    report = reconcile(state, path[1])
    assert report.passed
    assert report.insolvent
    assert report.nav == pytest.approx(-1.00, abs=TOLERANCE)
    assert report.attribution[AttributionCategory.FUNDING_COST] == pytest.approx(
        -101.00, abs=TOLERANCE
    )
    assert report.attribution_residual == pytest.approx(0.0, abs=TOLERANCE)
    assert state.free_cash() == pytest.approx(10.00, abs=TOLERANCE)
    assert state.first_insolvent_day == 1
    assert state.liquidity_failure is None


def test_security_breach_names_the_line() -> None:
    """A revaluation of T5 posted without a matching mark breaks securities.T5 only."""
    state = open_reference().state
    state.ledger.post_all(revalue_security(1, EventPosition.CLOSE, "T5", 0.01, 0.0))
    with pytest.raises(ReconciliationBreachError) as caught:
        reconcile(state, state.market_state)
    assert caught.value.item == "securities.T5"
    failing = [item.name for item in caught.value.report.failures()]
    assert failing == ["securities.T5"]
    assert 1 not in state.nav_history()


def test_derivative_breach_names_the_netting_set() -> None:
    state = open_reference().state
    state.ledger.post_all(revalue_netting_set(1, EventPosition.CLOSE, DEALER_A, 0.0, 0.25))
    with pytest.raises(ReconciliationBreachError) as caught:
        reconcile(state, state.market_state)
    assert caught.value.item == f"derivative_receivable.{DEALER_A}"


def test_attribution_breach_is_never_absorbed() -> None:
    """A NAV recorded for a day that the ledger does not explain leaves a residual."""
    state = open_reference().state
    path = flat_path(state.market_state, state.grid)
    revalue(state, path[1], 1)
    state.record_reconciliation(1, state.nav() + 0.5, False)
    revalue(state, path[2], 2)
    with pytest.raises(ReconciliationBreachError) as caught:
        reconcile(state, path[2])
    assert caught.value.item == "attribution.residual"
    assert caught.value.report.attribution_residual == pytest.approx(0.5, abs=TOLERANCE)


def test_reconciliation_needs_the_last_valued_state() -> None:
    """A market state other than the last valued one is a wrong input, not a valuation
    failure, and records nothing."""
    state = open_reference().state
    other = market_state_on(state, state.market_state, 1)
    with pytest.raises(MarkMismatchError) as caught:
        reconcile(state, other)
    assert not isinstance(caught.value, MarkValuationError)
    assert state.nav_history() == {0: pytest.approx(100.0, abs=TOLERANCE)}


def test_an_instrument_that_cannot_be_valued_at_the_mark_is_its_own_error() -> None:
    """Marks replaced by a day-4 market state (2026-01-07) with only the as-of fixing: the
    swaps' first period started on 2026-01-05 and needs the fixings of days 2 and 3, so the
    instruments cannot be valued at that mark. The market state passed is the last valued
    one, so the error is a valuation error, not a mismatch, and nothing is recorded."""
    state = open_reference().state
    day_4 = market_state_on(state, state.market_state, 4)
    state.apply_valuation(day_4, state.fixings, state.line_marks(), state.netting_set_values())
    with pytest.raises(MarkValuationError, match="fixing") as caught:
        reconcile(state, day_4)
    assert not isinstance(caught.value, MarkMismatchError)
    assert 4 not in state.nav_history()
