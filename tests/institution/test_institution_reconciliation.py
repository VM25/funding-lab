"""Reconciliation: daily path, insolvency and breach detection."""

from __future__ import annotations

import math

import pytest
from institution_settings import DEALER_A, TOLERANCE, market_state_on, open_reference

from marginbound.institution.accounts import AttributionCategory
from marginbound.institution.positions import EventPosition
from marginbound.institution.postings import revalue_netting_set, revalue_security
from marginbound.institution.reconciliation import (
    MarkMismatchError,
    ReconciliationBreachError,
    reconcile,
)
from marginbound.institution.revaluation import receive_coupons, revalue
from marginbound.market.state import flat_path


def test_thirty_days_on_the_flat_path() -> None:
    """Reference setting, zero innovations: each day the coupons at 6a, revaluation at the
    close, reconciliation at the end. Every day reconciles with a zero attribution residual.

    Day 30 (2026-02-13): NAV 100.610970 = 100 + clean price 0.218673 + accrued interest
    -0.315360 + coupons 0.716795 + derivative value -0.009138. Free cash 10 + 0.716795
    (the day-10 T5 coupon). Funding interest is not accrued by revaluation, so funding cost
    is zero; the equity index carries at the overnight rate to 100.451382."""
    state = open_reference().state
    path = flat_path(state.market_state, state.grid)
    totals = dict.fromkeys(AttributionCategory, 0.0)
    for day in range(1, 31):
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
    assert nav == pytest.approx(100.610970, abs=5e-7)
    assert totals[AttributionCategory.CLEAN_PRICE] == pytest.approx(0.218673, abs=5e-7)
    assert totals[AttributionCategory.ACCRUED_INTEREST] == pytest.approx(-0.315360, abs=5e-7)
    assert totals[AttributionCategory.COUPONS] == pytest.approx(0.716795, abs=5e-7)
    assert totals[AttributionCategory.DERIVATIVE_VALUE] == pytest.approx(-0.009138, abs=5e-7)
    for category in (
        AttributionCategory.COLLATERAL_INTEREST,
        AttributionCategory.FUNDING_COST,
        AttributionCategory.TRANSACTION_COST,
        AttributionCategory.CREDIT_LOSS,
    ):
        assert totals[category] == 0.0
    assert state.free_cash() == pytest.approx(10.716795, abs=5e-7)
    assert len(state.nav_history()) == 31
    assert not state.insolvent


def test_insolvency_without_failure() -> None:
    """A constructed path: on day 1 the 5-year Treasury node falls by 40 percentage points.

    The pay-fixed swaps, discounted near five years, lose more than T5 and the 5-year
    coupons of the other notes gain: NAV 100 -> -15.490686, at or below zero, so the path is
    flagged insolvent with no liquidity failure. On day 2 the curve returns to its as-of
    level; the state revalues and reconciles, NAV is positive again and the flag stays
    recorded with day 1."""
    state = open_reference().state
    as_of = state.market_state
    crash = market_state_on(state, as_of, 1, node_changes=(0, 0, 0, 0, 0, -0.40, 0, 0))
    revalue(state, crash, 1)
    report = reconcile(state, crash)
    assert report.passed
    assert report.insolvent
    assert report.nav == pytest.approx(-15.490686, abs=5e-7)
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
    state = open_reference().state
    other = market_state_on(state, state.market_state, 1)
    with pytest.raises(MarkMismatchError):
        reconcile(state, other)
