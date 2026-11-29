"""The thirty-day flat path with every standard component, under the four standard policies
in the normal, tightened and severe funding regimes, against formulas from the contract
terms.

Plain setting. NAV is 100.00 on every day of every cell: nothing moves, nothing accrues and
sales cost nothing. Free cash follows from the regime and the policy rules, from these
quantities:

* the day-1 releases of independent amount above the 2% cushion,
  ``a = (3.75 x 0.98 - 3.60 x 1.02) / 0.98`` (dealer A) and
  ``b = (2.25 x 0.98 - 2.10 x 1.02) / 0.98`` (dealer B), which return to free T2;
* tightened: rollover 0.5 on day 5, so 8.00 of the overnight 16.00 is repaid at 6c;
  availability 0 from day 5; haircut 7% from day 6 (the pool still covers);
* severe: rollover 0.25 on day 5 (12.00 repaid); availability 0; terms whose notice falls
  on or after day 5 are not renewed, so term 1 (12.00, day 10) and term 2 (12.00, day 20)
  are repaid; haircut 10% from day 6; multiplier 1.5 notified on day 5 and effective on day
  6, so the independent amounts 5.40 and 3.15 are called against 3.75 x 0.98 - 0.98 a and
  2.25 x 0.98 - 0.98 b and met in T2;
* every policy funds today's obligations from cash, then the standby facility (5.00): the
  2.00 shortfall of day 5 under severe funding is drawn against 2 / 0.93 of T2;
* selling policies look one business day ahead with the rollover of today assumed for
  tomorrow (on day 5: 0.5 x 8 = 4.00 tightened, 0.75 x 4 = 3.00 severe) and sell free
  Treasuries shortest first; the buffer policies also restore free cash to 10.00 by sale
  (borrowing is unavailable from day 5).

Reference setting, no sales: free cash and NAV each day from the interest, fee and coupon
terms and an independent revaluation of the instruments.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
from integration_testing import (
    TOLERANCE,
    Integrated,
    conditions,
    flat,
    integrated,
    open_plain_funding,
    open_reference_funding,
)

from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.revaluation import receive_coupons, revalue
from marginbound.simulation import STANDARD_POLICIES, ObligationKind, PathStatus

HORIZON = 30
RELEASE_A = (3.75 * 0.98 - 3.60 * 1.02) / 0.98
RELEASE_B = (2.25 * 0.98 - 2.10 * 1.02) / 0.98
FREE_T2 = 24.0 + RELEASE_A + RELEASE_B
"""Free T2 after the day-1 releases of independent amount."""
STANDBY_COLLATERAL = 2.0 / 0.93
ELECTED_A = (5.40 - (3.75 - RELEASE_A) * 0.98) / 0.98
ELECTED_B = (3.15 - (2.25 - RELEASE_B) * 0.98) / 0.98

type CashPath = Callable[[int], float]


def _steps(*pieces: tuple[int, float]) -> CashPath:
    """Free cash from each first day given to the next: ``(day, cash)`` pieces."""

    def cash(day: int) -> float:
        value = math.nan
        for start, amount in pieces:
            if day >= start:
                value = amount
        return value

    return cash


# Expected free cash, plain setting ----------------------------------------------------

_NORMAL = _steps((1, 10.0))
_TIGHTENED = {
    "no_sales": _steps((1, 10.0), (5, 10.0 - 8.0)),
    "waterfall": _steps((1, 10.0), (5, 2.0), (6, 2.0 + (0.5 * 8.0 - 2.0))),
    "buffer": _steps((1, 10.0), (5, 2.0), (6, 2.0 + (0.5 * 8.0 + 10.0 - 2.0))),
    "borrowed_buffer": _steps((1, 10.0), (5, 2.0), (6, 2.0 + (0.5 * 8.0 + 10.0 - 2.0))),
}
_SEVERE_SALES = {
    # day 5: 12 due against 10, 2 drawn: 0; sold 0.75 x 4 = 3 (waterfall) or 3 + 10
    # (buffers). Day 9: tomorrow's 12.00 of term 1 raised (waterfall to 12, buffers to 22).
    # Day 19: the same for term 2.
    "waterfall": _steps((1, 10.0), (5, 0.0), (6, 3.0), (10, 3.0 + 9.0 - 12.0), (20, 0.0)),
    "buffer": _steps((1, 10.0), (5, 0.0), (6, 13.0), (10, 13.0 + 9.0 - 12.0), (20, 10.0)),
    "borrowed_buffer": _steps((1, 10.0), (5, 0.0), (6, 13.0), (10, 10.0), (20, 10.0)),
}


def _plain(regime: str, policy: str) -> Integrated:
    opened = open_plain_funding()
    return integrated(opened, conditions(regime, opened.state.configuration), policy)


def _assert_path(run: Integrated, cash: CashPath, nav: float = 100.0) -> None:
    for record in run.record.daily:
        assert record.free_cash == pytest.approx(cash(record.day), abs=TOLERANCE), record.day
        assert record.nav == pytest.approx(nav, abs=TOLERANCE), record.day


@pytest.mark.parametrize("policy", STANDARD_POLICIES)
def test_flat_path_normal(policy: str) -> None:
    run = _plain("normal", policy)
    assert run.record.status is PathStatus.VALID
    assert run.record.reconciliation_violations == 0
    assert all(action.accepted for action in run.record.actions)
    _assert_path(run, _NORMAL)


@pytest.mark.parametrize("policy", STANDARD_POLICIES)
def test_flat_path_tightened(policy: str) -> None:
    run = _plain("tightened", policy)
    assert run.record.status is PathStatus.VALID
    assert all(action.accepted for action in run.record.actions)
    _assert_path(run, _TIGHTENED[policy])
    overnight = run.obligation("repo.overnight_repo.d5.overnight").obligation
    assert overnight.amount == pytest.approx(16.0 * (1.0 - 0.5), abs=TOLERANCE)


def test_flat_path_severe_without_sales() -> None:
    """No sales: 2.00 drawn on day 5, 3.00 more (the rest of the 5.00 limit) on day 10;
    term 1 then fails at 6c of day 10 with 12 - 3 = 9.00 unmet; the free cash of the failure
    position is carried to day 30 with nothing processed."""
    run = _plain("severe", "no_sales")
    assert run.record.status is PathStatus.LIQUIDITY_FAILURE
    failure = run.record.failure
    assert failure is not None
    assert (failure.day, failure.obligation) == (10, "repo.term_repo.d10.term_1")
    assert failure.unmet_amount == pytest.approx(12.0 - (5.0 - 2.0), abs=TOLERANCE)
    _assert_path(run, _steps((1, 10.0), (5, 10.0 + 2.0 - 12.0), (10, 5.0 - 2.0)))
    draws = [(a.day, a.action["amount"]) for a in run.record.actions if a.kind == "draw_standby"]
    assert [day for day, _ in draws] == [5, 10]
    assert [amount for _, amount in draws] == pytest.approx([2.0, 3.0], abs=TOLERANCE)
    assert all(day.post_failure for day in run.record.daily[10:])


@pytest.mark.parametrize("policy", ["waterfall", "buffer", "borrowed_buffer"])
def test_flat_path_severe_with_sales(policy: str) -> None:
    run = _plain("severe", policy)
    assert run.record.status is PathStatus.VALID
    assert all(action.accepted for action in run.record.actions)
    _assert_path(run, _SEVERE_SALES[policy])
    sold = {
        (a.day, a.action["line"]): a.action["quantity"]
        for a in run.record.actions
        if a.kind == "sell"
    }
    target = 10.0 if policy != "waterfall" else 0.0
    assert sold[(5, "T2")] == pytest.approx(3.0 + target, abs=TOLERANCE)
    remaining = FREE_T2 - STANDBY_COLLATERAL - ELECTED_A - ELECTED_B - (3.0 + target)
    if policy == "waterfall":
        assert sold[(9, "T2")] == pytest.approx(9.0, abs=TOLERANCE)
        remaining -= 9.0
        assert sold[(19, "T2")] == pytest.approx(remaining, abs=TOLERANCE)
        assert sold[(19, "T5")] == pytest.approx(12.0 - remaining, abs=TOLERANCE)
    else:
        assert sold[(9, "T2")] == pytest.approx(remaining, abs=TOLERANCE)
        assert sold[(9, "T5")] == pytest.approx(9.0 - remaining, abs=TOLERANCE)
        assert sold[(19, "T5")] == pytest.approx(12.0, abs=TOLERANCE)
    pledged = {
        a.action["dealer"]: a.action["securities"]
        for a in run.record.actions
        if a.kind == "pledge_independent_amount"
    }
    assert pledged == {
        "dealer_a": [{"line": "T2", "quantity": pytest.approx(ELECTED_A, abs=TOLERANCE)}],
        "dealer_b": [{"line": "T2", "quantity": pytest.approx(ELECTED_B, abs=TOLERANCE)}],
    }


# Reference setting --------------------------------------------------------------------


def _reference_expectations(regime: str) -> tuple[list[float], list[float], Integrated]:
    """Free cash and NAV of each day of the reference flat path without sales.

    Free cash: 10, less the overnight interest paid daily, ``P_t (r + 0.10%) d_t / 360`` on
    ``P_t`` (16.00, 8.00 after the tightened rollover of day 5), less the term interest at
    each maturity, ``12 (r + 0.15%) n / 360`` over the ``n`` calendar days since the last
    payment (term 1 on days 10, 20 and 30, term 2 on days 20 and 30: a renewed tranche runs
    ten more business days at the renewal spread, 0.15%), less the commitment fee of day
    21, ``5 x 0.30% x 31 / 360``, plus the day-10 coupon on T5, less the principal not
    rolled. NAV: free cash plus the securities and
    derivatives revalued independently, less repo principal, accrued term interest and the
    accrued commitment fee.
    """
    opened = open_reference_funding()
    config = opened.state.configuration
    grid = opened.state.grid
    rate = opened.state.market_state.overnight_rate
    check = open_reference_funding()
    path = flat(check)
    run = integrated(opened, conditions(regime, config), "no_sales")
    overnight = 16.0
    cash = 10.0
    paid_to = {"term_1": grid.date_of(0), "term_2": grid.date_of(0)}
    maturities = {10: ("term_1",), 20: ("term_1", "term_2"), 30: ("term_1", "term_2")}
    fee_rate, limit = config.standby.commitment_fee_rate, config.standby.limit
    cash_path: list[float] = []
    nav_path: list[float] = []
    for day in range(1, HORIZON + 1):
        date, before = grid.date_of(day), grid.date_of(day - 1)
        cash -= overnight * (rate + 0.001) * (date - before).days / 360
        if regime == "tightened" and day == 5:
            cash -= 0.5 * overnight
            overnight *= 0.5
        for tranche in maturities.get(day, ()):
            cash -= 12.0 * (rate + 0.0015) * (date - paid_to[tranche]).days / 360
            paid_to[tranche] = date
        coupons = receive_coupons(check.state, day)
        cash += math.fsum(payment.amount for payment in coupons)
        if day == 21:
            cash -= limit * fee_rate * 31 / 360
        revalue(check.state, path[day], day)
        ledger = check.state.ledger
        securities = math.fsum(
            ledger.balance(Account(AccountType.SECURITIES, line))
            for line in check.state.portfolio.line_ids
        )
        derivatives = math.fsum(
            ledger.balance(Account(AccountType.DERIVATIVE_RECEIVABLE, dealer))
            - ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer))
            for dealer in ("dealer_a", "dealer_b")
        )
        accrued_terms = math.fsum(
            12.0 * (rate + 0.0015) * (date - paid_to[t]).days / 360 for t in paid_to
        )
        fee_days = (date - grid.date_of(0)).days - (31 if day >= 21 else 0)
        accrued_fee = limit * fee_rate * fee_days / 360
        cash_path.append(cash)
        nav_path.append(
            cash + securities + derivatives - overnight - 24.0 - accrued_terms - accrued_fee
        )
    return cash_path, nav_path, run


@pytest.mark.parametrize("regime", ["normal", "tightened"])
def test_reference_flat_path_without_sales(regime: str) -> None:
    cash, nav, run = _reference_expectations(regime)
    assert run.record.status is PathStatus.VALID
    assert all(action.accepted for action in run.record.actions)
    assert not [
        o for o in run.record.obligations if o.obligation.kind is ObligationKind.VARIATION_MARGIN
    ]
    for record in run.record.daily:
        assert record.free_cash == pytest.approx(cash[record.day - 1], abs=TOLERANCE), record.day
        assert record.nav == pytest.approx(nav[record.day - 1], abs=TOLERANCE), record.day


def test_reference_severe_without_sales() -> None:
    """Severe funding without sales: on day 5 the 12.00 not rolled and the day's interest
    are funded by a draw ``D_5 = 12 + I_5 - B_5`` with ``B_5`` the cash left after the
    interest of days 1-4; on days 6-9 the overnight interest on 4.00 and the standby interest
    ``D (r + 1.00%) d / 360`` are drawn as they fall due; on day 10 the rest of the 5.00 limit
    is drawn and, after the day-10 coupon and the overnight interest, term 1 (12.00 plus
    interest) fails: about 8.3 unmet, as a formula in those terms."""
    opened = open_reference_funding()
    grid = opened.state.grid
    rate = opened.state.market_state.overnight_rate
    coupon_check = open_reference_funding()
    coupon_path = flat(coupon_check)
    coupon = 0.0
    for day in range(1, 11):
        coupon = math.fsum(p.amount for p in receive_coupons(coupon_check.state, day))
        revalue(coupon_check.state, coupon_path[day], day)
    run = integrated(opened, conditions("severe", opened.state.configuration), "no_sales")
    gap = [(grid.date_of(d) - grid.date_of(d - 1)).days for d in range(0 + 1, 11)]
    interest_1_to_4 = 16.0 * (rate + 0.001) * sum(gap[:4]) / 360
    cash_5 = 10.0 - interest_1_to_4
    drawn = 12.0 + 16.0 * (rate + 0.001) * gap[4] / 360 - cash_5
    draws = [drawn]
    for d in range(6, 10):
        due = 4.0 * (rate + 0.001) * gap[d - 1] / 360 + drawn * (rate + 0.01) * gap[d - 1] / 360
        drawn += due
        draws.append(due)
    resources = coupon + (5.0 - drawn)
    dues = 4.0 * (rate + 0.001) * gap[9] / 360 + 12.0 + 12.0 * (rate + 0.0015) * 15 / 360
    failure = run.record.failure
    assert failure is not None
    assert (failure.day, failure.obligation) == (10, "repo.term_repo.d10.term_1")
    assert failure.unmet_amount == pytest.approx(dues - resources, abs=TOLERANCE)
    assert 8.2 < failure.unmet_amount < 8.4
    recorded = [a.action["amount"] for a in run.record.actions if a.kind == "draw_standby"]
    assert recorded == pytest.approx([*draws, 5.0 - drawn], abs=TOLERANCE)


@pytest.mark.parametrize("policy", STANDARD_POLICIES)
@pytest.mark.parametrize("regime", ["normal", "tightened", "severe"])
def test_reference_flat_path_identities(regime: str, policy: str) -> None:
    """Every cell of the reference flat path reconciles at every position, every action a
    standard policy proposes is accepted by the contract handlers, and the outcome is that of
    the regime: survival except severe funding without sales."""
    opened = open_reference_funding()
    run = integrated(opened, conditions(regime, opened.state.configuration), policy)
    assert run.record.reconciliation_violations == 0
    assert all(action.accepted for action in run.record.actions)
    expected = (
        PathStatus.LIQUIDITY_FAILURE
        if (regime, policy) == ("severe", "no_sales")
        else PathStatus.VALID
    )
    assert run.record.status is expected
