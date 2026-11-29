"""Revaluation at the close and coupons on held lines."""

from __future__ import annotations

import math

import pytest
from institution_settings import (
    DEALER_A,
    DEALER_B,
    TOLERANCE,
    market_state_on,
    open_plain,
    open_reference,
)

from marginbound.institution.accounts import FREE_CASH, Account, AccountType, AttributionCategory
from marginbound.institution.inventory import FREE, REPO_POOL
from marginbound.institution.positions import EventPosition
from marginbound.institution.reconciliation import reconcile
from marginbound.institution.revaluation import RevaluationError, receive_coupons, revalue
from marginbound.institution.state import InstitutionState, LiquidityFailureRecord
from marginbound.instruments.forward import EquityForward
from marginbound.instruments.swap import OvernightIndexSwap
from marginbound.instruments.treasury import PRICE_BASIS
from marginbound.market.daycount import curve_time
from marginbound.market.state import flat_path

CLEAN = AttributionCategory.CLEAN_PRICE
ACCRUED = AttributionCategory.ACCRUED_INTEREST
COUPONS = AttributionCategory.COUPONS
DERIVATIVES = AttributionCategory.DERIVATIVE_VALUE


def _derivative_balance(state: InstitutionState, dealer: str) -> float:
    receivable = state.ledger.balance(Account(AccountType.DERIVATIVE_RECEIVABLE, dealer))
    payable = state.ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer))
    return receivable - payable


def test_equity_move_plain_setting() -> None:
    """Index 100 -> 110 at the day-1 close, zero rates.

    Equities: 0.4 units x (110 - 100) = +4.00. Forwards, strike 100 and discount one:
    -20 x (1.10 - 1) = -2.00 (dealer A) and -10 x (1.10 - 1) = -1.00 (dealer B). Notes at
    100 with zero coupon: no change. Swaps before their effective date at zero rates: zero.
    NAV +4.00 - 3.00 = +1.00; attribution clean price +4.00, derivative value -3.00."""
    state = open_plain().state
    move = market_state_on(state, state.market_state, 1, equity_index=110.0)
    revaluation = revalue(state, move, 1)
    report = reconcile(state, move)
    assert revaluation.line("EQ").clean_change == pytest.approx(4.0, abs=TOLERANCE)
    for line in ("T2", "T5", "T10"):
        assert revaluation.line(line).clean_change == pytest.approx(0.0, abs=TOLERANCE)
        assert revaluation.line(line).accrued_change == pytest.approx(0.0, abs=TOLERANCE)
    assert revaluation.netting_set(DEALER_A).value == pytest.approx(-2.0, abs=TOLERANCE)
    assert revaluation.netting_set(DEALER_B).value == pytest.approx(-1.0, abs=TOLERANCE)
    assert _derivative_balance(state, DEALER_A) == pytest.approx(-2.0, abs=TOLERANCE)
    assert state.ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, DEALER_B)) == (
        pytest.approx(1.0, abs=TOLERANCE)
    )
    assert state.nav() == pytest.approx(101.0, abs=TOLERANCE)
    assert report.nav_change == pytest.approx(1.0, abs=TOLERANCE)
    assert report.attribution[CLEAN] == pytest.approx(4.0, abs=TOLERANCE)
    assert report.attribution[DERIVATIVES] == pytest.approx(-3.0, abs=TOLERANCE)
    others = [v for c, v in report.attribution.items() if c not in (CLEAN, DERIVATIVES)]
    assert all(v == 0.0 for v in others)
    assert report.attribution_residual == pytest.approx(0.0, abs=TOLERANCE)


def test_equity_move_with_carry_reference_setting() -> None:
    """Index 100 -> 110 at the day-1 close (2026-01-02), as-of curve unchanged.

    Forward k: V = -N_k (S_1 / S_0 - P_S(t_1, T_F) / P_S(t_0, T_F)), T_F = 2026-04-02, with
    P_S(t_0, T_F) = 0.990632 and P_S(t_1, T_F) = 0.990830: dealer A -20 x (1.10 - 1.000200)
    = -1.995991, dealer B -0.997995. Equities +4.00 exactly. Notes and swaps carry two
    calendar days. NAV change 1.025451 = clean price 4.002006 + accrued interest 0.018162
    + derivative value -2.994716; the residual is below 1e-9."""
    state = open_reference().state
    as_of = state.market_state
    move = market_state_on(state, as_of, 1, equity_index=110.0)
    nav_before = state.nav()
    revaluation = revalue(state, move, 1)
    report = reconcile(state, move)
    context = state.context()
    for trade in state.portfolio.forwards:
        assert isinstance(trade, EquityForward)
        p0 = as_of.sofr_curve(state.spread).discount_between(as_of.date, trade.settlement_date)
        p1 = move.sofr_curve(state.spread).discount_between(move.date, trade.settlement_date)
        exact = -trade.notional * (110.0 / 100.0 - p1 / p0)
        assert trade.value(context) == pytest.approx(exact, abs=1e-12)
    for dealer in (DEALER_A, DEALER_B):
        expected = math.fsum(t.value(context) for t in state.portfolio.netting_set_trades(dealer))
        assert revaluation.netting_set(dealer).value == pytest.approx(expected, abs=1e-12)
        assert _derivative_balance(state, dealer) == pytest.approx(expected, abs=TOLERANCE)
    assert revaluation.line("EQ").clean_change == pytest.approx(4.0, abs=TOLERANCE)
    nav_change = state.nav() - nav_before
    assert nav_change == pytest.approx(math.fsum(report.attribution.values()), abs=TOLERANCE)
    assert report.attribution_residual == pytest.approx(0.0, abs=TOLERANCE)
    assert nav_change == pytest.approx(1.025451, abs=5e-7)


def test_coupon_on_pledged_collateral_reference_setting() -> None:
    """Day-10 coupon of T5 (2026-01-15) on the flat path.

    Face 40 / (101.144651 / 100) = 39.547321, of which 24.717076 is in the repo pool and
    14.830245 free; coupon 3.625% / 2 = 1.8125 per 100, so cash
    39.547321 x 0.018125 = 0.716795 for the whole face, pledged part included.
    At 6a: cash +0.716795, securities T5 -0.716795, NAV unchanged; coupons +0.716795 and
    accrued interest -0.716795. Accrued at the day-9 close is 1.8125 x 183 / 184 = 1.802649
    per 100, zero at the day-10 close, so the day-10 accrued change of T5 is
    39.547321 x (0 - (1.802649 - 1.8125)) / 100 = 39.547321 x 1.8125 / 184 / 100 = 0.003896,
    one day of accrual. The dirty price falls from 101.307245 to 99.506351 per 100."""
    state = open_reference().state
    path = flat_path(state.market_state, state.grid)
    for day in range(1, 10):
        assert receive_coupons(state, day) == ()
        revalue(state, path[day], day)
        reconcile(state, path[day])
    dirty_day_9 = state.line_mark("T5").dirty_per_unit
    accrued_day_9 = state.line_mark("T5").accrued_per_unit
    nav_before, cash_before = state.nav(), state.free_cash()
    t5_before = state.carrying_value("T5")

    (payment,) = receive_coupons(state, 10)
    face = state.portfolio.opening_faces["T5"]
    coupon = 0.03625 / 2.0
    assert payment.line_id == "T5"
    assert payment.quantity == pytest.approx(face, abs=1e-12)
    pledged = state.inventory.at("T5", REPO_POOL)
    assert payment.quantities_by_location[REPO_POOL.label()] == pytest.approx(pledged, abs=1e-15)
    assert payment.quantities_by_location[FREE.label()] + pledged == pytest.approx(face, abs=1e-12)
    assert payment.amount == pytest.approx(face * coupon, abs=1e-12)
    assert payment.amount == pytest.approx(0.716795, abs=5e-7)
    assert state.free_cash() - cash_before == pytest.approx(payment.amount, abs=1e-12)
    assert t5_before - state.carrying_value("T5") == pytest.approx(payment.amount, abs=1e-12)
    assert state.nav() == pytest.approx(nav_before, abs=1e-12)
    pnl = state.ledger.attribution(10)
    assert pnl[COUPONS] == pytest.approx(payment.amount, abs=1e-12)
    assert pnl[ACCRUED] == pytest.approx(-payment.amount, abs=1e-12)
    mid_day = reconcile(state, path[9])
    assert mid_day.day == 10
    assert mid_day.nav_change == pytest.approx(0.0, abs=TOLERANCE)

    revaluation = revalue(state, path[10], 10)
    report = reconcile(state, path[10])
    assert accrued_day_9 * PRICE_BASIS == pytest.approx(1.8125 * 183 / 184, abs=1e-12)
    assert state.line_mark("T5").accrued_per_unit == 0.0
    expected_accrued = face * coupon / 184
    assert revaluation.line("T5").accrued_change == pytest.approx(expected_accrued, abs=1e-12)
    dirty_day_10 = state.line_mark("T5").dirty_per_unit
    assert dirty_day_9 - dirty_day_10 > 0.99 * coupon
    assert dirty_day_9 - dirty_day_10 < coupon
    assert report.attribution[COUPONS] == pytest.approx(payment.amount, abs=1e-12)
    assert report.attribution_residual == pytest.approx(0.0, abs=TOLERANCE)
    assert state.ledger.balance(FREE_CASH) == pytest.approx(10.0 + payment.amount, abs=TOLERANCE)


def test_parallel_rise_of_100_basis_points() -> None:
    """Every Treasury node +1% at the as-of close.

    A note's value moves exactly to sum CF_i P_i exp(-m_i 0.01): with value V, modified
    duration D and convexity C (curve-time moments of the cash flows),
    T2:  V 30, D 1.948866, C 3.8555:  -D V dy = -0.584660, exact -0.578915;
    T5:  V 40, D 4.576441, C 22.387:  -D V dy = -1.830576, exact -1.786534;
    T10: V 20, D 8.139600, C 74.898:  -D V dy = -1.627920, exact -1.555346.
    The exact change lies between -D V dy and V (-D dy + C dy^2 / 2). The pay-fixed swaps
    gain 1.367882 each; the short forwards lose 0.050347 (A) and 0.025174 (B) as the strike's
    discount factor falls. Equities are unchanged. NAV -1.260551."""
    state = open_reference().state
    as_of = state.market_state
    context = state.context()
    curve = as_of.treasury_curve()
    shift = 0.01
    shocked = market_state_on(state, as_of, 0, node_changes=(shift,) * len(as_of.node_rates))
    revaluation = revalue(state, shocked, 0)
    report = reconcile(state, shocked)
    for line in ("T2", "T5", "T10"):
        note = state.portfolio.note(line)
        flows = note.cash_flows(context)
        quantity = state.valued_quantity(line)
        weights = [(cf * curve.discount_between(as_of.date, pay), pay) for pay, cf in flows]
        exact = (
            quantity
            / PRICE_BASIS
            * math.fsum(w * math.expm1(-curve_time(as_of.date, pay) * shift) for w, pay in weights)
        )
        total = math.fsum(w for w, _ in weights)
        convexity = math.fsum(w * curve_time(as_of.date, pay) ** 2 for w, pay in weights) / total
        value = revaluation.line(line).previous_value
        duration = note.modified_duration(context)
        change = revaluation.line(line).value - value
        assert change == pytest.approx(exact, abs=1e-12)
        assert -duration * value * shift < change
        assert change < value * (-duration * shift + 0.5 * convexity * shift**2)
        assert abs(change / (-duration * value * shift) - 1.0) < 0.05
    assert revaluation.line("EQ").clean_change == 0.0
    shocked_context = state.context()
    for swap in state.portfolio.swaps:
        assert isinstance(swap, OvernightIndexSwap)
        assert swap.value(shocked_context) == pytest.approx(1.367882, abs=5e-7)
    assert revaluation.netting_set(DEALER_A).change > 0.0
    assert revaluation.netting_set(DEALER_B).change > 0.0
    assert report.passed
    assert report.nav_change == pytest.approx(-1.260551, abs=5e-7)
    assert report.attribution_residual == pytest.approx(0.0, abs=TOLERANCE)


def test_revaluation_rejects_inconsistent_inputs() -> None:
    state = open_reference().state
    as_of = state.market_state
    wrong_day = market_state_on(state, as_of, 2)
    with pytest.raises(RevaluationError):
        revalue(state, wrong_day, 1)
    with pytest.raises(RevaluationError):
        revalue(state, as_of, 1)
    revalue(state, market_state_on(state, as_of, 2), 2)
    with pytest.raises(RevaluationError):
        revalue(state, market_state_on(state, as_of, 1), 1)


def test_missing_fixing_is_reported() -> None:
    """A started swap period needs the fixing of every business day since the effective
    date (2026-01-05, day 2): valuing day 4 without days 2 and 3 is refused, unchanged."""
    state = open_reference().state
    as_of = state.market_state
    entries = len(state.ledger.entries)
    with pytest.raises(RevaluationError, match="fixing"):
        revalue(state, market_state_on(state, as_of, 4), 4)
    assert len(state.ledger.entries) == entries
    assert state.market_state == as_of


def test_coupon_after_its_close_is_refused() -> None:
    state = open_reference().state
    path = flat_path(state.market_state, state.grid)
    for day in range(1, 10):
        revalue(state, path[day], day)
    receive_coupons(state, 10)
    revalue(state, path[10], 10)
    cash = state.free_cash()
    with pytest.raises(RevaluationError):
        receive_coupons(state, 10)
    assert state.free_cash() == cash


def test_a_coupon_is_received_once() -> None:
    """A second receipt of the day-10 coupon of T5 before the close is refused and posts
    nothing; the close then reconciles with the coupon booked once (NAV change of the day
    is the day's carry, not carry plus a second 0.716795)."""
    state = open_reference().state
    path = flat_path(state.market_state, state.grid)
    for day in range(1, 10):
        revalue(state, path[day], day)
    (payment,) = receive_coupons(state, 10)
    cash, entries = state.free_cash(), len(state.ledger.entries)
    mark = state.line_mark("T5")
    with pytest.raises(RevaluationError, match="already"):
        receive_coupons(state, 10)
    assert state.free_cash() == cash
    assert len(state.ledger.entries) == entries
    assert state.line_mark("T5") == mark
    revalue(state, path[10], 10)
    reconcile(state, path[10])
    assert state.ledger.attribution(10)[COUPONS] == pytest.approx(payment.amount, abs=1e-12)


def test_a_close_past_an_unreceived_coupon_is_refused() -> None:
    """Revaluing day 10 without receiving the T5 coupon is refused and leaves the state
    unchanged; so is a jump from day 9 to day 11 across the payment date."""
    state = open_reference().state
    path = flat_path(state.market_state, state.grid)
    for day in range(1, 10):
        revalue(state, path[day], day)
    entries, marked = len(state.ledger.entries), state.market_state
    with pytest.raises(RevaluationError, match="not been received"):
        revalue(state, path[10], 10)
    with pytest.raises(RevaluationError, match="not been received"):
        revalue(state, path[11], 11)
    assert len(state.ledger.entries) == entries
    assert state.market_state == marked
    receive_coupons(state, 10)
    revalue(state, path[10], 10)
    reconcile(state, path[10])


def test_no_coupon_settles_after_a_liquidity_failure() -> None:
    state = open_reference().state
    path = flat_path(state.market_state, state.grid)
    for day in range(1, 10):
        revalue(state, path[day], day)
    state.record_liquidity_failure(
        LiquidityFailureRecord(
            day=9,
            position=EventPosition.CASH_DEADLINE,
            obligation="variation_margin",
            counterparty=DEALER_A,
            unmet_amount=0.5,
            free_cash=0.0,
            free_inventory_value=state.free_inventory_value(),
            nav=state.nav(),
        )
    )
    cash = state.free_cash()
    with pytest.raises(RevaluationError):
        receive_coupons(state, 10)
    assert state.free_cash() == cash
