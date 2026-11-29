"""Revaluation at the close and coupons on held lines."""

from __future__ import annotations

import dataclasses
import datetime as dt
import math

import pytest
from institution_settings import (
    DEALER_A,
    DEALER_B,
    TOLERANCE,
    market_state_on,
    open_plain,
    open_reference,
    reference_config,
    reference_parameters,
)

from marginbound.config.schema import BusinessDayConvention, FundConfig
from marginbound.config.schema import Location as ConfigLocation
from marginbound.institution.accounts import FREE_CASH, Account, AccountType, AttributionCategory
from marginbound.institution.inventory import (
    FREE,
    PENDING_SALE,
    REPO_POOL,
    SOLD_AWAITING_DELIVERY,
    STANDBY_POOL,
    Inventory,
    Location,
    custodian,
)
from marginbound.institution.ledger import Entry, EntryCategory, Ledger
from marginbound.institution.positions import EventPosition
from marginbound.institution.postings import (
    book_coupon_receivable,
    opening_balance,
    settle_coupon_receivable,
)
from marginbound.institution.reconciliation import reconcile
from marginbound.institution.revaluation import (
    RetainedCoupon,
    RevaluationError,
    coupons_retained_on_sale,
    receive_coupons,
    revalue,
)
from marginbound.institution.state import InstitutionState, LineMark, LiquidityFailureRecord
from marginbound.instruments.context import OvernightFixings, ValuationContext
from marginbound.instruments.forward import EquityForward
from marginbound.instruments.portfolio import build_portfolio
from marginbound.instruments.swap import OvernightIndexSwap
from marginbound.instruments.treasury import (
    PRICE_BASIS,
    TreasuryNote,
    par_coupon,
    round_down_coupon,
)
from marginbound.market.calendar import BusinessCalendar, simulation_grid
from marginbound.market.daycount import curve_time
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.state import MarketState, flat_path

CLEAN = AttributionCategory.CLEAN_PRICE
ACCRUED = AttributionCategory.ACCRUED_INTEREST
COUPONS = AttributionCategory.COUPONS
DERIVATIVES = AttributionCategory.DERIVATIVE_VALUE


def _derivative_balance(state: InstitutionState, dealer: str) -> float:
    receivable = state.ledger.balance(Account(AccountType.DERIVATIVE_RECEIVABLE, dealer))
    payable = state.ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer))
    return receivable - payable


def _calendar() -> BusinessCalendar:
    return BusinessCalendar.from_time_settings(reference_config().time)


def _as_of_market() -> MarketState:
    return MarketState.from_parameters(
        reference_parameters(), reference_config().equity.index_level
    )


def _as_of_context() -> ValuationContext:
    spread = sofr_spread_from_parameters(reference_parameters())
    return ValuationContext(_as_of_market(), spread, _calendar())


def _hand_dirty(note: TreasuryNote, market: MarketState, calendar: BusinessCalendar) -> float:
    """``sum (100 c / 2) P_T(t, pay_i) + 100 P_T(t, pay_maturity)`` over coupons with an
    unadjusted date after ``t``, each paid on the following business day; per 100 face."""
    t, curve = market.date, market.treasury_curve()
    terms = []
    for coupon in note.coupon_dates_after(t):
        payment = calendar.adjust(coupon, BusinessDayConvention.FOLLOWING)
        amount = PRICE_BASIS * note.coupon_rate / 2.0
        if coupon == note.maturity:
            amount += PRICE_BASIS
        terms.append(amount * curve.discount_between(t, payment))
    return math.fsum(terms)


def _hand_accrued(note: TreasuryNote, day: dt.date) -> float:
    """``(100 c / 2) (t - U_prev) / (U_next - U_prev)`` on unadjusted dates; per 100 face."""
    start, end = note.previous_coupon_date(day), note.next_coupon_date(day)
    return PRICE_BASIS * note.coupon_rate / 2.0 * (day - start).days / (end - start).days


def _hand_coupon_rate(note: TreasuryNote) -> float:
    """As-of par coupon of the note's maturity rounded down to one eighth of one percent."""
    return round_down_coupon(par_coupon(note.line_id, note.maturity, _as_of_context()))


def _hand_faces(config: FundConfig, notes: tuple[TreasuryNote, ...]) -> dict[str, float]:
    """Face of each note: configured opening market value / (hand dirty at the as-of / 100)."""
    market, calendar = _as_of_market(), _calendar()
    values = {line.line_id: line.opening_market_value for line in config.treasuries}
    return {
        note.line_id: values[note.line_id] / (_hand_dirty(note, market, calendar) / PRICE_BASIS)
        for note in notes
    }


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

    Every expected value is recomputed from the as-of inputs and the instruments' terms:

    * notes, face ``F = MV_0 / (D_0 / 100)``: clean change ``F ((D_1 - A_1) - (D_0 - A_0)) /
      100`` and accrued change ``F (A_1 - A_0) / 100``, with ``D`` the hand dirty price and
      ``A`` the hand ACT/ACT accrued interest;
    * equities: ``(40 / 100) (110 - 100) = 4.00``;
    * forward k: ``-N_k (S_1 / S_0 - P_S(t_1, T_F) / P_S(t_0, T_F))``; swaps valued afresh on
      the day-1 market (before their effective date);
    * NAV change = the sum of the three, about 1.025451, all to 1e-9."""
    config = reference_config()
    state = open_reference().state
    as_of = _as_of_market()
    calendar = _calendar()
    spread = sofr_spread_from_parameters(reference_parameters())
    move = dataclasses.replace(as_of, date=state.grid.date_of(1), day=1, equity_index=110.0)
    assert market_state_on(state, state.market_state, 1, equity_index=110.0) == move
    nav_before = state.nav()
    revaluation = revalue(state, move, 1)
    report = reconcile(state, move)

    notes = state.portfolio.notes
    faces = _hand_faces(config, notes)
    clean_changes: dict[str, float] = {}
    accrued_changes: dict[str, float] = {}
    for note in notes:
        assert note.coupon_rate == _hand_coupon_rate(note)
        d0, d1 = _hand_dirty(note, as_of, calendar), _hand_dirty(note, move, calendar)
        a0, a1 = _hand_accrued(note, as_of.date), _hand_accrued(note, move.date)
        face = faces[note.line_id]
        clean_changes[note.line_id] = face * ((d1 - a1) - (d0 - a0)) / PRICE_BASIS
        accrued_changes[note.line_id] = face * (a1 - a0) / PRICE_BASIS
        line = revaluation.line(note.line_id)
        assert line.quantity == pytest.approx(face, abs=1e-9)
        assert line.clean_change == pytest.approx(clean_changes[note.line_id], abs=1e-9)
        assert line.accrued_change == pytest.approx(accrued_changes[note.line_id], abs=1e-9)
    equity_change = config.equity.opening_market_value / config.equity.index_level * (110.0 - 100.0)
    clean_changes["EQ"] = equity_change
    assert revaluation.line("EQ").clean_change == pytest.approx(equity_change, abs=1e-9)

    fresh = ValuationContext(move, spread, calendar, OvernightFixings.from_states((as_of, move)))
    p0_curve, p1_curve = as_of.sofr_curve(spread), move.sofr_curve(spread)
    values: dict[str, float] = {}
    for dealer in (DEALER_A, DEALER_B):
        total = []
        for trade in state.portfolio.netting_set_trades(dealer):
            if isinstance(trade, EquityForward):
                p0 = p0_curve.discount_between(as_of.date, trade.settlement_date)
                p1 = p1_curve.discount_between(move.date, trade.settlement_date)
                exact = -trade.notional * (110.0 / 100.0 - p1 / p0)
                assert trade.value(fresh) == pytest.approx(exact, abs=1e-12)
                total.append(exact)
            else:
                assert isinstance(trade, OvernightIndexSwap)
                total.append(trade.value(fresh))
        values[dealer] = math.fsum(total)
        assert revaluation.netting_set(dealer).value == pytest.approx(values[dealer], abs=1e-9)
        assert _derivative_balance(state, dealer) == pytest.approx(values[dealer], abs=1e-9)

    expected_clean = math.fsum(clean_changes.values())
    expected_accrued = math.fsum(accrued_changes.values())
    expected_derivatives = math.fsum(values.values())
    assert report.attribution[CLEAN] == pytest.approx(expected_clean, abs=1e-9)
    assert report.attribution[ACCRUED] == pytest.approx(expected_accrued, abs=1e-9)
    assert report.attribution[DERIVATIVES] == pytest.approx(expected_derivatives, abs=1e-9)
    expected_nav_change = expected_clean + expected_accrued + expected_derivatives
    assert state.nav() - nav_before == pytest.approx(expected_nav_change, abs=1e-9)
    assert report.nav_change == pytest.approx(expected_nav_change, abs=1e-9)
    assert report.attribution_residual == pytest.approx(0.0, abs=TOLERANCE)


def test_coupon_on_pledged_collateral_reference_setting() -> None:
    """Day-10 coupon of T5 (2026-01-15) on the flat path, every expected value recomputed
    from the as-of inputs and the note's terms.

    Coupon rate: the as-of par rate rounded down to 1/8% (3.625%). Face
    ``F = 40 / (D_0 / 100)`` (about 39.547321), of which ``25 / (D_0 / 100)`` is in the repo
    pool; cash ``F c / 2`` (about 0.716795) for the whole face, pledged part included. At 6a:
    cash up and securities T5 down by that amount, NAV unchanged; coupons up and accrued
    interest down by it. Accrued at the day-9 close is ``(100 c / 2) 183 / 184``, zero at the
    day-10 close, so the day-10 accrued change is ``F (c / 2) / 184``, one day of accrual.
    The dirty price, the hand ``D`` on the day-9 and day-10 markets, falls from about
    101.307245 to 99.506351 per 100. Tolerance 1e-9."""
    config = reference_config()
    state = open_reference().state
    calendar = _calendar()
    path = flat_path(_as_of_market(), state.grid)
    note = state.portfolio.note("T5")
    rate = _hand_coupon_rate(note)
    assert rate == 0.03625
    d0 = _hand_dirty(note, path[0], calendar)
    face = 40.0 / (d0 / PRICE_BASIS)
    pledged_face = 25.0 / (d0 / PRICE_BASIS)
    cash = face * rate / 2.0
    for day in range(1, 10):
        assert receive_coupons(state, day) == ()
        revalue(state, path[day], day)
        reconcile(state, path[day])
    d9, d10 = _hand_dirty(note, path[9], calendar), _hand_dirty(note, path[10], calendar)
    a9 = _hand_accrued(note, path[9].date)
    assert state.line_mark("T5").dirty_per_unit == pytest.approx(d9 / PRICE_BASIS, abs=1e-9)
    assert state.line_mark("T5").accrued_per_unit == pytest.approx(a9 / PRICE_BASIS, abs=1e-12)
    assert a9 == pytest.approx(PRICE_BASIS * rate / 2.0 * 183 / 184, abs=1e-12)
    nav_before, cash_before = state.nav(), state.free_cash()
    t5_before = state.carrying_value("T5")

    (payment,) = receive_coupons(state, 10)
    assert payment.line_id == "T5"
    assert payment.coupon_date == payment.payment_date == dt.date(2026, 1, 15)
    assert payment.quantity == pytest.approx(face, abs=1e-9)
    assert payment.quantities_by_location[REPO_POOL.label()] == pytest.approx(
        pledged_face, abs=1e-9
    )
    assert payment.quantities_by_location[FREE.label()] == pytest.approx(
        face - pledged_face, abs=1e-9
    )
    assert payment.per_unit == rate / 2.0
    assert payment.amount == pytest.approx(cash, abs=1e-9)
    assert state.free_cash() - cash_before == pytest.approx(cash, abs=1e-9)
    assert t5_before - state.carrying_value("T5") == pytest.approx(cash, abs=1e-9)
    assert state.nav() == pytest.approx(nav_before, abs=1e-12)
    pnl = state.ledger.attribution(10)
    assert pnl[COUPONS] == pytest.approx(cash, abs=1e-9)
    assert pnl[ACCRUED] == pytest.approx(-cash, abs=1e-9)
    mid_day = reconcile(state, path[9])
    assert mid_day.day == 10
    assert mid_day.nav_change == pytest.approx(0.0, abs=TOLERANCE)

    revaluation = revalue(state, path[10], 10)
    report = reconcile(state, path[10])
    assert state.line_mark("T5").accrued_per_unit == 0.0
    accrued_change = face * (0.0 - (a9 - PRICE_BASIS * rate / 2.0)) / PRICE_BASIS
    assert accrued_change == pytest.approx(face * rate / 2.0 / 184, abs=1e-12)
    assert revaluation.line("T5").accrued_change == pytest.approx(accrued_change, abs=1e-9)
    clean_change = face * ((d10 - 0.0) - (d9 - a9)) / PRICE_BASIS
    assert revaluation.line("T5").clean_change == pytest.approx(clean_change, abs=1e-9)
    assert state.line_mark("T5").dirty_per_unit == pytest.approx(d10 / PRICE_BASIS, abs=1e-9)
    assert state.carrying_value("T5") == pytest.approx(face * d10 / PRICE_BASIS, abs=1e-9)
    assert report.attribution[COUPONS] == pytest.approx(cash, abs=1e-9)
    assert report.attribution_residual == pytest.approx(0.0, abs=TOLERANCE)
    assert state.ledger.balance(FREE_CASH) == pytest.approx(config.opening_cash + cash, abs=1e-9)
    (record,) = state.coupon_records()
    assert (record.line_id, record.coupon_date, record.payment_date) == (
        "T5",
        dt.date(2026, 1, 15),
        dt.date(2026, 1, 15),
    )
    assert record.per_unit == rate / 2.0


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


# A coupon date that is not a business day ---------------------------------------------

COUPON_SETTLEMENT = EventPosition.SECURITIES_INFLOWS
CUM_DAY = 11
"""2026-01-16, the last business day before 17, 18 and 19 January 2026."""
PAYMENT_DAY = 12
"""2026-01-20: 17-18 January is a weekend and 19 January a holiday."""
WINDOW_END = 14


@dataclasses.dataclass(frozen=True)
class WeekendCoupon:
    """T5 moved to a maturity whose January 2026 coupon is not a business day.

    ``days_before`` is the calendar days from the cum day to the coupon date, ``days_after``
    those from the coupon date to payment; the periods around it have 184 and 181 days.
    """

    name: str
    maturity: dt.date
    coupon: dt.date
    days_before: int
    days_after: int


WEEKEND_COUPONS = (
    WeekendCoupon("saturday", dt.date(2031, 1, 17), dt.date(2026, 1, 17), 1, 3),
    WeekendCoupon("sunday", dt.date(2031, 1, 18), dt.date(2026, 1, 18), 2, 2),
    WeekendCoupon("holiday", dt.date(2031, 1, 19), dt.date(2026, 1, 19), 3, 1),
)
WEEKEND_IDS = [case.name for case in WEEKEND_COUPONS]
PREVIOUS_PERIOD_DAYS = 184
NEXT_PERIOD_DAYS = 181


def _config_with_t5_maturing(maturity: dt.date) -> FundConfig:
    data = reference_config().model_dump(mode="json")
    for line in data["treasuries"]:
        if line["line_id"] == "T5":
            later = (maturity.month + 5) % 12 + 1
            line["maturity"] = maturity.isoformat()
            line["description"] = f"Treasury note maturing {maturity.isoformat()}"
            line["coupon_month_days"] = sorted(
                (f"{maturity.month:02d}-{maturity.day:02d}", f"{later:02d}-{maturity.day:02d}")
            )
            line["coupon_payments"] = []
    return FundConfig.model_validate(data)


def _location(location: ConfigLocation, dealer: str | None) -> Location:
    match location:
        case ConfigLocation.FREE:
            return FREE
        case ConfigLocation.REPO_POOL:
            return REPO_POOL
        case ConfigLocation.STANDBY_POOL:
            return STANDBY_POOL
        case ConfigLocation.CUSTODIAN:
            assert dealer is not None
            return custodian(dealer)


def _open_with_t5_maturing(maturity: dt.date) -> InstitutionState:
    """Reference fund with T5 maturing on ``maturity``, opened at the as-of close.

    Instruments are built from the configuration at the as-of market; quantities are the
    configured market values over the unit dirty values; opening balances are posted
    against opening equity; the opening reconciles."""
    config = _config_with_t5_maturing(maturity)
    parameters = reference_parameters()
    calendar = _calendar()
    spread = sofr_spread_from_parameters(parameters)
    as_of = _as_of_market()
    fixings = OvernightFixings({as_of.date: as_of.overnight_rate})
    context = ValuationContext(as_of, spread, calendar, fixings)
    portfolio = build_portfolio(config, as_of, spread, calendar)
    inventory = Inventory()
    for holding in config.inventory:
        quantity = holding.market_value / portfolio.unit_value(holding.line_id, context)
        location = _location(holding.location, holding.dealer_id)
        inventory.receive(0, EventPosition.OPEN, holding.line_id, quantity, location, "opening")
    entries = list(opening_balance(FREE_CASH, config.opening_cash))
    for line_id in portfolio.line_ids:
        value = inventory.valued(line_id) * portfolio.unit_value(line_id, context)
        entries.extend(opening_balance(Account(AccountType.SECURITIES, line_id), value))
    for tranche in config.repo.tranches:
        account = Account(AccountType.REPO_PRINCIPAL, tranche.tranche_id)
        entries.extend(opening_balance(account, tranche.principal))
    ledger = Ledger()
    ledger.post_all(entries)
    marks = {
        line_id: LineMark(
            line_id,
            portfolio.unit_value(line_id, context),
            0.0
            if line_id == portfolio.equity.line_id
            else portfolio.note(line_id).accrued_interest(context) / PRICE_BASIS,
        )
        for line_id in portfolio.line_ids
    }
    state = InstitutionState(
        configuration=config,
        portfolio=portfolio,
        calendar=calendar,
        grid=simulation_grid(config.time),
        spread=spread,
        ledger=ledger,
        inventory=inventory,
        _market_state=as_of,
        _fixings=fixings,
        _line_marks=marks,
        _netting_set_values=dict.fromkeys(portfolio.netting_sets, 0.0),
    )
    reconcile(state, as_of)
    return state


def _hand_carry(
    state: InstitutionState,
    path: tuple[MarketState, ...],
    faces: dict[str, float],
    day: int,
) -> float:
    """NAV change of a day recomputed from the instruments and the two closing markets.

    Notes: ``F (D_t + coupon paid on t - D_t-1) / 100`` with the hand dirty price; equity:
    units times the index change; netting sets: values on fresh contexts carrying the
    overnight fixings of the path."""
    calendar = _calendar()
    spread = sofr_spread_from_parameters(reference_parameters())
    before, after = path[day - 1], path[day]
    terms = []
    for note in state.portfolio.notes:
        coupon = note.coupon_on(after.date, calendar)
        change = _hand_dirty(note, after, calendar) + coupon - _hand_dirty(note, before, calendar)
        terms.append(faces[note.line_id] * change / PRICE_BASIS)
    units = reference_config().equity.opening_market_value / reference_config().equity.index_level
    terms.append(units * (after.equity_index - before.equity_index))
    contexts = [
        ValuationContext(market, spread, calendar, OvernightFixings.from_states(path[: d + 1]))
        for d, market in ((day - 1, before), (day, after))
    ]
    for trade in state.portfolio.trades:
        terms.append(trade.value(contexts[1]) - trade.value(contexts[0]))
    return math.fsum(terms)


@pytest.mark.parametrize("case", WEEKEND_COUPONS, ids=WEEKEND_IDS)
def test_held_line_through_a_non_business_coupon_date(case: WeekendCoupon) -> None:
    """T5 with its coupon on a Saturday, a Sunday or the 19 January holiday, flat path.

    The coupon ``F c / 2`` is paid in cash on 20 January (day 12) on the face held through
    the 16 January close (day 11), pledged part included; nothing is paid on the other days.
    Each day's NAV change equals the carry recomputed from the instruments, so there is no
    jump at the coupon date or at payment, and every day reconciles. Over days 1 to 14 the
    accrued changes of T5 sum to ``F/100`` times its coupon income,
    ``(100 c / 2) ((U - t_0) / 184 + (t_14 - U) / 181)``; the coupon itself is attributed
    to coupons out of accrued interest. On day 12 alone the T5 accrued change is
    ``F/100 (100 c / 2) (days_before / 184 + days_after / 181)``. Tolerance 1e-9."""
    state = _open_with_t5_maturing(case.maturity)
    calendar = _calendar()
    note = state.portfolio.note("T5")
    rate = _hand_coupon_rate(note)
    assert note.coupon_rate == rate
    assert not calendar.is_business_day(case.coupon)
    assert state.grid.date_of(CUM_DAY) == note.last_cum_coupon_date(case.coupon, calendar)
    assert state.grid.date_of(PAYMENT_DAY) == note.payment_date(case.coupon, calendar)
    faces = _hand_faces(state.configuration, state.portfolio.notes)
    face = faces["T5"]
    regular = PRICE_BASIS * rate / 2.0
    path = flat_path(_as_of_market(), state.grid)
    accrued_changes, income_attributed = [], []
    for day in range(1, WINDOW_END + 1):
        nav, cash = state.nav(), state.free_cash()
        payments = receive_coupons(state, day)
        if day == PAYMENT_DAY:
            (payment,) = payments
            assert (payment.coupon_date, payment.payment_date) == (
                case.coupon,
                state.grid.date_of(PAYMENT_DAY),
            )
            assert payment.quantity == pytest.approx(face, abs=1e-9)
            assert payment.amount == pytest.approx(face * rate / 2.0, abs=1e-9)
            assert state.free_cash() - cash == pytest.approx(face * rate / 2.0, abs=1e-9)
            assert state.nav() == pytest.approx(nav, abs=1e-12)
        else:
            assert payments == ()
        revaluation = revalue(state, path[day], day)
        report = reconcile(state, path[day])
        assert report.passed
        expected = _hand_carry(state, path, faces, day)
        assert state.nav() - nav == pytest.approx(expected, abs=1e-9)
        assert report.nav_change == pytest.approx(expected, abs=1e-9)
        dirty = _hand_dirty(note, path[day], calendar)
        assert state.carrying_value("T5") == pytest.approx(face * dirty / PRICE_BASIS, abs=1e-9)
        accrued_changes.append(revaluation.line("T5").accrued_change)
        income_attributed.append(report.attribution[COUPONS] + report.attribution[ACCRUED])
        if day == CUM_DAY:
            assert note.coupon_value(state.context(), state.grid.date_of(PAYMENT_DAY)) < regular
            assert state.line_mark("T5").accrued_per_unit == pytest.approx(
                regular
                * (PREVIOUS_PERIOD_DAYS - case.days_before)
                / PREVIOUS_PERIOD_DAYS
                / PRICE_BASIS,
                abs=1e-12,
            )
        if day == PAYMENT_DAY:
            one_day = face / PRICE_BASIS * regular
            fraction = case.days_before / PREVIOUS_PERIOD_DAYS
            fraction += case.days_after / NEXT_PERIOD_DAYS
            assert revaluation.line("T5").accrued_change == pytest.approx(
                one_day * fraction, abs=1e-9
            )
            assert report.attribution[COUPONS] == pytest.approx(face * rate / 2.0, abs=1e-9)
    as_of, end = state.grid.date_of(0), state.grid.date_of(WINDOW_END)
    income = regular * (
        (case.coupon - as_of).days / PREVIOUS_PERIOD_DAYS
        + (end - case.coupon).days / NEXT_PERIOD_DAYS
    )
    assert math.fsum(accrued_changes) == pytest.approx(face * income / PRICE_BASIS, abs=1e-9)
    total_income = []
    for other in state.portfolio.notes:
        if other.line_id == "T5":
            total_income.append(face * income / PRICE_BASIS)
        else:
            change = _hand_accrued(other, end) - _hand_accrued(other, as_of)
            total_income.append(faces[other.line_id] * change / PRICE_BASIS)
    assert math.fsum(income_attributed) == pytest.approx(math.fsum(total_income), abs=1e-9)
    (record,) = state.coupon_records()
    assert (record.line_id, record.coupon_date) == ("T5", case.coupon)
    assert record.payment_date == state.grid.date_of(PAYMENT_DAY)


def _sell(
    state: InstitutionState, line: str, quantity: float, day: int
) -> tuple[float, tuple[RetainedCoupon, ...]]:
    """Execute at the close of ``day`` a sale of free quantity settling on ``day + 1``.

    Books the sale receivable at the proceeds and a coupon receivable for each coupon kept;
    returns the proceeds and the retained coupons."""
    note = state.portfolio.note(line)
    settlement = state.grid.date_of(day + 1)
    proceeds = quantity * note.ex_coupon_proceeds(state.context(), settlement) / PRICE_BASIS
    retained = coupons_retained_on_sale(state, line, quantity, day + 1)
    state.inventory.execute_sale(day, EventPosition.CLOSE, line, quantity, PENDING_SALE, "sale")
    entries = [
        Entry(
            day,
            EventPosition.CLOSE,
            EntryCategory.DERECOGNITION,
            Account(AccountType.SALE_RECEIVABLE, line),
            Account(AccountType.SECURITIES, line),
            proceeds,
            contract=line,
            memo="sale executed at the close",
        )
    ]
    for coupon in retained:
        entries.extend(book_coupon_receivable(day, EventPosition.CLOSE, line, coupon.value))
    state.ledger.post_all(entries)
    return proceeds, retained


@dataclasses.dataclass(frozen=True)
class SaleCase:
    """Sale of half the free T5 face executed at the close of ``execution_day``."""

    name: str
    maturity: dt.date
    execution_day: int
    retained: bool


SALE_CASES = (
    SaleCase("settles before the coupon date", dt.date(2031, 1, 17), CUM_DAY - 1, False),
    SaleCase("settles on the payment date after it", dt.date(2031, 1, 17), CUM_DAY, True),
    SaleCase("executes on the payment date", dt.date(2031, 1, 17), PAYMENT_DAY, False),
    SaleCase("settles on a business-day coupon date", dt.date(2031, 1, 15), 9, True),
)


@pytest.mark.parametrize("case", SALE_CASES, ids=[case.name for case in SALE_CASES])
def test_sale_across_a_coupon_date_gives_the_coupon_to_the_right_party(case: SaleCase) -> None:
    """Half of the free T5 face ``q`` is sold at the close of day ``e``, settling ``e + 1``.

    * Settling before the unadjusted coupon date the buyer takes the coupon: proceeds are
      ``q D_e / 100`` (coupon included) and the fund is paid ``(F - q) c / 2`` only.
    * Settling on or after it the fund keeps the coupon on ``q``: a receivable of
      ``q (100 c / 2) P_T(t_e, pay) / 100`` is booked, proceeds are ``q (D_e - (100 c / 2)
      P_T(t_e, pay)) / 100``, and on the payment date the fund is paid ``F c / 2`` in all,
      the receivable trued up to face through accrued interest.
    * Executed on the payment date the line is already ex-coupon: the coupon on the whole
      face was received that morning and proceeds ``q D_e / 100`` exclude it; the buyer
      pays accrued interest counted from the unadjusted coupon date.

    Every day reconciles. Tolerance 1e-9."""
    state = (
        open_reference().state if case.maturity.day == 15 else _open_with_t5_maturing(case.maturity)
    )
    calendar = _calendar()
    note = state.portfolio.note("T5")
    coupon_date = next(c for c in note.coupon_dates_after(state.grid.date_of(0)))
    payment_day = state.grid.day_of(note.payment_date(coupon_date, calendar))
    faces = _hand_faces(state.configuration, state.portfolio.notes)
    face = faces["T5"]
    regular = PRICE_BASIS * note.coupon_rate / 2.0
    path = flat_path(_as_of_market(), state.grid)
    sold = 0.5 * state.inventory.free("T5")
    proceeds = 0.0
    retained: tuple[RetainedCoupon, ...] = ()
    coupon_cash = 0.0
    for day in range(1, payment_day + 3):
        cash = state.free_cash()
        payments = receive_coupons(state, day)
        if day == case.execution_day + 1:
            state.ledger.post(
                Entry(
                    day,
                    COUPON_SETTLEMENT,
                    EntryCategory.SALE_SETTLEMENT,
                    FREE_CASH,
                    Account(AccountType.SALE_RECEIVABLE, "T5"),
                    proceeds,
                    contract="T5",
                    memo="sale settled",
                )
            )
            state.inventory.deliver(
                day, COUPON_SETTLEMENT, "T5", sold, SOLD_AWAITING_DELIVERY, "sale settled"
            )
        if day == payment_day:
            for coupon in retained:
                entries = settle_coupon_receivable(
                    day, COUPON_SETTLEMENT, "T5", coupon.value, coupon.amount
                )
                state.ledger.post_all(entries)
            coupon_cash = state.free_cash() - cash
            if day == case.execution_day + 1:
                coupon_cash -= proceeds
            held = face - sold if case.execution_day < payment_day else face
            (payment,) = payments
            assert payment.quantity == pytest.approx(held, abs=1e-9)
        if day == case.execution_day:
            state.inventory.reserve_for_sale(day, EventPosition.DECISION, "T5", sold, "sale")
        revalue(state, path[day], day)
        if day == case.execution_day:
            proceeds, retained = _sell(state, "T5", sold, day)
            dirty = _hand_dirty(note, path[day], calendar)
            pay_date = state.grid.date_of(payment_day)
            discount = path[day].treasury_curve().discount_between(path[day].date, pay_date)
            if case.retained:
                (coupon,) = retained
                assert (coupon.coupon_date, coupon.payment_date) == (coupon_date, pay_date)
                assert coupon.value == pytest.approx(sold * regular * discount / 100, abs=1e-9)
                assert coupon.amount == pytest.approx(sold * regular / 100, abs=1e-12)
                expected = sold * (dirty - regular * discount) / PRICE_BASIS
            else:
                assert retained == ()
                expected = sold * dirty / PRICE_BASIS
            assert proceeds == pytest.approx(expected, abs=1e-9)
            if day >= payment_day:
                accrued = regular * (path[day].date - coupon_date).days / NEXT_PERIOD_DAYS
                assert note.accrued_interest(state.context()) == pytest.approx(accrued, abs=1e-12)
                clean = note.clean_price(state.context())
                assert proceeds == pytest.approx(sold * (clean + accrued) / 100, abs=1e-9)
        assert reconcile(state, path[day]).passed
    receivable = state.ledger.balance(Account(AccountType.COUPON_RECEIVABLE, "T5"))
    assert receivable == pytest.approx(0.0, abs=1e-12)
    if case.retained or case.execution_day >= payment_day:
        assert coupon_cash == pytest.approx(face * regular / PRICE_BASIS, abs=1e-9)
    else:
        assert coupon_cash == pytest.approx((face - sold) * regular / PRICE_BASIS, abs=1e-9)


def test_coupon_needs_the_close_of_the_cum_day() -> None:
    """The holder of a coupon is fixed at the close of the last business day before its
    unadjusted date: receiving the 20 January coupon of a note dated Saturday 17 January
    before the 16 January close is valued is refused, and posts nothing."""
    state = _open_with_t5_maturing(dt.date(2031, 1, 17))
    path = flat_path(_as_of_market(), state.grid)
    for day in range(1, CUM_DAY):
        receive_coupons(state, day)
        revalue(state, path[day], day)
    entries = len(state.ledger.entries)
    with pytest.raises(RevaluationError, match="not yet valued"):
        receive_coupons(state, PAYMENT_DAY)
    assert len(state.ledger.entries) == entries
    assert state.coupon_records() == ()


def test_retained_coupons_reject_invalid_requests() -> None:
    state = open_reference().state
    with pytest.raises(RevaluationError):
        coupons_retained_on_sale(state, "T5", 0.0, 1)
    with pytest.raises(RevaluationError):
        coupons_retained_on_sale(state, "EQ", 1.0, 1)
    with pytest.raises(RevaluationError):
        coupons_retained_on_sale(state, "T5", 1.0, state.grid.last_day + 1)
