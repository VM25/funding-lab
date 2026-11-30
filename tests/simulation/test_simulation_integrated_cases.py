"""Hand-calculated cases of the funding and margin contracts, end to end through the event
engine with every standard component on the same path.

Plain setting unless stated: notes at 100 with zero coupons (one unit of a note is worth
1.00), zero rates, spreads, fees and liquidation costs; free cash 10.00; repo pool T5 25 and
T10 20 against 40.00 of principal (overnight 16, term_1 12 due day 10, term_2 12 due day
20); independent amount T2 3.75 (dealer A, 3.60 required) and 2.25 (dealer B, 2.10); the
short forwards are 0.20 (A) and 0.10 (B) index units against 0.40 held. Reference setting:
the reference configuration at the calibrated as-of inputs, expected values as formulae in
those inputs. Every amount is asserted to 1e-9.
"""

from __future__ import annotations

import math

import pytest
from integration_testing import (
    DEALER_A,
    DEALER_B,
    LENDER,
    TOLERANCE,
    Integrated,
    conditions,
    config_with,
    flat,
    integrated,
    lattice_point,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
    scripted,
    shifted,
)

from marginbound.config.schema import CostLevel, FundConfig
from marginbound.funding.actions import (
    INDEPENDENT_AMOUNT,
    STANDBY,
    draw_standby,
    pledge,
    release,
    repay,
    sell,
)
from marginbound.funding.collateral import close_unit_value
from marginbound.funding.saleterms import sale_cost_in_force
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL, custodian
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.instruments.context import OvernightFixings, ValuationContext
from marginbound.instruments.forward import EquityForward
from marginbound.policies import ActionValidator
from marginbound.simulation import ObligationKind, ObligationStatus, PathStatus

PRICE_BASIS = 100.0
REPO_HAIRCUT = 0.05
STRESSED_HAIRCUT = 0.07
STANDBY_TREASURY_HAIRCUT = 0.07
SHORT_POOL_T5 = 22.2
"""T5 in the constructed repo pool: 22.2 + 20 = 42.2, covered at 5% (40.09), short at 7%."""


def _balance(run: Integrated, kind: AccountType, key: str | None = None) -> float:
    return run.opened.state.ledger.balance(Account(kind, key))


def _short_pool() -> FundConfig:
    return config_with(
        plain_config(),
        {
            "inventory.3.market_value": 40.0 - SHORT_POOL_T5,
            "inventory.4.market_value": SHORT_POOL_T5,
        },
    )


def _coverage_tests(run: Integrated, source: str = "repo") -> dict[int, dict[str, float]]:
    """Numeric details of a component's coverage test, by day."""
    tests: dict[int, dict[str, float]] = {}
    for event in run.events(source, "coverage_test"):
        assert event.detail is not None
        tests[event.day] = {
            key: float(value)
            for key, value in event.detail.items()
            if isinstance(value, int | float) and not isinstance(value, bool)
        }
        tests[event.day]["called"] = float(bool(event.detail["called"]))
    return tests


def _vm(run: Integrated, day: int) -> dict[str, float]:
    return {
        item.obligation.counterparty: item.obligation.amount
        for item in run.obligations(day, ObligationKind.VARIATION_MARGIN)
    }


# Variation margin ------------------------------------------------------------------------


def test_equity_move_plain() -> None:
    """Index +10% at the close of day 1: forwards -0.20 x 10 = -2.00 (A) and -1.00 (B),
    equity +0.40 x 10 = +4.00, so NAV(1) = 101.00. Calls of exactly 2.00 and 1.00 on day 2,
    paid at the cash deadline, A first; free cash 10 - 3 = 7.00; margin posted +3.00; NAV
    unchanged by the transfer."""
    opened = open_plain_funding()
    funding = conditions("normal", opened.state.configuration)
    run = integrated(opened, funding, path=shifted(flat(opened), 1, equity_factor=1.10))
    assert run.record.status is PathStatus.VALID
    calls = run.obligations(2, ObligationKind.VARIATION_MARGIN)
    assert [c.obligation.counterparty for c in calls] == [DEALER_A, DEALER_B]
    assert [c.obligation.amount for c in calls] == pytest.approx([2.00, 1.00], abs=TOLERANCE)
    assert all(c.status is ObligationStatus.PAID for c in calls)
    assert all(c.resolved is not None and c.resolved.day == 2 for c in calls)
    assert run.day(1).nav == pytest.approx(100.0 + 0.40 * 10.0 - 0.30 * 10.0, abs=TOLERANCE)
    assert run.day(2).nav == pytest.approx(run.day(1).nav, abs=TOLERANCE)
    assert run.day(2).free_cash == pytest.approx(10.0 - 3.0, abs=TOLERANCE)
    posted = _balance(run, AccountType.VARIATION_MARGIN_POSTED, DEALER_A) + _balance(
        run, AccountType.VARIATION_MARGIN_POSTED, DEALER_B
    )
    assert posted == pytest.approx(3.00, abs=TOLERANCE)


def test_equity_move_with_carry_reference() -> None:
    """Reference setting, index +10% at the close of day 1. Forward value from the exact
    expression V = -n (S_1 - K P_S(t_1, T_F)), K = S_0 / P_S(t_0, T_F), swap value from its
    valuation; call = ceil(-V_k(1) / 0.01) x 0.01. Each day's NAV change equals the sum of
    its attribution terms."""
    opened = open_reference_funding()
    state = opened.state
    path = shifted(flat(opened), 1, equity_factor=1.10)
    start = ValuationContext(
        path[0], state.spread, state.calendar, OvernightFixings.from_states(path[:1])
    )
    after = ValuationContext(
        path[1], state.spread, state.calendar, OvernightFixings.from_states(path[:2])
    )
    expected: dict[str, float] = {}
    for dealer in (DEALER_A, DEALER_B):
        value = 0.0
        for trade in state.portfolio.netting_set_trades(dealer):
            if isinstance(trade, EquityForward):
                s0, s1 = path[0].equity_index, path[1].equity_index
                strike = s0 / start.sofr_curve().discount_between(
                    path[0].date, trade.settlement_date
                )
                discount = after.sofr_curve().discount_between(path[1].date, trade.settlement_date)
                value += -(trade.notional / s0) * (s1 - strike * discount)
            else:
                value += trade.value(after)
        expected[dealer] = math.ceil(-value / 0.01 - 1e-9) * 0.01
    run = integrated(open_reference_funding(), conditions("normal", state.configuration), path=path)
    assert run.record.status is PathStatus.VALID
    calls = _vm(run, 2)
    assert calls[DEALER_A] == pytest.approx(expected[DEALER_A], abs=TOLERANCE)
    assert calls[DEALER_B] == pytest.approx(expected[DEALER_B], abs=TOLERANCE)
    assert (expected[DEALER_A], expected[DEALER_B]) == pytest.approx((2.01, 1.01), abs=TOLERANCE)
    navs = [100.0] + [run.day(d).nav for d in range(1, 31)]
    for day in range(1, 31):
        attribution = math.fsum(run.day(day).attribution.values())
        assert attribution == pytest.approx(navs[day] - navs[day - 1], abs=TOLERANCE)


@pytest.mark.parametrize(
    ("factor", "expected"),
    [
        (1.0100, {}),
        (1.012255, {}),
        (1.012745, {DEALER_A: 0.26}),
    ],
)
def test_minimum_transfer_and_rounding(factor: float, expected: dict[str, float]) -> None:
    """Dealer A's unrounded delivery is 0.20 x (factor - 1) x 100: 0.20 and 0.2451 are
    below the 0.25 minimum on the unrounded amount (no transfer); 0.2549 is transferred as
    0.26, rounded up. Dealer B's half of it is below the minimum in every case."""
    opened = open_plain_funding()
    funding = conditions("normal", opened.state.configuration)
    run = integrated(opened, funding, path=shifted(flat(opened), 1, equity_factor=factor))
    assert run.record.status is PathStatus.VALID
    assert _vm(run, 2) == pytest.approx(expected, abs=TOLERANCE)
    assert run.day(2).free_cash == pytest.approx(10.0 - sum(expected.values()), abs=TOLERANCE)


def test_transfer_crossing_zero() -> None:
    """Index -5% at the close of day 1: dealer A pays 1.00 (R_A = 1.00). Index 102.5 at the
    close of day 2: V_A = -0.50, so on day 3 the fund returns the 1.00 held and delivers
    0.50: R_A = 0, Q_A = 0.50. Dealer B, at half the size: 0.50 received, then 0.50
    returned and 0.25 delivered. Free cash 10 + 1.50 = 11.50 on day 2, 11.50 - 2.25 on day
    3."""
    opened = open_plain_funding()
    funding = conditions("normal", opened.state.configuration)
    path = shifted(shifted(flat(opened), 1, equity_factor=0.95), 2, equity_factor=102.5 / 95.0)
    run = integrated(opened, funding, path=path)
    assert run.record.status is PathStatus.VALID
    # Day 2: A owes the fund 1.00, B 0.50; both received after the cash deadline.
    assert _vm(run, 2) == {}
    # Day 3: A's required balance is -0.50: 1.00 returned and 0.50 delivered = 1.50;
    # B's is -0.25 against 0.50 held: 0.75 returned (no minimum issue: 0.75 >= 0.25).
    assert _vm(run, 3) == pytest.approx({DEALER_A: 1.50, DEALER_B: 0.75}, abs=TOLERANCE)
    assert _balance(run, AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A) == pytest.approx(
        0.0, abs=TOLERANCE
    )
    assert _balance(run, AccountType.VARIATION_MARGIN_POSTED, DEALER_A) == pytest.approx(
        0.50, abs=TOLERANCE
    )
    assert _balance(run, AccountType.VARIATION_MARGIN_POSTED, DEALER_B) == pytest.approx(
        0.25, abs=TOLERANCE
    )
    assert run.day(2).free_cash == pytest.approx(10.0 + 1.50, abs=TOLERANCE)
    assert run.day(3).free_cash == pytest.approx(10.0 + 1.50 - 2.25, abs=TOLERANCE)


def test_settlement_timing() -> None:
    """Index +40% at the close of day 2: calls 8.00 (A) and 4.00 (B) on day 3 against 10.00
    of cash. A sale of 5.00 of T2 decided on day 3 settles on day 4 and cannot meet them: B
    fails with 4.00 - (10 - 8) = 2.00 unmet. Decided on day 2, it settles at 6a of day 3 and
    the calls are met: free cash 10 + 5 - 12 = 3.00."""
    opened = open_plain_funding()
    funding = conditions("normal", opened.state.configuration)
    path = shifted(flat(opened), 2, equity_factor=1.40)
    late = integrated(opened, funding, None, scripted({3: [sell("T2", 5.0)]}), path=path)
    assert late.record.status is PathStatus.LIQUIDITY_FAILURE
    failure = late.record.failure
    assert failure is not None
    assert (failure.day, failure.position, failure.counterparty) == (
        3,
        EventPosition.CASH_DEADLINE,
        DEALER_B,
    )
    assert failure.unmet_amount == pytest.approx(4.0 - (10.0 - 8.0), abs=TOLERANCE)
    opened = open_plain_funding()
    early = integrated(opened, funding, None, scripted({2: [sell("T2", 5.0)]}), path=path)
    assert early.record.status is PathStatus.VALID
    assert early.day(3).free_cash == pytest.approx(10.0 + 5.0 - 12.0, abs=TOLERANCE)


def test_order_within_a_deadline() -> None:
    """Index +40%: calls 8.00 (A) and 4.00 (B) at the same cash deadline with 10.00 of cash.
    A is paid first (larger amount); B is the recorded failure with 4.00 - 2.00 = 2.00
    unmet and free cash 2.00 at that position; nothing is part-paid (Q_B = 0)."""
    opened = open_plain_funding()
    funding = conditions("normal", opened.state.configuration)
    run = integrated(opened, funding, path=shifted(flat(opened), 2, equity_factor=1.40))
    failure = run.record.failure
    assert failure is not None
    assert (
        failure.obligation
        == run.obligations(3, ObligationKind.VARIATION_MARGIN)[1].obligation.identifier
    )
    assert failure.unmet_amount == pytest.approx(2.0, abs=TOLERANCE)
    assert failure.free_cash == pytest.approx(2.0, abs=TOLERANCE)
    assert _balance(run, AccountType.VARIATION_MARGIN_POSTED, DEALER_A) == pytest.approx(
        8.0, abs=TOLERANCE
    )
    assert _balance(run, AccountType.VARIATION_MARGIN_POSTED, DEALER_B) == 0.0


def test_order_of_payment_at_the_cash_deadline() -> None:
    """Constructed repo pool of 42.2 and a 7% haircut from day 6: a repo deficit of
    40 - 42.2 x 0.93 = 0.754 due in cash at the cash deadline of day 6, with no election.
    Index +40% at the close of day 5: calls 8.00 (A) and 4.00 (B) on day 6. Settlement order
    at the cash deadline: the deficit's cash part, then variation margin larger first. Cash
    10.00: the deficit and A are paid; B fails with 4 - (10 - 0.754 - 8) = 2.754 unmet and is
    the first unmet obligation; nothing after it is processed: no receipt, no later day
    settles."""
    config = _short_pool()
    opened = open_plain_funding(config)
    funding = lattice_point(config, haircut=STRESSED_HAIRCUT)
    run = integrated(opened, funding, path=shifted(flat(opened), 5, equity_factor=1.40))
    deficit = 40.0 - 42.2 * (1.0 - STRESSED_HAIRCUT)
    due = run.obligations(6)
    kinds = [item.obligation.kind for item in due]
    assert kinds.index(ObligationKind.REPO_DEFICIT_CASH) < kinds.index(
        ObligationKind.VARIATION_MARGIN
    )
    cash_part = run.obligation("repo.repo_deficit_cash.d6")
    assert cash_part.obligation.amount == pytest.approx(deficit, abs=TOLERANCE)
    assert cash_part.status is ObligationStatus.PAID
    failure = run.record.failure
    assert failure is not None and failure.counterparty == DEALER_B
    assert failure.unmet_amount == pytest.approx(4.0 - (10.0 - deficit - 8.0), abs=TOLERANCE)
    statuses = [item.status for item in due]
    first_unmet = statuses.index(ObligationStatus.FAILED)
    assert all(s is ObligationStatus.PAID for s in statuses[:first_unmet])
    assert all(s is ObligationStatus.UNPAID for s in statuses[first_unmet + 1 :])
    state = run.opened.state
    late_entries = [
        e
        for e in state.ledger.entries
        if (e.day, e.position) > (6, EventPosition.CASH_DEADLINE) and e.free_cash_effect() != 0.0
    ]
    assert late_entries == []
    assert [r for r in state.inventory.records if r.moment.day > 6] == []
    assert {action.day for action in run.record.actions} <= set(range(1, 7))
    assert all(day.post_failure for day in run.record.daily[6:])


# Repo ------------------------------------------------------------------------------------


def test_coupon_on_pledged_collateral_reference() -> None:
    """Day-10 coupon on the 5-year note: face x C / 100 paid in cash to the fund at 6a, the
    pooled part included; the dirty price falls by about the coupon; the next coverage test
    (day 11) values the pool at the day-10 close."""
    opened = open_reference_funding()
    state = opened.state
    run = integrated(opened, conditions("normal", state.configuration))
    assert run.record.status is PathStatus.VALID
    note = state.portfolio.note("T5")
    face = state.portfolio.opening_quantity("T5")
    coupons = run.entries(10, EventPosition.SECURITIES_INFLOWS, EntryCategory.COUPON_RECEIVED)
    assert [(e.debit, e.credit.key) for e in coupons] == [(FREE_CASH, "T5")]
    assert coupons[0].amount == pytest.approx(
        face * note.coupon_amount / PRICE_BASIS, abs=TOLERANCE
    )
    before = close_unit_value(run.observation(10).line_marks["T5"])
    after = close_unit_value(run.observation(11).line_marks["T5"])
    per_unit = note.coupon_amount / PRICE_BASIS
    assert before - after > 0.9 * per_unit
    tests = _coverage_tests(run)
    pool = run.observation(11).inventory
    marks = run.observation(11).line_marks
    expected = math.fsum(
        quantity * close_unit_value(marks[line]) * (1.0 - REPO_HAIRCUT)
        for (line, location), quantity in pool.items()
        if location == REPO_POOL
    )
    assert tests[11]["collateral"] == pytest.approx(expected, abs=TOLERANCE)
    pooled_t5 = pool[("T5", REPO_POOL)]
    drop = tests[10]["collateral"] - tests[11]["collateral"]
    assert drop > 0.9 * pooled_t5 * per_unit * (1.0 - REPO_HAIRCUT)


def test_repo_interest_reference() -> None:
    """ACT/360 at the prior-close overnight rate plus the spread. Day 12 follows a four
    calendar-day gap (Friday 16 January to Tuesday 20 January, the 19th a holiday): overnight
    interest 16 (r + 0.10%) 4 / 360. Term 1 at its day-10 maturity: 12 (r + 0.15%) 15 / 360
    (31 December to 15 January), interest only as renewed."""
    opened = open_reference_funding()
    rate = opened.state.market_state.overnight_rate
    run = integrated(opened, conditions("normal", opened.state.configuration))
    overnight = run.obligation("repo.overnight_repo.d12.overnight")
    assert overnight.obligation.amount == pytest.approx(
        16.0 * (rate + 0.001) * 4 / 360, abs=TOLERANCE
    )
    term = run.obligation("repo.term_repo.d10.term_1")
    assert term.obligation.amount == pytest.approx(12.0 * (rate + 0.0015) * 15 / 360, abs=TOLERANCE)
    assert overnight.status is term.status is ObligationStatus.PAID
    assert _balance(run, AccountType.REPO_PRINCIPAL, "term_1") == pytest.approx(12.0, abs=TOLERANCE)


def test_haircut_change() -> None:
    """Haircut 7% notified on day 5 and applied to the day-6 test. The reference pool still
    covers: 45 x 0.93 = 41.85 >= 40. A constructed pool of 42.2 does not: deficit
    40 - 42.2 x 0.93 = 0.754, met by the exact top-up of 0.754 / 0.93 of T2 elected at the
    decision and delivered at 6d; on day 7 the pool holds exactly 40.00 after haircut and
    nothing is called."""
    opened = open_plain_funding()
    run = integrated(opened, lattice_point(opened.state.configuration, haircut=STRESSED_HAIRCUT))
    tests = _coverage_tests(run)
    assert tests[5]["haircut"] == REPO_HAIRCUT and tests[6]["haircut"] == STRESSED_HAIRCUT
    assert tests[6]["collateral"] == pytest.approx(45.0 * 0.93, abs=TOLERANCE)
    assert tests[6]["called"] == 0.0
    config = _short_pool()
    opened = open_plain_funding(config)
    deficit = 40.0 - 42.2 * (1.0 - STRESSED_HAIRCUT)
    top_up = deficit / (1.0 - STRESSED_HAIRCUT)
    run = integrated(
        opened,
        lattice_point(config, haircut=STRESSED_HAIRCUT),
        None,
        scripted({6: [pledge(REPO_POOL, [("T2", top_up)])]}),
    )
    assert run.record.status is PathStatus.VALID
    tests = _coverage_tests(run)
    assert tests[6]["deficit"] == pytest.approx(deficit, abs=TOLERANCE)
    securities = run.obligations(6, ObligationKind.REPO_POOL_TOP_UP)
    assert [s.obligation.amount for s in securities] == pytest.approx([deficit], abs=TOLERANCE)
    assert securities[0].status is ObligationStatus.PAID
    assert securities[0].resolved is not None
    assert securities[0].resolved.position is EventPosition.SECURITIES_TOP_UPS
    cash = run.obligation("repo.repo_deficit_cash.d6")
    assert cash.discharged
    assert tests[7]["collateral"] == pytest.approx(40.0, abs=TOLERANCE)
    assert tests[7]["called"] == 0.0
    assert run.day(7).free_cash == pytest.approx(10.0, abs=TOLERANCE)


def test_cash_margin() -> None:
    """The 0.754 deficit of the constructed pool met in cash: paid at the cash deadline of
    day 6 and held by the lender; counted at 100% (day-7 collateral 39.246 + 0.754 = 40.00);
    a request for its release on day 7 is rejected (no excess); after a pledge of 1.00 of T2
    on day 8 the excess is 0.93 and the release requested on day 9 is accepted and paid at
    6a of day 10: free cash 10 - 0.754 + 0.754 = 10.00."""
    config = _short_pool()
    opened = open_plain_funding(config)
    deficit = 40.0 - 42.2 * (1.0 - STRESSED_HAIRCUT)
    run = integrated(
        opened,
        lattice_point(config, haircut=STRESSED_HAIRCUT),
        None,
        scripted(
            {
                7: [release(REPO_POOL, cash=deficit)],
                8: [pledge(REPO_POOL, [("T2", 1.0)])],
                9: [release(REPO_POOL, cash=deficit)],
            }
        ),
    )
    assert run.record.status is PathStatus.VALID
    assert run.obligation("repo.repo_deficit_cash.d6").status is ObligationStatus.PAID
    assert run.day(6).free_cash == pytest.approx(10.0 - deficit, abs=TOLERANCE)
    tests = _coverage_tests(run)
    assert tests[7]["collateral"] == pytest.approx(42.2 * 0.93 + deficit, abs=TOLERANCE)
    assert [a.accepted for a in run.actions(7)] == [False]
    assert tests[9]["collateral"] - tests[9]["requirement"] == pytest.approx(0.93, abs=TOLERANCE)
    assert [a.accepted for a in run.actions(9)] == [True]
    returned = run.entries(10, EventPosition.SECURITIES_INFLOWS, EntryCategory.CASH_MARGIN_RETURNED)
    assert [e.amount for e in returned] == pytest.approx([deficit], abs=TOLERANCE)
    assert run.day(9).free_cash == pytest.approx(10.0 - deficit, abs=TOLERANCE)
    assert run.day(10).free_cash == pytest.approx(10.0, abs=TOLERANCE)
    assert _balance(run, AccountType.CASH_MARGIN_REPO_LENDER) == pytest.approx(0.0, abs=TOLERANCE)


@pytest.mark.parametrize(("repaid", "accepted"), [(0.5, False), (1.0, True)])
def test_cash_margin_returned_on_repayment(repaid: float, accepted: bool) -> None:
    """The 0.754 held as cash margin is released with a repayment of the overnight tranche
    only when the repayment creates that much excess: rejected with 0.50 repaid, accepted
    with 1.00 and returned at 6a of the next day: free cash 10 - 0.754 - 1.00 + 0.754."""
    config = _short_pool()
    opened = open_plain_funding(config)
    deficit = 40.0 - 42.2 * (1.0 - STRESSED_HAIRCUT)
    run = integrated(
        opened,
        lattice_point(config, haircut=STRESSED_HAIRCUT),
        None,
        scripted({8: [repay("overnight", repaid, release_cash=deficit)]}),
    )
    assert run.record.status is PathStatus.VALID
    assert [a.accepted for a in run.actions(8)] == [accepted]
    if accepted:
        assert run.day(9).free_cash == pytest.approx(10.0 - repaid, abs=TOLERANCE)
        assert _balance(run, AccountType.REPO_PRINCIPAL, "overnight") == pytest.approx(
            16.0 - repaid, abs=TOLERANCE
        )
    else:
        assert run.day(9).free_cash == pytest.approx(10.0 - deficit, abs=TOLERANCE)


@pytest.mark.parametrize(
    ("policy", "standby", "unmet"),
    [
        ("no_sales", 5.0, 1.0),
        ("waterfall", 5.0, 1.0),
        ("no_sales", 0.0, 6.0),
        ("waterfall", 0.0, 6.0),
    ],
)
def test_complete_withdrawal_plain(policy: str, standby: float, unmet: float) -> None:
    """Rollover 0 on day 5 with no uncommitted availability: 16.00 due at 6c against 10.00
    of cash and a standby draw of 5.00 at 6b: failure with exactly 1.00 unmet on the
    overnight tranche; with standby 0, 6.00."""
    opened = open_plain_funding()
    funding = conditions("complete_withdrawal", opened.state.configuration, standby_limit=standby)
    run = integrated(opened, funding, policy)
    failure = run.record.failure
    assert failure is not None
    assert (failure.day, failure.position, failure.obligation) == (
        5,
        EventPosition.SECURED_FUNDING_PAYMENTS,
        "repo.overnight_repo.d5.overnight",
    )
    assert failure.amount == pytest.approx(16.0, abs=TOLERANCE)
    assert failure.unmet_amount == pytest.approx(unmet, abs=TOLERANCE)
    assert failure.free_cash == pytest.approx(10.0 + standby, abs=TOLERANCE)


@pytest.mark.parametrize("policy", ["no_sales", "waterfall", "buffer", "borrowed_buffer"])
def test_withdrawal_with_uncommitted_availability(policy: str) -> None:
    """Rollover 0 on day 5 with availability 1: 20.00 of cap headroom covers the overnight
    tranche; no failure."""
    opened = open_plain_funding()
    funding = lattice_point(opened.state.configuration, rollover=0.0, availability=1.0)
    run = integrated(opened, funding, policy)
    assert run.record.status is PathStatus.VALID
    assert run.obligation("repo.overnight_repo.d5.overnight").status is ObligationStatus.PAID


@pytest.mark.parametrize(("standby", "base"), [(5.0, 1.0), (0.0, 6.0)])
def test_complete_withdrawal_reference(standby: float, base: float) -> None:
    """Reference setting: unmet = 16 + I_5 - (10 - I_1 - ... - I_4 + standby), with
    I_t = 16 (r + 0.10%) d_t / 360 the overnight interest of day t over d_t calendar days
    (2, 3, 1, 1, 1): base + 16 (r + 0.10%) 8 / 360. No coupon, fee or margin flow falls
    before day 5 and the margin moves of the flat path are below the minimum transfer."""
    opened = open_reference_funding()
    funding = conditions("complete_withdrawal", opened.state.configuration, standby_limit=standby)
    rate = opened.state.market_state.overnight_rate
    run = integrated(opened, funding, "no_sales")
    failure = run.record.failure
    assert failure is not None and failure.day == 5
    assert failure.unmet_amount == pytest.approx(
        base + 16.0 * (rate + 0.001) * 8 / 360, abs=TOLERANCE
    )
    paid = math.fsum(
        run.obligation(f"repo.overnight_repo.d{day}.overnight").obligation.amount
        for day in range(1, 5)
    )
    assert paid == pytest.approx(16.0 * (rate + 0.001) * 7 / 360, abs=TOLERANCE)


# Sales and unwinds -----------------------------------------------------------------------


def test_unwind_of_pledged_collateral() -> None:
    """Term 1 (12.00, day 10) not renewed. T5 25 and T10 5 unwound on day 9 (the business day
    before the maturity) settle at 6a' of day 10: net proceeds 30 repay term 1 (12), prepay
    the overnight tranche (16) and leave 2.00 of free cash; the securities leave the pool,
    and coverage holds: 15 x 0.95 = 14.25 >= 12 (term 2)."""
    opened = open_plain_funding()
    funding = lattice_point(opened.state.configuration, renewal=False)
    run = integrated(
        opened,
        funding,
        None,
        scripted({9: [sell("T5", 25.0, REPO_POOL), sell("T10", 5.0, REPO_POOL)]}),
    )
    assert run.record.status is PathStatus.VALID
    assert [a.accepted for a in run.actions(9)] == [True, True]
    term = run.obligation("repo.term_repo.d10.term_1")
    assert term.discharged and term.original_amount == pytest.approx(12.0, abs=TOLERANCE)
    assert _balance(run, AccountType.REPO_PRINCIPAL, "overnight") == pytest.approx(
        16.0 - min(30.0 - 12.0, 16.0), abs=TOLERANCE
    )
    assert run.day(10).free_cash == pytest.approx(10.0 + 30.0 - 12.0 - 16.0, abs=TOLERANCE)
    inventory = run.opened.state.inventory
    assert inventory.at("T5", REPO_POOL) == pytest.approx(0.0, abs=TOLERANCE)
    assert inventory.at("T10", REPO_POOL) == pytest.approx(15.0, abs=TOLERANCE)
    tests = _coverage_tests(run)
    assert tests[11]["collateral"] == pytest.approx(15.0 * 0.95, abs=TOLERANCE)
    assert tests[11]["requirement"] == pytest.approx(12.0, abs=TOLERANCE)


def test_unwind_proceeds_short_of_the_amount_due() -> None:
    """T5 10 unwound on day 9: the proceeds reduce term 1's 12.00 to 2.00, which is paid
    from free cash at 6c (free cash 8.00); the overnight tranche is unchanged. Without the
    unwind the maturity fails with 12 - 10 = 2.00 unmet."""
    opened = open_plain_funding()
    funding = lattice_point(opened.state.configuration, renewal=False)
    run = integrated(opened, funding, None, scripted({9: [sell("T5", 10.0, REPO_POOL)]}))
    term = run.obligation("repo.term_repo.d10.term_1")
    assert term.reductions == 1
    assert term.obligation.amount == pytest.approx(12.0 - 10.0, abs=TOLERANCE)
    assert term.status is ObligationStatus.PAID
    assert term.resolved is not None
    assert term.resolved.position is EventPosition.SECURED_FUNDING_PAYMENTS
    assert run.day(10).free_cash == pytest.approx(10.0 - 2.0, abs=TOLERANCE)
    assert run.day(10).nav == pytest.approx(100.0, abs=TOLERANCE)
    plain = integrated(open_plain_funding(), funding)
    failure = plain.record.failure
    assert failure is not None and failure.obligation == "repo.term_repo.d10.term_1"
    assert failure.unmet_amount == pytest.approx(12.0 - 10.0, abs=TOLERANCE)


def test_sale_across_a_coupon_date_reference() -> None:
    """Reference setting. T5 q = 5.00 unwound on day 9 settles on day 10, its coupon date.
    Gross proceeds q (D_9 - C P_T(t_9, t_10)) / 100 exclude the coupon; a coupon receivable
    q C P_T(t_9, t_10) / 100 is booked at execution; on day 10 the coupon on the whole line,
    face x C / 100, is received once: on the quantity held and through the receivable. Net
    proceeds pay the lender's day-10 dues, then prepay the overnight tranche."""
    quantity = 5.0
    opened = open_reference_funding()
    state = opened.state
    funding = conditions("normal", state.configuration)
    run = integrated(opened, funding, None, scripted({9: [sell("T5", quantity, REPO_POOL)]}))
    assert run.record.status is PathStatus.VALID
    assert [a.accepted for a in run.actions(9)] == [True]
    check = open_reference_funding()
    from marginbound.institution.revaluation import revalue

    path = flat(check)
    for day in range(1, 10):
        revalue(check.state, path[day], day)
    context = check.state.context()
    note = check.state.portfolio.note("T5")
    discount = context.treasury_curve().discount_between(context.date, state.grid.date_of(10))
    dirty = note.dirty_price(context)
    coupon = note.coupon_amount
    gross = quantity * (dirty - coupon * discount) / PRICE_BASIS
    retained = quantity * coupon * discount / PRICE_BASIS
    cost_rate = sale_cost_in_force(state.configuration.sales, CostLevel.NORMAL).treasury_rate
    observed = run.observation(10)
    assert observed.balance(Account(AccountType.SALE_RECEIVABLE, "T5")) == pytest.approx(
        gross, abs=TOLERANCE
    )
    assert observed.balance(Account(AccountType.COUPON_RECEIVABLE, "T5")) == pytest.approx(
        retained, abs=TOLERANCE
    )
    coupons = run.entries(10, category=EntryCategory.COUPON_RECEIVED)
    face = state.portfolio.opening_quantity("T5")
    assert math.fsum(e.amount for e in coupons if e.credit.key == "T5") == pytest.approx(
        face * coupon / PRICE_BASIS, abs=TOLERANCE
    )
    assert _balance(run, AccountType.COUPON_RECEIVABLE, "T5") == pytest.approx(0.0, abs=TOLERANCE)
    assert _balance(run, AccountType.SALE_RECEIVABLE, "T5") == pytest.approx(0.0, abs=TOLERANCE)
    net = gross * (1.0 - cost_rate)
    dues = math.fsum(
        item.original_amount if item.discharged else item.original_amount - item.obligation.amount
        for item in run.obligations(10)
        if item.obligation.counterparty == LENDER
    )
    prepaid = 16.0 - _balance(run, AccountType.REPO_PRINCIPAL, "overnight")
    assert dues + prepaid == pytest.approx(net, abs=TOLERANCE)
    assert dues > 0.0 and prepaid > 0.0


def test_reservation() -> None:
    """A quantity accepted for sale at the decision cannot be pledged later at the same
    decision: selling the 24.00 of free T2 and then pledging 1.00 of it is rejected by the
    joint check. A pooled quantity accepted for unwind cannot be released: 10 of the 25 T5
    unwound and 16 released at the same decision, or at the next one, is rejected."""
    opened = open_plain_funding()
    funding = conditions("normal", opened.state.configuration)
    run = integrated(
        opened,
        funding,
        None,
        scripted(
            {
                3: [sell("T2", 24.0), pledge(REPO_POOL, [("T2", 1.0)])],
                4: [sell("T5", 10.0, REPO_POOL), release(REPO_POOL, [("T5", 16.0)])],
                5: [release(REPO_POOL, [("T5", 16.0)])],
            }
        ),
    )
    assert run.record.status is PathStatus.VALID
    assert [a.accepted for a in run.actions(3)] == [True, False]
    assert "jointly" in run.actions(3)[1].reason
    assert [a.accepted for a in run.actions(4)] == [True, False]
    assert [a.accepted for a in run.actions(5)] == [False]
    assert run.day(4).free_cash == pytest.approx(10.0 + 24.0, abs=TOLERANCE)


def test_reserved_quantity_cannot_meet_a_top_up() -> None:
    """The constructed pool's 0.754 deficit on day 6 with every free T2 accepted for sale
    first: the pledge of T2 against it is rejected, so the whole deficit is due in cash and
    is paid from cash at the cash deadline."""
    config = _short_pool()
    opened = open_plain_funding(config)
    deficit = 40.0 - 42.2 * (1.0 - STRESSED_HAIRCUT)
    run = integrated(
        opened,
        lattice_point(config, haircut=STRESSED_HAIRCUT),
        None,
        scripted({6: [sell("T2", 24.0), pledge(REPO_POOL, [("T2", 1.0)])]}),
    )
    assert [a.accepted for a in run.actions(6)] == [True, False]
    cash = run.obligation("repo.repo_deficit_cash.d6")
    assert cash.obligation.amount == pytest.approx(deficit, abs=TOLERANCE)
    assert cash.status is ObligationStatus.PAID
    assert run.obligations(6, ObligationKind.REPO_POOL_TOP_UP) == []


def test_coverage_deficit_in_two_forms() -> None:
    """The 0.754 deficit met partly in securities: 0.50 of T2 elected (0.465 after the 7%
    haircut) is judged at 6d; the cash remainder 0.289 at the cash deadline. Variant: a
    voluntary repayment of 9.90 at 6c leaves 0.10 of cash; the securities part is still
    paid at 6d and the cash part fails at the cash deadline with 0.289 - 0.10 = 0.189
    unmet."""
    config = _short_pool()
    deficit = 40.0 - 42.2 * (1.0 - STRESSED_HAIRCUT)
    securities = 0.5 * (1.0 - STRESSED_HAIRCUT)
    for actions, failed in (
        ([pledge(REPO_POOL, [("T2", 0.5)])], False),
        ([pledge(REPO_POOL, [("T2", 0.5)]), repay("overnight", 9.9)], True),
    ):
        opened = open_plain_funding(config)
        run = integrated(
            opened, lattice_point(config, haircut=STRESSED_HAIRCUT), None, scripted({6: actions})
        )
        top_up = run.obligations(6, ObligationKind.REPO_POOL_TOP_UP)
        assert [t.obligation.amount for t in top_up] == pytest.approx([securities], abs=TOLERANCE)
        assert top_up[0].status is ObligationStatus.PAID
        assert top_up[0].resolved is not None
        assert top_up[0].resolved.position is EventPosition.SECURITIES_TOP_UPS
        cash = run.obligation("repo.repo_deficit_cash.d6")
        assert cash.obligation.amount == pytest.approx(deficit - securities, abs=TOLERANCE)
        if failed:
            failure = run.record.failure
            assert failure is not None
            assert (failure.obligation, failure.position) == (
                "repo.repo_deficit_cash.d6",
                EventPosition.CASH_DEADLINE,
            )
            assert failure.unmet_amount == pytest.approx(
                deficit - securities - (10.0 - 9.9), abs=TOLERANCE
            )
        else:
            assert cash.status is ObligationStatus.PAID
            assert run.day(6).free_cash == pytest.approx(
                10.0 - (deficit - securities), abs=TOLERANCE
            )


# Standby facility ------------------------------------------------------------------------


def _standby_terms(run: Integrated, day: int) -> dict[str, object]:
    return dict(run.observation(day).terms[STANDBY])


def test_standby_draw_refused_below_the_nav_covenant() -> None:
    """Covenant set to 96% of opening NAV. 2.00 drawn on day 2 against 2 / 0.93 of T2; the
    index halves at the close of day 2: NAV = 100 - 0.40 x 50 + 0.30 x 50 = 95.00 < 96.00.
    The day-3 test ends the commitment; a draw requested on day 3 is refused; the 2.00 drawn
    is due at 6c of day 4 and paid."""
    config = config_with(plain_config(), {"standby.min_nav_fraction": 0.96})
    opened = open_plain_funding(config)
    run = integrated(
        opened,
        conditions("normal", config),
        None,
        scripted(
            {
                2: [draw_standby(2.0, [("T2", 2.0 / 0.93)])],
                3: [draw_standby(1.0, [("T2", 1.0 / 0.93)])],
            }
        ),
        path=shifted(flat(opened), 2, equity_factor=0.5),
    )
    assert run.record.status is PathStatus.VALID
    assert run.day(2).nav == pytest.approx(100.0 - 0.40 * 50.0 + 0.30 * 50.0, abs=TOLERANCE)
    assert [a.accepted for a in run.actions(2)] == [True]
    assert [a.accepted for a in run.actions(3)] == [False]
    assert "nav_floor" in run.actions(3)[0].reason
    assert _standby_terms(run, 3)["commitment_in_force"] is False
    principal = run.obligations(4, ObligationKind.STANDBY_PRINCIPAL)
    assert [p.obligation.amount for p in principal] == pytest.approx([2.0], abs=TOLERANCE)
    assert principal[0].status is ObligationStatus.PAID
    assert _balance(run, AccountType.STANDBY_DRAWN) == pytest.approx(0.0, abs=TOLERANCE)


def test_standby_request_without_enough_collateral() -> None:
    """A draw of 1.00 against 1.00 of T2 (0.93 after the 7% haircut) is short by 0.07 and
    rejected; the commitment stays in force and a covered draw on day 3 is accepted."""
    opened = open_plain_funding()
    run = integrated(
        opened,
        conditions("normal", opened.state.configuration),
        None,
        scripted(
            {
                2: [draw_standby(1.0, [("T2", 1.0)])],
                3: [draw_standby(1.0, [("T2", 1.0 / (1.0 - STANDBY_TREASURY_HAIRCUT))])],
            }
        ),
    )
    assert run.record.status is PathStatus.VALID
    assert [a.accepted for a in run.actions(2)] == [False]
    assert "0.07" in run.actions(2)[0].reason
    assert _standby_terms(run, 3)["commitment_in_force"] is True
    assert [a.accepted for a in run.actions(3)] == [True]
    assert run.day(3).free_cash == pytest.approx(11.0, abs=TOLERANCE)


def test_standby_draw_refused_while_an_obligation_is_overdue() -> None:
    """Grace of one business day on variation margin. Index +55% at the close of day 1:
    A calls 11.00 and B 5.50 on day 2 against 10.00 of cash. A (larger) is not met and
    becomes overdue; B is paid. At the day-3 test the overdue obligation ends the commitment;
    a draw requested on day 3 is refused. The 10.00 of T2 sold on day 2 settles at 6a of
    day 3 and cures A at that day's cash deadline: 10 - 5.5 + 10 - 11 = 3.50 of free cash."""
    updates = {f"agreements.{i}.termination.grace_period_days": 1 for i in (0, 1)}
    config = config_with(plain_config(), updates)
    opened = open_plain_funding(config)
    run = integrated(
        opened,
        conditions("normal", config),
        None,
        scripted({2: [sell("T2", 10.0)], 3: [draw_standby(1.0, [("T2", 1.0 / 0.93)])]}),
        path=shifted(flat(opened), 1, equity_factor=1.55),
    )
    assert run.record.status is PathStatus.VALID
    call_a = run.obligation("variation_margin.variation_margin.d2.dealer_a")
    assert call_a.overdue is not None and call_a.overdue.day == 2
    assert call_a.status is ObligationStatus.PAID
    assert call_a.resolved is not None and call_a.resolved.day == 3
    assert [a.accepted for a in run.actions(3)] == [False]
    assert "no_obligation_past_deadline" in run.actions(3)[0].reason
    assert _standby_terms(run, 3)["commitment_in_force"] is False
    assert run.day(3).free_cash == pytest.approx(10.0 - 5.5 + 10.0 - 11.0, abs=TOLERANCE)


def test_uncured_grace_failure_recorded_at_the_original_deadline() -> None:
    """The same with only 5.00 of T2 sold: on day 3, 9.50 of cash against 11.00; the failure
    is recorded on day 2 at the cash deadline with 11 - 10 = 1.00 unmet against the 10.00 of
    free cash there, and 11 - 9.5 = 1.50 unmet when grace ends on day 3 beside it; the sale
    settled before the failure was determined."""
    updates = {f"agreements.{i}.termination.grace_period_days": 1 for i in (0, 1)}
    config = config_with(plain_config(), updates)
    opened = open_plain_funding(config)
    run = integrated(
        opened,
        conditions("normal", config),
        None,
        scripted({2: [sell("T2", 5.0)]}),
        path=shifted(flat(opened), 1, equity_factor=1.55),
    )
    assert run.record.status is PathStatus.LIQUIDITY_FAILURE
    failure = run.record.failure
    assert failure is not None
    assert (failure.day, failure.position, failure.grace_expiry_day) == (
        2,
        EventPosition.CASH_DEADLINE,
        3,
    )
    assert failure.unmet_amount == pytest.approx(11.0 - 10.0, abs=TOLERANCE)
    assert failure.free_cash == pytest.approx(10.0, abs=TOLERANCE)
    assert failure.expiry_unmet_amount == pytest.approx(11.0 - (10.0 - 5.5 + 5.0), abs=TOLERANCE)
    assert _balance(run, AccountType.SALE_RECEIVABLE, "T2") == pytest.approx(0.0, abs=TOLERANCE)
    assert run.record.reconciliation_violations == 0


def test_commitment_fee_on_day_21() -> None:
    """Fee 0.30% a year on the undrawn 5.00, ACT/360 from the as-of date: the day-21 payment
    covers 31 December to 31 January, 5 x 0.003 x 31 / 360, paid at the cash deadline; none
    on day 1. NAV on day 30 is lower by the fee accrued to 13 February, 5 x 0.003 x 44 / 360."""
    config = config_with(plain_config(), {"standby.commitment_fee_rate": 0.003})
    opened = open_plain_funding(config)
    run = integrated(opened, conditions("normal", config))
    assert run.record.status is PathStatus.VALID
    fees = [
        item
        for item in run.record.obligations
        if item.obligation.kind is ObligationKind.COMMITMENT_FEE
    ]
    assert [(f.obligation.day, f.status) for f in fees] == [(21, ObligationStatus.PAID)]
    assert fees[0].obligation.amount == pytest.approx(5.0 * 0.003 * 31 / 360, abs=TOLERANCE)
    assert run.day(21).free_cash == pytest.approx(10.0 - 5.0 * 0.003 * 31 / 360, abs=TOLERANCE)
    assert run.day(30).nav == pytest.approx(100.0 - 5.0 * 0.003 * 44 / 360, abs=TOLERANCE)


def test_independent_amount_terms_are_observed() -> None:
    """The independent-amount terms in force reach the policy: on the plain opening the
    requirements are 3.60 and 2.10 against 3.675 and 2.205 of collateral."""
    opened = open_plain_funding()
    run = integrated(opened, conditions("normal", opened.state.configuration))
    terms = run.observation(1).terms[INDEPENDENT_AMOUNT]
    assert terms[f"requirement.{DEALER_A}"] == pytest.approx(3.60, abs=TOLERANCE)
    assert terms[f"requirement.{DEALER_B}"] == pytest.approx(2.10, abs=TOLERANCE)
    assert terms[f"collateral.{DEALER_A}"] == pytest.approx(3.75 * 0.98, abs=TOLERANCE)
    assert terms[f"collateral.{DEALER_B}"] == pytest.approx(2.25 * 0.98, abs=TOLERANCE)
    assert run.opened.state.inventory.at("T2", FREE) == pytest.approx(24.0, abs=TOLERANCE)


def test_validator_counts_an_election_once() -> None:
    """Severe funding, no sales, day 6: after the day-1 release down to the 2% cushion
    (3.60 x 1.02 = 3.672 held) the multiplier calls 5.40 - 3.672 = 1.728 from dealer A. The
    common validator counts the cash part of a called deficit as delivered; a pledge against
    it is the election and replaces that much of the cash part, so after electing the whole
    deficit in T2 the custodian has no excess and a release of the T2 just pledged is
    rejected, as the contract handler rejects it."""
    opened = open_plain_funding()
    config = opened.state.configuration
    run = integrated(opened, conditions("severe", config), "no_sales")
    observation = run.observation(6)
    validator = ActionValidator(config)
    view = validator.view(observation)
    location = custodian(DEALER_A)
    due = view.deficit_cash_due(location)
    assert due == pytest.approx(5.40 - 3.60 * 1.02, abs=TOLERANCE)
    assert view.ia_coverage(DEALER_A).deficit == pytest.approx(0.0, abs=TOLERANCE)
    quantity = due / 0.98
    assert validator.check(pledge(location, [("T2", quantity)]), view).accepted
    assert view.elected(location) == pytest.approx(due, abs=TOLERANCE)
    assert view.ia_coverage(DEALER_A).excess == pytest.approx(0.0, abs=TOLERANCE)
    assert not validator.check(release(location, [("T2", quantity / 2)]), view).accepted
    partial = validator.view(observation)
    assert validator.check(pledge(location, [("T2", quantity / 2)]), partial).accepted
    assert partial.elected(location) == pytest.approx(due / 2, abs=TOLERANCE)
    assert partial.ia_coverage(DEALER_A).surplus == pytest.approx(0.0, abs=TOLERANCE)


def test_unwind_proceeds_repay_the_standby_draw() -> None:
    """Covenant 96%: 2.00 drawn on day 2; the index halves at the close of day 2, NAV 95.00,
    so the commitment ends on day 3 and the 2.00 is due at 6c of day 4. T5 3.00 unwound on
    day 3 settles at 6a' of day 4: the proceeds pay the standby principal (discharged) and
    prepay 1.00 of the overnight tranche. Free cash 10 + 2 + 15 (variation margin received
    on day 3) = 27.00 is untouched."""
    config = config_with(plain_config(), {"standby.min_nav_fraction": 0.96})
    opened = open_plain_funding(config)
    run = integrated(
        opened,
        conditions("normal", config),
        None,
        scripted(
            {
                2: [draw_standby(2.0, [("T2", 2.0 / 0.93)])],
                3: [sell("T5", 3.0, REPO_POOL)],
            }
        ),
        path=shifted(flat(opened), 2, equity_factor=0.5),
    )
    assert run.record.status is PathStatus.VALID
    assert all(a.accepted for a in run.record.actions)
    principal = run.obligation("standby.standby_principal.d4.due")
    assert principal.discharged and principal.original_amount == pytest.approx(2.0, abs=TOLERANCE)
    assert _balance(run, AccountType.STANDBY_DRAWN) == pytest.approx(0.0, abs=TOLERANCE)
    assert _balance(run, AccountType.REPO_PRINCIPAL, "overnight") == pytest.approx(
        16.0 - (3.0 - 2.0), abs=TOLERANCE
    )
    assert run.day(4).free_cash == pytest.approx(10.0 + 2.0 + 15.0, abs=TOLERANCE)


@pytest.mark.parametrize("netting", [False, True])
def test_same_cutoff_netting(netting: bool) -> None:
    """Dealer B's forward long, index +60% at the close of day 1: on day 2 the fund owes A
    12.00 and B owes the fund 6.00. Without netting the receipt arrives after the payment:
    A fails with 12 - 10 = 2.00 unmet. With netting B's 6.00 funds the payment to A at the
    same deadline: free cash 10 + 6 - 12 = 4.00."""
    updates: dict[str, object] = {"trades.2.position": "long"}
    if netting:
        updates["margin_settlement.same_cutoff_netting"] = True
    config = config_with(plain_config(), updates)
    opened = open_plain_funding(config)
    run = integrated(
        opened, conditions("normal", config), path=shifted(flat(opened), 1, equity_factor=1.6)
    )
    if netting:
        assert run.record.status is PathStatus.VALID
        assert run.day(2).free_cash == pytest.approx(10.0 + 6.0 - 12.0, abs=TOLERANCE)
    else:
        failure = run.record.failure
        assert failure is not None and failure.counterparty == DEALER_A
        assert failure.unmet_amount == pytest.approx(12.0 - 10.0, abs=TOLERANCE)


def test_nav_decline_termination_with_every_component() -> None:
    """NAV-decline termination on, at 99.5% of opening NAV. Index 90 at the close of day 1:
    NAV(1) = 100 - 0.40 x 10 + 0.30 x 10 = 99.00, so both dealers terminate at the open of
    day 2, no margin moves from then, and N_A = +2.00 and N_B = +1.00 are received at the
    cash deadline of day 4: free cash 13.00, NAV unchanged by the settlement."""
    updates: dict[str, object] = {}
    for index in (0, 1):
        updates[f"agreements.{index}.termination.nav_decline_enabled"] = True
        updates[f"agreements.{index}.termination.nav_decline_fraction"] = 0.995
    config = config_with(plain_config(), updates)
    opened = open_plain_funding(config)
    run = integrated(
        opened,
        conditions("normal", config),
        "waterfall",
        path=shifted(flat(opened), 1, equity_factor=0.9),
    )
    assert run.record.status is PathStatus.VALID
    assert all(a.accepted for a in run.record.actions)
    assert run.day(1).nav == pytest.approx(100.0 - 0.40 * 10.0 + 0.30 * 10.0, abs=TOLERANCE)
    assert not [
        o for o in run.record.obligations if o.obligation.kind is ObligationKind.VARIATION_MARGIN
    ]
    assert run.day(3).free_cash == pytest.approx(10.0, abs=TOLERANCE)
    assert run.day(4).free_cash == pytest.approx(10.0 + 2.0 + 1.0, abs=TOLERANCE)
    assert run.day(4).nav == pytest.approx(run.day(3).nav, abs=TOLERANCE)


def test_restricted_margin_shock_path_is_a_liquidity_failure() -> None:
    """Reference setting with received margin restricted, severe funding, waterfall. Rates
    +200 bp and equity -10% from the close of day 4, then rates -300 bp and equity +15% from
    the close of day 12. On day 13 dealer A's transfer crosses zero: the 4.58 held
    restricted is returned with the call and 2.10 is delivered from free cash; dealer B's
    1.77 then fails. The path is a liquidity failure, and at most one of R_k and Q_k is
    non-zero for each dealer."""
    updates = {f"agreements.{i}.variation_margin.received_cash_use": "restricted" for i in (0, 1)}
    config = config_with(reference_config(), updates)
    opened = open_reference_funding(config)
    nodes = len(opened.state.market_state.node_rates)
    path = shifted(flat(opened), 4, equity_factor=0.9, node_shift=(0.02,) * nodes)
    path = shifted(path, 12, equity_factor=1.15, node_shift=(-0.03,) * nodes)
    run = integrated(opened, conditions("severe", config), "waterfall", path=path)
    assert run.record.status is PathStatus.LIQUIDITY_FAILURE
    failure = run.record.failure
    assert failure is not None
    assert (failure.day, failure.counterparty) == (13, DEALER_B)
    assert failure.unmet_amount == pytest.approx(0.1694225579, abs=1e-9)
    state = opened.state
    for dealer in (DEALER_A, DEALER_B):
        received = state.ledger.balance(Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer))
        posted = state.ledger.balance(Account(AccountType.VARIATION_MARGIN_POSTED, dealer))
        assert received * posted == 0.0
        assert state.ledger.balance(Account(AccountType.RESTRICTED_CASH, dealer)) == received
    assert state.ledger.balance(
        Account(AccountType.VARIATION_MARGIN_POSTED, DEALER_A)
    ) == pytest.approx(2.10, abs=TOLERANCE)
    assert run.record.reconciliation_violations == 0
