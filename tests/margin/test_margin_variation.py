"""Variation margin on the event engine: hand-calculated cases and properties.

Plain setting unless stated: free cash 10.00, NAV 100.00, dealer A short a forward on 0.2
index units and dealer B on 0.1, so an index move of ``x`` points at the close of day 1 is
called on day 2 as ``0.2 x`` and ``0.1 x``, before rounding.
"""

from __future__ import annotations

import datetime as dt
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from margin_testing import (
    DEALER_A,
    DEALER_B,
    TOLERANCE,
    InjectingComponent,
    RecordingPolicy,
    balance,
    config_with,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    posted,
    received,
    run_margin,
    shocked,
    statuses,
    walk,
)
from simulation_testing import repo_deficit_cash

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import obligation_identifier
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.instruments.context import OvernightFixings, ValuationContext
from marginbound.instruments.forward import EquityForward
from marginbound.simulation import (
    Obligation,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
    PathRecord,
    PathStatus,
    SettlementLeg,
)

CASH_DEADLINE = EventPosition.CASH_DEADLINE
VM = ObligationKind.VARIATION_MARGIN


def _vm_id(day: int, dealer: str) -> str:
    return obligation_identifier("variation_margin", VM, day, dealer)


def _vm_obligations(record: PathRecord) -> list[tuple[int, str, float]]:
    return [
        (item.obligation.day, item.obligation.counterparty, item.obligation.amount)
        for item in record.obligations
        if item.obligation.kind is VM
    ]


def test_equity_move_plain() -> None:
    """Index 100 -> 110 at the close of day 1. V_A(1) = -0.2 x 10 = -2.00, V_B(1) = -1.00.
    Day 1 NAV = 100 + 0.4 x 10 - 3.00 = 101.00. Day 2: calls 2.00 (A) and 1.00 (B), paid
    at the cash deadline, larger first; free cash 10.00 - 3.00 = 7.00; margin posted
    +3.00; NAV unchanged at 101.00 by the transfer."""
    opened = open_plain_funding()
    record, _, _ = run_margin(opened, path=shocked(opened, 1, equity_factor=1.10))
    assert record.status is PathStatus.VALID
    day1, day2 = record.day(1), record.day(2)
    assert day1.nav == pytest.approx(101.00, abs=TOLERANCE)
    assert day1.free_cash == pytest.approx(10.00, abs=TOLERANCE)
    calls = _vm_obligations(record)
    assert [(day, dealer) for day, dealer, _ in calls] == [(2, DEALER_A), (2, DEALER_B)]
    assert [amount for *_, amount in calls] == pytest.approx([2.00, 1.00], abs=TOLERANCE)
    assert day2.obligations_paid == (_vm_id(2, DEALER_A), _vm_id(2, DEALER_B))
    assert day2.free_cash == pytest.approx(7.00, abs=TOLERANCE)
    assert day2.nav == pytest.approx(101.00, abs=TOLERANCE)
    state = opened.state
    assert posted(state, DEALER_A) == pytest.approx(2.00, abs=TOLERANCE)
    assert posted(state, DEALER_B) == pytest.approx(1.00, abs=TOLERANCE)
    assert received(state, DEALER_A) == received(state, DEALER_B) == 0.0
    payments = [
        e for e in state.ledger.entries if e.category is EntryCategory.VARIATION_MARGIN_POSTED
    ]
    assert {(e.day, e.position) for e in payments} == {(2, CASH_DEADLINE)}
    assert record.day(30).nav == pytest.approx(101.00, abs=TOLERANCE)


def test_equity_move_with_carry_reference() -> None:
    """Reference setting, index +10% at the close of day 1. Forward value from the exact
    expression V = -n (S_1 - K P_S(t_1, T_F)), K = S_0 / P_S(t_0, T_F); swap value from its
    valuation; call = ceil(-V_k(1) / 0.01) x 0.01. Each day's NAV change equals the sum of
    the attribution terms."""
    opened = open_reference_funding()
    state = opened.state
    path = shocked(opened, 1, equity_factor=1.10)
    context0 = ValuationContext(
        path[0], state.spread, state.calendar, OvernightFixings.from_states(path[:1])
    )
    context1 = ValuationContext(
        path[1], state.spread, state.calendar, OvernightFixings.from_states(path[:2])
    )
    expected: dict[str, float] = {}
    for dealer in (DEALER_A, DEALER_B):
        value = 0.0
        for trade in state.portfolio.netting_set_trades(dealer):
            if isinstance(trade, EquityForward):
                notional = trade.notional
                s0, s1 = path[0].equity_index, path[1].equity_index
                strike = s0 / context0.sofr_curve().discount_between(
                    path[0].date, trade.settlement_date
                )
                discount = context1.sofr_curve().discount_between(
                    path[1].date, trade.settlement_date
                )
                forward = -(notional / s0) * (s1 - strike * discount)
                assert forward == pytest.approx(trade.value(context1), abs=1e-12)
                value += forward
            else:
                value += trade.value(context1)
        expected[dealer] = math.ceil(-value / 0.01 - 1e-9) * 0.01
    record, _, _ = run_margin(opened, path=path)
    assert record.status is PathStatus.VALID
    calls = {dealer: amount for day, dealer, amount in _vm_obligations(record) if day == 2}
    assert calls[DEALER_A] == pytest.approx(expected[DEALER_A], abs=TOLERANCE)
    assert calls[DEALER_B] == pytest.approx(expected[DEALER_B], abs=TOLERANCE)
    assert calls[DEALER_A] == pytest.approx(2.01, abs=TOLERANCE)
    navs = [100.0] + [record.day(d).nav for d in range(1, 31)]
    for day in (1, 2, 3):
        attribution = math.fsum(record.day(day).attribution.values())
        assert attribution == pytest.approx(navs[day] - navs[day - 1], abs=TOLERANCE)


def test_minimum_transfer_on_the_engine() -> None:
    """Index +1.2745%: V_A = -0.25490 is called as 0.26 (rounded up); V_B = -0.127450 is
    below the minimum transfer amount: no call."""
    opened = open_plain_funding()
    record, _, _ = run_margin(opened, path=shocked(opened, 1, equity_factor=1.012745))
    calls = _vm_obligations(record)
    assert [(day, dealer) for day, dealer, _ in calls] == [(2, DEALER_A)]
    assert [amount for *_, amount in calls] == pytest.approx([0.26], abs=TOLERANCE)
    assert posted(opened.state, DEALER_B) == 0.0


def test_order_within_a_deadline() -> None:
    """Index +40%: calls 8.00 (A) and 4.00 (B) against 10.00 of cash. A is paid first
    (larger amount); B is the failure with exactly 4.00 - 2.00 = 2.00 unmet; nothing is
    part-paid."""
    opened = open_plain_funding()
    record, _, _ = run_margin(opened, path=shocked(opened, 1, equity_factor=1.40))
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.position, failure.kind) == (2, CASH_DEADLINE, VM)
    assert failure.counterparty == DEALER_B
    assert failure.unmet_amount == pytest.approx(2.00, abs=TOLERANCE)
    assert failure.free_cash == pytest.approx(2.00, abs=TOLERANCE)
    assert statuses(record)[_vm_id(2, DEALER_A)] is ObligationStatus.PAID
    assert posted(opened.state, DEALER_A) == pytest.approx(8.00, abs=TOLERANCE)
    assert posted(opened.state, DEALER_B) == 0.0


def test_return_of_posted_margin_arrives_after_payments() -> None:
    """Index 110 at close 1, back to 100 at close 2. Day 2 the fund posts 2.00 and 1.00;
    day 3 the dealers return them at the cash deadline after every payment; free cash is
    10.00 again and both balances are zero."""
    opened = open_plain_funding()
    record, _, _ = run_margin(opened, path=walk(opened, [1.10, 1.00]))
    assert record.status is PathStatus.VALID
    state = opened.state
    returns = [
        e
        for e in state.ledger.entries
        if e.category is EntryCategory.VARIATION_MARGIN_RETURNED_TO_FUND
    ]
    assert [(e.day, e.position) for e in returns] == [(3, CASH_DEADLINE), (3, CASH_DEADLINE)]
    assert [e.amount for e in returns] == pytest.approx([2.00, 1.00], abs=TOLERANCE)
    assert record.day(3).free_cash == pytest.approx(10.00, abs=TOLERANCE)
    assert posted(state, DEALER_A) == posted(state, DEALER_B) == 0.0


def test_received_margin_is_free_cash_from_the_next_day_only() -> None:
    """Index 90 at close 1: the dealers pay 2.00 and 1.00 at the day-2 cash deadline. An
    obligation of 11.00 due at the same deadline before them cannot use that cash: the
    failure is 11.00 - 10.00 = 1.00. Without it the received cash is free cash on day 3:
    13.00, with R_A = 2.00 and R_B = 1.00."""
    opened = open_plain_funding()
    record, _, _ = run_margin(opened, path=walk(opened, [0.90]))
    assert record.day(2).free_cash == pytest.approx(13.00, abs=TOLERANCE)
    assert received(opened.state, DEALER_A) == pytest.approx(2.00, abs=TOLERANCE)
    assert received(opened.state, DEALER_B) == pytest.approx(1.00, abs=TOLERANCE)

    opened = open_plain_funding()
    injector = InjectingComponent([(2, repo_deficit_cash("drain", 2, 11.00))])
    record, _, _ = run_margin(opened, path=walk(opened, [0.90]), before=[injector])
    assert record.failure is not None
    assert record.failure.obligation == "drain"
    assert record.failure.unmet_amount == pytest.approx(1.00, abs=TOLERANCE)
    assert received(opened.state, DEALER_A) == 0.0


def test_restricted_received_margin() -> None:
    """Received margin restricted: the 2.00 and 1.00 received on day 2 go to restricted
    cash; free cash stays 10.00. When the index returns to 100 the fund returns them on
    day 3 from restricted cash: each call is an obligation of a cash amount of zero whose
    transfer from restricted cash settles at its rank, larger transfer first."""
    config = config_with(
        plain_config(),
        {
            "agreements.0.variation_margin.received_cash_use": "restricted",
            "agreements.1.variation_margin.received_cash_use": "restricted",
        },
    )
    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [0.90, 0.90]))
    state = opened.state
    assert record.day(2).free_cash == pytest.approx(10.00, abs=TOLERANCE)
    assert balance(state, AccountType.RESTRICTED_CASH, DEALER_A) == pytest.approx(2.00)
    assert received(state, DEALER_A) == pytest.approx(2.00)

    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [0.90, 1.00]))
    state = opened.state
    assert record.status is PathStatus.VALID
    assert _vm_obligations(record) == [(3, DEALER_A, 0.0), (3, DEALER_B, 0.0)]
    calls = [item for item in record.obligations if item.obligation.kind is VM]
    assert [item.obligation.transferred for item in calls] == pytest.approx([2.00, 1.00])
    assert {item.status for item in calls} == {ObligationStatus.PAID}
    assert balance(state, AccountType.RESTRICTED_CASH, DEALER_A) == pytest.approx(
        0.0, abs=TOLERANCE
    )
    assert received(state, DEALER_A) == pytest.approx(0.0, abs=TOLERANCE)
    assert record.day(3).free_cash == pytest.approx(10.00, abs=TOLERANCE)
    returned = [
        e for e in state.ledger.entries if e.category is EntryCategory.RESTRICTED_MARGIN_RETURNED
    ]
    assert [(e.day, e.position) for e in returned] == [(3, CASH_DEADLINE), (3, CASH_DEADLINE)]


def _restricted_config() -> FundConfig:
    return config_with(
        plain_config(),
        {
            "agreements.0.variation_margin.received_cash_use": "restricted",
            "agreements.1.variation_margin.received_cash_use": "restricted",
        },
    )


def test_restricted_return_settles_with_its_call_before_a_failure() -> None:
    """Received margin restricted. Index 90 at close 1: R_A = 2.00 and R_B = 1.00 held
    restricted from day 2. Index 140 at close 2: dealer A's transfer of -10.00 returns the
    2.00 from restricted cash and delivers 8.00; dealer B's of -5.00 returns 1.00 and
    delivers 4.00. A's call ranks first and is paid from the 10.00 of free cash, its return
    with it; B's 4.00 then fails with 2.00 unmet, and its return is not made. A liquidity
    failure, with at most one of R_k and Q_k non-zero for each dealer."""
    opened = open_plain_funding(_restricted_config())
    record, _, _ = run_margin(opened, path=walk(opened, [0.90, 1.40]))
    state = opened.state
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    assert record.failure is not None
    assert record.failure.counterparty == DEALER_B
    assert record.failure.unmet_amount == pytest.approx(2.00, abs=TOLERANCE)
    assert statuses(record)[_vm_id(3, DEALER_A)] is ObligationStatus.PAID
    assert received(state, DEALER_A) == pytest.approx(0.0, abs=TOLERANCE)
    assert posted(state, DEALER_A) == pytest.approx(8.00, abs=TOLERANCE)
    assert balance(state, AccountType.RESTRICTED_CASH, DEALER_A) == pytest.approx(
        0.0, abs=TOLERANCE
    )
    assert received(state, DEALER_B) == pytest.approx(1.00, abs=TOLERANCE)
    assert posted(state, DEALER_B) == 0.0
    for dealer in (DEALER_A, DEALER_B):
        assert received(state, dealer) * posted(state, dealer) == 0.0
    assert record.reconciliation_violations == 0


def test_restricted_return_alone_settles_at_its_rank() -> None:
    """Index 90 at close 1, back to 100 at close 2: on day 3 the fund owes only the returns
    of the 2.00 and 1.00 held restricted. A commitment fee of 20.00 at the same deadline,
    a later class, fails against 10.00 of free cash; the returns rank before it and are
    made."""
    fee = Obligation(
        identifier="fee",
        day=3,
        kind=ObligationKind.COMMITMENT_FEE,
        counterparty="standby_lender",
        amount=20.0,
        form=ObligationForm.CASH,
        contract="test_fee",
        settlement=(
            SettlementLeg(
                EntryCategory.COMMITMENT_FEE_PAID,
                Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "commitment_fee"),
                20.0,
            ),
        ),
    )
    opened = open_plain_funding(_restricted_config())
    injector = InjectingComponent([(3, fee)])
    record, _, _ = run_margin(opened, path=walk(opened, [0.90, 1.00]), before=[injector])
    state = opened.state
    assert record.failure is not None and record.failure.obligation == "fee"
    assert statuses(record)[_vm_id(3, DEALER_A)] is ObligationStatus.PAID
    assert statuses(record)[_vm_id(3, DEALER_B)] is ObligationStatus.PAID
    for dealer in (DEALER_A, DEALER_B):
        assert received(state, dealer) == pytest.approx(0.0, abs=TOLERANCE)
        assert balance(state, AccountType.RESTRICTED_CASH, dealer) == pytest.approx(
            0.0, abs=TOLERANCE
        )


def test_interest_on_posted_cash_margin_reference() -> None:
    """Reference setting, index +10% at close 1: the fund posts Q_A on day 2 (2026-01-05)
    and holds it to day 30. Interest owed to the fund accrues at the overnight rate r,
    ACT/360, from the night of 5 January. On day 23 (2026-02-04) dealer A pays January's
    interest Q_A r 27 / 360 (nights 5-31 January) at the cash deadline; the February nights
    to 2026-02-13 remain receivable: Q_A r 12 / 360."""
    opened = open_reference_funding()
    path = shocked(opened, 1, equity_factor=1.10)
    rate = path[0].overnight_rate
    record, vm, _ = run_margin(opened, path=path)
    assert record.status is PathStatus.VALID
    assert {day for day, _, _ in _vm_obligations(record)} == {2}
    state = opened.state
    q_a = posted(state, DEALER_A)
    paid = [
        e
        for e in state.ledger.entries
        if e.category is EntryCategory.COLLATERAL_INTEREST_RECEIVED
        and e.contract == "variation_margin.dealer_a"
    ]
    assert [(e.day, e.position) for e in paid] == [(23, CASH_DEADLINE)]
    assert paid[0].amount == pytest.approx(q_a * rate * 27 / 360, abs=TOLERANCE)
    remaining = balance(
        state, AccountType.COLLATERAL_INTEREST_RECEIVABLE, "variation_margin.dealer_a"
    )
    assert remaining == pytest.approx(q_a * rate * 12 / 360, abs=TOLERANCE)
    assert state.grid.date_of(23) == dt.date(2026, 2, 4)
    split = vm.export_state()["interest"]
    assert isinstance(split, list) and split[0] == {
        "dealer": DEALER_A,
        "contract": "variation_margin.dealer_a",
        "owed_to_fund": {"2026-02": pytest.approx(q_a * rate * 12 / 360, abs=TOLERANCE)},
        "owed_by_fund": {},
    }


def test_interest_on_received_cash_margin_is_an_obligation() -> None:
    """Reference setting, index -10% at close 1: the fund receives R_A on day 2 and owes
    interest R_A r 27 / 360 for January, paid as a collateral-interest obligation at the
    day-23 cash deadline."""
    opened = open_reference_funding()
    path = shocked(opened, 1, equity_factor=0.90)
    rate = path[0].overnight_rate
    record, _, _ = run_margin(opened, path=path)
    r_a = received(opened.state, DEALER_A)
    assert r_a > 1.9
    items = [
        i for i in record.obligations if i.obligation.kind is ObligationKind.COLLATERAL_INTEREST
    ]
    by_dealer = {i.obligation.counterparty: i for i in items}
    item = by_dealer[DEALER_A]
    assert item.obligation.day == 23
    assert item.status is ObligationStatus.PAID
    assert item.obligation.amount == pytest.approx(r_a * rate * 27 / 360, abs=TOLERANCE)


def test_dealer_b_trades_do_not_change_dealer_a_margin() -> None:
    """Doubling dealer B's forward (its custodian topped up to the new requirement 3.60
    from free T2) changes B's calls and nothing of dealer A's netting set."""
    base = open_plain_funding()
    record, _, _ = run_margin(base, path=shocked(base, 1, equity_factor=1.10))
    config = config_with(
        plain_config(),
        {
            "trades.2.notional": 20.0,
            "inventory.0.market_value": 22.50,
            "inventory.2.market_value": 3.75,
        },
    )
    other = open_plain_funding(config)
    changed, _, _ = run_margin(other, path=shocked(other, 1, equity_factor=1.10))
    a = [o for o in _vm_obligations(record) if o[1] == DEALER_A]
    assert a == [o for o in _vm_obligations(changed) if o[1] == DEALER_A]
    b = [o for o in _vm_obligations(changed) if o[1] == DEALER_B]
    assert [(day, dealer) for day, dealer, _ in b] == [(2, DEALER_B)]
    assert [amount for *_, amount in b] == pytest.approx([2.00], abs=TOLERANCE)
    assert posted(base.state, DEALER_A) == posted(other.state, DEALER_A)


def test_calls_use_only_the_previous_close() -> None:
    """Changing the closes from day 3 on leaves every call of days 1-3 identical, and the
    observations of days 1-3 bit-identical."""
    calls = []
    observed = []
    for later in (1.00, 1.30):
        opened = open_plain_funding()
        path = walk(opened, [1.10, 1.05, later])
        policy = RecordingPolicy()
        record, _, _ = run_margin(opened, path=path, policy=policy)
        calls.append([o for o in _vm_obligations(record) if o[0] <= 3])
        observed.append([obs.as_record() for obs in policy.observations[:3]])
    assert calls[0] == calls[1]
    assert observed[0] == observed[1]


def test_terms_in_force_show_the_calls() -> None:
    opened = open_plain_funding()
    policy = RecordingPolicy()
    run_margin(opened, path=walk(opened, [1.10, 0.95]), policy=policy)
    day2 = policy.observations[1].terms["variation_margin"]
    assert day2[f"call.{DEALER_A}"] == pytest.approx(-2.00)
    assert day2[f"payment.{DEALER_A}"] == pytest.approx(2.00)
    day3 = policy.observations[2].terms["variation_margin"]
    assert day3[f"call.{DEALER_A}"] == pytest.approx(3.00)
    assert day3[f"receipt.{DEALER_A}"] == pytest.approx(3.00)
    notices = [n for n in policy.observations[2].notices if n.subject == "variation_margin_call"]
    value = next(n.value for n in notices if n.day == 3)
    assert isinstance(value, tuple) and value[0] == DEALER_A
    assert list(value[1:]) == pytest.approx([3.0, 2.0, 1.0], abs=TOLERANCE)


def test_determinism() -> None:
    records = []
    for _ in range(2):
        opened = open_reference_funding()
        record, vm, ia = run_margin(opened, path=walk(opened, [1.10, 0.97, 1.02]))
        records.append((record.as_record(), vm.export_state(), ia.export_state()))
    assert records[0] == records[1]


@settings(max_examples=40, deadline=None)
@given(steps=st.lists(st.floats(min_value=-0.06, max_value=0.06), min_size=3, max_size=8))
def test_margin_properties_on_generated_paths(steps: list[float]) -> None:
    """On generated index paths: at most one of R_k and Q_k is non-zero after every day;
    every call is at least the minimum transfer amount and on the 0.01 grid; variation
    margin moves no NAV (each day's NAV change is the market P&L of the day); posted less
    received equals the cash paid out less the cash received under the margin categories
    (conservation)."""
    opened = open_plain_funding()
    factors: list[float] = []
    level = 1.0
    for step in steps:
        level *= 1.0 + step
        factors.append(level)
    record, _, _ = run_margin(opened, path=walk(opened, factors))
    assert record.status in (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE)
    assert record.reconciliation_violations == 0
    state = opened.state
    for _, _, amount in _vm_obligations(record):
        assert amount >= 0.25 - 1e-12
        assert abs(amount / 0.01 - round(amount / 0.01)) < 1e-6
    for dealer in (DEALER_A, DEALER_B):
        assert min(posted(state, dealer), received(state, dealer)) <= 1e-12
        out_ = math.fsum(
            e.amount
            for e in state.ledger.entries
            if e.contract == f"variation_margin.{dealer}"
            and e.category
            in (
                EntryCategory.VARIATION_MARGIN_POSTED,
                EntryCategory.VARIATION_MARGIN_RETURNED_BY_FUND,
            )
        )
        in_ = math.fsum(
            e.amount
            for e in state.ledger.entries
            if e.contract == f"variation_margin.{dealer}"
            and e.category
            in (
                EntryCategory.VARIATION_MARGIN_RECEIVED,
                EntryCategory.VARIATION_MARGIN_RETURNED_TO_FUND,
            )
        )
        assert out_ - in_ == pytest.approx(
            posted(state, dealer) - received(state, dealer), abs=1e-9
        )
    for daily in record.daily:
        if daily.day >= 2 and daily.day <= len(factors) + 1 and not daily.post_failure:
            pnl = math.fsum(daily.attribution.values())
            previous = record.day(daily.day - 1).nav
            assert daily.nav - previous == pytest.approx(pnl, abs=1e-9)
    margin_entries = [
        e
        for e in state.ledger.entries
        if e.category
        in (
            EntryCategory.VARIATION_MARGIN_POSTED,
            EntryCategory.VARIATION_MARGIN_RECEIVED,
            EntryCategory.VARIATION_MARGIN_RETURNED_BY_FUND,
            EntryCategory.VARIATION_MARGIN_RETURNED_TO_FUND,
        )
    ]
    assert all(FREE_CASH in (e.debit, e.credit) for e in margin_entries)
    assert all(
        e.debit.kind.attribution is None and e.credit.kind.attribution is None
        for e in margin_entries
    )
