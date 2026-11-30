"""NAV-decline termination on the event engine: hand-calculated cases in the plain setting.

The term is enabled for both dealers at 99.5% of opening NAV (the reference level of 75% is
not reachable on short constructed paths; the arithmetic is the same). NAV moves by
``0.4 x - 0.3 x = 0.1 x`` for an index move of ``x`` points while the forwards are open.
Termination at the open of ``t`` after a prior close at or below 99.50; valuation at the
close of ``t``; settlement at the cash deadline of ``t + 2``; the independent amount is
free from ``t + 3``.
"""

from __future__ import annotations

import pytest
from margin_testing import (
    DEALER_A,
    DEALER_B,
    TOLERANCE,
    InjectingComponent,
    RecordingPolicy,
    balance,
    config_with,
    open_plain_funding,
    plain_config,
    posted,
    received,
    run_margin,
    statuses,
    walk,
)
from simulation_testing import Inflow, repo_deficit_cash

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import INDEPENDENT_AMOUNT, obligation_identifier, pledge
from marginbound.institution.accounts import AccountType
from marginbound.institution.inventory import FREE, custodian
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.margin import (
    TerminationSchedule,
    fixed_close_outs,
    nav_decline_triggered,
    terminations,
)
from marginbound.simulation import (
    Action,
    InvalidInputError,
    ObligationKind,
    ObligationStatus,
    Observation,
    PathStatus,
)

CASH_DEADLINE = EventPosition.CASH_DEADLINE


def _enabled(extra: dict[str, object] | None = None) -> FundConfig:
    updates: dict[str, object] = {}
    for index in (0, 1):
        updates[f"agreements.{index}.termination.nav_decline_enabled"] = True
        updates[f"agreements.{index}.termination.nav_decline_fraction"] = 0.995
    updates.update(extra or {})
    return config_with(plain_config(), updates)


def _close_out_id(day: int, dealer: str) -> str:
    return obligation_identifier(INDEPENDENT_AMOUNT, ObligationKind.CLOSE_OUT, day, dealer)


def test_trigger_is_at_or_below_the_fraction() -> None:
    assert nav_decline_triggered(75.0, 100.0, 0.75)
    assert nav_decline_triggered(74.9, 100.0, 0.75)
    assert not nav_decline_triggered(75.01, 100.0, 0.75)
    with pytest.raises(InvalidInputError):
        TerminationSchedule("dealer_a", 3, 3, 3, 4)


def test_off_in_the_reference() -> None:
    """With the term off, a fall of NAV to 96.00 terminates nothing."""
    opened = open_plain_funding()
    policy = RecordingPolicy()
    record, _, _ = run_margin(opened, path=walk(opened, [0.60]), policy=policy)
    assert record.status is PathStatus.VALID
    assert terminations(policy.observations[-1].notices) == ()
    assert opened.state.netting_set_values().keys() == {DEALER_A, DEALER_B}


def test_amount_owed_to_the_fund() -> None:
    """Index 90 at close 1: NAV(1) = 99.00 <= 99.50, both agreements terminate at the open
    of day 2; no call is made on day 2. Close-out value fixed at the close of day 2:
    N_A = V_A = +2.00, N_B = +1.00 (no margin had moved). The dealers pay 2.00 and 1.00 at
    the day-4 cash deadline; the custodians' T2 (3.75 and 2.25) is free from day 5. After
    the valuation the trades are gone: a further fall to 80 at close 3 moves NAV by the
    equity holding alone, 0.4 x -10 = -4.00."""
    config = _enabled()
    opened = open_plain_funding(config)
    policy = RecordingPolicy()
    record, _, ia = run_margin(opened, path=walk(opened, [0.90, 0.90, 0.80]), policy=policy)
    assert record.status is PathStatus.VALID
    assert not [
        i for i in record.obligations if i.obligation.kind is ObligationKind.VARIATION_MARGIN
    ]
    notices = policy.observations[-1].notices
    assert [s.as_record() for s in terminations(notices)] == [
        {
            "dealer": d,
            "termination_day": 2,
            "valuation_day": 2,
            "settlement_day": 4,
            "release_day": 5,
        }
        for d in (DEALER_A, DEALER_B)
    ]
    assert fixed_close_outs(notices) == {
        DEALER_A: pytest.approx(2.00, abs=TOLERANCE),
        DEALER_B: pytest.approx(1.00, abs=TOLERANCE),
    }
    state = opened.state
    receipts = [e for e in state.ledger.entries if e.category is EntryCategory.CLOSE_OUT_RECEIVED]
    assert [(e.day, e.position) for e in receipts] == [(4, CASH_DEADLINE), (4, CASH_DEADLINE)]
    assert [e.amount for e in receipts] == pytest.approx([2.00, 1.00], abs=TOLERANCE)
    assert record.day(4).free_cash == pytest.approx(13.00, abs=TOLERANCE)
    assert record.day(2).nav == pytest.approx(99.00, abs=TOLERANCE)
    assert record.day(3).nav - record.day(2).nav == pytest.approx(-4.00, abs=TOLERANCE)
    assert dict(state.netting_set_values()) == {}
    for kind in (AccountType.DERIVATIVE_RECEIVABLE, AccountType.CLAIM_ON_ESTATE):
        assert balance(state, kind, DEALER_A) == pytest.approx(0.0, abs=TOLERANCE)
    assert state.inventory.at("T2", custodian(DEALER_A)) == 0.0
    releases = [
        r
        for r in state.inventory.records
        if r.source == custodian(DEALER_A) and r.destination == FREE
    ]
    assert [(r.day, r.position) for r in releases] == [(5, EventPosition.SCHEDULED_FLOWS)]
    assert [r.quantity for r in releases] == pytest.approx([3.75], abs=TOLERANCE)
    closed = ia.export_state()["close_outs"]
    assert isinstance(closed, dict) and set(closed) == {DEALER_A, DEALER_B}


def test_amount_owed_by_the_fund() -> None:
    """Index 96 / 94 / 98 at closes 1-3. NAV(1) = 99.60 (no termination), NAV(2) = 99.40:
    termination at the open of day 3. Day 2 calls on close 1: the dealers pay
    R_A = 0.80 and R_B = 0.40. Valuation at close 3: V_A = +0.40, V_B = +0.20, so
    N_A = 0.40 - 0.80 = -0.40 and N_B = -0.20: the fund pays 0.40 and 0.20 at the day-5 cash
    deadline as close-out obligations; the fixing leaves NAV unchanged; the independent
    amount is free from day 6."""
    config = _enabled()
    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [0.96, 0.94, 0.98]))
    assert record.status is PathStatus.VALID
    found = {i.obligation.identifier: i for i in record.obligations}
    a, b = found[_close_out_id(5, DEALER_A)], found[_close_out_id(5, DEALER_B)]
    assert a.obligation.amount == pytest.approx(0.40, abs=TOLERANCE)
    assert b.obligation.amount == pytest.approx(0.20, abs=TOLERANCE)
    assert a.status is b.status is ObligationStatus.PAID
    assert record.day(3).nav == pytest.approx(99.80, abs=TOLERANCE)
    assert record.day(5).nav == pytest.approx(99.80, abs=TOLERANCE)
    assert record.day(5).free_cash == pytest.approx(10.00 + 1.20 - 0.60, abs=TOLERANCE)
    state = opened.state
    assert received(state, DEALER_A) == posted(state, DEALER_A) == 0.0
    assert balance(state, AccountType.CLOSE_OUT_PAYABLE, DEALER_A) == pytest.approx(
        0.0, abs=TOLERANCE
    )
    assert state.inventory.at("T2", custodian(DEALER_B)) == 0.0
    releases = [r for r in state.inventory.records if r.source == custodian(DEALER_B)]
    assert [r.day for r in releases] == [6]


def test_restricted_margin_is_applied_then_released() -> None:
    """As before with received margin restricted: R_A = 0.80 and R_B = 0.40 sit in
    restricted cash. At the day-5 settlement 0.40 and 0.20 of it pay the close-out amounts
    with no free-cash obligation, and the rest becomes free cash: 10.00 + 0.40 + 0.20."""
    config = _enabled(
        {
            "agreements.0.variation_margin.received_cash_use": "restricted",
            "agreements.1.variation_margin.received_cash_use": "restricted",
        }
    )
    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [0.96, 0.94, 0.98]))
    assert record.status is PathStatus.VALID
    assert not [i for i in record.obligations if i.obligation.kind is ObligationKind.CLOSE_OUT]
    assert record.day(5).free_cash == pytest.approx(10.60, abs=TOLERANCE)
    state = opened.state
    assert balance(state, AccountType.RESTRICTED_CASH, DEALER_A) == pytest.approx(
        0.0, abs=TOLERANCE
    )
    released = [
        e for e in state.ledger.entries if e.category is EntryCategory.RESTRICTED_MARGIN_RELEASED
    ]
    assert [e.day for e in released] == [5, 5]
    assert [e.amount for e in released] == pytest.approx([0.40, 0.20], abs=TOLERANCE)


def test_non_payment_is_a_liquidity_failure_and_the_collateral_stays() -> None:
    """Free cash on day 5 is 11.20 (10.00 and the 1.20 received on day 2). An earlier cash
    obligation of 11.10 leaves 0.10: dealer A's 0.40 is the failure with 0.30 unmet, dealer
    B's 0.20 is recorded unpaid, and the independent amount stays at the custodians."""
    config = _enabled()
    opened = open_plain_funding(config)
    injector = InjectingComponent([(5, repo_deficit_cash("drain", 5, 11.10))])
    record, _, _ = run_margin(opened, path=walk(opened, [0.96, 0.94, 0.98]), before=[injector])
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.kind, failure.counterparty) == (
        5,
        ObligationKind.CLOSE_OUT,
        DEALER_A,
    )
    assert failure.unmet_amount == pytest.approx(0.30, abs=TOLERANCE)
    assert statuses(record)[_close_out_id(5, DEALER_B)] is ObligationStatus.UNPAID
    assert opened.state.inventory.at("T2", custodian(DEALER_A)) == pytest.approx(3.75)


def test_close_out_payment_within_grace_delays_the_release() -> None:
    """Grace on close-out amounts: dealer A's 0.40 is overdue on day 5 and cured on day 6
    from 1.00 arriving at the securities window; the independent amount is released the
    business day after the cure, day 7."""
    config = _enabled(
        {
            "agreements.0.termination.grace_period_days": 1,
            "agreements.1.termination.grace_period_days": 1,
        }
    )
    opened = open_plain_funding(config)
    injector = InjectingComponent(
        [(5, repo_deficit_cash("drain", 5, 11.10))],
        [Inflow(6, EventPosition.SECURITIES_INFLOWS, 1.00, "dealer_c")],
    )
    record, _, _ = run_margin(opened, path=walk(opened, [0.96, 0.94, 0.98]), before=[injector])
    assert record.status is PathStatus.VALID
    item = {i.obligation.identifier: i for i in record.obligations}[_close_out_id(5, DEALER_A)]
    assert item.status is ObligationStatus.PAID
    assert item.resolved is not None and item.resolved.day == 6
    releases = [r for r in opened.state.inventory.records if r.source == custodian(DEALER_A)]
    assert [r.day for r in releases] == [7]


def test_no_independent_amount_action_after_termination() -> None:
    def rule(observation: Observation) -> list[Action]:
        if observation.day == 3:
            return [pledge(custodian(DEALER_A), [("T2", 0.10)])]
        return []

    config = _enabled()
    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [0.90]), policy=RecordingPolicy(rule))
    assert [(a.accepted, a.reason) for a in record.actions] == [
        (False, f"the agreement with {DEALER_A} has terminated")
    ]


@pytest.mark.parametrize("netting", [False, True])
def test_amount_owed_to_the_fund_is_received_once(netting: bool) -> None:
    """Dealer A alone terminates: index 90 at closes 1 and 2, 100 at close 3. The fund
    returns the 1.00 dealer B paid on day 2 at the day-4 cash deadline, so with same-cutoff
    netting the dealer receipts are taken early there, before that payment. Dealer A's
    N_A = +2.00 is received once either way, from the close-out receivable, which ends at
    zero; free cash ends at 10 + 2 = 12 and NAV is the same in both runs."""
    config = config_with(
        plain_config(),
        {
            "margin_settlement.same_cutoff_netting": netting,
            "agreements.0.termination.nav_decline_enabled": True,
            "agreements.0.termination.nav_decline_fraction": 0.995,
        },
    )
    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [0.90, 0.90, 1.00]))
    assert record.status is PathStatus.VALID
    state = opened.state
    receipts = [e for e in state.ledger.entries if e.category is EntryCategory.CLOSE_OUT_RECEIVED]
    assert [(e.day, e.position, e.credit.kind) for e in receipts] == [
        (4, CASH_DEADLINE, AccountType.CLOSE_OUT_RECEIVABLE)
    ]
    assert receipts[0].amount == pytest.approx(2.00, abs=TOLERANCE)
    assert balance(state, AccountType.CLOSE_OUT_RECEIVABLE, DEALER_A) == pytest.approx(
        0.0, abs=TOLERANCE
    )
    assert balance(state, AccountType.CLAIM_ON_ESTATE, DEALER_A) == 0.0
    assert state.free_cash() == pytest.approx(12.00, abs=TOLERANCE)
    assert record.daily[-1].nav == pytest.approx(102.00, abs=TOLERANCE)
