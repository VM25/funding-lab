"""Grace and same-cutoff netting sensitivities with the margin components, plain setting.

Index 140 at the close of day 1: calls of 8.00 (dealer A) and 4.00 (dealer B) on day 2
against 10.00 of free cash.
"""

from __future__ import annotations

import pytest
from margin_testing import (
    DEALER_A,
    DEALER_B,
    TOLERANCE,
    InjectingComponent,
    config_with,
    open_plain_funding,
    plain_config,
    posted,
    received,
    run_margin,
    statuses,
    walk,
)
from simulation_testing import Inflow

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import obligation_identifier
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.simulation import ObligationKind, ObligationStatus, PathRecord, PathStatus

VM = ObligationKind.VARIATION_MARGIN
CASH_DEADLINE = EventPosition.CASH_DEADLINE


def _vm_id(day: int, dealer: str) -> str:
    return obligation_identifier("variation_margin", VM, day, dealer)


def _vm_days(record: PathRecord, dealer: str) -> list[int]:
    return [
        item.obligation.day
        for item in record.obligations
        if item.obligation.kind is VM and item.obligation.counterparty == dealer
    ]


def test_missed_margin_call_is_overdue_and_not_called_twice() -> None:
    """Grace of one day for dealer B. Day 2: A's 8.00 is paid, B's 4.00 (2.00 of cash
    left) is overdue. Day 3 calls are made against Q_B as if the 4.00 had been posted, so
    no second call; 3.00 arriving at the day-3 securities window cures it at the cash
    deadline: Q_B = 4.00."""
    config = config_with(plain_config(), {"agreements.1.termination.grace_period_days": 1})
    opened = open_plain_funding(config)
    injector = InjectingComponent(
        (), [Inflow(3, EventPosition.SECURITIES_INFLOWS, 3.00, "dealer_c")]
    )
    record, _, _ = run_margin(opened, path=walk(opened, [1.40]), before=[injector])
    assert record.status is PathStatus.VALID
    item = {i.obligation.identifier: i for i in record.obligations}[_vm_id(2, DEALER_B)]
    assert item.status is ObligationStatus.PAID
    assert item.overdue is not None and item.overdue.day == 2
    assert item.resolved is not None and (item.resolved.day, item.resolved.position) == (
        3,
        CASH_DEADLINE,
    )
    assert _vm_days(record, DEALER_B) == [2]
    assert posted(opened.state, DEALER_B) == pytest.approx(4.00, abs=TOLERANCE)
    assert record.day(3).free_cash == pytest.approx(2.00 + 3.00 - 4.00, abs=TOLERANCE)


def test_uncured_margin_call_fails_at_the_original_deadline() -> None:
    """No resources arrive: on day 3 the 4.00 is still unmet against 2.00, and the failure
    is recorded at the day-2 cash deadline with 2.00 unmet; survival is 2 days."""
    config = config_with(plain_config(), {"agreements.1.termination.grace_period_days": 1})
    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [1.40]))
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.position, failure.obligation) == (
        2,
        CASH_DEADLINE,
        _vm_id(2, DEALER_B),
    )
    assert failure.grace_expiry_day == 3
    assert failure.unmet_amount == pytest.approx(2.00, abs=TOLERANCE)
    assert record.survival_days == 2
    assert record.day(2).failure_day is False and record.day(3).failure_day is True


def test_dealer_suspends_its_payments_while_the_fund_is_overdue() -> None:
    """Grace of two days for dealer B; index 140 at close 1, 120 from close 2. Day 2: A's
    8.00 paid (cash 2.00), B's 4.00 overdue. Day 3: A returns 8.00 - 4.00 = 4.00 (cash
    6.00); B owes the fund 2.00 (V_B = -2.00 against Q_B pro forma 4.00) but suspends it
    while the fund is overdue, and the 4.00 is not cured (2.00 at the deadline). Day 4: the
    4.00 is cured (cash 2.00) and B, no longer owed anything overdue, returns 2.00: Q_B =
    2.00, Q_A = 4.00, cash 4.00."""
    config = config_with(plain_config(), {"agreements.1.termination.grace_period_days": 2})
    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [1.40, 1.20]))
    assert record.status is PathStatus.VALID
    state = opened.state
    assert record.day(3).free_cash == pytest.approx(6.00, abs=TOLERANCE)
    assert record.day(3).obligations_overdue == (_vm_id(2, DEALER_B),)
    assert record.day(4).free_cash == pytest.approx(4.00, abs=TOLERANCE)
    assert posted(state, DEALER_A) == pytest.approx(4.00, abs=TOLERANCE)
    assert posted(state, DEALER_B) == pytest.approx(2.00, abs=TOLERANCE)
    suspended = [e for e in record.events or () if e.event == "dealer_payment_suspended"]
    assert [(e.day, e.detail["dealer"]) for e in suspended] == [(3, DEALER_B)]


def test_grace_applies_only_to_the_dealer_whose_agreement_grants_it() -> None:
    config = config_with(plain_config(), {"agreements.0.termination.grace_period_days": 1})
    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [1.40]))
    assert record.failure is not None
    assert (record.failure.day, record.failure.grace_expiry_day) == (2, None)
    assert record.failure.counterparty == DEALER_B


def _right_way_b(netting: bool) -> FundConfig:
    return config_with(
        plain_config(),
        {"trades.2.position": "long", "margin_settlement.same_cutoff_netting": netting},
    )


def test_same_cutoff_netting_off_receipts_do_not_fund_payments() -> None:
    """Dealer B's forward long. Index 160 at close 1: the fund owes A 12.00 and is owed
    6.00 by B at the same cash deadline. Netting off: 12.00 against 10.00 fails with 2.00
    unmet; B's payment, due after every payment, never arrives."""
    config = _right_way_b(False)
    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [1.60]))
    assert record.failure is not None
    assert record.failure.unmet_amount == pytest.approx(2.00, abs=TOLERANCE)
    assert received(opened.state, DEALER_B) == 0.0


def test_same_cutoff_netting_on_receipts_fund_dealer_payments() -> None:
    """Netting on: B's 6.00 is received at the cut-off and funds A's 12.00; free cash
    10.00 + 6.00 - 12.00 = 4.00; R_B = 6.00, Q_A = 12.00."""
    config = _right_way_b(True)
    opened = open_plain_funding(config)
    record, _, _ = run_margin(opened, path=walk(opened, [1.60]))
    assert record.status is PathStatus.VALID
    assert record.day(2).free_cash == pytest.approx(4.00, abs=TOLERANCE)
    state = opened.state
    assert received(state, DEALER_B) == pytest.approx(6.00, abs=TOLERANCE)
    assert posted(state, DEALER_A) == pytest.approx(12.00, abs=TOLERANCE)
    assert statuses(record)[_vm_id(2, DEALER_A)] is ObligationStatus.PAID
    inflows = [
        e
        for e in state.ledger.entries
        if e.category is EntryCategory.VARIATION_MARGIN_RECEIVED and e.day == 2
    ]
    assert [e.amount for e in inflows] == [pytest.approx(6.00)]


def test_a_failure_under_grace_is_measured_at_the_missed_deadline() -> None:
    """Index 160 at close 1: on day 2 the fund owes A 12.00 and B 6.00 against 10.00. With
    no grace A's 12.00 fails with 2.00 unmet against 10.00 of free cash. With one day of
    grace for both dealers it is overdue, B's 6.00 is paid, and on day 3 it is unmet by
    8.00 against 4.00; the failure is recorded at the day-2 deadline with the same
    measurements as without grace, the day-3 ones beside them."""
    records = {}
    for days in (0, 1):
        config = config_with(
            plain_config(),
            {f"agreements.{i}.termination.grace_period_days": days for i in (0, 1)},
        )
        opened = open_plain_funding(config)
        records[days], _, _ = run_margin(opened, path=walk(opened, [1.60]))
    plain, graced = records[0].failure, records[1].failure
    assert plain is not None and graced is not None
    for failure in (plain, graced):
        assert (failure.day, failure.obligation) == (2, _vm_id(2, DEALER_A))
        assert failure.unmet_amount == pytest.approx(2.00, abs=TOLERANCE)
        assert failure.free_cash == pytest.approx(10.00, abs=TOLERANCE)
    assert graced.nav == pytest.approx(plain.nav, abs=TOLERANCE)
    assert plain.grace_expiry_day is None and plain.expiry_unmet_amount is None
    assert graced.grace_expiry_day == 3
    assert graced.expiry_unmet_amount == pytest.approx(8.00, abs=TOLERANCE)
    assert graced.expiry_free_cash == pytest.approx(4.00, abs=TOLERANCE)
