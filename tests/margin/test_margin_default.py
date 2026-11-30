"""Variation margin and independent amount with a dealer in default, and the NAV-decline
termination through the institution's termination of a netting set.

From the open of the default day no call is made with the dealer, no payment of the dealer
is received, no collateral interest accrues after the open of the default day and none is
paid; the dealer's independent amount is neither tested, pledged nor released on request,
and a segregated independent amount is released with its cash and accrued interest on
``max(tau + 5, t_x + 1)``. The other dealer's agreement carries on.
"""

from __future__ import annotations

import json
import math

import pytest
from margin_default_testing import account, run_default
from margin_testing import (
    DEALER_A,
    DEALER_B,
    TOLERANCE,
    RecordingPolicy,
    conditions,
    config_with,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
    run_margin,
    walk,
)

from marginbound.config.schema import FundConfig
from marginbound.counterparty.types import DefaultSchedule
from marginbound.funding.actions import (
    INDEPENDENT_AMOUNT,
    VARIATION_MARGIN,
    independent_amount_contract,
    variation_margin_contract,
)
from marginbound.institution.accounts import AccountType
from marginbound.institution.inventory import FREE, custodian
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.institution.state import TerminationBalance
from marginbound.margin.termination import (
    closed_dealers,
    dealer_defaults,
    defaulted_dealers,
)
from marginbound.simulation import ObligationKind, PathStatus

TAU = 6
FACTORS = [0.97, 0.95, 0.96, 0.99, 1.02, 1.01, 0.98, 1.03, 0.97, 1.0, 0.96, 1.04]


def _with_cash_independent_amount(base: FundConfig, amount: float) -> FundConfig:
    data = json.loads(json.dumps(base.model_dump(mode="json")))
    data["cash_independent_amounts"] = [{"dealer_id": DEALER_A, "amount": amount}]
    data["opening_cash"] = data["opening_cash"] - amount
    return FundConfig.model_validate(data)


def test_variation_margin_stops_at_the_default_and_the_survivor_carries_on() -> None:
    """Reference setting, index moving every day, dealer A in default from day 6: A's calls
    end with day 5 and its collateral interest accrues last at the open of day 6; B is
    called and accrues interest throughout, and B's interest is paid on day 23."""
    opened = open_reference_funding()
    policy = RecordingPolicy()
    run = run_default(
        opened,
        DefaultSchedule.from_days({DEALER_A: TAU}),
        path=walk(opened, FACTORS),
        policy=policy,
    )
    assert run.record.status is PathStatus.VALID
    margin = [i.obligation for i in run.record.obligations]
    calls_a = [
        o.day
        for o in margin
        if o.kind is ObligationKind.VARIATION_MARGIN and o.counterparty == DEALER_A
    ]
    calls_b = [
        o.day
        for o in margin
        if o.kind is ObligationKind.VARIATION_MARGIN and o.counterparty == DEALER_B
    ]
    assert calls_a and max(calls_a) < TAU
    assert calls_b and max(calls_b) > TAU
    entries = run.state.ledger.entries
    contract_a = variation_margin_contract(DEALER_A)
    contract_b = variation_margin_contract(DEALER_B)
    receipts_a = [
        e.day
        for e in entries
        if e.contract == contract_a
        and e.category
        in (
            EntryCategory.VARIATION_MARGIN_RECEIVED,
            EntryCategory.VARIATION_MARGIN_RETURNED_TO_FUND,
        )
    ]
    assert all(day < TAU for day in receipts_a)
    accruals_a = [
        (e.day, e.position)
        for e in entries
        if e.contract == contract_a and e.category is EntryCategory.ACCRUAL
    ]
    assert max(accruals_a) == (TAU, EventPosition.OPEN)
    accruals_b = [
        e.day for e in entries if e.contract == contract_b and e.category is EntryCategory.ACCRUAL
    ]
    assert max(accruals_b) == 30
    interest = [
        (e.day, e.contract)
        for e in entries
        if e.category
        in (EntryCategory.COLLATERAL_INTEREST_PAID, EntryCategory.COLLATERAL_INTEREST_RECEIVED)
    ]
    assert (23, contract_b) in interest and all(c != contract_a for _, c in interest)
    for kind in (
        AccountType.COLLATERAL_INTEREST_RECEIVABLE,
        AccountType.COLLATERAL_INTEREST_PAYABLE,
    ):
        assert account(run.state, kind, contract_a) == 0.0
    by_day = {o.day: o for o in policy.observations}
    terms = by_day[TAU].terms[VARIATION_MARGIN]
    assert terms[f"terminated.{DEALER_A}"] is True and terms[f"in_default.{DEALER_A}"] is True
    assert terms[f"call.{DEALER_A}"] is None
    assert terms[f"in_default.{DEALER_B}"] is False
    assert by_day[TAU - 1].terms[VARIATION_MARGIN][f"in_default.{DEALER_A}"] is False


def test_independent_amount_is_not_tested_for_a_dealer_in_default() -> None:
    """Severe regime: the multiplier of 1.5 effective on day 6 calls B's deficit of 0.945
    in cash; A, in default from day 4, is not tested and its terms are closed."""
    opened = open_plain_funding()
    policy = RecordingPolicy()
    run = run_default(
        opened,
        DefaultSchedule.from_days({DEALER_A: 4}),
        path=walk(opened, [0.93]),
        funding=conditions("severe", opened.state.configuration),
        policy=policy,
    )
    deficits = [
        (i.obligation.day, i.obligation.counterparty)
        for i in run.record.obligations
        if i.obligation.kind is ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH
    ]
    assert deficits == [(6, DEALER_B)]
    by_day = {o.day: o for o in policy.observations}
    terms = by_day[6].terms[INDEPENDENT_AMOUNT]
    assert terms[f"in_default.{DEALER_A}"] is True
    assert terms[f"requirement.{DEALER_A}"] is None and terms[f"deficit_called.{DEALER_A}"] is False
    assert terms[f"deficit_called.{DEALER_B}"] is True


def test_cash_independent_amount_stops_earning_and_is_released_with_its_interest() -> None:
    """Reference setting with 0.50 of cash posted to dealer A at the as-of date. Default on
    day 6: interest at the overnight rate accrues to the open of day 6,
    0.50 r (date 6 - date 0) / 360, and no more; on the release day, max(11, 15) = 15, the
    cash and that interest are paid at the cash deadline with the T2, free from day 16."""
    config = _with_cash_independent_amount(reference_config(), 0.50)
    opened = open_reference_funding(config)
    state = opened.state
    rate = state.market_state.overnight_rate
    run = run_default(opened, DefaultSchedule.from_days({DEALER_A: TAU}), path=walk(opened, [1.0]))
    assert run.record.status is PathStatus.VALID
    (result,) = run.component.close_out_records()
    assert result.dates.ia_release_day == 15 and result.ia_free_day == 16
    days = (state.grid.date_of(TAU) - state.grid.date_of(0)).days
    interest = 0.50 * rate * days / 360.0
    contract = independent_amount_contract(DEALER_A)
    entries = state.ledger.entries
    accruals = [
        e for e in entries if e.contract == contract and e.category is EntryCategory.ACCRUAL
    ]
    assert max(e.day for e in accruals) == TAU
    assert math.fsum(e.amount for e in accruals) == pytest.approx(interest, abs=TOLERANCE)
    returned = [e for e in entries if e.category is EntryCategory.CASH_INDEPENDENT_AMOUNT_RETURNED]
    assert [(e.day, e.position) for e in returned] == [(15, EventPosition.CASH_DEADLINE)]
    assert returned[0].amount == pytest.approx(0.50, abs=TOLERANCE)
    received = [
        e
        for e in entries
        if e.category is EntryCategory.COLLATERAL_INTEREST_RECEIVED and e.contract == contract
    ]
    assert [e.day for e in received] == [15]
    assert received[0].amount == pytest.approx(interest, abs=TOLERANCE)
    assert account(state, AccountType.CASH_INDEPENDENT_AMOUNT, DEALER_A) == 0.0
    moves = [r for r in state.inventory.records if r.source == custodian(DEALER_A)]
    assert [(r.day, r.destination) for r in moves] == [(15, FREE)]


def test_cash_independent_amount_held_by_the_dealer_joins_the_claim_with_its_interest() -> None:
    """Custody sensitivity with 0.50 of cash at dealer A: at the default on day 6 the cash,
    the interest accrued on it and the T2 join the claim; nothing is released later."""
    base = config_with(
        reference_config(), {"agreements.0.independent_amount.custody": "held_by_dealer"}
    )
    config = _with_cash_independent_amount(base, 0.50)
    opened = open_reference_funding(config)
    state = opened.state
    rate = state.market_state.overnight_rate
    run = run_default(opened, DefaultSchedule.from_days({DEALER_A: TAU}), path=walk(opened, [1.0]))
    assert run.record.status is PathStatus.VALID
    days = (state.grid.date_of(TAU) - state.grid.date_of(0)).days
    interest = 0.50 * rate * days / 360.0
    derecognised = [
        e
        for e in state.ledger.entries
        if e.category is EntryCategory.DERECOGNITION and e.contract == DEALER_A
    ]
    by_kind = {e.credit.kind: e.amount for e in derecognised}
    assert by_kind[AccountType.CASH_INDEPENDENT_AMOUNT] == pytest.approx(0.50, abs=TOLERANCE)
    assert by_kind[AccountType.COLLATERAL_INTEREST_RECEIVABLE] == pytest.approx(
        interest, abs=TOLERANCE
    )
    (result,) = run.component.close_out_records()
    settlement = run.component.settlements()[DEALER_A]
    assert settlement.independent_amount == pytest.approx(
        math.fsum(by_kind.values()), abs=TOLERANCE
    )
    assert result.independent_amount == pytest.approx(
        by_kind[AccountType.SECURITIES] + 0.50, abs=TOLERANCE
    )
    contract = independent_amount_contract(DEALER_A)
    assert account(state, AccountType.COLLATERAL_INTEREST_RECEIVABLE, contract) == 0.0
    assert not [
        e
        for e in state.ledger.entries
        if e.category is EntryCategory.CASH_INDEPENDENT_AMOUNT_RETURNED
    ]


def test_nav_decline_termination_uses_the_institution_termination() -> None:
    """NAV-decline termination of both agreements at the open of day 2: at the valuation the
    netting sets are terminated by the institution into close-out receivables (N > 0)."""
    updates: dict[str, object] = {}
    for index in (0, 1):
        updates[f"agreements.{index}.termination.nav_decline_enabled"] = True
        updates[f"agreements.{index}.termination.nav_decline_fraction"] = 0.995
    opened = open_plain_funding(config_with(plain_config(), updates))
    record, _, _ = run_margin(opened, path=walk(opened, [0.90]))
    assert record.status is PathStatus.VALID
    terminated = opened.state.terminated_netting_sets()
    assert set(terminated) == {DEALER_A, DEALER_B}
    for dealer, amount in ((DEALER_A, 2.0), (DEALER_B, 1.0)):
        item = terminated[dealer]
        assert item.balance is TerminationBalance.CLOSE_OUT
        assert item.account.kind is AccountType.CLOSE_OUT_RECEIVABLE
        assert (item.day, item.position) == (2, EventPosition.CASH_DEADLINE)
        assert item.amount == pytest.approx(amount, abs=TOLERANCE)
        assert item.allowance == 0.0


def test_notice_readers() -> None:
    opened = open_plain_funding()
    policy = RecordingPolicy()
    run_default(
        opened, DefaultSchedule.from_days({DEALER_A: 4}), path=walk(opened, [0.93]), policy=policy
    )
    notices = policy.observations[-1].notices
    defaults = dealer_defaults(notices)
    assert set(defaults) == {DEALER_A} and defaults[DEALER_A].valuation_day == 12
    assert defaulted_dealers(notices, 3) == frozenset()
    assert defaulted_dealers(notices, 4) == {DEALER_A}
    assert closed_dealers(notices, 30) == {DEALER_A}
