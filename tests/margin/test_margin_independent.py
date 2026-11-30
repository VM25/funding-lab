"""Independent amount on the event engine: hand-calculated cases.

Plain setting: requirements 3.60 (dealer A: 15% x 20 + 2% x 30) and 2.10 (dealer B:
15% x 10 + 2% x 30); posted in T2 at 98% (3.75 and 2.25 of face at 100), so the
collateral is 3.675 and 2.205 and the excesses 0.075 and 0.105. Under the severe regime the
multiplier 1.5 is notified on day 5 and applies from day 6: requirements 5.40 and 3.15.
"""

from __future__ import annotations

import json

import pytest
from margin_testing import (
    DEALER_A,
    DEALER_B,
    TOLERANCE,
    InjectingComponent,
    RecordingPolicy,
    balance,
    conditions,
    config_with,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
    run_margin,
    statuses,
)
from simulation_testing import Inflow, repo_deficit_cash

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import (
    INDEPENDENT_AMOUNT,
    obligation_identifier,
    pledge,
    release,
)
from marginbound.institution.accounts import AccountType
from marginbound.institution.inventory import FREE, custodian
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.margin import requirement_on
from marginbound.simulation import (
    Action,
    ObligationKind,
    ObligationStatus,
    Observation,
    PathStatus,
)

DEFICIT = ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH
DELIVERY = ObligationKind.INDEPENDENT_AMOUNT_DELIVERY
SEVERE_DAY = 6


def _deficit_id(day: int, dealer: str) -> str:
    return obligation_identifier(INDEPENDENT_AMOUNT, DEFICIT, day, dealer)


def _with_cash_independent_amount(base: FundConfig, amount: float) -> FundConfig:
    data = json.loads(json.dumps(base.model_dump(mode="json")))
    data["cash_independent_amounts"] = [{"dealer_id": DEALER_A, "amount": amount}]
    data["opening_cash"] = data["opening_cash"] - amount
    return FundConfig.model_validate(data)


def test_requirements_and_opening_coverage() -> None:
    config = plain_config()
    assert requirement_on(config, DEALER_A, 1, None) == pytest.approx(3.60, abs=TOLERANCE)
    assert requirement_on(config, DEALER_B, 1, None) == pytest.approx(2.10, abs=TOLERANCE)
    severe = conditions("severe")
    assert requirement_on(config, DEALER_A, 5, severe) == pytest.approx(3.60, abs=TOLERANCE)
    assert requirement_on(config, DEALER_A, 6, severe) == pytest.approx(5.40, abs=TOLERANCE)
    assert requirement_on(config, DEALER_B, 6, severe) == pytest.approx(3.15, abs=TOLERANCE)
    opened = open_plain_funding()
    policy = RecordingPolicy()
    record, _, _ = run_margin(opened, policy=policy)
    assert record.status is PathStatus.VALID
    assert not [i for i in record.obligations if i.obligation.kind in (DEFICIT, DELIVERY)]
    terms = policy.observations[0].terms["independent_amount"]
    assert terms[f"collateral.{DEALER_A}"] == pytest.approx(3.675, abs=TOLERANCE)
    assert terms[f"excess.{DEALER_A}"] == pytest.approx(0.075, abs=TOLERANCE)
    assert terms[f"excess.{DEALER_B}"] == pytest.approx(0.105, abs=TOLERANCE)
    assert terms[f"deficit_called.{DEALER_A}"] is False


def test_multiplier_notified_ahead_creates_deficits_in_cash() -> None:
    """Severe regime: day-6 requirements 5.40 and 3.15 against 3.675 and 2.205: deficits
    1.725 and 0.945, called (>= 0.10) and paid in cash at the day-6 cash deadline in dealer
    order; free cash 10.00 - 2.67 = 7.33; the cash is held as independent amount and covers
    the requirement on day 7."""
    opened = open_plain_funding()
    policy = RecordingPolicy()
    record, _, _ = run_margin(opened, funding=conditions("severe"), policy=policy)
    assert record.status is PathStatus.VALID
    deficits = [i for i in record.obligations if i.obligation.kind is DEFICIT]
    assert [(i.obligation.day, i.obligation.counterparty) for i in deficits] == [
        (SEVERE_DAY, DEALER_A),
        (SEVERE_DAY, DEALER_B),
    ]
    assert deficits[0].obligation.amount == pytest.approx(1.725, abs=TOLERANCE)
    assert deficits[1].obligation.amount == pytest.approx(0.945, abs=TOLERANCE)
    assert all(i.status is ObligationStatus.PAID for i in deficits)
    assert record.day(SEVERE_DAY).free_cash == pytest.approx(7.33, abs=TOLERANCE)
    state = opened.state
    assert balance(state, AccountType.CASH_INDEPENDENT_AMOUNT, DEALER_A) == pytest.approx(1.725)
    assert balance(state, AccountType.CASH_INDEPENDENT_AMOUNT, DEALER_B) == pytest.approx(0.945)
    day5 = policy.observations[4].terms["independent_amount"]
    day6 = policy.observations[5].terms["independent_amount"]
    assert day5[f"multiplier.{DEALER_A}"] == 1.0 and day6[f"multiplier.{DEALER_A}"] == 1.5
    assert day6[f"deficit_called.{DEALER_A}"] is True
    day7 = policy.observations[6].terms["independent_amount"]
    assert day7[f"deficit.{DEALER_A}"] == pytest.approx(0.0, abs=TOLERANCE)


def test_deficit_met_in_two_forms() -> None:
    """Day 6, dealer A's deficit 1.725: the fund pledges 1.00 of T2 face (0.98 after the
    98% valuation). 0.98 becomes a securities obligation judged at the independent-amount
    deliveries (6e); the remaining 1.725 - 0.98 = 0.745 is due in cash at the cash
    deadline. Both are met at their own positions."""

    def rule(observation: Observation) -> list[Action]:
        if observation.day == SEVERE_DAY:
            return [pledge(custodian(DEALER_A), [("T2", 1.00)])]
        return []

    opened = open_plain_funding()
    record, _, ia = run_margin(opened, funding=conditions("severe"), policy=RecordingPolicy(rule))
    assert record.status is PathStatus.VALID
    found = {i.obligation.identifier: i for i in record.obligations}
    cash = found[_deficit_id(SEVERE_DAY, DEALER_A)]
    assert cash.original_amount == pytest.approx(1.725, abs=TOLERANCE)
    assert cash.obligation.amount == pytest.approx(0.745, abs=TOLERANCE)
    assert cash.status is ObligationStatus.PAID
    assert cash.resolved is not None and cash.resolved.position is EventPosition.CASH_DEADLINE
    delivery = found[obligation_identifier(INDEPENDENT_AMOUNT, DELIVERY, SEVERE_DAY, DEALER_A, "1")]
    assert delivery.obligation.amount == pytest.approx(0.98, abs=TOLERANCE)
    assert delivery.status is ObligationStatus.PAID
    assert delivery.resolved is not None
    assert delivery.resolved.position is EventPosition.INDEPENDENT_AMOUNT_DELIVERIES
    state = opened.state
    assert state.inventory.at("T2", custodian(DEALER_A)) == pytest.approx(4.75, abs=TOLERANCE)
    assert balance(state, AccountType.CASH_INDEPENDENT_AMOUNT, DEALER_A) == pytest.approx(0.745)
    assert ia.export_state()["elections"]


def test_release_of_excess_is_validated_jointly_and_free_next_day() -> None:
    """Dealer A's excess 0.075: a release of 0.07 of T2 (0.0686 after valuation) is
    accepted; a second one of 0.01 at the same decision would leave 0.075 - 0.0686 -
    0.0098 < 0 and is rejected; a release of 0.08 alone (0.0784 > 0.075) is rejected. The
    released 0.07 leaves the custodian at the securities deadline of day 1."""

    def rule(observation: Observation) -> list[Action]:
        if observation.day == 1:
            return [
                release(custodian(DEALER_A), [("T2", 0.07)]),
                release(custodian(DEALER_A), [("T2", 0.01)]),
                release(custodian(DEALER_B), [("T2", 0.11)]),
            ]
        return []

    opened = open_plain_funding()
    record, _, _ = run_margin(opened, policy=RecordingPolicy(rule))
    accepted = [a.accepted for a in record.actions if a.day == 1]
    assert accepted == [True, False, False]
    state = opened.state
    assert state.inventory.at("T2", custodian(DEALER_A)) == pytest.approx(3.68, abs=TOLERANCE)
    moves = [
        r
        for r in state.inventory.records
        if r.source == custodian(DEALER_A) and r.destination == FREE
    ]
    assert [(r.day, r.position) for r in moves] == [(1, EventPosition.SECURITIES_DEADLINE)]


def test_cash_release_is_paid_next_day_and_stops_counting() -> None:
    """Cash independent amount 0.50 at dealer A (excess 0.575): a release of 0.50 on day 1
    is accepted and paid at the securities window of day 2; a release of 0.60 is
    rejected."""

    def rule(observation: Observation) -> list[Action]:
        if observation.day == 1:
            return [
                release(custodian(DEALER_A), cash=0.60),
                release(custodian(DEALER_A), cash=0.50),
            ]
        return []

    config = _with_cash_independent_amount(plain_config(), 0.50)
    opened = open_plain_funding(config)
    policy = RecordingPolicy(rule)
    record, _, _ = run_margin(opened, policy=policy)
    assert [a.accepted for a in record.actions if a.day == 1] == [False, True]
    state = opened.state
    returned = [
        e
        for e in state.ledger.entries
        if e.category is EntryCategory.CASH_INDEPENDENT_AMOUNT_RETURNED
    ]
    assert [(e.day, e.position) for e in returned] == [(2, EventPosition.SECURITIES_INFLOWS)]
    assert [e.amount for e in returned] == pytest.approx([0.50], abs=TOLERANCE)
    assert record.day(1).free_cash == pytest.approx(9.50, abs=TOLERANCE)
    assert record.day(2).free_cash == pytest.approx(10.00, abs=TOLERANCE)
    assert balance(state, AccountType.CASH_INDEPENDENT_AMOUNT, DEALER_A) == 0.0


def test_interest_on_cash_independent_amount_reference() -> None:
    """Reference setting with 0.50 of cash posted to dealer A at the as-of date: interest
    at the overnight rate r, ACT/360, from the night of 2025-12-31; on day 23 the nights to
    31 January are paid, 0.50 r 32 / 360; 0.50 r 12 / 360 accrued in February remains."""
    config = _with_cash_independent_amount(reference_config(), 0.50)
    opened = open_reference_funding(config)
    rate = opened.state.market_state.overnight_rate
    record, _, _ = run_margin(opened)
    assert record.status is PathStatus.VALID
    state = opened.state
    paid = [
        e
        for e in state.ledger.entries
        if e.category is EntryCategory.COLLATERAL_INTEREST_RECEIVED
        and e.contract == "independent_amount.dealer_a"
    ]
    assert [(e.day, e.position) for e in paid] == [(23, EventPosition.CASH_DEADLINE)]
    assert paid[0].amount == pytest.approx(0.50 * rate * 32 / 360, abs=TOLERANCE)
    remaining = balance(
        state, AccountType.COLLATERAL_INTEREST_RECEIVABLE, "independent_amount.dealer_a"
    )
    assert remaining == pytest.approx(0.50 * rate * 12 / 360, abs=TOLERANCE)


def test_pledges_outside_a_deficit_and_ineligible_collateral() -> None:
    """A pledge of 0.50 T2 with no deficit called is delivered with the draws (6b); equity
    is not eligible; a pledge to a dealer without an agreement is rejected."""

    def rule(observation: Observation) -> list[Action]:
        if observation.day == 1:
            return [
                pledge(custodian(DEALER_B), [("T2", 0.50)]),
                pledge(custodian(DEALER_B), [("EQ", 0.01)]),
                pledge(custodian("dealer_c"), [("T2", 0.10)]),
            ]
        return []

    opened = open_plain_funding()
    record, _, _ = run_margin(opened, policy=RecordingPolicy(rule))
    assert [a.accepted for a in record.actions if a.day == 1] == [True, False, False]
    state = opened.state
    assert state.inventory.at("T2", custodian(DEALER_B)) == pytest.approx(2.75, abs=TOLERANCE)
    moves = [
        r for r in state.inventory.records if r.destination == custodian(DEALER_B) and r.day == 1
    ]
    assert [r.position for r in moves] == [EventPosition.DRAWS]


def test_overdue_deficits_are_counted_and_cured_within_grace() -> None:
    """Grace of one business day for both dealers. Day 6: an earlier cash obligation leaves
    0.10 of cash, so the deficits 1.725 and 0.945 are overdue, not failed. The day-7 test
    counts them as delivered and calls nothing new; 3.00 arriving at the day-7 securities
    window cures both at the cash deadline."""
    config = config_with(
        plain_config(),
        {
            "agreements.0.termination.grace_period_days": 1,
            "agreements.1.termination.grace_period_days": 1,
        },
    )
    opened = open_plain_funding(config)
    injector = InjectingComponent(
        [(SEVERE_DAY, repo_deficit_cash("drain", SEVERE_DAY, 9.90))],
        [Inflow(SEVERE_DAY + 1, EventPosition.SECURITIES_INFLOWS, 3.00, "dealer_c")],
    )
    record, _, _ = run_margin(opened, funding=conditions("severe", config), before=[injector])
    assert record.status is PathStatus.VALID
    found = {i.obligation.identifier: i for i in record.obligations}
    for dealer in (DEALER_A, DEALER_B):
        item = found[_deficit_id(SEVERE_DAY, dealer)]
        assert item.status is ObligationStatus.PAID
        assert item.overdue is not None and item.overdue.day == SEVERE_DAY
        assert item.resolved is not None and item.resolved.day == SEVERE_DAY + 1
    assert record.day(SEVERE_DAY).obligations_overdue == (
        _deficit_id(SEVERE_DAY, DEALER_A),
        _deficit_id(SEVERE_DAY, DEALER_B),
    )
    assert not [
        i
        for i in record.obligations
        if i.obligation.kind is DEFICIT and i.obligation.day > SEVERE_DAY
    ]
    assert record.day(SEVERE_DAY + 1).free_cash == pytest.approx(0.10 + 3.00 - 2.67, abs=TOLERANCE)
    assert statuses(record)["drain"] is ObligationStatus.PAID


def test_uncured_deficit_fails_at_its_original_deadline() -> None:
    config = config_with(plain_config(), {"agreements.0.termination.grace_period_days": 1})
    opened = open_plain_funding(config)
    injector = InjectingComponent([(SEVERE_DAY, repo_deficit_cash("drain", SEVERE_DAY, 9.00))])
    record, _, _ = run_margin(opened, funding=conditions("severe", config), before=[injector])
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    failure = record.failure
    assert failure is not None
    assert failure.obligation == _deficit_id(SEVERE_DAY, DEALER_A)
    assert (failure.day, failure.grace_expiry_day) == (SEVERE_DAY, SEVERE_DAY + 1)
    assert record.survival_days == SEVERE_DAY
    assert failure.unmet_amount == pytest.approx(1.725 - 1.00, abs=TOLERANCE)
    assert failure.free_cash == pytest.approx(1.00, abs=TOLERANCE)
    assert failure.expiry_unmet_amount == pytest.approx(1.725 - (1.00 - 0.945), abs=TOLERANCE)
