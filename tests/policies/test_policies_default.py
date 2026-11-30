"""Rule policies and the common validator on the days after a dealer default.

Plain setting. The dealer-default notice, given at the default-and-termination position of
the default day, closes the agreement from that day's decision: the policies stop
projecting variation margin from the dealer, request no release from its custodian and
count the close-out amount the fund pays tomorrow among tomorrow's known obligations; the
validator refuses any pledge to or release from the dealer's custodian.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "margin"))

import pytest
from margin_default_testing import Drain, account, delivered, run_default, value_a
from margin_testing import DEALER_A, DEALER_B, TOLERANCE, RecordingPolicy, open_plain_funding, walk

from marginbound.counterparty.types import (
    DEALER_DEFAULT_NOTICE,
    CloseOutTiming,
    DefaultSchedule,
    dealer_default_notice,
)
from marginbound.funding.actions import pledge, release
from marginbound.institution.accounts import AccountType
from marginbound.institution.inventory import custodian
from marginbound.institution.positions import EventPosition
from marginbound.policies.rules import DecisionDraft, WaterfallPolicy, margin_receipts
from marginbound.policies.validator import ActionValidator
from marginbound.simulation import ObligationKind, Observation, PathStatus
from marginbound.simulation.policy import Notice

TAU = 4
T_X = 12


def _with_default(observation: Observation, dealer: str, day: int) -> Observation:
    dates = CloseOutTiming().dates(day)
    notice = Notice(
        day,
        EventPosition.DEFAULT_AND_TERMINATION,
        "dealer_default",
        DEALER_DEFAULT_NOTICE,
        dealer_default_notice(dealer, dates),
    )
    return dataclasses.replace(observation, notices=(*observation.notices, notice))


def test_no_variation_margin_is_projected_from_a_dealer_in_default() -> None:
    """Index 0.95 at close 1: on day 2 the dealers owe the fund 1.00 and 0.50. With dealer
    A notified in default the projection keeps only B's 0.50."""
    opened = open_plain_funding()
    policy = RecordingPolicy()
    run_default(opened, DefaultSchedule.none(), path=walk(opened, [0.95]), policy=policy)
    observation = policy.observations[1]
    assert observation.day == 2
    validator = ActionValidator(opened.state.configuration)
    assert margin_receipts(validator.view(observation)) == pytest.approx(1.50, abs=TOLERANCE)
    closed = _with_default(observation, DEALER_A, 2)
    view = validator.view(closed)
    assert view.closed_dealers == {DEALER_A} and view.open_dealers == (DEALER_B,)
    assert margin_receipts(view) == pytest.approx(0.50, abs=TOLERANCE)


def test_the_validator_refuses_independent_amount_actions_with_a_dealer_in_default() -> None:
    opened = open_plain_funding()
    policy = RecordingPolicy()
    run = run_default(
        opened, DefaultSchedule.from_days({DEALER_A: TAU}), path=walk(opened, [0.93]), policy=policy
    )
    assert run.record.status is PathStatus.VALID
    observation = {o.day: o for o in policy.observations}[TAU + 1]
    validator = ActionValidator(opened.state.configuration)
    result = validator.validate(
        observation,
        [
            pledge(custodian(DEALER_A), [("T2", 0.10)]),
            release(custodian(DEALER_A), [("T2", 0.01)]),
            pledge(custodian(DEALER_B), [("T2", 0.10)]),
        ],
    )
    reasons = [(e.validation.accepted, e.validation.reason) for e in result.entries]
    assert reasons[0] == (False, f"{DEALER_A} is in default")
    assert reasons[1] == (False, f"{DEALER_A} is in default")
    assert reasons[2][0] is True


def test_tomorrows_close_out_payment_is_a_known_obligation() -> None:
    """Fund payable case: Q = 0.90 posted, RC = -1.50 from close 3. On the decision of
    t_x = 12 the claim re-marked at close 11 is -0.60, so 0.60 is due tomorrow; on day 11
    nothing is due the next day; on day 13 the payment is among today's obligations."""
    opened = open_plain_funding()
    policy = RecordingPolicy()
    run = run_default(
        opened,
        DefaultSchedule.from_days({DEALER_A: TAU}),
        path=walk(opened, [1.045, 1.045, 1.075]),
        policy=policy,
    )
    assert run.record.status is PathStatus.VALID
    config = opened.state.configuration
    waterfall = WaterfallPolicy(config)
    by_day = {o.day: o for o in policy.observations}
    expected = -(value_a(1.075) + delivered(-value_a(1.045)))
    assert expected == pytest.approx(0.60, abs=TOLERANCE)
    claim = by_day[T_X].balances
    assert -claim[next(a for a in claim if a.kind is AccountType.CLAIM_ON_ESTATE)] == (
        pytest.approx(expected, abs=TOLERANCE)
    )
    forecast = waterfall.forecast(DecisionDraft(waterfall.validator, by_day[T_X]))
    assert forecast.close_out_payments == pytest.approx(expected, abs=TOLERANCE)
    earlier = waterfall.forecast(DecisionDraft(waterfall.validator, by_day[T_X - 1]))
    assert earlier.close_out_payments == 0.0
    view = waterfall.validator.view(by_day[T_X + 1])
    due = [o for o in view.obligations_today if o.kind is ObligationKind.CLOSE_OUT]
    assert [o.counterparty for o in due] == [DEALER_A]
    assert due[0].amount == pytest.approx(expected, abs=TOLERANCE)
    assert view.cash_due_today >= expected - TOLERANCE


def test_the_waterfall_raises_cash_for_tomorrows_close_out_payment() -> None:
    """With free cash drained to 0.20 on day 12, the waterfall sells free T2 on day 12 so
    that the 0.60 close-out payment of day 13 is met from the sale settling that morning."""
    opened = open_plain_funding()
    factors = [1.045, 1.045, 1.075]
    probe = run_default(
        open_plain_funding(), DefaultSchedule.from_days({DEALER_A: TAU}), path=walk(opened, factors)
    )
    cash = probe.record.day(T_X - 1).free_cash
    config = opened.state.configuration
    run = run_default(
        opened,
        DefaultSchedule.from_days({DEALER_A: TAU}),
        path=walk(opened, factors),
        policy=WaterfallPolicy(config),
        extra=[Drain(T_X, cash - 0.20, kind=ObligationKind.COMMITMENT_FEE)],
    )
    assert run.record.status is PathStatus.VALID, run.record.error
    sales = [a for a in run.record.actions if a.day == T_X and a.kind == "sell" and a.accepted]
    assert sales and sales[0].action["line"] == "T2"
    assert run.record.day(T_X + 1).obligations_paid
    (result,) = run.component.close_out_records()
    assert result.payable_paid
    assert account(run.state, AccountType.CLOSE_OUT_PAYABLE, DEALER_A) == pytest.approx(
        0.0, abs=TOLERANCE
    )


def test_no_release_is_requested_from_the_custodian_of_a_dealer_in_default() -> None:
    opened = open_plain_funding()
    config = opened.state.configuration
    run = run_default(
        opened,
        DefaultSchedule.from_days({DEALER_A: TAU}),
        path=walk(opened, [0.93]),
        policy=WaterfallPolicy(config),
    )
    assert run.record.status is PathStatus.VALID
    later = [a for a in run.record.actions if a.day >= TAU]
    assert not [a for a in later if not a.accepted]
    assert not [a for a in later if a.action.get("location") == custodian(DEALER_A).label()]
