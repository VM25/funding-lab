"""The buffer and borrowed-buffer policies: the target, its restoration and how it is
funded.

Hand cases, plain setting, 12.00 due tomorrow and 10.00 of free cash (opening level 10.00):

* waterfall: sells 2.00 of T2;
* buffer: target ``12 + 10 = 22``, sells 12.00 of T2; with sales refused, borrows 12.00
  against ``12 / 0.95`` of T2;
* borrowed buffer: the restoration ``22 - 10 - 2 = 10`` is borrowed against ``10 / 0.95``
  of T2, the remaining 2.00 sold; at an availability of 0.5 only ``0.5 x 20 = 10`` may be
  borrowed and ``0.5 x 10 = 5`` of it is expected back tomorrow, so ``12 - 10 + 5 = 7``
  is sold;
* severe regime, day 5 (no uncommitted availability): the buffer and borrowed buffer both
  sell ``12 + 10 - 10 = 12`` of T2.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
from policies_testing import (
    DEALER_A,
    cash_obligation,
    observe,
    plain_config,
)

from marginbound.funding.actions import FUNDING_CONDITIONS, SELL, Borrow, Sell
from marginbound.funding.regimes import UNCOMMITTED_AVAILABILITY
from marginbound.policies import (
    ActionValidator,
    BorrowedBufferPolicy,
    BufferPolicy,
    DecisionDraft,
    RuleResult,
    WaterfallPolicy,
    buffer_target,
)
from marginbound.policies.validator import DecisionView
from marginbound.simulation import Action, ObligationKind, Observation

TOL = 1e-9


def _due_tomorrow() -> Observation:
    obligation = cash_obligation(
        "close_out.d4", 4, ObligationKind.CLOSE_OUT, 12.0, counterparty=DEALER_A
    )
    return observe(3, obligations=[(3, obligation)])


def _kinds(actions: tuple[Action, ...]) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    for action in actions:
        if isinstance(action, Borrow):
            found.append(("borrow", round(action.amount, 9)))
        elif isinstance(action, Sell):
            found.append((f"sell {action.line}", round(action.quantity, 9)))
    return found


def test_the_buffer_target_is_tomorrows_obligations_plus_opening_cash() -> None:
    observation = _due_tomorrow()
    policy = BufferPolicy(plain_config())
    forecast = policy.forecast(DecisionDraft(policy.validator, observation))
    assert math.isclose(buffer_target(forecast, plain_config()), 22.0, abs_tol=TOL)
    assert _kinds(WaterfallPolicy(plain_config()).decide(observation)) == [("sell T2", 2.0)]
    assert _kinds(policy.decide(observation)) == [("sell T2", 12.0)]


class RefuseSales:
    def check(self, action: Action, view: DecisionView) -> RuleResult:
        return RuleResult.reject("no sale is possible today")


def test_the_buffer_borrows_only_what_sales_cannot_cover() -> None:
    validator = ActionValidator(plain_config()).with_rules({SELL: RefuseSales()})
    actions = BufferPolicy(plain_config(), validator).decide(_due_tomorrow())
    borrowed = [a for a in actions if isinstance(a, Borrow)]
    assert len(borrowed) == 1
    assert math.isclose(borrowed[0].amount, 12.0, abs_tol=TOL)
    assert math.isclose(borrowed[0].collateral[0].quantity, 12.0 / 0.95, abs_tol=TOL)


def test_the_borrowed_buffer_borrows_the_restoration_first() -> None:
    actions = BorrowedBufferPolicy(plain_config()).decide(_due_tomorrow())
    assert _kinds(actions) == [("borrow", 10.0), ("sell T2", 2.0)]
    loan = next(a for a in actions if isinstance(a, Borrow))
    assert math.isclose(loan.collateral[0].quantity, 10.0 / 0.95, abs_tol=TOL)


def test_borrowing_not_expected_to_roll_is_raised_by_selling() -> None:
    observation = _due_tomorrow()
    notices = tuple(
        dataclasses.replace(n, value=0.5)
        if n.source == FUNDING_CONDITIONS
        and n.subject == UNCOMMITTED_AVAILABILITY
        and n.day == observation.day
        else n
        for n in observation.notices
    )
    half = dataclasses.replace(observation, notices=notices)
    actions = BorrowedBufferPolicy(plain_config()).decide(half)
    assert _kinds(actions) == [("borrow", 10.0), ("sell T2", 7.0)]


@pytest.mark.parametrize("policy", [BufferPolicy, BorrowedBufferPolicy])
def test_without_availability_both_buffers_sell_the_restoration(
    policy: type[WaterfallPolicy],
) -> None:
    actions = policy(plain_config()).decide(observe(5, regime="severe"))
    assert _kinds(actions) == [("sell T2", 12.0)]


def test_a_buffer_at_its_target_does_nothing() -> None:
    observation = observe(2)
    for policy in (BufferPolicy, BorrowedBufferPolicy):
        actions = policy(plain_config()).decide(observation)
        assert _kinds(actions) == []


def test_the_days_borrowings_are_proposed_as_one() -> None:
    # 16.00 of overnight principal due today and 12.00 due tomorrow: 6.00 is borrowed for
    # today and the restoration of 10.00 on top, as one borrowing of 16.00
    overnight = cash_obligation("overnight.d3", 3, ObligationKind.OVERNIGHT_REPO, 16.0)
    close_out = cash_obligation(
        "close_out.d4", 4, ObligationKind.CLOSE_OUT, 12.0, counterparty=DEALER_A
    )
    observation = observe(3, obligations=[(3, overnight), (3, close_out)])
    actions = BorrowedBufferPolicy(plain_config()).decide(observation)
    loans = [a for a in actions if isinstance(a, Borrow)]
    assert len(loans) == 1
    assert math.isclose(loans[0].amount, 16.0, abs_tol=TOL)
    assert math.isclose(loans[0].collateral[0].quantity, 16.0 / 0.95, abs_tol=TOL)
    sold = {a.line: a.quantity for a in actions if isinstance(a, Sell)}
    assert math.isclose(sold["T2"], 24.0 - 16.0 / 0.95, abs_tol=TOL)
    assert math.isclose(sold["T5"], 12.0 - (24.0 - 16.0 / 0.95), abs_tol=TOL)
    assert len(ActionValidator(plain_config()).validate(observation, actions).accepted) == len(
        actions
    )
