"""Tests of the forecasting rules common to every policy that looks ahead.

The rule policies and the rolling-horizon program take each forecast from one definition:
the first projected day equals the validator's dues for the next business day exactly, and
later days carry the same rules forward. Hand cases in the reference setting: overnight
interest of 16 at the overnight rate plus 0.10% over the calendar gap; term interest of 12
at plus 0.15% accrued to its maturity.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

import pytest
from integration_testing import (
    conditions,
    integrated,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
)

from marginbound.counterparty.types import DealerDefault, DefaultSchedule
from marginbound.institution.accounts import Account, AccountType
from marginbound.policies import rules
from marginbound.policies.forecast import (
    UncommittedForecast,
    availability_forecast,
    calendar_days_between,
    close_out_payments_on,
    decision_position,
    interest_between,
    lender_dues_on,
    project_lender,
    rolled_principal,
    rollover_forecast,
    scheduled_payments,
    standby_principal_due_next,
)
from marginbound.policies.rules import DecisionDraft, WaterfallPolicy, close_out_payments_next
from marginbound.policies.validator import ActionValidator, DecisionView
from marginbound.simulation import run_with_defaults
from marginbound.simulation.obligations import ObligationKind

TOLERANCE = 1e-12
REGIMES = ("normal", "tightened", "severe", "complete_withdrawal")


def _views(setting: str, regime: str) -> list[DecisionView]:
    if setting == "plain":
        config, opened = plain_config(), open_plain_funding()
    else:
        config, opened = reference_config(), open_reference_funding()
    run = integrated(opened, conditions(regime, config), "waterfall")
    validator = ActionValidator(config)
    return [validator.view(obs) for _, obs in sorted(run.recorder.observations.items())]


def test_uncommitted_forecast_is_shared() -> None:
    assert rules.UncommittedForecast is UncommittedForecast
    for view in _views("plain", "tightened")[3:6]:
        for forecast in UncommittedForecast:
            policy = WaterfallPolicy(view.config, uncommitted_forecast=forecast)
            assert policy.rollover_forecast(view) == rollover_forecast(view, forecast)
            assert policy.availability_forecast(view) == availability_forecast(view, forecast)
    view = _views("plain", "tightened")[4]
    assert view.day == 5
    assert rollover_forecast(view, UncommittedForecast.AS_TODAY) == 0.5
    assert availability_forecast(view, UncommittedForecast.AS_TODAY) == 0.0
    assert rollover_forecast(view, UncommittedForecast.NO_ROLLOVER) == 0.0


@pytest.mark.parametrize("regime", REGIMES)
def test_first_projected_day_is_the_validators_next_day(regime: str) -> None:
    for view in _views("reference", regime):
        if view.day >= view.config.time.horizon_days:
            continue
        due = standby_principal_due_next(view)
        expected = view.lender_dues_next(standby_principal_due=due)
        direct = lender_dues_on(
            view, decision_position(view), view.day + 1, standby_principal_due=due
        )
        assert direct == expected
        days = project_lender(view, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
        assert days[0].dues == expected
        assert [d.day for d in days] == [view.day + 1, view.day + 2]


def test_overnight_interest_hand_case() -> None:
    view = _views("reference", "normal")[1]
    assert view.day == 2
    rate = view.observation.prior_close.overnight_rate + 0.001
    days = project_lender(view, (1.0,) * 5, (1.0,) * 5)
    for item in days:
        gap = calendar_days_between(view, item.day - 1, item.day)
        assert item.overnight_due == pytest.approx(16.0 * rate * gap / 360.0, abs=TOLERANCE)
        assert item.overnight_not_rolled == 0.0
    assert [calendar_days_between(view, d - 1, d) for d in (3, 4, 5, 6)] == [1, 1, 1, 1]


def test_term_interest_at_maturity_hand_case() -> None:
    view = _views("reference", "normal")[7]
    assert view.day == 8
    first = decision_position(view)
    accrued = first.accrued_of("term_1")
    rate = view.observation.prior_close.overnight_rate + view.config.repo.tranches[1].spread
    days = project_lender(view, (1.0,) * 5, (1.0,) * 5)
    expected = accrued + 12.0 * rate * 1 / 360.0 + 12.0 * rate * 1 / 360.0
    assert days[1].day == 10
    assert days[1].dues.by_kind[ObligationKind.TERM_REPO] == pytest.approx(expected, abs=TOLERANCE)
    assert days[1].position.accrued_of("term_1") == 0.0
    assert days[1].position.principal_of("term_1") == pytest.approx(12.0, abs=TOLERANCE)
    assert days[0].dues.by_kind[ObligationKind.TERM_REPO] == 0.0


def test_non_renewal_repays_principal_plain() -> None:
    view = _views("plain", "severe")[7]
    assert view.day == 8
    days = project_lender(view, (1.0,) * 5, (1.0,) * 5)
    assert days[1].dues.by_kind[ObligationKind.TERM_REPO] == pytest.approx(12.0, abs=TOLERANCE)
    assert days[1].position.principal_of("term_1") == 0.0
    assert days[1].secured_change == pytest.approx(-12.0, abs=TOLERANCE)
    assert days[2].position.tranche_principal == pytest.approx(16.0, abs=TOLERANCE)


def test_rollover_fraction_carries_overnight_principal() -> None:
    view = _views("plain", "tightened")[4]
    days = project_lender(view, (0.5,) * 5, (0.0,) * 5)
    assert [item.overnight_not_rolled for item in days] == pytest.approx([4.0, 2.0, 1.0, 0.5])
    assert [item.secured_change for item in days] == pytest.approx([-4.0, -2.0, -1.0, -0.5])
    assert days[-1].position.principal_of("overnight") == pytest.approx(0.5)


def test_rolled_principal_respects_notified_obligations() -> None:
    known = {ObligationKind.OVERNIGHT_REPO}
    assert rolled_principal(16.0, 4.0, 0.25, 0.5, set()) == (12.0, 2.0)
    assert rolled_principal(16.0, 4.0, 0.25, 0.5, known) == (0.0, 2.0)
    assert rolled_principal(None, -1.0, 0.25, 0.5, set()) == (0.0, 0.0)


def test_scheduled_payments_are_the_rule_policies() -> None:
    for regime in ("normal", "severe"):
        for view in _views("reference", regime):
            if view.day >= view.config.time.horizon_days:
                continue
            known = {o.kind for o in view.obligations_next}
            policy = WaterfallPolicy(view.config)
            assert scheduled_payments(view, view.day + 1, known).total == policy._scheduled_next(
                view, known
            )


def test_commitment_fee_hand_case() -> None:
    views = {view.day: view for view in _views("reference", "normal")}
    view = views[18]
    rate = view.config.standby.commitment_fee_rate
    accrued = view.pro_forma_balance(
        Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "standby_commitment_fee")
    )
    status = view.standby_status()
    assert status is not None and status.in_force
    fee = scheduled_payments(view, 21, set())
    assert calendar_days_between(view, 18, 21) == 5
    assert fee.commitment_fee == pytest.approx(
        accrued + status.available * rate * 5 / 360.0, abs=TOLERANCE
    )
    assert fee.fee_rate == rate
    assert scheduled_payments(view, 20, set()).commitment_fee is None


def test_interest_between_is_act_360() -> None:
    view = _views("reference", "normal")[0]
    rate = view.observation.prior_close.overnight_rate
    assert interest_between(view, 10.0, 0.01, 3) == pytest.approx(
        10.0 * (rate + 0.01) * 3 / 360.0, abs=TOLERANCE
    )
    assert interest_between(view, 0.0, 0.01, 3) == 0.0
    assert interest_between(view, -1.0, 0.01, 3) == 0.0


def test_close_out_payments_are_the_rule_policies() -> None:
    config = plain_config()
    opened = open_plain_funding()
    from integration_testing import Recorder, flat

    recorder = Recorder()
    schedule = DefaultSchedule((DealerDefault("dealer_a", 2),))
    run_with_defaults(opened, flat(opened), conditions("normal", config), recorder, schedule)
    validator = ActionValidator(config)
    seen_payment = False
    for day, observation in sorted(recorder.observations.items()):
        if day >= config.time.horizon_days:
            continue
        view = validator.view(observation)
        total = 0.0
        for _, amount in close_out_payments_on(view, day + 1):
            total += amount
        assert total == close_out_payments_next(view)
        seen_payment = seen_payment or bool(close_out_payments_on(view, day + 1))
    assert seen_payment


def test_rule_forecast_unchanged_by_draft_reservations() -> None:
    for view in _views("plain", "severe")[3:6]:
        policy = WaterfallPolicy(view.config)
        draft = DecisionDraft(policy.validator, view.observation)
        first = policy.forecast(draft)
        again = policy.forecast(DecisionDraft(policy.validator, view.observation))
        assert first == again
