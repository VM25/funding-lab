"""Dealer default on the event engine: boundaries, the independent amount on default, its
custody sensitivity, restricted received margin, the surviving dealer, unpaid amounts in
the reference setting, a liquidity failure during the close-out, invalid inputs and
determinism. Plain setting unless stated; every figure is a formula in its inputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "margin"))

import math

import pytest
from counterparty_testing import (
    DEALER_A,
    DEALER_B,
    conditions,
    config_with,
    open_reference_funding,
    opened,
    plain_config,
)
from margin_default_testing import Drain, account, delivered, run_default, value_a, value_b
from margin_testing import walk
from simulation_testing import RecordingPolicy

from marginbound.counterparty.default import DEALER_DEFAULT, DealerDefaultComponent
from marginbound.counterparty.types import DefaultSchedule
from marginbound.funding.actions import (
    independent_amount_contract,
    obligation_identifier,
    release,
    variation_margin_contract,
)
from marginbound.institution.accounts import AccountType
from marginbound.institution.inventory import FREE, custodian
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.institution.state import InstitutionState
from marginbound.instruments.context import ValuationContext
from marginbound.margin.termination import terminations
from marginbound.simulation import (
    Action,
    HoldPolicy,
    ObligationKind,
    ObligationStatus,
    Observation,
    PathStatus,
    standard_policy,
)

TOL = 1e-9
RHO = 0.40


def _close_out(day: int, dealer: str = DEALER_A) -> str:
    return obligation_identifier(DEALER_DEFAULT, ObligationKind.CLOSE_OUT, day, dealer)


def test_default_on_day_1_has_no_collateral() -> None:
    """tau = 1: t_c = 0 and no margin has settled, so R = Q = 0 and the claim at the open is
    V(0) = 0; t_x = 10 at index 0.90: N = 2.00, loss 1.20, recovery 0.80; the independent
    amount is released on max(6, 11) = 11 and free from 12. No call is ever made with A."""
    op = opened("plain")
    run = run_default(op, DefaultSchedule.from_days({DEALER_A: 1}), path=walk(op, [0.90]))
    assert run.record.status is PathStatus.VALID
    (result,) = run.component.close_out_records()
    dates = result.dates
    assert (dates.collateral_day, dates.valuation_day, dates.payment_day) == (0, 10, 11)
    assert (dates.ia_release_day, dates.ia_free_day) == (11, 12)
    assert (result.value_at_default, result.received, result.posted) == (0.0, 0.0, 0.0)
    n = value_a(0.90)
    assert result.settlement_amount == pytest.approx(n, abs=TOL)
    assert result.loss_replacement_cost == pytest.approx((1 - RHO) * n, abs=TOL)
    assert result.recovery_claim == pytest.approx(RHO * n, abs=TOL)
    assert result.ia_free_day == 12
    assert not [
        i
        for i in run.record.obligations
        if i.obligation.kind is ObligationKind.VARIATION_MARGIN
        and i.obligation.counterparty == DEALER_A
    ]
    assert account(run.state, AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A) == 0.0


def test_default_on_day_30_is_outstanding_at_the_horizon() -> None:
    """tau = 30: t_x = 38 lies beyond the horizon. At day 30 the claim is carried at its
    mark net of the allowance; nothing is fixed or paid and the independent amount is still
    at the custodian (trapped one business day)."""
    op = opened("plain")
    factors = [0.95] * 28 + [0.90, 0.85]
    run = run_default(op, DefaultSchedule.from_days({DEALER_A: 30}), path=walk(op, factors))
    assert run.record.status is PathStatus.VALID
    (result,) = run.component.close_out_records()
    assert result.dates.valuation_day == 38
    assert not result.fixed and result.settlement_amount is None
    received = delivered(value_a(0.95))
    claim = value_a(0.85) - received
    assert claim == pytest.approx(3.00 - 1.00, abs=TOL)
    assert result.claim_outstanding == pytest.approx(RHO * max(claim, 0.0), abs=TOL)
    assert result.credit_loss == pytest.approx((1 - RHO) * claim, abs=TOL)
    assert (result.ia_free_day, result.ia_trapped_days) == (None, 1)
    assert not result.settled_in_horizon
    assert run.state.inventory.at("T2", custodian(DEALER_A)) == pytest.approx(3.75, abs=TOL)


@pytest.mark.parametrize(("tau", "inside"), [(21, True), (22, False)])
def test_close_out_settles_inside_the_horizon_only_up_to_31_minus_m(tau: int, inside: bool) -> None:
    """At M = 10 the payment of a default on day 21 falls on day 30; on day 22 the amount is
    fixed at the close of day 30 and the payment, on day 31, is outside the horizon."""
    op = opened("plain")
    factors = [0.87] * (tau - 1) + [0.90]
    run = run_default(op, DefaultSchedule.from_days({DEALER_A: tau}), path=walk(op, factors))
    assert run.record.status is PathStatus.VALID
    (result,) = run.component.close_out_records()
    assert result.fixed
    n = value_a(0.90) - delivered(value_a(0.87))
    assert result.fund_payable == pytest.approx(-n, abs=TOL)
    assert result.settled_in_horizon is inside
    assert result.payable_paid is inside
    payable = account(run.state, AccountType.CLOSE_OUT_PAYABLE, DEALER_A)
    assert payable == pytest.approx(0.0 if inside else -n, abs=TOL)


def test_one_day_close_out_period_is_fixed_at_the_open() -> None:
    """M = 1, tau = 4: t_x = max(2 + 1, 3) = 3 = tau - 1, so N is fixed at the open of day 4
    on V(3) and paid at that day's cash deadline; the claim is never re-marked."""
    op = opened("plain")
    factors = [0.87, 0.87, 0.90, 0.80]
    factory = DealerDefaultComponent.factory(margin_period=1)
    run = run_default(
        op, DefaultSchedule.from_days({DEALER_A: 4}), path=walk(op, factors), factory=factory
    )
    assert run.record.status is PathStatus.VALID
    (result,) = run.component.close_out_records()
    dates = result.dates
    assert (dates.valuation_day, dates.payment_day) == (3, 4)
    assert dates.fixed_at_open and not dates.shift_applies
    assert (dates.ia_release_day, dates.ia_free_day) == (9, 10)
    n = value_a(0.90) - delivered(value_a(0.87))
    assert result.settlement_amount == pytest.approx(n, abs=TOL)
    entries = run.state.ledger.entries
    recognised = [e for e in entries if e.category is EntryCategory.RECOGNITION]
    assert [(e.day, e.position) for e in recognised] == [(4, EventPosition.DEFAULT_AND_TERMINATION)]
    item = {i.obligation.identifier: i for i in run.record.obligations}[_close_out(4)]
    assert item.status is ObligationStatus.PAID
    assert item.obligation.amount == pytest.approx(-n, abs=TOL)
    assert not [e for e in entries if e.memo == "estate claim re-marked"]


def test_one_day_close_out_period_on_day_1() -> None:
    """M = 1, tau = 1: t_x = max(0 + 1, 0) = 1, fixed at the close of day 1, paid on day 2."""
    op = opened("plain")
    factory = DealerDefaultComponent.factory(margin_period=1)
    run = run_default(
        op, DefaultSchedule.from_days({DEALER_A: 1}), path=walk(op, [1.03]), factory=factory
    )
    assert run.record.status is PathStatus.VALID
    (result,) = run.component.close_out_records()
    assert (result.dates.valuation_day, result.dates.payment_day) == (1, 2)
    assert result.settlement_amount == pytest.approx(value_a(1.03), abs=TOL)
    assert _close_out(2) in run.record.day(2).obligations_paid


@pytest.mark.parametrize("rho", [0.0, 1.0])
def test_recovery_of_zero_and_one(rho: float) -> None:
    """Second case, N = 0.60: recovery 0 loses all of it, recovery 1 none; the allowance is
    (1 - rho) max(claim, 0) at every close."""
    op = opened("plain")
    factory = DealerDefaultComponent.factory(recovery_rate=rho)
    run = run_default(
        op,
        DefaultSchedule.from_days({DEALER_A: 4}),
        path=walk(op, [0.93, 0.93, 0.90, 0.80, 0.90]),
        factory=factory,
    )
    assert run.record.status is PathStatus.VALID
    (result,) = run.component.close_out_records()
    n = value_a(0.90) - delivered(value_a(0.93))
    assert result.credit_loss == pytest.approx((1 - rho) * n, abs=TOL)
    assert result.recovery_claim == pytest.approx(rho * n, abs=TOL)
    allowance = account(run.state, AccountType.LOSS_ALLOWANCE, DEALER_A)
    assert allowance == pytest.approx((1 - rho) * n, abs=TOL)


def test_settlement_amount_of_exactly_zero() -> None:
    """Index 0.75 throughout: V = 5.00, R = 5.00, N = 0 exactly: no payable, no obligation,
    no loss; the independent amount is released on day 13."""
    op = opened("plain")
    run = run_default(op, DefaultSchedule.from_days({DEALER_A: 4}), path=walk(op, [0.75]))
    assert run.record.status is PathStatus.VALID
    (result,) = run.component.close_out_records()
    assert value_a(0.75) == 5.0 and result.received == 5.0
    assert result.settlement_amount == 0.0
    assert (result.fund_payable, result.credit_loss, result.recovery_claim) == (0.0, 0.0, 0.0)
    assert not [i for i in run.record.obligations if i.obligation.kind is ObligationKind.CLOSE_OUT]
    assert not [e for e in run.state.ledger.entries if e.category is EntryCategory.RECOGNITION]
    assert account(run.state, AccountType.CLAIM_ON_ESTATE, DEALER_A) == 0.0
    assert result.ia_free_day == 14 and result.settled_in_horizon


@pytest.mark.parametrize(("tau_a", "tau_b"), [(4, 4), (4, 5)])
def test_both_dealers_default(tau_a: int, tau_b: int) -> None:
    """Both netting sets close out separately: on the same day, and on consecutive days, in
    which case B's day-4 call on close 3 still settles before B defaults on day 5."""
    op = opened("plain")
    factors = [0.93, 0.93, 0.90, 0.88, 0.90]
    run = run_default(
        op, DefaultSchedule.from_days({DEALER_A: tau_a, DEALER_B: tau_b}), path=walk(op, factors)
    )
    assert run.record.status is PathStatus.VALID
    a, b = run.component.close_out_records()
    assert (a.dealer, b.dealer) == (DEALER_A, DEALER_B)
    assert a.settlement_amount == pytest.approx(value_a(0.90) - delivered(value_a(0.93)), abs=TOL)
    received_b = delivered(value_b(0.93))
    if tau_b == 5:
        received_b += delivered(value_b(0.90) - received_b)
    assert b.received == pytest.approx(received_b, abs=TOL)
    assert b.dates.valuation_day == tau_b - 2 + 10
    n_b = value_b(0.90) - received_b
    assert b.settlement_amount == pytest.approx(n_b, abs=TOL)
    assert run.state.netting_set_values() == {}
    for dealer in (DEALER_A, DEALER_B):
        assert run.state.inventory.at("T2", custodian(dealer)) == 0.0


def test_independent_amount_on_default_is_trapped_then_free() -> None:
    """Segregated T2 at custodian A stays there from day 4 to the release on day 13, is not
    free, and no release request is accepted; it is free from day 14. It never offsets the
    estate's debt: the claim is N = 0.60, not N less the independent amount."""
    op = opened("plain")

    def rule(observation: Observation) -> list[Action]:
        if observation.day == 6:
            return [release(custodian(DEALER_A), [("T2", 0.5)])]
        return []

    policy = RecordingPolicy(rule)
    run = run_default(
        op,
        DefaultSchedule.from_days({DEALER_A: 4}),
        path=walk(op, [0.93, 0.93, 0.90]),
        policy=policy,
    )
    assert run.record.status is PathStatus.VALID
    assert [(a.day, a.accepted, a.reason) for a in run.record.actions] == [
        (6, False, f"{DEALER_A} is in default")
    ]
    by_day = {o.day: o for o in policy.observations}
    for day in range(4, 14):
        assert by_day[day].quantity("T2", custodian(DEALER_A)) == pytest.approx(3.75, abs=TOL)
    assert by_day[14].quantity("T2", custodian(DEALER_A)) == 0.0
    assert by_day[14].quantity("T2", FREE) - by_day[13].quantity("T2", FREE) == pytest.approx(
        3.75, abs=TOL
    )
    assert account(run.state, AccountType.CLAIM_ON_ESTATE, DEALER_A) == pytest.approx(
        value_a(0.90) - delivered(value_a(0.93)), abs=TOL
    )


def test_unpaid_close_out_amount_is_a_failure_and_the_collateral_stays() -> None:
    """Return of excess margin, N = -0.60 due on day 13. An earlier cash obligation of the
    day leaves 0.30 of free cash: the close-out payment is the liquidity failure with 0.30
    unmet, and the independent amount stays at the custodian."""
    op = opened("plain")
    factors = [0.87, 0.87, 0.90]
    probe = run_default(
        opened("plain"), DefaultSchedule.from_days({DEALER_A: 4}), path=walk(op, factors)
    )
    cash = probe.record.day(12).free_cash
    drain = Drain(13, cash - 0.30)
    run = run_default(
        op, DefaultSchedule.from_days({DEALER_A: 4}), path=walk(op, factors), extra=[drain]
    )
    assert run.record.status is PathStatus.LIQUIDITY_FAILURE
    failure = run.record.failure
    assert failure is not None
    assert (failure.day, failure.kind, failure.counterparty) == (
        13,
        ObligationKind.CLOSE_OUT,
        DEALER_A,
    )
    assert failure.unmet_amount == pytest.approx(0.30, abs=TOL)
    assert run.state.inventory.at("T2", custodian(DEALER_A)) == pytest.approx(3.75, abs=TOL)
    (result,) = run.component.close_out_records()
    assert not result.payable_paid and not result.settled_in_horizon
    assert result.ia_free_day is None and result.ia_trapped_days == 31 - 4


def test_failure_during_the_close_out_marks_but_does_not_settle() -> None:
    """Second case with a failure on day 6: the claim is still re-marked at every later
    close and fixed at t_x = 12, without settlement; the independent amount stays."""
    op = opened("plain")
    factors = [0.93, 0.93, 0.90, 0.90, 0.90, 0.90, 0.85, 0.85, 0.85, 0.85, 0.85, 0.88]
    drain = Drain(6, 100.0)
    run = run_default(
        op, DefaultSchedule.from_days({DEALER_A: 4}), path=walk(op, factors), extra=[drain]
    )
    assert run.record.status is PathStatus.LIQUIDITY_FAILURE
    (result,) = run.component.close_out_records()
    n = value_a(0.88) - delivered(value_a(0.93))
    assert result.fixed
    assert result.settlement_amount == pytest.approx(n, abs=TOL)
    assert result.credit_loss == pytest.approx((1 - RHO) * n, abs=TOL)
    assert not result.settled_in_horizon
    assert run.component.failure_day == 6
    remarks = [e.day for e in run.state.ledger.entries if e.memo == "estate claim re-marked"]
    assert 7 in remarks and 12 in remarks
    assert run.state.inventory.at("T2", custodian(DEALER_A)) == pytest.approx(3.75, abs=TOL)


def test_independent_amount_held_by_the_dealer_joins_the_claim() -> None:
    """Custody sensitivity: at tau = 4 the 3.75 of T2 at custodian A, worth I = 3.75 u at
    the close of day 3, are derecognised into the claim. Fund payable case (RC = -1.50,
    Q = 0.90): N = -0.60 and N' = I - 0.60 > 0, all of it the independent-amount part;
    credit loss (1 - rho) N'. Nothing is released."""
    config = config_with(
        plain_config(), {"agreements.0.independent_amount.custody": "held_by_dealer"}
    )
    op = opened("plain", config)
    path = walk(op, [1.045, 1.045, 1.075])
    state = op.state
    run = run_default(op, DefaultSchedule.from_days({DEALER_A: 4}), path=path)
    assert run.record.status is PathStatus.VALID
    context = ValuationContext(path[3], state.spread, state.calendar, state.fixings)
    unit = state.portfolio.unit_value("T2", context)
    ia = 3.75 * unit
    (result,) = run.component.close_out_records()
    assert result.independent_amount == pytest.approx(ia, abs=TOL)
    n = value_a(1.075) + delivered(-value_a(1.045))
    n_prime = n + ia
    assert result.settlement_amount == pytest.approx(n_prime, abs=TOL)
    settlement = run.component.settlements()[DEALER_A]
    assert settlement.independent_amount_claim == pytest.approx(n_prime, abs=TOL)
    assert settlement.posted_collateral_claim == pytest.approx(0.0, abs=TOL)
    assert result.credit_loss == pytest.approx((1 - RHO) * n_prime, abs=TOL)
    assert result.loss_independent_amount == pytest.approx((1 - RHO) * n_prime, abs=TOL)
    assert result.recovery_independent_amount == pytest.approx(RHO * n_prime, abs=TOL)
    assert (result.loss_replacement_cost, result.loss_posted_collateral) == (0.0, 0.0)
    assert state.inventory.at("T2", custodian(DEALER_A)) == 0.0
    delivered_out = [r for r in state.inventory.records if r.source == custodian(DEALER_A)]
    assert [(r.day, r.destination) for r in delivered_out] == [(4, None)]
    assert (result.ia_free_day, result.ia_trapped_days) == (None, 31 - 4)


def test_independent_amount_held_by_the_dealer_is_applied_when_the_fund_owes() -> None:
    """RC = -5.00, Q = 0.50: N = -4.50 and N' = I - 4.50 < 0: the fund pays -N' on day 13."""
    config = config_with(
        plain_config(), {"agreements.0.independent_amount.custody": "held_by_dealer"}
    )
    op = opened("plain", config)
    path = walk(op, [1.025, 1.025, 1.25])
    state = op.state
    run = run_default(op, DefaultSchedule.from_days({DEALER_A: 4}), path=path)
    assert run.record.status is PathStatus.VALID
    unit = state.portfolio.unit_value(
        "T2", ValuationContext(path[3], state.spread, state.calendar, state.fixings)
    )
    n_prime = value_a(1.25) + delivered(-value_a(1.025)) + 3.75 * unit
    assert n_prime < 0.0
    item = {i.obligation.identifier: i for i in run.record.obligations}[_close_out(13)]
    assert item.obligation.amount == pytest.approx(-n_prime, abs=TOL)
    assert item.status is ObligationStatus.PAID
    (result,) = run.component.close_out_records()
    assert result.credit_loss == 0.0 and result.fund_payable == pytest.approx(-n_prime, abs=TOL)
    assert (result.loss_independent_amount, result.recovery_independent_amount) == (0.0, 0.0)


def test_restricted_received_margin_leaves_restricted_cash_at_t_x() -> None:
    """Received margin restricted, return of excess margin: R = 2.60 sits in restricted
    cash. At the close of t_x = 12, 0.60 of it pays the close-out amount and the 2.00 kept
    by set-off becomes free cash at that day's cash deadline; nothing is due on day 13."""
    config = config_with(
        plain_config(), {"agreements.0.variation_margin.received_cash_use": "restricted"}
    )
    op = opened("plain", config)
    run = run_default(
        op, DefaultSchedule.from_days({DEALER_A: 4}), path=walk(op, [0.87, 0.87, 0.90])
    )
    assert run.record.status is PathStatus.VALID
    entries = run.state.ledger.entries
    applied = [
        e
        for e in entries
        if e.category is EntryCategory.NON_CASH_SETTLEMENT and e.contract == DEALER_A
    ]
    assert [(e.day, e.position) for e in applied] == [(12, EventPosition.CLOSE)]
    assert applied[0].amount == pytest.approx(0.60, abs=TOL)
    released = [e for e in entries if e.category is EntryCategory.RESTRICTED_MARGIN_RELEASED]
    assert [(e.day, e.position) for e in released] == [(12, EventPosition.CASH_DEADLINE)]
    assert released[0].amount == pytest.approx(2.00, abs=TOL)
    assert account(run.state, AccountType.RESTRICTED_CASH, DEALER_A) == pytest.approx(0.0, abs=TOL)
    assert not [i for i in run.record.obligations if i.obligation.kind is ObligationKind.CLOSE_OUT]
    (result,) = run.component.close_out_records()
    assert result.payable_paid and result.settled_in_horizon and result.ia_free_day == 14


def _dealer_trace(state: InstitutionState, dealer: str) -> list[tuple[object, ...]]:
    contracts = {dealer, variation_margin_contract(dealer), independent_amount_contract(dealer)}
    entries = state.ledger.entries
    return [
        (e.day, e.position, e.category, e.debit, e.credit, round(e.amount, 12))
        for e in entries
        if e.contract in contracts
    ]


@pytest.mark.parametrize("policy_name", ["hold", "waterfall"])
def test_a_default_changes_nothing_for_the_surviving_dealer(policy_name: str) -> None:
    """Reference setting: dealer A defaults on day 6; every ledger entry, obligation and
    custodian holding of dealer B is the same as without the default."""
    traces = []
    for schedule in (DefaultSchedule.none(), DefaultSchedule.from_days({DEALER_A: 6})):
        op = open_reference_funding()
        config = op.state.configuration
        policy = HoldPolicy() if policy_name == "hold" else standard_policy("waterfall", config)
        path = walk(op, [0.97, 0.95, 0.96, 0.99, 1.02, 1.01, 0.98])
        run = run_default(
            op, schedule, path=path, policy=policy, funding=conditions("normal", config)
        )
        assert run.record.status is PathStatus.VALID
        obligations = [
            (i.obligation.identifier, round(i.obligation.amount, 12), i.status)
            for i in run.record.obligations
            if i.obligation.counterparty == DEALER_B
        ]
        holdings = {
            k: v for k, v in run.state.inventory.holdings().items() if k[1] == custodian(DEALER_B)
        }
        traces.append((_dealer_trace(run.state, DEALER_B), obligations, holdings))
    assert traces[0] == traces[1]
    assert traces[0][0]


def test_unpaid_collateral_interest_enters_the_settlement_amount() -> None:
    """Reference setting: index 0.95 from close 1, so dealer A pays R = V_A(1) rounded at
    the day-2 cash deadline and the fund owes interest on it. Default on day 6: U is minus
    R (r_ON + spread) (date 6 - date 2) / 360, accrued to the open of day 6; t_x = 14 and
    N = V(14) + U - R."""
    op = open_reference_funding()
    state = op.state
    path = walk(op, [0.95])
    run = run_default(op, DefaultSchedule.from_days({DEALER_A: 6}), path=path)
    assert run.record.status is PathStatus.VALID
    (result,) = run.component.close_out_records()
    config = state.configuration
    spread = config.agreement(DEALER_A).variation_margin.interest_spread
    rate = path[1].overnight_rate + spread
    days = (state.grid.date_of(6) - state.grid.date_of(2)).days
    received = result.received
    assert received > 0.0 and result.posted == 0.0
    unpaid = -received * rate * days / 360.0
    assert result.unpaid == pytest.approx(unpaid, abs=TOL)
    termination = state.terminated_netting_sets()[DEALER_A]
    value_tx = termination.value(
        ValuationContext(path[14], state.spread, state.calendar, state.fixings)
    )
    assert result.replacement_cost == pytest.approx(value_tx + unpaid, abs=TOL)
    assert result.settlement_amount == pytest.approx(value_tx + unpaid - received, abs=TOL)
    accruals = [
        e.day
        for e in state.ledger.entries
        if e.contract == variation_margin_contract(DEALER_A) and e.category is EntryCategory.ACCRUAL
    ]
    assert accruals and max(accruals) == 6


def test_invalid_schedules_and_unsupported_combinations() -> None:
    op = opened("plain")
    run = run_default(op, DefaultSchedule.from_days({"dealer_c": 3}), path=walk(op, [1.0]))
    assert run.record.status is PathStatus.INVALID_INPUT
    # A default after a NAV-decline termination of the same agreement.
    config = config_with(
        plain_config(),
        {
            "agreements.0.termination.nav_decline_enabled": True,
            "agreements.0.termination.nav_decline_fraction": 0.995,
        },
    )
    op = opened("plain", config)
    run = run_default(op, DefaultSchedule.from_days({DEALER_A: 3}), path=walk(op, [0.90]))
    assert run.record.status is PathStatus.COMPUTATIONAL_ERROR
    assert run.record.error is not None and "NAV-decline" in run.record.error.message


def test_an_obligation_overdue_to_the_dealer_cannot_be_voided() -> None:
    """Grace on variation margin: the fund misses A's 1.00 call on day 2 and is overdue;
    the default on day 3 must void it, which the obligation book cannot do."""
    config = config_with(plain_config(), {"agreements.0.termination.grace_period_days": 1})
    op = opened("plain", config)
    drain = Drain(2, 9.2)
    run = run_default(
        op, DefaultSchedule.from_days({DEALER_A: 3}), path=walk(op, [1.05]), extra=[drain]
    )
    assert run.record.status is PathStatus.COMPUTATIONAL_ERROR
    assert run.record.error is not None and "overdue" in run.record.error.message


def test_a_defaulted_dealer_is_not_terminated_on_nav_decline() -> None:
    """NAV decline enabled for both dealers; dealer A defaults at the open of day 2, the
    day both would terminate: only B's agreement terminates on NAV decline."""
    updates: dict[str, object] = {}
    for index in (0, 1):
        updates[f"agreements.{index}.termination.nav_decline_enabled"] = True
        updates[f"agreements.{index}.termination.nav_decline_fraction"] = 0.995
    op = opened("plain", config_with(plain_config(), updates))
    policy = RecordingPolicy()
    run = run_default(
        op, DefaultSchedule.from_days({DEALER_A: 2}), path=walk(op, [0.90]), policy=policy
    )
    assert run.record.status is PathStatus.VALID, run.record.error
    assert [s.dealer for s in terminations(policy.observations[-1].notices)] == [DEALER_B]
    assert run.component.defaults_determined() == (DEALER_A,)


def test_runs_are_deterministic() -> None:
    results = []
    for _ in range(2):
        op = opened("plain")
        run = run_default(
            op,
            DefaultSchedule.from_days({DEALER_A: 4, DEALER_B: 7}),
            path=walk(op, [0.93, 0.93, 0.90, 1.02]),
        )
        results.append(
            (run.component.close_out_records(), run.state.ledger.entries, run.record.daily)
        )
    assert results[0] == results[1]
    assert math.isfinite(results[0][2][-1].nav)
