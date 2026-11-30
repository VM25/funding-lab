"""The common validator: rules by action kind, rejection reasons, joint use of cash and
inventory, changes seen by later actions, the contract rules and the quantities derived
from the observation.

Hand cases, plain setting (notes at 100, so a unit of a note is worth 1.00):

* uncommitted capacity ``kappa x (60 - 40)``: 20.00 at ``kappa = 1``, 0 under the complete
  withdrawal of overnight funding on day 5;
* repo excess releasable at 5%: ``45 - 40 / 0.95 = 2.894737`` face of T5;
* dealer A's independent amount ``3.75 x 0.98 = 3.675`` against 3.60: releasing 0.05 of T2
  leaves 3.626, releasing 0.10 leaves 3.577 (short);
* unwind acceptance on the day-5 decision of the severe regime (haircut 10% from day 6),
  term_1 notified as due (12.00) tomorrow: unwinding 20 of T10 applies 12 to the term
  dues and 8 to the overnight prepayment, leaving ``40 - 20 = 20`` secured against
  ``25 x 0.9 = 22.5``; unwinding the 25 of T5 as well applies 12 + 16 = 28 and leaves the
  pool empty against 12 (rejected); after the T10 unwind the largest T5 unwind is
  ``(25 x 0.9 - 12) / 0.9 = 11.666667``;
* resources settling today: a sale of 6 net and an unwind of 20 net against 16 of
  overnight principal due give 20 of cash before the payments (10 + 6 + 4) and no cash
  need for the overnight amount; with 10 due, 6 of the remainder prepays the overnight
  principal and 4 is free.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import pytest
from policies_testing import (
    DEALER_A,
    NoticeComponent,
    PermissiveHandlers,
    RecordingPolicy,
    cash_obligation,
    conditions,
    observe,
    open_reference_funding,
    plain_config,
    reference_config,
    run,
    run_policy,
    standby_terms,
    with_state,
)

from marginbound.funding.actions import (
    INCREMENTAL,
    SALES,
    STANDBY,
    Borrow,
    DrawStandby,
    Repay,
    Sell,
    Unwind,
    borrow,
    draw_standby,
    pledge,
    release,
    repay,
    sell,
    substitute,
)
from marginbound.funding.saleterms import SALE_SETTLEMENT, SaleSettlement
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL, STANDBY_POOL, custodian
from marginbound.policies import (
    ActionValidator,
    DecisionView,
    RuleResult,
    ValidatedPolicy,
    contract_rules,
)
from marginbound.simulation import (
    Action,
    ActionError,
    ObligationKind,
    Observation,
    ResourceClaim,
)
from marginbound.simulation.components import PendingChange

TOL = 1e-9


# Stand-in rules -------------------------------------------------------------------------


class AcceptAll:
    """Accepts with the action's own claim from the contract vocabulary."""

    def check(self, action: Action, view: DecisionView) -> RuleResult:
        from marginbound.funding.actions import resource_claim

        return RuleResult.accept(resource_claim(action))


class RejectAll:
    def __init__(self, reason: str) -> None:
        self.reason = reason

    def check(self, action: Action, view: DecisionView) -> RuleResult:
        return RuleResult.reject(self.reason)


class PoolWatcher:
    """Accepts a repo pledge only while the pool's pending changes are below a ceiling,
    recording its own quantity."""

    def __init__(self, ceiling: float) -> None:
        self.ceiling = ceiling
        self.seen: list[float] = []

    def check(self, action: Action, view: DecisionView) -> RuleResult:
        from marginbound.funding.actions import PledgeRepo, resource_claim

        assert isinstance(action, PledgeRepo)
        pending = sum(view.pending.quantities(REPO_POOL).values())
        self.seen.append(pending)
        quantity = sum(item.quantity for item in action.securities)
        if pending + quantity > self.ceiling:
            return RuleResult.reject("the stand-in pool is full")
        changes = [
            PendingChange(action.kind, REPO_POOL, item.line, item.quantity)
            for item in action.securities
        ]
        return RuleResult.accept(resource_claim(action), changes)


def _validator(**rules: object) -> ActionValidator:
    return ActionValidator(plain_config(), rules)  # type: ignore[arg-type]


def test_an_action_without_a_rule_is_rejected_with_its_reason() -> None:
    observation = observe(1)
    result = _validator(sell=AcceptAll()).validate(observation, [pledge(REPO_POOL, [("T2", 1)])])
    entry = result.entries[0]
    assert not entry.validation.accepted
    assert entry.validation.reason == "no contract rule covers pledge_repo actions"
    assert result.accepted == ()


def test_a_rule_states_the_reason_of_its_rejection() -> None:
    observation = observe(1)
    result = _validator(sell=RejectAll("the stand-in refuses")).validate(
        observation, [sell("T2", 1.0)]
    )
    assert result.rejected[0].validation.reason == "the stand-in refuses"


def test_the_same_inventory_is_not_used_twice() -> None:
    observation = observe(1)
    validator = _validator(sell=AcceptAll(), pledge_repo=AcceptAll())
    result = validator.validate(
        observation, [sell("T2", 24.0), pledge(REPO_POOL, [("T2", 1.0)]), sell("T5", 15.0)]
    )
    accepted = [entry.validation.accepted for entry in result.entries]
    assert accepted == [True, False, True]
    assert "T2 at free" in result.entries[1].validation.reason


def test_the_same_cash_is_not_used_twice() -> None:
    observation = observe(1)
    validator = _validator(repay=AcceptAll())
    result = validator.validate(observation, [repay("overnight", 6.0), repay("overnight", 6.0)])
    assert [entry.validation.accepted for entry in result.entries] == [True, False]
    assert result.entries[1].validation.reason == (
        "the accepted actions jointly need 12.0 of free cash, 10.0 is available"
    )


def test_changes_recorded_by_earlier_actions_are_seen_by_later_rules() -> None:
    observation = observe(1)
    watcher = PoolWatcher(ceiling=5.0)
    validator = _validator(pledge_repo=watcher)
    result = validator.validate(
        observation,
        [
            pledge(REPO_POOL, [("T2", 3.0)]),
            pledge(REPO_POOL, [("T5", 3.0)]),
            pledge(REPO_POOL, [("T5", 2.0)]),
        ],
    )
    assert [entry.validation.accepted for entry in result.entries] == [True, False, True]
    assert watcher.seen == [0.0, 3.0, 3.0]


def test_malformed_proposals_are_errors() -> None:
    observation = observe(1)
    validator = ActionValidator(plain_config())
    with pytest.raises(ActionError):
        validator.validate(observation, "sell")  # type: ignore[arg-type]
    with pytest.raises(ActionError):
        validator.validate(observation, [object()])  # type: ignore[list-item]
    with pytest.raises(ActionError):
        ActionValidator(plain_config(), {"sell": object()})  # type: ignore[dict-item]


def test_a_validated_policy_proposes_only_accepted_actions() -> None:
    class Greedy:
        def decide(self, observation: Observation) -> Sequence[Action]:
            return [sell("T2", 30.0), sell("T2", 4.0), pledge(REPO_POOL, [("EQ", 0.1)])]

    observation = observe(1)
    policy = ValidatedPolicy(Greedy(), ActionValidator(plain_config()))
    assert policy.decide(observation) == (sell("T2", 4.0),)
    record = policy.export()[0]
    assert record["day"] == 1
    entries = record["entries"]
    assert isinstance(entries, list)
    assert [e["accepted"] for e in entries if isinstance(e, dict)] == [False, True, False]


def test_the_validator_and_the_engine_agree_on_joint_resources() -> None:
    proposals: list[Action] = [
        sell("T2", 20.0),
        pledge(REPO_POOL, [("T2", 3.0)]),
        pledge(REPO_POOL, [("T2", 5.0)]),
        repay("overnight", 9.0),
        repay(INCREMENTAL, 2.0),
        release(REPO_POOL, [("T5", 20.0)]),
        sell("T5", 26.0),
        Unwind("T5", 10.0),
        sell("EQ", 0.4),
        draw_standby(1.0, [("EQ", 0.01)]),
    ]
    recorder = RecordingPolicy(lambda observation: proposals)
    record = run_policy(recorder, components=[PermissiveHandlers()])
    engine = [a.accepted for a in record.actions if a.day == 1]
    permissive = {kind: AcceptAll() for kind in {p.kind for p in proposals}}
    ours = ActionValidator(plain_config(), permissive).validate(recorder.observations[0], proposals)
    assert engine == [entry.validation.accepted for entry in ours.entries]
    assert engine == [True, True, False, True, False, True, False, False, True, False]


# Contract rules --------------------------------------------------------------------------


def _check(observation: Observation, *actions: Action) -> list[tuple[bool, str]]:
    result = ActionValidator(plain_config()).validate(observation, list(actions))
    return [(e.validation.accepted, e.validation.reason) for e in result.entries]


def test_every_kind_of_the_vocabulary_has_a_contract_rule() -> None:
    from marginbound.funding.actions import ACTION_KINDS

    assert set(contract_rules(plain_config())) == set(ACTION_KINDS)


def test_borrowing_within_the_uncommitted_capacity() -> None:
    observation = observe(1)
    collateral = [("T2", 20.0 / 0.95)]
    assert _check(observation, borrow(20.0, collateral))[0][0]
    accepted, reason = _check(observation, borrow(20.0001, [("T2", 21.1)]))[0]
    assert not accepted and "exceeds the uncommitted capacity 20.0" in reason
    first, second = _check(observation, borrow(15.0, [("T2", 16.0)]), borrow(6.0, [("T5", 7.0)]))
    assert first[0] and not second[0] and "capacity 5.0" in second[1]


def test_borrowing_needs_notified_availability_and_capacity() -> None:
    withdrawn = observe(5, regime="complete_withdrawal")
    accepted, reason = _check(withdrawn, borrow(1.0, [("T2", 2.0)]))[0]
    assert not accepted and reason.endswith("capacity 0.0")
    silent = dataclasses.replace(observe(1), notices=())
    accepted, reason = _check(silent, borrow(1.0, [("T2", 2.0)]))[0]
    assert not accepted and reason == "uncommitted availability has not been notified today"


def test_borrowing_collateral_is_eligible_and_covers_the_pool() -> None:
    observation = observe(1)
    accepted, reason = _check(observation, borrow(1.0, [("EQ", 0.02)]))[0]
    assert not accepted and reason == "EQ is not eligible for the repo pool"
    # the pool's excess 2.75 plus 0.95 of new collateral covers 3.70, not 5
    accepted, reason = _check(observation, borrow(5.0, [("T2", 1.0)]))[0]
    assert not accepted and "would not cover the borrowing" in reason
    assert _check(observation, borrow(3.7, [("T2", 1.0)]))[0][0]


def test_only_uncommitted_principal_is_repayable() -> None:
    observation = observe(1)
    accepted, reason = _check(observation, repay("term_1", 1.0))[0]
    assert not accepted and "term_1 cannot be prepaid" in reason
    accepted, reason = _check(observation, repay("overnight", 16.5))[0]
    assert not accepted and "outstanding after today's payments, 16.0" in reason
    accepted, reason = _check(observation, repay(INCREMENTAL, 1.0))[0]
    assert not accepted and "0.0" in reason


def test_standby_draws_need_the_commitment_and_collateral() -> None:
    ended = observe(1, components=[standby_terms(in_force=False)])
    assert _check(ended, draw_standby(1.0, [("T2", 2.0)]))[0] == (
        False,
        "the standby commitment is not in force",
    )
    none = observe(1, components=[])
    assert _check(none, draw_standby(1.0, [("T2", 2.0)]))[0][1] == (
        "no standby facility terms are in force"
    )
    observation = observe(1)
    assert (
        "exceeds the standby amount available 5.0"
        in _check(observation, draw_standby(5.5, [("T2", 6.0)]))[0][1]
    )
    assert not _check(observation, draw_standby(2.0, [("T2", 1.0)]))[0][0]
    # equity counts at most half the drawn amount: 0.04 units count min(3.0, 1.0)
    assert not _check(observation, draw_standby(2.0, [("EQ", 0.04)]))[0][0]
    # T2 0.93 + equity capped at half the draw covers d = 0.93 + d / 2, so d = 1.86
    assert _check(observation, draw_standby(1.86, [("T2", 1.0), ("EQ", 0.04)]))[0][0]
    assert not _check(observation, draw_standby(1.87, [("T2", 1.0), ("EQ", 0.04)]))[0][0]


def test_releases_keep_each_location_covered() -> None:
    observation = observe(1)
    releasable = 45.0 - 40.0 / 0.95
    assert _check(observation, release(REPO_POOL, [("T5", releasable)]))[0][0]
    accepted, reason = _check(observation, release(REPO_POOL, [("T5", releasable + 1e-6)]))[0]
    assert not accepted and "exceeds the repo pool's excess" in reason
    assert _check(observation, release(custodian(DEALER_A), [("T2", 0.05)]))[0][0]
    accepted, reason = _check(observation, release(custodian(DEALER_A), [("T2", 0.10)]))[0]
    assert not accepted and "above its requirement" in reason
    accepted, reason = _check(observation, release(REPO_POOL, cash=0.5))[0]
    assert not accepted and "exceeds the repo cash margin held" in reason
    # two releases are judged jointly: the second finds no excess left
    first, second = _check(
        observation, release(REPO_POOL, [("T5", 2.0)]), release(REPO_POOL, [("T10", 1.0)])
    )
    assert first[0] and not second[0]


def test_substitution_keeps_the_pool_covered() -> None:
    observation = observe(1)
    assert _check(observation, substitute([("T2", 5.0)], [("T5", 5.0)]))[0][0]
    assert not _check(observation, substitute([("T2", 1.0)], [("T5", 10.0)]))[0][0]
    assert _check(observation, substitute([("EQ", 0.1)], [("T5", 1.0)]))[0][1] == (
        "EQ is not eligible for the repo pool"
    )


def test_pledges_are_of_eligible_securities() -> None:
    observation = observe(1)
    assert _check(observation, pledge(custodian(DEALER_A), [("EQ", 0.1)]))[0][1] == (
        "EQ is not eligible as independent amount"
    )
    assert _check(observation, pledge(custodian("dealer_x"), [("T2", 1.0)]))[0][1] == (
        "no agreement with 'dealer_x'"
    )
    assert _check(observation, pledge(STANDBY_POOL, [("EQ", 0.1)]))[0][0]


def test_equity_sales_are_within_the_daily_limit() -> None:
    observation = observe(6, regime="tightened")
    funding = observation.terms["funding_conditions"]
    limit = funding["equity_daily_limit"]
    assert isinstance(limit, float) and math.isclose(limit, 0.2, abs_tol=TOL)
    first, second = _check(observation, sell("EQ", 0.15), sell("EQ", 0.1))
    assert first[0] and not second[0] and "daily sale limit" in second[1]
    assert _check(observation, sell("XX", 1.0))[0][1] == "XX is not a security line of the fund"
    assert _check(observe(1), sell("EQ", 0.4))[0][0]


def _severe_day_5() -> Observation:
    due = cash_obligation("term_1.d6", 6, ObligationKind.TERM_REPO, 12.0)
    return observe(5, regime="severe", obligations=[(5, due)])


def test_unwind_acceptance_at_the_settlement_day_haircut() -> None:
    observation = _severe_day_5()
    assert observation.terms["funding_conditions"]["repo_haircut_next_day"] == 0.1
    first, second = _check(observation, Unwind("T10", 20.0), Unwind("T5", 25.0))
    assert first == (True, "")
    assert not second[0] and "settlement day's haircut 0.1" in second[1]
    validator = ActionValidator(plain_config())
    view = validator.view(observation)
    assert validator.check(Unwind("T10", 20.0), view).accepted
    # pending: 20 of T10 out of the pool and 20 off the amount secured
    assert math.isclose(view.repo_secured(), 20.0, abs_tol=TOL)
    cov = view.repo_coverage(0.1)
    assert math.isclose(cov.collateral, 22.5, abs_tol=TOL)
    assert validator.check(Unwind("T5", 11.666), view).accepted
    assert not validator.check(Unwind("T5", 0.01), view).accepted


def test_unwinds_are_of_pooled_treasuries() -> None:
    observation = observe(1)
    assert _check(observation, Unwind("EQ", 0.1))[0][1] == "EQ is not a Treasury of the repo pool"
    accepted, reason = _check(observation, Unwind("T2", 1.0))[0]
    assert not accepted and "of T2 is taken from repo_pool" in reason


def test_a_release_and_an_unwind_are_validated_jointly() -> None:
    observation = _severe_day_5()
    # at 5% today the pool's excess is 2.75; after unwinding 20 of T10 against 20 of dues
    # and prepayment, a release of 3.0 of T5 still leaves 22 x 0.95 = 20.9 >= 20
    first, second = _check(observation, Unwind("T10", 20.0), release(REPO_POOL, [("T5", 3.0)]))
    assert first[0] and second[0]
    first, second = _check(observation, Unwind("T10", 20.0), release(REPO_POOL, [("T5", 4.0)]))
    assert first[0] and not second[0]


# Quantities derived from the observation --------------------------------------------------


def _settling_today(overnight_due: float) -> DecisionView:
    sale = SaleSettlement("T2", FREE, 6.0, 6.0, 0.0, 2, 3).notice_value()
    unwind = SaleSettlement("T10", REPO_POOL, 20.0, 20.0, 0.0, 2, 3).notice_value()
    notices = NoticeComponent(
        [(2, SALES, SALE_SETTLEMENT, sale), (2, SALES, SALE_SETTLEMENT, unwind)]
    )
    due = cash_obligation("overnight.d3", 3, ObligationKind.OVERNIGHT_REPO, overnight_due)
    observation = observe(3, obligations=[(3, due)], components=[notices])
    return ActionValidator(plain_config()).view(observation)


def test_resources_settling_today() -> None:
    view = _settling_today(16.0)
    assert math.isclose(view.sales_net_today, 6.0, abs_tol=TOL)
    assert math.isclose(view.unwind_covered_today, 16.0, abs_tol=TOL)
    assert view.unwind_prepayment_today == 0.0
    assert math.isclose(view.unwind_free_today, 4.0, abs_tol=TOL)
    assert math.isclose(view.cash_resources_today, 20.0, abs_tol=TOL)
    assert view.cash_due_today == 0.0
    partial = _settling_today(10.0)
    assert math.isclose(partial.unwind_prepayment_today, 6.0, abs_tol=TOL)
    assert math.isclose(partial.unwind_free_today, 4.0, abs_tol=TOL)
    overnight = Account(AccountType.REPO_PRINCIPAL, "overnight")
    assert math.isclose(partial.pro_forma_balance(overnight), 0.0, abs_tol=TOL)


def test_pro_forma_balances_count_todays_deficit_cash_as_delivered() -> None:
    due = cash_obligation("repo.deficit.d2", 2, ObligationKind.REPO_DEFICIT_CASH, 1.5)
    view = ActionValidator(plain_config()).view(observe(2, obligations=[(2, due)]))
    assert math.isclose(view.repo_coverage(0.05).cash, 1.5, abs_tol=TOL)
    assert view.cash_held(REPO_POOL) == 0.0


def test_interest_accruing_across_the_gap_before_day_12() -> None:
    # reference setting; the observation on day 11 (2026-01-16) looks to day 12
    # (2026-01-20): four calendar days at the prior close's overnight rate plus spread
    recorder = RecordingPolicy()
    opened = open_reference_funding()
    run(opened, [], recorder, conditions("normal", reference_config()))
    observation = recorder.observations[10]
    view = DecisionView(observation, reference_config())
    assert view.calendar_days_to_next() == 4
    rate = observation.prior_close.overnight_rate
    config = reference_config()
    spreads = {t.tranche_id: t.spread for t in config.repo.tranches}
    dues = view.lender_dues_next(standby_principal_due=False)
    expected_overnight = 16.0 * (rate + spreads["overnight"]) * 4 / 360
    # term_1 matured on day 10 and was renewed (no component repaid it), term_2 runs to 20
    expected_accrual = (
        (
            16.0 * (rate + spreads["overnight"])
            + 12.0 * (rate + config.repo.renewal_spread)
            + 12.0 * (rate + spreads["term_2"])
        )
        * 4
        / 360
    )
    accrued = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "overnight")
    assert math.isclose(
        dues.repo, expected_overnight + view.balance(accrued), rel_tol=0, abs_tol=TOL
    )
    assert math.isclose(dues.repo_accrual, expected_accrual, rel_tol=0, abs_tol=TOL)
    assert dues.standby == 0.0


def test_standby_status_must_be_well_formed() -> None:
    observation = with_state(observe(1), terms={STANDBY: {"commitment_in_force": "yes"}})
    with pytest.raises(ActionError):
        ActionValidator(plain_config()).view(observation).standby_status()


def test_validation_is_deterministic() -> None:
    observation = _severe_day_5()
    actions = [Unwind("T10", 20.0), release(REPO_POOL, [("T5", 3.0)]), sell("T2", 2.0)]
    first = ActionValidator(plain_config()).validate(observation, actions).as_record()
    second = ActionValidator(plain_config()).validate(observation, actions).as_record()
    assert first == second
    assert observation.as_record() == _severe_day_5().as_record()


def test_claims_follow_the_vocabulary() -> None:
    observation = observe(1)
    view = ActionValidator(plain_config()).view(observation)
    validation = ActionValidator(plain_config()).check(repay("overnight", 2.0), view)
    assert validation.claim == ResourceClaim(2.0, ())
    assert view.free_cash_available == 8.0


# Clipping to contractual bounds -------------------------------------------------------------


def test_an_action_beyond_a_bound_by_at_most_the_clip_tolerance_is_clipped() -> None:
    """Borrowing 20.000004 against a capacity of 20 exceeds it by 4e-6, within the clip
    tolerance of 1e-5: it is accepted at 20 with the clip recorded. 20.00002 exceeds it by
    2e-5 and is rejected."""
    observation = observe(1)
    validator = ActionValidator(plain_config())
    result = validator.validate(observation, [borrow(20.000004, [("T2", 21.1)])])
    (entry,) = result.entries
    assert entry.validation.accepted
    executed = entry.accepted_action
    assert isinstance(executed, Borrow) and executed.amount == pytest.approx(20.0, abs=1e-12)
    (clip,) = result.clips
    assert (clip.bound, clip.field) == ("uncommitted capacity", "amount")
    assert clip.amount == pytest.approx(4e-6, abs=1e-12)
    assert result.accepted == (executed,)
    assert entry.as_record()["clips"] == [clip.as_record()]
    rejected = validator.validate(observation, [borrow(20.00002, [("T2", 21.1)])])
    assert not rejected.entries[0].validation.accepted and rejected.clips == ()


def test_a_sale_beyond_the_free_quantity_is_clipped_to_it() -> None:
    """24 of T2 are free: a sale of 24.000005 is clipped to 24; a pledge of 24.00002 is
    rejected."""
    observation = observe(1)
    validator = ActionValidator(plain_config())
    result = validator.validate(observation, [sell("T2", 24.000005)])
    executed = result.entries[0].accepted_action
    assert isinstance(executed, Sell) and executed.quantity == pytest.approx(24.0, abs=1e-12)
    assert [(c.bound, c.field, c.line) for c in result.clips] == [
        ("free holding", "quantity", "T2")
    ]
    pledged = validator.validate(observation, [pledge(REPO_POOL, [("T2", 24.00002)])])
    assert not pledged.entries[0].validation.accepted


def test_a_repayment_beyond_free_cash_is_clipped_to_it() -> None:
    """Free cash 10: repaying 10.000003 of the overnight tranche is clipped to 10."""
    observation = observe(1)
    result = ActionValidator(plain_config()).validate(observation, [repay("overnight", 10.000003)])
    executed = result.entries[0].accepted_action
    assert isinstance(executed, Repay) and executed.amount == pytest.approx(10.0, abs=1e-12)
    assert [(c.bound, c.field) for c in result.clips] == [("free cash", "amount")]


def test_a_draw_beyond_what_its_collateral_covers_is_clipped() -> None:
    """A standby draw of 1 against 1 / 0.93 - 5e-6 of T2 is short by about 4.7e-6 after the
    7% haircut: the draw is clipped to what the collateral covers."""
    observation = observe(2, components=[standby_terms()])
    quantity = 1.0 / 0.93 - 5e-6
    result = ActionValidator(plain_config()).validate(
        observation, [draw_standby(1.0, [("T2", quantity)])]
    )
    entry = result.entries[0]
    assert entry.validation.accepted
    executed = entry.accepted_action
    assert isinstance(executed, DrawStandby)
    assert executed.amount == pytest.approx(quantity * 0.93, abs=1e-12)
    assert [c.field for c in result.clips] == ["amount"]


def test_a_validated_policy_proposes_the_clipped_action() -> None:
    def rule(observation: Observation) -> list[Action]:
        return [sell("T2", 24.000005)] if observation.day == 1 else []

    validator = ActionValidator(plain_config())
    policy = ValidatedPolicy(RecordingPolicy(rule), validator)
    (decided,) = policy.decide(observe(1))
    assert isinstance(decided, Sell) and decided.quantity == pytest.approx(24.0, abs=1e-12)
