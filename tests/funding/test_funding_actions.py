"""Action vocabulary: fields, plain records, resource claims, executing components, the joint
validation of claims by the engine, the pending changes of a decision and the prior-close
NAV of the observation."""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest
from funding_testing import RecordingPolicy, open_plain_funding, run

from marginbound.funding.actions import (
    ACTION_COMPONENTS,
    ACTION_KINDS,
    ACTION_TYPES,
    COMPONENT_NAMES,
    INCREMENTAL,
    Borrow,
    PledgeIndependentAmount,
    PledgeRepo,
    PledgeStandby,
    ReleaseIndependentAmount,
    ReleaseRepo,
    ReleaseStandby,
    SecurityQuantity,
    Sell,
    Unwind,
    as_action,
    borrow,
    check_contract_keys,
    draw_standby,
    independent_amount_contract,
    location_of,
    obligation_identifier,
    parse_action,
    pledge,
    release,
    repay,
    repay_standby,
    resource_claim,
    sell,
    substitute,
    variation_margin_contract,
)
from marginbound.institution.inventory import FREE, REPO_POOL, STANDBY_POOL, custodian
from marginbound.simulation import (
    Action,
    ActionError,
    Component,
    ObligationKind,
    Observation,
    PathStatus,
    StepContext,
    Validation,
)
from marginbound.simulation.components import PendingChange, PendingChanges

EXAMPLES: tuple[Action, ...] = (
    borrow(5.0, [("T2", 5.3)]),
    repay("overnight", 2.0, [("T5", 1.0)], 0.1),
    repay(INCREMENTAL, 1.0),
    draw_standby(3.0, [("T2", 2.0), ("EQ", 0.02)]),
    repay_standby(1.0, release_cash=0.2),
    pledge(REPO_POOL, [("T2", 1.0)]),
    pledge(STANDBY_POOL, [("EQ", 0.01)]),
    pledge(custodian("dealer_a"), [("T2", 0.5)]),
    release(REPO_POOL, [("T10", 1.0)], 0.3),
    release(STANDBY_POOL, cash=0.1),
    release(custodian("dealer_b"), [("T2", 0.2)]),
    substitute([("T2", 2.0)], [("T5", 1.9)]),
    sell("T2", 3.0),
    sell("T5", 4.0, REPO_POOL),
)


def test_every_kind_has_one_type_one_component_and_an_example() -> None:
    assert set(ACTION_KINDS) == set(ACTION_COMPONENTS) == set(ACTION_TYPES)
    assert len(ACTION_KINDS) == len(set(ACTION_KINDS)) == 13
    assert set(ACTION_COMPONENTS.values()) <= set(COMPONENT_NAMES)
    assert {action.kind for action in EXAMPLES} == set(ACTION_KINDS)


@pytest.mark.parametrize("action", EXAMPLES, ids=[f"{i}-{a.kind}" for i, a in enumerate(EXAMPLES)])
def test_plain_records_round_trip(action: Action) -> None:
    record = action.as_record()
    assert record["kind"] == action.kind
    assert parse_action(json.loads(json.dumps(record))) == action


def test_constructors_pick_the_type_of_the_location() -> None:
    assert isinstance(pledge(REPO_POOL, [("T2", 1.0)]), PledgeRepo)
    assert isinstance(pledge(STANDBY_POOL, [("T2", 1.0)]), PledgeStandby)
    ia = pledge(custodian("dealer_a"), [("T2", 1.0)])
    assert isinstance(ia, PledgeIndependentAmount) and ia.dealer == "dealer_a"
    assert isinstance(release(REPO_POOL, cash=1.0), ReleaseRepo)
    assert isinstance(release(STANDBY_POOL, cash=1.0), ReleaseStandby)
    assert isinstance(release(custodian("dealer_b"), cash=1.0), ReleaseIndependentAmount)
    assert isinstance(sell("T2", 1.0), Sell) and isinstance(sell("T2", 1.0, REPO_POOL), Unwind)
    assert as_action(sell("T2", 1.0), Sell).line == "T2"
    with pytest.raises(ActionError):
        as_action(sell("T2", 1.0), Unwind)
    for bad in (STANDBY_POOL, custodian("dealer_a")):
        with pytest.raises(ActionError):
            sell("T2", 1.0, bad)
    with pytest.raises(ActionError):
        pledge(FREE, [("T2", 1.0)])
    with pytest.raises(ActionError):
        release(FREE, cash=1.0)


@pytest.mark.parametrize(
    "make",
    [
        lambda: borrow(0.0),
        lambda: borrow(float("nan")),
        lambda: repay("overnight", -1.0),
        lambda: repay("", 1.0),
        lambda: repay("overnight", 1.0, release_cash=-0.1),
        lambda: pledge(REPO_POOL, []),
        lambda: pledge(REPO_POOL, [("T2", 1.0), ("T2", 2.0)]),
        lambda: release(REPO_POOL),
        lambda: SecurityQuantity("T2", 0.0),
        lambda: SecurityQuantity("", 1.0),
        lambda: sell("T2", -1.0),
        lambda: substitute([], [("T5", 1.0)]),
        lambda: Borrow(1.0, ("T2",)),  # type: ignore[arg-type]
    ],
    ids=lambda make: f"case-{id(make)}",
)
def test_malformed_actions_are_refused(make: object) -> None:
    assert callable(make)
    with pytest.raises(ActionError):
        make()


def test_malformed_records_are_refused() -> None:
    with pytest.raises(ActionError):
        parse_action({"kind": "lend", "amount": 1.0})
    with pytest.raises(ActionError):
        parse_action({"kind": "sell", "line": "T2", "quantity": 1.0, "price": 1.0})
    with pytest.raises(ActionError):
        parse_action({"kind": "sell", "line": "T2"})
    with pytest.raises(ActionError):
        parse_action({"kind": "pledge_repo", "securities": [{"line": "T2"}]})


def test_resource_claims() -> None:
    claims = {action.kind: resource_claim(action) for action in EXAMPLES[:1]}
    assert claims["borrow"].securities == (("T2", FREE, 5.3),)
    assert resource_claim(EXAMPLES[1]).cash == 2.0
    assert resource_claim(EXAMPLES[1]).securities == (("T5", REPO_POOL, 1.0),)
    assert resource_claim(EXAMPLES[3]).securities == (("T2", FREE, 2.0), ("EQ", FREE, 0.02))
    assert resource_claim(EXAMPLES[4]).cash == 1.0 and resource_claim(EXAMPLES[4]).securities == ()
    assert resource_claim(EXAMPLES[7]).securities == (("T2", FREE, 0.5),)
    assert resource_claim(EXAMPLES[8]).securities == (("T10", REPO_POOL, 1.0),)
    assert resource_claim(EXAMPLES[8]).cash == 0.0
    assert resource_claim(EXAMPLES[10]).securities == (("T2", custodian("dealer_b"), 0.2),)
    assert resource_claim(EXAMPLES[11]).securities == (("T2", FREE, 2.0), ("T5", REPO_POOL, 1.9))
    assert resource_claim(EXAMPLES[12]).securities == (("T2", FREE, 3.0),)
    assert resource_claim(EXAMPLES[13]).securities == (("T5", REPO_POOL, 4.0),)
    locations = [location_of(action) for action in EXAMPLES]
    assert locations == [
        REPO_POOL,
        REPO_POOL,
        REPO_POOL,
        STANDBY_POOL,
        STANDBY_POOL,
        REPO_POOL,
        STANDBY_POOL,
        custodian("dealer_a"),
        REPO_POOL,
        STANDBY_POOL,
        custodian("dealer_b"),
        REPO_POOL,
        FREE,
        REPO_POOL,
    ]


def test_contract_keys_and_obligation_identifiers() -> None:
    assert variation_margin_contract("dealer_a") == "variation_margin.dealer_a"
    assert independent_amount_contract("dealer_b") == "independent_amount.dealer_b"
    check_contract_keys(("overnight", "term_1", "term_2"))
    for bad in ("incremental", "standby", "variation_margin.x"):
        with pytest.raises(ActionError):
            check_contract_keys((bad,))
    assert (
        obligation_identifier("repo", ObligationKind.TERM_REPO, 10, "term_1")
        == "repo.term_repo.d10.term_1"
    )
    with pytest.raises(ActionError):
        obligation_identifier("repo", ObligationKind.TERM_REPO, 0)


# On the event engine --------------------------------------------------------------------


class _Sales(Component):
    """Accepts sales with the vocabulary's claim, records them as pending changes."""

    def __init__(self) -> None:
        super().__init__("sales")
        self.pending_seen: list[int] = []
        self.validated: list[int] = []
        self.accepted: list[Action] = []

    def action_handlers(self) -> dict[str, _SaleHandler]:
        return {Sell.kind: _SaleHandler(self), Unwind.kind: _SaleHandler(self)}

    def securities_deadline(self, context: StepContext) -> None:
        self.pending_seen.append(len(context.pending))


class _SaleHandler:
    def __init__(self, component: _Sales) -> None:
        self.component = component

    def validate(self, action: Action, context: StepContext) -> Validation:
        claim = resource_claim(action)
        self.component.validated.append(len(context.pending))
        if isinstance(action, Unwind):
            context.pending.record(
                PendingChange(action.kind, REPO_POOL, action.line, -action.quantity)
            )
        return Validation.accept(claim)

    def accept(self, action: Action, context: StepContext) -> None:
        self.component.accepted.append(action)


def _sales(observation: Observation) -> Sequence[Action]:
    if observation.day != 2:
        return ()
    free = observation.quantity("T2", FREE)
    return (sell("T5", 1.0, REPO_POOL), sell("T2", free * 0.6), sell("T2", free * 0.6))


def test_claims_are_validated_jointly_and_changes_seen_in_order() -> None:
    opened = open_plain_funding()
    sales = _Sales()
    record = run(opened, [sales], RecordingPolicy(_sales))
    assert record.status is PathStatus.VALID
    day2 = [a for a in record.actions if a.day == 2]
    assert [a.accepted for a in day2] == [True, True, False]
    assert "jointly" in day2[2].reason
    assert [a.kind for a in sales.accepted] == ["unwind", "sell"]
    assert sales.validated == [0, 1, 1]
    assert len(sales.pending_seen) == 30 and set(sales.pending_seen) == {0}


def test_pending_changes_aggregate_by_location() -> None:
    changes = PendingChanges()
    changes.record(PendingChange("unwind", REPO_POOL, "T5", -1.0))
    changes.record(PendingChange("release_repo", REPO_POOL, "T5", -0.5))
    changes.record(PendingChange("release_repo", REPO_POOL, None, -0.2))
    changes.record(PendingChange("repay", REPO_POOL, None, 0.0, secured=-2.0))
    changes.record(PendingChange("release_standby", STANDBY_POOL, "T2", -1.0))
    assert changes.quantities(REPO_POOL) == {"T5": -1.5}
    assert changes.cash(REPO_POOL) == pytest.approx(-0.2)
    assert changes.secured(REPO_POOL) == -2.0
    assert len(changes.at(STANDBY_POOL)) == 1 and len(changes) == 5
    assert next(iter(changes)).kind == "unwind"
    with pytest.raises(Exception, match="PendingChange"):
        changes.record("x")  # type: ignore[arg-type]
    with pytest.raises(Exception, match="finite"):
        PendingChange("x", REPO_POOL, "T5", float("inf"))


def test_the_observation_carries_the_prior_close_nav() -> None:
    opened = open_plain_funding()
    policy = RecordingPolicy()
    run(opened, (), policy)
    history = opened.state.nav_history()
    for observation in policy.observations:
        assert observation.prior_close_nav == history[observation.day - 1]
    assert policy.observations[0].prior_close_nav == pytest.approx(100.0, abs=1e-9)
    assert policy.observations[0].as_record()["prior_close_nav"] == pytest.approx(100.0)
