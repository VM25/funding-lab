"""Observation, action validation, required decisions and the absence of lookahead."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from simulation_testing import (
    DEALER_A,
    InjectingComponent,
    Pledge,
    RecordingPolicy,
    flat,
    open_plain,
    open_reference,
    shifted,
    variation_margin,
)

from marginbound.institution.inventory import FREE, REPO_POOL
from marginbound.simulation import (
    Action,
    ActionError,
    HoldPolicy,
    Observation,
    PathStatus,
    ResourceClaim,
    Validation,
    run_path,
)


@dataclass(frozen=True, slots=True)
class Unhandled(Action):
    """An action no component executes."""

    kind: ClassVar[str] = "unhandled"
    amount: float


def test_the_observation_holds_the_prior_close_and_todays_notifications() -> None:
    """Day 3 observes the close of day 2, today's notified obligation and the obligation
    notified on day 3 for day 4; nothing of the day-3 close."""
    opened = open_reference()
    path = flat(opened)
    component = InjectingComponent(
        [
            (3, variation_margin("vm_3", 3, DEALER_A, 1.0)),
            (3, variation_margin("vm_4", 4, DEALER_A, 2.0)),
        ]
    )
    policy = RecordingPolicy()
    run_path(opened, path, policy, [component])
    observation = policy.observations[2]
    assert observation.day == 3
    assert observation.date == opened.state.grid.date_of(3)
    assert observation.prior_close == path[2]
    assert [o.identifier for o in observation.obligations_notified] == ["vm_3", "vm_4"]
    assert [o.identifier for o in observation.obligations_outstanding] == ["vm_3", "vm_4"]
    assert observation.free_cash == 10.0
    assert observation.quantity("T5", REPO_POOL) > 0.0
    assert observation.terms == {"injector": {}}
    assert len(policy.observations) == 30
    assert observation.as_record()["day"] == 3


def test_an_action_must_be_concrete() -> None:
    with pytest.raises(ActionError):
        Action()
    with pytest.raises(ActionError):

        @dataclass(frozen=True, slots=True)
        class Kindless(Action):
            amount: float


def test_rejected_actions_are_recorded_and_omitted() -> None:
    """Plain setting, free T2 24.00 face. Day 2 proposals, in order:

    1. pledge 30 T2: more than the free quantity, rejected by the handler;
    2. unhandled: no component executes it, rejected;
    3. pledge 15 T2: accepted, uses 15 of the 24;
    4. pledge 10 T2: valid alone, but 15 + 10 = 25 > 24 jointly, rejected;
    5. pledge 9 T2: 15 + 9 = 24 <= 24, accepted.

    15 + 9 = 24 face moves to the repo pool; the path continues and stays valid."""
    opened = open_plain()

    def rule(observation: Observation) -> Sequence[Action]:
        if observation.day != 2:
            return ()
        return (
            Pledge("T2", 30.0),
            Unhandled(1.0),
            Pledge("T2", 15.0),
            Pledge("T2", 10.0),
            Pledge("T2", 9.0),
        )

    record = run_path(opened, flat(opened), RecordingPolicy(rule), [InjectingComponent()])
    assert record.status is PathStatus.VALID
    assert [(a.sequence, a.accepted) for a in record.actions] == [
        (0, False),
        (1, False),
        (2, True),
        (3, False),
        (4, True),
    ]
    reasons = [a.reason for a in record.actions]
    assert reasons[0] == "more than the free quantity"
    assert "no component executes unhandled" in reasons[1]
    assert "jointly" in reasons[3]
    assert record.actions[2].action == {"kind": "pledge", "line": "T2", "quantity": 15.0}
    inventory = opened.state.inventory
    assert inventory.at("T2", REPO_POOL) == pytest.approx(24.0, abs=1e-12)
    assert inventory.at("T2", FREE) == pytest.approx(0.0, abs=1e-12)
    assert len(record.daily) == 30


def test_a_required_decision_without_a_valid_action_is_an_optimiser_error() -> None:
    """A pledge decision is required on day 3. The hold policy proposes nothing, and a
    policy whose only pledge is rejected proposes nothing valid: both give the path
    optimiser_error, a non-financial status with no failure record and no survival time.
    A valid pledge meets the requirement and the path continues."""
    required = [(3, frozenset({Pledge.kind}))]
    for policy in (HoldPolicy(), RecordingPolicy(lambda o: (Pledge("T2", 99.0),))):
        opened = open_plain()
        record = run_path(opened, flat(opened), policy, [InjectingComponent(required=required)])
        assert record.status is PathStatus.OPTIMISER_ERROR
        assert not record.status.is_financial
        assert record.failure is None
        assert record.survival_days is None
        assert record.error is not None
        assert record.error.day == 3
        assert "test decision" in record.error.message
        assert len(record.daily) == 2

    opened = open_plain()
    policy = RecordingPolicy(lambda o: (Pledge("T2", 1.0),) if o.day == 3 else ())
    record = run_path(opened, flat(opened), policy, [InjectingComponent(required=required)])
    assert record.status is PathStatus.VALID


def test_a_malformed_proposal_is_an_optimiser_error() -> None:
    class Broken:
        def decide(self, observation: Observation) -> Sequence[Action]:
            return ("not an action",)  # type: ignore[return-value]

    opened = open_plain()
    record = run_path(opened, flat(opened), Broken())
    assert record.status is PathStatus.OPTIMISER_ERROR
    assert record.error is not None
    assert record.error.day == 1


def test_resource_claims_and_validations_are_checked() -> None:
    with pytest.raises(ActionError):
        ResourceClaim(cash=-1.0)
    with pytest.raises(ActionError):
        ResourceClaim(securities=(("T2", FREE, float("nan")),))
    with pytest.raises(ActionError):
        Validation(False, "")
    with pytest.raises(ActionError):
        Validation(True, "reason")
    assert Validation.reject("no").reason == "no"
    assert Validation.accept().claim == ResourceClaim()


def _pledge_rule(observation: Observation) -> Sequence[Action]:
    """A decision that depends on the prior close: pledge a small quantity of T2 scaled by
    the index and the 5-year node."""
    size = 0.01 * observation.prior_close.equity_index / 100.0
    size *= 1.0 + observation.prior_close.node_rates[5]
    return (Pledge("T2", size),)


@settings(max_examples=25, deadline=None)
@given(
    first_changed=st.integers(min_value=1, max_value=30),
    equity_factor=st.floats(min_value=0.8, max_value=1.25).filter(lambda f: abs(f - 1.0) > 1e-6),
    node_shift=st.floats(min_value=-0.01, max_value=0.01),
)
def test_no_lookahead(first_changed: int, equity_factor: float, node_shift: float) -> None:
    """Two market paths that agree up to the close of day t - 1 and differ from the close of
    day t give identical observations and decisions on days 1 to t. As a positive control,
    the observation of day t + 1, which sees the close of day t, differs."""
    base_opened = open_reference()
    base = flat(base_opened)
    moved = shifted(
        base,
        first_changed,
        equity_factor=equity_factor,
        node_shift=(node_shift,) * len(base[0].node_rates),
    )
    first, second = RecordingPolicy(_pledge_rule), RecordingPolicy(_pledge_rule)
    run_path(base_opened, base, first, [InjectingComponent()])
    other = open_reference()
    run_path(other, moved, second, [InjectingComponent()])
    t = first_changed
    assert first.observations[:t] == second.observations[:t]
    assert first.decisions[:t] == second.decisions[:t]
    assert [o.as_record() for o in first.observations[:t]] == [
        o.as_record() for o in second.observations[:t]
    ]
    if t < 30:
        assert first.observations[t] != second.observations[t]
        assert first.decisions[t] != second.decisions[t]
