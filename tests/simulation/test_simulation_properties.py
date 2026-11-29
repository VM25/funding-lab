"""Generated paths: the payment-and-failure rule against an independent model, and
determinism of the path record.

Plain setting: free cash is 10.00 and nothing but the injected obligations and inflows moves
it, whatever the market path does, so an independent model of the rule needs only the
injected amounts. The model is written from the settlement order itself (classes by rank;
variation margin larger amount first with ties by dealer identifier; the cash part of an
independent-amount deficit by dealer identifier; otherwise order of notification), not from
the engine's ordering function.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st
from simulation_testing import (
    DEALER_A,
    DEALER_B,
    Inflow,
    InjectingComponent,
    Pledge,
    RecordingPolicy,
    flat,
    independent_amount_cash,
    open_plain,
    open_reference,
    principal_repaid,
    repo_deficit_cash,
    repo_top_up,
    shifted,
    standby_deficit_cash,
    variation_margin,
)

from marginbound.institution.positions import EventPosition, Moment
from marginbound.market.state import MarketState
from marginbound.simulation import (
    HoldPolicy,
    Obligation,
    ObligationKind,
    ObligationStatus,
    Observation,
    PathRecord,
    PathStatus,
    RunOptions,
    run_path,
)

K = ObligationKind
SECURED = EventPosition.SECURED_FUNDING_PAYMENTS
CASH_DEADLINE = EventPosition.CASH_DEADLINE
OPENING_CASH = 10.0
PAYMENT_TOLERANCE = 1e-12
HORIZON = 30

RANK = {
    K.OVERNIGHT_REPO: 1,
    K.TERM_REPO: 3,
    K.REPO_DEFICIT_CASH: 9,
    K.STANDBY_DEFICIT_CASH: 10,
    K.INDEPENDENT_AMOUNT_DEFICIT_CASH: 11,
    K.VARIATION_MARGIN: 12,
}
"""Rank in the settlement order of the classes generated here."""
POSITION = {
    K.OVERNIGHT_REPO: SECURED,
    K.TERM_REPO: SECURED,
    K.REPO_DEFICIT_CASH: CASH_DEADLINE,
    K.STANDBY_DEFICIT_CASH: CASH_DEADLINE,
    K.INDEPENDENT_AMOUNT_DEFICIT_CASH: CASH_DEADLINE,
    K.VARIATION_MARGIN: CASH_DEADLINE,
}


def _build(
    identifier: str, day: int, kind: ObligationKind, dealer: str, amount: float
) -> Obligation:
    if kind is K.OVERNIGHT_REPO:
        return principal_repaid(identifier, day, "overnight", amount, kind)
    if kind is K.TERM_REPO:
        return principal_repaid(identifier, day, "term_1", amount, kind)
    if kind is K.REPO_DEFICIT_CASH:
        return repo_deficit_cash(identifier, day, amount)
    if kind is K.STANDBY_DEFICIT_CASH:
        return standby_deficit_cash(identifier, day, amount)
    if kind is K.INDEPENDENT_AMOUNT_DEFICIT_CASH:
        return independent_amount_cash(identifier, day, dealer, amount)
    return variation_margin(identifier, day, dealer, amount)


@dataclass(frozen=True, slots=True)
class _Expected:
    statuses: dict[str, ObligationStatus]
    failure: tuple[str, int, EventPosition, float, float] | None
    """Obligation, day, position, unmet amount and free cash at the failure."""
    final_cash: float


def _model(obligations: list[Obligation], inflows: list[Inflow]) -> _Expected:
    """The payment-and-failure rule applied by hand to cash obligations and inflows."""
    sequence = {o.identifier: i for i, o in enumerate(obligations)}
    by_id = {o.identifier: o for o in obligations}

    def key(o: Obligation) -> tuple[int, float, str, int]:
        amount = -o.amount if o.kind is K.VARIATION_MARGIN else 0.0
        dealer_keyed = o.kind in (K.VARIATION_MARGIN, K.INDEPENDENT_AMOUNT_DEFICIT_CASH)
        return (
            RANK[o.kind],
            amount,
            o.counterparty if dealer_keyed else "",
            sequence[o.identifier],
        )

    statuses = dict.fromkeys(sequence, ObligationStatus.OUTSTANDING)
    cash = OPENING_CASH
    for day in range(1, HORIZON + 1):
        cash += math.fsum(
            i.amount
            for i in inflows
            if i.day == day and i.position is EventPosition.SECURITIES_INFLOWS
        )
        for position in (SECURED, CASH_DEADLINE):
            due = sorted(
                (o for o in obligations if o.day == day and POSITION[o.kind] is position), key=key
            )
            for o in due:
                if o.amount - cash <= PAYMENT_TOLERANCE:
                    cash -= o.amount
                    statuses[o.identifier] = ObligationStatus.PAID
                    continue
                failure = (o.identifier, day, position, o.amount - cash, cash)
                statuses[o.identifier] = ObligationStatus.FAILED
                for other in obligations:
                    if (
                        other.day == day
                        and statuses[other.identifier] is ObligationStatus.OUTSTANDING
                    ):
                        statuses[other.identifier] = ObligationStatus.UNPAID
                notified = {i: s for i, s in statuses.items() if by_id[i].day <= day}
                return _Expected(notified, failure, cash)
        cash += math.fsum(i.amount for i in inflows if i.day == day and i.position is CASH_DEADLINE)
    return _Expected(statuses, None, cash)


DAYS = st.sampled_from([1, 2, 3, 10, 29, 30])
AMOUNTS = st.one_of(
    st.sampled_from([0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    st.floats(min_value=0.01, max_value=8.0, allow_nan=False, allow_infinity=False),
)
OBLIGATIONS = st.lists(
    st.tuples(DAYS, st.sampled_from(list(RANK)), st.sampled_from([DEALER_A, DEALER_B]), AMOUNTS),
    max_size=7,
)
INFLOWS = st.lists(
    st.tuples(
        DAYS,
        st.sampled_from([EventPosition.SECURITIES_INFLOWS, CASH_DEADLINE]),
        st.floats(min_value=0.01, max_value=1.0),
    ),
    max_size=2,
)
MOVES = st.lists(
    st.tuples(
        st.integers(min_value=1, max_value=HORIZON),
        st.floats(min_value=0.8, max_value=1.25),
        st.floats(min_value=0.0, max_value=0.02),
    ),
    max_size=3,
)


def _market_path(
    base: tuple[MarketState, ...], moves: list[tuple[int, float, float]]
) -> tuple[MarketState, ...]:
    path = base
    for first_day, factor, shift in moves:
        path = shifted(
            path, first_day, equity_factor=factor, node_shift=(shift,) * len(path[0].node_rates)
        )
    return path


@settings(max_examples=80, deadline=None)
@given(specs=OBLIGATIONS, inflow_specs=INFLOWS, moves=MOVES)
def test_the_failure_is_the_first_unpayable_obligation(
    specs: list[tuple[int, ObligationKind, str, float]],
    inflow_specs: list[tuple[int, EventPosition, float]],
    moves: list[tuple[int, float, float]],
) -> None:
    """Random admissible market paths and random cash obligations: either every obligation
    is paid and the path survives to day 30, or the recorded failure is the first obligation
    in settlement order that free cash cannot meet, with unmet amount equal to its amount
    less the free cash at its position; every later obligation that day is unpaid, the
    obligations of later days are never notified, and no free cash moves after it.
    Reconciliation runs every day with no violation."""
    obligations = [_build(f"o{i}", *spec) for i, spec in enumerate(specs)]
    inflows = [Inflow(day, position, amount, DEALER_B) for day, position, amount in inflow_specs]
    expected = _model(obligations, inflows)

    opened = open_plain()
    path = _market_path(flat(opened), moves)
    component = InjectingComponent([(o.day, o) for o in obligations], inflows)
    record = run_path(opened, path, HoldPolicy(), [component])

    assert record.reconciliation_violations == 0
    assert record.reconciliation_runs == HORIZON
    assert len(record.daily) == HORIZON
    assert record.error is None
    assert {r.obligation.identifier: r.status for r in record.obligations} == expected.statuses
    event("survives" if expected.failure is None else "fails")
    if expected.failure is None:
        assert record.status is PathStatus.VALID
        assert record.failure is None
        assert record.censored
        assert record.survival_days == HORIZON
        assert all(s is ObligationStatus.PAID for s in expected.statuses.values())
        assert record.day(HORIZON).free_cash == pytest.approx(expected.final_cash, abs=1e-9)
        return
    identifier, day, position, unmet, cash = expected.failure
    failure = record.failure
    assert failure is not None
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    assert (failure.obligation, failure.day, failure.position) == (identifier, day, position)
    assert failure.unmet_amount > 0.0
    assert failure.unmet_amount == pytest.approx(unmet, abs=1e-9)
    assert failure.free_cash == pytest.approx(cash, abs=1e-9)
    assert record.survival_days == day
    assert not record.censored
    moved = [
        entry
        for entry in opened.state.ledger.entries
        if entry.moment > Moment(day, position) and entry.free_cash_effect() != 0.0
    ]
    assert moved == []
    for daily in record.daily[day - 1 :]:
        assert daily.free_cash == failure.free_cash
        assert daily.post_failure is (daily.day > day)


def _scenario(opened_reference: bool) -> PathRecord:
    """A path with accepted and rejected actions, a securities delivery, paid obligations
    and a failure, with the event log kept."""
    opened = open_reference() if opened_reference else open_plain()
    component = InjectingComponent(
        [
            (2, repo_top_up("top_up", 2, 1.0)),
            (3, variation_margin("vm_a", 3, DEALER_A, 4.0)),
            (3, variation_margin("vm_b", 3, DEALER_B, 4.0)),
            (12, variation_margin("vm_large", 12, DEALER_A, 9.0)),
        ],
        [Inflow(3, CASH_DEADLINE, 0.5)],
    )

    def rule(observation: Observation) -> tuple[Pledge, ...]:
        if observation.day == 4:
            return (Pledge("T2", 1.0), Pledge("T2", 1e6))
        return ()

    path = shifted(flat(opened), 5, equity_factor=1.05)
    return run_path(opened, path, RecordingPolicy(rule), [component], RunOptions(event_log=True))


@pytest.mark.parametrize("reference", [False, True])
def test_identical_inputs_give_an_identical_path_record(reference: bool) -> None:
    """Two runs from fresh institutions and components on the same inputs export the same
    plain data, byte for byte as JSON."""
    first, second = _scenario(reference), _scenario(reference)
    assert first.status is PathStatus.LIQUIDITY_FAILURE
    assert first.failure is not None and first.failure.obligation == "vm_large"
    assert first.events is not None and len(first.events) > 0
    assert [a.accepted for a in first.actions] == [True, False]
    plain = first.as_record()
    assert plain == second.as_record()
    assert json.dumps(plain, sort_keys=True) == json.dumps(second.as_record(), sort_keys=True)
    assert json.loads(json.dumps(plain)) == plain
    assert first == second
