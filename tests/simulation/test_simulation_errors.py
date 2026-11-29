"""Non-financial statuses: typed errors, invalid inputs and the engine's own guards."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import pytest
from simulation_testing import (
    DEALER_A,
    LENDER,
    TOLERANCE,
    Inflow,
    InjectingComponent,
    Pledge,
    PledgeHandler,
    RecordingPolicy,
    flat,
    open_plain,
    repo_top_up,
    variation_margin,
)

from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL, Location, custodian
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.simulation import (
    Action,
    ActionHandler,
    Component,
    ComputationalError,
    HoldPolicy,
    InvalidInputError,
    Obligation,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
    Observation,
    OptimiserError,
    PathStatus,
    SecuritiesHandler,
    SimulationError,
    StepContext,
    Validation,
    run_path,
)


def test_a_typed_computational_error_is_not_a_failure() -> None:
    """The component cannot compute its notifications on day 3: status computational_error,
    the error recorded with its day and position, no failure record, no survival time, and
    the records of days 1 and 2 kept."""
    opened = open_plain()
    component = InjectingComponent(raise_at=(3, "notifications"))
    record = run_path(opened, flat(opened), HoldPolicy(), [component])
    assert record.status is PathStatus.COMPUTATIONAL_ERROR
    assert record.failure is None
    assert record.survival_days is None
    assert not record.censored
    assert record.error is not None
    assert record.error.error_type == "ComputationalError"
    assert (record.error.day, record.error.position) == (3, EventPosition.NOTIFICATIONS)
    assert [daily.day for daily in record.daily] == [1, 2]
    assert opened.state.liquidity_failure is None
    assert record.reconciliation_violations == 0


class _LatePoster(Component):
    """Posts an entry dated at the cash deadline while the engine is at 6a."""

    def securities_inflows(self, context: StepContext) -> None:
        context.state.ledger.post(
            Entry(
                day=context.day,
                position=EventPosition.CASH_DEADLINE,
                category=EntryCategory.VARIATION_MARGIN_RECEIVED,
                debit=FREE_CASH,
                credit=Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A),
                amount=1.0,
            )
        )


class _MovingAfterFailure(Component):
    """Moves securities while marking after a failure."""

    def mark(self, context: StepContext) -> None:
        context.state.inventory.move(
            context.day, context.position, "T2", 1.0, FREE, REPO_POOL, "not permitted"
        )


class _PostingThroughContext(Component):
    """Posts a cash entry through the context at a position other than its own."""

    def draws(self, context: StepContext) -> None:
        context.post(
            [
                Entry(
                    day=context.day,
                    position=EventPosition.SECURITIES_INFLOWS,
                    category=EntryCategory.VARIATION_MARGIN_RECEIVED,
                    debit=FREE_CASH,
                    credit=Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A),
                    amount=1.0,
                )
            ]
        )


@pytest.mark.parametrize(
    ("components", "day"),
    [
        ([_LatePoster("late")], 1),
        ([_PostingThroughContext("context")], 1),
        (
            [
                InjectingComponent([(2, variation_margin("vm", 2, DEALER_A, 20.0))]),
                _MovingAfterFailure("mover"),
            ],
            3,
        ),
    ],
)
def test_the_engine_refuses_work_outside_its_moment(components: list[Component], day: int) -> None:
    """An entry dated at another position, and an inventory operation while marking on day
    3 after the failure at day 2's cash deadline, end the path with computational_error."""
    opened = open_plain()
    record = run_path(opened, flat(opened), HoldPolicy(), components)
    assert record.status is PathStatus.COMPUTATIONAL_ERROR
    assert record.error is not None
    assert record.error.error_type == "ContextError"
    assert record.error.day == day


def test_invalid_inputs_give_invalid_input() -> None:
    opened = open_plain()
    path = flat(opened)
    cases = {
        "short path": path[:10],
        "wrong date": (*path[:5], dataclasses.replace(path[5], day=6), *path[6:]),
        "other opening": (dataclasses.replace(path[0], equity_index=101.0), *path[1:]),
    }
    for name, market_path in cases.items():
        record = run_path(open_plain(), market_path, HoldPolicy())
        assert record.status is PathStatus.INVALID_INPUT, name
        assert record.daily == ()
    twins = [InjectingComponent(), InjectingComponent()]
    assert run_path(open_plain(), path, HoldPolicy(), twins).status is PathStatus.INVALID_INPUT
    run_path(opened, path, HoldPolicy())
    again = run_path(opened, path, HoldPolicy())
    assert again.status is PathStatus.INVALID_INPUT
    assert again.error is not None
    assert "freshly opened" in again.error.message
    with pytest.raises(InvalidInputError):
        run_path(opened.state, path, HoldPolicy())  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        Component(" ")


class _RaisingPolicy:
    """A policy that cannot compute its decision on day 4."""

    def __init__(self, error: SimulationError) -> None:
        self.error = error

    def decide(self, observation: Observation) -> Sequence[Action]:
        if observation.day == 4:
            raise self.error
        return ()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ComputationalError("covariance not positive definite"), PathStatus.COMPUTATIONAL_ERROR),
        (OptimiserError("solve failed its residual checks"), PathStatus.OPTIMISER_ERROR),
    ],
)
def test_a_typed_policy_error_gives_its_status(error: SimulationError, status: PathStatus) -> None:
    """A variation margin of 20.00 is due on day 5, which would fail against 10.00; the
    policy fails on day 4 first, so the path has the policy's status, no failure record and
    the records of days 1 to 3."""
    opened = open_plain()
    component = InjectingComponent([(5, variation_margin("vm", 5, DEALER_A, 20.0))])
    record = run_path(opened, flat(opened), _RaisingPolicy(error), [component])
    assert record.status is status
    assert record.failure is None
    assert record.survival_days is None
    assert record.error is not None
    assert record.error.error_type == type(error).__name__
    assert (record.error.day, record.error.position) == (4, EventPosition.DECISION)
    assert [daily.day for daily in record.daily] == [1, 2, 3]
    assert opened.state.liquidity_failure is None


class _FailingPledges(PledgeHandler):
    """A pledge handler whose validation cannot be computed."""

    def validate(self, action: Action, context: StepContext) -> Validation:
        raise ComputationalError("eligibility schedule cannot be evaluated")


class _FailingHandlerComponent(InjectingComponent):
    def action_handlers(self) -> dict[str, ActionHandler]:
        return {Pledge.kind: _FailingPledges()}


class _Delivery:
    """A repo-pool delivery whose deliverable value is fixed or cannot be computed."""

    def __init__(self, value: float | None) -> None:
        self.value = value

    def deliverable(self, obligation: Obligation, context: StepContext) -> float:
        if self.value is None:
            raise ComputationalError("haircut schedule cannot be evaluated")
        return self.value

    def deliver(self, obligation: Obligation, context: StepContext) -> None:
        raise ComputationalError("delivery is not reached in these cases")


class _DeliveryComponent(InjectingComponent):
    def __init__(self, obligations: list[tuple[int, Obligation]], value: float | None) -> None:
        super().__init__(obligations)
        self.value = value

    def securities_handlers(self) -> dict[ObligationKind, SecuritiesHandler]:
        return {ObligationKind.REPO_POOL_TOP_UP: _Delivery(self.value)}


class _NoDeliveryComponent(InjectingComponent):
    def securities_handlers(self) -> dict[ObligationKind, SecuritiesHandler]:
        return {}


def test_a_handler_error_is_computational_not_a_failure() -> None:
    """An action handler that cannot validate on day 2, a securities handler that cannot
    value the deliverable, one that reports a non-finite value, and a securities obligation
    with no handler: each gives computational_error on day 2 with no failure record, although
    in the last three cases the top-up of 30.00 exceeds the free eligible inventory."""
    top_up = [(2, repo_top_up("top_up", 2, 30.0))]
    cases: list[tuple[Component, RecordingPolicy, EventPosition]] = [
        (
            _FailingHandlerComponent(),
            RecordingPolicy(lambda o: (Pledge("T2", 1.0),) if o.day == 2 else ()),
            EventPosition.DECISION,
        ),
        (_DeliveryComponent(top_up, None), RecordingPolicy(), EventPosition.SECURITIES_TOP_UPS),
        (
            _DeliveryComponent(top_up, float("nan")),
            RecordingPolicy(),
            EventPosition.SECURITIES_TOP_UPS,
        ),
        (_NoDeliveryComponent(top_up), RecordingPolicy(), EventPosition.SECURITIES_TOP_UPS),
    ]
    for component, policy, position in cases:
        opened = open_plain()
        record = run_path(opened, flat(opened), policy, [component])
        assert record.status is PathStatus.COMPUTATIONAL_ERROR
        assert record.failure is None
        assert record.error is not None
        assert (record.error.day, record.error.position) == (2, position)
        assert opened.state.liquidity_failure is None
        statuses = {r.obligation.identifier: r.status for r in record.obligations}
        assert ObligationStatus.FAILED not in statuses.values()


def test_a_domain_error_in_a_component_is_computational() -> None:
    """A component that builds an invalid account on day 6 raises the ledger's own typed
    error; the path is computational_error with no failure."""

    class _BadAccount(Component):
        def close(self, context: StepContext) -> None:
            if context.day == 6:
                Account(AccountType.VARIATION_MARGIN_POSTED)

    opened = open_plain()
    record = run_path(opened, flat(opened), HoldPolicy(), [_BadAccount("bad")])
    assert record.status is PathStatus.COMPUTATIONAL_ERROR
    assert record.failure is None
    assert record.error is not None
    assert record.error.error_type == "AccountError"
    assert (record.error.day, record.error.position) == (6, EventPosition.CLOSE)


class _InflowAtHook(InjectingComponent):
    """Posts 3.00 of variation margin received into free cash from one hook on day 2."""

    def __init__(self, obligations: list[tuple[int, Obligation]], hook: str) -> None:
        super().__init__(obligations)
        self.hook = hook

    def _inflow(self, context: StepContext) -> None:
        if context.day == 2:
            context.post(
                [
                    Entry(
                        day=context.day,
                        position=context.position,
                        category=EntryCategory.VARIATION_MARGIN_RECEIVED,
                        debit=FREE_CASH,
                        credit=Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A),
                        amount=3.0,
                        contract="test_inflow",
                    )
                ]
            )

    def securities_deadline(self, context: StepContext) -> None:
        super().securities_deadline(context)
        if self.hook == "securities_deadline":
            self._inflow(context)

    def close(self, context: StepContext) -> None:
        super().close(context)
        if self.hook == "close":
            self._inflow(context)


class _DeliveryWithCash:
    """Delivers free T2 at the prior-close mark and posts 3.00 of cash received with it."""

    def __init__(self, destination: Location) -> None:
        self.destination = destination

    def deliverable(self, obligation: Obligation, context: StepContext) -> float:
        unit = context.state.line_mark("T2").dirty_per_unit
        return context.state.inventory.free("T2") * unit

    def deliver(self, obligation: Obligation, context: StepContext) -> None:
        unit = context.state.line_mark("T2").dirty_per_unit
        context.state.inventory.move(
            context.day,
            context.position,
            "T2",
            obligation.amount / unit,
            FREE,
            self.destination,
            "test delivery",
        )
        context.post(
            [
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.VARIATION_MARGIN_RECEIVED,
                    debit=FREE_CASH,
                    credit=Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A),
                    amount=3.0,
                    contract="test_inflow",
                )
            ]
        )


class _CashDeliveryComponent(InjectingComponent):
    def __init__(self, obligations: list[tuple[int, Obligation]], kind: ObligationKind) -> None:
        super().__init__(obligations)
        self.kind = kind

    def securities_handlers(self) -> dict[ObligationKind, SecuritiesHandler]:
        destination = (
            REPO_POOL if self.kind is ObligationKind.REPO_POOL_TOP_UP else custodian(DEALER_A)
        )
        return {self.kind: _DeliveryWithCash(destination)}


def _delivery(kind: ObligationKind) -> Obligation:
    return Obligation(
        identifier="delivery",
        day=2,
        kind=kind,
        counterparty=LENDER if kind is ObligationKind.REPO_POOL_TOP_UP else DEALER_A,
        amount=1.0,
        form=ObligationForm.SECURITIES,
        contract="test_delivery",
    )


VARIATION_MARGIN_DUE = (2, variation_margin("vm", 2, DEALER_A, 12.0))


@pytest.mark.parametrize(
    ("component", "position"),
    [
        (
            _CashDeliveryComponent(
                [VARIATION_MARGIN_DUE, (2, _delivery(ObligationKind.REPO_POOL_TOP_UP))],
                ObligationKind.REPO_POOL_TOP_UP,
            ),
            EventPosition.SECURITIES_TOP_UPS,
        ),
        (
            _CashDeliveryComponent(
                [VARIATION_MARGIN_DUE, (2, _delivery(ObligationKind.INDEPENDENT_AMOUNT_DELIVERY))],
                ObligationKind.INDEPENDENT_AMOUNT_DELIVERY,
            ),
            EventPosition.INDEPENDENT_AMOUNT_DELIVERIES,
        ),
        (
            _InflowAtHook([VARIATION_MARGIN_DUE], "securities_deadline"),
            EventPosition.SECURITIES_DEADLINE,
        ),
        (_InflowAtHook([VARIATION_MARGIN_DUE], "close"), EventPosition.CLOSE),
    ],
    ids=["6d", "6e", "7", "8"],
)
def test_no_inflow_between_the_draws_and_the_cash_deadline(
    component: Component, position: EventPosition
) -> None:
    """Variation margin of 12.00 is due at the cash deadline on day 2 against free cash of
    10.00. Cash of 3.00 brought in at 6d or 6e by a securities delivery, at the securities
    deadline or at the close cannot fund it: the engine refuses the entry with a context
    error at that position, and no failure or payment is recorded. (Only the engine posts
    at 6c, and only cash outflows.)"""
    opened = open_plain()
    record = run_path(opened, flat(opened), HoldPolicy(), [component])
    assert record.status is PathStatus.COMPUTATIONAL_ERROR
    assert record.failure is None
    assert record.error is not None
    assert record.error.error_type == "ContextError"
    assert (record.error.day, record.error.position) == (2, position)
    assert opened.state.liquidity_failure is None
    assert opened.state.free_cash() == pytest.approx(13.0, abs=TOLERANCE)


def test_the_same_inflow_at_the_cash_receipts_does_not_fund_the_deadline() -> None:
    """The 3.00 received at the cash deadline arrives after the payments: the variation
    margin of 12.00 fails with 2.00 unmet against free cash of 10.00."""
    opened = open_plain()
    component = InjectingComponent(
        [VARIATION_MARGIN_DUE], [Inflow(2, EventPosition.CASH_DEADLINE, 3.0)]
    )
    record = run_path(opened, flat(opened), HoldPolicy(), [component])
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    assert record.failure is not None
    assert record.failure.obligation == "vm"
    assert record.failure.unmet_amount == pytest.approx(2.0, abs=TOLERANCE)
    assert record.failure.free_cash == pytest.approx(10.0, abs=TOLERANCE)
