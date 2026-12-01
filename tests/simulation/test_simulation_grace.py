"""Grace sensitivity of the payment rule: hand-calculated cases in the plain setting.

Free cash is 10.00 on the flat path. A grace period of one business day is granted by
dealer B's agreement unless stated; its classes are variation margin, independent amount
and close-out amounts owed to dealer B. Injected payments are NAV-neutral.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest
from simulation_testing import (
    DEALER_A,
    DEALER_B,
    LENDER,
    TOLERANCE,
    Inflow,
    InjectingComponent,
    flat,
    plain_parameters,
    reference_config,
    repo_deficit_cash,
    variation_margin,
)

from marginbound.config.schema import FundConfig
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import FREE, custodian
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.opening import OpenedInstitution, open_institution
from marginbound.institution.positions import EventPosition, Moment
from marginbound.simulation import (
    Component,
    HoldPolicy,
    Obligation,
    ObligationBook,
    ObligationError,
    ObligationForm,
    ObligationKind,
    ObligationRecord,
    ObligationStatus,
    Observation,
    PathRecord,
    PathStatus,
    Policy,
    RunOptions,
    SecuritiesHandler,
    SettlementLeg,
    StepContext,
    run_path,
)
from marginbound.simulation.engine import grace_periods

CASH_DEADLINE = EventPosition.CASH_DEADLINE
DELIVERIES = EventPosition.INDEPENDENT_AMOUNT_DELIVERIES


def _config(updates: Mapping[str, int]) -> FundConfig:
    data = json.loads(json.dumps(reference_config().model_dump(mode="json")))
    for index, days in updates.items():
        data["agreements"][int(index)]["termination"]["grace_period_days"] = days
    return FundConfig.model_validate(data)


def _open(updates: Mapping[str, int] | None = None) -> OpenedInstitution:
    return open_institution(_config({"1": 1} if updates is None else updates), plain_parameters())


def _run(
    opened: OpenedInstitution, *components: Component, policy: Policy | None = None
) -> PathRecord:
    return run_path(
        opened,
        flat(opened),
        HoldPolicy() if policy is None else policy,
        components,
        RunOptions(event_log=True),
    )


def _items(record: PathRecord) -> dict[str, ObligationRecord]:
    return {item.obligation.identifier: item for item in record.obligations}


def _collateral_interest(identifier: str, day: int, dealer: str, amount: float) -> Obligation:
    return Obligation(
        identifier=identifier,
        day=day,
        kind=ObligationKind.COLLATERAL_INTEREST,
        counterparty=dealer,
        amount=amount,
        form=ObligationForm.CASH,
        contract="test_collateral_interest",
        settlement=(
            SettlementLeg(
                EntryCategory.VARIATION_MARGIN_POSTED,
                Account(AccountType.VARIATION_MARGIN_POSTED, dealer),
                amount,
            ),
        ),
    )


def test_grace_periods_from_the_agreements() -> None:
    assert grace_periods(reference_config()) == {}
    periods = grace_periods(_config({"1": 1}))
    assert periods == {
        (DEALER_B, ObligationKind.VARIATION_MARGIN): 1,
        (DEALER_B, ObligationKind.INDEPENDENT_AMOUNT_DELIVERY): 1,
        (DEALER_B, ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH): 1,
        (DEALER_B, ObligationKind.CLOSE_OUT): 1,
    }


def test_overdue_payment_is_cured_on_the_next_business_day() -> None:
    """Day 2, cash 10.00: variation margin 8.00 to A (paid, 2.00 left), 4.00 to B (unmet
    2.00: overdue, not the failure), collateral interest 1.00 to A later at the same
    deadline (paid: 1.00 left). Day 3: 3.00 arrives at the securities window; at the cash
    deadline the overdue 4.00 is paid in full from 4.00: cured. The settlement entries are
    posted on day 3."""
    opened = _open()
    injector = InjectingComponent(
        [
            (2, variation_margin("vm_a", 2, DEALER_A, 8.00)),
            (2, variation_margin("vm_b", 2, DEALER_B, 4.00)),
            (2, _collateral_interest("ci_a", 2, DEALER_A, 1.00)),
        ],
        [Inflow(3, EventPosition.SECURITIES_INFLOWS, 3.00, "dealer_c")],
    )
    record = _run(opened, injector)
    assert record.status is PathStatus.VALID
    items = _items(record)
    vm_b = items["vm_b"]
    assert vm_b.status is ObligationStatus.PAID
    assert vm_b.overdue == Moment(2, CASH_DEADLINE)
    assert vm_b.resolved == Moment(3, CASH_DEADLINE)
    assert items["ci_a"].status is ObligationStatus.PAID
    assert record.day(2).free_cash == pytest.approx(1.00, abs=TOLERANCE)
    assert record.day(2).obligations_overdue == ("vm_b",)
    assert record.day(3).obligations_overdue == ()
    assert record.day(3).free_cash == pytest.approx(0.00, abs=TOLERANCE)
    entries = [e for e in opened.state.ledger.entries if e.memo.endswith("vm_b")]
    assert [(e.day, e.position, e.amount) for e in entries] == [(3, CASH_DEADLINE, 4.00)]
    overdue = [e for e in record.events or () if e.event == "obligation_overdue"]
    assert [(e.day, e.detail["obligation"]) for e in overdue] == [(2, "vm_b")]
    assert [e.detail["unmet_amount"] for e in overdue] == pytest.approx([2.00])


def test_uncured_payment_is_the_failure_at_its_original_deadline() -> None:
    """Without the inflow the 4.00 is still unmet on day 3 against 1.00: the failure is
    recorded at the day-2 cash deadline, its grace ending on day 3. It is measured there:
    2.00 unmet against the 2.00 of free cash left after A's 8.00; at the end of the grace
    period 3.00 unmet against 1.00 is kept beside it. Survival 2 days; day 3 stops at the
    cash deadline."""
    opened = _open()
    injector = InjectingComponent(
        [
            (2, variation_margin("vm_a", 2, DEALER_A, 8.00)),
            (2, variation_margin("vm_b", 2, DEALER_B, 4.00)),
            (2, _collateral_interest("ci_a", 2, DEALER_A, 1.00)),
            (3, variation_margin("vm_a3", 3, DEALER_A, 0.50)),
        ]
    )
    record = _run(opened, injector)
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.position, failure.obligation) == (2, CASH_DEADLINE, "vm_b")
    assert failure.grace_expiry_day == 3
    assert failure.unmet_amount == pytest.approx(2.00, abs=TOLERANCE)
    assert failure.free_cash == pytest.approx(2.00, abs=TOLERANCE)
    assert failure.expiry_unmet_amount == pytest.approx(3.00, abs=TOLERANCE)
    assert failure.expiry_free_cash == pytest.approx(1.00, abs=TOLERANCE)
    assert failure.nav == pytest.approx(failure.expiry_nav, abs=TOLERANCE)
    assert record.survival_days == 2
    assert opened.state.liquidity_failure is not None
    assert opened.state.liquidity_failure.day == 2
    items = _items(record)
    assert items["vm_b"].status is ObligationStatus.FAILED
    assert items["vm_a3"].status is ObligationStatus.UNPAID
    assert (record.day(2).failure_day, record.day(3).failure_day) == (False, True)
    assert record.day(4).post_failure


def test_failure_later_at_the_deadline_leaves_the_overdue_payment_unpaid() -> None:
    """Day 2, cash 10.00: variation margin 8.00 to A (paid, 2.00 left), 4.00 to B (unmet
    2.00: overdue), then collateral interest 3.00 to B at the same deadline, a class with
    no grace: unmet 1.00 against 2.00, the liquidity failure. The overdue 4.00 cannot be
    cured after the failure; it is recorded unpaid at the day-2 cash deadline, the moment
    it became overdue. Survival 2 days; day 3 is post-failure."""
    opened = _open()
    injector = InjectingComponent(
        [
            (2, variation_margin("vm_a", 2, DEALER_A, 8.00)),
            (2, variation_margin("vm_b", 2, DEALER_B, 4.00)),
            (2, _collateral_interest("ci_b", 2, DEALER_B, 3.00)),
            (3, variation_margin("vm_b3", 3, DEALER_B, 0.50)),
        ]
    )
    record = _run(opened, injector)
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    assert record.error is None
    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.position, failure.obligation) == (2, CASH_DEADLINE, "ci_b")
    assert failure.kind is ObligationKind.COLLATERAL_INTEREST
    assert failure.grace_expiry_day is None
    assert failure.amount == pytest.approx(3.00, abs=TOLERANCE)
    assert failure.unmet_amount == pytest.approx(1.00, abs=TOLERANCE)
    assert failure.free_cash == pytest.approx(2.00, abs=TOLERANCE)
    assert record.survival_days == 2
    items = _items(record)
    assert items["vm_a"].status is ObligationStatus.PAID
    vm_b = items["vm_b"]
    assert (vm_b.status, vm_b.overdue, vm_b.resolved) == (
        ObligationStatus.UNPAID,
        Moment(2, CASH_DEADLINE),
        Moment(2, CASH_DEADLINE),
    )
    assert items["ci_b"].status is ObligationStatus.FAILED
    assert "vm_b3" not in items
    day_2 = record.day(2)
    assert day_2.failure_day
    assert day_2.free_cash == pytest.approx(2.00, abs=TOLERANCE)
    assert day_2.obligations_paid == ("vm_a",)
    assert set(day_2.obligations_unpaid) == {"vm_b", "ci_b"}
    assert day_2.obligations_overdue == ()
    assert record.day(3).post_failure
    judged = ("obligation_paid", "obligation_overdue", "liquidity_failure", "obligation_unpaid")
    events = [
        (e.event, e.detail["obligation"])
        for e in record.events or ()
        if e.day == 2 and e.event in judged
    ]
    assert events == [
        ("obligation_paid", "vm_a"),
        ("obligation_overdue", "vm_b"),
        ("liquidity_failure", "ci_b"),
        ("obligation_unpaid", "vm_b"),
    ]


def test_overdue_is_judged_before_its_class_and_after_earlier_classes() -> None:
    """Day 3 with 5.00 of cash: a repo deficit of 1.00 (rank 9) is paid first, then the
    overdue 4.00 to B (rank 12, due day 2) is cured, then day 3's own 0.50 to B finds no
    cash and becomes overdue in turn."""
    opened = _open({"1": 2})
    injector = InjectingComponent(
        [
            (2, variation_margin("vm_a", 2, DEALER_A, 8.00)),
            (2, variation_margin("vm_b", 2, DEALER_B, 4.00)),
            (3, variation_margin("vm_b3", 3, DEALER_B, 0.50)),
            (3, repo_deficit_cash("deficit", 3, 1.00)),
        ],
        [
            Inflow(3, EventPosition.SECURITIES_INFLOWS, 3.00, "dealer_c"),
            Inflow(4, EventPosition.SECURITIES_INFLOWS, 1.00, "dealer_c"),
        ],
    )
    record = _run(opened, injector)
    assert record.status is PathStatus.VALID
    items = _items(record)
    assert items["vm_b"].resolved == Moment(3, CASH_DEADLINE)
    assert items["vm_b3"].overdue == Moment(3, CASH_DEADLINE)
    assert items["vm_b3"].resolved == Moment(4, CASH_DEADLINE)
    paid = [
        e.detail["obligation"]
        for e in record.events or ()
        if e.event == "obligation_paid" and e.day == 3
    ]
    assert paid == ["deficit", "vm_b"]


def test_secured_funding_and_other_dealers_have_no_grace() -> None:
    opened = _open()
    injector = InjectingComponent([(2, repo_deficit_cash("deficit", 2, 11.00))])
    record = _run(opened, injector)
    assert record.failure is not None
    assert (record.failure.obligation, record.failure.grace_expiry_day) == ("deficit", None)
    assert record.failure.counterparty == LENDER
    opened = _open()
    injector = InjectingComponent([(2, variation_margin("vm_a", 2, DEALER_A, 11.00))])
    record = _run(opened, injector)
    assert record.failure is not None and record.failure.day == 2
    assert record.failure.grace_expiry_day is None


def test_without_grace_the_rule_is_unchanged() -> None:
    opened = open_institution(reference_config(), plain_parameters())
    injector = InjectingComponent(
        [
            (2, variation_margin("vm_a", 2, DEALER_A, 8.00)),
            (2, variation_margin("vm_b", 2, DEALER_B, 4.00)),
        ]
    )
    record = _run(opened, injector)
    assert record.failure is not None
    assert (record.failure.day, record.failure.obligation) == (2, "vm_b")
    assert record.failure.unmet_amount == pytest.approx(2.00, abs=TOLERANCE)
    assert record.failure.grace_expiry_day is None
    assert record.day(2).failure_day
    assert all(not daily.obligations_overdue for daily in record.daily)


class _Delivery(SecuritiesHandler):
    """Delivers independent amount in free T2 at the prior-close mark (100 per unit)."""

    def deliverable(self, obligation: Obligation, context: StepContext) -> float:
        return context.state.inventory.free("T2") * context.state.line_mark("T2").dirty_per_unit

    def deliver(self, obligation: Obligation, context: StepContext) -> None:
        unit = context.state.line_mark("T2").dirty_per_unit
        context.state.inventory.move(
            context.day,
            context.position,
            "T2",
            obligation.amount / unit,
            FREE,
            custodian(obligation.counterparty),
            "test delivery",
        )


class _Deliveries(Component):
    def __init__(self, obligations: list[Obligation]) -> None:
        super().__init__("deliveries")
        self.obligations = obligations

    def notifications(self, context: StepContext) -> None:
        for obligation in self.obligations:
            if obligation.day == context.day:
                context.add_obligation(obligation)

    def securities_handlers(self) -> dict[ObligationKind, SecuritiesHandler]:
        return {ObligationKind.INDEPENDENT_AMOUNT_DELIVERY: _Delivery()}


def _delivery(identifier: str, day: int, value: float) -> Obligation:
    return Obligation(
        identifier=identifier,
        day=day,
        kind=ObligationKind.INDEPENDENT_AMOUNT_DELIVERY,
        counterparty=DEALER_B,
        amount=value,
        form=ObligationForm.SECURITIES,
        contract="test_independent_amount",
    )


def test_overdue_delivery_in_the_securities_window() -> None:
    """A delivery of 30.00 against 24.00 of free T2 at 6e on day 2 is overdue: the close
    and the cash deadline of day 2 still execute (a 1.00 margin payment is paid). On day 3
    it is still short: the failure is recorded at 6e of day 2 with 6.00 unmet, and day 3
    stops in the securities window."""
    opened = _open()
    injector = InjectingComponent(
        [
            (2, variation_margin("vm_a", 2, DEALER_A, 1.00)),
            (3, variation_margin("vm_a3", 3, DEALER_A, 1.00)),
        ]
    )
    record = _run(opened, _Deliveries([_delivery("ia_b", 2, 30.00)]), injector)
    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.position, failure.obligation) == (2, DELIVERIES, "ia_b")
    assert failure.unmet_amount == pytest.approx(6.00, abs=TOLERANCE)
    assert failure.grace_expiry_day == 3
    items = _items(record)
    assert items["vm_a"].status is ObligationStatus.PAID
    assert items["vm_a3"].status is ObligationStatus.UNPAID


def test_observation_lists_overdue_obligations() -> None:
    seen: list[tuple[str, ...]] = []

    class Watching(HoldPolicy):
        def decide(self, observation: Observation) -> tuple[()]:
            seen.append(tuple(o.identifier for o in observation.obligations_outstanding))
            return ()

    opened = _open()
    injector = InjectingComponent(
        [(2, variation_margin("vm_b", 2, DEALER_B, 11.00))],
        [Inflow(3, EventPosition.SECURITIES_INFLOWS, 1.00, "dealer_c")],
    )
    record = _run(opened, injector, policy=Watching())
    assert record.status is PathStatus.VALID
    assert seen[2] == ("vm_b",)
    assert seen[3] == ()


def test_book_rules_for_overdue_obligations() -> None:
    book = ObligationBook()
    obligation = variation_margin("vm_b", 2, DEALER_B, 1.00)
    book.add(obligation, Moment(2, EventPosition.NOTIFICATIONS))
    with pytest.raises(ObligationError):
        book.mark_overdue("vm_b", Moment(2, EventPosition.CLOSE))
    book.mark_overdue("vm_b", Moment(2, CASH_DEADLINE))
    assert book.status("vm_b") is ObligationStatus.OVERDUE
    assert book.judged_at(2, CASH_DEADLINE) == ()
    assert book.judged_at(3, CASH_DEADLINE) == (obligation,)
    assert book.known_outstanding() == (obligation,)
    with pytest.raises(ObligationError):
        book.mark_paid("vm_b", Moment(2, CASH_DEADLINE))
    with pytest.raises(ObligationError):
        book.mark_paid("vm_b", Moment(3, EventPosition.SECURED_FUNDING_PAYMENTS))
    leg = SettlementLeg(
        EntryCategory.VARIATION_MARGIN_POSTED,
        Account(AccountType.VARIATION_MARGIN_POSTED, DEALER_B),
        0.5,
    )
    with pytest.raises(ObligationError):
        book.reduce(obligation.reduced_to(0.5, (leg,)), Moment(3, EventPosition.OPEN))
    book.mark_paid("vm_b", Moment(3, CASH_DEADLINE))
    record = book.record("vm_b")
    assert (record.status, record.overdue, record.resolved) == (
        ObligationStatus.PAID,
        Moment(2, CASH_DEADLINE),
        Moment(3, CASH_DEADLINE),
    )
    assert record.as_record()["overdue"] is not None
    assert book.overdue() == ()
    with pytest.raises(ObligationError):
        obligation.entries(1)


def test_overdue_obligation_is_recorded_unpaid_from_the_moment_it_became_overdue() -> None:
    """A failure later at the same deadline records an overdue call unpaid at that deadline;
    never at an earlier moment, and never again once it is unpaid."""
    book = ObligationBook()
    book.add(variation_margin("vm_b", 2, DEALER_B, 1.00), Moment(2, EventPosition.NOTIFICATIONS))
    book.mark_overdue("vm_b", Moment(2, CASH_DEADLINE))
    with pytest.raises(ObligationError):
        book.mark_unpaid("vm_b", Moment(2, EventPosition.CLOSE))
    book.mark_unpaid("vm_b", Moment(2, CASH_DEADLINE))
    record = book.record("vm_b")
    assert (record.status, record.overdue, record.resolved) == (
        ObligationStatus.UNPAID,
        Moment(2, CASH_DEADLINE),
        Moment(2, CASH_DEADLINE),
    )
    assert book.overdue() == ()
    with pytest.raises(ObligationError):
        book.mark_unpaid("vm_b", Moment(3, CASH_DEADLINE))
    later = variation_margin("vm_a", 2, DEALER_A, 1.00)
    book.add(later, Moment(2, EventPosition.NOTIFICATIONS))
    book.mark_overdue("vm_a", Moment(2, CASH_DEADLINE))
    book.mark_unpaid("vm_a", Moment(3, EventPosition.SECURED_FUNDING_PAYMENTS))
    assert book.record("vm_a").resolved == Moment(3, EventPosition.SECURED_FUNDING_PAYMENTS)


def test_book_rules_for_void_obligations() -> None:
    """An overdue call is void after it became overdue; an outstanding one only strictly
    before its position; a void obligation is neither due, overdue nor outstanding."""
    book = ObligationBook()
    overdue = variation_margin("vm_b", 2, DEALER_B, 1.00)
    later = variation_margin("vm_a", 3, DEALER_A, 0.50)
    book.add(overdue, Moment(2, EventPosition.NOTIFICATIONS))
    book.mark_overdue("vm_b", Moment(2, CASH_DEADLINE))
    with pytest.raises(ObligationError):
        book.void("vm_b", Moment(2, CASH_DEADLINE))
    book.void("vm_b", Moment(3, EventPosition.DEFAULT_AND_TERMINATION))
    book.add(later, Moment(3, EventPosition.NOTIFICATIONS))
    with pytest.raises(ObligationError):
        book.void("vm_a", Moment(3, CASH_DEADLINE))
    book.void("vm_a", Moment(3, EventPosition.CLOSE))
    for identifier in ("vm_b", "vm_a"):
        assert book.status(identifier) is ObligationStatus.VOID
        with pytest.raises(ObligationError):
            book.void(identifier, Moment(4, EventPosition.OPEN))
        with pytest.raises(ObligationError):
            book.mark_paid(identifier, Moment(3, CASH_DEADLINE))
    assert book.overdue() == () and book.known_outstanding() == ()
    assert book.judged_at(3, CASH_DEADLINE) == ()
    record = book.record("vm_b")
    assert (record.status, record.overdue, record.resolved) == (
        ObligationStatus.VOID,
        Moment(2, CASH_DEADLINE),
        Moment(3, EventPosition.DEFAULT_AND_TERMINATION),
    )
    assert record.as_record()["status"] == "void"
    paid = variation_margin("vm_paid", 4, DEALER_B, 1.00)
    book.add(paid, Moment(4, EventPosition.NOTIFICATIONS))
    book.mark_paid("vm_paid", Moment(4, CASH_DEADLINE))
    with pytest.raises(ObligationError):
        book.void("vm_paid", Moment(5, EventPosition.OPEN))
