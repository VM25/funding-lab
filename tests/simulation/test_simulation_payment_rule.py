"""Payment-and-failure rule: hand-calculated cases in the plain setting unless stated.

In the plain setting free cash is 10.00 and NAV 100.00 on every day of the flat path, and
nothing else moves cash, so each case's arithmetic is the injected amounts alone. Every
injected payment is NAV-neutral (cash against a collateral asset or a liability).
"""

from __future__ import annotations

import pytest
from simulation_testing import (
    DEALER_A,
    DEALER_B,
    LENDER,
    TOLERANCE,
    Inflow,
    InjectingComponent,
    flat,
    open_plain,
    open_reference,
    principal_repaid,
    repo_deficit_cash,
    repo_top_up,
    shifted,
    variation_margin,
)

from marginbound.institution.accounts import (
    FREE_CASH,
    Account,
    AccountType,
    AttributionCategory,
    pnl_account,
)
from marginbound.institution.inventory import FREE, REPO_POOL
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.positions import EventPosition, Moment
from marginbound.institution.state import InstitutionState
from marginbound.simulation import (
    HoldPolicy,
    ObligationKind,
    ObligationStatus,
    PathRecord,
    PathStatus,
    StepContext,
    run_path,
)

DAY = 2
CASH_DEADLINE = EventPosition.CASH_DEADLINE
SECURED = EventPosition.SECURED_FUNDING_PAYMENTS


def _statuses(record: PathRecord) -> dict[str, ObligationStatus]:
    return {item.obligation.identifier: item.status for item in record.obligations}


def _cash_entries_after(state: InstitutionState, moment: Moment) -> list[Entry]:
    return [
        entry
        for entry in state.ledger.entries
        if entry.moment > moment and entry.free_cash_effect() != 0.0
    ]


def test_order_within_a_deadline() -> None:
    """Day 2, cash deadline, free cash 10.00. In settlement order: repo deficit cash 6.00
    (rank 9), variation margin 5.00 to dealer A and 0.50 to dealer B (rank 12, larger
    first). Notified in the reverse order.

    6.00 <= 10.00 is paid: cash 10.00 - 6.00 = 4.00. 5.00 > 4.00: the failure, unmet
    5.00 - 4.00 = 1.00, nothing part-paid. 0.50 <= 4.00 could be paid but follows the
    failure at the same deadline: recorded unpaid, not the cause. Cash stays 4.00 to day
    30; NAV stays 100.00 (the 6.00 is now margin held by the lender), so the failure has a
    positive NAV and the path is not insolvent."""
    opened = open_plain()
    state = opened.state
    obligations = [
        (DAY, variation_margin("vm_b", DAY, DEALER_B, 0.50)),
        (DAY, variation_margin("vm_a", DAY, DEALER_A, 5.00)),
        (DAY, repo_deficit_cash("deficit", DAY, 6.00)),
    ]
    record = run_path(opened, flat(opened), HoldPolicy(), [InjectingComponent(obligations)])

    assert record.status is PathStatus.LIQUIDITY_FAILURE
    assert _statuses(record) == {
        "deficit": ObligationStatus.PAID,
        "vm_a": ObligationStatus.FAILED,
        "vm_b": ObligationStatus.UNPAID,
    }
    assert [item.obligation.identifier for item in record.obligations] == [
        "deficit",
        "vm_a",
        "vm_b",
    ]
    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.position) == (DAY, CASH_DEADLINE)
    assert (failure.obligation, failure.counterparty) == ("vm_a", DEALER_A)
    assert failure.kind is ObligationKind.VARIATION_MARGIN
    assert failure.unmet_amount == pytest.approx(1.00, abs=1e-12)
    assert failure.free_cash == pytest.approx(4.00, abs=1e-12)
    assert failure.nav == pytest.approx(100.0, abs=TOLERANCE)
    assert failure.nav > 0.0
    assert not record.insolvent
    assert state.ledger.balance(Account(AccountType.CASH_MARGIN_REPO_LENDER)) == 6.00
    for dealer in (DEALER_A, DEALER_B):
        assert state.ledger.balance(Account(AccountType.VARIATION_MARGIN_POSTED, dealer)) == 0.0
    assert state.free_cash() == pytest.approx(4.00, abs=1e-12)
    assert record.day(DAY).obligations_paid == ("deficit",)
    assert record.day(DAY).obligations_unpaid == ("vm_a", "vm_b")
    assert record.survival_days == DAY
    assert not record.censored
    assert record.reconciliation_violations == 0


def test_variation_margin_larger_amount_first() -> None:
    """Calls of 4.00 to dealer A and 8.00 to dealer B against 10.00, A notified first.

    B (8.00) is paid first: cash 2.00. A (4.00) fails with 4.00 - 2.00 = 2.00 unmet."""
    opened = open_plain()
    obligations = [
        (DAY, variation_margin("vm_a", DAY, DEALER_A, 4.00)),
        (DAY, variation_margin("vm_b", DAY, DEALER_B, 8.00)),
    ]
    record = run_path(opened, flat(opened), HoldPolicy(), [InjectingComponent(obligations)])
    assert _statuses(record) == {"vm_b": ObligationStatus.PAID, "vm_a": ObligationStatus.FAILED}
    failure = record.failure
    assert failure is not None
    assert (failure.obligation, failure.counterparty) == ("vm_a", DEALER_A)
    assert failure.unmet_amount == pytest.approx(2.00, abs=1e-12)
    assert failure.free_cash == pytest.approx(2.00, abs=1e-12)
    posted_b = Account(AccountType.VARIATION_MARGIN_POSTED, DEALER_B)
    assert opened.state.ledger.balance(posted_b) == 8.00


def test_equal_variation_margin_breaks_ties_by_dealer_identifier() -> None:
    """Calls of 6.00 to each dealer against 10.00, B notified first.

    Equal amounts: dealer_a precedes dealer_b and is paid, cash 4.00; B fails with
    6.00 - 4.00 = 2.00 unmet."""
    opened = open_plain()
    obligations = [
        (DAY, variation_margin("vm_b", DAY, DEALER_B, 6.00)),
        (DAY, variation_margin("vm_a", DAY, DEALER_A, 6.00)),
    ]
    record = run_path(opened, flat(opened), HoldPolicy(), [InjectingComponent(obligations)])
    assert _statuses(record) == {"vm_a": ObligationStatus.PAID, "vm_b": ObligationStatus.FAILED}
    failure = record.failure
    assert failure is not None
    assert failure.counterparty == DEALER_B
    assert failure.unmet_amount == pytest.approx(2.00, abs=1e-12)


def test_an_earlier_inflow_funds_a_securities_window_payment() -> None:
    """Inflow of 3.00 at the securities-window inflows (6a); term principal 12.00 due at
    6c against free cash 10.00. At 6c cash is 10.00 + 3.00 = 13.00 >= 12.00: paid, cash
    1.00, term principal 12.00 - 12.00 = 0. The path survives to day 30."""
    opened = open_plain()
    component = InjectingComponent(
        [(DAY, principal_repaid("term", DAY, "term_1", 12.00, ObligationKind.TERM_REPO))],
        [Inflow(DAY, EventPosition.SECURITIES_INFLOWS, 3.00)],
    )
    record = run_path(opened, flat(opened), HoldPolicy(), [component])
    assert record.status is PathStatus.VALID
    assert _statuses(record) == {"term": ObligationStatus.PAID}
    assert record.day(DAY).free_cash == pytest.approx(1.00, abs=1e-12)
    state = opened.state
    assert state.ledger.balance(Account(AccountType.REPO_PRINCIPAL, "term_1")) == 0.0
    assert record.survival_days == 30
    assert record.censored


def test_a_receipt_at_the_cash_deadline_does_not_fund_its_payments() -> None:
    """Receipt of 3.00 at the cash-deadline receipts; variation margin 12.00 due at the
    cash deadline against 10.00. The receipt arrives after every payment of the deadline,
    so 12.00 > 10.00 fails with 2.00 unmet; after the failure nothing settles, so the
    receipt never arrives and cash stays 10.00."""
    opened = open_plain()
    component = InjectingComponent(
        [(DAY, variation_margin("vm_a", DAY, DEALER_A, 12.00))],
        [Inflow(DAY, CASH_DEADLINE, 3.00, DEALER_B)],
    )
    record = run_path(opened, flat(opened), HoldPolicy(), [component])
    failure = record.failure
    assert failure is not None
    assert failure.unmet_amount == pytest.approx(2.00, abs=1e-12)
    assert failure.free_cash == pytest.approx(10.00, abs=1e-12)
    assert "cash_receipts" not in component.hooks_on(DAY)
    assert opened.state.free_cash() == 10.00
    received = Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_B)
    assert opened.state.ledger.balance(received) == 0.0


def test_a_receipt_at_the_cash_deadline_funds_the_next_day() -> None:
    """Receipt of 3.00 at day 2's cash-deadline receipts; variation margin 12.00 due at day
    3's cash deadline: 10.00 + 3.00 = 13.00 >= 12.00, paid, cash 1.00."""
    opened = open_plain()
    component = InjectingComponent(
        [(3, variation_margin("vm_a", 3, DEALER_A, 12.00))],
        [Inflow(DAY, CASH_DEADLINE, 3.00, DEALER_B)],
    )
    record = run_path(opened, flat(opened), HoldPolicy(), [component])
    assert record.status is PathStatus.VALID
    assert record.day(2).free_cash == pytest.approx(13.00, abs=1e-12)
    assert record.day(3).free_cash == pytest.approx(1.00, abs=1e-12)


def test_a_failure_in_the_securities_window_stops_the_day() -> None:
    """Reference setting, day 2: term principal 12.00 at 6c against free cash 10.00 (no
    coupon or other flow before day 10). The failure is at 6c with 12.00 - 10.00 = 2.00
    unmet. The repo top-up at 6d and the variation margin 1.00 at the cash deadline that day
    are recorded unpaid, not failed. The securities deadline, the close's component work
    and the cash deadline do not execute; the positions are still revalued at day 2's
    marks, so day 2's NAV is the NAV of the same day on a path with no obligation."""
    opened = open_reference()
    path = flat(opened)
    component = InjectingComponent(
        [
            (DAY, variation_margin("vm_a", DAY, DEALER_A, 1.00)),
            (DAY, repo_top_up("top_up", DAY, 1.00)),
            (DAY, principal_repaid("term", DAY, "term_1", 12.00, ObligationKind.TERM_REPO)),
        ]
    )
    record = run_path(opened, path, HoldPolicy(), [component])
    reference_run = open_reference()
    unaffected = run_path(reference_run, flat(reference_run), HoldPolicy())

    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.position) == (DAY, SECURED)
    assert (failure.obligation, failure.counterparty) == ("term", LENDER)
    assert failure.unmet_amount == pytest.approx(2.00, abs=1e-12)
    assert failure.free_cash == pytest.approx(10.00, abs=1e-12)
    assert _statuses(record) == {
        "term": ObligationStatus.FAILED,
        "top_up": ObligationStatus.UNPAID,
        "vm_a": ObligationStatus.UNPAID,
    }
    hooks = component.hooks_on(DAY)
    assert "securities_deadline" not in hooks
    assert "close" not in hooks
    assert "cash_receipts" not in hooks
    assert hooks[-1] == "mark"
    day = record.day(DAY)
    assert day.mark_date == opened.state.grid.date_of(DAY)
    assert day.failure_day
    assert not day.post_failure
    assert day.nav == pytest.approx(unaffected.day(DAY).nav, abs=1e-12)
    close = Moment(DAY, EventPosition.CLOSE)
    assert [e for e in opened.state.ledger.entries if e.moment == close]
    assert opened.state.inventory.at("T2", REPO_POOL) == 0.0


def test_after_a_failure_nothing_settles() -> None:
    """Reference setting: variation margin 11.00 due at day 5's cash deadline against free
    cash 10.00 fails with 1.00 unmet. An obligation notified that day and due later
    (variation margin 1.00 on day 6) stays outstanding; no cash moves after the failure;
    days 6 to 30 are marked at their closes and labelled post-failure. The day-10 coupon on
    T5 is not received: it is carried as a coupon receivable of q c, so NAV on every day
    equals that of the path with no obligation, the margin delivered being NAV-neutral."""
    opened = open_reference()
    state = opened.state
    component = InjectingComponent(
        [
            (5, variation_margin("vm_5", 5, DEALER_B, 11.00)),
            (5, variation_margin("vm_6", 6, DEALER_A, 1.00)),
        ]
    )
    record = run_path(opened, flat(opened), HoldPolicy(), [component])
    reference_run = open_reference()
    unaffected = run_path(reference_run, flat(reference_run), HoldPolicy())

    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.position, failure.obligation) == (5, CASH_DEADLINE, "vm_5")
    assert failure.counterparty == DEALER_B
    assert failure.amount == 11.00
    assert failure.unmet_amount == pytest.approx(1.00, abs=1e-12)
    assert failure.free_cash == pytest.approx(10.00, abs=1e-12)
    assert failure.free_inventory_value > 0.0
    assert failure.nav == pytest.approx(unaffected.day(5).nav, abs=1e-12)
    assert _statuses(record)["vm_6"] is ObligationStatus.OUTSTANDING
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    assert record.survival_days == 5
    assert len(record.daily) == 30
    assert _cash_entries_after(state, Moment(5, CASH_DEADLINE)) == []
    for day in range(6, 31):
        daily = record.day(day)
        assert daily.post_failure
        assert daily.mark_date == state.grid.date_of(day)
        assert daily.free_cash == pytest.approx(10.00, abs=1e-12)
        assert daily.nav == pytest.approx(unaffected.day(day).nav, abs=1e-9)
    assert not record.day(5).post_failure
    assert component.hooks_on(6) == ["mark"]
    note = state.portfolio.note("T5")
    face = state.portfolio.opening_faces["T5"]
    coupon = face * note.coupon_amount / 100.0
    assert state.ledger.balance(Account(AccountType.COUPON_RECEIVABLE, "T5")) == pytest.approx(
        coupon, abs=1e-12
    )
    assert state.ledger.balance(FREE_CASH) == pytest.approx(10.00, abs=1e-12)
    assert record.day(10).attribution["coupons"] == pytest.approx(coupon, abs=1e-12)
    assert record.reconciliation_violations == 0


def test_a_securities_obligation_is_delivered_through_its_handler() -> None:
    """Repo top-up of 5.00 on day 2: free T2 is 24.00 face at 100 (value 24.00) >= 5.00, so
    5.00 face moves from free to the repo pool; cash and NAV are unchanged."""
    opened = open_plain()
    component = InjectingComponent([(DAY, repo_top_up("top_up", DAY, 5.00))])
    record = run_path(opened, flat(opened), HoldPolicy(), [component])
    assert record.status is PathStatus.VALID
    assert _statuses(record) == {"top_up": ObligationStatus.PAID}
    inventory = opened.state.inventory
    assert inventory.at("T2", FREE) == pytest.approx(19.00, abs=1e-12)
    assert inventory.at("T2", REPO_POOL) == pytest.approx(5.00, abs=1e-12)
    assert record.day(DAY).free_cash == 10.00
    assert record.day(DAY).nav == pytest.approx(100.0, abs=TOLERANCE)


def test_an_undeliverable_securities_obligation_fails_with_the_handler_shortfall() -> None:
    """Repo top-up of 30.00: the handler can deliver free T2 worth 24.00, so the top-up
    fails at 6d with 30.00 - 24.00 = 6.00 unmet, although free inventory (T2 24.00, T5
    15.00, equity 40.00) is worth 79.00. Nothing is delivered."""
    opened = open_plain()
    component = InjectingComponent([(DAY, repo_top_up("top_up", DAY, 30.00))])
    record = run_path(opened, flat(opened), HoldPolicy(), [component])
    failure = record.failure
    assert failure is not None
    assert failure.position is EventPosition.SECURITIES_TOP_UPS
    assert failure.kind is ObligationKind.REPO_POOL_TOP_UP
    assert failure.unmet_amount == pytest.approx(6.00, abs=1e-12)
    assert failure.free_inventory_value == pytest.approx(79.00, abs=TOLERANCE)
    assert opened.state.inventory.at("T2", REPO_POOL) == 0.0


def test_insolvency_without_failure_runs_to_the_horizon() -> None:
    """Reference setting: from the day-1 close the 5-year Treasury node is 40 percentage
    points lower. The pay-fixed swaps lose more than the notes gain and NAV at the day-1
    close is below zero; no obligation is due, so there is no failure. The path is flagged
    insolvent from day 1, keeps running whatever NAV does later, and reaches day 30 with
    status valid."""
    opened = open_reference()
    shift = (0.0, 0.0, 0.0, 0.0, 0.0, -0.40, 0.0, 0.0)
    crashed = shifted(flat(opened), 1, node_shift=shift)
    record = run_path(opened, crashed, HoldPolicy())
    assert record.status is PathStatus.VALID
    assert record.failure is None
    assert record.first_insolvent_day == 1
    assert record.insolvent
    assert len(record.daily) == 30
    assert record.survival_days == 30
    first = record.day(1)
    assert first.insolvent
    assert first.nav < 0.0
    assert all(daily.insolvent == (daily.nav <= 0.0) for daily in record.daily)
    assert not any(daily.post_failure for daily in record.daily)
    assert record.reconciliation_violations == 0


class _ConstructedLoss(InjectingComponent):
    """Accrues a fee of a given amount at the open of one day: funding cost against an
    accrued payable, so NAV falls by the amount and no cash moves."""

    def __init__(self, day: int, amount: float) -> None:
        super().__init__()
        self.day, self.amount = day, amount

    def open(self, context: StepContext) -> None:
        super().open(context)
        if context.day == self.day:
            context.post(
                [
                    Entry(
                        day=context.day,
                        position=context.position,
                        category=EntryCategory.ACCRUAL,
                        debit=pnl_account(AttributionCategory.FUNDING_COST),
                        credit=Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "overnight"),
                        amount=self.amount,
                        contract="test_loss",
                    )
                ]
            )


def test_solvency_and_liquidity_apart_plain_setting() -> None:
    """Plain setting, two constructed paths.

    Insolvency and no failure: a loss of 101.00 accrued at the day-3 open takes NAV from
    100.00 to 100.00 - 101.00 = -1.00 exactly at the day-3 close; free cash stays 10.00 and
    no obligation is due, so the path is flagged insolvent from day 3, NAV stays -1.00 to
    day 30 and the status is valid.

    Failure with positive NAV: variation margin 11.00 due at day 2's cash deadline against
    free cash 10.00 fails with 11.00 - 10.00 = 1.00 unmet at NAV 100.00; the path is never
    insolvent. Tolerance 1e-9."""
    opened = open_plain()
    record = run_path(opened, flat(opened), HoldPolicy(), [_ConstructedLoss(3, 101.00)])
    assert record.status is PathStatus.VALID
    assert record.failure is None
    assert record.survival_days == 30
    assert record.first_insolvent_day == 3
    assert len(record.daily) == 30
    for daily in record.daily:
        nav = 100.00 if daily.day < 3 else -1.00
        assert daily.nav == pytest.approx(nav, abs=TOLERANCE)
        assert daily.insolvent == (daily.day >= 3)
        assert daily.free_cash == pytest.approx(10.00, abs=TOLERANCE)
        assert not daily.post_failure
    assert record.day(3).attribution["funding_cost"] == pytest.approx(-101.00, abs=TOLERANCE)
    assert record.reconciliation_violations == 0

    opened = open_plain()
    component = InjectingComponent([(DAY, variation_margin("vm", DAY, DEALER_A, 11.00))])
    record = run_path(opened, flat(opened), HoldPolicy(), [component])
    failure = record.failure
    assert failure is not None
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    assert (failure.day, failure.position, failure.obligation) == (DAY, CASH_DEADLINE, "vm")
    assert failure.unmet_amount == pytest.approx(1.00, abs=TOLERANCE)
    assert failure.free_cash == pytest.approx(10.00, abs=TOLERANCE)
    assert failure.nav == pytest.approx(100.00, abs=TOLERANCE)
    assert record.first_insolvent_day is None
    assert not any(daily.insolvent for daily in record.daily)
    assert all(daily.nav == pytest.approx(100.00, abs=TOLERANCE) for daily in record.daily)
