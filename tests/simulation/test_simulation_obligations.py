"""Obligation classes, obligations and the obligation book."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest
from simulation_testing import (
    DEALER_A,
    DEALER_B,
    independent_amount_cash,
    principal_repaid,
    repo_deficit_cash,
    repo_top_up,
    standby_deficit_cash,
    variation_margin,
)

from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition, Moment
from marginbound.simulation import (
    ObligationBook,
    ObligationError,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
    SettlementLeg,
)

K = ObligationKind
P = EventPosition


def test_classes_have_their_position_rank_and_form() -> None:
    expected = [
        (K.OVERNIGHT_REPO, P.SECURED_FUNDING_PAYMENTS, ObligationForm.CASH),
        (K.INCREMENTAL_BORROWING, P.SECURED_FUNDING_PAYMENTS, ObligationForm.CASH),
        (K.TERM_REPO, P.SECURED_FUNDING_PAYMENTS, ObligationForm.CASH),
        (K.STANDBY_INTEREST, P.SECURED_FUNDING_PAYMENTS, ObligationForm.CASH),
        (K.STANDBY_PRINCIPAL, P.SECURED_FUNDING_PAYMENTS, ObligationForm.CASH),
        (K.REPO_POOL_TOP_UP, P.SECURITIES_TOP_UPS, ObligationForm.SECURITIES),
        (K.STANDBY_POOL_TOP_UP, P.SECURITIES_TOP_UPS, ObligationForm.SECURITIES),
        (K.INDEPENDENT_AMOUNT_DELIVERY, P.INDEPENDENT_AMOUNT_DELIVERIES, ObligationForm.SECURITIES),
        (K.REPO_DEFICIT_CASH, P.CASH_DEADLINE, ObligationForm.CASH),
        (K.STANDBY_DEFICIT_CASH, P.CASH_DEADLINE, ObligationForm.CASH),
        (K.INDEPENDENT_AMOUNT_DEFICIT_CASH, P.CASH_DEADLINE, ObligationForm.CASH),
        (K.VARIATION_MARGIN, P.CASH_DEADLINE, ObligationForm.CASH),
        (K.CLOSE_OUT, P.CASH_DEADLINE, ObligationForm.CASH),
        (K.COLLATERAL_INTEREST, P.CASH_DEADLINE, ObligationForm.CASH),
        (K.COMMITMENT_FEE, P.CASH_DEADLINE, ObligationForm.CASH),
    ]
    assert [(kind, kind.position, kind.form) for kind in ObligationKind] == expected
    assert [kind.rank for kind in ObligationKind] == list(range(1, 16))
    assert [kind for kind in ObligationKind if kind.in_securities_window] == list(ObligationKind)[
        :8
    ]


def test_the_book_orders_by_class_then_within_class() -> None:
    """Notified in scrambled order on day 4; the settlement order is the class order, IA
    deficits by dealer, variation margin larger first (3.00 to B before 2.00 to A, then the
    tie of 1.00 each by dealer identifier)."""
    day = 4
    notified = [
        variation_margin("vm_a_small", day, DEALER_A, 1.00),
        independent_amount_cash("ia_b", day, DEALER_B, 0.50),
        variation_margin("vm_a", day, DEALER_A, 2.00),
        repo_top_up("top_up", day, 1.00),
        variation_margin("vm_b_small", day, DEALER_B, 1.00),
        standby_deficit_cash("standby", day, 0.25),
        independent_amount_cash("ia_a", day, DEALER_A, 0.75),
        variation_margin("vm_b", day, DEALER_B, 3.00),
        repo_deficit_cash("repo", day, 0.10),
        principal_repaid("overnight", day, "overnight", 1.00, K.OVERNIGHT_REPO),
    ]
    book = ObligationBook()
    for obligation in notified:
        book.add(obligation, Moment(day, P.NOTIFICATIONS))
    assert [o.identifier for o in book.due(day)] == [
        "overnight",
        "top_up",
        "repo",
        "standby",
        "ia_a",
        "ia_b",
        "vm_b",
        "vm_a",
        "vm_a_small",
        "vm_b_small",
    ]
    assert [o.identifier for o in book.due(day, P.CASH_DEADLINE)][:2] == ["repo", "standby"]
    assert [o.identifier for o in book.outstanding(day, P.SECURED_FUNDING_PAYMENTS)] == [
        "overnight"
    ]
    assert book.due(day + 1) == ()


def test_notification_rules() -> None:
    book = ObligationBook()
    vm = variation_margin("vm", 3, DEALER_A, 1.0)
    book.add(vm, Moment(2, P.CLOSE))
    with pytest.raises(ObligationError, match="already"):
        book.add(vm, Moment(2, P.CLOSE))
    with pytest.raises(ObligationError, match="notified by"):
        book.add(variation_margin("late", 3, DEALER_A, 1.0), Moment(3, P.SECURITIES_INFLOWS))
    with pytest.raises(ObligationError, match="precedes"):
        book.add(variation_margin("early", 3, DEALER_A, 1.0), Moment(2, P.OPEN))
    book.add(variation_margin("at_decision", 3, DEALER_A, 1.0), Moment(3, P.DECISION))
    assert [o.identifier for o in book.notified_on(2)] == ["vm"]
    assert len(book) == 2
    assert "vm" in book


def test_reduction_and_discharge_happen_before_settlement() -> None:
    """Term principal 12.00 due at 6c of day 10: unwind proceeds of 7.00 applied at 6a'
    reduce it to 5.00, which is then due in full; another amount due of 2.00 is discharged
    at 6a' and is paid without the payment rule."""
    day = 10
    book = ObligationBook()
    term = principal_repaid("term", day, "term_1", 12.0, K.TERM_REPO)
    other = principal_repaid("term_2", day, "term_2", 2.0, K.TERM_REPO)
    book.add(term, Moment(day, P.NOTIFICATIONS))
    book.add(other, Moment(day, P.NOTIFICATIONS))
    leg = SettlementLeg(
        EntryCategory.REPO_PRINCIPAL_REPAID, Account(AccountType.REPO_PRINCIPAL, "term_1"), 5.0
    )
    book.reduce(term.reduced_to(5.0, (leg,)), Moment(day, P.UNWINDS))
    assert book.get("term").amount == 5.0
    assert book.record("term").original_amount == 12.0
    assert book.record("term").reductions == 1
    with pytest.raises(ObligationError, match="not below"):
        book.reduce(term.reduced_to(5.0, (leg,)), Moment(day, P.UNWINDS))
    smaller = SettlementLeg(leg.category, leg.debit, 4.0)
    with pytest.raises(ObligationError, match="only before"):
        book.reduce(term.reduced_to(4.0, (smaller,)), Moment(day, P.SECURED_FUNDING_PAYMENTS))
    book.discharge("term_2", Moment(day, P.UNWINDS))
    assert book.status("term_2") is ObligationStatus.PAID
    assert book.record("term_2").discharged
    book.mark_paid("term", Moment(day, P.SECURED_FUNDING_PAYMENTS))
    with pytest.raises(ObligationError, match="not outstanding"):
        book.mark_paid("term", Moment(day, P.SECURED_FUNDING_PAYMENTS))


def test_judgement_rules() -> None:
    day = 2
    book = ObligationBook()
    first = variation_margin("first", day, DEALER_A, 1.0)
    second = variation_margin("second", day, DEALER_B, 0.5)
    third = principal_repaid("third", day, "overnight", 1.0, K.OVERNIGHT_REPO)
    for obligation in (first, second, third):
        book.add(obligation, Moment(day, P.NOTIFICATIONS))
    with pytest.raises(ObligationError, match="judged at"):
        book.mark_paid("first", Moment(day, P.SECURED_FUNDING_PAYMENTS))
    book.mark_failed("third", Moment(day, P.SECURED_FUNDING_PAYMENTS))
    with pytest.raises(ObligationError, match="already recorded"):
        book.mark_failed("first", Moment(day, P.CASH_DEADLINE))
    book.mark_unpaid("first", Moment(day, P.SECURED_FUNDING_PAYMENTS))
    with pytest.raises(ObligationError, match="recorded unpaid"):
        book.mark_unpaid("second", Moment(day + 1, P.OPEN))
    statuses = [record.status for record in book.records()]
    assert statuses == [
        ObligationStatus.FAILED,
        ObligationStatus.UNPAID,
        ObligationStatus.OUTSTANDING,
    ]
    json.dumps(book.export())


def test_malformed_obligations_are_refused() -> None:
    valid = variation_margin("vm", 2, DEALER_A, 1.0)
    changes: list[dict[str, Any]] = [
        {"amount": 1.5},
        {"amount": 0.0},
        {"amount": float("inf")},
        {"day": 0},
        {"form": ObligationForm.SECURITIES},
        {"settlement": ()},
        {"identifier": " "},
        {"kind": K.REPO_POOL_TOP_UP, "form": ObligationForm.SECURITIES},
    ]
    for change in changes:
        with pytest.raises(ObligationError):
            dataclasses.replace(valid, **change)
    wrong_account = SettlementLeg(
        EntryCategory.VARIATION_MARGIN_POSTED, Account(AccountType.REPO_PRINCIPAL, "x"), 1.0
    )
    with pytest.raises(ObligationError, match="counter-account"):
        dataclasses.replace(valid, settlement=(wrong_account,))
    with pytest.raises(ObligationError, match="outflow"):
        SettlementLeg(
            EntryCategory.VARIATION_MARGIN_RECEIVED,
            Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A),
            1.0,
        )
    with pytest.raises(ObligationError, match="no cash settlement"):
        dataclasses.replace(repo_top_up("top_up", 2, 1.0), settlement=valid.settlement)
    entries = valid.entries()
    assert [(e.day, e.position, e.amount) for e in entries] == [(2, P.CASH_DEADLINE, 1.0)]
    assert json.dumps(valid.as_record())
