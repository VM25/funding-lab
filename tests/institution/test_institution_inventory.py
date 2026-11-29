"""Inventory hand cases: conservation, reservation and the sold flag. Quantities in line
units; tolerance 1e-9."""

from __future__ import annotations

import pytest
from institution_testing import DEALER_A, DEALER_B, reference_inventory

from marginbound.institution.inventory import (
    FREE,
    PENDING_SALE,
    REPO_POOL,
    SOLD_AWAITING_DELIVERY,
    STANDBY_POOL,
    InsufficientQuantityError,
    Inventory,
    InventoryError,
    InventoryOperation,
    Location,
    LocationError,
    LocationKind,
    SaleStage,
    SoldQuantityError,
    custodian,
)
from marginbound.institution.positions import EventPosition, OrderingError

TOL = 1e-9
DECISION = EventPosition.DECISION
CLOSE = EventPosition.CLOSE
INFLOWS = EventPosition.SECURITIES_INFLOWS
UNWINDS = EventPosition.UNWINDS


def _snapshot(inventory: Inventory) -> tuple[object, object, int]:
    return (dict(inventory.holdings()), dict(inventory.flags()), len(inventory.records))


def test_reference_inventory_by_location() -> None:
    """T2 24 + 3.75 + 2.25 = 30; T5 15 + 25 = 40; T10 20 in the pool; equities 40 free."""
    inventory = reference_inventory()
    assert inventory.total("T2") == pytest.approx(30.0, abs=TOL)
    assert inventory.at("T2", custodian(DEALER_A)) == pytest.approx(3.75)
    assert inventory.at("T2", custodian(DEALER_B)) == pytest.approx(2.25)
    assert inventory.free("T5") == pytest.approx(15.0)
    assert inventory.at("T10", REPO_POOL) == pytest.approx(20.0)
    assert inventory.lines() == ("EQ", "T10", "T2", "T5")
    assert inventory.check().passed


def test_pledge_and_release_conserve_the_line() -> None:
    """Free T5 15 -> 10 after a pledge of 5 (pool 30); release 3 (pool 27, free 13); total
    stays 40."""
    inventory = reference_inventory()
    inventory.move(1, DECISION, "T5", 5.0, FREE, REPO_POOL, "pledge")
    inventory.move(1, EventPosition.SECURITIES_DEADLINE, "T5", 3.0, REPO_POOL, FREE, "release")
    assert inventory.free("T5") == pytest.approx(13.0)
    assert inventory.at("T5", REPO_POOL) == pytest.approx(27.0)
    assert inventory.total("T5") == pytest.approx(40.0, abs=TOL)
    assert inventory.check().conservation_gaps["T5"] == pytest.approx(0.0, abs=TOL)


def test_sale_from_free_through_delivery() -> None:
    """Reserve 10 of free T2 (free 14, pending 10); execute (sold awaiting delivery 10,
    valued 30 - 10 = 20); deliver at 6a next day: total 20, delivered 10."""
    inventory = reference_inventory()
    inventory.reserve_for_sale(3, DECISION, "T2", 10.0, "sale accepted")
    assert inventory.free("T2") == pytest.approx(14.0)
    assert inventory.at("T2", PENDING_SALE) == pytest.approx(10.0)
    assert inventory.valued("T2") == pytest.approx(30.0)
    with pytest.raises(InsufficientQuantityError):
        inventory.move(3, DECISION, "T2", 15.0, FREE, REPO_POOL, "pledge of reserved quantity")
    inventory.execute_sale(3, CLOSE, "T2", 10.0, PENDING_SALE, "executed at close")
    assert inventory.at("T2", SOLD_AWAITING_DELIVERY) == pytest.approx(10.0)
    assert inventory.valued("T2") == pytest.approx(20.0)
    assert inventory.total("T2") == pytest.approx(30.0)
    inventory.deliver(4, INFLOWS, "T2", 10.0, SOLD_AWAITING_DELIVERY, "sale settled")
    assert inventory.total("T2") == pytest.approx(20.0)
    assert inventory.delivered("T2") == pytest.approx(10.0)
    assert inventory.check().passed


def test_pending_sale_cannot_be_moved() -> None:
    inventory = reference_inventory()
    inventory.reserve_for_sale(3, DECISION, "T2", 10.0, "sale accepted")
    with pytest.raises(LocationError):
        inventory.move(3, DECISION, "T2", 1.0, PENDING_SALE, REPO_POOL, "pledge")
    with pytest.raises(LocationError):
        inventory.deliver(3, DECISION, "T2", 1.0, PENDING_SALE, "delivery")


def test_unwind_flag_rules() -> None:
    """T10 20 in the pool; 8 flagged sold. Only 12 may be released; substitution of the
    flagged 8 is refused. Valued 20 until execution, 12 after; delivery of 8 from the pool
    at 6a' leaves 12 in the pool and total 12."""
    inventory = reference_inventory()
    inventory.flag_sold(9, DECISION, "T10", 8.0, REPO_POOL, "unwind accepted")
    assert inventory.at("T10", REPO_POOL) == pytest.approx(20.0)
    assert inventory.unflagged("T10", REPO_POOL) == pytest.approx(12.0)
    assert inventory.flagged("T10", REPO_POOL, SaleStage.ACCEPTED) == pytest.approx(8.0)
    assert inventory.valued("T10") == pytest.approx(20.0)
    before = _snapshot(inventory)
    with pytest.raises(SoldQuantityError):
        inventory.move(9, DECISION, "T10", 13.0, REPO_POOL, FREE, "release")
    with pytest.raises(SoldQuantityError):
        inventory.move(9, DECISION, "T10", 20.0, REPO_POOL, STANDBY_POOL, "substitution")
    assert _snapshot(inventory) == before
    inventory.move(9, DECISION, "T10", 12.0, REPO_POOL, FREE, "release of unflagged")
    with pytest.raises(InsufficientQuantityError):
        inventory.flag_sold(9, DECISION, "T10", 1.0, REPO_POOL, "second unwind")
    with pytest.raises(InsufficientQuantityError):
        inventory.deliver(9, CLOSE, "T10", 8.0, REPO_POOL, "delivery before execution")
    inventory.execute_sale(9, CLOSE, "T10", 8.0, REPO_POOL, "executed at close")
    assert inventory.flagged("T10", REPO_POOL, SaleStage.EXECUTED) == pytest.approx(8.0)
    assert inventory.valued("T10") == pytest.approx(12.0)
    assert inventory.total("T10") == pytest.approx(20.0)
    inventory.deliver(10, UNWINDS, "T10", 8.0, REPO_POOL, "unwind settled")
    assert inventory.at("T10", REPO_POOL) == pytest.approx(0.0, abs=TOL)
    assert inventory.flagged("T10", REPO_POOL) == pytest.approx(0.0, abs=TOL)
    assert inventory.total("T10") == pytest.approx(12.0)
    assert inventory.check().passed


def test_flag_only_in_a_pool() -> None:
    inventory = reference_inventory()
    with pytest.raises(LocationError):
        inventory.flag_sold(1, DECISION, "T2", 1.0, FREE, "unwind")
    with pytest.raises(LocationError):
        inventory.flag_sold(1, DECISION, "T2", 1.0, custodian(DEALER_A), "unwind")


def test_receive_and_deliver_are_the_only_changes_to_the_total() -> None:
    """Receive 2 of T5 into the pool (total 42); apply 1 of T2 at Dealer A's custodian
    (total 29); every other operation leaves the totals unchanged."""
    inventory = reference_inventory()
    inventory.receive(1, INFLOWS, "T5", 2.0, REPO_POOL, "return of securities")
    inventory.deliver(2, EventPosition.CASH_DEADLINE, "T2", 1.0, custodian(DEALER_A), "applied")
    assert inventory.total("T5") == pytest.approx(42.0)
    assert inventory.total("T2") == pytest.approx(29.0)
    assert inventory.received("T5") == pytest.approx(42.0)
    check = inventory.check()
    assert check.passed
    with pytest.raises(LocationError):
        inventory.receive(3, INFLOWS, "T5", 1.0, SOLD_AWAITING_DELIVERY, "invalid")
    with pytest.raises(LocationError):
        inventory.deliver(3, INFLOWS, "T5", 1.0, FREE, "invalid")


def test_insufficient_quantity_is_rejected_and_never_clipped() -> None:
    inventory = reference_inventory()
    before = _snapshot(inventory)
    with pytest.raises(InsufficientQuantityError):
        inventory.move(1, DECISION, "T5", 15.0 + 1e-9, FREE, REPO_POOL, "pledge")
    assert _snapshot(inventory) == before
    inventory.move(1, DECISION, "T5", 15.0, FREE, REPO_POOL, "pledge")
    assert inventory.free("T5") == 0.0


def test_operations_are_validated_and_logged() -> None:
    inventory = reference_inventory()
    inventory.move(2, DECISION, "T5", 1.0, FREE, custodian(DEALER_B), "independent amount")
    record = inventory.records[-1]
    assert record.operation is InventoryOperation.MOVE
    assert record.as_record() == {
        "day": 2,
        "position": "decision",
        "step": "5",
        "operation": "move",
        "line": "T5",
        "quantity": 1.0,
        "source": "free",
        "destination": "custodian[dealer_b]",
        "reason": "independent amount",
    }
    with pytest.raises(OrderingError):
        inventory.move(1, DECISION, "T5", 1.0, FREE, REPO_POOL, "late")
    with pytest.raises(InventoryError):
        inventory.move(2, DECISION, "T5", 1.0, FREE, REPO_POOL, " ")
    with pytest.raises(InventoryError):
        inventory.move(2, DECISION, "T5", 0.0, FREE, REPO_POOL, "zero")
    with pytest.raises(LocationError):
        inventory.move(2, DECISION, "T5", 1.0, FREE, FREE, "same")
    with pytest.raises(LocationError):
        Location(LocationKind.CUSTODIAN)
    with pytest.raises(LocationError):
        Location(LocationKind.FREE, DEALER_A)
    assert len(inventory.export_records()) == len(inventory.records)
