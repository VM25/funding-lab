"""Security inventory by location.

Quantities are in the unit of each security line (face amount in USD millions for notes,
index units for the equity line). Every unit of every line is in exactly one location: free,
repo pool, standby pool, custodian of a dealer, pending sale, or sold awaiting delivery.

A pooled quantity accepted for unwind stays in its pool with a sold flag. The flag has two
stages: accepted at the decision step (the quantity still carries value) and executed at the
close (the quantity carries no value until it is delivered). A flagged quantity cannot be
moved out of its pool. The total of a line changes only by receipt and delivery.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from marginbound.institution.positions import EventPosition, Moment, MomentError, OrderingError

QUANTITY_TOLERANCE: Final = 1e-12
"""Largest permitted shortfall below zero of any quantity, in line units."""
CONSERVATION_TOLERANCE: Final = 1e-9
"""Tolerance on conservation of each line across locations, in line units."""


class InventoryError(ValueError):
    """Base class of inventory errors."""


class LocationError(InventoryError):
    """Raised when an operation names a location it does not apply to."""


class InsufficientQuantityError(InventoryError):
    """Raised when an operation needs more quantity than is available."""


class SoldQuantityError(InventoryError):
    """Raised when a quantity flagged as sold would be released, substituted or reused."""


class LocationKind(StrEnum):
    """Kinds of inventory location."""

    FREE = "free"
    REPO_POOL = "repo_pool"
    STANDBY_POOL = "standby_pool"
    CUSTODIAN = "custodian"
    """Posted as independent amount at the custodian of a dealer."""
    PENDING_SALE = "pending_sale"
    """Accepted for sale at the decision step and reserved until execution."""
    SOLD_AWAITING_DELIVERY = "sold_awaiting_delivery"
    """Executed and not yet delivered; carries no value and is unavailable."""


@dataclass(frozen=True, slots=True, order=True)
class Location:
    """An inventory location; a custodian location names its dealer.

    Raises:
        LocationError: if a custodian has no dealer or another location has one.
    """

    kind: LocationKind
    dealer: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, LocationKind):
            raise LocationError(f"location kind must be a LocationKind, got {self.kind!r}")
        if self.kind is LocationKind.CUSTODIAN:
            if not isinstance(self.dealer, str) or not self.dealer.strip():
                raise LocationError("a custodian location names its dealer")
        elif self.dealer is not None:
            raise LocationError(f"{self.kind} takes no dealer")

    @property
    def is_pool(self) -> bool:
        """True for the repo and standby pools."""
        return self.kind in (LocationKind.REPO_POOL, LocationKind.STANDBY_POOL)

    @property
    def is_holding(self) -> bool:
        """True for locations that receive and move quantities: free, pools, custodians."""
        return self.kind in _HOLDING_KINDS

    def label(self) -> str:
        """Readable label such as ``"custodian[dealer_a]"``."""
        return str(self.kind) if self.dealer is None else f"{self.kind}[{self.dealer}]"


_HOLDING_KINDS: Final = frozenset(
    {LocationKind.FREE, LocationKind.REPO_POOL, LocationKind.STANDBY_POOL, LocationKind.CUSTODIAN}
)

FREE: Final = Location(LocationKind.FREE)
REPO_POOL: Final = Location(LocationKind.REPO_POOL)
STANDBY_POOL: Final = Location(LocationKind.STANDBY_POOL)
PENDING_SALE: Final = Location(LocationKind.PENDING_SALE)
SOLD_AWAITING_DELIVERY: Final = Location(LocationKind.SOLD_AWAITING_DELIVERY)


def custodian(dealer: str) -> Location:
    """Custodian location holding the independent amount posted for ``dealer``."""
    return Location(LocationKind.CUSTODIAN, dealer)


class SaleStage(StrEnum):
    """Stage of a sold flag on a pooled quantity."""

    ACCEPTED = "accepted"
    """Accepted for unwind at the decision step; still carries value."""
    EXECUTED = "executed"
    """Executed at the close; carries no value until delivered."""


class InventoryOperation(StrEnum):
    """Logged inventory operations."""

    RECEIVE = "receive"
    MOVE = "move"
    RESERVE_FOR_SALE = "reserve_for_sale"
    FLAG_SOLD = "flag_sold"
    EXECUTE_SALE = "execute_sale"
    DELIVER = "deliver"


@dataclass(frozen=True, slots=True)
class InventoryRecord:
    """One logged inventory operation."""

    day: int
    position: EventPosition
    operation: InventoryOperation
    line: str
    quantity: float
    source: Location | None
    destination: Location | None
    reason: str

    @property
    def moment(self) -> Moment:
        """Position of the operation in the event order."""
        return Moment(self.day, self.position)

    def as_record(self) -> dict[str, str | int | float | None]:
        """Plain-data form of the record."""
        return {
            "day": self.day,
            "position": self.position.name.lower(),
            "step": self.position.step,
            "operation": str(self.operation),
            "line": self.line,
            "quantity": float(self.quantity),
            "source": None if self.source is None else self.source.label(),
            "destination": None if self.destination is None else self.destination.label(),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class InventoryCheck:
    """Result of the inventory invariants."""

    negative: tuple[tuple[str, str, float], ...]
    """``(line, location or flag label, quantity)`` below ``-QUANTITY_TOLERANCE``."""
    conservation_gaps: Mapping[str, float]
    """Per line: total held less (received - delivered)."""
    flag_excess: tuple[tuple[str, str, float], ...]
    """``(line, pool, excess)`` where flagged quantity exceeds the pool quantity."""

    @property
    def passed(self) -> bool:
        """True when no quantity is negative, every line is conserved and flags fit."""
        return (
            not self.negative
            and not self.flag_excess
            and all(abs(gap) <= CONSERVATION_TOLERANCE for gap in self.conservation_gaps.values())
        )


def _check_quantity(quantity: float) -> float:
    if isinstance(quantity, bool) or not isinstance(quantity, int | float):
        raise InventoryError(f"quantity must be a number, got {quantity!r}")
    if not math.isfinite(quantity) or quantity <= 0.0:
        raise InventoryError(f"quantity must be finite and strictly positive, got {quantity}")
    return float(quantity)


def _check_line(line: str) -> str:
    if not isinstance(line, str) or not line.strip():
        raise InventoryError("security line must be a non-empty string")
    return line


def _check_location(location: Location) -> Location:
    if not isinstance(location, Location):
        raise LocationError(f"expected a Location, got {location!r}")
    return location


class Inventory:
    """Quantities of each security line by location, with a log of every operation.

    Every operation is validated before any quantity changes; a rejected operation leaves
    the inventory unchanged. Operations are recorded in non-decreasing event order. Invalid
    arguments raise InventoryError or one of its subclasses.
    """

    __slots__ = (
        "_delivered",
        "_flags",
        "_flags_view",
        "_holdings_view",
        "_quantities",
        "_received",
        "_records",
    )

    def __init__(self) -> None:
        self._quantities: dict[tuple[str, Location], float] = {}
        self._flags: dict[tuple[str, Location, SaleStage], float] = {}
        self._received: dict[str, float] = {}
        self._delivered: dict[str, float] = {}
        self._records: list[InventoryRecord] = []
        self._holdings_view: Mapping[tuple[str, Location], float] | None = None
        self._flags_view: Mapping[tuple[str, Location, SaleStage], float] | None = None

    # Queries

    def at(self, line: str, location: Location) -> float:
        """Quantity of a line at a location, sold-flagged quantity included."""
        return self._quantities.get((line, location), 0.0)

    def free(self, line: str) -> float:
        """Free quantity of a line."""
        return self.at(line, FREE)

    def flagged(self, line: str, pool: Location, stage: SaleStage | None = None) -> float:
        """Quantity in a pool flagged as sold, at one stage or at both."""
        stages = tuple(SaleStage) if stage is None else (stage,)
        return math.fsum(self._flags.get((line, pool, s), 0.0) for s in stages)

    def unflagged(self, line: str, location: Location) -> float:
        """Quantity at a location not flagged as sold."""
        if location.is_pool:
            return self.at(line, location) - self.flagged(line, location)
        return self.at(line, location)

    def total(self, line: str) -> float:
        """Total quantity of a line across every location."""
        return math.fsum(q for (held, _), q in self._quantities.items() if held == line)

    def valued(self, line: str) -> float:
        """Owned quantity that carries value.

        Everything except quantities sold awaiting delivery and pooled quantities whose
        sale has executed.
        """
        executed = math.fsum(
            q
            for (held, _, stage), q in self._flags.items()
            if held == line and stage is SaleStage.EXECUTED
        )
        return self.total(line) - self.at(line, SOLD_AWAITING_DELIVERY) - executed

    def lines(self) -> tuple[str, ...]:
        """Every line ever received, sorted."""
        return tuple(sorted(self._received))

    def holdings(self) -> Mapping[tuple[str, Location], float]:
        """Read-only snapshot of quantities by (line, location), sorted."""
        if self._holdings_view is None:
            self._holdings_view = MappingProxyType(dict(sorted(self._quantities.items())))
        return self._holdings_view

    def flags(self) -> Mapping[tuple[str, Location, SaleStage], float]:
        """Read-only snapshot of sold flags by (line, pool, stage), sorted."""
        if self._flags_view is None:
            self._flags_view = MappingProxyType(dict(sorted(self._flags.items())))
        return self._flags_view

    @property
    def records(self) -> tuple[InventoryRecord, ...]:
        """Immutable log of operations in order."""
        return tuple(self._records)

    @property
    def record_count(self) -> int:
        """Number of operations recorded."""
        return len(self._records)

    def records_from(self, start: int) -> tuple[InventoryRecord, ...]:
        """Operations recorded from position ``start`` of the log on, in order."""
        return tuple(self._records[start:])

    def export_records(self) -> list[dict[str, str | int | float | None]]:
        """Plain-data export of the operation log."""
        return [record.as_record() for record in self._records]

    def received(self, line: str) -> float:
        """Cumulative quantity of a line received."""
        return self._received.get(line, 0.0)

    def delivered(self, line: str) -> float:
        """Cumulative quantity of a line delivered out of inventory."""
        return self._delivered.get(line, 0.0)

    def check(self) -> InventoryCheck:
        """Evaluate non-negativity, conservation and flag consistency."""
        negative = [
            (line, location.label(), q)
            for (line, location), q in sorted(
                item for item in self._quantities.items() if item[1] < -QUANTITY_TOLERANCE
            )
        ]
        negative.extend(
            (line, f"{pool.label()}:{stage}", q)
            for (line, pool, stage), q in sorted(
                item for item in self._flags.items() if item[1] < -QUANTITY_TOLERANCE
            )
        )
        held: dict[str, list[float]] = {}
        for (line, _), q in self._quantities.items():
            held.setdefault(line, []).append(q)
        gaps = {
            line: math.fsum(held.get(line, ())) - (self.received(line) - self.delivered(line))
            for line in self.lines()
        }
        excess = []
        for line, pool in sorted({(line, pool) for (line, pool, _) in self._flags}):
            over = self.flagged(line, pool) - self.at(line, pool)
            if over > QUANTITY_TOLERANCE:
                excess.append((line, pool.label(), over))
        return InventoryCheck(
            negative=tuple(negative),
            conservation_gaps=MappingProxyType(gaps),
            flag_excess=tuple(excess),
        )

    # Operations

    def receive(
        self,
        day: int,
        position: EventPosition,
        line: str,
        quantity: float,
        location: Location,
        reason: str,
    ) -> None:
        """Bring a quantity into inventory at a holding location (opening or release).

        Raises:
            LocationError: if the location is pending sale or sold awaiting delivery.
        """
        line = _check_line(line)
        quantity = _check_quantity(quantity)
        location = _check_location(location)
        if not location.is_holding:
            raise LocationError(f"cannot receive into {location.label()}")
        self._start(day, position, reason)
        self._add(line, location, quantity)
        self._received[line] = self.received(line) + quantity
        self._log(day, position, InventoryOperation.RECEIVE, line, quantity, None, location, reason)

    def move(
        self,
        day: int,
        position: EventPosition,
        line: str,
        quantity: float,
        source: Location,
        destination: Location,
        reason: str,
    ) -> None:
        """Move an unflagged quantity between holding locations (pledge, release, posting).

        Raises:
            LocationError: if either location is not a holding location, or they are equal.
            SoldQuantityError: if the move would take quantity flagged as sold.
            InsufficientQuantityError: if the source holds too little.
        """
        line = _check_line(line)
        quantity = _check_quantity(quantity)
        source, destination = _check_location(source), _check_location(destination)
        if not source.is_holding or not destination.is_holding:
            raise LocationError(
                f"move applies to free, pool and custodian locations, not "
                f"{source.label()} to {destination.label()}"
            )
        if source == destination:
            raise LocationError("source and destination are the same location")
        self._start(day, position, reason)
        self._take_unflagged(line, source, quantity)
        self._add(line, destination, quantity)
        self._log(
            day, position, InventoryOperation.MOVE, line, quantity, source, destination, reason
        )

    def reserve_for_sale(
        self, day: int, position: EventPosition, line: str, quantity: float, reason: str
    ) -> None:
        """Move a free quantity to pending sale at acceptance.

        Raises:
            InsufficientQuantityError: if the free quantity is too small.
        """
        line = _check_line(line)
        quantity = _check_quantity(quantity)
        self._start(day, position, reason)
        self._take_unflagged(line, FREE, quantity)
        self._add(line, PENDING_SALE, quantity)
        self._log(
            day,
            position,
            InventoryOperation.RESERVE_FOR_SALE,
            line,
            quantity,
            FREE,
            PENDING_SALE,
            reason,
        )

    def flag_sold(
        self,
        day: int,
        position: EventPosition,
        line: str,
        quantity: float,
        pool: Location,
        reason: str,
    ) -> None:
        """Flag an unflagged pooled quantity as accepted for unwind; it stays in the pool.

        Raises:
            LocationError: if the location is not a pool.
            InsufficientQuantityError: if the unflagged pool quantity is too small.
        """
        line = _check_line(line)
        quantity = _check_quantity(quantity)
        pool = _check_location(pool)
        if not pool.is_pool:
            raise LocationError(f"only pooled quantities are flagged as sold, not {pool.label()}")
        self._start(day, position, reason)
        self._require(self.unflagged(line, pool), quantity, line, pool)
        key = (line, pool, SaleStage.ACCEPTED)
        self._flags[key] = self._flags.get(key, 0.0) + quantity
        self._log(day, position, InventoryOperation.FLAG_SOLD, line, quantity, pool, pool, reason)

    def execute_sale(
        self,
        day: int,
        position: EventPosition,
        line: str,
        quantity: float,
        source: Location,
        reason: str,
    ) -> None:
        """Record execution of an accepted sale at the close.

        From pending sale the quantity moves to sold awaiting delivery. In a pool the
        accepted flag becomes executed and the quantity stays in the pool.

        Raises:
            LocationError: if the source is neither pending sale nor a pool.
            InsufficientQuantityError: if less than ``quantity`` is awaiting execution.
        """
        line = _check_line(line)
        quantity = _check_quantity(quantity)
        source = _check_location(source)
        if source == PENDING_SALE:
            self._start(day, position, reason)
            self._take(line, PENDING_SALE, quantity)
            self._add(line, SOLD_AWAITING_DELIVERY, quantity)
            destination = SOLD_AWAITING_DELIVERY
        elif source.is_pool:
            self._start(day, position, reason)
            accepted = (line, source, SaleStage.ACCEPTED)
            self._require(self._flags.get(accepted, 0.0), quantity, line, source)
            executed = (line, source, SaleStage.EXECUTED)
            self._flags[accepted] = self._flags[accepted] - quantity
            self._flags[executed] = self._flags.get(executed, 0.0) + quantity
            destination = source
        else:
            raise LocationError(f"no sale awaits execution at {source.label()}")
        self._log(
            day,
            position,
            InventoryOperation.EXECUTE_SALE,
            line,
            quantity,
            source,
            destination,
            reason,
        )

    def deliver(
        self,
        day: int,
        position: EventPosition,
        line: str,
        quantity: float,
        source: Location,
        reason: str,
    ) -> None:
        """Deliver a quantity out of inventory.

        Sources: sold awaiting delivery (sale settlement); a pool, from quantity whose sale
        has executed (unwind settlement); a custodian, from unflagged quantity (independent
        amount applied by the secured party).

        Raises:
            LocationError: if the source is free, pending sale, or another location.
            InsufficientQuantityError: if the deliverable quantity is too small.
        """
        line = _check_line(line)
        quantity = _check_quantity(quantity)
        source = _check_location(source)
        if source == SOLD_AWAITING_DELIVERY or source.kind is LocationKind.CUSTODIAN:
            self._start(day, position, reason)
            self._take(line, source, quantity)
        elif source.is_pool:
            self._start(day, position, reason)
            executed = (line, source, SaleStage.EXECUTED)
            self._require(self._flags.get(executed, 0.0), quantity, line, source)
            self._require(self.at(line, source), quantity, line, source)
            self._flags[executed] = self._flags[executed] - quantity
            self._quantities[(line, source)] = self.at(line, source) - quantity
        else:
            raise LocationError(f"cannot deliver out of inventory from {source.label()}")
        self._delivered[line] = self.delivered(line) + quantity
        self._log(day, position, InventoryOperation.DELIVER, line, quantity, source, None, reason)

    # Internals

    def _start(self, day: int, position: EventPosition, reason: str) -> None:
        self._holdings_view = None
        self._flags_view = None
        if not isinstance(reason, str) or not reason.strip():
            raise InventoryError("every inventory operation states a reason")
        try:
            moment = Moment(day, position)
        except MomentError as error:
            raise InventoryError(str(error)) from error
        if self._records and moment < self._records[-1].moment:
            raise OrderingError(
                f"operation at {moment.label()} precedes the last at "
                f"{self._records[-1].moment.label()}"
            )

    @staticmethod
    def _require(available: float, quantity: float, line: str, location: Location) -> None:
        if available - quantity < -QUANTITY_TOLERANCE:
            raise InsufficientQuantityError(
                f"{quantity:.15g} of {line} needed at {location.label()}, "
                f"{available:.15g} available"
            )

    def _take(self, line: str, location: Location, quantity: float) -> None:
        held = self.at(line, location)
        self._require(held, quantity, line, location)
        self._quantities[(line, location)] = held - quantity

    def _take_unflagged(self, line: str, location: Location, quantity: float) -> None:
        if location.is_pool:
            available = self.unflagged(line, location)
            short = available - quantity < -QUANTITY_TOLERANCE
            if short and self.at(line, location) - quantity >= -QUANTITY_TOLERANCE:
                raise SoldQuantityError(
                    f"{line} in {location.label()} is flagged as sold and cannot be "
                    f"released or substituted"
                )
            self._require(available, quantity, line, location)
        self._take(line, location, quantity)

    def _add(self, line: str, location: Location, quantity: float) -> None:
        self._quantities[(line, location)] = self.at(line, location) + quantity

    def _log(
        self,
        day: int,
        position: EventPosition,
        operation: InventoryOperation,
        line: str,
        quantity: float,
        source: Location | None,
        destination: Location | None,
        reason: str,
    ) -> None:
        self._holdings_view = None
        self._flags_view = None
        self._records.append(
            InventoryRecord(
                day=day,
                position=position,
                operation=operation,
                line=line,
                quantity=quantity,
                source=source,
                destination=destination,
                reason=reason,
            )
        )
