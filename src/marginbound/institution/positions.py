"""Positions of a business day in the timed event order.

Events on a business day are totally ordered. An obligation can be met only from resources
that settled at a strictly earlier position. Clock times are New York labels for the order;
the order itself governs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Final


class OrderingError(ValueError):
    """Raised when a record is posted at a position earlier than the last one recorded."""


class MomentError(ValueError):
    """Raised when a day is not a non-negative integer or a position is not an EventPosition."""


class EventPosition(IntEnum):
    """Totally ordered positions of one business day."""

    OPEN = 1
    """Prior-close marks final; interest and fees accrue for the calendar days elapsed."""
    DEFAULT_AND_TERMINATION = 2
    """Dealer default determination, close-out dates, optional NAV-decline termination."""
    SCHEDULED_FLOWS = 3
    """Sale settlements, coupons, maturities, payment dates and releases identified."""
    NOTIFICATIONS = 4
    """Margin calls, coverage tests, rollover and availability notices."""
    DECISION = 5
    """The single decision point of the day."""
    SECURITIES_INFLOWS = 6
    """Securities window: prior-day sales settle, coupons arrive, released cash is paid."""
    UNWINDS = 7
    """Pledged securities sold the prior day settle against amounts due to the lender."""
    DRAWS = 8
    """Uncommitted borrowing and standby draws settle."""
    SECURED_FUNDING_PAYMENTS = 9
    """Overnight, incremental, term and standby principal and interest payments."""
    SECURITIES_TOP_UPS = 10
    """Securities delivered to the repo pool, then the standby pool."""
    INDEPENDENT_AMOUNT_DELIVERIES = 11
    """Securities delivered as independent amount, by dealer."""
    SECURITIES_DEADLINE = 12
    """Securities-window obligations judged; releases and substitutions complete."""
    CLOSE = 13
    """Day marks realised; accepted sales execute; instruments revalued."""
    CASH_DEADLINE = 14
    """Coverage deficits in cash, variation margin, close-out amounts, interest, fees."""
    RECORD = 15
    """Failure records finalised."""
    RECONCILIATION = 16
    """Assets less liabilities against NAV; inventory conservation; insolvency test."""

    @property
    def step(self) -> str:
        """Step label of the position in the event order, for example ``"6c"``."""
        return _STEP_LABELS[self]

    @property
    def clock(self) -> str | None:
        """New York clock label, or None for a sub-step inside the securities window."""
        return _CLOCK_LABELS[self]


_STEP_LABELS: Final[dict[EventPosition, str]] = {
    EventPosition.OPEN: "1",
    EventPosition.DEFAULT_AND_TERMINATION: "2",
    EventPosition.SCHEDULED_FLOWS: "3",
    EventPosition.NOTIFICATIONS: "4",
    EventPosition.DECISION: "5",
    EventPosition.SECURITIES_INFLOWS: "6a",
    EventPosition.UNWINDS: "6a'",
    EventPosition.DRAWS: "6b",
    EventPosition.SECURED_FUNDING_PAYMENTS: "6c",
    EventPosition.SECURITIES_TOP_UPS: "6d",
    EventPosition.INDEPENDENT_AMOUNT_DELIVERIES: "6e",
    EventPosition.SECURITIES_DEADLINE: "7",
    EventPosition.CLOSE: "8",
    EventPosition.CASH_DEADLINE: "9",
    EventPosition.RECORD: "10",
    EventPosition.RECONCILIATION: "11",
}

_CLOCK_LABELS: Final[dict[EventPosition, str | None]] = {
    EventPosition.OPEN: "08:00",
    EventPosition.DEFAULT_AND_TERMINATION: "08:30",
    EventPosition.SCHEDULED_FLOWS: "09:00",
    EventPosition.NOTIFICATIONS: "10:00",
    EventPosition.DECISION: "10:30",
    EventPosition.SECURITIES_INFLOWS: "11:00",
    EventPosition.UNWINDS: None,
    EventPosition.DRAWS: None,
    EventPosition.SECURED_FUNDING_PAYMENTS: None,
    EventPosition.SECURITIES_TOP_UPS: None,
    EventPosition.INDEPENDENT_AMOUNT_DELIVERIES: None,
    EventPosition.SECURITIES_DEADLINE: "15:15",
    EventPosition.CLOSE: "16:00",
    EventPosition.CASH_DEADLINE: "18:45",
    EventPosition.RECORD: "19:00",
    EventPosition.RECONCILIATION: None,
}


@dataclass(frozen=True, slots=True, order=True)
class Moment:
    """A position in the event order of a given day. Day 0 is the opening state at ``t0``.

    Moments order by day, then by position.

    Raises:
        MomentError: if the day is not a non-negative integer (booleans excluded) or the
            position is not an EventPosition.
    """

    day: int
    position: EventPosition

    def __post_init__(self) -> None:
        if isinstance(self.day, bool) or not isinstance(self.day, int):
            raise MomentError(f"day must be an integer day index, got {self.day!r}")
        if self.day < 0:
            raise MomentError(f"day must be non-negative, got {self.day}")
        if not isinstance(self.position, EventPosition):
            raise MomentError(f"position must be an EventPosition, got {self.position!r}")

    def label(self) -> str:
        """Readable label such as ``"day 5, step 6c"``."""
        return f"day {self.day}, step {self.position.step}"


def order_key(day: int, position: EventPosition) -> tuple[int, int]:
    """Sort key placing ``(day, position)`` in the timed event order."""
    moment = Moment(day, position)
    return (moment.day, int(moment.position))


def strictly_before(first: Moment, second: Moment) -> bool:
    """True when ``first`` settles strictly earlier than ``second`` in the event order.

    A resource settled at ``first`` can meet an obligation judged at ``second`` only if
    this is true.
    """
    return first < second
