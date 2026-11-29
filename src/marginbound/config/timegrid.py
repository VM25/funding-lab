"""Business-day simulation grid.

Day 0 is the as-of date; days 1..n are the following business days. A business day is
a weekday that is not in the holiday list.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass, field

from marginbound.config.schema import BusinessDayConvention, TimeSettings


class CalendarError(ValueError):
    """Raised for a date that is not on the grid or a calendar that cannot be built."""


def is_business_day(day: dt.date, holidays: Iterable[dt.date]) -> bool:
    """True when the date is a weekday and not a listed holiday."""
    return day.weekday() < 5 and day not in set(holidays)


def next_business_day(day: dt.date, holidays: Iterable[dt.date]) -> dt.date:
    """First business day strictly after the date."""
    holiday_set = frozenset(holidays)
    probe = day + dt.timedelta(days=1)
    while not is_business_day(probe, holiday_set):
        probe += dt.timedelta(days=1)
    return probe


def add_business_days(day: dt.date, n: int, holidays: Iterable[dt.date]) -> dt.date:
    """The n-th business day after the date; the date itself when n is zero."""
    if n < 0:
        raise CalendarError("n must be non-negative")
    holiday_set = frozenset(holidays)
    for _ in range(n):
        day = next_business_day(day, holiday_set)
    return day


def adjust(day: dt.date, convention: BusinessDayConvention, holidays: Iterable[dt.date]) -> dt.date:
    """Adjust a contractual date to a business day under a convention."""
    holiday_set = frozenset(holidays)
    if convention is BusinessDayConvention.UNADJUSTED or is_business_day(day, holiday_set):
        return day
    following = next_business_day(day, holiday_set)
    if convention is BusinessDayConvention.FOLLOWING or following.month == day.month:
        return following
    probe = day - dt.timedelta(days=1)
    while not is_business_day(probe, holiday_set):
        probe -= dt.timedelta(days=1)
    return probe


def nth_business_day_of_month(
    year: int, month: int, n: int, holidays: Iterable[dt.date]
) -> dt.date:
    """The n-th business day (1-based) of a calendar month."""
    if n < 1:
        raise CalendarError("n must be at least 1")
    holiday_set = frozenset(holidays)
    probe = dt.date(year, month, 1)
    count = 0
    while probe.month == month:
        if is_business_day(probe, holiday_set):
            count += 1
            if count == n:
                return probe
        probe += dt.timedelta(days=1)
    raise CalendarError(f"{year}-{month:02d} has fewer than {n} business days")


@dataclass(frozen=True, slots=True)
class TimeGrid:
    """Business days from the as-of date (day 0) to the last grid day."""

    dates: tuple[dt.date, ...]
    holidays: frozenset[dt.date]
    _index: dict[dt.date, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.dates) < 2:
            raise CalendarError("a grid needs the as-of date and at least one business day")
        if any(
            later <= earlier for earlier, later in zip(self.dates, self.dates[1:], strict=False)
        ):
            raise CalendarError("grid dates must be strictly increasing")
        object.__setattr__(self, "_index", {day: i for i, day in enumerate(self.dates)})

    @property
    def last_day(self) -> int:
        """Index of the last grid day."""
        return len(self.dates) - 1

    def date_of(self, day: int) -> dt.date:
        """Calendar date of a day index."""
        if not 0 <= day <= self.last_day:
            raise CalendarError(f"day {day} is outside the grid 0..{self.last_day}")
        return self.dates[day]

    def day_of(self, date: dt.date) -> int:
        """Day index of a calendar date that is on the grid."""
        try:
            return self._index[date]
        except KeyError:
            raise CalendarError(f"{date.isoformat()} is not a business day on the grid") from None

    def contains(self, date: dt.date) -> bool:
        """True when the date is a grid day."""
        return date in self._index

    def calendar_gap(self, day: int) -> int:
        """Calendar days between the previous grid day and this one (day >= 1)."""
        if day < 1:
            raise CalendarError("the calendar gap is defined from day 1")
        return (self.date_of(day) - self.date_of(day - 1)).days

    def calendar_gaps(self) -> tuple[int, ...]:
        """Calendar gaps preceding days 1..last_day, in order."""
        return tuple(self.calendar_gap(day) for day in range(1, self.last_day + 1))


def build_time_grid(
    as_of: dt.date, start: dt.date, n_days: int, holidays: Iterable[dt.date]
) -> TimeGrid:
    """Grid with day 0 = as-of date and n_days business days starting at start."""
    holiday_set = frozenset(holidays)
    if n_days < 1:
        raise CalendarError("n_days must be at least 1")
    if not is_business_day(start, holiday_set):
        raise CalendarError(f"start {start.isoformat()} is not a business day")
    if start <= as_of:
        raise CalendarError("start must be after the as-of date")
    if next_business_day(as_of, holiday_set) != start:
        raise CalendarError("start must be the first business day after the as-of date")
    dates = [as_of, start]
    while len(dates) < n_days + 1:
        dates.append(next_business_day(dates[-1], holiday_set))
    return TimeGrid(dates=tuple(dates), holidays=holiday_set)


def grid_from_settings(settings: TimeSettings) -> TimeGrid:
    """Grid covering the horizon and the close-out extension."""
    return build_time_grid(settings.as_of, settings.start, settings.grid_days, settings.holidays)
