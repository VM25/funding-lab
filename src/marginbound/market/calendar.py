"""US government securities business-day calendar and the simulation grid.

Inside the configured window (the as-of date to the last grid date, close-out extension
included) a date is a business day when it is a weekday that is not in the configured
holiday list. Outside that window the rule-based US bond-market holidays apply, from
2018 through 2036.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from marginbound.config.schema import BusinessDayConvention, TimeSettings
from marginbound.config.timegrid import TimeGrid, grid_from_settings
from marginbound.data.calendars import (
    US_BOND_CALENDAR_EXTENDED,
    CalendarCoverageError,
    MarketCalendar,
)

_ONE_DAY = dt.timedelta(days=1)
_SATURDAY = 5


class BusinessCalendarError(ValueError):
    """Raised for an invalid calendar or a date outside the calendar's coverage."""


@dataclass(frozen=True, slots=True)
class BusinessCalendar:
    """Business days of the US government securities market.

    Attributes:
        configured_holidays: Weekday holidays that govern inside the configured window.
        configured_start: First date of the configured window.
        configured_end: Last date of the configured window.
        rule_calendar: Rule-based bond-market holidays used outside the window.
    """

    configured_holidays: frozenset[dt.date]
    configured_start: dt.date
    configured_end: dt.date
    rule_calendar: MarketCalendar = US_BOND_CALENDAR_EXTENDED

    def __post_init__(self) -> None:
        if self.configured_end < self.configured_start:
            raise BusinessCalendarError("configured window end precedes its start")
        for day in self.configured_holidays:
            if not self.configured_start <= day <= self.configured_end:
                raise BusinessCalendarError(
                    f"configured holiday {day.isoformat()} lies outside the configured window"
                )
            if day.weekday() >= _SATURDAY:
                raise BusinessCalendarError(f"configured holiday {day.isoformat()} is a weekend")

    @classmethod
    def from_time_settings(cls, settings: TimeSettings) -> BusinessCalendar:
        """Calendar whose configured window runs from the as-of date to the last grid date."""
        return cls(
            configured_holidays=frozenset(settings.holidays),
            configured_start=settings.as_of,
            configured_end=settings.last_grid_date,
        )

    def in_configured_window(self, day: dt.date) -> bool:
        """True when the configured holiday list governs the date."""
        return self.configured_start <= day <= self.configured_end

    def is_business_day(self, day: dt.date) -> bool:
        """True when the date is a weekday and not a holiday.

        Raises:
            BusinessCalendarError: If the date is outside the window and the rule coverage.
        """
        if day.weekday() >= _SATURDAY:
            return False
        if self.in_configured_window(day):
            return day not in self.configured_holidays
        try:
            return not self.rule_calendar.is_closure(day)
        except CalendarCoverageError as exc:
            raise BusinessCalendarError(str(exc)) from None

    def next_business_day(self, day: dt.date) -> dt.date:
        """First business day strictly after the date."""
        probe = day + _ONE_DAY
        while not self.is_business_day(probe):
            probe += _ONE_DAY
        return probe

    def previous_business_day(self, day: dt.date) -> dt.date:
        """Last business day strictly before the date."""
        probe = day - _ONE_DAY
        while not self.is_business_day(probe):
            probe -= _ONE_DAY
        return probe

    def add_business_days(self, day: dt.date, n: int) -> dt.date:
        """The n-th business day after the date (before it for negative n).

        The date itself is returned when n is zero, whether or not it is a business day.
        """
        for _ in range(abs(n)):
            day = self.next_business_day(day) if n > 0 else self.previous_business_day(day)
        return day

    def adjust(self, day: dt.date, convention: BusinessDayConvention) -> dt.date:
        """Adjust a contractual date to a business day.

        Following moves a non-business day to the next business day; modified following
        does the same unless that crosses into the next month, in which case it moves to
        the preceding business day.
        """
        if convention is BusinessDayConvention.UNADJUSTED or self.is_business_day(day):
            return day
        following = self.next_business_day(day)
        if convention is BusinessDayConvention.FOLLOWING or following.month == day.month:
            return following
        return self.previous_business_day(day)

    def nth_business_day_of_month(self, year: int, month: int, n: int) -> dt.date:
        """The n-th business day (1-based) of a calendar month.

        Raises:
            BusinessCalendarError: If n is not positive or the month has fewer business days.
        """
        if n < 1:
            raise BusinessCalendarError("n must be at least 1")
        probe = dt.date(year, month, 1)
        count = 0
        while probe.month == month:
            if self.is_business_day(probe):
                count += 1
                if count == n:
                    return probe
            probe += _ONE_DAY
        raise BusinessCalendarError(f"{year}-{month:02d} has fewer than {n} business days")

    def business_days_between(self, start: dt.date, end: dt.date) -> int:
        """Business days d with start < d <= end; the negative count when end < start."""
        if end < start:
            return -self.business_days_between(end, start)
        count = 0
        probe = start + _ONE_DAY
        while probe <= end:
            if self.is_business_day(probe):
                count += 1
            probe += _ONE_DAY
        return count

    def business_days(self, start: dt.date, end: dt.date) -> tuple[dt.date, ...]:
        """Business days in the closed interval [start, end], ascending."""
        days: list[dt.date] = []
        probe = start
        while probe <= end:
            if self.is_business_day(probe):
                days.append(probe)
            probe += _ONE_DAY
        return tuple(days)


def simulation_grid(settings: TimeSettings) -> TimeGrid:
    """Grid of day 0 (the as-of date) to the last grid day, close-out extension included.

    ``TimeGrid.date_of(k)`` is the date of day k and ``TimeGrid.calendar_gap(k)`` the
    calendar days since day k - 1.

    Raises:
        BusinessCalendarError: If the grid disagrees with the business calendar.
    """
    grid = grid_from_settings(settings)
    calendar = BusinessCalendar.from_time_settings(settings)
    expected = _consecutive_business_days(calendar, settings.as_of, grid.last_day)
    if grid.dates != expected:
        raise BusinessCalendarError("time grid disagrees with the business calendar")
    return grid


def _consecutive_business_days(
    calendar: BusinessCalendar, as_of: dt.date, n_days: int
) -> tuple[dt.date, ...]:
    dates = [as_of]
    for _ in range(n_days):
        dates.append(calendar.next_business_day(dates[-1]))
    return tuple(dates)
