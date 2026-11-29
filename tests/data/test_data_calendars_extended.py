"""Extended US bond-market calendar through 2036."""

from datetime import date, timedelta

import pytest

from marginbound.data.calendars import (
    CALENDAR_COVERAGE,
    EXTENDED_COVERAGE,
    US_BOND_CALENDAR,
    US_BOND_CALENDAR_EXTENDED,
    CalendarCoverageError,
    good_friday,
)


def test_extended_coverage_bounds() -> None:
    assert US_BOND_CALENDAR_EXTENDED.coverage == EXTENDED_COVERAGE
    assert EXTENDED_COVERAGE.start == CALENDAR_COVERAGE.start
    assert EXTENDED_COVERAGE.end == date(2036, 12, 31)
    with pytest.raises(CalendarCoverageError):
        US_BOND_CALENDAR_EXTENDED.is_closure(date(2037, 1, 1))


def test_extended_calendar_equals_data_calendar_on_data_coverage() -> None:
    inside = {d: n for d, n in US_BOND_CALENDAR_EXTENDED.holidays.items() if d.year <= 2026}
    assert inside == dict(US_BOND_CALENDAR.holidays)
    assert US_BOND_CALENDAR_EXTENDED.special_closures == US_BOND_CALENDAR.special_closures
    assert US_BOND_CALENDAR_EXTENDED.open_exceptions == US_BOND_CALENDAR.open_exceptions


def test_data_calendar_is_unchanged() -> None:
    assert US_BOND_CALENDAR.coverage == CALENDAR_COVERAGE
    with pytest.raises(CalendarCoverageError):
        US_BOND_CALENDAR.is_closure(date(2027, 1, 1))


# (date, closed)
EXTENDED_DATES = [
    (date(2027, 1, 1), True),  # New Year's Day, Friday
    (date(2027, 6, 18), True),  # Juneteenth on Saturday, observed Friday
    (date(2027, 7, 5), True),  # Independence Day on Sunday, observed Monday
    (date(2027, 12, 24), True),  # Christmas Day on Saturday, observed Friday
    (date(2027, 12, 31), False),  # New Year's Day 2028 on Saturday, not observed
    (date(2028, 11, 10), False),  # Veterans Day on Saturday, not observed
    (date(2029, 11, 12), True),  # Veterans Day on Sunday, observed Monday
    (date(2030, 4, 19), True),  # Good Friday
    (date(2031, 1, 1), True),  # New Year's Day, Wednesday
    (date(2031, 1, 6), False),  # first Monday of 2031
    (date(2033, 10, 10), True),  # Columbus Day, second Monday of October
    (date(2036, 4, 11), True),  # Good Friday
    (date(2036, 11, 27), True),  # Thanksgiving Day
]


@pytest.mark.parametrize(("day", "closed"), EXTENDED_DATES)
def test_extended_known_dates(day: date, closed: bool) -> None:
    assert US_BOND_CALENDAR_EXTENDED.is_closure(day) is closed


def test_every_year_has_the_rule_holidays() -> None:
    for year in range(2027, 2037):
        names = [n for d, n in US_BOND_CALENDAR_EXTENDED.holidays.items() if d.year == year]
        assert len(names) == len(set(names))
        expected = 12 if date(year, 11, 11).weekday() != 5 else 11
        if date(year, 1, 1).weekday() == 5:
            expected -= 1
        assert len(names) == expected, year
        assert good_friday(year) in US_BOND_CALENDAR_EXTENDED.holidays


def test_no_weekend_closures() -> None:
    day = date(2027, 1, 1)
    while day <= EXTENDED_COVERAGE.end:
        if day.weekday() >= 5:
            assert not US_BOND_CALENDAR_EXTENDED.is_closure(day)
        day += timedelta(days=1)
