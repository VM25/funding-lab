"""US bond-market and equity-market holiday calendars: rules and listed dates."""

from datetime import date

import pytest

from marginbound.data.calendars import (
    BOND_OPEN_EXCEPTIONS,
    BOND_SPECIAL_CLOSURES,
    CALENDAR_COVERAGE,
    EQUITY_SPECIAL_CLOSURES,
    US_BOND_CALENDAR,
    US_EQUITY_CALENDAR,
    CalendarCoverageError,
    DatedNote,
    build_calendar,
    easter_sunday,
    good_friday,
    last_weekday,
    nth_weekday,
)
from marginbound.data.sources import DateWindow


@pytest.mark.parametrize(
    ("year", "expected"),
    [
        (2018, date(2018, 4, 1)),
        (2019, date(2019, 4, 21)),
        (2021, date(2021, 4, 4)),
        (2024, date(2024, 3, 31)),
        (2025, date(2025, 4, 20)),
        (2026, date(2026, 4, 5)),
    ],
)
def test_easter_sunday(year: int, expected: date) -> None:
    assert easter_sunday(year) == expected
    assert good_friday(year) == date.fromordinal(expected.toordinal() - 2)


def test_weekday_helpers() -> None:
    assert nth_weekday(2024, 1, 0, 3) == date(2024, 1, 15)
    assert nth_weekday(2025, 11, 3, 4) == date(2025, 11, 27)
    assert last_weekday(2024, 5, 0) == date(2024, 5, 27)
    assert last_weekday(2025, 12, 3) == date(2025, 12, 25)
    with pytest.raises(ValueError, match="no weekday"):
        nth_weekday(2024, 2, 0, 5)
    with pytest.raises(ValueError, match="positive"):
        nth_weekday(2024, 2, 0, 0)


# (date, bond market closed, equity market closed)
KNOWN_DATES = [
    (date(2018, 1, 1), True, True),  # New Year's Day
    (date(2018, 11, 12), True, False),  # Veterans Day on Sunday, observed Monday
    (date(2018, 12, 5), True, True),  # national day of mourning
    (date(2020, 7, 3), True, True),  # Independence Day on Saturday, observed Friday
    (date(2021, 4, 2), False, True),  # Good Friday, bond market early close
    (date(2021, 6, 18), False, False),  # Juneteenth not yet a market holiday
    (date(2021, 12, 24), True, True),  # Christmas on Saturday, observed Friday
    (date(2021, 12, 31), False, False),  # New Year's Day on Saturday, not observed
    (date(2022, 6, 20), True, True),  # Juneteenth on Sunday, observed Monday
    (date(2023, 1, 2), True, True),  # New Year's Day on Sunday, observed Monday
    (date(2023, 4, 7), False, True),  # Good Friday, bond market early close
    (date(2023, 11, 10), False, False),  # Veterans Day on Saturday, not observed
    (date(2024, 3, 29), True, True),  # Good Friday
    (date(2024, 10, 14), True, False),  # Columbus Day
    (date(2024, 11, 11), True, False),  # Veterans Day
    (date(2025, 1, 9), False, True),  # national day of mourning, bond market open
    (date(2025, 1, 20), True, True),  # Martin Luther King Jr. Day
    (date(2025, 11, 27), True, True),  # Thanksgiving Day
    (date(2025, 11, 28), False, False),  # day after Thanksgiving, early close only
    (date(2026, 4, 3), False, True),  # Good Friday, bond market early close
    (date(2026, 7, 3), True, True),  # Independence Day on Saturday, observed Friday
]


def test_good_friday_2026_is_a_bond_market_open_exception() -> None:
    day = date(2026, 4, 3)
    assert good_friday(2026) == day
    notes = {n.day: n.note for n in BOND_OPEN_EXCEPTIONS}
    assert "SIFMA" in notes[day]
    assert "early close" in notes[day]
    assert US_BOND_CALENDAR.is_open(day)
    assert US_EQUITY_CALENDAR.holidays[day] == "Good Friday"


@pytest.mark.parametrize(("day", "bond", "equity"), KNOWN_DATES)
def test_known_dates(day: date, bond: bool, equity: bool) -> None:
    assert US_BOND_CALENDAR.is_closure(day) is bond
    assert US_EQUITY_CALENDAR.is_closure(day) is equity
    assert US_BOND_CALENDAR.is_open(day) is not bond
    assert US_EQUITY_CALENDAR.is_open(day) is not equity


def test_weekends_are_not_open_and_not_closures() -> None:
    saturday = date(2024, 1, 6)
    assert not US_BOND_CALENDAR.is_closure(saturday)
    assert not US_BOND_CALENDAR.is_open(saturday)
    assert all(d.weekday() < 5 for d in US_BOND_CALENDAR.holidays)
    assert all(d.weekday() < 5 for d in US_EQUITY_CALENDAR.holidays)


def test_bond_calendar_contains_every_equity_closure_except_listed() -> None:
    bond = set(US_BOND_CALENDAR.holidays)
    equity = set(US_EQUITY_CALENDAR.holidays)
    expected_equity_only = {n.day for n in BOND_OPEN_EXCEPTIONS} | {date(2025, 1, 9)}
    assert equity - bond == expected_equity_only
    bond_only = bond - equity
    assert {US_BOND_CALENDAR.holidays[d] for d in bond_only} == {"Columbus Day", "Veterans Day"}


def test_special_closures_carry_source_notes() -> None:
    for item in (*BOND_SPECIAL_CLOSURES, *EQUITY_SPECIAL_CLOSURES, *BOND_OPEN_EXCEPTIONS):
        assert item.note
    assert US_EQUITY_CALENDAR.holidays[date(2025, 1, 9)].startswith("National day of mourning")


def test_closures_in_window_and_coverage() -> None:
    window = DateWindow(date(2024, 11, 1), date(2024, 11, 30))
    assert US_BOND_CALENDAR.closures(window) == (date(2024, 11, 11), date(2024, 11, 28))
    assert US_EQUITY_CALENDAR.closures(window) == (date(2024, 11, 28),)
    assert US_BOND_CALENDAR.coverage == CALENDAR_COVERAGE
    with pytest.raises(CalendarCoverageError):
        US_BOND_CALENDAR.is_closure(date(2027, 1, 1))
    with pytest.raises(CalendarCoverageError):
        US_EQUITY_CALENDAR.closures(DateWindow(date(2017, 12, 1), date(2018, 1, 31)))


def test_closures_checksum_is_stable_and_distinct() -> None:
    assert US_BOND_CALENDAR.closures_sha256() == US_BOND_CALENDAR.closures_sha256()
    assert US_BOND_CALENDAR.closures_sha256() != US_EQUITY_CALENDAR.closures_sha256()


def _rule_jan_1(year: int) -> date:
    return date(year, 1, 1)


COVERAGE_2024 = DateWindow(date(2024, 1, 1), date(2024, 12, 31))


def test_build_calendar_rejects_inconsistent_lists() -> None:
    rules = (("New Year's Day", _rule_jan_1),)
    with pytest.raises(ValueError, match="not a rule holiday"):
        build_calendar("x", "x", rules, (), (), (DatedNote(date(2024, 1, 2), "n"),), COVERAGE_2024)
    with pytest.raises(ValueError, match="duplicates"):
        build_calendar("x", "x", rules, (), (DatedNote(date(2024, 1, 1), "n"),), (), COVERAGE_2024)
    with pytest.raises(ValueError, match="weekends"):
        build_calendar("x", "x", rules, (), (DatedNote(date(2024, 1, 6), "n"),), (), COVERAGE_2024)


def test_build_calendar_applies_open_exception() -> None:
    rules = (("New Year's Day", _rule_jan_1),)
    calendar = build_calendar(
        "x", "x", rules, (), (), (DatedNote(date(2024, 1, 1), "open"),), COVERAGE_2024
    )
    assert not calendar.is_closure(date(2024, 1, 1))
    assert calendar.holidays == {}
