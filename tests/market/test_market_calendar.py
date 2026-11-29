"""Business calendar and simulation grid."""

import datetime as dt

import pytest
from hypothesis import given
from hypothesis import strategies as st
from market_testing import reference_time

from marginbound.config.schema import BusinessDayConvention
from marginbound.market.calendar import BusinessCalendar, BusinessCalendarError, simulation_grid

D = dt.date
MF = BusinessDayConvention.MODIFIED_FOLLOWING
FOLLOWING = BusinessDayConvention.FOLLOWING
UNADJUSTED = BusinessDayConvention.UNADJUSTED


def calendar() -> BusinessCalendar:
    return BusinessCalendar.from_time_settings(reference_time())


GRID_FACTS = [
    (0, D(2025, 12, 31)),
    (1, D(2026, 1, 2)),
    (5, D(2026, 1, 8)),
    (10, D(2026, 1, 15)),
    (20, D(2026, 1, 30)),
    (21, D(2026, 2, 2)),
    (23, D(2026, 2, 4)),
    (30, D(2026, 2, 13)),
    (40, D(2026, 3, 2)),
]


@pytest.mark.parametrize(("day", "date"), GRID_FACTS)
def test_grid_dates(day: int, date: dt.date) -> None:
    grid = simulation_grid(reference_time())
    assert grid.date_of(day) == date
    assert calendar().add_business_days(D(2025, 12, 31), day) == date
    assert calendar().business_days_between(D(2025, 12, 31), date) == day


def test_grid_length_and_gaps() -> None:
    grid = simulation_grid(reference_time())
    assert grid.last_day == 40
    assert grid.calendar_gap(1) == 2
    assert grid.calendar_gap(12) == 4
    assert grid.date_of(11) == D(2026, 1, 16)
    assert grid.date_of(12) == D(2026, 1, 20)
    gaps = grid.calendar_gaps()
    assert len(gaps) == 40
    assert sum(gaps) == (D(2026, 3, 2) - D(2025, 12, 31)).days
    assert set(gaps) <= {1, 2, 3, 4}


def test_configured_window() -> None:
    cal = calendar()
    assert cal.configured_start == D(2025, 12, 31)
    assert cal.configured_end == D(2026, 3, 2)
    for holiday in (D(2026, 1, 1), D(2026, 1, 19), D(2026, 2, 16)):
        assert not cal.is_business_day(holiday)
    assert cal.is_business_day(D(2026, 1, 2))


def test_configured_list_governs_inside_window() -> None:
    cal = BusinessCalendar(frozenset(), D(2026, 1, 1), D(2026, 1, 31))
    assert cal.is_business_day(D(2026, 1, 1))
    assert cal.is_business_day(D(2026, 1, 19))
    assert not cal.is_business_day(D(2026, 2, 16))


def test_rule_holidays_outside_window() -> None:
    cal = calendar()
    assert not cal.is_business_day(D(2026, 5, 25))  # Memorial Day
    assert not cal.is_business_day(D(2030, 4, 19))  # Good Friday
    assert cal.is_business_day(D(2026, 4, 3))  # Good Friday 2026, bond market open
    assert not cal.is_business_day(D(2031, 1, 1))
    assert not cal.is_business_day(D(2025, 12, 25))


def test_coverage_limit() -> None:
    with pytest.raises(BusinessCalendarError):
        calendar().is_business_day(D(2037, 1, 2))


def test_invalid_configuration() -> None:
    with pytest.raises(BusinessCalendarError, match="outside"):
        BusinessCalendar(frozenset({D(2026, 4, 1)}), D(2026, 1, 1), D(2026, 3, 1))
    with pytest.raises(BusinessCalendarError, match="weekend"):
        BusinessCalendar(frozenset({D(2026, 1, 3)}), D(2026, 1, 1), D(2026, 3, 1))
    with pytest.raises(BusinessCalendarError, match="precedes"):
        BusinessCalendar(frozenset(), D(2026, 3, 1), D(2026, 1, 1))


def test_next_and_previous() -> None:
    cal = calendar()
    assert cal.next_business_day(D(2025, 12, 31)) == D(2026, 1, 2)
    assert cal.previous_business_day(D(2026, 1, 2)) == D(2025, 12, 31)
    assert cal.next_business_day(D(2026, 1, 16)) == D(2026, 1, 20)
    assert cal.previous_business_day(D(2026, 1, 20)) == D(2026, 1, 16)


def test_add_business_days_negative_and_zero() -> None:
    cal = calendar()
    assert cal.add_business_days(D(2026, 1, 20), -1) == D(2026, 1, 16)
    assert cal.add_business_days(D(2026, 2, 13), -30) == D(2025, 12, 31)
    assert cal.add_business_days(D(2026, 1, 3), 0) == D(2026, 1, 3)
    assert cal.business_days_between(D(2026, 2, 13), D(2025, 12, 31)) == -30


def test_adjust_conventions() -> None:
    cal = calendar()
    assert cal.adjust(D(2031, 1, 5), MF) == D(2031, 1, 6)
    assert cal.adjust(D(2031, 1, 5), FOLLOWING) == D(2031, 1, 6)
    # 2026-05-31 is a Sunday: following crosses into June, modified following goes back.
    assert cal.adjust(D(2026, 5, 31), FOLLOWING) == D(2026, 6, 1)
    assert cal.adjust(D(2026, 5, 31), MF) == D(2026, 5, 29)
    # 2026-10-31 is a Saturday.
    assert cal.adjust(D(2026, 10, 31), FOLLOWING) == D(2026, 11, 2)
    assert cal.adjust(D(2026, 10, 31), MF) == D(2026, 10, 30)
    assert cal.adjust(D(2026, 1, 1), MF) == D(2026, 1, 2)
    assert cal.adjust(D(2026, 1, 3), UNADJUSTED) == D(2026, 1, 3)
    assert cal.adjust(D(2026, 1, 2), MF) == D(2026, 1, 2)


def test_nth_business_day_of_month() -> None:
    cal = calendar()
    assert cal.nth_business_day_of_month(2026, 2, 3) == D(2026, 2, 4)
    assert cal.nth_business_day_of_month(2026, 1, 1) == D(2026, 1, 2)
    with pytest.raises(BusinessCalendarError):
        cal.nth_business_day_of_month(2026, 2, 0)
    with pytest.raises(BusinessCalendarError):
        cal.nth_business_day_of_month(2026, 2, 23)


def test_business_days_listing() -> None:
    cal = calendar()
    days = cal.business_days(D(2025, 12, 31), D(2026, 3, 2))
    assert days == simulation_grid(reference_time()).dates


DATES = st.dates(min_value=D(2019, 1, 1), max_value=D(2035, 12, 31))


# Rule coverage runs 2018-01-01 to 2036-12-31. A move of 300 business days spans at
# most about 440 calendar days, so start dates keep a margin of more than 540 days
# from either end and every walk stays inside coverage.
ROUND_TRIP_DATES = st.dates(min_value=D(2019, 7, 1), max_value=D(2035, 6, 30))


@given(ROUND_TRIP_DATES, st.integers(min_value=-300, max_value=300))
def test_add_business_days_round_trip(day: dt.date, n: int) -> None:
    cal = calendar()
    start = cal.adjust(day, FOLLOWING)
    end = cal.add_business_days(start, n)
    assert cal.is_business_day(end)
    assert cal.business_days_between(start, end) == n
    assert cal.add_business_days(end, -n) == start


@given(DATES)
def test_adjusted_dates_are_business_days(day: dt.date) -> None:
    cal = calendar()
    following = cal.adjust(day, FOLLOWING)
    modified = cal.adjust(day, MF)
    assert cal.is_business_day(following)
    assert cal.is_business_day(modified)
    assert modified.month == day.month
    if cal.is_business_day(day):
        assert following == modified == day
    elif following.month == day.month:
        assert modified == following == cal.next_business_day(day)
    else:
        assert modified == cal.previous_business_day(day)
