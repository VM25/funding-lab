import datetime as dt

import pytest
from config_testing import reference_config

from marginbound.config.schema import BusinessDayConvention, FundConfig
from marginbound.config.timegrid import (
    CalendarError,
    adjust,
    build_time_grid,
    grid_from_settings,
    nth_business_day_of_month,
)


@pytest.fixture
def reference() -> FundConfig:
    return reference_config()


HOLIDAYS = (dt.date(2026, 1, 1), dt.date(2026, 1, 19), dt.date(2026, 2, 16))


def test_reference_grid_checkpoints(reference: FundConfig) -> None:
    grid = grid_from_settings(reference.time)
    assert grid.last_day == 40
    assert grid.date_of(0) == dt.date(2025, 12, 31)
    assert grid.date_of(1) == dt.date(2026, 1, 2)
    assert grid.date_of(10) == dt.date(2026, 1, 15)
    assert grid.date_of(20) == dt.date(2026, 1, 30)
    assert grid.date_of(30) == dt.date(2026, 2, 13)
    assert grid.date_of(40) == dt.date(2026, 3, 2)


def test_calendar_gaps(reference: FundConfig) -> None:
    grid = grid_from_settings(reference.time)
    assert grid.calendar_gap(1) == 2
    assert grid.calendar_gap(2) == 3
    assert grid.calendar_gap(12) == 4
    assert grid.calendar_gap(31) == 4
    assert sum(grid.calendar_gaps()) == (grid.date_of(40) - grid.date_of(0)).days


def test_day_and_date_are_inverse(reference: FundConfig) -> None:
    grid = grid_from_settings(reference.time)
    for day in range(grid.last_day + 1):
        assert grid.day_of(grid.date_of(day)) == day


def test_non_business_days_are_not_on_grid(reference: FundConfig) -> None:
    grid = grid_from_settings(reference.time)
    for date in (*HOLIDAYS[1:], dt.date(2026, 1, 3)):
        with pytest.raises(CalendarError):
            grid.day_of(date)
    with pytest.raises(CalendarError):
        grid.date_of(41)
    with pytest.raises(CalendarError):
        grid.calendar_gap(0)


def test_start_must_follow_as_of() -> None:
    with pytest.raises(CalendarError):
        build_time_grid(dt.date(2025, 12, 31), dt.date(2026, 1, 5), 5, HOLIDAYS)
    with pytest.raises(CalendarError):
        build_time_grid(dt.date(2025, 12, 31), dt.date(2026, 1, 1), 5, HOLIDAYS)


def test_adjustment_conventions() -> None:
    sunday = dt.date(2031, 1, 5)
    assert adjust(sunday, BusinessDayConvention.UNADJUSTED, ()) == sunday
    assert adjust(sunday, BusinessDayConvention.FOLLOWING, ()) == dt.date(2031, 1, 6)
    month_end = dt.date(2026, 1, 31)
    assert adjust(month_end, BusinessDayConvention.FOLLOWING, ()) == dt.date(2026, 2, 2)
    assert adjust(month_end, BusinessDayConvention.MODIFIED_FOLLOWING, ()) == dt.date(2026, 1, 30)


def test_nth_business_day_of_month() -> None:
    assert nth_business_day_of_month(2026, 2, 1, HOLIDAYS) == dt.date(2026, 2, 2)
    assert nth_business_day_of_month(2026, 2, 3, HOLIDAYS) == dt.date(2026, 2, 4)
    assert nth_business_day_of_month(2026, 1, 1, HOLIDAYS) == dt.date(2026, 1, 2)
    with pytest.raises(CalendarError):
        nth_business_day_of_month(2026, 2, 23, HOLIDAYS)
