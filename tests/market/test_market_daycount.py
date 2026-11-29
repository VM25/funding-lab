"""Day-count fractions."""

import datetime as dt

import pytest

from marginbound.market.daycount import (
    DayCountError,
    accrued_interest,
    act_360,
    act_365,
    act_act_period_fraction,
    calendar_days,
    curve_time,
)

D = dt.date


def test_act_360_and_act_365() -> None:
    assert calendar_days(D(2025, 12, 31), D(2026, 1, 2)) == 2
    assert act_360(D(2026, 1, 2), D(2026, 2, 2)) == pytest.approx(31 / 360, abs=1e-15)
    assert act_360(D(2025, 12, 31), D(2026, 1, 2)) == pytest.approx(2 / 360, abs=1e-15)
    assert act_365(D(2025, 12, 31), D(2026, 12, 31)) == 1.0
    assert act_365(D(2027, 12, 31), D(2028, 12, 31)) == pytest.approx(366 / 365, abs=1e-15)
    assert act_360(D(2026, 2, 2), D(2026, 1, 2)) == pytest.approx(-31 / 360, abs=1e-15)


def test_curve_time() -> None:
    assert curve_time(D(2025, 12, 31), D(2025, 12, 31)) == 0.0
    assert curve_time(D(2025, 12, 31), D(2026, 2, 13)) == pytest.approx(44 / 365, abs=1e-15)
    with pytest.raises(DayCountError):
        curve_time(D(2026, 1, 2), D(2025, 12, 31))


def test_act_act_period_fraction() -> None:
    start, end = D(2025, 11, 15), D(2026, 5, 15)
    assert (end - start).days == 181
    assert act_act_period_fraction(start, end, D(2025, 12, 31)) == pytest.approx(
        46 / 181, abs=1e-15
    )
    assert act_act_period_fraction(start, end, start) == 0.0
    assert act_act_period_fraction(start, end, end) == 1.0
    second = act_act_period_fraction(D(2026, 5, 15), D(2026, 11, 15), D(2026, 6, 15))
    assert second == pytest.approx(31 / 184, abs=1e-15)


def test_act_act_rejects_bad_periods() -> None:
    with pytest.raises(DayCountError):
        act_act_period_fraction(D(2026, 5, 15), D(2025, 11, 15), D(2026, 1, 1))
    with pytest.raises(DayCountError):
        act_act_period_fraction(D(2025, 11, 15), D(2026, 5, 15), D(2026, 5, 16))


def test_accrued_interest() -> None:
    # 4.25% note, face 100: half-year coupon 2.125, 46 of 181 days accrued.
    value = accrued_interest(0.0425, 100.0, D(2025, 11, 15), D(2026, 5, 15), D(2025, 12, 31))
    assert value == pytest.approx(2.125 * 46 / 181, abs=1e-14)
    assert value == pytest.approx(0.5400552486187845, abs=1e-14)
