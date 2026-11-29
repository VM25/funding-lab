"""Closure versus missing classification of absent weekdays on synthetic series."""

from datetime import date, timedelta

import polars as pl
import pytest

from marginbound.data.calendars import CalendarCoverageError, MarketCalendar, build_calendar
from marginbound.data.quality import GateStatus, check_absences
from marginbound.data.sample import (
    BILL_NODES,
    COMPONENT_BILLS,
    COMPONENT_EQUITY,
    COMPONENT_ZERO,
    MAX_MISSING_PER_SERIES,
    ZERO_NODES,
    AbsenceKind,
    build_model_sample,
    classify_absences,
    model_calendar,
)
from marginbound.data.sources import DateWindow

WINDOW = DateWindow(date(2024, 1, 1), date(2024, 1, 12))
# 2024-01-01 is a closure of both markets; 2024-01-08 is a bond-market open day without
# Treasury values; 2024-01-10 is an equity-market open day without an equity value.
BOND_DAYS = [2, 3, 4, 5, 9, 10, 11, 12]
EQUITY_DAYS = [2, 3, 4, 5, 8, 9, 11, 12]


def _days(window: DateWindow) -> list[date]:
    n = (window.end - window.start).days + 1
    days = [window.start + timedelta(days=i) for i in range(n)]
    return [d for d in days if d.weekday() < 5]


def zero_frame(days: list[date]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": days,
            **{node: [0.04 + 0.001 * i] * len(days) for i, node in enumerate(ZERO_NODES)},
        }
    )


def bills_frame(days: list[date]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": days,
            **{node: [0.05 + 0.001 * i] * len(days) for i, node in enumerate(BILL_NODES)},
        }
    )


def equity_frame(days: list[date]) -> pl.DataFrame:
    return pl.DataFrame({"date": days, "mkt_log_return": [0.001] * len(days)})


def jan(days: list[int]) -> list[date]:
    return [date(2024, 1, d) for d in days]


def test_closure_and_missing_are_separated() -> None:
    bond, equity = jan(BOND_DAYS), jan(EQUITY_DAYS)
    calendar, _ = model_calendar(zero_frame(bond), bills_frame(bond), equity_frame(equity), WINDOW)
    result = classify_absences(
        zero_frame(bond), bills_frame(bond), equity_frame(equity), WINDOW, calendar=calendar
    )
    zero = result.series[COMPONENT_ZERO]
    assert zero.calendar == "us_bond_market"
    assert zero.weekdays == 10
    assert zero.observed == 8
    assert zero.closures == (date(2024, 1, 1),)
    assert zero.missing == (date(2024, 1, 8),)
    assert result.series[COMPONENT_BILLS].missing == (date(2024, 1, 8),)
    eq = result.series[COMPONENT_EQUITY]
    assert eq.calendar == "us_equity_market"
    assert eq.closures == (date(2024, 1, 1),)
    assert eq.missing == (date(2024, 1, 10),)
    assert result.total(AbsenceKind.CLOSURE) == 3
    assert result.total(AbsenceKind.MISSING) == 3
    assert result.flagged()
    assert result.exceeded() == ()
    assert result.patterns() == {
        "equity": 1,
        "treasury_zero+treasury_bills": 1,
        "treasury_zero+treasury_bills+equity": 1,
    }
    merged = {
        (r["date"], r["series"]): (r["kind"], r["merged_into"])
        for r in result.table.iter_rows(named=True)
    }
    assert merged[(date(2024, 1, 1), COMPONENT_EQUITY)] == ("closure", date(2024, 1, 2))
    assert merged[(date(2024, 1, 8), COMPONENT_ZERO)] == ("missing", date(2024, 1, 9))
    assert merged[(date(2024, 1, 10), COMPONENT_EQUITY)] == ("missing", date(2024, 1, 11))


def test_bond_only_holiday_is_a_closure_for_treasuries_only() -> None:
    window = DateWindow(date(2024, 10, 7), date(2024, 10, 18))
    days = _days(window)
    bond = [d for d in days if d != date(2024, 10, 14)]
    result = classify_absences(zero_frame(bond), bills_frame(bond), equity_frame(days), window)
    assert result.series[COMPONENT_ZERO].closures == (date(2024, 10, 14),)
    assert result.series[COMPONENT_ZERO].missing == ()
    assert result.series[COMPONENT_EQUITY].closures == ()
    assert not result.flagged()
    assert check_absences("absences", result).status is GateStatus.PASS


def test_early_close_good_friday_absence_is_missing_for_bonds() -> None:
    window = DateWindow(date(2023, 4, 3), date(2023, 4, 14))
    days = _days(window)
    without = [d for d in days if d != date(2023, 4, 7)]
    result = classify_absences(
        zero_frame(without), bills_frame(without), equity_frame(without), window
    )
    assert result.series[COMPONENT_ZERO].missing == (date(2023, 4, 7),)
    assert result.series[COMPONENT_EQUITY].closures == (date(2023, 4, 7),)


@pytest.mark.parametrize(
    ("missing_days", "status"),
    [(0, GateStatus.PASS), (MAX_MISSING_PER_SERIES, GateStatus.WARN), (6, GateStatus.FAIL)],
)
def test_more_than_five_missing_fails(missing_days: int, status: GateStatus) -> None:
    window = DateWindow(date(2024, 2, 1), date(2024, 2, 29))
    days = _days(window)
    open_days = [d for d in days if d != date(2024, 2, 19)]
    dropped = set(open_days[1 : 1 + missing_days])
    bond = [d for d in open_days if d not in dropped]
    result = classify_absences(zero_frame(bond), bills_frame(bond), equity_frame(open_days), window)
    assert len(result.series[COMPONENT_ZERO].missing) == missing_days
    assert result.series[COMPONENT_ZERO].closures == (date(2024, 2, 19),)
    gate = check_absences("absences", result)
    assert gate.status is status
    if status is GateStatus.FAIL:
        assert result.exceeded() == (COMPONENT_ZERO, COMPONENT_BILLS)
        assert "more than 5 missing dates" in gate.detail
    for d in dropped:
        assert d.isoformat() in gate.detail


def test_observation_on_a_closure_warns() -> None:
    window = DateWindow(date(2024, 1, 1), date(2024, 1, 5))
    days = _days(window)
    result = classify_absences(zero_frame(days), bills_frame(days), equity_frame(days), window)
    assert result.series[COMPONENT_EQUITY].observed_on_closure == (date(2024, 1, 1),)
    assert not result.flagged()
    gate = check_absences("absences", result)
    assert gate.status is GateStatus.WARN
    assert "observed on closures [2024-01-01]" in gate.detail


def test_window_outside_coverage_raises() -> None:
    window = DateWindow(date(2027, 1, 4), date(2027, 1, 8))
    days = _days(window)
    with pytest.raises(CalendarCoverageError):
        classify_absences(zero_frame(days), bills_frame(days), equity_frame(days), window)


def test_negative_tolerance_rejected() -> None:
    days = _days(WINDOW)
    with pytest.raises(ValueError, match="non-negative"):
        classify_absences(
            zero_frame(days), bills_frame(days), equity_frame(days), WINDOW, max_missing=-1
        )


def _no_holidays() -> MarketCalendar:
    return build_calendar("none", "no closures", (), (), (), (), WINDOW)


def test_alignment_does_not_depend_on_classification() -> None:
    bond, equity = jan(BOND_DAYS), jan(EQUITY_DAYS)
    frames = (zero_frame(bond), bills_frame(bond), equity_frame(equity))
    default = build_model_sample(*frames, WINDOW)
    plain = build_model_sample(
        *frames, WINDOW, bond_calendar=_no_holidays(), equity_calendar=_no_holidays()
    )
    assert default.calendar.equals(plain.calendar)
    assert default.changes.equals(plain.changes)
    assert default.dropped.equals(plain.dropped)
    assert default.absences is not None
    assert plain.absences is not None
    assert default.absences.total(AbsenceKind.CLOSURE) == 3
    assert plain.absences.total(AbsenceKind.CLOSURE) == 0
    assert plain.absences.total(AbsenceKind.MISSING) == 6
    changes = default.changes.filter(pl.col("date") == date(2024, 1, 9))
    assert changes.get_column("equity_days").item() == 2
