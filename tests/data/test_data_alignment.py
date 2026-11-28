"""Model calendar and aligned changes on a synthetic two-week sample."""

import math
from datetime import date

import polars as pl
import pytest

from marginbound.data.sample import (
    BILL_NODES,
    NODE_COLUMNS,
    ZERO_NODES,
    AlignmentError,
    aligned_changes,
    build_model_sample,
    dropped_counts,
    model_calendar,
)
from marginbound.data.sources import DateWindow

WINDOW = DateWindow(date(2024, 1, 1), date(2024, 1, 12))
# Weekdays 2024-01-01 (Mon) .. 2024-01-12 (Fri).
#   01-01: no observation anywhere (joint holiday)
#   01-08: bond market closed, equity trades (move must be carried into 01-09)
#   01-10: equity closed, bonds trade (bond change spans 01-09 -> 01-11)
BOND_DAYS = [2, 3, 4, 5, 9, 10, 11, 12]
EQUITY_DAYS = [2, 3, 4, 5, 8, 9, 11, 12]


def _level(day: int, offset: float) -> float:
    return 0.04 + offset + 0.0001 * day


def zero_frame() -> pl.DataFrame:
    rows = {
        "date": [date(2024, 1, d) for d in BOND_DAYS],
        **{node: [_level(d, i * 0.001) for d in BOND_DAYS] for i, node in enumerate(ZERO_NODES)},
    }
    return pl.DataFrame(rows)


def bills_frame() -> pl.DataFrame:
    rows = {
        "date": [date(2024, 1, d) for d in BOND_DAYS],
        **{
            node: [_level(d, -0.002 - i * 0.001) for d in BOND_DAYS]
            for i, node in enumerate(BILL_NODES)
        },
    }
    return pl.DataFrame(rows)


def equity_frame(days: list[int] | None = None) -> pl.DataFrame:
    chosen = EQUITY_DAYS if days is None else days
    return pl.DataFrame(
        {
            "date": [date(2024, 1, d) for d in chosen],
            "mkt_log_return": [0.001 * d for d in chosen],
        }
    )


def test_calendar_requires_every_node_and_equity() -> None:
    calendar, dropped = model_calendar(zero_frame(), bills_frame(), equity_frame(), WINDOW)
    assert calendar.get_column("date").to_list() == [
        date(2024, 1, d) for d in [2, 3, 4, 5, 9, 11, 12]
    ]
    assert dict(zip(dropped["date"].to_list(), dropped["reason"].to_list(), strict=True)) == {
        date(2024, 1, 1): "missing:treasury_zero+treasury_bills+equity",
        date(2024, 1, 8): "missing:treasury_zero+treasury_bills",
        date(2024, 1, 10): "missing:equity",
    }
    assert dropped_counts(dropped) == {
        "missing:equity": 1,
        "missing:treasury_zero+treasury_bills": 1,
        "missing:treasury_zero+treasury_bills+equity": 1,
    }


def test_equity_move_on_dropped_date_is_carried_forward() -> None:
    sample = build_model_sample(zero_frame(), bills_frame(), equity_frame(), WINDOW)
    row = sample.changes.filter(pl.col("date") == date(2024, 1, 9)).row(0, named=True)
    assert row["prev_date"] == date(2024, 1, 5)
    assert row["equity_days"] == 2
    assert row["equity_log_return"] == pytest.approx(0.008 + 0.009, abs=1e-15)
    total = sample.changes.get_column("equity_log_return").sum()
    expected = sum(0.001 * d for d in EQUITY_DAYS if d > 2)
    assert total == pytest.approx(expected, abs=1e-14)


def test_bond_change_spans_equity_holiday_without_fill() -> None:
    sample = build_model_sample(zero_frame(), bills_frame(), equity_frame(), WINDOW)
    row = sample.changes.filter(pl.col("date") == date(2024, 1, 11)).row(0, named=True)
    assert row["prev_date"] == date(2024, 1, 9)
    assert row["gap_days"] == 2
    assert row["equity_days"] == 1
    assert row["equity_log_return"] == pytest.approx(0.011, abs=1e-15)
    assert row["d_y5"] == pytest.approx(_level(11, 0.003) - _level(9, 0.003), abs=1e-15)


def test_nothing_is_forward_filled() -> None:
    sample = build_model_sample(zero_frame(), bills_frame(), equity_frame(), WINDOW)
    changes = sample.changes
    assert changes.height == sample.calendar.height - 1
    assert date(2024, 1, 8) not in changes.get_column("date").to_list()
    assert date(2024, 1, 10) not in changes.get_column("date").to_list()
    source = zero_frame().join(bills_frame(), on="date")
    joined = changes.select("date", *NODE_COLUMNS).join(source, on="date", suffix="_src")
    for node in NODE_COLUMNS:
        assert joined.get_column(node).to_list() == joined.get_column(f"{node}_src").to_list()
    assert changes.null_count().sum_horizontal().item() == 0


def test_partial_node_gap_drops_the_date() -> None:
    zero = zero_frame().with_columns(
        pl.when(pl.col("date") == date(2024, 1, 4)).then(None).otherwise(pl.col("y7")).alias("y7")
    )
    calendar, dropped = model_calendar(zero, bills_frame(), equity_frame(), WINDOW)
    assert date(2024, 1, 4) not in calendar.get_column("date").to_list()
    reason = dropped.filter(pl.col("date") == date(2024, 1, 4)).get_column("reason").item()
    assert reason == "missing:treasury_zero"


def test_null_equity_on_dropped_date_is_an_error() -> None:
    equity = equity_frame().with_columns(
        pl.when(pl.col("date") == date(2024, 1, 8))
        .then(None)
        .otherwise(pl.col("mkt_log_return"))
        .alias("mkt_log_return")
    )
    with pytest.raises(AlignmentError, match="null equity"):
        build_model_sample(zero_frame(), bills_frame(), equity, WINDOW)


def test_calendar_shorter_than_two_dates_is_an_error() -> None:
    calendar = pl.DataFrame({"date": [date(2024, 1, 2)]})
    with pytest.raises(AlignmentError):
        aligned_changes(zero_frame(), bills_frame(), equity_frame(), calendar)


def test_equity_before_first_calendar_date_is_not_counted() -> None:
    equity = equity_frame([1, *EQUITY_DAYS]).with_columns(
        pl.when(pl.col("date") == date(2024, 1, 1))
        .then(math.log(2.0))
        .otherwise(pl.col("mkt_log_return"))
        .alias("mkt_log_return")
    )
    sample = build_model_sample(zero_frame(), bills_frame(), equity, WINDOW)
    assert max(sample.changes.get_column("equity_log_return").to_list()) < 0.1
