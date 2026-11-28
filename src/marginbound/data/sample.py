"""Model calendar and aligned daily changes.

The model calendar is the set of dates in the window on which every Treasury node and
the equity return are observed. Dates missing in any input are dropped, never filled.
Changes are taken between consecutive calendar dates:

* a zero-rate change is the difference of levels;
* an equity log return is the sum of the daily log returns dated after the previous
  calendar date and up to and including the current one, so an equity move on a date
  dropped from the calendar is carried into the next observation.

There is no interpolation and no forward-fill.
"""

from dataclasses import dataclass
from datetime import timedelta
from typing import Final

import polars as pl

from marginbound.data.sources import DateWindow

BILL_NODES: Final = ("z3m", "z6m")
ZERO_NODES: Final = ("y1", "y2", "y3", "y5", "y7", "y10")
NODE_COLUMNS: Final = (*BILL_NODES, *ZERO_NODES)
"""Continuously compounded zero-rate nodes, decimals per annum, shortest first."""
EQUITY_COLUMN: Final = "equity_log_return"
CHANGE_COLUMNS: Final = (*(f"d_{node}" for node in NODE_COLUMNS), EQUITY_COLUMN)

COMPONENT_ZERO: Final = "treasury_zero"
COMPONENT_BILLS: Final = "treasury_bills"
COMPONENT_EQUITY: Final = "equity"


class AlignmentError(Exception):
    """Raised when inputs cannot be aligned without filling a value."""


@dataclass(frozen=True, slots=True)
class ModelSample:
    """Aligned model sample.

    Attributes:
        calendar: Single ``date`` column of model-calendar dates, ascending.
        changes: One row per calendar date after the first: ``date``, ``prev_date``,
            ``gap_days`` (calendar days), ``equity_days`` (equity observations summed),
            the node levels, ``d_<node>`` level differences and ``equity_log_return``.
        dropped: ``date, reason`` for each weekday or observed date in the window that
            is not in the calendar; ``reason`` names the missing components.
    """

    calendar: pl.DataFrame
    changes: pl.DataFrame
    dropped: pl.DataFrame


def _observed(frame: pl.DataFrame, columns: tuple[str, ...], window: DateWindow) -> pl.DataFrame:
    """Dates in ``window`` on which every column of ``columns`` is non-null."""
    return (
        frame.filter(pl.col("date").is_between(window.start, window.end, closed="both"))
        .filter(pl.all_horizontal(pl.col(list(columns)).is_not_null()))
        .select("date")
        .unique()
    )


def _weekdays(window: DateWindow) -> pl.DataFrame:
    days = pl.date_range(window.start, window.end, interval="1d", eager=True).alias("date")
    return pl.DataFrame(days).filter(pl.col("date").dt.weekday() <= 5)


def model_calendar(
    zero: pl.DataFrame,
    bills: pl.DataFrame,
    equity: pl.DataFrame,
    window: DateWindow,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the model calendar and the dropped dates with their reasons.

    Args:
        zero: Frame with ``date`` and the columns of ``ZERO_NODES``.
        bills: Frame with ``date`` and the columns of ``BILL_NODES``.
        equity: Frame with ``date`` and ``mkt_log_return``.
        window: Calendar window.
    """
    components = {
        COMPONENT_ZERO: _observed(zero, ZERO_NODES, window),
        COMPONENT_BILLS: _observed(bills, BILL_NODES, window),
        COMPONENT_EQUITY: _observed(equity, ("mkt_log_return",), window),
    }
    in_window = [
        f.filter(pl.col("date").is_between(window.start, window.end, closed="both")).select("date")
        for f in (zero, bills, equity)
    ]
    universe = pl.concat([_weekdays(window), *in_window]).unique().sort("date")
    flags = universe
    for label, dates in components.items():
        flags = flags.join(
            dates.with_columns(pl.lit(True).alias(label)), on="date", how="left"
        ).with_columns(pl.col(label).fill_null(False))
    labels = list(components)
    present = pl.all_horizontal(pl.col(labels))
    calendar = flags.filter(present).select("date").sort("date")
    reason = pl.concat_str(
        [pl.when(~pl.col(label)).then(pl.lit(label)) for label in labels],
        separator="+",
        ignore_nulls=True,
    )
    dropped = (
        flags.filter(~present)
        .select("date", (pl.lit("missing:") + reason).alias("reason"))
        .sort("date")
    )
    return calendar, dropped


def aligned_changes(
    zero: pl.DataFrame,
    bills: pl.DataFrame,
    equity: pl.DataFrame,
    calendar: pl.DataFrame,
) -> pl.DataFrame:
    """Return node levels, level differences and accumulated equity log returns.

    Raises:
        AlignmentError: If the calendar has fewer than two dates, or an equity
            observation to be accumulated is null.
    """
    if calendar.height < 2:
        raise AlignmentError("the calendar needs at least two dates")
    dates = calendar.select("date").sort("date")
    levels = (
        dates.join(zero.select("date", *ZERO_NODES), on="date", how="left")
        .join(bills.select("date", *BILL_NODES), on="date", how="left")
        .select("date", *NODE_COLUMNS)
    )
    if levels.select(pl.any_horizontal(pl.col(list(NODE_COLUMNS)).is_null()).any()).item():
        raise AlignmentError("a calendar date lacks a Treasury node level")
    first = dates.get_column("date").min()
    last = dates.get_column("date").max()
    equity_in_span = (
        equity.select("date", "mkt_log_return")
        .filter((pl.col("date") > first) & (pl.col("date") <= last))
        .sort("date")
    )
    if equity_in_span.get_column("mkt_log_return").null_count():
        bad = equity_in_span.filter(pl.col("mkt_log_return").is_null()).get_column("date")
        raise AlignmentError(f"null equity returns to accumulate on {bad.head(5).to_list()}")
    assigned = equity_in_span.join_asof(
        dates.with_columns(pl.col("date").alias("calendar_date")),
        on="date",
        strategy="forward",
    )
    accumulated = assigned.group_by("calendar_date").agg(
        pl.col("mkt_log_return").sum().alias(EQUITY_COLUMN),
        pl.len().cast(pl.Int64).alias("equity_days"),
    )
    changes = (
        levels.with_columns(pl.col("date").shift(1).alias("prev_date"))
        .with_columns(
            *[(pl.col(node) - pl.col(node).shift(1)).alias(f"d_{node}") for node in NODE_COLUMNS],
        )
        .slice(1)
        .join(accumulated, left_on="date", right_on="calendar_date", how="left")
        .with_columns(
            (pl.col("date") - pl.col("prev_date")).dt.total_days().alias("gap_days"),
        )
    )
    if changes.get_column(EQUITY_COLUMN).null_count():
        raise AlignmentError("a calendar date has no equity observation to accumulate")
    return changes.select(
        "date",
        "prev_date",
        "gap_days",
        "equity_days",
        *NODE_COLUMNS,
        *CHANGE_COLUMNS,
    ).sort("date")


def build_model_sample(
    zero: pl.DataFrame,
    bills: pl.DataFrame,
    equity: pl.DataFrame,
    window: DateWindow,
) -> ModelSample:
    """Build the model calendar, aligned changes and dropped-date list."""
    calendar, dropped = model_calendar(zero, bills, equity, window)
    changes = aligned_changes(zero, bills, equity, calendar)
    return ModelSample(calendar=calendar, changes=changes, dropped=dropped)


def dropped_counts(dropped: pl.DataFrame) -> dict[str, int]:
    """Return the number of dropped dates per reason."""
    counts = dropped.group_by("reason").len().sort("reason")
    return {str(r["reason"]): int(r["len"]) for r in counts.iter_rows(named=True)}


def max_gap(changes: pl.DataFrame) -> timedelta:
    """Return the largest calendar gap between consecutive model dates."""
    largest = changes.get_column("gap_days").max()
    if not isinstance(largest, int):
        raise AlignmentError("no gaps to measure")
    return timedelta(days=largest)
