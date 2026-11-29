"""Model calendar and aligned daily changes.

The model calendar is the set of dates in the window on which every Treasury node and
the equity return are observed. Dates missing in any input are dropped, never filled.
Changes are taken between consecutive calendar dates:

* a zero-rate change is the difference of levels;
* an equity log return is the sum of the daily log returns dated after the previous
  calendar date and up to and including the current one, so an equity move on a date
  dropped from the calendar is carried into the next observation.

There is no interpolation and no forward-fill.

Every weekday on which a series has no value is classified against that series' market
calendar: a *closure* if the date is a listed closure of the market, *missing* if the
market was open. Both are merged into the next calendar observation in the same way;
missing dates are counted per series and flagged, and more than
``MAX_MISSING_PER_SERIES`` in any series is reported for the pipeline to stop.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum
from types import MappingProxyType
from typing import Final

import polars as pl

from marginbound.data.calendars import US_BOND_CALENDAR, US_EQUITY_CALENDAR, MarketCalendar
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


MAX_MISSING_PER_SERIES: Final = 5
"""Largest number of missing (market-open) dates tolerated in any one series."""


class AlignmentError(Exception):
    """Raised when inputs cannot be aligned without filling a value."""


class AbsenceKind(StrEnum):
    """Classification of a weekday on which a series has no value."""

    CLOSURE = "closure"
    MISSING = "missing"


@dataclass(frozen=True, slots=True)
class SeriesAbsences:
    """Absent weekdays of one series in the window.

    Attributes:
        series: Component name (``treasury_zero``, ``treasury_bills`` or ``equity``).
        calendar: Name of the market calendar the series is classified against.
        weekdays: Weekdays in the window.
        observed: Weekdays in the window on which the series is observed.
        closures: Absent weekdays that are closures of the market, ascending.
        missing: Absent weekdays on which the market was open, ascending.
        observed_on_closure: Observed dates that are listed closures of the market.
    """

    series: str
    calendar: str
    weekdays: int
    observed: int
    closures: tuple[date, ...]
    missing: tuple[date, ...]
    observed_on_closure: tuple[date, ...]


ABSENCE_SCHEMA: Final[Mapping[str, pl.DataType]] = {
    "date": pl.Date(),
    "series": pl.String(),
    "calendar": pl.String(),
    "kind": pl.String(),
    "merged_into": pl.Date(),
}


def _empty_absence_table() -> pl.DataFrame:
    return pl.DataFrame(schema=dict(ABSENCE_SCHEMA))


@dataclass(frozen=True, slots=True)
class AbsenceClassification:
    """Closure and missing-date classification of every series over ``window``.

    Attributes:
        window: Classification window.
        max_missing: Largest tolerated number of missing dates per series.
        series: Classification by component name.
        table: ``date, series, calendar, kind, merged_into`` for every absent weekday
            of every series; ``kind`` is an ``AbsenceKind`` value and ``merged_into`` the
            next model-calendar date (null after the last one).
    """

    window: DateWindow
    max_missing: int
    series: Mapping[str, SeriesAbsences]
    table: pl.DataFrame = field(default_factory=_empty_absence_table)

    def exceeded(self) -> tuple[str, ...]:
        """Return the series with more than ``max_missing`` missing dates."""
        return tuple(name for name, s in self.series.items() if len(s.missing) > self.max_missing)

    def flagged(self) -> bool:
        """Return whether any series has a missing date."""
        return any(s.missing for s in self.series.values())

    def total(self, kind: AbsenceKind) -> int:
        """Return the number of series-date pairs of ``kind``."""
        if kind is AbsenceKind.CLOSURE:
            return sum(len(s.closures) for s in self.series.values())
        return sum(len(s.missing) for s in self.series.values())

    def patterns(self) -> dict[str, int]:
        """Return the number of absent weekdays by the set of series absent that day.

        Keys join the absent component names with ``+`` in component order.
        """
        order = list(self.series)
        if self.table.height == 0:
            return {}
        grouped = (
            self.table.with_columns(
                pl.col("series")
                .replace_strict(order, list(range(len(order))), return_dtype=pl.Int64)
                .alias("rank")
            )
            .sort("date", "rank")
            .group_by("date", maintain_order=True)
            .agg(pl.col("series").str.join("+").alias("pattern"))
        )
        counts = grouped.group_by("pattern").len().sort("pattern")
        return {str(r["pattern"]): int(r["len"]) for r in counts.iter_rows(named=True)}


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
        absences: Closure and missing-date classification of the absent weekdays, or
            ``None`` when the sample was built without calendars.
    """

    calendar: pl.DataFrame
    changes: pl.DataFrame
    dropped: pl.DataFrame
    absences: AbsenceClassification | None = None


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


SERIES_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        COMPONENT_ZERO: ZERO_NODES,
        COMPONENT_BILLS: BILL_NODES,
        COMPONENT_EQUITY: ("mkt_log_return",),
    }
)
"""Value columns of each component that must be non-null for an observation."""


def classify_absences(
    zero: pl.DataFrame,
    bills: pl.DataFrame,
    equity: pl.DataFrame,
    window: DateWindow,
    *,
    bond_calendar: MarketCalendar = US_BOND_CALENDAR,
    equity_calendar: MarketCalendar = US_EQUITY_CALENDAR,
    max_missing: int = MAX_MISSING_PER_SERIES,
    calendar: pl.DataFrame | None = None,
) -> AbsenceClassification:
    """Classify every absent weekday of every series as a closure or missing.

    The Treasury components are classified against ``bond_calendar`` and the equity
    component against ``equity_calendar``. ``calendar``, if given, is the model
    calendar used to fill ``merged_into``.

    Raises:
        CalendarCoverageError: If ``window`` is not inside a calendar's coverage.
        ValueError: If ``max_missing`` is negative.
    """
    if max_missing < 0:
        raise ValueError(f"max_missing must be non-negative, got {max_missing}")
    frames = {COMPONENT_ZERO: zero, COMPONENT_BILLS: bills, COMPONENT_EQUITY: equity}
    markets = {
        COMPONENT_ZERO: bond_calendar,
        COMPONENT_BILLS: bond_calendar,
        COMPONENT_EQUITY: equity_calendar,
    }
    weekdays = _weekdays(window).get_column("date").to_list()
    rows: list[dict[str, object]] = []
    series: dict[str, SeriesAbsences] = {}
    for name, frame in frames.items():
        market = markets[name]
        closed = set(market.closures(window))
        observed = set(_observed(frame, SERIES_COLUMNS[name], window).get_column("date").to_list())
        absent = [d for d in weekdays if d not in observed]
        closures = tuple(d for d in absent if d in closed)
        missing = tuple(d for d in absent if d not in closed)
        series[name] = SeriesAbsences(
            series=name,
            calendar=market.name,
            weekdays=len(weekdays),
            observed=sum(1 for d in weekdays if d in observed),
            closures=closures,
            missing=missing,
            observed_on_closure=tuple(sorted(d for d in observed if d in closed)),
        )
        rows.extend(
            {
                "date": d,
                "series": name,
                "calendar": market.name,
                "kind": (AbsenceKind.CLOSURE if d in closed else AbsenceKind.MISSING).value,
            }
            for d in absent
        )
    table = pl.DataFrame(
        rows, schema={k: v for k, v in ABSENCE_SCHEMA.items() if k != "merged_into"}
    ).sort("date", "series")
    if calendar is not None and calendar.height:
        targets = calendar.select(pl.col("date").alias("merged_into")).sort("merged_into")
        table = table.join_asof(targets, left_on="date", right_on="merged_into", strategy="forward")
    else:
        table = table.with_columns(pl.lit(None, dtype=pl.Date()).alias("merged_into"))
    return AbsenceClassification(
        window=window,
        max_missing=max_missing,
        series=MappingProxyType(series),
        table=table.select(list(ABSENCE_SCHEMA)),
    )


def build_model_sample(
    zero: pl.DataFrame,
    bills: pl.DataFrame,
    equity: pl.DataFrame,
    window: DateWindow,
    *,
    bond_calendar: MarketCalendar = US_BOND_CALENDAR,
    equity_calendar: MarketCalendar = US_EQUITY_CALENDAR,
    max_missing: int = MAX_MISSING_PER_SERIES,
) -> ModelSample:
    """Build the model calendar, aligned changes, dropped-date list and classification.

    The classification does not alter the calendar or the changes; whether its missing
    count is acceptable is decided by the caller (see ``AbsenceClassification.exceeded``).

    Raises:
        AlignmentError: If the inputs cannot be aligned.
        CalendarCoverageError: If ``window`` is not inside a calendar's coverage.
    """
    calendar, dropped = model_calendar(zero, bills, equity, window)
    changes = aligned_changes(zero, bills, equity, calendar)
    absences = classify_absences(
        zero,
        bills,
        equity,
        window,
        bond_calendar=bond_calendar,
        equity_calendar=equity_calendar,
        max_missing=max_missing,
        calendar=calendar,
    )
    return ModelSample(calendar=calendar, changes=changes, dropped=dropped, absences=absences)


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
