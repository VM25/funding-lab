"""Data quality gates.

Every gate returns a ``GateResult`` and never modifies its input. A ``fail`` stops the
pipeline; a ``warn`` is reported and the pipeline continues. No gate substitutes,
fills or removes values.
"""

import math
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Final

import polars as pl
from pydantic import BaseModel, ConfigDict

from marginbound.data.manifest import SourceRecord, SourceStatus, sha256_file
from marginbound.data.normalize import NUMBER_PATTERN, RawLayout, marker_mask
from marginbound.data.sample import AbsenceClassification
from marginbound.data.sources import DateWindow

RATE_LOWER: Final = -0.01
"""Lower bound for zero, bill and par rates (decimal per annum)."""
RATE_UPPER: Final = 0.20
"""Upper bound for zero, bill and par rates (decimal per annum)."""
MAX_ABS_DAILY_EQUITY_RETURN: Final = 0.25
"""Exclusive bound on the absolute simple daily equity return."""
MIN_CALENDAR_DATES: Final = 1900
"""Minimum number of model-calendar dates in the window."""
CROSS_SOURCE_WARN_BP: Final = 10.0
"""Mean absolute par-yield gap (basis points) above which the cross-source gate warns."""
OUTLIER_ROBUST_SD: Final = 6.0
"""Number of robust standard deviations beyond which a change is listed."""
MAX_EDGE_GAP_DAYS: Final = 7
"""Largest gap (calendar days) between a window bound and the nearest observation."""
MAD_TO_SD: Final = 1.4826
"""Consistency factor converting a median absolute deviation to a normal standard deviation."""
_EXAMPLES: Final = 5


class GateStatus(StrEnum):
    """Outcome of a quality gate."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class GateResult(BaseModel):
    """Structured outcome of one quality gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    status: GateStatus
    detail: str


def as_float(value: object) -> float:
    """Convert a numeric aggregate returned by Polars to ``float``.

    Raises:
        TypeError: If ``value`` is not an ``int`` or ``float`` (for example ``None``).
    """
    if not isinstance(value, int | float):
        raise TypeError(f"expected a number, got {type(value).__name__}")
    return float(value)


def as_date(value: object) -> date:
    """Narrow a date aggregate returned by Polars to ``date``.

    Raises:
        TypeError: If ``value`` is not a ``date``.
    """
    if not isinstance(value, date):
        raise TypeError(f"expected a date, got {type(value).__name__}")
    return value


def _result(name: str, status: GateStatus, detail: str) -> GateResult:
    return GateResult(name=name, status=status, detail=detail)


def has_failure(results: Sequence[GateResult]) -> bool:
    """Return whether any result has status ``fail``."""
    return any(r.status is GateStatus.FAIL for r in results)


def check_schema(name: str, frame: pl.DataFrame, expected: Mapping[str, pl.DataType]) -> GateResult:
    """Check that every expected column is present with the expected dtype."""
    missing = [c for c in expected if c not in frame.columns]
    wrong = [
        f"{c}: {frame.schema[c]} != {dtype}"
        for c, dtype in expected.items()
        if c in frame.columns and frame.schema[c] != dtype
    ]
    if missing or wrong:
        parts = []
        if missing:
            parts.append(f"missing columns {missing}")
        if wrong:
            parts.append(f"wrong types {wrong}")
        return _result(name, GateStatus.FAIL, "; ".join(parts))
    return _result(name, GateStatus.PASS, f"{len(expected)} columns with expected types")


def raw_schema(layout: RawLayout) -> dict[str, pl.DataType]:
    """Expected schema of a raw string frame described by ``layout``."""
    return {c: pl.String() for c in (layout.date_column, *layout.value_columns)}


def check_category(name: str, values: Sequence[str], allowed: Sequence[str]) -> GateResult:
    """Check that a categorical column holds only ``allowed`` values."""
    unexpected = sorted(set(values) - set(allowed))
    if unexpected:
        return _result(name, GateStatus.FAIL, f"unexpected values {unexpected[:_EXAMPLES]}")
    return _result(name, GateStatus.PASS, f"values {sorted(set(values))}")


def check_missing(
    name: str, raw: pl.DataFrame, layout: RawLayout, window: DateWindow
) -> GateResult:
    """Count recognised missing-value markers by series and reject unrecognised tokens.

    Unrecognised tokens are searched in the whole file. Marker counts are reported for
    the rows dated inside ``window``.
    """
    absent = [c for c in (layout.date_column, *layout.value_columns) if c not in raw.columns]
    if absent:
        return _result(name, GateStatus.FAIL, f"missing columns {absent}")
    dates = raw.get_column(layout.date_column).str.to_date(layout.date_format, strict=False)
    bad_dates = raw.get_column(layout.date_column).filter(dates.is_null()).to_list()
    in_window = dates.is_between(window.start, window.end, closed="both").fill_null(False)
    counts: list[str] = []
    unrecognised: list[str] = []
    for column in layout.value_columns:
        tokens = raw.get_column(column)
        markers = marker_mask(tokens, layout)
        numeric = tokens.str.contains(NUMBER_PATTERN)
        bad = tokens.filter(~(markers | numeric)).unique().sort().to_list()
        unrecognised.extend(f"{column}={token!r}" for token in bad[:_EXAMPLES])
        counts.append(f"{column}={int((markers & in_window).sum())}")
    window_rows = int(in_window.sum())
    if bad_dates or unrecognised:
        parts = []
        if bad_dates:
            parts.append(f"unparseable dates {bad_dates[:_EXAMPLES]}")
        if unrecognised:
            parts.append(f"unrecognised tokens {unrecognised}")
        return _result(name, GateStatus.FAIL, "; ".join(parts))
    detail = f"missing in window ({window_rows} rows): " + ", ".join(counts)
    return _result(name, GateStatus.PASS, detail)


def check_dates(
    name: str,
    frame: pl.DataFrame,
    window: DateWindow,
    *,
    raw_dates: pl.Series | None = None,
) -> GateResult:
    """Check that dates are non-null, strictly increasing, unique and inside ``window``.

    A warning is issued if the first or last date is more than ``MAX_EDGE_GAP_DAYS``
    from the corresponding window bound. If ``raw_dates`` (the dates of every parsed
    raw row) is given, the number of raw rows dated outside ``window`` is reported as
    information; it does not affect the status.
    """
    if frame.height == 0:
        return _result(name, GateStatus.FAIL, "no rows")
    dates = frame.get_column("date")
    problems: list[str] = []
    nulls = dates.null_count()
    if nulls:
        problems.append(f"{nulls} null dates")
    steps = dates.diff().drop_nulls()
    non_increasing = int((steps <= timedelta(0)).sum())
    if non_increasing:
        problems.append(f"{non_increasing} non-increasing steps")
    duplicates = dates.len() - dates.n_unique()
    if duplicates:
        problems.append(f"{duplicates} duplicate dates")
    outside = int((~dates.is_between(window.start, window.end, closed="both")).sum())
    if outside:
        problems.append(f"{outside} dates outside {window.start}..{window.end}")
    if problems:
        return _result(name, GateStatus.FAIL, "; ".join(problems))
    first = as_date(dates.min())
    last = as_date(dates.max())
    detail = f"{frame.height} dates {first}..{last}"
    if raw_dates is not None:
        before = int((raw_dates < window.start).sum())
        after = int((raw_dates > window.end).sum())
        detail += (
            f"; {before + after} of {raw_dates.len()} raw rows outside the window "
            f"({before} before, {after} after)"
        )
    head_gap = (first - window.start).days
    tail_gap = (window.end - last).days
    if head_gap > MAX_EDGE_GAP_DAYS or tail_gap > MAX_EDGE_GAP_DAYS:
        return _result(
            name,
            GateStatus.WARN,
            f"{detail}; edge gaps {head_gap} and {tail_gap} days exceed {MAX_EDGE_GAP_DAYS}",
        )
    return _result(name, GateStatus.PASS, detail)


def check_ranges(
    name: str,
    frame: pl.DataFrame,
    columns: Sequence[str],
    lower: float = RATE_LOWER,
    upper: float = RATE_UPPER,
) -> GateResult:
    """Check that every non-null value of ``columns`` is finite and in ``[lower, upper]``."""
    offending: list[str] = []
    extremes: list[str] = []
    for column in columns:
        values = frame.get_column(column).drop_nulls()
        bad = frame.filter(
            pl.col(column).is_not_null()
            & (~pl.col(column).is_finite() | (pl.col(column) < lower) | (pl.col(column) > upper))
        )
        if bad.height:
            first = bad.row(0, named=True)
            offending.append(
                f"{column}: {bad.height} values, first {first['date']}={first[column]}"
            )
        if values.len():
            low, high = as_float(values.min()), as_float(values.max())
            extremes.append(f"{column} [{low:.6f}, {high:.6f}]")
    if offending:
        return _result(
            name, GateStatus.FAIL, f"outside [{lower}, {upper}]: " + "; ".join(offending)
        )
    return _result(name, GateStatus.PASS, "; ".join(extremes))


def check_equity_returns(
    name: str,
    frame: pl.DataFrame,
    column: str = "mkt_log_return",
    max_abs_simple: float = MAX_ABS_DAILY_EQUITY_RETURN,
) -> GateResult:
    """Check that every daily simple return ``exp(r) - 1`` is finite and below the bound."""
    simple = frame.select(pl.col("date"), (pl.col(column).exp() - 1.0).alias("simple"))
    bad = simple.filter(
        pl.col("simple").is_not_null()
        & (~pl.col("simple").is_finite() | (pl.col("simple").abs() >= max_abs_simple))
    )
    if bad.height:
        rows = [f"{r['date']}={r['simple']:.6f}" for r in bad.head(_EXAMPLES).iter_rows(named=True)]
        return _result(
            name, GateStatus.FAIL, f"{bad.height} returns with |R| >= {max_abs_simple}: {rows}"
        )
    values = simple.get_column("simple").drop_nulls()
    if values.len() == 0:
        return _result(name, GateStatus.FAIL, "no equity returns")
    return _result(
        name,
        GateStatus.PASS,
        f"simple return range [{as_float(values.min()):.6f}, {as_float(values.max()):.6f}], "
        f"{simple.get_column('simple').null_count()} null",
    )


def check_coverage(name: str, calendar_dates: int, minimum: int = MIN_CALENDAR_DATES) -> GateResult:
    """Check that the model calendar holds at least ``minimum`` dates."""
    status = GateStatus.PASS if calendar_dates >= minimum else GateStatus.FAIL
    return _result(name, status, f"{calendar_dates} model-calendar dates (minimum {minimum})")


def cross_source_gap(zero: pl.DataFrame, bills: pl.DataFrame) -> pl.DataFrame:
    """Return ``date, par5, cmt5, gap_bp`` on dates where both 5-year par yields exist.

    ``gap_bp = (par5 - cmt5) * 1e4`` with ``par5`` the fitted Svensson par yield and
    ``cmt5`` the H.15 constant-maturity yield.
    """
    return (
        zero.select("date", "par5")
        .join(bills.select("date", "cmt5"), on="date", how="inner")
        .drop_nulls()
        .with_columns(((pl.col("par5") - pl.col("cmt5")) * 1e4).alias("gap_bp"))
        .sort("date")
    )


def check_cross_source(
    name: str,
    zero: pl.DataFrame,
    bills: pl.DataFrame,
    warn_bp: float = CROSS_SOURCE_WARN_BP,
) -> GateResult:
    """Report the mean absolute gap between fitted and constant-maturity 5-year par yields."""
    gaps = cross_source_gap(zero, bills)
    if gaps.height == 0:
        return _result(name, GateStatus.FAIL, "no common dates with both 5-year par yields")
    gap = gaps.get_column("gap_bp")
    mean_abs = as_float(gap.abs().mean())
    mean = as_float(gap.mean())
    std = as_float(gap.std())
    max_abs = as_float(gap.abs().max())
    detail = (
        f"n={gaps.height}, mean |gap|={mean_abs:.3f} bp, mean gap={mean:.3f} bp, "
        f"sd={std:.3f} bp, max |gap|={max_abs:.3f} bp (warn above {warn_bp} bp)"
    )
    status = GateStatus.WARN if mean_abs > warn_bp else GateStatus.PASS
    return _result(name, status, detail)


def check_integrity(name: str, record: SourceRecord | None, path: Path) -> GateResult:
    """Compare the SHA-256 of the raw file at ``path`` with its manifest record.

    Fails when the record or file is absent or the checksum differs. Warns when the
    most recent retrieval replaced a file with different content.
    """
    if record is None:
        return _result(name, GateStatus.FAIL, "no manifest record")
    if not path.is_file():
        return _result(name, GateStatus.FAIL, f"raw file not found: {path}")
    actual = sha256_file(path)
    if actual != record.sha256:
        return _result(
            name,
            GateStatus.FAIL,
            f"checksum mismatch: file {actual[:12]} != manifest {record.sha256[:12]}",
        )
    if record.status is SourceStatus.CHECKSUM_MISMATCH:
        previous = (record.previous_sha256 or "unknown")[:12]
        return _result(
            name,
            GateStatus.WARN,
            f"sha256 {actual[:12]}; replaced earlier file {previous} "
            f"(kept as {record.previous_raw_file})",
        )
    return _result(name, GateStatus.PASS, f"sha256 {actual[:12]}")


def robust_scale(series: pl.Series) -> tuple[float, float]:
    """Return ``(median, MAD_TO_SD * median absolute deviation)`` of the non-null values."""
    values = series.drop_nulls().cast(pl.Float64)
    if values.len() == 0:
        return math.nan, math.nan
    median = as_float(values.median())
    mad = as_float((values - median).abs().median())
    return median, MAD_TO_SD * mad


def robust_outliers(
    frame: pl.DataFrame, columns: Sequence[str], threshold: float = OUTLIER_ROBUST_SD
) -> tuple[pl.DataFrame, list[str]]:
    """List values more than ``threshold`` robust standard deviations from the median.

    Returns a frame ``date, column, value, robust_z`` and the columns that could not be
    assessed because their robust scale is zero or undefined. The input is not modified.
    """
    rows: list[dict[str, object]] = []
    unassessed: list[str] = []
    for column in columns:
        values = frame.select("date", column).drop_nulls()
        median, scale = robust_scale(values.get_column(column))
        if not math.isfinite(scale) or scale == 0.0:
            unassessed.append(column)
            continue
        flagged = values.with_columns(((pl.col(column) - median) / scale).alias("robust_z")).filter(
            pl.col("robust_z").abs() > threshold
        )
        rows.extend(
            {"date": r["date"], "column": column, "value": r[column], "robust_z": r["robust_z"]}
            for r in flagged.iter_rows(named=True)
        )
    schema = {
        "date": pl.Date(),
        "column": pl.String(),
        "value": pl.Float64(),
        "robust_z": pl.Float64(),
    }
    return pl.DataFrame(rows, schema=schema).sort("column", "date"), unassessed


def check_outliers(
    name: str,
    frame: pl.DataFrame,
    columns: Sequence[str],
    threshold: float = OUTLIER_ROBUST_SD,
) -> GateResult:
    """List changes beyond ``threshold`` robust standard deviations; never removes them.

    Warns when any change is listed or any column cannot be assessed.
    """
    flagged, unassessed = robust_outliers(frame, columns, threshold)
    if flagged.height == 0 and not unassessed:
        return _result(name, GateStatus.PASS, f"no changes beyond {threshold} robust sd")
    counts = flagged.group_by("column").len().sort("column")
    by_column = ", ".join(f"{r['column']}={r['len']}" for r in counts.iter_rows(named=True))
    listing = "; ".join(
        f"{r['date']} {r['column']} {r['value']:.6f} (z={r['robust_z']:.1f})"
        for r in flagged.iter_rows(named=True)
    )
    detail = f"{flagged.height} changes beyond {threshold} robust sd [{by_column}]: {listing}"
    if unassessed:
        detail += f"; zero or undefined robust scale, not assessed: {unassessed}"
    return _result(name, GateStatus.WARN, detail)


def _dates(days: Sequence[date]) -> str:
    return "[" + ", ".join(d.isoformat() for d in days) + "]"


def check_absences(name: str, absences: AbsenceClassification) -> GateResult:
    """Check the closure and missing-date classification of the model series.

    Fails when any series has more than ``absences.max_missing`` missing dates. Warns
    when any series has a missing date (merged into the next observation and flagged)
    or an observation on a listed closure. Every missing date is listed.
    """
    parts: list[str] = []
    for series in absences.series.values():
        part = (
            f"{series.series} [{series.calendar}]: {len(series.closures)} closures, "
            f"{len(series.missing)} missing"
        )
        if series.missing:
            part += f" {_dates(series.missing)}"
        if series.observed_on_closure:
            part += f", observed on closures {_dates(series.observed_on_closure)}"
        parts.append(part)
    patterns = ", ".join(f"{k}={v}" for k, v in absences.patterns().items())
    detail = "; ".join(parts) + f"; absent weekdays by series set: {patterns or 'none'}"
    exceeded = absences.exceeded()
    if exceeded:
        return _result(
            name,
            GateStatus.FAIL,
            f"more than {absences.max_missing} missing dates in {list(exceeded)}; {detail}",
        )
    observed_on_closure = any(s.observed_on_closure for s in absences.series.values())
    if absences.flagged():
        return _result(
            name, GateStatus.WARN, f"missing dates merged into the next observation; {detail}"
        )
    if observed_on_closure:
        return _result(name, GateStatus.WARN, f"observations on listed closures; {detail}")
    return _result(name, GateStatus.PASS, detail)
