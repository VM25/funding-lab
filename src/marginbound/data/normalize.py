"""Parsing of raw provider files and conversion to normalised Polars frames.

Parsing happens in two steps. ``read_raw`` returns every field of the required
columns as a string, so that missing-value markers can be audited exactly. ``to_numeric``
then converts recognised markers to null and every other token to a number; a token
that is neither raises ``SourceFormatError``. The ``normalize_*`` functions restrict a
numeric frame to a date window and convert provider units to decimals.

All rates in normalised frames are decimals per annum (0.04 means 4%).
"""

import io
import math
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import polars as pl

from marginbound.data.sources import DateWindow, SourceId


class SourceFormatError(Exception):
    """Raised when a raw file does not have the documented layout."""


@dataclass(frozen=True, slots=True)
class RawLayout:
    """Layout of the required part of a raw provider file.

    Attributes:
        source_id: Source the layout describes.
        date_column: Name of the date column in the raw header.
        date_format: ``strftime`` format of the date column.
        value_columns: Required value columns, in provider units.
        missing_markers: Tokens that denote a missing value.
        descending: Whether the provider lists dates newest first.
    """

    source_id: SourceId
    date_column: str
    date_format: str
    value_columns: tuple[str, ...]
    missing_markers: frozenset[str]
    descending: bool = False


GSW_ZERO_COLUMNS: Final = {
    "SVENY01": "y1",
    "SVENY02": "y2",
    "SVENY03": "y3",
    "SVENY05": "y5",
    "SVENY07": "y7",
    "SVENY10": "y10",
}
GSW_PAR5_COLUMN: Final = "SVENPY05"
H15_COLUMNS: Final = {
    "RIFLGFCM03_N.B": "m3",
    "RIFLGFCM06_N.B": "m6",
    "RIFLGFCY05_N.B": "cmt5",
}
SOFR_RATE_COLUMN: Final = "Rate (%)"
SOFR_TYPE_COLUMN: Final = "Rate Type"
FRENCH_COLUMNS: Final = ("Mkt-RF", "RF")

BILL_MATURITY_YEARS: Final = {"m3": 0.25, "m6": 0.5}
"""Maturity in years used to convert each bill yield to a zero rate."""

LAYOUTS: Final[Mapping[SourceId, RawLayout]] = {
    SourceId.FED_GSW: RawLayout(
        source_id=SourceId.FED_GSW,
        date_column="Date",
        date_format="%Y-%m-%d",
        value_columns=(*GSW_ZERO_COLUMNS, GSW_PAR5_COLUMN),
        missing_markers=frozenset({"NA", ""}),
    ),
    SourceId.FED_H15_BILLS: RawLayout(
        source_id=SourceId.FED_H15_BILLS,
        date_column="Time Period",
        date_format="%Y-%m-%d",
        value_columns=tuple(H15_COLUMNS),
        missing_markers=frozenset({"ND"}),
    ),
    SourceId.NYFED_SOFR: RawLayout(
        source_id=SourceId.NYFED_SOFR,
        date_column="Effective Date",
        date_format="%m/%d/%Y",
        value_columns=(SOFR_RATE_COLUMN,),
        missing_markers=frozenset(),
        descending=True,
    ),
    SourceId.FRENCH_DAILY_FACTORS: RawLayout(
        source_id=SourceId.FRENCH_DAILY_FACTORS,
        date_column="date",
        date_format="%Y%m%d",
        value_columns=FRENCH_COLUMNS,
        missing_markers=frozenset({"-99.99", "-999"}),
    ),
}

GSW_SCHEMA: Final[Mapping[str, pl.DataType]] = {
    "date": pl.Date(),
    **{name: pl.Float64() for name in GSW_ZERO_COLUMNS.values()},
    "par5": pl.Float64(),
}
BILLS_SCHEMA: Final[Mapping[str, pl.DataType]] = {
    "date": pl.Date(),
    "m3": pl.Float64(),
    "m6": pl.Float64(),
    "z3m": pl.Float64(),
    "z6m": pl.Float64(),
    "cmt5": pl.Float64(),
}
SOFR_SCHEMA: Final[Mapping[str, pl.DataType]] = {"date": pl.Date(), "rate": pl.Float64()}
EQUITY_SCHEMA: Final[Mapping[str, pl.DataType]] = {
    "date": pl.Date(),
    "mkt_log_return": pl.Float64(),
}

NUMBER_PATTERN: Final = r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$"
"""Regular expression of a plain decimal or scientific number token."""
_MAX_ZIP_MEMBER_BYTES: Final = 64 * 1024 * 1024


def _decode(payload: bytes) -> str:
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = payload.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_string_table(text: str) -> pl.DataFrame:
    frame = pl.read_csv(
        io.StringIO(text),
        infer_schema=False,
        empty_string_is_null=False,
        truncate_ragged_lines=False,
    )
    return frame.with_columns(pl.all().fill_null("").str.strip_chars())


def _select_required(
    frame: pl.DataFrame, layout: RawLayout, extra: tuple[str, ...] = ()
) -> pl.DataFrame:
    wanted = (layout.date_column, *layout.value_columns, *extra)
    present = [name for name in wanted if name in frame.columns]
    return frame.select(present)


def read_gsw_raw(payload: bytes) -> pl.DataFrame:
    """Read ``feds200628.csv`` into a string frame of the date and required columns.

    The file starts with a free-text preamble; the table header is the first line
    whose first field is ``Date``.
    """
    text = _decode(payload)
    lines = text.split("\n")
    header = next((i for i, line in enumerate(lines) if line.startswith("Date,")), None)
    if header is None:
        raise SourceFormatError("fed_gsw: no header line starting with 'Date,'")
    frame = _read_string_table("\n".join(lines[header:]))
    return _select_required(frame, LAYOUTS[SourceId.FED_GSW])


def read_h15_raw(payload: bytes) -> pl.DataFrame:
    """Read a Data Download Program CSV (series in columns, labels included).

    The first five lines are series metadata; the sixth holds the series mnemonics.
    """
    text = _decode(payload)
    lines = text.split("\n")
    if not lines or not lines[0].startswith('"Series Description"'):
        raise SourceFormatError("fed_h15_bills: missing 'Series Description' label block")
    header = next((i for i, line in enumerate(lines) if line.startswith('"Time Period"')), None)
    if header is None:
        raise SourceFormatError("fed_h15_bills: no 'Time Period' header line")
    frame = _read_string_table("\n".join(lines[header:]))
    return _select_required(frame, LAYOUTS[SourceId.FED_H15_BILLS])


def read_sofr_raw(payload: bytes) -> pl.DataFrame:
    """Read a New York Fed Markets API SOFR search CSV.

    The ``Rate Type`` column is retained so that the rate type can be verified.
    """
    text = _decode(payload)
    frame = _read_string_table(text.strip("\n") + "\n")
    return _select_required(frame, LAYOUTS[SourceId.NYFED_SOFR], extra=(SOFR_TYPE_COLUMN,))


def read_french_raw(payload: bytes) -> pl.DataFrame:
    """Read the daily factor table from the French library zip archive.

    The archive must hold exactly one CSV member. The table starts at the line whose
    first fields are ``,Mkt-RF`` and ends at the first blank line after it.
    """
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise SourceFormatError("french_daily_factors: payload is not a zip archive") from exc
    with archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        if len(members) != 1 or not members[0].filename.lower().endswith(".csv"):
            names = [info.filename for info in members]
            raise SourceFormatError(f"french_daily_factors: expected one CSV member, got {names}")
        if members[0].file_size > _MAX_ZIP_MEMBER_BYTES:
            raise SourceFormatError("french_daily_factors: CSV member is too large")
        text = _decode(archive.read(members[0]))
    lines = text.split("\n")
    header = next(
        (i for i, line in enumerate(lines) if line.replace(" ", "").startswith(",Mkt-RF")), None
    )
    if header is None:
        raise SourceFormatError("french_daily_factors: no ',Mkt-RF' header line")
    end = next((i for i in range(header + 1, len(lines)) if not lines[i].strip()), len(lines))
    table = "\n".join(["date" + lines[header].strip(), *lines[header + 1 : end]])
    frame = _read_string_table(table)
    return _select_required(frame, LAYOUTS[SourceId.FRENCH_DAILY_FACTORS])


def read_raw(source_id: SourceId, payload: bytes) -> pl.DataFrame:
    """Read the raw payload of ``source_id`` into a string frame."""
    readers = {
        SourceId.FED_GSW: read_gsw_raw,
        SourceId.FED_H15_BILLS: read_h15_raw,
        SourceId.NYFED_SOFR: read_sofr_raw,
        SourceId.FRENCH_DAILY_FACTORS: read_french_raw,
    }
    return readers[source_id](payload)


def to_numeric(raw: pl.DataFrame, layout: RawLayout) -> pl.DataFrame:
    """Convert a string frame to ``date`` (Date) and Float64 value columns.

    Values keep provider units and provider row order. Missing markers become null.

    Raises:
        SourceFormatError: If a required column is absent, a date does not match the
            layout format, or a value is neither a number nor a recognised marker.
    """
    absent = [c for c in (layout.date_column, *layout.value_columns) if c not in raw.columns]
    if absent:
        raise SourceFormatError(f"{layout.source_id}: missing columns {absent}")
    dates = raw.get_column(layout.date_column).str.to_date(layout.date_format, strict=False)
    bad_dates = raw.get_column(layout.date_column).filter(dates.is_null())
    if bad_dates.len() > 0:
        raise SourceFormatError(
            f"{layout.source_id}: unparseable dates {bad_dates.head(3).to_list()}"
        )
    columns: dict[str, pl.Series] = {"date": dates.alias("date")}
    for name in layout.value_columns:
        tokens = raw.get_column(name)
        is_marker = marker_mask(tokens, layout)
        valid = tokens.str.contains(NUMBER_PATTERN)
        bad = tokens.filter(~(is_marker | valid))
        if bad.len() > 0:
            raise SourceFormatError(
                f"{layout.source_id}: unrecognised tokens in {name}: {bad.head(3).to_list()}"
            )
        parsed = tokens.cast(pl.Float64, strict=False)
        missing = pl.Series(name, [None] * tokens.len(), dtype=pl.Float64)
        columns[name] = parsed.zip_with(~is_marker, missing).alias(name)
    return pl.DataFrame(columns)


def marker_mask(tokens: pl.Series, layout: RawLayout) -> pl.Series:
    """Return a Boolean mask of the tokens that are recognised missing-value markers."""
    if not layout.missing_markers:
        return pl.Series(tokens.name, [False] * tokens.len(), dtype=pl.Boolean)
    return tokens.is_in(sorted(layout.missing_markers))


def _restrict(frame: pl.DataFrame, window: DateWindow) -> pl.DataFrame:
    return frame.filter(pl.col("date").is_between(window.start, window.end, closed="both"))


def _drop_unobserved(frame: pl.DataFrame, value_columns: list[str]) -> pl.DataFrame:
    """Drop rows in which every value column is null (published non-observation rows)."""
    return frame.filter(~pl.all_horizontal(pl.col(value_columns).is_null()))


def bill_zero_rate(yield_be: float, maturity_years: float) -> float:
    """Convert a bond-equivalent bill yield to a continuously compounded zero rate.

    ``z = ln(1 + y * m) / m`` with ``y`` and ``z`` as decimals per annum and ``m`` the
    maturity in years.

    Raises:
        ValueError: If ``m`` is not in ``(0, 0.5]`` or ``1 + y * m <= 0``.
    """
    if not 0.0 < maturity_years <= 0.5:
        raise ValueError(f"maturity must be in (0, 0.5] years, got {maturity_years}")
    growth = 1.0 + yield_be * maturity_years
    if growth <= 0.0:
        raise ValueError(f"1 + y*m must be positive, got {growth}")
    return math.log(growth) / maturity_years


def bill_zero_rate_expr(column: str, maturity_years: float) -> pl.Expr:
    """Polars expression applying ``bill_zero_rate`` to a decimal yield column."""
    if not 0.0 < maturity_years <= 0.5:
        raise ValueError(f"maturity must be in (0, 0.5] years, got {maturity_years}")
    return (1.0 + pl.col(column) * maturity_years).log() / maturity_years


def normalize_gsw(numeric: pl.DataFrame, window: DateWindow) -> pl.DataFrame:
    """Return ``date, y1, y2, y3, y5, y7, y10, par5`` as decimals within ``window``.

    ``y*`` are continuously compounded zero yields; ``par5`` is the coupon-equivalent
    5-year par yield. Rows in which every value is missing are dropped.
    """
    frame = numeric.select(
        pl.col("date"),
        *[(pl.col(raw) / 100.0).alias(name) for raw, name in GSW_ZERO_COLUMNS.items()],
        (pl.col(GSW_PAR5_COLUMN) / 100.0).alias("par5"),
    )
    frame = _drop_unobserved(_restrict(frame, window), [c for c in frame.columns if c != "date"])
    return frame.cast(pl.Schema(GSW_SCHEMA))


def normalize_h15(numeric: pl.DataFrame, window: DateWindow) -> pl.DataFrame:
    """Return ``date, m3, m6, z3m, z6m, cmt5`` as decimals within ``window``.

    ``m3`` and ``m6`` are bond-equivalent constant-maturity bill yields, ``z3m`` and
    ``z6m`` the continuously compounded zero rates at 0.25 and 0.5 years, and ``cmt5``
    the 5-year constant-maturity par yield. Rows in which every value is missing are
    dropped.
    """
    frame = numeric.select(
        pl.col("date"), *[(pl.col(raw) / 100.0).alias(name) for raw, name in H15_COLUMNS.items()]
    )
    frame = frame.with_columns(
        bill_zero_rate_expr("m3", BILL_MATURITY_YEARS["m3"]).alias("z3m"),
        bill_zero_rate_expr("m6", BILL_MATURITY_YEARS["m6"]).alias("z6m"),
    ).select(list(BILLS_SCHEMA))
    frame = _drop_unobserved(_restrict(frame, window), [c for c in frame.columns if c != "date"])
    return frame.cast(pl.Schema(BILLS_SCHEMA))


def normalize_sofr(numeric: pl.DataFrame, window: DateWindow) -> pl.DataFrame:
    """Return ``date, rate`` (decimal) within ``window``, oldest date first.

    The provider lists dates newest first; the row order is reversed, not sorted, so
    that an ordering defect remains visible to the date gate.
    """
    frame = numeric.select(pl.col("date"), (pl.col(SOFR_RATE_COLUMN) / 100.0).alias("rate"))
    if LAYOUTS[SourceId.NYFED_SOFR].descending:
        frame = frame.reverse()
    return _restrict(frame, window).cast(pl.Schema(SOFR_SCHEMA))


def sofr_rate_types(raw: pl.DataFrame) -> list[str]:
    """Return the distinct ``Rate Type`` values of a raw SOFR frame."""
    if SOFR_TYPE_COLUMN not in raw.columns:
        raise SourceFormatError(f"nyfed_sofr: missing column {SOFR_TYPE_COLUMN!r}")
    return sorted(raw.get_column(SOFR_TYPE_COLUMN).unique().to_list())


def normalize_french(numeric: pl.DataFrame, window: DateWindow) -> pl.DataFrame:
    """Return ``date, mkt_log_return`` within ``window``.

    ``mkt_log_return = ln(1 + (Mkt-RF + RF) / 100)`` is the daily log total return of
    the market portfolio. Rows with a missing input keep a null return so that the
    gap is visible downstream.
    """
    simple = (pl.col("Mkt-RF") + pl.col("RF")) / 100.0
    frame = numeric.select(pl.col("date"), (1.0 + simple).log().alias("mkt_log_return"))
    return _restrict(frame, window).cast(pl.Schema(EQUITY_SCHEMA))


def normalize(source_id: SourceId, numeric: pl.DataFrame, window: DateWindow) -> pl.DataFrame:
    """Dispatch to the ``normalize_*`` function of ``source_id``."""
    functions = {
        SourceId.FED_GSW: normalize_gsw,
        SourceId.FED_H15_BILLS: normalize_h15,
        SourceId.NYFED_SOFR: normalize_sofr,
        SourceId.FRENCH_DAILY_FACTORS: normalize_french,
    }
    return functions[source_id](numeric, window)


NORMALIZED_SCHEMAS: Final[Mapping[SourceId, Mapping[str, pl.DataType]]] = {
    SourceId.FED_GSW: GSW_SCHEMA,
    SourceId.FED_H15_BILLS: BILLS_SCHEMA,
    SourceId.NYFED_SOFR: SOFR_SCHEMA,
    SourceId.FRENCH_DAILY_FACTORS: EQUITY_SCHEMA,
}
