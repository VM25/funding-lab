"""Quality gates: each gate on passing and failing synthetic inputs."""

import math
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from marginbound.data.manifest import SourceRecord, SourceStatus, sha256_bytes
from marginbound.data.normalize import LAYOUTS
from marginbound.data.quality import (
    GateStatus,
    check_category,
    check_coverage,
    check_cross_source,
    check_dates,
    check_equity_returns,
    check_integrity,
    check_missing,
    check_outliers,
    check_ranges,
    check_schema,
    has_failure,
    raw_schema,
    robust_outliers,
)
from marginbound.data.sources import DateWindow, SourceId

WINDOW = DateWindow(date(2024, 1, 1), date(2024, 1, 10))


def dated(values: dict[str, list[float | None]], days: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {"date": [date(2024, 1, d) for d in days], **values},
        schema_overrides={k: pl.Float64 for k in values},
    )


def test_schema_pass_and_fail() -> None:
    expected = {"date": pl.Date(), "rate": pl.Float64()}
    good = dated({"rate": [0.01]}, [2])
    assert check_schema("s", good, expected).status is GateStatus.PASS
    missing = good.drop("rate")
    assert check_schema("s", missing, expected).status is GateStatus.FAIL
    wrong = good.with_columns(pl.col("rate").cast(pl.String))
    result = check_schema("s", wrong, expected)
    assert result.status is GateStatus.FAIL
    assert "wrong types" in result.detail


def test_raw_schema_requires_string_columns() -> None:
    layout = LAYOUTS[SourceId.NYFED_SOFR]
    raw = pl.DataFrame({"Effective Date": ["01/02/2024"], "Rate (%)": ["5.31"]})
    assert check_schema("s", raw, raw_schema(layout)).status is GateStatus.PASS
    assert check_schema("s", raw.drop("Rate (%)"), raw_schema(layout)).status is GateStatus.FAIL


def test_category_pass_and_fail() -> None:
    assert check_category("c", ["SOFR", "SOFR"], ["SOFR"]).status is GateStatus.PASS
    assert check_category("c", ["SOFR", "BGCR"], ["SOFR"]).status is GateStatus.FAIL


def test_missing_counts_markers_by_series() -> None:
    layout = LAYOUTS[SourceId.FED_H15_BILLS]
    raw = pl.DataFrame(
        {
            "Time Period": ["2023-12-29", "2024-01-02", "2024-01-03"],
            "RIFLGFCM03_N.B": ["ND", "5.0", "ND"],
            "RIFLGFCM06_N.B": ["5.0", "5.0", "ND"],
            "RIFLGFCY05_N.B": ["4.0", "4.0", "4.0"],
        }
    )
    result = check_missing("m", raw, layout, WINDOW)
    assert result.status is GateStatus.PASS
    assert "RIFLGFCM03_N.B=1" in result.detail
    assert "RIFLGFCM06_N.B=1" in result.detail
    assert "RIFLGFCY05_N.B=0" in result.detail


def test_missing_fails_on_unrecognised_marker() -> None:
    layout = LAYOUTS[SourceId.FED_H15_BILLS]
    raw = pl.DataFrame(
        {
            "Time Period": ["2024-01-02", "2024-01-03"],
            "RIFLGFCM03_N.B": ["5.0", "NA"],
            "RIFLGFCM06_N.B": ["5.0", "5.0"],
            "RIFLGFCY05_N.B": ["4.0", ""],
        }
    )
    result = check_missing("m", raw, layout, WINDOW)
    assert result.status is GateStatus.FAIL
    assert "'NA'" in result.detail
    assert "''" in result.detail


def test_missing_fails_on_unparseable_date() -> None:
    layout = LAYOUTS[SourceId.NYFED_SOFR]
    raw = pl.DataFrame({"Effective Date": ["2024-01-02"], "Rate (%)": ["5.31"]})
    assert check_missing("m", raw, layout, WINDOW).status is GateStatus.FAIL


def test_dates_pass() -> None:
    frame = dated({"r": [0.0, 0.0, 0.0]}, [2, 3, 8])
    assert check_dates("d", frame, WINDOW).status is GateStatus.PASS


@pytest.mark.parametrize(
    ("days", "fragment"),
    [
        ([2, 4, 3], "non-increasing"),
        ([2, 3, 3], "duplicate"),
        ([2, 3, 11], "outside"),
    ],
)
def test_dates_fail(days: list[int], fragment: str) -> None:
    frame = dated({"r": [0.0] * len(days)}, days)
    result = check_dates("d", frame, WINDOW)
    assert result.status is GateStatus.FAIL
    assert fragment in result.detail


def test_dates_fail_when_empty() -> None:
    frame = dated({"r": []}, [])
    assert check_dates("d", frame, WINDOW).status is GateStatus.FAIL


def test_dates_warn_on_large_edge_gap() -> None:
    wide = DateWindow(date(2023, 12, 1), date(2024, 1, 10))
    frame = dated({"r": [0.0, 0.0]}, [9, 10])
    assert check_dates("d", frame, wide).status is GateStatus.WARN


def test_ranges_pass_and_fail() -> None:
    good = dated({"z": [-0.01, 0.0, 0.20, None]}, [2, 3, 4, 5])
    assert check_ranges("r", good, ["z"]).status is GateStatus.PASS
    high = dated({"z": [0.05, 0.2001]}, [2, 3])
    assert check_ranges("r", high, ["z"]).status is GateStatus.FAIL
    low = dated({"z": [-0.0101, 0.05]}, [2, 3])
    assert check_ranges("r", low, ["z"]).status is GateStatus.FAIL
    nan = dated({"z": [math.nan]}, [2])
    assert check_ranges("r", nan, ["z"]).status is GateStatus.FAIL


def test_equity_returns_pass_and_fail() -> None:
    good = dated({"mkt_log_return": [math.log(1.2499), math.log(0.7501)]}, [2, 3])
    assert check_equity_returns("e", good).status is GateStatus.PASS
    up = dated({"mkt_log_return": [math.log(1.25)]}, [2])
    assert check_equity_returns("e", up).status is GateStatus.FAIL
    down = dated({"mkt_log_return": [math.log(0.70)]}, [2])
    assert check_equity_returns("e", down).status is GateStatus.FAIL
    empty = dated({"mkt_log_return": [None]}, [2])
    assert check_equity_returns("e", empty).status is GateStatus.FAIL


def test_coverage_pass_and_fail() -> None:
    assert check_coverage("c", 1900).status is GateStatus.PASS
    assert check_coverage("c", 1899).status is GateStatus.FAIL


def test_cross_source_pass_warn_and_fail() -> None:
    zero = dated({"par5": [0.0400, 0.0410]}, [2, 3])
    close = dated({"cmt5": [0.0398, 0.0412]}, [2, 3])
    result = check_cross_source("x", zero, close)
    assert result.status is GateStatus.PASS
    assert "mean |gap|=2.000 bp" in result.detail
    far = dated({"cmt5": [0.0388, 0.0398]}, [2, 3])
    assert check_cross_source("x", zero, far).status is GateStatus.WARN
    disjoint = dated({"cmt5": [0.04]}, [9])
    assert check_cross_source("x", zero, disjoint).status is GateStatus.FAIL


def _record(path: Path, digest: str, status: SourceStatus) -> SourceRecord:
    return SourceRecord(
        id="fed_gsw",
        provider="p",
        url="https://example.invalid/f.csv",
        raw_file=path.name,
        retrieved_utc=datetime(2024, 1, 1, tzinfo=UTC),
        sha256=digest,
        bytes=path.stat().st_size if path.exists() else 0,
        licence="l",
        notice="n",
        citation="c",
        committed=True,
        status=status,
        previous_sha256=sha256_bytes(b"older")
        if status is SourceStatus.CHECKSUM_MISMATCH
        else None,
    )


def test_integrity_pass_and_fail(tmp_path: Path) -> None:
    path = tmp_path / "f.csv"
    path.write_bytes(b"payload")
    record = _record(path, sha256_bytes(b"payload"), SourceStatus.RETRIEVED)
    assert check_integrity("i", record, path).status is GateStatus.PASS
    assert check_integrity("i", None, path).status is GateStatus.FAIL
    assert check_integrity("i", record, tmp_path / "absent.csv").status is GateStatus.FAIL
    path.write_bytes(b"revised payload")
    result = check_integrity("i", record, path)
    assert result.status is GateStatus.FAIL
    assert "checksum mismatch" in result.detail


def test_integrity_warns_after_recorded_revision(tmp_path: Path) -> None:
    path = tmp_path / "f.csv"
    path.write_bytes(b"payload")
    record = _record(path, sha256_bytes(b"payload"), SourceStatus.CHECKSUM_MISMATCH)
    assert check_integrity("i", record, path).status is GateStatus.WARN


def test_outliers_listed_and_never_removed() -> None:
    values: list[float | None] = [0.001, -0.001, 0.0005, -0.0005, 0.0, 0.0002, -0.0002, 0.05]
    frame = dated({"d": values}, list(range(1, 9)))
    before = frame.clone()
    result = check_outliers("o", frame, ["d"])
    assert result.status is GateStatus.WARN
    assert "2024-01-08 d" in result.detail
    assert frame.equals(before)
    flagged, unassessed = robust_outliers(frame, ["d"])
    assert flagged.get_column("date").to_list() == [date(2024, 1, 8)]
    assert unassessed == []


def test_outliers_pass_without_extremes() -> None:
    frame = dated({"d": [0.001, -0.001, 0.0005, -0.0005, 0.0]}, [1, 2, 3, 4, 5])
    assert check_outliers("o", frame, ["d"]).status is GateStatus.PASS


def test_outliers_warn_when_scale_is_zero() -> None:
    frame = dated({"d": [0.0, 0.0, 0.0, 0.01]}, [1, 2, 3, 4])
    result = check_outliers("o", frame, ["d"])
    assert result.status is GateStatus.WARN
    assert "not assessed" in result.detail


def test_has_failure() -> None:
    results = [check_coverage("a", 2000), check_coverage("b", 1)]
    assert has_failure(results)
    assert not has_failure(results[:1])
