"""Validation and normalisation pipeline from raw files to processed outputs.

``run_build`` evaluates the quality gates in order and stops at the first failure,
raising ``PipelineHaltedError`` with every result obtained so far. Outputs are written by
``write_outputs`` only after all gates have been evaluated without a failure.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final, Literal, NoReturn

import polars as pl

from marginbound.data.calendars import (
    US_BOND_CALENDAR,
    US_EQUITY_CALENDAR,
    CalendarCoverageError,
    MarketCalendar,
)
from marginbound.data.manifest import (
    AbsenceRecord,
    CalendarRecord,
    DatedNoteRecord,
    Manifest,
    OutputRecord,
    SeriesAbsenceRecord,
    SourceRecord,
    SourceStatus,
    sha256_file,
)
from marginbound.data.normalize import (
    LAYOUTS,
    NORMALIZED_SCHEMAS,
    SourceFormatError,
    normalize,
    read_raw,
    sofr_rate_types,
    to_numeric,
)
from marginbound.data.quality import (
    MIN_CALENDAR_DATES,
    GateResult,
    GateStatus,
    as_date,
    check_absences,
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
    raw_schema,
)
from marginbound.data.sample import (
    CHANGE_COLUMNS,
    MAX_MISSING_PER_SERIES,
    AbsenceClassification,
    AbsenceKind,
    AlignmentError,
    ModelSample,
    build_model_sample,
)
from marginbound.data.sources import (
    MODEL_WINDOW,
    PROCESSED_WINDOW,
    SOURCES,
    DateWindow,
    Source,
    SourceId,
)

RANGE_COLUMNS: Final[Mapping[SourceId, tuple[str, ...]]] = {
    SourceId.FED_GSW: ("y1", "y2", "y3", "y5", "y7", "y10", "par5"),
    SourceId.FED_H15_BILLS: ("m3", "m6", "z3m", "z6m", "cmt5"),
    SourceId.NYFED_SOFR: ("rate",),
}


@dataclass(frozen=True, slots=True)
class OutputSpec:
    """A processed output file."""

    name: str
    relative_path: str
    sources: tuple[SourceId, ...]
    committed: bool


OUTPUTS: Final[tuple[OutputSpec, ...]] = (
    OutputSpec(
        "treasury_zero", "processed/treasury_zero.parquet", (SourceId.FED_GSW,), committed=True
    ),
    OutputSpec(
        "treasury_bills",
        "processed/treasury_bills.parquet",
        (SourceId.FED_H15_BILLS,),
        committed=True,
    ),
    OutputSpec("sofr", "processed/sofr.parquet", (SourceId.NYFED_SOFR,), committed=True),
    OutputSpec(
        "model_sample",
        "local/model_sample.parquet",
        (SourceId.FED_GSW, SourceId.FED_H15_BILLS, SourceId.FRENCH_DAILY_FACTORS),
        committed=False,
    ),
)


class PipelineHaltedError(Exception):
    """Raised when a quality gate fails; carries every gate result obtained."""

    def __init__(self, results: list[GateResult]) -> None:
        failed = [r.name for r in results if r.status is GateStatus.FAIL]
        super().__init__(f"quality gate failed: {failed}")
        self.results = results


@dataclass(frozen=True, slots=True)
class SourceData:
    """Parsed content of one raw source file."""

    record: SourceRecord
    raw_rows: int
    raw_first: date
    raw_last: date
    normalized: pl.DataFrame


@dataclass(frozen=True, slots=True)
class BuildResult:
    """Outcome of a pipeline run in which no gate failed."""

    gates: list[GateResult]
    sources: dict[SourceId, SourceData]
    sample: ModelSample
    calendars: tuple[MarketCalendar, ...] = (US_BOND_CALENDAR, US_EQUITY_CALENDAR)

    def output_frames(self) -> dict[str, pl.DataFrame]:
        """Return the frame of every output by output name."""
        return {
            "treasury_zero": self.sources[SourceId.FED_GSW].normalized,
            "treasury_bills": self.sources[SourceId.FED_H15_BILLS].normalized,
            "sofr": self.sources[SourceId.NYFED_SOFR].normalized,
            "model_sample": self.sample.changes,
        }


class _Gates:
    """Accumulates gate results and halts on the first failure."""

    def __init__(self) -> None:
        self.results: list[GateResult] = []

    def add(self, result: GateResult) -> None:
        self.results.append(result)
        if result.status is GateStatus.FAIL:
            raise PipelineHaltedError(self.results)

    def fail(self, name: str, detail: str) -> NoReturn:
        self.results.append(GateResult(name=name, status=GateStatus.FAIL, detail=detail))
        raise PipelineHaltedError(self.results)


def _load_source(
    source: Source, manifest: Manifest, data_dir: Path, window: DateWindow, gates: _Gates
) -> SourceData:
    sid = source.id
    record = manifest.sources.get(sid.value)
    if record is None:
        gates.fail(f"integrity:{sid}", "no manifest record")
    path = data_dir / record.raw_file
    gates.add(check_integrity(f"integrity:{sid}", record, path))
    layout = LAYOUTS[sid]
    payload = path.read_bytes()
    try:
        raw = read_raw(sid, payload)
    except SourceFormatError as exc:
        gates.fail(f"schema:raw:{sid}", str(exc))
    gates.add(check_schema(f"schema:raw:{sid}", raw, raw_schema(layout)))
    if sid is SourceId.NYFED_SOFR:
        gates.add(check_category(f"schema:rate_type:{sid}", sofr_rate_types(raw), ["SOFR"]))
    gates.add(check_missing(f"missing:{sid}", raw, layout, window))
    try:
        numeric = to_numeric(raw, layout)
    except SourceFormatError as exc:
        gates.fail(f"parse:{sid}", str(exc))
    normalized = normalize(sid, numeric, window)
    gates.add(check_schema(f"schema:{sid}", normalized, NORMALIZED_SCHEMAS[sid]))
    raw_dates = numeric.get_column("date")
    gates.add(check_dates(f"dates:{sid}", normalized, window, raw_dates=raw_dates))
    if sid in RANGE_COLUMNS:
        gates.add(check_ranges(f"ranges:{sid}", normalized, RANGE_COLUMNS[sid]))
    else:
        gates.add(check_equity_returns(f"ranges:{sid}", normalized))
    return SourceData(
        record=record,
        raw_rows=numeric.height,
        raw_first=as_date(raw_dates.min()),
        raw_last=as_date(raw_dates.max()),
        normalized=normalized,
    )


def run_build(
    data_dir: Path,
    manifest: Manifest,
    *,
    processed_window: DateWindow = PROCESSED_WINDOW,
    model_window: DateWindow = MODEL_WINDOW,
    min_calendar_dates: int = MIN_CALENDAR_DATES,
    bond_calendar: MarketCalendar = US_BOND_CALENDAR,
    equity_calendar: MarketCalendar = US_EQUITY_CALENDAR,
    max_missing: int = MAX_MISSING_PER_SERIES,
) -> BuildResult:
    """Validate and normalise every source and build the model sample in memory.

    Absent weekdays of the Treasury series are classified against ``bond_calendar``
    and those of the equity series against ``equity_calendar``; more than
    ``max_missing`` missing dates in any series fails the ``absences`` gate.

    Raises:
        PipelineHaltedError: At the first failed gate.
    """
    gates = _Gates()
    loaded = {
        source.id: _load_source(source, manifest, data_dir, processed_window, gates)
        for source in SOURCES
    }
    zero = loaded[SourceId.FED_GSW].normalized
    bills = loaded[SourceId.FED_H15_BILLS].normalized
    equity = loaded[SourceId.FRENCH_DAILY_FACTORS].normalized
    try:
        sample = build_model_sample(
            zero,
            bills,
            equity,
            model_window,
            bond_calendar=bond_calendar,
            equity_calendar=equity_calendar,
            max_missing=max_missing,
        )
    except AlignmentError as exc:
        gates.fail("alignment", str(exc))
    except CalendarCoverageError as exc:
        gates.fail("absences", str(exc))
    if sample.absences is None:
        gates.fail("absences", "no closure classification")
    gates.add(check_absences("absences", sample.absences))
    gates.add(check_coverage("coverage", sample.calendar.height, min_calendar_dates))
    in_model = pl.col("date").is_between(model_window.start, model_window.end, closed="both")
    gates.add(check_cross_source("cross_source", zero.filter(in_model), bills.filter(in_model)))
    gates.add(check_outliers("outliers", sample.changes, CHANGE_COLUMNS))
    return BuildResult(
        gates=gates.results,
        sources=loaded,
        sample=sample,
        calendars=(bond_calendar, equity_calendar),
    )


def calendar_record(calendar: MarketCalendar) -> CalendarRecord:
    """Return the manifest record of ``calendar``."""
    return CalendarRecord(
        name=calendar.name,
        description=calendar.description,
        coverage_start=calendar.coverage.start,
        coverage_end=calendar.coverage.end,
        rules=calendar.rules,
        special_closures=tuple(
            DatedNoteRecord(day=n.day, note=n.note) for n in calendar.special_closures
        ),
        open_exceptions=tuple(
            DatedNoteRecord(day=n.day, note=n.note) for n in calendar.open_exceptions
        ),
        closures=len(calendar.holidays),
        closures_sha256=calendar.closures_sha256(),
        closure_dates=tuple(sorted(calendar.holidays)),
    )


def absence_record(absences: AbsenceClassification) -> AbsenceRecord:
    """Return the manifest record of an absence classification."""
    if absences.exceeded():
        status: Literal["pass", "flagged", "fail"] = "fail"
    elif absences.flagged():
        status = "flagged"
    else:
        status = "pass"
    return AbsenceRecord(
        window_start=absences.window.start,
        window_end=absences.window.end,
        max_missing_per_series=absences.max_missing,
        status=status,
        series={
            name: SeriesAbsenceRecord(
                calendar=s.calendar,
                weekdays=s.weekdays,
                observed=s.observed,
                closures=len(s.closures),
                missing=len(s.missing),
                missing_dates=s.missing,
                observed_on_closure=s.observed_on_closure,
            )
            for name, s in absences.series.items()
        },
        patterns=absences.patterns(),
        closures=absences.total(AbsenceKind.CLOSURE),
        missing=absences.total(AbsenceKind.MISSING),
    )


def _source_terms(record: SourceRecord) -> SourceRecord:
    source = next(s for s in SOURCES if s.id.value == record.id)
    return record.model_copy(
        update={
            "raw_redistributable": source.raw_redistributable,
            "derived_publishable": source.derived_publishable,
            "terms_basis": source.terms_basis,
        }
    )


def _classification(result: BuildResult) -> tuple[dict[str, CalendarRecord], AbsenceRecord]:
    absences = result.sample.absences
    if absences is None:
        raise AlignmentError("the model sample carries no closure classification")
    calendars = {c.name: calendar_record(c) for c in result.calendars}
    return calendars, absence_record(absences)


def _parquet_metadata(spec: OutputSpec) -> dict[str, str]:
    sources = [s for s in SOURCES if s.id in spec.sources]
    metadata = {"marginbound.output": spec.name}
    for source in sources:
        prefix = f"marginbound.source.{source.id}"
        metadata[f"{prefix}.provider"] = source.provider
        metadata[f"{prefix}.url"] = source.url
        metadata[f"{prefix}.licence"] = source.licence
        metadata[f"{prefix}.notice"] = source.notice
        metadata[f"{prefix}.citation"] = source.citation
    return metadata


def _date_bounds(frame: pl.DataFrame) -> tuple[date | None, date | None]:
    if frame.height == 0:
        return None, None
    dates = frame.get_column("date")
    return as_date(dates.min()), as_date(dates.max())


def write_outputs(
    result: BuildResult,
    data_dir: Path,
    manifest: Manifest,
) -> Manifest:
    """Write every output file and return the manifest updated with their records."""
    frames = result.output_frames()
    updated = manifest
    for spec in OUTPUTS:
        frame = frames[spec.name]
        path = data_dir / spec.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path, metadata=_parquet_metadata(spec))
        first, last = _date_bounds(frame)
        updated = updated.with_output(
            spec.name,
            OutputRecord(
                path=spec.relative_path,
                sha256=sha256_file(path),
                bytes=path.stat().st_size,
                rows=frame.height,
                first_date=first,
                last_date=last,
                columns=tuple(frame.columns),
                sources=tuple(s.value for s in spec.sources),
                committed=spec.committed,
            ),
        )
    for data in result.sources.values():
        updated = updated.with_source(
            _source_terms(data.record).model_copy(
                update={
                    "rows": data.raw_rows,
                    "first_date": data.raw_first,
                    "last_date": data.raw_last,
                    "status": (
                        data.record.status
                        if data.record.status is SourceStatus.CHECKSUM_MISMATCH
                        else SourceStatus.VALIDATED
                    ),
                }
            )
        )
    calendars, absences = _classification(result)
    return updated.with_classification(calendars, absences)


def compare_manifest(result: BuildResult, manifest: Manifest) -> list[GateResult]:
    """Compare source terms, calendars and absence classification with the manifest."""
    results: list[GateResult] = []
    for source in SOURCES:
        name = f"terms:{source.id}"
        record = manifest.sources.get(source.id.value)
        if record is None:
            results.append(GateResult(name=name, status=GateStatus.FAIL, detail="no record"))
            continue
        expected = (source.raw_redistributable, source.derived_publishable, source.terms_basis)
        actual = (record.raw_redistributable, record.derived_publishable, record.terms_basis)
        if actual != expected:
            detail = (
                f"manifest raw_redistributable={actual[0]}, derived_publishable={actual[1]} "
                f"differ from the source definition {expected[0]}, {expected[1]} or its basis"
            )
            results.append(GateResult(name=name, status=GateStatus.FAIL, detail=detail))
            continue
        detail = f"raw_redistributable={expected[0]}, derived_publishable={expected[1]}"
        results.append(GateResult(name=name, status=GateStatus.PASS, detail=detail))
    calendars, absences = _classification(result)
    for cal_name, cal_record in calendars.items():
        name = f"calendar:{cal_name}"
        ok = manifest.calendars.get(cal_name) == cal_record
        detail = (
            f"{cal_record.closures} closures, sha256 {cal_record.closures_sha256[:12]}"
            if ok
            else "manifest record differs from the calendar definition"
        )
        status = GateStatus.PASS if ok else GateStatus.FAIL
        results.append(GateResult(name=name, status=status, detail=detail))
    ok = manifest.absences == absences
    detail = (
        f"{absences.closures} closures, {absences.missing} missing, status {absences.status}"
        if ok
        else "manifest classification differs from recomputation"
    )
    status = GateStatus.PASS if ok else GateStatus.FAIL
    results.append(GateResult(name="classification", status=status, detail=detail))
    return results


def compare_outputs(result: BuildResult, data_dir: Path, manifest: Manifest) -> list[GateResult]:
    """Compare recomputed outputs with the files on disk and their manifest records."""
    frames = result.output_frames()
    results: list[GateResult] = []
    for spec in OUTPUTS:
        name = f"output:{spec.name}"
        path = data_dir / spec.relative_path
        record = manifest.outputs.get(spec.name)
        if not path.is_file():
            results.append(GateResult(name=name, status=GateStatus.FAIL, detail="file not found"))
            continue
        on_disk = pl.read_parquet(path)
        problems: list[str] = []
        if not on_disk.equals(frames[spec.name]):
            problems.append("content differs from recomputation")
        actual = sha256_file(path)
        if record is None:
            problems.append("no manifest record")
        elif record.sha256 != actual:
            problems.append(f"sha256 {actual[:12]} != manifest {record.sha256[:12]}")
        status = GateStatus.FAIL if problems else GateStatus.PASS
        detail = "; ".join(problems) if problems else f"{on_disk.height} rows, sha256 {actual[:12]}"
        results.append(GateResult(name=name, status=status, detail=detail))
    return results
