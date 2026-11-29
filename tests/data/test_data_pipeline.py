"""End-to-end pipeline on synthetic raw files: gates, halting, outputs and manifest."""

import io
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from marginbound.data.cli import app
from marginbound.data.manifest import Manifest, SourceStatus
from marginbound.data.pipeline import (
    OUTPUTS,
    BuildResult,
    PipelineHaltedError,
    compare_manifest,
    compare_outputs,
    run_build,
    write_outputs,
)
from marginbound.data.quality import GateStatus
from marginbound.data.retrieve import raw_path, source_record, store_raw
from marginbound.data.sources import SOURCES, DateWindow, SourceId, get_source

WINDOW = DateWindow(date(2024, 1, 2), date(2024, 1, 12))
NOW = datetime(2024, 2, 1, tzinfo=UTC)
# Bonds closed on 01-08; equity closed on 01-10; 01-01 is a joint holiday.
BOND_DAYS = [2, 3, 4, 5, 9, 10, 11, 12]
EQUITY_DAYS = [2, 3, 4, 5, 8, 9, 11, 12]


def _weekdays() -> list[date]:
    start = date(2024, 1, 1)
    days = [start + timedelta(days=i) for i in range(12)]
    return [d for d in days if d.weekday() < 5]


def gsw_text() -> str:
    lines = [
        '"Synthetic preamble."',
        "",
        "Date,BETA0,SVENY01,SVENY02,SVENY03,SVENY05,SVENY07,SVENY10,SVENPY05",
    ]
    for d in _weekdays():
        if d.day in BOND_DAYS:
            base = 4.0 + 0.01 * d.day
            values = [base + 0.1 * k for k in range(6)]
            fields = ",".join(f"{v:.4f}" for v in values)
            lines.append(f"{d.isoformat()},1.0,{fields},{base + 0.33:.4f}")
        else:
            lines.append(f"{d.isoformat()},NA,NA,NA,NA,NA,NA,NA,NA")
    return "\n".join(lines) + "\n"


def h15_text() -> str:
    lines = [
        '"Series Description","3m","6m","5y"',
        '"Unit:","Percent:_Per_Year","Percent:_Per_Year","Percent:_Per_Year"',
        '"Multiplier:","1","1","1"',
        '"Currency:","NA","NA","NA"',
        '"Unique Identifier: ","a","b","c"',
        '"Time Period","RIFLGFCM03_N.B","RIFLGFCM06_N.B","RIFLGFCY05_N.B"',
    ]
    for d in _weekdays():
        if d.day in BOND_DAYS:
            base = 4.0 + 0.01 * d.day
            lines.append(f"{d.isoformat()},{base - 0.2:.2f},{base - 0.1:.2f},{base + 0.31:.2f}")
        else:
            lines.append(f"{d.isoformat()},ND,ND,ND")
    return "\n".join(lines) + "\n"


def sofr_text() -> str:
    lines = ["Effective Date,Rate Type,Rate (%),Volume ($Billions)"]
    for d in reversed(_weekdays()):
        if d.day in BOND_DAYS:
            lines.append(f"{d.strftime('%m/%d/%Y')},SOFR,{5.3 + 0.01 * d.day:.2f},1800")
    return "\n".join(lines) + "\n"


def french_zip() -> bytes:
    lines = ["Synthetic header.", "", ",Mkt-RF,SMB,HML,RF"]
    lines += [f"202401{d:02d},{0.1 * d - 0.5:.2f},0.00,0.00,0.02" for d in EQUITY_DAYS]
    lines += ["", "Synthetic footer"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("factors.csv", "\n".join(lines) + "\n")
    return buffer.getvalue()


PAYLOADS = {
    SourceId.FED_GSW: lambda: gsw_text().encode(),
    SourceId.FED_H15_BILLS: lambda: h15_text().encode(),
    SourceId.NYFED_SOFR: lambda: sofr_text().encode(),
    SourceId.FRENCH_DAILY_FACTORS: french_zip,
}


def stage(data_dir: Path) -> Manifest:
    manifest = Manifest()
    for source in SOURCES:
        stored = store_raw(raw_path(data_dir, source), PAYLOADS[source.id](), NOW)
        manifest = manifest.with_source(source_record(source, stored, data_dir))
    return manifest


def build(data_dir: Path, manifest: Manifest) -> BuildResult:
    return run_build(
        data_dir,
        manifest,
        processed_window=WINDOW,
        model_window=WINDOW,
        min_calendar_dates=5,
    )


def test_build_passes_and_writes_outputs(tmp_path: Path) -> None:
    manifest = stage(tmp_path)
    result = run_build(
        tmp_path, manifest, processed_window=WINDOW, model_window=WINDOW, min_calendar_dates=5
    )
    statuses = {g.name: g.status for g in result.gates}
    assert all(s is not GateStatus.FAIL for s in statuses.values())
    assert statuses["coverage"] is GateStatus.PASS
    assert statuses["cross_source"] is GateStatus.PASS
    assert result.sample.calendar.height == 7
    updated = write_outputs(result, tmp_path, manifest)
    for spec in OUTPUTS:
        assert (tmp_path / spec.relative_path).is_file()
        assert updated.outputs[spec.name].sha256
    assert updated.sources["fed_gsw"].status is SourceStatus.VALIDATED
    assert updated.sources["fed_gsw"].rows == len(_weekdays())
    comparisons = compare_outputs(result, tmp_path, updated)
    assert all(c.status is GateStatus.PASS for c in comparisons)
    sofr = pl.read_parquet(tmp_path / "processed" / "sofr.parquet")
    metadata = pl.read_parquet_metadata(tmp_path / "processed" / "sofr.parquet")
    assert sofr.get_column("date").is_sorted()
    assert "New York Fed" in metadata["marginbound.source.nyfed_sofr.notice"]
    assert not updated.outputs["model_sample"].committed


def test_coverage_shortfall_halts_without_outputs(tmp_path: Path) -> None:
    manifest = stage(tmp_path)
    with pytest.raises(PipelineHaltedError) as caught:
        run_build(
            tmp_path, manifest, processed_window=WINDOW, model_window=WINDOW, min_calendar_dates=8
        )
    assert caught.value.results[-1].name == "coverage"
    assert not (tmp_path / "processed").exists()


def test_revised_raw_file_halts_at_integrity(tmp_path: Path) -> None:
    manifest = stage(tmp_path)
    raw_path(tmp_path, get_source(SourceId.FRENCH_DAILY_FACTORS)).write_bytes(b"revised")
    with pytest.raises(PipelineHaltedError) as caught:
        build(tmp_path, manifest)
    last = caught.value.results[-1]
    assert last.name == "integrity:french_daily_factors"
    assert last.status is GateStatus.FAIL


def test_unrecognised_token_halts_at_missing_gate(tmp_path: Path) -> None:
    manifest = stage(tmp_path)
    source = get_source(SourceId.FED_H15_BILLS)
    stored = store_raw(
        raw_path(tmp_path, source), h15_text().replace(",ND,", ",n.a.,", 1).encode(), NOW
    )
    manifest = manifest.with_source(source_record(source, stored, tmp_path))
    with pytest.raises(PipelineHaltedError) as caught:
        build(tmp_path, manifest)
    assert caught.value.results[-1].name == "missing:fed_h15_bills"


def test_out_of_range_rate_halts(tmp_path: Path) -> None:
    manifest = stage(tmp_path)
    source = get_source(SourceId.NYFED_SOFR)
    stored = store_raw(
        raw_path(tmp_path, source), sofr_text().replace(",5.42,", ",25.00,").encode(), NOW
    )
    manifest = manifest.with_source(source_record(source, stored, tmp_path))
    with pytest.raises(PipelineHaltedError) as caught:
        build(tmp_path, manifest)
    assert caught.value.results[-1].name == "ranges:nyfed_sofr"


def test_cli_rejects_unknown_source(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["fetch", "--data-dir", str(tmp_path), "--source", "fred"])
    assert result.exit_code != 0


def test_cli_build_without_manifest_fails(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["build", "--data-dir", str(tmp_path)])
    assert result.exit_code != 0


def test_build_records_terms_calendars_and_classification(tmp_path: Path) -> None:
    manifest = stage(tmp_path)
    result = build(tmp_path, manifest)
    absences = next(g for g in result.gates if g.name == "absences")
    assert absences.status is GateStatus.WARN
    assert "2024-01-08" in absences.detail
    assert "2024-01-10" in absences.detail
    updated = write_outputs(result, tmp_path, manifest)
    for source in SOURCES:
        record = updated.sources[source.id.value]
        assert record.raw_redistributable is source.raw_redistributable
        assert record.derived_publishable is source.derived_publishable
        assert record.terms_basis == source.terms_basis
    assert set(updated.calendars) == {"us_bond_market", "us_equity_market"}
    assert updated.calendars["us_bond_market"].open_exceptions
    classification = updated.absences
    assert classification is not None
    assert classification.status == "flagged"
    assert classification.series["treasury_zero"].missing_dates == (date(2024, 1, 8),)
    assert classification.series["equity"].missing_dates == (date(2024, 1, 10),)
    assert classification.missing == 3
    assert classification.closures == 0
    assert all(c.status is GateStatus.PASS for c in compare_manifest(result, updated))
    tampered = updated.with_source(
        updated.sources["french_daily_factors"].model_copy(update={"raw_redistributable": True})
    )
    failed = {c.name for c in compare_manifest(result, tampered) if c.status is GateStatus.FAIL}
    assert failed == {"terms:french_daily_factors"}
    assert compare_manifest(result, manifest)[-1].status is GateStatus.FAIL


def test_missing_dates_above_tolerance_halt(tmp_path: Path) -> None:
    manifest = stage(tmp_path)
    with pytest.raises(PipelineHaltedError) as caught:
        run_build(
            tmp_path,
            manifest,
            processed_window=WINDOW,
            model_window=WINDOW,
            min_calendar_dates=5,
            max_missing=0,
        )
    last = caught.value.results[-1]
    assert last.name == "absences"
    assert last.status is GateStatus.FAIL
    assert not (tmp_path / "processed").exists()


def test_dates_gate_reports_raw_rows_outside_window(tmp_path: Path) -> None:
    manifest = stage(tmp_path)
    narrow = DateWindow(date(2024, 1, 3), date(2024, 1, 11))
    result = run_build(
        tmp_path, manifest, processed_window=narrow, model_window=narrow, min_calendar_dates=5
    )
    gate = next(g for g in result.gates if g.name == "dates:fed_gsw")
    assert "3 of 10 raw rows outside the window (2 before, 1 after)" in gate.detail
