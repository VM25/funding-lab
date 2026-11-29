"""Source terms, calendar and classification records of the manifest."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from marginbound.data.calendars import US_BOND_CALENDAR, US_EQUITY_CALENDAR
from marginbound.data.manifest import (
    AbsenceRecord,
    Manifest,
    SeriesAbsenceRecord,
    SourceRecord,
    SourceStatus,
    manifest_json,
    read_manifest,
    sha256_bytes,
    write_manifest,
)
from marginbound.data.pipeline import calendar_record
from marginbound.data.retrieve import StoredFile, StoreOutcome, source_record
from marginbound.data.sources import SOURCES, SourceId, get_source


def test_source_definitions_follow_the_data_use_rule() -> None:
    positions = {s.id: (s.raw_redistributable, s.derived_publishable) for s in SOURCES}
    assert positions == {
        SourceId.FED_GSW: (True, True),
        SourceId.FED_H15_BILLS: (True, True),
        SourceId.NYFED_SOFR: (True, True),
        SourceId.FRENCH_DAILY_FACTORS: (False, True),
    }
    for source in SOURCES:
        basis = source.terms_basis
        assert basis.endswith(".")
        assert basis.count(". ") == 0
        assert source.committed is source.raw_redistributable


def test_french_terms_basis_states_the_position() -> None:
    basis = get_source(SourceId.FRENCH_DAILY_FACTORS).terms_basis
    assert "copyright line and no terms of use" in basis
    assert "nothing affirmatively allows redistribution" in basis
    assert "raw values stay local" in basis
    assert "nothing restricts analysis or publication of results" in basis
    assert "published with citation" in basis


def test_retrieval_record_carries_terms(tmp_path: Path) -> None:
    source = get_source(SourceId.FRENCH_DAILY_FACTORS)
    path = tmp_path / "raw" / source.id / source.raw_filename
    stored = StoredFile(
        path=path,
        sha256=sha256_bytes(b"x"),
        bytes=1,
        retrieved_utc=datetime(2024, 1, 2, tzinfo=UTC),
        outcome=StoreOutcome.NEW,
    )
    record = source_record(source, stored, tmp_path)
    assert record.raw_redistributable is False
    assert record.derived_publishable is True
    assert record.terms_basis == source.terms_basis


def _bare_record() -> dict[str, object]:
    return {
        "id": "fed_gsw",
        "provider": "Synthetic provider",
        "url": "https://example.invalid/file.csv",
        "raw_file": "raw/fed_gsw/file.csv",
        "retrieved_utc": "2024-01-02T03:04:05Z",
        "sha256": sha256_bytes(b"abc"),
        "bytes": 3,
        "licence": "public-domain",
        "notice": "Synthetic notice.",
        "citation": "Synthetic citation.",
        "committed": True,
        "status": "validated",
    }


def test_manifest_without_new_fields_still_reads(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    payload = {"schema_version": 1, "sources": {"fed_gsw": _bare_record()}, "outputs": {}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = read_manifest(path)
    record = manifest.sources["fed_gsw"]
    assert record.raw_redistributable is None
    assert record.terms_basis is None
    assert manifest.calendars == {}
    assert manifest.absences is None


def _absences() -> AbsenceRecord:
    series = SeriesAbsenceRecord(
        calendar="us_bond_market",
        weekdays=10,
        observed=8,
        closures=1,
        missing=1,
        missing_dates=(date(2024, 1, 8),),
        observed_on_closure=(),
    )
    return AbsenceRecord(
        window_start=date(2024, 1, 1),
        window_end=date(2024, 1, 12),
        max_missing_per_series=5,
        status="flagged",
        series={"treasury_zero": series},
        patterns={"treasury_zero": 2},
        closures=1,
        missing=1,
    )


def test_classification_round_trip(tmp_path: Path) -> None:
    record = SourceRecord.model_validate(
        {
            **_bare_record(),
            "raw_redistributable": True,
            "derived_publishable": True,
            "terms_basis": "Public domain.",
        }
    )
    calendars = {c.name: calendar_record(c) for c in (US_EQUITY_CALENDAR, US_BOND_CALENDAR)}
    manifest = Manifest().with_source(record).with_classification(calendars, _absences())
    path = tmp_path / "manifest.json"
    write_manifest(path, manifest)
    loaded = read_manifest(path)
    assert loaded == manifest
    assert list(loaded.calendars) == ["us_bond_market", "us_equity_market"]
    payload = json.loads(manifest_json(loaded))
    bond = payload["calendars"]["us_bond_market"]
    assert bond["closures"] == len(bond["closure_dates"]) == len(US_BOND_CALENDAR.holidays)
    assert bond["closures_sha256"] == US_BOND_CALENDAR.closures_sha256()
    assert {n["day"] for n in bond["special_closures"]} == {"2018-12-05"}
    assert {n["day"] for n in bond["open_exceptions"]} == {
        "2021-04-02",
        "2023-04-07",
        "2026-04-03",
    }
    equity = payload["calendars"]["us_equity_market"]
    assert {n["day"] for n in equity["special_closures"]} == {"2018-12-05", "2025-01-09"}
    assert payload["absences"]["series"]["treasury_zero"]["missing_dates"] == ["2024-01-08"]
    assert payload["sources"]["fed_gsw"]["raw_redistributable"] is True
    assert loaded.sources["fed_gsw"].status is SourceStatus.VALIDATED


def test_classification_status_is_constrained() -> None:
    with pytest.raises(ValidationError):
        AbsenceRecord.model_validate({**_absences().model_dump(), "status": "unknown"})
