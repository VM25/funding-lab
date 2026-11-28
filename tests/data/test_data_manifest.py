"""Manifest models and JSON round-trip."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from marginbound.data.manifest import (
    Manifest,
    ManifestError,
    OutputRecord,
    SourceRecord,
    SourceStatus,
    manifest_json,
    read_manifest,
    read_manifest_or_empty,
    sha256_bytes,
    sha256_file,
    write_manifest,
)


def source_record(source_id: str = "fed_gsw") -> SourceRecord:
    return SourceRecord(
        id=source_id,
        provider="Synthetic provider",
        url="https://example.invalid/file.csv",
        raw_file=f"raw/{source_id}/file.csv",
        retrieved_utc=datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC),
        sha256=sha256_bytes(b"abc"),
        bytes=3,
        rows=10,
        first_date=date(2024, 1, 1),
        last_date=date(2024, 1, 12),
        licence="public-domain",
        notice="Synthetic notice.",
        citation="Synthetic citation.",
        committed=True,
        status=SourceStatus.VALIDATED,
    )


def output_record() -> OutputRecord:
    return OutputRecord(
        path="processed/x.parquet",
        sha256=sha256_bytes(b"x"),
        bytes=1,
        rows=2,
        first_date=date(2024, 1, 1),
        last_date=date(2024, 1, 2),
        columns=("date", "x"),
        sources=("fed_gsw",),
        committed=True,
    )


def test_round_trip(tmp_path: Path) -> None:
    manifest = (
        Manifest()
        .with_source(source_record("nyfed_sofr"))
        .with_source(source_record("fed_gsw"))
        .with_output("x", output_record())
    )
    path = tmp_path / "manifest.json"
    write_manifest(path, manifest)
    loaded = read_manifest(path)
    assert loaded == manifest
    assert list(loaded.sources) == ["fed_gsw", "nyfed_sofr"]
    assert manifest_json(loaded) == path.read_text(encoding="utf-8")


def test_serialised_fields() -> None:
    payload = json.loads(manifest_json(Manifest().with_source(source_record())))
    entry = payload["sources"]["fed_gsw"]
    for field in (
        "id",
        "provider",
        "url",
        "retrieved_utc",
        "sha256",
        "bytes",
        "rows",
        "first_date",
        "last_date",
        "licence",
        "notice",
        "citation",
        "committed",
        "status",
    ):
        assert field in entry
    assert entry["retrieved_utc"] == "2024-01-02T03:04:05Z"
    assert entry["status"] == "validated"


def test_invalid_checksum_is_rejected() -> None:
    with pytest.raises(ValidationError):
        source_record().model_copy(update={}).model_validate(
            {**source_record().model_dump(), "sha256": "not-a-digest"}
        )


def test_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(ManifestError):
        read_manifest(tmp_path / "absent.json")
    assert read_manifest_or_empty(tmp_path / "absent.json") == Manifest()


def test_corrupt_manifest(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text('{"schema_version": 2}', encoding="utf-8")
    with pytest.raises(ManifestError):
        read_manifest(path)


def test_file_checksum_matches_bytes_checksum(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"\x00\x01payload")
    assert sha256_file(path) == sha256_bytes(b"\x00\x01payload")
