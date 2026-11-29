"""Data manifest: provenance, checksums and licence terms of raw and processed files."""

import hashlib
import json
import os
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SHA256_PATTERN = r"^[0-9a-f]{64}$"
_CHUNK_BYTES = 1 << 20


class ManifestError(Exception):
    """Raised when a manifest file cannot be read or validated."""


class SourceStatus(StrEnum):
    """Lifecycle status of a raw source file."""

    RETRIEVED = "retrieved"
    CHECKSUM_MISMATCH = "checksum_mismatch"
    VALIDATED = "validated"
    FAILED = "failed"


class SourceRecord(BaseModel):
    """Provenance of one raw source file.

    ``rows``, ``first_date`` and ``last_date`` describe the parsed data rows of the
    complete raw file and are filled in when the file has been parsed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    provider: str
    url: str
    raw_file: str
    retrieved_utc: datetime
    sha256: str = Field(pattern=SHA256_PATTERN)
    bytes: int = Field(ge=0)
    rows: int | None = Field(default=None, ge=0)
    first_date: date | None = None
    last_date: date | None = None
    licence: str
    notice: str
    citation: str
    committed: bool
    status: SourceStatus
    previous_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    previous_raw_file: str | None = None
    raw_redistributable: bool | None = None
    """Whether the provider's terms allow the raw file to be redistributed."""
    derived_publishable: bool | None = None
    """Whether parameters and results derived from the data may be published."""
    terms_basis: str | None = None
    """One-sentence statement of the provider terms on which the two flags rest."""


class OutputRecord(BaseModel):
    """Provenance of one processed output file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    sha256: str = Field(pattern=SHA256_PATTERN)
    bytes: int = Field(ge=0)
    rows: int = Field(ge=0)
    first_date: date | None
    last_date: date | None
    columns: tuple[str, ...]
    sources: tuple[str, ...]
    committed: bool


class DatedNoteRecord(BaseModel):
    """A calendar date with its source note."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day: date
    note: str


class CalendarRecord(BaseModel):
    """A market holiday calendar used to classify absent dates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    coverage_start: date
    coverage_end: date
    rules: tuple[str, ...]
    special_closures: tuple[DatedNoteRecord, ...]
    open_exceptions: tuple[DatedNoteRecord, ...]
    closures: int = Field(ge=0)
    closures_sha256: str = Field(pattern=SHA256_PATTERN)
    closure_dates: tuple[date, ...]


class SeriesAbsenceRecord(BaseModel):
    """Classification of the weekdays on which one series has no value.

    A *closure* is an absent weekday on the series' market calendar; a *missing* date is
    an absent weekday on which that market was open.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    calendar: str
    weekdays: int = Field(ge=0)
    observed: int = Field(ge=0)
    closures: int = Field(ge=0)
    missing: int = Field(ge=0)
    missing_dates: tuple[date, ...]
    observed_on_closure: tuple[date, ...]


class AbsenceRecord(BaseModel):
    """Closure and missing-date classification over the model window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_start: date
    window_end: date
    max_missing_per_series: int = Field(ge=0)
    status: Literal["pass", "flagged", "fail"]
    series: dict[str, SeriesAbsenceRecord]
    patterns: dict[str, int]
    """Number of absent weekdays by the set of series absent on that date."""
    closures: int = Field(ge=0)
    """Series-date pairs classified as closures, summed over series."""
    missing: int = Field(ge=0)
    """Series-date pairs classified as missing, summed over series."""


class Manifest(BaseModel):
    """All source and output records."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    sources: dict[str, SourceRecord] = Field(default_factory=dict)
    outputs: dict[str, OutputRecord] = Field(default_factory=dict)
    calendars: dict[str, CalendarRecord] = Field(default_factory=dict)
    absences: AbsenceRecord | None = None

    def with_source(self, record: SourceRecord) -> "Manifest":
        """Return a copy with ``record`` inserted or replaced."""
        sources = dict(self.sources)
        sources[record.id] = record
        return self.model_copy(update={"sources": dict(sorted(sources.items()))})

    def with_output(self, name: str, record: OutputRecord) -> "Manifest":
        """Return a copy with output ``name`` inserted or replaced."""
        outputs = dict(self.outputs)
        outputs[name] = record
        return self.model_copy(update={"outputs": dict(sorted(outputs.items()))})

    def with_classification(
        self, calendars: dict[str, CalendarRecord], absences: AbsenceRecord
    ) -> "Manifest":
        """Return a copy with the calendars and absence classification replaced."""
        return self.model_copy(
            update={"calendars": dict(sorted(calendars.items())), "absences": absences}
        )


def sha256_bytes(payload: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of ``payload``."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of the file at ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> Manifest:
    """Read and validate the manifest at ``path``.

    Raises:
        ManifestError: If the file is missing, is not JSON or fails validation.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ManifestError(f"manifest not found: {path}") from exc
    try:
        return Manifest.model_validate_json(text)
    except ValidationError as exc:
        raise ManifestError(f"invalid manifest {path}: {exc}") from exc


def read_manifest_or_empty(path: Path) -> Manifest:
    """Read the manifest at ``path``, or return an empty manifest if it does not exist."""
    if not path.exists():
        return Manifest()
    return read_manifest(path)


def manifest_json(manifest: Manifest) -> str:
    """Serialise ``manifest`` as deterministic, indented JSON with a trailing newline."""
    payload = manifest.model_dump(mode="json")
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_manifest(path: Path, manifest: Manifest) -> None:
    """Write ``manifest`` to ``path`` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(manifest_json(manifest), encoding="utf-8")
    os.replace(tmp, path)
