"""Download of raw source files with checksum tracking."""

import os
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Final

from marginbound.data.manifest import SourceRecord, SourceStatus, sha256_bytes, sha256_file
from marginbound.data.sources import Source

USER_AGENT: Final = "marginbound-data-client/0.1"
DEFAULT_TIMEOUT_S: Final = 120.0
MAX_DOWNLOAD_BYTES: Final = 64 * 1024 * 1024
DEFAULT_ATTEMPTS: Final = 3
DEFAULT_BACKOFF_S: Final = 5.0
_READ_CHUNK_BYTES: Final = 1 << 16

Fetcher = Callable[[str, float], bytes]
"""Callable taking ``(url, timeout_s)`` and returning the response body."""


class RetrievalStatus(StrEnum):
    """Classification of a failed download."""

    INVALID_URL = "invalid_url"
    HTTP_ERROR = "http_error"
    NETWORK_ERROR = "network_error"
    TIMEOUT = "timeout"
    EMPTY_RESPONSE = "empty_response"
    TOO_LARGE = "too_large"


class RetrievalError(Exception):
    """Raised when a source file cannot be downloaded."""

    def __init__(
        self, url: str, status: RetrievalStatus, detail: str, http_code: int | None = None
    ) -> None:
        super().__init__(f"{status.value}: {detail} ({url})")
        self.url = url
        self.status = status
        self.detail = detail
        self.http_code = http_code


TRANSIENT_STATUSES: Final = frozenset(
    {RetrievalStatus.NETWORK_ERROR, RetrievalStatus.TIMEOUT, RetrievalStatus.EMPTY_RESPONSE}
)


class StoreOutcome(StrEnum):
    """Result of storing a downloaded payload."""

    NEW = "new"
    UNCHANGED = "unchanged"
    CHECKSUM_MISMATCH = "checksum_mismatch"


@dataclass(frozen=True, slots=True)
class StoredFile:
    """Location and checksum of a stored raw file.

    When ``outcome`` is ``CHECKSUM_MISMATCH`` the file previously stored under the
    canonical name has been preserved at ``previous_path`` and the new payload
    occupies ``path``.
    """

    path: Path
    sha256: str
    bytes: int
    retrieved_utc: datetime
    outcome: StoreOutcome
    previous_sha256: str | None = None
    previous_path: Path | None = None


def download(url: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> bytes:
    """Download ``url`` over HTTPS and return the response body.

    Raises:
        RetrievalError: On a non-HTTPS URL, an HTTP error status, a network error,
            a timeout, an empty body or a body larger than ``MAX_DOWNLOAD_BYTES``.
    """
    if not url.startswith("https://"):
        raise RetrievalError(url, RetrievalStatus.INVALID_URL, "only https URLs are retrieved")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    chunks: list[bytes] = []
    total = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            while chunk := response.read(_READ_CHUNK_BYTES):
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise RetrievalError(
                        url, RetrievalStatus.TOO_LARGE, f"body exceeds {MAX_DOWNLOAD_BYTES} bytes"
                    )
                chunks.append(chunk)
    except urllib.error.HTTPError as exc:
        raise RetrievalError(
            url, RetrievalStatus.HTTP_ERROR, f"HTTP {exc.code}", http_code=exc.code
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError | socket.timeout):
            raise RetrievalError(url, RetrievalStatus.TIMEOUT, str(exc.reason)) from exc
        raise RetrievalError(url, RetrievalStatus.NETWORK_ERROR, str(exc.reason)) from exc
    except TimeoutError as exc:
        raise RetrievalError(url, RetrievalStatus.TIMEOUT, f"no response in {timeout_s} s") from exc
    except OSError as exc:
        raise RetrievalError(url, RetrievalStatus.NETWORK_ERROR, str(exc)) from exc
    if total == 0:
        raise RetrievalError(url, RetrievalStatus.EMPTY_RESPONSE, "response body is empty")
    return b"".join(chunks)


def _timestamp_tag(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def _preserved_path(path: Path, moment: datetime) -> Path:
    """Return an unused path ``<stem>.<UTC timestamp>[.<n>]<suffix>`` beside ``path``."""
    base = f"{path.stem}.{_timestamp_tag(moment)}"
    candidate = path.with_name(base + path.suffix)
    counter = 1
    while candidate.exists():
        candidate = path.with_name(f"{base}.{counter}{path.suffix}")
        counter += 1
    return candidate


def _write_atomic(path: Path, payload: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def store_raw(path: Path, payload: bytes, retrieved_utc: datetime) -> StoredFile:
    """Store ``payload`` at ``path`` without discarding a differing earlier file.

    If ``path`` already holds identical content it is left untouched. If it holds
    different content, the earlier file is renamed with a timestamp derived from its
    modification time (UTC) and kept, and the new payload is written to ``path``.
    """
    if retrieved_utc.tzinfo is None:
        raise ValueError("retrieved_utc must be timezone-aware")
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(payload)
    if not path.exists():
        _write_atomic(path, payload)
        return StoredFile(path, digest, len(payload), retrieved_utc, StoreOutcome.NEW)
    existing = sha256_file(path)
    if existing == digest:
        return StoredFile(path, digest, len(payload), retrieved_utc, StoreOutcome.UNCHANGED)
    modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    preserved = _preserved_path(path, modified)
    os.replace(path, preserved)
    _write_atomic(path, payload)
    return StoredFile(
        path,
        digest,
        len(payload),
        retrieved_utc,
        StoreOutcome.CHECKSUM_MISMATCH,
        previous_sha256=existing,
        previous_path=preserved,
    )


def raw_path(data_dir: Path, source: Source) -> Path:
    """Return the canonical raw-file path of ``source`` under ``data_dir``."""
    return data_dir / "raw" / source.id.value / source.raw_filename


def _is_transient(error: RetrievalError) -> bool:
    if error.status in TRANSIENT_STATUSES:
        return True
    return (
        error.status is RetrievalStatus.HTTP_ERROR
        and error.http_code is not None
        and (error.http_code >= 500 or error.http_code == 429)
    )


def download_with_retry(
    url: str,
    timeout_s: float,
    *,
    fetcher: Fetcher = download,
    attempts: int = DEFAULT_ATTEMPTS,
    backoff_s: float = DEFAULT_BACKOFF_S,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """Call ``fetcher`` up to ``attempts`` times, retrying transient failures only.

    Transient failures are timeouts, network errors, empty bodies and HTTP 429 or 5xx.
    The wait before retry ``k`` (1-based) is ``backoff_s * k`` seconds.

    Raises:
        RetrievalError: The last error if every attempt fails, or the first
            non-transient error.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    for attempt in range(1, attempts + 1):
        try:
            return fetcher(url, timeout_s)
        except RetrievalError as exc:
            if attempt == attempts or not _is_transient(exc):
                raise
            sleep(backoff_s * attempt)
    raise AssertionError("retry loop exited without a result")


def fetch_source(
    source: Source,
    data_dir: Path,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    fetcher: Fetcher = download,
    attempts: int = DEFAULT_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> StoredFile:
    """Download ``source`` into ``data_dir/raw/<source id>/``.

    Raises:
        RetrievalError: If the download fails.
    """
    payload = download_with_retry(
        source.url, timeout_s, fetcher=fetcher, attempts=attempts, sleep=sleep
    )
    return store_raw(raw_path(data_dir, source), payload, clock())


def source_record(source: Source, stored: StoredFile, data_dir: Path) -> SourceRecord:
    """Build the manifest record of a freshly stored raw file.

    Row counts and date ranges are left empty until the file has been parsed.
    """
    mismatch = stored.outcome is StoreOutcome.CHECKSUM_MISMATCH
    previous_file = (
        stored.previous_path.relative_to(data_dir).as_posix()
        if mismatch and stored.previous_path is not None
        else None
    )
    return SourceRecord(
        id=source.id.value,
        provider=source.provider,
        url=source.url,
        raw_file=stored.path.relative_to(data_dir).as_posix(),
        retrieved_utc=stored.retrieved_utc,
        sha256=stored.sha256,
        bytes=stored.bytes,
        licence=source.licence,
        notice=source.notice,
        citation=source.citation,
        committed=source.committed,
        raw_redistributable=source.raw_redistributable,
        derived_publishable=source.derived_publishable,
        terms_basis=source.terms_basis,
        status=SourceStatus.CHECKSUM_MISMATCH if mismatch else SourceStatus.RETRIEVED,
        previous_sha256=stored.previous_sha256 if mismatch else None,
        previous_raw_file=previous_file,
    )
