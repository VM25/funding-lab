"""Raw-file storage, checksum mismatch handling and download error classification."""

import io
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path

import pytest

from marginbound.data.manifest import SourceStatus, sha256_bytes
from marginbound.data.retrieve import (
    USER_AGENT,
    RetrievalError,
    RetrievalStatus,
    StoreOutcome,
    download,
    download_with_retry,
    fetch_source,
    raw_path,
    source_record,
    store_raw,
)
from marginbound.data.sources import SourceId, get_source

NOW = datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC)


def test_store_new_then_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "raw" / "x" / "file.csv"
    first = store_raw(path, b"a,b\n1,2\n", NOW)
    assert first.outcome is StoreOutcome.NEW
    assert path.read_bytes() == b"a,b\n1,2\n"
    second = store_raw(path, b"a,b\n1,2\n", NOW)
    assert second.outcome is StoreOutcome.UNCHANGED
    assert second.sha256 == sha256_bytes(b"a,b\n1,2\n")
    assert sorted(p.name for p in path.parent.iterdir()) == ["file.csv"]


def test_checksum_mismatch_keeps_both_files(tmp_path: Path) -> None:
    path = tmp_path / "file.csv"
    store_raw(path, b"original\n", NOW)
    stamp = datetime(2023, 6, 1, 12, 0, 0, tzinfo=UTC).timestamp()
    os.utime(path, (stamp, stamp))
    stored = store_raw(path, b"revised\n", NOW)
    assert stored.outcome is StoreOutcome.CHECKSUM_MISMATCH
    assert stored.previous_sha256 == sha256_bytes(b"original\n")
    assert stored.sha256 == sha256_bytes(b"revised\n")
    assert path.read_bytes() == b"revised\n"
    assert stored.previous_path == tmp_path / "file.20230601T120000Z.csv"
    assert stored.previous_path.read_bytes() == b"original\n"


def test_repeated_mismatch_never_overwrites_preserved_file(tmp_path: Path) -> None:
    path = tmp_path / "file.csv"
    stamp = datetime(2023, 6, 1, tzinfo=UTC).timestamp()
    contents = [b"v1\n", b"v2\n", b"v3\n"]
    for payload in contents:
        store_raw(path, payload, NOW)
        os.utime(path, (stamp, stamp))
    kept = sorted(p.read_bytes() for p in tmp_path.iterdir())
    assert kept == sorted(contents)


def test_naive_timestamp_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timezone"):
        store_raw(tmp_path / "f.csv", b"x", datetime(2024, 1, 1))


def test_fetch_records_mismatch_in_manifest_record(tmp_path: Path) -> None:
    source = get_source(SourceId.NYFED_SOFR)
    payloads = iter([b"first\n", b"second\n"])

    def fetcher(url: str, timeout_s: float) -> bytes:
        assert url == source.url
        return next(payloads)

    first = fetch_source(source, tmp_path, fetcher=fetcher, clock=lambda: NOW)
    record = source_record(source, first, tmp_path)
    assert record.status is SourceStatus.RETRIEVED
    assert record.raw_file == "raw/nyfed_sofr/sofr.csv"
    assert raw_path(tmp_path, source).read_bytes() == b"first\n"
    second = fetch_source(source, tmp_path, fetcher=fetcher, clock=lambda: NOW)
    record = source_record(source, second, tmp_path)
    assert record.status is SourceStatus.CHECKSUM_MISMATCH
    assert record.previous_sha256 == sha256_bytes(b"first\n")
    assert record.previous_raw_file is not None
    assert (tmp_path / record.previous_raw_file).read_bytes() == b"first\n"


def _failing(errors: list[RetrievalError], payload: bytes) -> Callable[[str, float], bytes]:
    queue = list(errors)

    def fetcher(url: str, timeout_s: float) -> bytes:
        if queue:
            raise queue.pop(0)
        return payload

    return fetcher


def test_retry_recovers_from_transient_failure() -> None:
    waits: list[float] = []
    error = RetrievalError("https://x", RetrievalStatus.EMPTY_RESPONSE, "empty")
    body = download_with_retry(
        "https://x", 1.0, fetcher=_failing([error], b"ok"), attempts=3, sleep=waits.append
    )
    assert body == b"ok"
    assert waits == [5.0]


def test_retry_gives_up_after_last_attempt() -> None:
    errors = [RetrievalError("https://x", RetrievalStatus.TIMEOUT, "t") for _ in range(3)]
    with pytest.raises(RetrievalError) as caught:
        download_with_retry(
            "https://x", 1.0, fetcher=_failing(errors, b"ok"), attempts=3, sleep=lambda _: None
        )
    assert caught.value.status is RetrievalStatus.TIMEOUT


def test_client_error_is_not_retried() -> None:
    error = RetrievalError("https://x", RetrievalStatus.HTTP_ERROR, "HTTP 404", http_code=404)
    waits: list[float] = []
    with pytest.raises(RetrievalError):
        download_with_retry(
            "https://x", 1.0, fetcher=_failing([error], b"ok"), attempts=3, sleep=waits.append
        )
    assert waits == []


def test_download_rejects_non_https() -> None:
    with pytest.raises(RetrievalError) as caught:
        download("http://example.invalid/file.csv")
    assert caught.value.status is RetrievalStatus.INVALID_URL


class _Response(io.BytesIO):
    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_download_sends_generic_client_identifier(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str | None] = {}

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _Response:
        seen["client"] = request.get_header("User-agent")
        seen["timeout"] = str(timeout)
        return _Response(b"body")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert download("https://example.invalid/f.csv", timeout_s=7.0) == b"body"
    assert seen == {"client": USER_AGENT, "timeout": "7.0"}


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (
            urllib.error.HTTPError("https://example.invalid", 503, "unavailable", Message(), None),
            RetrievalStatus.HTTP_ERROR,
        ),
        (urllib.error.URLError("name resolution failed"), RetrievalStatus.NETWORK_ERROR),
        (urllib.error.URLError(TimeoutError("timed out")), RetrievalStatus.TIMEOUT),
        (TimeoutError("timed out"), RetrievalStatus.TIMEOUT),
    ],
)
def test_download_classifies_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception, status: RetrievalStatus
) -> None:
    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _Response:
        raise error

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RetrievalError) as caught:
        download("https://example.invalid/f.csv")
    assert caught.value.status is status


def test_download_rejects_empty_body(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _Response:
        return _Response(b"")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RetrievalError) as caught:
        download("https://example.invalid/f.csv")
    assert caught.value.status is RetrievalStatus.EMPTY_RESPONSE
