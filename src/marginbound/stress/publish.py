"""Published per-path records of the study, compact enough to commit.

The working store holds every cell's per-path summaries, plans, samples, escalation
decisions and states as small files under ``data/local/study/cells`` (one directory per
cell). ``pack_records`` writes everything the results are built from into a few
compressed, deterministic files under ``data/study/path_records``:

* ``summaries-<group>.bin.xz``: the summary rows of every stored chunk (``.npy``) of the
  cells charged to one design group (each cell to the first group of the plan holding
  it), concatenated in the order of the index and stored column by column, each column
  the raw little-endian bytes of its declared type, compressed with xz (LZMA2);
* ``cells.json.xz``: the index, one entry per stored file of a cell in path order: for a
  chunk, the part, row offset, row count and the SHA-256 digest of its ``.npy`` bytes;
  for a state, its exact text; as canonical JSON compressed with xz;
* ``manifest.json``: a canonical envelope with the SHA-256 digest, byte size, digest of the
  uncompressed content and row or entry count of each file, and the summary columns.

Beside the run manifest, ``publish_run_sessions`` writes under ``data/study/run_sessions``
the computing guard's record and every session record of the study run exactly as stored,
with a summary of the whole run over all sessions: each session's start, finish, wall time
and path runs, the span from the first start to the last finish, and the reverse-stress
searches' evaluations and elapsed time from their timing records.

``restore_records`` rebuilds the working layout of a separate study root from the
published files alone, checking every digest, so that every result can be built again
from what is published. Writing twice from the same store gives identical files.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

import numpy as np

from marginbound.reporting.manifest import Envelope, ManifestError
from marginbound.stress.cells import Cell
from marginbound.stress.storage import (
    StudyStore,
    atomic_write_bytes,
    atomic_write_text,
    npy_bytes,
)
from marginbound.stress.study import StudyPlan
from marginbound.stress.summary import (
    SUMMARY_DTYPE,
    SUMMARY_SCHEMA_VERSION,
    SummaryArray,
    SummaryError,
    check_summary,
)

RECORDS_KIND: Final = "path_records"
"""Folder of the published per-path records and kind of their manifest."""
RECORDS_SCHEMA_VERSION: Final = 1
MANIFEST_NAME: Final = "manifest"
INDEX_FILE: Final = "cells.json.xz"
SUMMARY_PREFIX: Final = "summaries-"
SUMMARY_SUFFIX: Final = ".bin.xz"
XZ_PRESET: Final = 6
MAX_FILE_BYTES: Final = 45_000_000
"""Largest published file."""
RUN_SESSIONS_KIND: Final = "run_sessions"
"""Folder of the published guard and session records of the study run."""
RUN_RECORD_KINDS: Final = ("guard", "study_run")
"""Unpublished record kinds of the study run published beside the run manifest."""
TIMING_KIND: Final = "reverse_timing"
INPUT_RECORDS: Final = (
    "study_plan",
    "run_manifest",
    "reverse",
    "catalogue_replicate",
    "reproduction_sample",
    RUN_SESSIONS_KIND,
)
"""Published records the results read beside the per-path records."""
_CHUNK_SUFFIX: Final = ".npy"
_STATE_SUFFIX: Final = ".json"


class PublishError(RuntimeError):
    """Raised when the records cannot be packed, read or restored."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compress(data: bytes) -> bytes:
    return lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=XZ_PRESET)


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def encode_columns(rows: SummaryArray) -> bytes:
    """Summary rows column by column: each column's raw bytes in its declared type."""
    array = check_summary(rows)
    names = SUMMARY_DTYPE.names or ()
    return b"".join(np.ascontiguousarray(array[name]).tobytes() for name in names)


def decode_columns(data: bytes, count: int) -> SummaryArray:
    """Summary rows of ``count`` paths from their column-by-column bytes.

    Raises:
        PublishError: If the bytes are not ``count`` rows of the summary columns.
    """
    if count * SUMMARY_DTYPE.itemsize != len(data):
        raise PublishError("the column bytes do not hold the declared rows")
    rows = np.empty(count, dtype=SUMMARY_DTYPE)
    position = 0
    for name in SUMMARY_DTYPE.names or ():
        column = SUMMARY_DTYPE[name]
        size = count * column.itemsize
        rows[name] = np.frombuffer(data, dtype=column, count=count, offset=position)
        position += size
    try:
        return check_summary(rows)
    except SummaryError as exc:
        raise PublishError(str(exc)) from None


def summary_columns() -> list[list[str]]:
    """Name and type of every summary column, in order."""
    return [[name, SUMMARY_DTYPE[name].str] for name in SUMMARY_DTYPE.names or ()]


def cell_groups(plan: StudyPlan) -> dict[str, str]:
    """Design group charged with each cell: the first group of the plan holding it, by
    short hash."""
    charged: dict[str, str] = {}
    for group in plan.groups:
        for cell in group.design.cells:
            charged.setdefault(cell.short_hash, group.letter.lower())
    return charged


@dataclass(frozen=True, slots=True)
class PackedFile:
    """One published file.

    Attributes:
        name: File name.
        sha256: Digest of its bytes.
        size: Bytes.
        content_sha256: Digest of the uncompressed content.
        rows: Summary rows of a summaries file; None for the index.
        entries: Index entries of the index; None for a summaries file.
    """

    name: str
    sha256: str
    size: int
    content_sha256: str
    rows: int | None
    entries: int | None

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "name": self.name,
            "sha256": self.sha256,
            "bytes": self.size,
            "content_sha256": self.content_sha256,
            "rows": self.rows,
            "entries": self.entries,
        }


@dataclass(frozen=True, slots=True)
class PackSummary:
    """What a pack wrote.

    Attributes:
        files: Every published file with its digest and counts.
        cells: Cells packed.
        chunks: Chunk files packed.
        states: State files packed.
        rows: Summary rows packed.
        total_bytes: Bytes of every published file, the manifest included.
    """

    files: tuple[PackedFile, ...]
    cells: int
    chunks: int
    states: int
    rows: int
    total_bytes: int


def _cell_files(store: StudyStore, cell: Cell) -> list[Path]:
    directory = store.cell_directory(cell)
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix in (_CHUNK_SUFFIX, _STATE_SUFFIX)
    )


def pack_records(
    plan: StudyPlan,
    store: StudyStore,
    *,
    run_id: str = "",
    log: Callable[[str], None] = lambda line: None,
) -> PackSummary:
    """Write the published per-path records of every cell of the plan stored in ``store``
    under ``<store.public>/path_records``.

    Raises:
        PublishError: If a stored chunk cannot be read or a file exceeds the size limit.
    """
    groups = cell_groups(plan)
    parts: dict[str, list[SummaryArray]] = {}
    offsets: dict[str, int] = {}
    index: list[dict[str, object]] = []
    chunks = states = 0
    cells = 0
    for cell in sorted(plan.cells(), key=lambda c: c.short_hash):
        files = _cell_files(store, cell)
        if not files:
            continue
        cells += 1
        part = f"{SUMMARY_PREFIX}{groups.get(cell.short_hash, 'other')}"
        for path in files:
            relative = f"{cell.short_hash}/{path.name}"
            data = path.read_bytes()
            if path.suffix == _STATE_SUFFIX:
                index.append({"path": relative, "text": data.decode("utf-8")})
                states += 1
                continue
            try:
                rows = check_summary(np.load(path, allow_pickle=False))
            except (OSError, ValueError, SummaryError) as exc:
                raise PublishError(f"{relative}: {exc}") from None
            if npy_bytes(rows) != data:
                raise PublishError(f"{relative} is not in the canonical form of its rows")
            start = offsets.get(part, 0)
            parts.setdefault(part, []).append(rows)
            offsets[part] = start + int(rows.shape[0])
            index.append(
                {
                    "path": relative,
                    "part": part,
                    "offset": start,
                    "count": int(rows.shape[0]),
                    "sha256": _sha256(data),
                }
            )
            chunks += 1
        if cells % 5000 == 0:
            log(f"pack: {cells} cells read")
    directory = store.public / RECORDS_KIND
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob(f"{SUMMARY_PREFIX}*{SUMMARY_SUFFIX}"):
        if stale.name.removesuffix(SUMMARY_SUFFIX) not in parts:
            stale.unlink()
    written: list[PackedFile] = []
    total_rows = 0
    for part in sorted(parts):
        rows = np.concatenate(parts[part])
        content = encode_columns(rows)
        written.append(_write(directory, f"{part}{SUMMARY_SUFFIX}", content, rows=len(rows)))
        total_rows += int(rows.shape[0])
        log(f"pack: {part} {rows.shape[0]} rows")
    content = _canonical({"files": index})
    written.append(_write(directory, INDEX_FILE, content, entries=len(index)))
    manifest = Envelope(
        RECORDS_KIND,
        RECORDS_SCHEMA_VERSION,
        run_id,
        {
            "content": "per-path summary rows, plans, samples, escalation decisions and "
            "states of every cell of the study",
            "layout": "summaries column by column in the declared types; index as canonical "
            "JSON; both compressed with xz (LZMA2)",
            "summary_schema_version": SUMMARY_SCHEMA_VERSION,
            "summary_columns": summary_columns(),
            "cells": cells,
            "chunks": chunks,
            "states": states,
            "rows": total_rows,
            "files": [f.as_record() for f in written],
        },
    )
    path = directory / f"{MANIFEST_NAME}.json"
    atomic_write_text(path, manifest.text())
    publish_run_sessions(store, run_id=run_id)
    total = sum(f.size for f in written) + path.stat().st_size
    return PackSummary(tuple(written), cells, chunks, states, total_rows, total)


def _seconds(start: object, finish: object) -> float | None:
    try:
        first = datetime.fromisoformat(str(start))
        last = datetime.fromisoformat(str(finish))
    except ValueError:
        return None
    return (last - first).total_seconds()


def _payload_of(path: Path) -> Mapping[str, object]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PublishError(f"cannot read {path.name}: {exc}") from None
    payload = record.get("payload") if isinstance(record, dict) else None
    if not isinstance(payload, dict):
        raise PublishError(f"{path.name} holds no payload")
    return payload


def publish_run_sessions(store: StudyStore, *, run_id: str = "") -> int:
    """Publish the guard and session records of the study run, as stored, with a summary of
    the whole run over all sessions, under ``<store.public>/run_sessions``; returns the
    records published (the summary included), 0 when no session record is stored.

    Raises:
        PublishError: If a stored record cannot be read.
    """
    local = store.local / "records"
    paths = [p for kind in RUN_RECORD_KINDS for p in sorted((local / kind).glob("*.json"))]
    sessions = sorted((local / "study_run").glob("*.json"))
    if not sessions:
        return 0
    directory = store.public / RUN_SESSIONS_KIND
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    for path in paths:
        shutil.copyfile(path, directory / path.name)
    rows = []
    for path in sessions:
        payload = _payload_of(path)
        diagnostics = payload.get("diagnostics")
        session = diagnostics.get("session") if isinstance(diagnostics, dict) else None
        own = session if isinstance(session, dict) else {}
        rows.append(
            {
                "record": path.name,
                "started_at": payload.get("started_at"),
                "finished_at": payload.get("finished_at"),
                "state": payload.get("state"),
                "elapsed_seconds": _seconds(payload.get("started_at"), payload.get("finished_at")),
                "runner_wall_seconds": own.get("wall_seconds"),
                "runner_path_runs": own.get("path_runs"),
                "runner_machine_seconds": own.get("machine_seconds"),
                "workers": own.get("workers"),
            }
        )
    timing = [_payload_of(p) for p in sorted((local / TIMING_KIND).glob("*.json"))]
    searches = {
        "searches": len(timing),
        "evaluations": sum(int(str(t.get("evaluations", 0))) for t in timing),
        "engine_runs": sum(int(str(t.get("engine_runs", 0))) for t in timing),
        "elapsed_seconds": sum(float(str(t.get("elapsed_seconds", 0.0))) for t in timing),
    }
    starts = [str(r["started_at"]) for r in rows if r["started_at"]]
    finishes = [str(r["finished_at"]) for r in rows if r["finished_at"]]
    summary = Envelope(
        RUN_SESSIONS_KIND,
        1,
        run_id,
        {
            "sessions": rows,
            "records": [p.name for p in paths],
            "first_started_at": min(starts) if starts else None,
            "last_finished_at": max(finishes) if finishes else None,
            "span_seconds": _seconds(min(starts), max(finishes)) if starts and finishes else None,
            "runner_path_runs": sum(int(str(r["runner_path_runs"] or 0)) for r in rows),
            "searches": searches,
            "note": (
                "the guard and session records are published as stored; the run manifest "
                "holds the diagnostics of the last session only; each search's elapsed time "
                "is that of its own evaluations, so their sum is machine time over workers, "
                "not wall time"
            ),
        },
    )
    atomic_write_text(directory / "summary.json", summary.text())
    return len(paths) + 1


def _write(
    directory: Path,
    name: str,
    content: bytes,
    *,
    rows: int | None = None,
    entries: int | None = None,
) -> PackedFile:
    data = _compress(content)
    if len(data) > MAX_FILE_BYTES:
        raise PublishError(f"{name} would hold {len(data)} bytes, above {MAX_FILE_BYTES}")
    atomic_write_bytes(directory / name, data)
    return PackedFile(name, _sha256(data), len(data), _sha256(content), rows, entries)


# Reading ----------------------------------------------------------------------------------


def read_manifest(published: Path) -> Mapping[str, object]:
    """The manifest of the published per-path records.

    Raises:
        PublishError: If it is missing or cannot be read.
    """
    path = published / RECORDS_KIND / f"{MANIFEST_NAME}.json"
    try:
        envelope = Envelope.from_text(
            path.read_text(encoding="utf-8"),
            kind=RECORDS_KIND,
            schema_version=RECORDS_SCHEMA_VERSION,
        )
    except OSError as exc:
        raise PublishError(f"cannot read the records manifest: {exc.strerror}") from None
    except ManifestError as exc:
        raise PublishError(f"the records manifest: {exc}") from None
    return envelope.payload


def _verified(published: Path, entry: Mapping[str, object]) -> bytes:
    name = str(entry.get("name"))
    path = published / RECORDS_KIND / name
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise PublishError(f"cannot read {name}: {exc.strerror}") from None
    if _sha256(data) != entry.get("sha256"):
        raise PublishError(f"{name} differs from its manifest digest")
    try:
        content = lzma.decompress(data, format=lzma.FORMAT_XZ)
    except lzma.LZMAError as exc:
        raise PublishError(f"{name}: {exc}") from None
    if _sha256(content) != entry.get("content_sha256"):
        raise PublishError(f"the content of {name} differs from its manifest digest")
    return content


@dataclass(frozen=True, slots=True)
class RestoreSummary:
    """What a restore wrote.

    Attributes:
        cells: Cell directories restored.
        chunks: Chunk files restored, each identical to its recorded digest.
        states: State files restored.
        inputs: Published input records copied.
    """

    cells: int
    chunks: int
    states: int
    inputs: int


def _entries(content: bytes) -> list[Mapping[str, object]]:
    try:
        index = json.loads(content.decode("utf-8"))
    except ValueError as exc:
        raise PublishError(f"unreadable index: {exc}") from None
    files = index.get("files") if isinstance(index, dict) else None
    if not isinstance(files, list):
        raise PublishError("the index holds a list of files")
    return [f for f in files if isinstance(f, dict)]


def _relative(value: object) -> tuple[str, str]:
    parts = str(value).split("/")
    if len(parts) != 2 or any(p in ("", ".", "..") for p in parts):
        raise PublishError(f"unexpected index path {value!r}")
    return parts[0], parts[1]


def restore_records(
    published: Path,
    target: StudyStore,
    *,
    inputs: Sequence[str] = INPUT_RECORDS,
    log: Callable[[str], None] = lambda line: None,
) -> RestoreSummary:
    """Rebuild the working layout of ``target`` from the published records alone: every
    cell's chunks and states under ``target.local`` and the published input records under
    ``target.public``, checking every digest.

    Raises:
        PublishError: If a file is missing, differs from its digest or the target is the
            published folder itself.
    """
    if target.public.resolve() == published.resolve():
        raise PublishError("the published records are restored into a separate study root")
    manifest = read_manifest(published)
    if manifest.get("summary_columns") != summary_columns():
        raise PublishError("the published summary columns differ from the installed ones")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise PublishError("the manifest lists its files")
    by_name = {str(f.get("name")): f for f in files if isinstance(f, dict)}
    if INDEX_FILE not in by_name:
        raise PublishError("the manifest does not list the index")
    entries = _entries(_verified(published, by_name[INDEX_FILE]))
    parts: dict[str, SummaryArray] = {}
    for name, listed in by_name.items():
        if name == INDEX_FILE:
            continue
        rows = listed.get("rows")
        if not isinstance(rows, int):
            raise PublishError(f"{name} has no row count")
        content = _verified(published, listed)
        parts[name.removesuffix(SUMMARY_SUFFIX)] = decode_columns(content, rows)
        log(f"restore: {name} {rows} rows")
    base = target.local / "cells"
    if base.exists():
        shutil.rmtree(base)
    cells: set[str] = set()
    chunks = states = 0
    for entry in entries:
        directory, filename = _relative(entry.get("path"))
        folder = base / directory
        folder.mkdir(parents=True, exist_ok=True)
        cells.add(directory)
        if "text" in entry:
            (folder / filename).write_text(str(entry["text"]), encoding="utf-8")
            states += 1
            continue
        part = parts.get(str(entry.get("part")))
        offset, count = entry.get("offset"), entry.get("count")
        if part is None or not isinstance(offset, int) or not isinstance(count, int):
            raise PublishError(f"{directory}/{filename}: incomplete index entry")
        data = npy_bytes(part[offset : offset + count])
        if _sha256(data) != entry.get("sha256"):
            raise PublishError(f"{directory}/{filename} differs from its recorded digest")
        (folder / filename).write_bytes(data)
        chunks += 1
    copied = _copy_inputs(published, target.public, inputs)
    log(f"restore: {len(cells)} cells, {chunks} chunks, {states} states, {copied} inputs")
    return RestoreSummary(len(cells), chunks, states, copied)


def _copy_inputs(published: Path, public: Path, kinds: Iterable[str]) -> int:
    copied = 0
    for kind in kinds:
        source = published / kind
        if not source.is_dir():
            continue
        destination = public / kind
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True)
        for path in sorted(source.glob("*.json")):
            shutil.copyfile(path, destination / path.name)
            copied += 1
    return copied


def compare_trees(first: Path, second: Path, names: Iterable[str]) -> tuple[int, list[str]]:
    """Files of ``names`` (relative paths) identical byte for byte under both folders, and
    those that differ or are missing from either."""
    same = 0
    differing: list[str] = []
    for name in sorted(names):
        a, b = first / name, second / name
        if a.is_file() and b.is_file() and a.read_bytes() == b.read_bytes():
            same += 1
        else:
            differing.append(name)
    return same, differing


def json_files(folder: Path, exclude: Iterable[str] = ()) -> set[str]:
    """Relative paths of every JSON file under a folder, outside the excluded top-level
    folders."""
    skipped = set(exclude)
    if not folder.is_dir():
        return set()
    return {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*.json")
        if p.relative_to(folder).parts[0] not in skipped
    }


__all__ = [
    "INDEX_FILE",
    "INPUT_RECORDS",
    "MAX_FILE_BYTES",
    "RECORDS_KIND",
    "RUN_SESSIONS_KIND",
    "PackSummary",
    "PackedFile",
    "PublishError",
    "RestoreSummary",
    "cell_groups",
    "compare_trees",
    "decode_columns",
    "encode_columns",
    "json_files",
    "pack_records",
    "publish_run_sessions",
    "read_manifest",
    "restore_records",
    "summary_columns",
]
