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
the computing guard's record and every session record exactly as stored, with a summary
that gives the first run of the study plan on its own (start, finish, wall time, path runs,
searches and evaluations, the guard's measurement and projection), then each later session
of computation again or repetition of searches with its own figures and reason, then the
totals. ``write_repeat_session`` stores the session record of a repetition of searches.

``write_publication`` writes ``data/study/publication/manifest.json``: the rule deciding
what is published (``PUBLICATION_RULE``) and every published file with its size and
SHA-256 digest. The per-cell aggregates under ``data/study/cells`` are rebuilt from the
packed per-path records and are not published (``EXCLUDED_FOLDERS``);
``check_publication`` checks a published folder against the manifest.

``restore_records`` rebuilds the working layout of a separate study root from the
published files alone, checking every digest, so that every result can be built again
from what is published. Writing twice from the same store gives identical files.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import math
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

import numpy as np

from marginbound.reporting.disclosure import recomputation_disclosure
from marginbound.reporting.manifest import Envelope, ManifestError
from marginbound.stress.cells import Cell
from marginbound.stress.execution import GUARD_KIND, REPLICATE_DIRECTORY, hours
from marginbound.stress.recompute import GROUP_ID as RECOMPUTATION_GROUP
from marginbound.stress.recompute import STATE_RECOMPUTATION
from marginbound.stress.reverse import REPEAT_NAME_SUFFIX, SUPERSEDES
from marginbound.stress.reverse import REVERSE_RECORD_KIND as REVERSE_KIND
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
RUN_SESSIONS_SCHEMA_VERSION: Final = 2
TIMING_KIND: Final = "reverse_timing"
REPEAT_SESSION_KIND: Final = "search_repeat"
"""Kind and local folder of the session records of the repetition of searches."""
REPEAT_SESSION_SCHEMA_VERSION: Final = 1
RUNNER_ROLE: Final = "run of the study plan"
REPLICATE_ROLE: Final = "second computation of the scenario catalogue"
RECOMPUTATION_ROLE: Final = "computation of cells again at corrected code"
FIRST_RUN_NOTE: Final = (
    "the first run of the study plan: every session of the study command (the searches ran "
    "between its runner sessions) and the session computing the scenario catalogue a second "
    "time; its wall time is the span from the first session's start to the last session's "
    "finish; its machine time adds the runner sessions' worker-seconds and the searches' "
    "own elapsed times"
)
REPETITION_TIMING_NOTE: Final = (
    "the repetition of searches stored no session record, so its start, finish and wall "
    "time are not recorded; its machine time is the sum of the repeated searches' own "
    "elapsed times from their timing records"
)
REPETITION_SESSION_NOTE: Final = (
    "start, finish and wall time from the session records of the repetition; its machine "
    "time is the sum of the repeated searches' own elapsed times from their timing records"
)
TOTALS_NOTE: Final = (
    "the first run and every later session together; the span runs from the first run's "
    "start to the last recorded finish and includes the time between sessions when nothing "
    "ran; the recorded wall time adds the wall time of the first run and of every later "
    "session that records one; a later session that records no start or finish is "
    "counted in its path runs, searches, evaluations and machine time only"
)
RUN_SESSIONS_NOTE: Final = (
    "the guard and session records are published as stored; the run manifest holds the "
    "diagnostics of the last runner session of the first run; each search's elapsed time "
    "is that of its own evaluations, so their sum is machine time over workers, not wall "
    "time"
)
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


def _map(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def _session_row(path: Path, name: str, role: str) -> dict[str, object]:
    """One session of a run as its stored record gives it."""
    payload = _payload_of(path)
    own = _map(_map(payload.get("diagnostics")).get("session"))
    groups = payload.get("groups")
    return {
        "record": name,
        "role": role,
        "groups": [str(_map(g).get("id")) for g in (groups if isinstance(groups, list) else [])],
        "started_at": payload.get("started_at"),
        "finished_at": payload.get("finished_at"),
        "state": payload.get("state"),
        "elapsed_seconds": _seconds(payload.get("started_at"), payload.get("finished_at")),
        "runner_wall_seconds": own.get("wall_seconds"),
        "runner_path_runs": own.get("path_runs"),
        "runner_machine_seconds": own.get("machine_seconds"),
        "workers": own.get("workers"),
    }


def _span(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """First start, last finish and the elapsed time between them, with that time in hours
    and minutes."""
    starts = [str(r["started_at"]) for r in rows if r.get("started_at")]
    finishes = [str(r["finished_at"]) for r in rows if r.get("finished_at")]
    first = min(starts) if starts else None
    last = max(finishes) if finishes else None
    seconds = _seconds(first, last) if first and last else None
    return {
        "started_at": first,
        "finished_at": last,
        "wall_seconds": seconds,
        "wall_time": None if seconds is None else hours(seconds),
    }


def _session_totals(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    return {
        "path_runs": int(sum(_number(r.get("runner_path_runs")) for r in rows)),
        "machine_seconds": math.fsum(_number(r.get("runner_machine_seconds")) for r in rows),
    }


def _search_totals(timing: Sequence[Mapping[str, object]]) -> dict[str, object]:
    return {
        "searches": len(timing),
        "evaluations": int(sum(_number(t.get("evaluations")) for t in timing)),
        "engine_runs": int(sum(_number(t.get("engine_runs")) for t in timing)),
        "machine_seconds": math.fsum(_number(t.get("elapsed_seconds")) for t in timing),
    }


def _guard_row(path: Path) -> dict[str, object]:
    """The computing guard's measurement and projection, as stored."""
    payload = _payload_of(path)
    projection = _map(payload.get("projection"))
    return {
        "record": path.name,
        "measured_at_elapsed_seconds": projection.get("elapsed_seconds"),
        "measurement": payload.get("rates"),
        "projection": payload.get("projection"),
        "projected_wall_seconds": projection.get("total_seconds"),
        "limit_seconds": payload.get("limit_seconds"),
        "stopped": payload.get("stopped"),
        "message": payload.get("message"),
    }


def _recomputed_cells(store: StudyStore) -> list[dict[str, object]]:
    """Every cell computed again, with each finished computation's reason, code version and
    the totals of its rows before and after, from the cells' stored recomputation states."""
    base = store.local / "cells"
    out: list[dict[str, object]] = []
    if not base.is_dir():
        return out
    for path in sorted(base.glob(f"*/{STATE_RECOMPUTATION}.state.json")):
        disclosure = recomputation_disclosure(
            [_map(e) for e in _list(_payload_of(path).get("recomputations"))]
        )
        if disclosure is None:
            continue
        key = _map(_payload_of(path.parent / "cell.json")).get("key")
        for item in _list(disclosure.get("computations")):
            entry = _map(item)
            out.append(
                {
                    "cell": key,
                    "index": entry.get("index"),
                    "reason": entry.get("reason"),
                    "code_version": entry.get("code_version"),
                    "before": entry.get("before"),
                    "after": entry.get("after"),
                }
            )
    return out


def _list(value: object) -> list[object]:
    return list(value) if isinstance(value, list | tuple) else []


def write_repeat_session(
    store: StudyStore,
    *,
    started_at: str,
    finished_at: str,
    wall_seconds: float,
    workers: int,
    concurrency: int,
    repeated: int,
    evaluations: int,
    engine_runs: int,
    stopped: bool,
    selection: Mapping[str, object],
    run_id: str = "",
) -> Path:
    """Store the session record of one session of repetition of searches under
    ``<store.local>/records/search_repeat``, named by its start."""
    payload = {
        "started_at": started_at,
        "finished_at": finished_at,
        "wall_seconds": wall_seconds,
        "workers": workers,
        "concurrency": concurrency,
        "repeated": repeated,
        "evaluations": evaluations,
        "engine_runs": engine_runs,
        "stopped": stopped,
        "selection": dict(selection),
    }
    stamp = "".join(ch for ch in started_at if ch.isdigit())[:14]
    envelope = Envelope(REPEAT_SESSION_KIND, REPEAT_SESSION_SCHEMA_VERSION, run_id, payload)
    return store.write_record(envelope, f"session-{stamp}", published=False)


def _repeat_session_row(path: Path, name: str) -> dict[str, object]:
    """One session of repetition of searches as its stored record gives it."""
    payload = _payload_of(path)
    return {
        "record": name,
        "started_at": payload.get("started_at"),
        "finished_at": payload.get("finished_at"),
        "wall_seconds": payload.get("wall_seconds"),
        "workers": payload.get("workers"),
        "concurrency": payload.get("concurrency"),
        "repeated": payload.get("repeated"),
        "evaluations": payload.get("evaluations"),
        "engine_runs": payload.get("engine_runs"),
        "stopped": payload.get("stopped"),
    }


def _repetition(
    store: StudyStore,
    timing: Sequence[Mapping[str, object]],
    sessions: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """The repetition of searches with the full scan: its start, finish and wall time from
    its session records when stored, its counts and machine time from the searches' timing
    records, and why they were repeated from the records that supersede the earlier ones."""
    reasons: dict[str, int] = {}
    codes: set[str] = set()
    listed = 0
    records = sorted((store.public / REVERSE_KIND).glob(f"*-{REPEAT_NAME_SUFFIX}.json"))
    for path in records:
        block = _map(_payload_of(path).get(SUPERSEDES))
        reason = str(block.get("reason"))
        reasons[reason] = reasons.get(reason, 0) + 1
        if block.get("code_version"):
            codes.add(str(block.get("code_version")))
        listed += int(block.get("listed_as_contradicted") is True)
    span: dict[str, object] = {"started_at": None, "finished_at": None, "wall_seconds": None}
    if sessions:
        span = _span(sessions)
        span["wall_seconds"] = math.fsum(_number(s.get("wall_seconds")) for s in sessions)
        span["wall_time"] = hours(_number(span["wall_seconds"]))
    return {
        "kind": "search_repetition",
        **span,
        "sessions": [dict(s) for s in sessions],
        **_search_totals(timing),
        "records": len(records),
        "reasons": dict(sorted(reasons.items())),
        "listed_as_contradicted": listed,
        "code_versions": sorted(codes),
        "note": REPETITION_SESSION_NOTE if sessions else REPETITION_TIMING_NOTE,
    }


def publish_run_sessions(store: StudyStore, *, run_id: str = "") -> int:
    """Publish the guard and session records of the study as stored, with a summary under
    ``<store.public>/run_sessions``; returns the records published (the summary included),
    0 when no session record is stored.

    The summary gives the first run of the study plan on its own (every session of the
    study command and the session computing the scenario catalogue a second time): its
    start, finish and wall time, path runs and machine time, its searches with their
    evaluations, and the computing guard's measurement and projection. It then gives each
    later piece of work apart, with its own figures and reason: the sessions computing cells
    again at corrected code with the cells and reasons from their recomputation states, and
    the repetition of searches with the full scan from its session records when stored
    (published as ``search_repeat-<name>``), the searches' timing records and the records
    that supersede the earlier ones. Last come the totals over everything.

    Raises:
        PublishError: If a stored record cannot be read.
    """
    local = store.local / "records"
    sessions = sorted((local / "study_run").glob("*.json"))
    if not sessions:
        return 0
    twin = StudyStore(store.root, study_root=store.local / REPLICATE_DIRECTORY)
    replicates = sorted((twin.local / "records" / "study_run").glob("*.json"))
    guards = sorted((local / GUARD_KIND).glob("*.json"))
    directory = store.public / RUN_SESSIONS_KIND
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    published: list[str] = []
    for path in [*guards, *sessions]:
        shutil.copyfile(path, directory / path.name)
        published.append(path.name)
    first: list[dict[str, object]] = []
    recomputation: list[dict[str, object]] = []
    for path in sessions:
        groups = _list(_payload_of(path).get("groups"))
        if any(_map(g).get("id") == RECOMPUTATION_GROUP for g in groups):
            recomputation.append(_session_row(path, path.name, RECOMPUTATION_ROLE))
        else:
            first.append(_session_row(path, path.name, RUNNER_ROLE))
    for path in replicates:
        name = f"{REPLICATE_DIRECTORY}-{path.name}"
        shutil.copyfile(path, directory / name)
        published.append(name)
        first.append(_session_row(path, name, REPLICATE_ROLE))
    first.sort(key=lambda r: str(r["started_at"]))
    repeat_sessions: list[dict[str, object]] = []
    for path in sorted((local / REPEAT_SESSION_KIND).glob("*.json")):
        name = f"{REPEAT_SESSION_KIND}-{path.name}"
        shutil.copyfile(path, directory / name)
        published.append(name)
        repeat_sessions.append(_repeat_session_row(path, name))
    timing_paths = sorted((local / TIMING_KIND).glob("*.json"))
    repeated = [_payload_of(p) for p in timing_paths if p.stem.endswith(f"-{REPEAT_NAME_SUFFIX}")]
    searched = [
        _payload_of(p) for p in timing_paths if not p.stem.endswith(f"-{REPEAT_NAME_SUFFIX}")
    ]
    runner = [r for r in first if r["role"] == RUNNER_ROLE]
    replicate = [r for r in first if r["role"] == REPLICATE_ROLE]
    first_searches = _search_totals(searched)
    first_runner = _session_totals(runner)
    first_replicate = _session_totals(replicate)
    first_run = {
        **_span(first),
        "sessions": first,
        "runner": first_runner,
        "catalogue_replicate": first_replicate,
        "path_runs": int(
            _number(first_runner["path_runs"]) + _number(first_replicate["path_runs"])
        ),
        "searches": first_searches,
        "machine_seconds": math.fsum(
            _number(x["machine_seconds"]) for x in (first_runner, first_replicate, first_searches)
        ),
        "guard": [_guard_row(p) for p in guards],
        "note": FIRST_RUN_NOTE,
    }
    cells = _recomputed_cells(store)
    recomputed_totals = _session_totals(recomputation)
    later: list[dict[str, object]] = []
    if recomputation or cells:
        later.append(
            {
                "kind": "recomputation",
                **_span(recomputation),
                "sessions": recomputation,
                **recomputed_totals,
                "cells": cells,
                "reasons": sorted({str(c["reason"]) for c in cells}),
            }
        )
    repetition = _repetition(store, repeated, repeat_sessions)
    if repeated or repeat_sessions or _number(repetition["records"]):
        later.append(repetition)
    every = _span([*first, *recomputation, *repeat_sessions])
    all_searches = _search_totals([*searched, *repeated])
    recorded = math.fsum(_number(item.get("wall_seconds")) for item in (first_run, *later))
    totals = {
        "first_started_at": every["started_at"],
        "last_finished_at": every["finished_at"],
        "span_seconds": every["wall_seconds"],
        "recorded_wall_seconds": recorded,
        "recorded_wall_time": hours(recorded),
        "path_runs": int(_number(first_run["path_runs"]) + _number(recomputed_totals["path_runs"])),
        "runner_machine_seconds": math.fsum(
            _number(x["machine_seconds"])
            for x in (first_runner, first_replicate, recomputed_totals)
        ),
        "searches": all_searches,
        "machine_seconds": math.fsum(
            _number(x["machine_seconds"])
            for x in (first_runner, first_replicate, recomputed_totals, all_searches)
        ),
        "note": TOTALS_NOTE,
    }
    summary = Envelope(
        RUN_SESSIONS_KIND,
        RUN_SESSIONS_SCHEMA_VERSION,
        run_id,
        {
            "first_run": first_run,
            "later_sessions": later,
            "totals": totals,
            "records": sorted(published),
            "note": RUN_SESSIONS_NOTE,
        },
    )
    atomic_write_text(directory / "summary.json", summary.text())
    return len(published) + 1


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


# The published set ------------------------------------------------------------------------

PUBLICATION_KIND: Final = "publication"
"""Folder and kind of the manifest of the published set."""
PUBLICATION_RECORD: Final = "manifest"
PUBLICATION_SCHEMA_VERSION: Final = 1
INPUT_ROLE: Final = "record the results are built from"
RESULT_ROLE: Final = "result a reader uses, built from the records"
PUBLISHED_FOLDERS: Final[Mapping[str, str]] = {
    RECORDS_KIND: INPUT_ROLE,
    REVERSE_KIND: INPUT_ROLE,
    "study_plan": INPUT_ROLE,
    "run_manifest": INPUT_ROLE,
    RUN_SESSIONS_KIND: INPUT_ROLE,
    "reproduction_sample": INPUT_ROLE,
    "catalogue_replicate": INPUT_ROLE,
    "exposure": INPUT_ROLE,
    "dependence": INPUT_ROLE,
    "calibration": RESULT_ROLE,
    "optimiser": RESULT_ROLE,
    "headline": RESULT_ROLE,
    "claim_register": RESULT_ROLE,
    "contrast": RESULT_ROLE,
    "resilience": RESULT_ROLE,
    "sizing": RESULT_ROLE,
    "interaction": RESULT_ROLE,
    "convergence": RESULT_ROLE,
    "reverse_audit": RESULT_ROLE,
    "group_summary": RESULT_ROLE,
    "study_results": RESULT_ROLE,
}
"""Folders of the published study folder and the role of each."""
EXCLUDED_FOLDERS: Final[Mapping[str, str]] = {
    "cells": (
        "the aggregate of every cell, one small file per cell, rebuilt byte for byte from the "
        "packed per-path records by run results"
    ),
}
"""Folders of the study folder that are not published, each with why."""
PUBLICATION_RULE: Final = (
    "the published set is everything needed to rebuild every result and to read the "
    "results: the packed per-path records, the stored search records (current and "
    "superseded), the study plan, the run manifest, the run sessions, the reproduction "
    "sample, the catalogue replicate, the exposure and dependence records, and the built "
    "result files a reader uses (headline, claim register, comparisons, resilience, sizing, "
    "interaction, convergence, the pooled audit, group and study summaries, the calibration "
    "spread and the optimiser properties); the per-cell aggregates are rebuilt from the "
    "packed per-path records and are not part of the published set; this manifest lists "
    "every published file but itself"
)


@dataclass(frozen=True, slots=True)
class PublishedFile:
    """One file of the published set.

    Attributes:
        path: Path relative to the published study folder.
        size: Bytes.
        sha256: Digest of its bytes.
    """

    path: str
    size: int
    sha256: str

    @property
    def folder(self) -> str:
        """Top-level folder holding it."""
        return self.path.split("/", 1)[0]

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {"path": self.path, "bytes": self.size, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class Publication:
    """The published set as listed in its manifest.

    Attributes:
        files: Every published file, by path.
        excluded: Every folder of the study folder that is not published, with its files
            and bytes when present.
    """

    files: tuple[PublishedFile, ...]
    excluded: tuple[Mapping[str, object], ...] = ()

    @property
    def total_bytes(self) -> int:
        """Bytes of every published file."""
        return sum(f.size for f in self.files)

    @property
    def largest(self) -> PublishedFile | None:
        """The largest published file; the first by path among equals."""
        ordered = sorted(self.files, key=lambda f: f.path)
        return max(ordered, key=lambda f: f.size, default=None)

    def by_folder(self) -> list[dict[str, object]]:
        """Files and bytes of each published folder, with its role."""
        out: dict[str, list[int]] = {}
        for item in self.files:
            counts = out.setdefault(item.folder, [0, 0])
            counts[0] += 1
            counts[1] += item.size
        return [
            {"folder": name, "role": PUBLISHED_FOLDERS.get(name), "files": n, "bytes": size}
            for name, (n, size) in sorted(out.items())
        ]

    def paths(self, role: str | None = None) -> set[str]:
        """Paths of the published files, of one role when given."""
        return {f.path for f in self.files if role is None or PUBLISHED_FOLDERS[f.folder] == role}

    def payload(self) -> dict[str, object]:
        """The manifest's content."""
        largest = self.largest
        return {
            "rule": PUBLICATION_RULE,
            "folders": self.by_folder(),
            "excluded": [dict(e) for e in self.excluded],
            "files": len(self.files),
            "total_bytes": self.total_bytes,
            "largest": None if largest is None else largest.as_record(),
            "listing": [f.as_record() for f in self.files],
        }


def _study_entries(public: Path) -> list[Path]:
    return sorted(p for p in public.iterdir() if not p.name.startswith("."))


def published_set(public: Path) -> Publication:
    """The published set of a study folder by the rule: every file of the published
    folders, with the excluded folders counted apart.

    Raises:
        PublishError: If the folder holds a file outside any folder, or a folder that is
            neither published nor excluded.
    """
    files: list[PublishedFile] = []
    excluded: list[dict[str, object]] = []
    for entry in _study_entries(public):
        if entry.name == PUBLICATION_KIND:
            continue
        if not entry.is_dir():
            raise PublishError(f"{entry.name} lies outside the published folders")
        members = sorted(
            p
            for p in entry.rglob("*")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(public).parts)
        )
        if entry.name in EXCLUDED_FOLDERS:
            excluded.append(
                {
                    "folder": entry.name,
                    "files": len(members),
                    "bytes": sum(p.stat().st_size for p in members),
                    "reason": EXCLUDED_FOLDERS[entry.name],
                }
            )
            continue
        if entry.name not in PUBLISHED_FOLDERS:
            raise PublishError(f"the folder {entry.name} is neither published nor excluded")
        for path in members:
            data = path.read_bytes()
            files.append(
                PublishedFile(path.relative_to(public).as_posix(), len(data), _sha256(data))
            )
    return Publication(tuple(files), tuple(excluded))


def write_publication(public: Path, *, run_id: str = "") -> Publication:
    """Write the manifest of the published set under ``<public>/publication``.

    Raises:
        PublishError: If the study folder holds anything the rule does not place, or a
            published file exceeds the size limit.
    """
    found = published_set(public)
    oversized = [f.path for f in found.files if f.size > MAX_FILE_BYTES]
    if oversized:
        raise PublishError(f"published files above {MAX_FILE_BYTES} bytes: {', '.join(oversized)}")
    envelope = Envelope(PUBLICATION_KIND, PUBLICATION_SCHEMA_VERSION, run_id, found.payload())
    atomic_write_text(public / PUBLICATION_KIND / f"{PUBLICATION_RECORD}.json", envelope.text())
    return found


def read_publication(public: Path) -> Publication:
    """The published set as its manifest lists it.

    Raises:
        PublishError: If the manifest is missing or cannot be read.
    """
    path = public / PUBLICATION_KIND / f"{PUBLICATION_RECORD}.json"
    try:
        envelope = Envelope.from_text(
            path.read_text(encoding="utf-8"),
            kind=PUBLICATION_KIND,
            schema_version=PUBLICATION_SCHEMA_VERSION,
        )
    except OSError as exc:
        raise PublishError(
            f"cannot read the manifest of the published set: {exc.strerror}"
        ) from None
    except ManifestError as exc:
        raise PublishError(f"the manifest of the published set: {exc}") from None
    listing = envelope.payload.get("listing")
    if not isinstance(listing, list):
        raise PublishError("the manifest of the published set lists its files")
    files = []
    for item in listing:
        entry = _map(item)
        path_text, size, digest = entry.get("path"), entry.get("bytes"), entry.get("sha256")
        if (
            not isinstance(path_text, str)
            or not isinstance(size, int)
            or not isinstance(digest, str)
        ):
            raise PublishError("an entry of the manifest of the published set is incomplete")
        if path_text.split("/", 1)[0] not in PUBLISHED_FOLDERS:
            raise PublishError(f"{path_text} lies outside the published folders")
        files.append(PublishedFile(path_text, size, digest))
    return Publication(tuple(files))


@dataclass(frozen=True, slots=True)
class PublicationCheck:
    """A published folder checked against its manifest.

    Attributes:
        listed: Files the manifest lists.
        identical: Of those, present with the listed size and digest.
        differing: Listed files missing or differing from the listing.
        unlisted: Files of the published folders the manifest does not list.
    """

    listed: int
    identical: int
    differing: tuple[str, ...]
    unlisted: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """True when the folder holds exactly the listed files, each as listed."""
        return not (self.differing or self.unlisted)

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "listed": self.listed,
            "identical": self.identical,
            "differing": list(self.differing[:50]),
            "unlisted": list(self.unlisted[:50]),
            "passed": self.passed,
        }


def check_publication(public: Path) -> PublicationCheck:
    """Check a published study folder against the manifest of its published set: every
    listed file present with its size and digest, and no other file in a published folder.

    Raises:
        PublishError: If the manifest cannot be read.
    """
    listed = read_publication(public)
    differing: list[str] = []
    same = 0
    for item in listed.files:
        path = public / item.path
        data = path.read_bytes() if path.is_file() else None
        if data is not None and len(data) == item.size and _sha256(data) == item.sha256:
            same += 1
        else:
            differing.append(item.path)
    present: set[str] = set()
    for name in PUBLISHED_FOLDERS:
        folder = public / name
        if folder.is_dir():
            present |= {
                p.relative_to(public).as_posix()
                for p in folder.rglob("*")
                if p.is_file()
                and not any(part.startswith(".") for part in p.relative_to(public).parts)
            }
    unlisted = sorted(present - listed.paths())
    return PublicationCheck(len(listed.files), same, tuple(differing), tuple(unlisted))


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
    "EXCLUDED_FOLDERS",
    "INDEX_FILE",
    "INPUT_RECORDS",
    "INPUT_ROLE",
    "MAX_FILE_BYTES",
    "PUBLICATION_KIND",
    "PUBLICATION_RULE",
    "PUBLISHED_FOLDERS",
    "RECORDS_KIND",
    "REPEAT_SESSION_KIND",
    "RESULT_ROLE",
    "RUN_SESSIONS_KIND",
    "PackSummary",
    "PackedFile",
    "Publication",
    "PublicationCheck",
    "PublishError",
    "PublishedFile",
    "RestoreSummary",
    "cell_groups",
    "check_publication",
    "compare_trees",
    "decode_columns",
    "encode_columns",
    "json_files",
    "pack_records",
    "publish_run_sessions",
    "published_set",
    "read_manifest",
    "read_publication",
    "restore_records",
    "summary_columns",
    "write_publication",
    "write_repeat_session",
]
