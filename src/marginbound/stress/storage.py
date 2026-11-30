"""Storage of the study: per-path summaries, cell states, aggregates, records and the
progress file, written atomically and resumable.

Layout, relative to the repository root:

====================================================  ======================================
Path                                                  Content
====================================================  ======================================
``data/local/study/cells/<hash16>/cell.json``          Cell key (envelope ``cell``)
``data/local/study/cells/<hash16>/v<S>-<role>-s<i>``   Summary rows of paths ``[start,
``-<start:012d>-<count:06d>.npy``                      start + count)`` of a role under
                                                       replicate seed ``i``; ``S`` the
                                                       summary schema version
``data/local/study/cells/<hash16>/<name>.state.json``  Runner state of a cell (envelope
                                                       ``cell_state.<name>``)
``data/local/study/records/<kind>/<name>.json``        Unpublished records
``data/local/study/progress.json``                     Progress of the running study
``data/study/cells/<hash16>.json``                     Published aggregate of a cell
                                                       (envelope ``cell_aggregate``)
``data/study/<kind>/<name>.json``                      Published study records
====================================================  ======================================

``data/local`` is not published. ``<hash16>`` is the cell's ``short_hash``. The runner also
keeps, in a cell's directory, the pieces of a plan not yet assembled into a chunk
(``v<S>-piece-<plan16>-<start:012d>-<count:06d>.npy``) and the chunks of a selection plan
(``v<S>-select-<plan16>-...``), where ``<plan16>`` begins the plan's digest. A trial keeps
the same layout under a separate study root: ``<study root>/local`` in place of
``data/local/study`` and ``<study root>/study`` in place of ``data/study``.

**Chunks.** Paths are stored in chunks of ``CHUNK_PATHS`` consecutive paths of one role and
seed, aligned at multiples of ``CHUNK_PATHS``: a chunk's content depends only on its cell,
role, seed and path range, never on the worker count, the order of work or whether the run
was resumed. Every write goes to a temporary file in the same directory, is flushed to disk
and renamed over the target, so a file is either absent or complete. A chunk is the unit of
resumption: a resumed run computes exactly the chunks that are missing. Writing a chunk
that already exists with different bytes is refused, since results are deterministic.
Reading checks the summary type and that the path identifiers are exactly those of the
chunk's range, so a stray or damaged file is never read as data.

**Records** are canonical JSON envelopes (``marginbound.reporting.manifest``), so equal
content gives equal bytes.

**Progress file.** ``progress.json`` is rewritten atomically, at least once a minute while
work runs, with exactly the fields of ``Progress.as_record``.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import math
import os
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

import numpy as np

from marginbound.reporting.manifest import Envelope, ManifestError
from marginbound.stress.cells import (
    DETERMINISTIC_PATH_ID,
    REPLICATE_SEEDS,
    Cell,
    CellError,
    PathRole,
    role_path_ids,
)
from marginbound.stress.summary import (
    SUMMARY_DTYPE,
    SUMMARY_SCHEMA_VERSION,
    SummaryArray,
    SummaryError,
    check_summary,
)

LOCAL_STUDY_DIR: Final = Path("data/local/study")
"""Unpublished study files, relative to the repository root."""
PUBLIC_STUDY_DIR: Final = Path("data/study")
"""Published study files, relative to the repository root."""
SCRATCH_LOCAL_DIR: Final = "local"
"""Unpublished files of a separate study root."""
SCRATCH_PUBLIC_DIR: Final = "study"
"""Published files of a separate study root."""
PROGRESS_NAME: Final = "progress.json"
CELL_FILE: Final = "cell.json"
CHUNK_PATHS: Final = 5_000
"""Paths per chunk; divides the pilot size and every admissible final path count."""
STATE_SCHEMA_VERSION: Final = 1
AGGREGATE_SCHEMA_VERSION: Final = 1
PROGRESS_INTERVAL_SECONDS: Final = 60.0
"""Longest interval between two writes of the progress file while work runs."""

_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]*")


class StorageError(ValueError):
    """Raised for an invalid, missing, inconsistent or unreadable stored file."""


# Atomic writes ---------------------------------------------------------------------------


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes to a file atomically: a temporary file in the same directory, flushed to
    disk, then renamed over the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    try:
        directory = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(directory)
    except OSError:
        pass
    finally:
        os.close(directory)


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text to a file atomically."""
    atomic_write_bytes(path, text.encode("utf-8"))


def _check_name(name: str, what: str) -> str:
    if not (isinstance(name, str) and _NAME.fullmatch(name)):
        raise StorageError(f"a {what} is lower-case text without separators, got {name!r}")
    return name


# Chunks ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, order=True)
class ChunkSpan:
    """Paths ``[start, start + count)`` of one chunk.

    Raises:
        StorageError: If the start is not aligned or the count is out of range.
    """

    start: int
    count: int

    def __post_init__(self) -> None:
        for name in ("start", "count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise StorageError(f"a chunk {name} is an integer")
        if self.start < 0 or self.start % CHUNK_PATHS:
            raise StorageError(f"a chunk starts at a multiple of {CHUNK_PATHS}")
        if not 1 <= self.count <= CHUNK_PATHS:
            raise StorageError(f"a chunk holds 1 to {CHUNK_PATHS} paths")

    @property
    def stop(self) -> int:
        """First path after the chunk."""
        return self.start + self.count


def chunk_spans(total: int) -> tuple[ChunkSpan, ...]:
    """Chunks that tile paths ``[0, total)``.

    Raises:
        StorageError: If the total is not positive.
    """
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise StorageError(f"a path total is a positive integer, got {total!r}")
    return tuple(
        ChunkSpan(start, min(CHUNK_PATHS, total - start)) for start in range(0, total, CHUNK_PATHS)
    )


def _seed_index(seed_index: int) -> int:
    if isinstance(seed_index, bool) or not isinstance(seed_index, int):
        raise StorageError("a seed index is an integer")
    if not 0 <= seed_index < len(REPLICATE_SEEDS):
        raise StorageError(f"a seed index is in [0, {len(REPLICATE_SEEDS)})")
    return seed_index


def _role(role: PathRole | str) -> PathRole:
    try:
        return PathRole(role)
    except ValueError:
        raise StorageError(f"unknown path role {role!r}") from None


def expected_path_ids(cell: Cell, role: PathRole | str, span: ChunkSpan) -> np.ndarray:
    """Path identifiers a chunk of a cell must hold, in order.

    Raises:
        StorageError: If a deterministic cell is asked for anything but its single final
            path.
    """
    chosen = _role(role)
    if not cell.stochastic:
        if chosen is not PathRole.FINAL or span != ChunkSpan(0, 1):
            raise StorageError("a deterministic cell stores its single final path only")
        return np.array([DETERMINISTIC_PATH_ID], dtype=np.int64)
    try:
        return role_path_ids(chosen, span.start, span.count)
    except CellError as exc:
        raise StorageError(str(exc)) from None


def npy_bytes(array: SummaryArray) -> bytes:
    """The ``.npy`` bytes of a summary array; equal arrays give equal bytes."""
    buffer = io.BytesIO()
    np.save(buffer, check_summary(array), allow_pickle=False)
    return buffer.getvalue()


def _load(path: Path) -> SummaryArray:
    try:
        loaded = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise StorageError(f"cannot read {path.name}: {exc}") from None
    try:
        return check_summary(loaded)
    except SummaryError as exc:
        raise StorageError(f"{path.name}: {exc}") from None


# Progress --------------------------------------------------------------------------------


class ProgressState(StrEnum):
    """State of the study."""

    IDLE = "idle"
    RUNNING = "running"
    FINISHED = "finished"


class GroupStatus(StrEnum):
    """Status of a group of work."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    NOT_COMPUTED = "not_computed"


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise StorageError(f"{name} is a non-negative integer, got {value!r}")
    return value


def _non_negative_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise StorageError(f"{name} is a number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number >= 0.0):
        raise StorageError(f"{name} is finite and non-negative, got {value!r}")
    return number


def _group_status(value: object) -> GroupStatus:
    try:
        return GroupStatus(str(value))
    except ValueError:
        raise StorageError(f"unknown group status {value!r}") from None


def _study_state(value: object) -> ProgressState:
    try:
        return ProgressState(str(value))
    except ValueError:
        raise StorageError(f"unknown study state {value!r}") from None


@dataclass(frozen=True, slots=True)
class ProgressGroup:
    """Progress of one group of work.

    Attributes:
        id: Short identifier.
        title: Plain English title of the group of work.
        cells_total: Cells of the group.
        cells_done: Cells computed.
        cells_not_computed: Cells reported as not computed within their budget.
        path_runs_done: Path runs completed (one engine run of one path of one cell).
        path_runs_remaining_estimate: Path runs still to do, estimated.
        machine_seconds_done: Worker-seconds of computation spent.
        machine_seconds_remaining_estimate: Worker-seconds still needed, estimated.
        status: Status of the group.
    """

    id: str
    title: str
    cells_total: int
    cells_done: int
    cells_not_computed: int
    path_runs_done: int
    path_runs_remaining_estimate: int
    machine_seconds_done: float
    machine_seconds_remaining_estimate: float
    status: GroupStatus

    def __post_init__(self) -> None:
        if not (isinstance(self.id, str) and self.id.strip()):
            raise StorageError("a progress group has an identifier")
        if not (isinstance(self.title, str) and self.title.strip()):
            raise StorageError("a progress group has a title")
        for name in (
            "cells_total",
            "cells_done",
            "cells_not_computed",
            "path_runs_done",
            "path_runs_remaining_estimate",
        ):
            _non_negative_int(getattr(self, name), name)
        if self.cells_done + self.cells_not_computed > self.cells_total:
            raise StorageError(f"{self.id}: more cells finished than the group holds")
        for name in ("machine_seconds_done", "machine_seconds_remaining_estimate"):
            object.__setattr__(self, name, _non_negative_number(getattr(self, name), name))
        object.__setattr__(self, "status", _group_status(self.status))

    def as_record(self) -> dict[str, object]:
        """Plain-data form, in the field order of the progress file."""
        return {
            "id": self.id,
            "title": self.title,
            "cells_total": self.cells_total,
            "cells_done": self.cells_done,
            "cells_not_computed": self.cells_not_computed,
            "path_runs_done": self.path_runs_done,
            "path_runs_remaining_estimate": self.path_runs_remaining_estimate,
            "machine_seconds_done": self.machine_seconds_done,
            "machine_seconds_remaining_estimate": self.machine_seconds_remaining_estimate,
            "status": str(self.status),
        }


def now_iso() -> str:
    """The current local time in ISO 8601 with its UTC offset, to the second."""
    return dt.datetime.now(dt.UTC).astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class Progress:
    """Content of the progress file.

    Attributes:
        updated_at: Time of writing, ISO 8601 with a UTC offset.
        workers: Worker processes in use.
        state: State of the study.
        groups: Progress of each group of work.
        wall_seconds_remaining_estimate: Remaining machine seconds of every group divided
            by the measured parallel speed-up.
    """

    updated_at: str
    workers: int
    state: ProgressState
    groups: tuple[ProgressGroup, ...]
    wall_seconds_remaining_estimate: float

    def __post_init__(self) -> None:
        try:
            stamp = dt.datetime.fromisoformat(self.updated_at)
        except (TypeError, ValueError):
            raise StorageError(f"updated_at is an ISO time, got {self.updated_at!r}") from None
        if stamp.tzinfo is None:
            raise StorageError("updated_at carries its UTC offset")
        _non_negative_int(self.workers, "workers")
        object.__setattr__(self, "state", _study_state(self.state))
        groups = tuple(self.groups)
        if any(not isinstance(g, ProgressGroup) for g in groups):
            raise StorageError("groups are ProgressGroup values")
        ids = [g.id for g in groups]
        if len(set(ids)) != len(ids):
            raise StorageError("group identifiers are distinct")
        object.__setattr__(self, "groups", groups)
        object.__setattr__(
            self,
            "wall_seconds_remaining_estimate",
            _non_negative_number(
                self.wall_seconds_remaining_estimate, "wall_seconds_remaining_estimate"
            ),
        )

    def as_record(self) -> dict[str, object]:
        """Plain-data form, in the field order of the progress file."""
        return {
            "updated_at": self.updated_at,
            "workers": self.workers,
            "state": str(self.state),
            "groups": [g.as_record() for g in self.groups],
            "wall_seconds_remaining_estimate": self.wall_seconds_remaining_estimate,
        }

    def text(self) -> str:
        """JSON text of the progress file."""
        return json.dumps(self.as_record(), indent=1, allow_nan=False) + "\n"

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> Progress:
        """Progress from its plain-data form.

        Raises:
            StorageError: If a field is missing, unexpected or invalid.
        """
        top = ("updated_at", "workers", "state", "groups", "wall_seconds_remaining_estimate")
        if set(record) != set(top):
            raise StorageError(f"a progress record has exactly the fields {top}")
        raw_groups = record["groups"]
        if not isinstance(raw_groups, list):
            raise StorageError("groups is a list")
        groups: list[ProgressGroup] = []
        names = ProgressGroup.__dataclass_fields__.keys()
        for item in raw_groups:
            if not isinstance(item, Mapping) or set(item) != set(names):
                raise StorageError(f"a progress group has exactly the fields {tuple(names)}")
            groups.append(
                ProgressGroup(
                    id=str(item["id"]),
                    title=str(item["title"]),
                    cells_total=_non_negative_int(item["cells_total"], "cells_total"),
                    cells_done=_non_negative_int(item["cells_done"], "cells_done"),
                    cells_not_computed=_non_negative_int(
                        item["cells_not_computed"], "cells_not_computed"
                    ),
                    path_runs_done=_non_negative_int(item["path_runs_done"], "path_runs_done"),
                    path_runs_remaining_estimate=_non_negative_int(
                        item["path_runs_remaining_estimate"], "path_runs_remaining_estimate"
                    ),
                    machine_seconds_done=_non_negative_number(
                        item["machine_seconds_done"], "machine_seconds_done"
                    ),
                    machine_seconds_remaining_estimate=_non_negative_number(
                        item["machine_seconds_remaining_estimate"],
                        "machine_seconds_remaining_estimate",
                    ),
                    status=_group_status(item["status"]),
                )
            )
        return cls(
            updated_at=str(record["updated_at"]),
            workers=_non_negative_int(record["workers"], "workers"),
            state=_study_state(record["state"]),
            groups=tuple(groups),
            wall_seconds_remaining_estimate=_non_negative_number(
                record["wall_seconds_remaining_estimate"], "wall_seconds_remaining_estimate"
            ),
        )


# Store -----------------------------------------------------------------------------------


class StudyStore:
    """Files of the study under one repository root.

    Args:
        root: Repository root; ``data/local/study`` and ``data/study`` lie under it.
        study_root: A separate study root (for trials), relative to ``root`` or absolute;
            its unpublished files lie in ``<study_root>/local`` and its published files in
            ``<study_root>/study``. The principal layout when None.
    """

    def __init__(self, root: Path = Path("."), *, study_root: Path | None = None) -> None:
        self.root = Path(root)
        if study_root is None:
            self.local = self.root / LOCAL_STUDY_DIR
            self.public = self.root / PUBLIC_STUDY_DIR
        else:
            base = Path(study_root)
            base = base if base.is_absolute() else self.root / base
            self.local = base / SCRATCH_LOCAL_DIR
            self.public = base / SCRATCH_PUBLIC_DIR

    # Cells ---------------------------------------------------------------------------

    def cell_directory(self, cell: Cell) -> Path:
        """Directory of a cell's unpublished files."""
        return self.local / "cells" / cell.short_hash

    def register(self, cell: Cell) -> None:
        """Record the cell's key in its directory; idempotent.

        Raises:
            StorageError: If the directory holds another cell's key.
        """
        path = self.cell_directory(cell) / CELL_FILE
        if path.exists():
            stored = self._read_envelope(path, "cell", 1)
            if stored.payload.get("key") != cell.key:
                raise StorageError(f"{cell.short_hash} holds another cell")
            return
        envelope = Envelope("cell", 1, "", {"key": cell.key, "hash": cell.hash})
        atomic_write_text(path, envelope.text())

    def registered_cells(self) -> tuple[Cell, ...]:
        """Every cell registered under the store, in hash order.

        Raises:
            StorageError: If a cell file cannot be read.
        """
        directory = self.local / "cells"
        if not directory.exists():
            return ()
        cells: list[Cell] = []
        for path in sorted(directory.glob(f"*/{CELL_FILE}")):
            stored = self._read_envelope(path, "cell", 1)
            try:
                cells.append(Cell.from_key(str(stored.payload["key"])))
            except (KeyError, CellError) as exc:
                raise StorageError(f"{path.parent.name}: {exc}") from None
        return tuple(cells)

    # Chunks --------------------------------------------------------------------------

    def chunk_path(
        self, cell: Cell, role: PathRole | str, seed_index: int, span: ChunkSpan
    ) -> Path:
        """File of a chunk."""
        name = (
            f"v{SUMMARY_SCHEMA_VERSION}-{_role(role)}-s{_seed_index(seed_index)}"
            f"-{span.start:012d}-{span.count:06d}.npy"
        )
        return self.cell_directory(cell) / name

    def write_chunk(
        self,
        cell: Cell,
        role: PathRole | str,
        seed_index: int,
        span: ChunkSpan,
        rows: SummaryArray,
    ) -> Path:
        """Store the summary rows of a chunk atomically; returns the file.

        Raises:
            StorageError: If the rows are not the chunk's paths in order, or the chunk
                exists with different bytes.
        """
        try:
            array = check_summary(rows)
        except SummaryError as exc:
            raise StorageError(str(exc)) from None
        expected = expected_path_ids(cell, role, span)
        if array.shape[0] != span.count or not np.array_equal(array["path_id"], expected):
            raise StorageError("the rows are not the chunk's paths in order")
        self.register(cell)
        path = self.chunk_path(cell, role, seed_index, span)
        data = npy_bytes(array)
        if path.exists():
            if path.read_bytes() != data:
                raise StorageError(f"{path.name} exists with different content")
            return path
        atomic_write_bytes(path, data)
        return path

    def has_chunk(self, cell: Cell, role: PathRole | str, seed_index: int, span: ChunkSpan) -> bool:
        """True when the chunk's file exists."""
        return self.chunk_path(cell, role, seed_index, span).is_file()

    def read_chunk(
        self, cell: Cell, role: PathRole | str, seed_index: int, span: ChunkSpan
    ) -> SummaryArray:
        """Summary rows of a stored chunk.

        Raises:
            StorageError: If the chunk is missing or does not hold the chunk's paths.
        """
        path = self.chunk_path(cell, role, seed_index, span)
        if not path.is_file():
            raise StorageError(f"missing chunk {path.name} of {cell.short_hash}")
        array = _load(path)
        expected = expected_path_ids(cell, role, span)
        if array.shape[0] != span.count or not np.array_equal(array["path_id"], expected):
            raise StorageError(f"{path.name} does not hold the chunk's paths")
        return array

    def missing_spans(
        self, cell: Cell, role: PathRole | str, seed_index: int, total: int
    ) -> tuple[ChunkSpan, ...]:
        """Chunks of paths ``[0, total)`` not yet stored, in path order."""
        return tuple(
            span for span in chunk_spans(total) if not self.has_chunk(cell, role, seed_index, span)
        )

    def read_paths(
        self, cell: Cell, role: PathRole | str, seed_index: int, total: int
    ) -> SummaryArray:
        """Summary rows of paths ``[0, total)`` in path order.

        Raises:
            StorageError: If a chunk is missing or invalid.
        """
        parts = [self.read_chunk(cell, role, seed_index, span) for span in chunk_spans(total)]
        array: SummaryArray = np.concatenate(parts) if parts else np.zeros(0, SUMMARY_DTYPE)
        return array

    # States, aggregates and records --------------------------------------------------

    def write_state(self, cell: Cell, name: str, payload: Mapping[str, object]) -> Path:
        """Store a runner state of a cell (for example its sample-size decision)."""
        self.register(cell)
        path = self.cell_directory(cell) / f"{_check_name(name, 'state name')}.state.json"
        envelope = Envelope(f"cell_state.{name}", STATE_SCHEMA_VERSION, "", dict(payload))
        atomic_write_text(path, envelope.text())
        return path

    def read_state(self, cell: Cell, name: str) -> Mapping[str, object] | None:
        """A stored runner state of a cell; None when absent."""
        path = self.cell_directory(cell) / f"{_check_name(name, 'state name')}.state.json"
        if not path.is_file():
            return None
        return self._read_envelope(path, f"cell_state.{name}", STATE_SCHEMA_VERSION).payload

    def aggregate_path(self, cell: Cell) -> Path:
        """Published aggregate file of a cell."""
        return self.public / "cells" / f"{cell.short_hash}.json"

    def write_aggregate(
        self, cell: Cell, aggregate: Mapping[str, object], *, run_id: str = ""
    ) -> Path:
        """Publish the aggregate of a cell, with its key."""
        envelope = Envelope(
            "cell_aggregate",
            AGGREGATE_SCHEMA_VERSION,
            run_id,
            {"cell": cell.key, "aggregate": dict(aggregate)},
        )
        path = self.aggregate_path(cell)
        atomic_write_text(path, envelope.text())
        return path

    def read_aggregate(self, cell: Cell) -> Mapping[str, object] | None:
        """The published aggregate of a cell; None when absent.

        Raises:
            StorageError: If the file belongs to another cell or cannot be read.
        """
        path = self.aggregate_path(cell)
        if not path.is_file():
            return None
        stored = self._read_envelope(path, "cell_aggregate", AGGREGATE_SCHEMA_VERSION)
        if stored.payload.get("cell") != cell.key:
            raise StorageError(f"{path.name} holds another cell")
        aggregate = stored.payload.get("aggregate")
        if not isinstance(aggregate, Mapping):
            raise StorageError(f"{path.name} holds no aggregate")
        return aggregate

    def record_path(self, kind: str, name: str, *, published: bool = True) -> Path:
        """File of a study record."""
        base = self.public if published else self.local / "records"
        return base / _check_name(kind, "record kind") / f"{_check_name(name, 'record name')}.json"

    def write_record(self, envelope: Envelope, name: str, *, published: bool = True) -> Path:
        """Store a study record under its kind; published under ``data/study`` unless
        ``published`` is False."""
        path = self.record_path(envelope.kind, name, published=published)
        atomic_write_text(path, envelope.text())
        return path

    def read_record(
        self, kind: str, name: str, *, schema_version: int | None = None, published: bool = True
    ) -> Envelope | None:
        """A stored study record; None when absent."""
        path = self.record_path(kind, name, published=published)
        if not path.is_file():
            return None
        return self._read_envelope(path, kind, schema_version)

    @staticmethod
    def _read_envelope(path: Path, kind: str, schema_version: int | None) -> Envelope:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise StorageError(f"cannot read {path.name}: {exc.strerror}") from None
        try:
            return Envelope.from_text(text, kind=kind, schema_version=schema_version)
        except ManifestError as exc:
            raise StorageError(f"{path.name}: {exc}") from None

    # Progress ------------------------------------------------------------------------

    @property
    def progress_path(self) -> Path:
        """The progress file."""
        return self.local / PROGRESS_NAME

    def write_progress(self, progress: Progress) -> Path:
        """Rewrite the progress file atomically."""
        atomic_write_text(self.progress_path, progress.text())
        return self.progress_path

    def read_progress(self) -> Progress | None:
        """The progress file; None when absent.

        Raises:
            StorageError: If it cannot be read.
        """
        path = self.progress_path
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise StorageError(f"cannot read {path.name}: {exc}") from None
        if not isinstance(record, dict):
            raise StorageError("the progress file holds an object")
        return Progress.from_record(record)


def summaries_equal(first: SummaryArray, second: SummaryArray) -> bool:
    """True when two summary arrays are byte for byte identical."""
    return npy_bytes(first) == npy_bytes(second)


def tile_paths(spans: Sequence[ChunkSpan]) -> int:
    """Paths covered by chunks that tile ``[0, n)`` in order; their total ``n``.

    Raises:
        StorageError: If the chunks do not tile a range from 0.
    """
    position = 0
    for span in spans:
        if span.start != position:
            raise StorageError("chunks do not tile a range from 0 in order")
        position = span.stop
    return position


__all__ = [
    "AGGREGATE_SCHEMA_VERSION",
    "CELL_FILE",
    "CHUNK_PATHS",
    "LOCAL_STUDY_DIR",
    "PROGRESS_INTERVAL_SECONDS",
    "PROGRESS_NAME",
    "PUBLIC_STUDY_DIR",
    "SCRATCH_LOCAL_DIR",
    "SCRATCH_PUBLIC_DIR",
    "STATE_SCHEMA_VERSION",
    "ChunkSpan",
    "GroupStatus",
    "Progress",
    "ProgressGroup",
    "ProgressState",
    "StorageError",
    "StudyStore",
    "atomic_write_bytes",
    "atomic_write_text",
    "chunk_spans",
    "expected_path_ids",
    "now_iso",
    "npy_bytes",
    "summaries_equal",
    "tile_paths",
]
