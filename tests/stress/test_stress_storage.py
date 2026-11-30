"""Study storage: chunks, resumption, states, aggregates, records and the progress file."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stress_testing import flat_cell, run_reference_block, stochastic_cell, summaries_identical

from marginbound.reporting.manifest import Envelope
from marginbound.stress.cells import DETERMINISTIC_PATH_ID, Cell, PathRole, role_path_ids
from marginbound.stress.storage import (
    CHUNK_PATHS,
    ChunkSpan,
    GroupStatus,
    Progress,
    ProgressGroup,
    ProgressState,
    StorageError,
    StudyStore,
    chunk_spans,
    now_iso,
    tile_paths,
)
from marginbound.stress.summary import SummaryArray, empty_summary


def _synthetic(cell: Cell, role: PathRole, span: ChunkSpan, seed: int = 0) -> SummaryArray:
    """Deterministic rows of a chunk: values a fixed function of the path identifier."""
    array = empty_summary(span.count)
    ids = role_path_ids(role, span.start, span.count)
    array["path_id"] = ids
    array["status"] = (ids + seed) % 2
    array["unmet_amount"] = np.where(array["status"] == 1, (ids % 97) / 7.0, math.nan)
    array["min_headroom"] = (ids % 13) - 3.5
    array["survival_days"] = 30
    return array


def test_chunk_spans_tile_the_range() -> None:
    spans = chunk_spans(12_345)
    assert spans[0] == ChunkSpan(0, CHUNK_PATHS)
    assert spans[-1] == ChunkSpan(10_000, 2_345)
    assert tile_paths(spans) == 12_345
    assert chunk_spans(20_000) == tuple(ChunkSpan(s, CHUNK_PATHS) for s in range(0, 20_000, 5_000))
    for total in (20_000, 40_000, 80_000, 160_000, 320_000):
        assert all(span.count == CHUNK_PATHS for span in chunk_spans(total))
    with pytest.raises(StorageError):
        ChunkSpan(10, 5)
    with pytest.raises(StorageError):
        ChunkSpan(0, CHUNK_PATHS + 1)
    with pytest.raises(StorageError):
        tile_paths([ChunkSpan(5_000, 10)])


def test_engine_chunk_round_trip(tmp_path: Path) -> None:
    store = StudyStore(tmp_path)
    cell = stochastic_cell()
    block = run_reference_block("severe", "equity_stressed", "waterfall", count=3)
    span = ChunkSpan(0, 3)
    path = store.write_chunk(cell, PathRole.FINAL, 0, span, block.summaries)
    assert path.name == "v1-final-s0-000000000000-000003.npy"
    assert path.parent == tmp_path / "data/local/study/cells" / cell.short_hash
    assert summaries_identical(store.read_chunk(cell, PathRole.FINAL, 0, span), block.summaries)
    assert summaries_identical(store.read_paths(cell, PathRole.FINAL, 0, 3), block.summaries)
    assert store.registered_cells() == (cell,)
    with pytest.raises(StorageError):
        store.write_chunk(cell, PathRole.PILOT, 0, span, block.summaries)


def test_resumed_run_is_byte_identical(tmp_path: Path) -> None:
    cell = stochastic_cell("buffer")
    total = 3 * CHUNK_PATHS + 17
    spans = chunk_spans(total)

    straight = StudyStore(tmp_path / "straight")
    for span in spans:
        straight.write_chunk(cell, PathRole.FINAL, 0, span, _synthetic(cell, PathRole.FINAL, span))

    resumed = StudyStore(tmp_path / "resumed")
    for span in (spans[2], spans[0]):
        resumed.write_chunk(cell, PathRole.FINAL, 0, span, _synthetic(cell, PathRole.FINAL, span))
    missing = resumed.missing_spans(cell, PathRole.FINAL, 0, total)
    assert missing == (spans[1], spans[3])
    for span in reversed(missing):
        resumed.write_chunk(cell, PathRole.FINAL, 0, span, _synthetic(cell, PathRole.FINAL, span))
    assert resumed.missing_spans(cell, PathRole.FINAL, 0, total) == ()

    first = straight.read_paths(cell, PathRole.FINAL, 0, total)
    second = resumed.read_paths(cell, PathRole.FINAL, 0, total)
    assert summaries_identical(first, second)
    assert np.array_equal(first["path_id"], role_path_ids(PathRole.FINAL, 0, total))
    for span in spans:
        a = straight.chunk_path(cell, PathRole.FINAL, 0, span).read_bytes()
        b = resumed.chunk_path(cell, PathRole.FINAL, 0, span).read_bytes()
        assert a == b
    leftovers = [p.name for p in (tmp_path / "resumed").rglob("*") if p.name.endswith(".tmp")]
    assert leftovers == []


def test_chunks_are_checked_on_write_and_read(tmp_path: Path) -> None:
    store = StudyStore(tmp_path)
    cell = stochastic_cell()
    span = ChunkSpan(0, 10)
    rows = _synthetic(cell, PathRole.FINAL, span)
    store.write_chunk(cell, PathRole.FINAL, 0, span, rows)
    store.write_chunk(cell, PathRole.FINAL, 0, span, rows)
    changed = rows.copy()
    changed["min_headroom"][0] += 1.0
    with pytest.raises(StorageError):
        store.write_chunk(cell, PathRole.FINAL, 0, span, changed)
    with pytest.raises(StorageError):
        store.write_chunk(cell, PathRole.CONVERGENCE, 0, span, rows)
    with pytest.raises(StorageError):
        store.write_chunk(cell, PathRole.FINAL, 3, span, rows)
    pilot = _synthetic(cell, PathRole.PILOT, span)
    store.write_chunk(cell, PathRole.PILOT, 0, span, pilot)
    path = store.chunk_path(cell, PathRole.PILOT, 0, span)
    path.write_bytes(store.chunk_path(cell, PathRole.FINAL, 0, span).read_bytes())
    with pytest.raises(StorageError):
        store.read_chunk(cell, PathRole.PILOT, 0, span)
    with pytest.raises(StorageError):
        store.read_paths(cell, PathRole.FINAL, 0, 20)
    replicate = _synthetic(cell, PathRole.FINAL, span, seed=1)
    store.write_chunk(cell, PathRole.FINAL, 1, span, replicate)
    assert summaries_identical(store.read_chunk(cell, PathRole.FINAL, 1, span), replicate)


def test_deterministic_cell_stores_one_path(tmp_path: Path) -> None:
    store = StudyStore(tmp_path)
    cell = flat_cell()
    rows = empty_summary(1)
    rows["path_id"] = DETERMINISTIC_PATH_ID
    store.write_chunk(cell, PathRole.FINAL, 0, ChunkSpan(0, 1), rows)
    assert summaries_identical(store.read_paths(cell, PathRole.FINAL, 0, 1), rows)
    with pytest.raises(StorageError):
        store.write_chunk(cell, PathRole.PILOT, 0, ChunkSpan(0, 1), rows)


def test_states_aggregates_and_records(tmp_path: Path) -> None:
    store = StudyStore(tmp_path)
    cell, other = stochastic_cell(), stochastic_cell("buffer")
    assert store.read_state(cell, "sample_size") is None
    store.write_state(cell, "sample_size", {"pilot_events": 3, "final_paths": 40_000})
    assert store.read_state(cell, "sample_size") == {"pilot_events": 3, "final_paths": 40_000}
    store.write_aggregate(cell, {"incidence": 0.25, "upper": math.inf, "missing": math.nan})
    aggregate = store.read_aggregate(cell)
    assert aggregate is not None and aggregate["incidence"] == 0.25
    missing = aggregate["missing"]
    assert aggregate["upper"] == math.inf and isinstance(missing, float) and math.isnan(missing)
    assert store.aggregate_path(cell) == tmp_path / "data/study/cells" / f"{cell.short_hash}.json"
    text = store.aggregate_path(cell).read_bytes()
    store.write_aggregate(cell, {"missing": math.nan, "upper": math.inf, "incidence": 0.25})
    assert store.aggregate_path(cell).read_bytes() == text
    store.aggregate_path(other).write_bytes(text)
    with pytest.raises(StorageError):
        store.read_aggregate(other)
    envelope = Envelope("reverse", 1, "", {"least_severity": 2.75})
    path = store.write_record(envelope, cell.short_hash)
    assert path == tmp_path / "data/study/reverse" / f"{cell.short_hash}.json"
    assert store.read_record("reverse", cell.short_hash) == envelope
    local = store.write_record(envelope, "timing", published=False)
    assert local == tmp_path / "data/local/study/records/reverse/timing.json"
    with pytest.raises(StorageError):
        store.write_record(envelope, "Bad Name")
    assert store.read_record("reverse", "absent") is None


def _progress(state: ProgressState = ProgressState.RUNNING) -> Progress:
    group = ProgressGroup(
        id="resilience",
        title="Simulated funding stress across funds, market conditions and decision rules",
        cells_total=540,
        cells_done=12,
        cells_not_computed=1,
        path_runs_done=240_000,
        path_runs_remaining_estimate=10_560_000,
        machine_seconds_done=18_000.5,
        machine_seconds_remaining_estimate=792_000.0,
        status=GroupStatus.RUNNING,
    )
    return Progress(now_iso(), 8, state, (group,), 792_000.0 / 5.3)


def test_progress_file_shape_and_round_trip(tmp_path: Path) -> None:
    store = StudyStore(tmp_path)
    assert store.read_progress() is None
    progress = _progress()
    path = store.write_progress(progress)
    assert path == tmp_path / "data/local/study/progress.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert list(record) == [
        "updated_at",
        "workers",
        "state",
        "groups",
        "wall_seconds_remaining_estimate",
    ]
    assert list(record["groups"][0]) == [
        "id",
        "title",
        "cells_total",
        "cells_done",
        "cells_not_computed",
        "path_runs_done",
        "path_runs_remaining_estimate",
        "machine_seconds_done",
        "machine_seconds_remaining_estimate",
        "status",
    ]
    assert record["state"] == "running" and record["groups"][0]["status"] == "running"
    assert store.read_progress() == progress


def test_progress_is_validated() -> None:
    progress = _progress()
    record = progress.as_record()
    with pytest.raises(StorageError):
        Progress.from_record({**record, "extra": 1})
    with pytest.raises(StorageError):
        Progress("2026-11-30T10:00:00", 8, ProgressState.IDLE, (), 0.0)
    with pytest.raises(StorageError):
        Progress(now_iso(), 8, ProgressState.IDLE, (), -1.0)
    group = progress.groups[0]
    with pytest.raises(StorageError):
        dataclasses.replace(group, cells_done=600)
    paused = {**record, "groups": [{**group.as_record(), "status": "paused"}]}
    with pytest.raises(StorageError):
        Progress.from_record(paused)
    with pytest.raises(StorageError):
        Progress.from_record({**record, "state": "stopped"})
    with pytest.raises(StorageError):
        Progress(now_iso(), 8, ProgressState.IDLE, (group, group), 0.0)
