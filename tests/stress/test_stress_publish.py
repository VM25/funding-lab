"""Published per-path records: packing, restoring byte for byte and digest checks."""

from __future__ import annotations

import json
import lzma
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stress_testing import flat_cell, stochastic_cell

from marginbound.reporting.manifest import Envelope
from marginbound.stress.cells import Cell, PathRole, role_path_ids
from marginbound.stress.publish import (
    INDEX_FILE,
    RECORDS_KIND,
    RUN_SESSIONS_KIND,
    PublishError,
    compare_trees,
    decode_columns,
    encode_columns,
    json_files,
    pack_records,
    publish_run_sessions,
    read_manifest,
    restore_records,
)
from marginbound.stress.storage import ChunkSpan, StudyStore
from marginbound.stress.study import StudyPlan
from marginbound.stress.summary import SummaryArray, empty_summary


def _rows(role: PathRole, start: int, count: int) -> SummaryArray:
    array = empty_summary(count)
    ids = role_path_ids(role, start, count)
    array["path_id"] = ids
    array["status"] = ids % 2
    array["unmet_amount"] = np.where(array["status"] == 1, (ids % 97) / 7.0, math.nan)
    array["min_headroom"] = (ids % 13) - 3.5
    array["default_weight"] = math.nan
    array["survival_days"] = 30
    return array


def _plan(cells: dict[str, tuple[Cell, ...]]) -> StudyPlan:
    groups = [
        SimpleNamespace(letter=letter, design=SimpleNamespace(cells=members))
        for letter, members in cells.items()
    ]
    every = tuple(dict.fromkeys(c for g in cells.values() for c in g))
    return cast(StudyPlan, SimpleNamespace(groups=groups, cells=lambda: every))


def _store_with_cells(root: Path) -> tuple[StudyStore, StudyPlan]:
    store = StudyStore(root)
    stochastic = stochastic_cell()
    flat = flat_cell()
    store.write_chunk(stochastic, PathRole.FINAL, 0, ChunkSpan(0, 7), _rows(PathRole.FINAL, 0, 7))
    store.write_state(stochastic, "status", {"state": "done", "paths": 7})
    flat_rows = empty_summary(1)
    flat_rows["path_id"] = -1
    flat_rows["default_weight"] = math.nan
    store.write_chunk(flat, PathRole.FINAL, 0, ChunkSpan(0, 1), flat_rows)
    store.write_state(flat, "status", {"state": "done"})
    store.write_record(Envelope("study_plan", 1, "", {"digest": "x"}), "plan")
    store.write_record(Envelope("reverse", 1, "", {"target": "t"}), "abc")
    return store, _plan({"A": (flat,), "C": (stochastic, flat)})


def _cell_files(store: StudyStore) -> dict[str, bytes]:
    base = store.local / "cells"
    return {
        p.relative_to(base).as_posix(): p.read_bytes()
        for p in sorted(base.rglob("*"))
        if p.is_file() and not p.name.startswith(".")
    }


def test_columns_round_trip() -> None:
    rows = _rows(PathRole.FINAL, 0, 11)
    data = encode_columns(rows)
    assert len(data) == rows.nbytes
    again = decode_columns(data, 11)
    assert again.tobytes() == rows.tobytes()
    with pytest.raises(PublishError):
        decode_columns(data[:-1], 11)


def test_pack_and_restore_are_byte_identical(tmp_path: Path) -> None:
    store, plan = _store_with_cells(tmp_path / "work")
    packed = pack_records(plan, store, run_id="run")
    assert packed.cells == 2 and packed.chunks == 2 and packed.states == 4
    assert packed.rows == 8
    names = {f.name for f in packed.files}
    assert names == {"summaries-a.bin.xz", "summaries-c.bin.xz", INDEX_FILE}
    manifest = read_manifest(store.public)
    files = manifest["files"]
    assert isinstance(files, list)
    rows = {f["name"]: f["rows"] for f in files}
    assert rows["summaries-a.bin.xz"] == 1 and rows["summaries-c.bin.xz"] == 7
    first = {p.name: p.read_bytes() for p in (store.public / RECORDS_KIND).iterdir()}
    pack_records(plan, store, run_id="run")
    second = {p.name: p.read_bytes() for p in (store.public / RECORDS_KIND).iterdir()}
    assert first == second
    target = StudyStore(tmp_path, study_root=tmp_path / "rebuild")
    restored = restore_records(store.public, target)
    assert (restored.cells, restored.chunks, restored.states) == (2, 2, 4)
    assert restored.inputs == 2
    assert _cell_files(target) == _cell_files(store)
    same, differing = compare_trees(store.public, target.public, json_files(target.public))
    assert same == 2 and differing == []
    with pytest.raises(PublishError):
        restore_records(store.public, store)


def test_restore_refuses_altered_files(tmp_path: Path) -> None:
    store, plan = _store_with_cells(tmp_path / "work")
    pack_records(plan, store)
    part = store.public / RECORDS_KIND / "summaries-c.bin.xz"
    content = bytearray(lzma.decompress(part.read_bytes()))
    content[-1] ^= 1
    part.write_bytes(lzma.compress(bytes(content)))
    target = StudyStore(tmp_path, study_root=tmp_path / "rebuild")
    with pytest.raises(PublishError, match="differs from its manifest digest"):
        restore_records(store.public, target)
    manifest = store.public / RECORDS_KIND / "manifest.json"
    record = json.loads(manifest.read_text(encoding="utf-8"))
    assert record["kind"] == RECORDS_KIND
    manifest.unlink()
    with pytest.raises(PublishError):
        restore_records(store.public, target)


def test_run_sessions_are_published_beside_the_manifest(tmp_path: Path) -> None:
    store = StudyStore(Path.cwd(), study_root=tmp_path / "root")
    assert publish_run_sessions(store) == 0
    records = store.local / "records"
    sessions = (
        ("session-1.json", "2026-11-30T17:44:06-05:00", "2026-11-30T17:49:20-05:00", 10),
        ("session-2.json", "2026-11-30T18:59:28-05:00", "2026-11-30T19:43:52-05:00", 30),
    )
    for name, start, finish, runs in sessions:
        payload = {
            "started_at": start,
            "finished_at": finish,
            "state": "finished",
            "diagnostics": {"session": {"wall_seconds": 5.0, "path_runs": runs, "workers": 8}},
        }
        path = records / "study_run" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(Envelope("study_run", 1, "run", payload).text())
    guard = records / "guard" / "guard-1.json"
    guard.parent.mkdir(parents=True)
    guard.write_text(Envelope("guard", 1, "run", {"message": "the run continues"}).text())
    timing = records / "reverse_timing" / "a.json"
    timing.parent.mkdir(parents=True)
    timing.write_text(
        Envelope(
            "reverse_timing", 2, "run", {"elapsed_seconds": 2.5, "evaluations": 7, "engine_runs": 6}
        ).text()
    )
    assert publish_run_sessions(store, run_id="run") == 4
    folder = store.public / RUN_SESSIONS_KIND
    assert (folder / "guard-1.json").read_bytes() == guard.read_bytes()
    summary = json.loads((folder / "summary.json").read_text())["payload"]
    assert summary["span_seconds"] == pytest.approx(2 * 3600 - 14)
    assert summary["runner_path_runs"] == 40
    assert summary["searches"] == {
        "searches": 1,
        "evaluations": 7,
        "engine_runs": 6,
        "elapsed_seconds": 2.5,
    }
    assert [r["elapsed_seconds"] for r in summary["sessions"]] == [314.0, 2664.0]
