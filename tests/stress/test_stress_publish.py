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
    EXCLUDED_FOLDERS,
    INDEX_FILE,
    INPUT_ROLE,
    PUBLICATION_KIND,
    PUBLICATION_RULE,
    RECORDS_KIND,
    RESULT_ROLE,
    RUN_SESSIONS_KIND,
    PublishError,
    check_publication,
    compare_trees,
    decode_columns,
    encode_columns,
    json_files,
    pack_records,
    publish_run_sessions,
    published_set,
    read_manifest,
    read_publication,
    restore_records,
    write_publication,
    write_repeat_session,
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


def _session(path: Path, start: str, finish: str, runs: int, group: str) -> None:
    payload = {
        "started_at": start,
        "finished_at": finish,
        "state": "finished",
        "groups": [{"id": group}],
        "diagnostics": {
            "session": {
                "wall_seconds": 5.0,
                "path_runs": runs,
                "machine_seconds": 40.0,
                "workers": 8,
            }
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(Envelope("study_run", 1, "run", payload).text())


def _timing(path: Path, elapsed: float, evaluations: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"elapsed_seconds": elapsed, "evaluations": evaluations, "engine_runs": evaluations}
    path.write_text(Envelope("reverse_timing", 2, "run", payload).text())


def test_run_sessions_show_the_first_run_apart_from_later_sessions(tmp_path: Path) -> None:
    store = StudyStore(Path.cwd(), study_root=tmp_path / "root")
    assert publish_run_sessions(store) == 0
    records = store.local / "records"
    _session(
        records / "study_run" / "session-1.json",
        "2026-11-30T17:44:06-05:00",
        "2026-11-30T17:49:20-05:00",
        10,
        "flat",
    )
    _session(
        records / "study_run" / "session-2.json",
        "2026-11-30T18:59:28-05:00",
        "2026-11-30T19:43:52-05:00",
        30,
        "terms",
    )
    replicate = store.local / "catalogue_replicate" / "local" / "records" / "study_run"
    _session(
        replicate / "session-3.json",
        "2026-11-30T19:43:52-05:00",
        "2026-11-30T19:46:59-05:00",
        4,
        "catalogue",
    )
    _session(
        records / "study_run" / "session-4.json",
        "2026-11-30T23:17:22-05:00",
        "2026-11-30T23:20:07-05:00",
        6,
        "recomputation",
    )
    guard = records / "guard" / "guard-1.json"
    guard.parent.mkdir(parents=True)
    projection = {"elapsed_seconds": 317.9, "total_seconds": 7211.7}
    guard.write_text(
        Envelope(
            "guard",
            1,
            "run",
            {
                "message": "the run continues",
                "projection": projection,
                "rates": {"workers": 8},
                "limit_seconds": 13380.0,
                "stopped": False,
            },
        ).text()
    )
    _timing(records / "reverse_timing" / "a.json", 2.5, 7)
    _timing(records / "reverse_timing" / "b-full-scan.json", 4.0, 11)
    block = {
        "reason": "repeated with the full scan",
        "code_version": "c0de",
        "listed_as_contradicted": True,
    }
    store.write_record(Envelope("reverse", 2, "run", {"supersedes": block}), "b-full-scan")
    cell = stochastic_cell()
    counts = {"paths": 8, "computational": 1, "failures": 2, "statuses": {"valid": 6}}
    store.write_state(
        cell,
        "recomputation",
        {
            "recomputations": [
                {
                    "index": 1,
                    "state": "done",
                    "reason": "corrected engine",
                    "code_version": "c0de",
                    "plans": [{"name": "random"}],
                    "earlier": {"random": counts},
                    "current": {"random": {**counts, "computational": 0, "failures": 3}},
                    "files": {"a.npy": "superseded-1-a.npy"},
                }
            ]
        },
    )

    assert publish_run_sessions(store, run_id="run") == 6
    folder = store.public / RUN_SESSIONS_KIND
    assert (folder / "guard-1.json").read_bytes() == guard.read_bytes()
    assert (folder / "catalogue_replicate-session-3.json").is_file()
    summary = json.loads((folder / "summary.json").read_text())["payload"]
    first = summary["first_run"]
    # The first run on its own: two runner sessions and the catalogue computed again.
    assert (first["started_at"], first["finished_at"]) == (
        "2026-11-30T17:44:06-05:00",
        "2026-11-30T19:46:59-05:00",
    )
    assert first["wall_seconds"] == pytest.approx(2 * 3600 + 173)
    assert first["wall_time"] == "2 h 03 min"
    assert [r["record"] for r in first["sessions"]] == [
        "session-1.json",
        "session-2.json",
        "catalogue_replicate-session-3.json",
    ]
    assert first["runner"] == {"path_runs": 40, "machine_seconds": 80.0}
    assert first["catalogue_replicate"] == {"path_runs": 4, "machine_seconds": 40.0}
    assert first["path_runs"] == 44
    assert first["searches"] == {
        "searches": 1,
        "evaluations": 7,
        "engine_runs": 7,
        "machine_seconds": 2.5,
    }
    assert first["machine_seconds"] == pytest.approx(122.5)
    (measured,) = first["guard"]
    assert measured["projection"] == projection and measured["measurement"] == {"workers": 8}
    assert measured["projected_wall_seconds"] == 7211.7
    # Each later piece of work apart, with its own figures and reason.
    recomputation, repetition = summary["later_sessions"]
    assert recomputation["kind"] == "recomputation"
    assert recomputation["wall_seconds"] == 165.0 and recomputation["path_runs"] == 6
    assert recomputation["reasons"] == ["corrected engine"]
    (again,) = recomputation["cells"]
    assert again["cell"] == cell.key
    assert (again["before"]["computational"], again["after"]["computational"]) == (1, 0)
    assert (again["before"]["failures"], again["after"]["failures"]) == (2, 3)
    assert repetition["kind"] == "search_repetition"
    assert repetition["searches"] == 1 and repetition["evaluations"] == 11
    assert repetition["wall_seconds"] is None and "not recorded" in repetition["note"]
    assert repetition["reasons"] == {"repeated with the full scan": 1}
    assert repetition["listed_as_contradicted"] == 1 and repetition["code_versions"] == ["c0de"]
    # Then the totals over everything.
    totals = summary["totals"]
    assert totals["path_runs"] == 50
    assert totals["last_finished_at"] == "2026-11-30T23:20:07-05:00"
    assert totals["span_seconds"] == pytest.approx(5 * 3600 + 36 * 60 + 1)
    assert totals["recorded_wall_seconds"] == pytest.approx(2 * 3600 + 173 + 165)
    assert totals["searches"]["searches"] == 2 and totals["searches"]["evaluations"] == 18
    assert totals["machine_seconds"] == pytest.approx(122.5 + 40.0 + 4.0)


def test_a_stored_repetition_session_gives_its_own_start_finish_and_wall_time(
    tmp_path: Path,
) -> None:
    store = StudyStore(Path.cwd(), study_root=tmp_path / "root")
    records = store.local / "records"
    _session(
        records / "study_run" / "session-1.json",
        "2026-11-30T17:44:06-05:00",
        "2026-11-30T19:47:00-05:00",
        10,
        "flat",
    )
    _timing(records / "reverse_timing" / "a.json", 2.5, 7)
    _timing(records / "reverse_timing" / "b-full-scan.json", 4.0, 11)
    path = write_repeat_session(
        store,
        started_at="2026-11-30T22:53:00-05:00",
        finished_at="2026-11-30T23:16:55-05:00",
        wall_seconds=1432.75,
        workers=8,
        concurrency=8,
        repeated=1,
        evaluations=11,
        engine_runs=11,
        stopped=False,
        selection={"policy": "waterfall"},
        run_id="run",
    )
    assert path == records / "search_repeat" / "session-20261130225300.json"
    assert publish_run_sessions(store, run_id="run") == 3
    folder = store.public / RUN_SESSIONS_KIND
    assert (folder / "search_repeat-session-20261130225300.json").read_bytes() == path.read_bytes()
    summary = json.loads((folder / "summary.json").read_text())["payload"]
    assert summary["first_run"]["wall_time"] == "2 h 03 min"
    assert summary["first_run"]["searches"]["searches"] == 1
    (repetition,) = summary["later_sessions"]
    assert (repetition["started_at"], repetition["finished_at"]) == (
        "2026-11-30T22:53:00-05:00",
        "2026-11-30T23:16:55-05:00",
    )
    assert repetition["wall_seconds"] == 1432.75 and repetition["wall_time"] == "0 h 24 min"
    (row,) = repetition["sessions"]
    assert row["record"] == "search_repeat-session-20261130225300.json"
    assert (row["repeated"], row["evaluations"], row["workers"]) == (1, 11, 8)
    assert repetition["searches"] == 1 and repetition["machine_seconds"] == 4.0
    assert "not recorded" not in repetition["note"]
    totals = summary["totals"]
    assert totals["last_finished_at"] == "2026-11-30T23:16:55-05:00"
    assert totals["recorded_wall_seconds"] == pytest.approx(2 * 3600 + 174 + 1432.75)


def _study_folder(root: Path) -> Path:
    public = root / "study"
    for name, text in (
        ("headline/headline.json", "{}"),
        ("contrast/a.json", '{"a": 1}'),
        ("reverse/b.json", '{"b": 22}'),
        ("path_records/summaries-a.bin.xz", "rows"),
        ("cells/0001.json", '{"cell": 1}'),
        ("cells/0002.json", '{"cell": 2}'),
    ):
        path = public / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return public


def test_the_published_set_is_listed_by_rule_without_the_cell_aggregates(tmp_path: Path) -> None:
    public = _study_folder(tmp_path)
    found = write_publication(public, run_id="run")
    assert found.paths() == {
        "contrast/a.json",
        "headline/headline.json",
        "path_records/summaries-a.bin.xz",
        "reverse/b.json",
    }
    assert found.paths(RESULT_ROLE) == {"contrast/a.json", "headline/headline.json"}
    assert found.total_bytes == 2 + 8 + 9 + 4
    largest = found.largest
    assert largest is not None and largest.path == "reverse/b.json"
    assert {f["folder"]: f["files"] for f in found.by_folder()} == {
        "contrast": 1,
        "headline": 1,
        "path_records": 1,
        "reverse": 1,
    }
    assert found.by_folder()[2]["role"] == INPUT_ROLE
    (excluded,) = found.excluded
    assert excluded == {
        "folder": "cells",
        "files": 2,
        "bytes": 22,
        "reason": EXCLUDED_FOLDERS["cells"],
    }
    record = json.loads((public / PUBLICATION_KIND / "manifest.json").read_text())
    assert record["kind"] == PUBLICATION_KIND and record["payload"]["rule"] == PUBLICATION_RULE
    assert "cells/0001.json" not in str(record["payload"]["listing"])
    assert read_publication(public).paths() == found.paths()
    # The manifest is the same when written again from the same folder.
    first = (public / PUBLICATION_KIND / "manifest.json").read_bytes()
    write_publication(public, run_id="run")
    assert (public / PUBLICATION_KIND / "manifest.json").read_bytes() == first


def test_a_published_folder_is_checked_against_its_manifest(tmp_path: Path) -> None:
    public = _study_folder(tmp_path)
    write_publication(public)
    check = check_publication(public)
    assert check.passed and (check.listed, check.identical) == (4, 4)
    # A clean copy holding only the published set passes; the cell aggregates are not needed.
    copy = tmp_path / "copy" / "study"
    for name in (*read_publication(public).paths(), f"{PUBLICATION_KIND}/manifest.json"):
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        (copy / name).write_bytes((public / name).read_bytes())
    assert check_publication(copy).passed
    (public / "contrast" / "a.json").write_text('{"a": 2}')
    (public / "headline" / "extra.json").write_text("{}")
    check = check_publication(public)
    assert not check.passed
    assert check.differing == ("contrast/a.json",) and check.unlisted == ("headline/extra.json",)


def test_the_rule_refuses_what_it_does_not_place(tmp_path: Path) -> None:
    public = _study_folder(tmp_path)
    (public / "scratch").mkdir()
    with pytest.raises(PublishError, match="neither published nor excluded"):
        published_set(public)
    (public / "scratch").rmdir()
    (public / "loose.json").write_text("{}")
    with pytest.raises(PublishError, match="outside the published folders"):
        published_set(public)
    with pytest.raises(PublishError, match="cannot read"):
        read_publication(tmp_path)
