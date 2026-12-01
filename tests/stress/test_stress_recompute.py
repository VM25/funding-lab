"""Computing a finished cell again at corrected code: the paths of its stored plans run again,
the earlier per-path files and states kept beside the new ones as superseded, the cell's
state recording why, at which code and with which statuses before and after, and the work
resumable without renaming anything twice; on a small study, the sample-based verification
comparing a sampled cell computed again and a sampled search repeated with the full scan
with their current records, and the superseded files published and restored.

The earlier computation uses a policy that raises on some paths (computational statuses);
the computation again uses the reference policy, as corrected code would.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import json
import shutil
from typing import Any, cast

import numpy as np
import pytest
from stress_testing import ROOT, run_reference_block, stochastic_cell, summaries_identical
from test_stress_execution import execute, small_plan
from test_stress_runner_resolvers import FaultyResolver, ReferenceResolver

from marginbound.calibration.parameters import read_parameters
from marginbound.reporting.claims import short_name
from marginbound.reporting.disclosure import RECOMPUTED_STATEMENT
from marginbound.reporting.results import ResultsBuilder
from marginbound.stress.cells import Cell, DesignGroup, PathRole, role_path_ids
from marginbound.stress.publish import RECORDS_KIND, pack_records, restore_records
from marginbound.stress.recompute import (
    DONE,
    RUNNING,
    STATE_RECOMPUTATION,
    RecomputeError,
    prepare,
    recomputation_record,
    recompute_cells,
    superseded_name,
)
from marginbound.stress.reproduction import verify_reproduction
from marginbound.stress.reverse import shock_model
from marginbound.stress.runner import (
    STATE_PRECISION,
    STATE_STATUS,
    STATE_TIMING,
    StudyRunner,
    plan_file,
    read_cell_rows,
)
from marginbound.stress.sampling import selection_plan
from marginbound.stress.scenarios import PARAMETER_FILE, ResolverFactory
from marginbound.stress.searching import RepeatSelection, SearchPool, run_repeat, select_repeats
from marginbound.stress.storage import StudyStore
from marginbound.stress.summary import computational_mask

REASON = "corrected handling of a path that raised"
CODE = "code-after"
LOCAL = [0, 1, 2, 3, 4, 5, 7]
PICKED = selection_plan("picked", LOCAL)
"""A selection of paths, as a stored sample or escalation names them."""


def _cell_and_store(root: Path) -> tuple[StudyStore, Cell]:
    cell = stochastic_cell("waterfall", "normal", "full")
    runner = StudyRunner(StudyStore(root), FaultyResolver, workers=0, piece_paths=2)
    runner.run([DesignGroup("faults", "Faulty policy", (cell,))], {cell.key: PICKED})
    return StudyStore(root), cell


def test_a_cell_is_computed_again_on_its_stored_paths_keeping_the_earlier_files(
    tmp_path: Path,
) -> None:
    store, cell = _cell_and_store(tmp_path)
    earlier = read_cell_rows(store, cell, "picked")
    raised = int(np.count_nonzero(computational_mask(earlier)))
    assert 0 < raised < PICKED.path_count
    directory = store.cell_directory(cell)
    chunk = plan_file(store, cell, "select", PICKED, 0, PICKED.path_count)
    earlier_bytes = chunk.read_bytes()
    earlier_timing = (directory / f"{STATE_TIMING}.state.json").read_bytes()

    outcome = recompute_cells(
        store,
        [cell],
        {cell.key: (PICKED,)},
        ReferenceResolver,
        reason=REASON,
        code_version=CODE,
        workers=0,
        piece_paths=2,
    )

    # The same paths, now computed by the reference policy, are the cell's current rows.
    current = read_cell_rows(store, cell, "picked")
    full = run_reference_block("normal", "full", "waterfall", count=8)
    assert np.array_equal(current["path_id"], role_path_ids(PathRole.FINAL, 0, 8)[LOCAL])
    assert summaries_identical(current, full.summaries[LOCAL])
    assert not computational_mask(current).any()
    # The earlier files are kept beside the new ones, byte for byte, and never read as data.
    assert (directory / superseded_name(1, chunk.name)).read_bytes() == earlier_bytes
    kept_timing = directory / superseded_name(1, f"{STATE_TIMING}.state.json")
    assert kept_timing.read_bytes() == earlier_timing
    for state in (STATE_STATUS, STATE_PRECISION):
        assert (directory / superseded_name(1, f"{state}.state.json")).is_file()
        assert store.read_state(cell, state) is not None
    status = store.read_state(cell, STATE_STATUS)
    assert status is not None and status["state"] == "done"
    # The cell's state records why, at which code, and the statuses before and after.
    (entry,) = recomputation_record(store, cell)
    assert (entry["index"], entry["state"], entry["reason"], entry["code_version"]) == (
        1,
        DONE,
        REASON,
        CODE,
    )
    assert entry["plans"] == [
        {"name": "picked", "digest": PICKED.digest, "path_count": PICKED.path_count}
    ]
    assert entry["earlier"]["picked"]["computational"] == raised  # type: ignore[index]
    assert entry["current"]["picked"]["computational"] == 0  # type: ignore[index]
    assert entry["current"]["picked"]["paths"] == PICKED.path_count  # type: ignore[index]
    assert entry["files"][chunk.name] == superseded_name(1, chunk.name)  # type: ignore[index]
    assert entry["escalation"] is None
    (item,) = outcome.cells
    assert item.current == entry["current"] and item.earlier == entry["earlier"]
    assert outcome.path_runs == PICKED.path_count

    # Nothing is left to compute, and the same computation again is refused.
    again = StudyRunner(store, ReferenceResolver, workers=0, piece_paths=2).run(
        [DesignGroup("faults", "Faulty policy", (cell,))], {cell.key: PICKED}
    )
    assert again.throughput.path_runs == 0
    with pytest.raises(RecomputeError, match="already"):
        recompute_cells(
            store,
            [cell],
            {cell.key: (PICKED,)},
            ReferenceResolver,
            reason=REASON,
            code_version=CODE,
            workers=0,
        )


def test_an_interrupted_computation_again_resumes_without_renaming_twice(
    tmp_path: Path,
) -> None:
    store, cell = _cell_and_store(tmp_path)
    prepared = prepare(store, cell, ("picked",), reason=REASON, code_version=CODE)
    assert prepared.index == 1
    (entry,) = recomputation_record(store, cell)
    assert entry["state"] == RUNNING
    assert store.read_state(cell, STATE_STATUS) is None
    with pytest.raises(RecomputeError, match="another reason"):
        prepare(store, cell, ("picked",), reason="other", code_version=CODE)
    outcome = recompute_cells(
        store,
        [cell],
        {cell.key: (PICKED,)},
        ReferenceResolver,
        reason=REASON,
        code_version=CODE,
        workers=2,
        piece_paths=2,
    )
    (item,) = outcome.cells
    assert item.index == 1
    (entry,) = recomputation_record(store, cell)
    assert entry["state"] == DONE
    names = sorted(p.name for p in store.cell_directory(cell).iterdir())
    assert sum(1 for n in names if n.startswith("superseded-1-")) == len(entry["files"])  # type: ignore[arg-type]
    assert not any(n.startswith("superseded-2-") for n in names)
    assert store.read_state(cell, STATE_RECOMPUTATION) is not None


def test_only_finished_cells_with_stored_plans_are_computed_again(tmp_path: Path) -> None:
    store, cell = _cell_and_store(tmp_path)
    with pytest.raises(RecomputeError, match="not stored"):
        prepare(store, cell, ("other",), reason=REASON, code_version=CODE)
    with pytest.raises(RecomputeError, match="reason"):
        prepare(store, cell, ("picked",), reason=" ", code_version=CODE)
    pending = stochastic_cell("buffer", "normal", "full")
    with pytest.raises(RecomputeError, match="not stored"):
        prepare(store, pending, ("picked",), reason=REASON, code_version=CODE)
    with pytest.raises(RecomputeError, match="no cell"):
        recompute_cells(
            store, [], {}, ReferenceResolver, reason=REASON, code_version=CODE, workers=0
        )


# A small study: a sampled variant computed again, a search repeated, both verified ------------


@pytest.fixture(scope="module")
def small_study(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("recompute") / "root"
    execute(StudyStore(ROOT, study_root=root), 2)
    return root


def test_the_verification_compares_cells_and_searches_with_their_current_records(
    small_study: Path, tmp_path: Path
) -> None:
    shutil.copytree(small_study, tmp_path / "root")
    store = StudyStore(ROOT, study_root=tmp_path / "root")
    plan = small_plan()
    variant = plan.group("D").design.cells[1]
    earlier = read_cell_rows(store, variant, ("random.terms", "escalation.terms"))

    outcome = recompute_cells(
        store,
        [variant],
        plan.plans(),
        ResolverFactory(ROOT),
        reason=REASON,
        code_version=CODE,
        workers=0,
    )
    (item,) = outcome.cells
    # At unchanged code the same paths give the same rows, statuses and escalation decision.
    current = read_cell_rows(store, variant, ("random.terms", "escalation.terms"))
    assert summaries_identical(current, earlier)
    assert item.current == item.earlier
    assert item.escalation is not None and item.escalation["same_as_stored"] is True
    names = {p.name for p in store.cell_directory(variant).iterdir()}
    assert {n for n in names if n.endswith(".npy") and n.startswith("superseded-1-")}

    work = plan.searches()[0]
    choice = select_repeats(store, plan.searches(), RepeatSelection(keys=(work.key,)))
    (repeat,) = choice.repeats
    pool = SearchPool(ResolverFactory(ROOT), 0)
    try:
        run_repeat(repeat, store, pool, shock_model(read_parameters(ROOT / PARAMETER_FILE)), "")
    finally:
        pool.close()

    published = tmp_path / "published"
    shutil.copytree(ROOT / "data" / "study" / "dependence", published / "dependence")
    ResultsBuilder(plan, store, ROOT, resamples=50, published=published).build()

    def rebuild(twin: StudyStore) -> None:
        ResultsBuilder(plan, store, ROOT, out=twin, resamples=50, published=published).build()

    verification = verify_reproduction(plan, store, ROOT, rebuild=rebuild, workers=0)
    assert verification.passed, verification.differences
    notes = verification.current_records
    assert any(n.startswith(f"cell {variant.short_hash}: compared with the rows") for n in notes)
    assert any(n.startswith(f"search {work.target.short_hash}: repeated") for n in notes)
    assert "compared with its current record" in verification.statement
    assert verification.as_record()["current_records"] == list(notes)

    # The superseded files are published with the records and restored with them.
    packed = pack_records(plan, store)
    assert packed.cells == len(plan.cells())
    restored = StudyStore(ROOT, study_root=tmp_path / "restored")
    target = tmp_path / "records"
    shutil.copytree(store.public / RECORDS_KIND, target / RECORDS_KIND)
    restore_records(target, restored, inputs=())
    kept = {p.name for p in restored.cell_directory(variant).iterdir()}
    assert {n for n in names if n.startswith("superseded-1-")} <= kept
    assert summaries_identical(
        read_cell_rows(restored, variant, ("random.terms", "escalation.terms")), current
    )


def _payload(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text())["payload"]
    assert isinstance(payload, dict)
    return payload


def test_every_result_resting_on_a_cell_computed_again_says_so(
    small_study: Path, tmp_path: Path
) -> None:
    shutil.copytree(small_study, tmp_path / "root")
    store = StudyStore(ROOT, study_root=tmp_path / "root")
    plan = small_plan()
    variant = plan.group("D").design.cells[1]
    recompute_cells(
        store,
        [variant],
        plan.plans(),
        ResolverFactory(ROOT),
        reason=REASON,
        code_version=CODE,
        workers=0,
    )
    published = tmp_path / "published"
    shutil.copytree(ROOT / "data" / "study" / "dependence", published / "dependence")
    ResultsBuilder(plan, store, ROOT, resamples=50, published=published).build()
    public = store.public

    # The cell's aggregate: computed again, why, at which code, before and after, and the
    # earlier records kept as superseded.
    aggregate = store.read_aggregate(variant)
    assert aggregate is not None
    again = aggregate["computed_again"]
    assert isinstance(again, dict)
    assert again["statement"] == RECOMPUTED_STATEMENT
    assert again["earlier_records"] == "kept as superseded"
    (computation,) = again["computations"]
    assert (computation["reason"], computation["code_version"], computation["index"]) == (
        REASON,
        CODE,
        1,
    )
    assert [p["plan"] for p in computation["plans"]] == ["random.terms", "escalation.terms"]
    before, after = computation["before"], computation["after"]
    assert before["paths"] == after["paths"] > 0
    assert set(before["statuses"]) == set(after["statuses"]) and "failures" in before
    assert computation["superseded_files"]
    assert all(n.startswith("superseded-1-") for n in computation["superseded_files"])
    for cell in plan.cells():
        if cell.key != variant.key:
            assert "computed_again" not in (store.read_aggregate(cell) or {})

    # Every comparison involving it, and no other.
    contrasts = [c for g in plan.groups for c in g.design.contrasts]
    involved = {c.key for c in contrasts if variant.key in (c.base.key, c.other.key)}
    assert involved
    for contrast in contrasts:
        record = _payload(public / "contrast" / f"{short_name(contrast.key)}.json")
        if contrast.key in involved:
            (arm,) = cast(list[dict[str, Any]], record["computed_again"])
            assert arm["cell"] == variant.key and arm["arm"] == "other"
            assert arm["computations"] == again["computations"]
        else:
            assert "computed_again" not in record

    # Its register entries and those of its comparisons, and no other.
    index = _payload(public / "claim_register" / "register.json")
    claims = [
        claim
        for part in index["parts"]  # type: ignore[attr-defined]
        for claim in _payload(public / "claim_register" / f"{part['quantity']}.json")["claims"]  # type: ignore[attr-defined]
    ]
    resting = {variant.key, *involved}
    carrying = [c for c in claims if "computed_again" in c]
    assert carrying and {c["subject"] for c in carrying} == resting
    assert all(c["computed_again"][0]["statement"] == RECOMPUTED_STATEMENT for c in carrying)

    # The contract-term section of the headline, its group summary and the study results.
    terms = _payload(public / "headline" / "headline.json")["contract_terms"]
    assert isinstance(terms, dict)
    (listed,) = terms["cells_computed_again"]
    assert listed["cell"] == variant.key and listed["computations"] == again["computations"]
    rows = [r for r in terms["contrasts"] if r["contrast"] in involved]
    assert rows and all("computed_again" in r for r in rows)
    assert all("computed_again" not in r for r in terms["contrasts"] if r not in rows)
    group = _payload(public / "group_summary" / "terms.json")
    assert [g["cell"] for g in group["computed_again"]] == [variant.key]  # type: ignore[attr-defined]
    assert "computed_again" not in _payload(public / "group_summary" / "flat.json")
    summary = _payload(public / "study_results" / "summary.json")
    (entry,) = cast(list[dict[str, Any]], summary["cells_computed_again"])
    assert entry["cell"] == variant.key and entry["aggregate"] == f"cells/{variant.short_hash}"
