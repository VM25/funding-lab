"""Execution of a small study plan through every stage: the runner groups, the searches,
the computing guard, a stop and a resumption, worker-count invariance, the results and the
claim register, and the sample-based verification."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import hashlib
import json
import shutil

import pytest
from stress_testing import ROOT, lattice

from marginbound.reporting.results import ResultsBuilder, ResultsError
from marginbound.stress.cells import (
    REFERENCE_CONFIGURATION,
    Cell,
    Contrast,
    DesignGroup,
    Factor,
    FundingRegimeRef,
    LatticePoint,
    MarketShock,
    ReverseTarget,
)
from marginbound.stress.design import ResiliencePoint
from marginbound.stress.execution import (
    GUARD_KIND,
    PLAN_KIND,
    PLAN_RECORD,
    StudyExecution,
    StudyRunError,
)
from marginbound.stress.publish import (
    EXCLUDED_FOLDERS,
    INPUT_RECORDS,
    PUBLICATION_KIND,
    RECORDS_KIND,
    check_publication,
    compare_trees,
    json_files,
    pack_records,
    restore_records,
    write_publication,
)
from marginbound.stress.reproduction import (
    ABSOLUTE_TOLERANCE,
    BIT_FOR_BIT,
    RELATIVE_TOLERANCE,
    SAMPLE_KIND,
    STATEMENT,
    WITHIN_TOLERANCE,
    Platform,
    ReproductionError,
    record_platform,
    store_sample,
    verify_reproduction,
)
from marginbound.stress.runner import PlanSpec
from marginbound.stress.sampling import block_plan
from marginbound.stress.storage import StudyStore
from marginbound.stress.study import SearchWork, StudyGroup, StudyPlan, StudyScale
from marginbound.stress.targeted import RandomDesign, RandomPlan, sampled_arm_plans

CHECKSUM = hashlib.sha256(b"design document").hexdigest()
VOLATILE = ("timing.state.json", "progress.json")
VOLATILE_KINDS = ("study_run", "run_manifest", GUARD_KIND, "reverse_timing")


def small_plan() -> StudyPlan:
    """A plan with one group of each kind of work: flat cells, a resilience cell under two
    policies on three seed blocks, two searches, and a sampled contract-term variant with
    its escalation."""
    severe = LatticePoint.named(lattice(), "severe")
    point = ResiliencePoint(REFERENCE_CONFIGURATION, "severe", "rate_stressed")
    waterfall, buffer = point.cell("waterfall"), point.cell("buffer")
    targets = (
        ReverseTarget(REFERENCE_CONFIGURATION, severe, 5.0, "waterfall", 5),
        ReverseTarget(REFERENCE_CONFIGURATION, severe, 5.0, "buffer", 5),
    )
    flat = MarketShock.flat()
    flat_cells = (
        *(t.cell(flat) for t in targets),
        Cell(REFERENCE_CONFIGURATION, FundingRegimeRef("severe"), 5.0, "waterfall", shock=flat),
    )
    searches = (
        SearchWork(targets[0], 4, "named", (), targets[0].cell(flat)),
        SearchWork(targets[1], 4, "named", (targets[0].key,), targets[1].cell(flat)),
    )
    principal = block_plan((8, 4, 4))
    resilience_plans: dict[str, tuple[PlanSpec, ...]] = {
        waterfall.key: (principal,),
        buffer.key: (principal,),
    }
    variant = waterfall.but(standby_limit=0.0)
    source = RandomPlan(RandomDesign("terms", 4, escalate=True), waterfall)
    term_plans = dict(sampled_arm_plans(source, ((waterfall, variant),)))
    groups = (
        StudyGroup("A", "flat", "Flat market", DesignGroup("flat", "Flat market", flat_cells)),
        StudyGroup(
            "C",
            "resilience",
            "Resilience",
            DesignGroup(
                "resilience",
                "Resilience",
                (waterfall, buffer),
                contrasts=(Contrast(Factor.POLICY, waterfall, buffer),),
            ),
            resilience_plans,
        ),
        StudyGroup(
            "B",
            "reverse",
            "Reverse stress",
            DesignGroup("reverse", "Reverse stress", targets=targets),
            searches=searches,
        ),
        StudyGroup(
            "D",
            "terms",
            "Contract terms",
            DesignGroup(
                "terms",
                "Contract terms",
                (waterfall, variant),
                contrasts=(Contrast(Factor.CONTRACT_TERM, waterfall, variant),),
            ),
            term_plans,
        ),
    )
    return StudyPlan(groups, StudyScale(path_fraction=0.5, path_floor=4))


def results_files(store: StudyStore) -> dict[str, bytes]:
    """Every stored result, without timing, progress and session records."""
    out: dict[str, bytes] = {}
    for base, label in ((store.local, "local"), (store.public, "public")):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.name in VOLATILE:
                continue
            relative = path.relative_to(base)
            if any(part in VOLATILE_KINDS for part in relative.parts):
                continue
            out[f"{label}/{relative.as_posix()}"] = path.read_bytes()
    return out


def execute(store: StudyStore, workers: int) -> StudyExecution:
    execution = StudyExecution(small_plan(), store, ROOT, CHECKSUM, workers=workers)
    execution.execute()
    return execution


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> StudyStore:
    store = StudyStore(ROOT, study_root=tmp_path_factory.mktemp("study") / "root")
    execution = execute(store, 2)
    assert execution.decision is None
    return store


def test_every_group_runs_and_records_the_plan(finished: StudyStore) -> None:
    plan = small_plan()
    assert finished.read_record(PLAN_KIND, PLAN_RECORD) is not None
    assert finished.read_record(SAMPLE_KIND, "sample") is not None
    for work in plan.searches():
        assert finished.read_record("reverse", work.target.short_hash) is not None
    progress = finished.read_progress()
    assert progress is not None and progress.state == "finished"
    assert {g.id for g in progress.groups} == {"flat", "resilience", "reverse", "terms"}
    assert all(g.status == "done" for g in progress.groups)
    manifests = list((finished.public / "run_manifest").glob("*.json"))
    assert manifests
    text = manifests[0].read_text()
    assert CHECKSUM in text and "design document" not in text
    escalation = finished.read_state(small_plan().group("D").design.cells[1], "escalation.terms")
    assert escalation is not None and isinstance(escalation["escalate"], bool)


def test_stop_resume_and_worker_count_give_identical_results(
    finished: StudyStore, tmp_path: Path
) -> None:
    store = StudyStore(ROOT, study_root=tmp_path / "resumed")
    stopped = StudyExecution(small_plan(), store, ROOT, CHECKSUM, workers=0, stop_after_seconds=1.0)
    outcome = stopped.execute()
    assert not outcome.finished and not outcome.stopped_by_guard
    assert results_files(store) != results_files(finished)
    execute(store, 0)
    assert results_files(store) == results_files(finished)


def test_guard_stops_the_run_and_records_the_rates(finished: StudyStore, tmp_path: Path) -> None:
    store = StudyStore(ROOT, study_root=tmp_path / "guarded")
    guarded = StudyExecution(
        small_plan(),
        store,
        ROOT,
        CHECKSUM,
        workers=2,
        guard_measure_seconds=0.5,
        guard_limit_seconds=1e-3,
    )
    outcome = guarded.execute()
    assert outcome.stopped_by_guard and not outcome.finished
    decision = outcome.guard
    assert decision is not None and decision.stopped
    assert decision.projection.total_seconds > 1e-3
    assert "stops at the next checkpoint" in decision.message
    records = list((store.local / "records" / GUARD_KIND).glob("*.json"))
    assert len(records) == 1
    payload = json.loads(records[0].read_text())["payload"]
    assert payload["stopped"] is True and "runner_seconds_per_path" in payload["rates"]
    progress = store.read_progress()
    assert progress is not None and progress.state == "idle"
    execute(store, 2)
    assert results_files(store) == results_files(finished)


def test_another_plan_is_refused(finished: StudyStore) -> None:
    other = StudyPlan(small_plan().groups[:2], StudyScale())
    with pytest.raises(StudyRunError):
        StudyExecution(other, finished, ROOT, CHECKSUM, workers=0).execute()
    with pytest.raises(StudyRunError):
        StudyExecution(small_plan(), finished, ROOT, "not a checksum", workers=0)


def test_results_register_and_sample_based_verification(
    finished: StudyStore, tmp_path: Path
) -> None:
    plan = small_plan()
    published = tmp_path / "published"
    shutil.copytree(ROOT / "data" / "study" / "dependence", published / "dependence")
    summary = ResultsBuilder(plan, finished, ROOT, resamples=50, published=published).build()
    assert summary.register.is_file() and summary.not_finished == 0
    coverage = summary.coverage
    assert coverage["least_severe_shock"]["reported"] >= 2
    assert sum(coverage["contract_term_effect"].values()) >= 1
    assert coverage["exposure"] == {
        "reported": 0,
        "NOT VERIFIED": 0,
        "not_computed": 0,
        "unconverged": 0,
        "not_applicable": 0,
        "not_computed_by_design": 0,
    }
    register = json.loads(summary.register.read_text())["payload"]
    assert "exposure" in register["reasons"]
    headline = json.loads((finished.public / "headline" / "headline.json").read_text())
    assert headline["kind"] == "headline" and headline["schema_version"] == 2
    assert json.loads(summary.register.read_text())["schema_version"] == 4
    assert len(_register_claims(summary.register)) == register["claims"]
    terms = json.loads((finished.public / "group_summary" / "terms.json").read_text())
    assert terms["payload"]["exact_tests"]["adjustment"] == "holm"
    first = {p.name: p.read_bytes() for p in (finished.public / "cells").glob("*.json")}
    ResultsBuilder(plan, finished, ROOT, resamples=50, published=published).build()
    again = {p.name: p.read_bytes() for p in (finished.public / "cells").glob("*.json")}
    assert first == again and len(first) == len(plan.cells())

    def rebuild(twin: StudyStore) -> None:
        ResultsBuilder(plan, finished, ROOT, out=twin, resamples=50, published=published).build()

    sample = store_sample(finished, plan)
    assert sample.plan == plan.digest and sample.platform == Platform.current()
    verification = verify_reproduction(plan, finished, ROOT, rebuild=rebuild, workers=0)
    assert verification.passed, verification.differences
    assert verification.paths == 96 and verification.paths_matching == 96
    assert verification.searches == 2 and verification.searches_matching == 2
    assert verification.rebuilt_files == verification.rebuilt_matching > 0
    assert verification.bit_for_bit and verification.comparison == BIT_FOR_BIT
    assert verification.reference_platform == Platform.current()
    assert verification.statement.startswith(STATEMENT)
    assert "not a full computational" in STATEMENT
    assert "compared bit for bit" in verification.statement
    record = verification.as_record()
    assert record["tolerance"] is None and record["platform"] == Platform.current().as_record()

    elsewhere = Platform("OtherSystem", "otherarch")
    other = verify_reproduction(plan, finished, ROOT, rebuild=rebuild, workers=0, current=elsewhere)
    assert other.passed, other.differences
    assert other.paths_matching == 96 and other.searches_matching == 2
    assert not other.bit_for_bit and other.comparison == WITHIN_TOLERANCE
    assert "bit-for-bit agreement is defined for the reference platform only" in other.statement
    assert f"not on the reference platform {Platform.current().text}" in other.statement
    assert other.as_record()["tolerance"] == {
        "relative": RELATIVE_TOLERANCE,
        "absolute": ABSOLUTE_TOLERANCE,
    }
    with pytest.raises(ReproductionError):
        record_platform(finished, elsewhere)


def test_incomplete_results_are_refused_or_entered_as_not_computed(tmp_path: Path) -> None:
    store = StudyStore(ROOT, study_root=tmp_path / "empty")
    plan = small_plan()
    with pytest.raises(ResultsError):
        ResultsBuilder(plan, store, ROOT, resamples=50).build()
    summary = ResultsBuilder(plan, store, ROOT, resamples=50, allow_incomplete=True).build()
    assert summary.not_finished == len(plan.cells()) + len(plan.searches()) + 1
    claims = _register_claims(summary.register)
    reasons = {c["reason"] for c in claims if c["status"] == "not_computed"}
    assert any(isinstance(r, str) and r.startswith("not finished") for r in reasons)


def _register_claims(index: Path) -> list[dict[str, object]]:
    """Every claim of a stored register, from its index and its records by quantity."""
    payload = json.loads(index.read_text())["payload"]
    claims: list[dict[str, object]] = []
    for part in payload["parts"]:
        stored = json.loads((index.parent / f"{part['quantity']}.json").read_text())["payload"]
        assert len(stored["claims"]) == part["claims"]
        claims += stored["claims"]
    assert len(claims) == payload["claims"]
    return claims


def test_results_rebuilt_from_the_published_records_alone(
    finished: StudyStore, tmp_path: Path
) -> None:
    plan = small_plan()
    published = tmp_path / "published"
    shutil.copytree(ROOT / "data" / "study" / "dependence", published / "dependence")
    ResultsBuilder(plan, finished, ROOT, resamples=50, published=published).build()
    packed = pack_records(plan, finished)
    assert packed.cells == len(plan.cells()) and packed.rows > 0
    for kind in INPUT_RECORDS:
        source = finished.public / kind
        if source.is_dir():
            shutil.copytree(source, published / kind)
    shutil.copytree(finished.public / RECORDS_KIND, published / RECORDS_KIND)
    rebuilt = StudyStore(ROOT, study_root=tmp_path / "rebuilt")
    restore_records(published, rebuilt)
    inputs = json_files(rebuilt.public)
    ResultsBuilder(plan, rebuilt, ROOT, resamples=50, published=published).build()
    written = json_files(rebuilt.public) - inputs
    assert "claim_register/register.json" in written
    assert "headline/headline.json" in written
    same, differing = compare_trees(finished.public, rebuilt.public, written)
    assert differing == [] and same == len(written)


def test_the_published_set_alone_verifies_the_sample_and_every_published_result(
    finished: StudyStore, tmp_path: Path
) -> None:
    plan = small_plan()
    root = tmp_path / "work"
    shutil.copytree(finished.local.parent, root)
    store = StudyStore(ROOT, study_root=root)
    shutil.copytree(ROOT / "data" / "study" / "dependence", store.public / "dependence")
    ResultsBuilder(plan, store, ROOT, resamples=50, published=store.public).build()
    pack_records(plan, store)
    publication = write_publication(store.public)
    assert (store.public / "cells").is_dir()
    assert not any(path.startswith("cells/") for path in publication.paths())
    # A clean copy holding only the published set, without the per-cell aggregates.
    clean = tmp_path / "clean" / "study"
    for name in (*publication.paths(), f"{PUBLICATION_KIND}/manifest.json"):
        (clean / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(store.public / name, clean / name)
    assert check_publication(clean).passed and not (clean / "cells").exists()
    restored = StudyStore(ROOT, study_root=tmp_path / "restored")
    restore_records(clean, restored)

    def rebuild(twin: StudyStore) -> None:
        ResultsBuilder(plan, restored, ROOT, out=twin, resamples=50, published=clean).build()

    verification = verify_reproduction(
        plan,
        restored,
        ROOT,
        rebuild=rebuild,
        workers=0,
        results=clean,
        not_published=tuple(EXCLUDED_FOLDERS),
    )
    assert verification.passed, verification.differences
    assert verification.paths_matching == 96 and verification.searches_matching == 2
    assert verification.rebuilt_not_published == len(plan.cells())
    assert verification.rebuilt_files == verification.rebuilt_matching > 0
    assert verification.as_record()["rebuilt_not_published"] == len(plan.cells())
    # Every published result is among those compared; an unpublished aggregate is only
    # counted when its folder is declared unpublished.
    strict = verify_reproduction(plan, restored, ROOT, rebuild=rebuild, workers=0, results=clean)
    assert not strict.passed
    assert all(d.startswith("rebuilt file cells/") for d in strict.differences)
