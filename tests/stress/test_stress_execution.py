"""Execution of a small study plan through every stage: the runner groups, the searches,
the computing guard, a stop and a resumption, worker-count invariance, the results and the
claim register, and the sample-based verification."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import hashlib
import json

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
from marginbound.stress.reproduction import (
    SAMPLE_KIND,
    STATEMENT,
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
    summary = ResultsBuilder(plan, finished, ROOT, resamples=50).build()
    assert summary.register.is_file() and summary.not_finished == 0
    coverage = summary.coverage
    assert coverage["least_severe_shock"]["reported"] >= 2
    assert sum(coverage["contract_term_effect"].values()) >= 1
    assert coverage["exposure"] == {
        "reported": 0,
        "NOT VERIFIED": 0,
        "not_computed": 0,
        "unconverged": 0,
        "not_computed_by_design": 0,
    }
    register = json.loads(summary.register.read_text())["payload"]
    assert "exposure" in register["reasons"]
    first = {p.name: p.read_bytes() for p in (finished.public / "cells").glob("*.json")}
    ResultsBuilder(plan, finished, ROOT, resamples=50).build()
    again = {p.name: p.read_bytes() for p in (finished.public / "cells").glob("*.json")}
    assert first == again and len(first) == len(plan.cells())

    def rebuild(twin: StudyStore) -> None:
        ResultsBuilder(plan, finished, ROOT, out=twin, resamples=50).build()

    verification = verify_reproduction(plan, finished, ROOT, rebuild=rebuild, workers=0)
    assert verification.passed, verification.differences
    assert verification.paths == 96 and verification.paths_identical == 96
    assert verification.searches == 2 and verification.searches_identical == 2
    assert verification.rebuilt_files == verification.rebuilt_identical > 0
    assert verification.statement == STATEMENT and "not a full computational" in STATEMENT
    assert store_sample(finished, plan).plan == plan.digest


def test_incomplete_results_are_refused_or_entered_as_not_computed(tmp_path: Path) -> None:
    store = StudyStore(ROOT, study_root=tmp_path / "empty")
    plan = small_plan()
    with pytest.raises(ResultsError):
        ResultsBuilder(plan, store, ROOT, resamples=50).build()
    summary = ResultsBuilder(plan, store, ROOT, resamples=50, allow_incomplete=True).build()
    assert summary.not_finished == len(plan.cells()) + len(plan.searches()) + 1
    register = json.loads(summary.register.read_text())["payload"]
    reasons = {c["reason"] for c in register["claims"] if c["status"] == "not_computed"}
    assert any(r and r.startswith("not finished") for r in reasons)
