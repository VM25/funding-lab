"""Repetition of stored searches with the full scan, on analytic failure regions stored as a
small study: the selection by lattice-point class, family and listed key, the expected
evaluations, the new records that supersede the earlier ones, resumption, worker-count
independence, and the measured non-monotonicity the results build reports from them.

Regions are defined in whitened coordinates; with the identity covariance and a one-day
ramp the whitened coordinates are the moves themselves. Each region has a failure that is
not monotone along one axis (it fails in a thin shell close to the origin and survives
beyond it) and a half-space failing farther out, which probe and bisect finds when its
audit draws no direction along that axis.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest
from stress_testing import ROOT, hand_record
from typer.testing import CliRunner

from marginbound.cli import app
from marginbound.reporting.manifest import Envelope
from marginbound.reporting.results import ResultsBuilder, repetition_of, repetition_summary
from marginbound.stress.cells import (
    DETERMINISTIC_PATH_ID,
    LatticePoint,
    MarketShock,
    PathRole,
    ReverseTarget,
)
from marginbound.stress.directions import angle_between
from marginbound.stress.reverse import (
    FAILURE_CODE,
    REPEAT_STATEMENTS,
    REVERSE_RECORD_KIND,
    SUPERSEDED_BY,
    SUPERSEDES,
    BatchEvaluator,
    Evaluation,
    Moves,
    PointOutcome,
    PoolEvaluator,
    RepeatReason,
    ReverseError,
    SearchMethod,
    SearchSettings,
    SerialEvaluator,
    ShockModel,
    full_scan_evaluations,
    mark_superseded,
    ray_failures_of,
    repeat_record_name,
    reverse_search,
    search_geometry,
    store_search,
    without_supersession,
)
from marginbound.stress.searching import (
    SKIP_FLAT,
    SKIP_FULL_SCAN,
    PointClass,
    RepeatSelection,
    SearchError,
    SearchFamily,
    current_search,
    repeat_estimate,
    repeat_listing,
    run_repeat,
    run_repeats,
    select_repeats,
    stored_search,
)
from marginbound.stress.storage import ChunkSpan, StudyStore
from marginbound.stress.study import SearchWork, StudyPlan
from marginbound.stress.summary import PathSummary, summarise, summary_array

SOBOL = 4
IDENTITY = tuple(tuple(1.0 if i == j else 0.0 for j in range(4)) for i in range(4))
MODEL = ShockModel(IDENTITY, (0.0, 0.0, 0.0))
RUN_ID = "run"
NUMERICAL_UNMET = 1e-9


@cache
def _summaries() -> tuple[PathSummary, PathSummary, PathSummary]:
    failing = summarise(
        hand_record(fail=True), path_id=DETERMINISTIC_PATH_ID, opening_nav=100.0, beyond_range=None
    )
    surviving = summarise(
        hand_record(fail=False),
        path_id=DETERMINISTIC_PATH_ID,
        opening_nav=100.0,
        beyond_range=None,
    )
    numerical = failing._replace(unmet_amount=NUMERICAL_UNMET, numerical_unmet=1)
    return failing, numerical, surviving


def _fails(numerical: bool = False) -> PointOutcome:
    failing, small, _ = _summaries()
    summary = small if numerical else failing
    return PointOutcome(True, FAILURE_CODE, summary.unmet_amount, summary)


def _survives() -> PointOutcome:
    summary = _summaries()[2]
    return PointOutcome(False, summary.status, summary.unmet_amount, summary)


def _axis(index: int) -> np.ndarray:
    vector = np.zeros(4)
    vector[index] = 1.0
    return vector


@dataclass(frozen=True)
class ShellAndHalfSpace:
    """Fails in the half-space ``u_2 >= level`` (economically significant) and in the shell
    ``low <= |u| <= high`` within ``width`` radians of axis ``axis`` (of numerical scale when
    ``numerical``); along that axis failure is not monotone."""

    axis: int
    low: float
    high: float
    numerical: bool
    level: float = 3.0
    width: float = 0.2

    def __call__(self, moves: Moves, /) -> PointOutcome:
        u = np.array(moves)
        if u[1] >= self.level:
            return _fails()
        radius = float(np.linalg.norm(u))
        if radius == 0.0 or not self.low <= radius <= self.high:
            return _survives()
        if angle_between(u, _axis(self.axis)) <= self.width:
            return _fails(self.numerical)
        return _survives()


@dataclass(frozen=True)
class FlatFailure:
    """Fails everywhere, the flat market included."""

    def __call__(self, moves: Moves, /) -> PointOutcome:
        return _fails()


NUMERICAL_SHELL = ShellAndHalfSpace(axis=0, low=0.15, high=0.3, numerical=True)
ECONOMIC_SHELL = ShellAndHalfSpace(axis=2, low=0.9, high=1.1, numerical=False)


def _target(
    rho: float, k: float, renew: bool, standby: float, policy: str = "waterfall"
) -> ReverseTarget:
    return ReverseTarget("lev14-cash10", LatticePoint(rho, 0.05, k, renew, 1.0), standby, policy, 1)


ZERO_ROLLOVER = _target(0.0, 1.0, True, 5.0)
ZERO_ROLLOVER_FELL_BACK = _target(0.0, 1.0, True, 0.0)
NO_RENEWAL = _target(0.5, 1.0, False, 0.0)
CONTRADICTED = _target(0.5, 0.5, True, 5.0)
FLAT = _target(0.0, 1.0, False, 5.0)
OTHER_POLICY = _target(0.0, 1.0, True, 5.0, "buffer")
REGIONS: dict[str, Evaluation] = {
    ZERO_ROLLOVER.key: NUMERICAL_SHELL,
    ZERO_ROLLOVER_FELL_BACK.key: NUMERICAL_SHELL,
    NO_RENEWAL.key: ECONOMIC_SHELL,
    CONTRADICTED.key: ECONOMIC_SHELL,
    FLAT.key: FlatFailure(),
    OTHER_POLICY.key: NUMERICAL_SHELL,
}
WORKS = tuple(
    SearchWork(t, SOBOL, "frontier", (), t.cell(MarketShock.flat()))
    for t in (ZERO_ROLLOVER, ZERO_ROLLOVER_FELL_BACK, NO_RENEWAL, CONTRADICTED, FLAT, OTHER_POLICY)
)
CLASSES = (PointClass.parse("rho=0,k=1"), PointClass.parse("renew=0,standby=0"))
SELECTION = RepeatSelection("waterfall", CLASSES, None, (CONTRADICTED.short_hash,))


class AnalyticSource:
    """Batch evaluators of the analytic regions, serial or on a pool of workers."""

    def __init__(self, workers: int = 0) -> None:
        self.workers = workers
        self.pools: list[PoolEvaluator] = []

    def evaluator(self, target: ReverseTarget, *, full: bool = False) -> BatchEvaluator:
        region = REGIONS[target.key]
        if self.workers == 0:
            return SerialEvaluator(region)
        pool = PoolEvaluator(region, self.workers)
        self.pools.append(pool)
        return pool

    def close(self) -> None:
        for pool in self.pools:
            pool.close()


def _store_study(root: Path) -> StudyStore:
    """The small stored study: every search by probe and bisect with no audited direction
    (so none falls back), except one audited on every direction, which falls back, and one
    whose flat market fails."""
    store = StudyStore(root, study_root=root / "study")
    geometry = search_geometry(SOBOL)
    for work in WORKS:
        target = work.target
        region = REGIONS[target.key]
        flat = region((0.0, 0.0, 0.0, 0.0))
        assert flat.summary is not None
        store.write_chunk(
            work.flat_cell, PathRole.FINAL, 0, ChunkSpan(0, 1), summary_array([flat.summary])
        )
        audit = geometry.directions.count if target == ZERO_ROLLOVER_FELL_BACK else 0
        result = reverse_search(
            target,
            SerialEvaluator(region),
            MODEL,
            geometry=geometry,
            settings=SearchSettings(audit_directions=audit),
            flat_path=flat,
        )
        store_search(store, result, RUN_ID)
    return store


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("repeat")
    _store_study(root)
    return root


@pytest.fixture
def study(stored: Path, tmp_path: Path) -> StudyStore:
    shutil.copytree(stored / "study", tmp_path / "study")
    return StudyStore(tmp_path, study_root=tmp_path / "study")


def _payload(store: StudyStore, target: ReverseTarget) -> dict[str, object]:
    found = stored_search(store, target)
    assert found is not None
    return dict(found)


def _severity(payload: dict[str, object], name: str = "candidate") -> float | None:
    item = payload.get(name)
    return float(item["severity"]) if isinstance(item, dict) else None


def test_the_stored_fixture_has_the_violations_the_repetition_addresses(
    study: StudyStore,
) -> None:
    earlier = _payload(study, ZERO_ROLLOVER)
    assert earlier["outcome"] == "failure_found"
    severity = _severity(earlier)
    assert severity is not None and 3.0 <= severity <= 3.3
    fell_back = _payload(study, ZERO_ROLLOVER_FELL_BACK)
    method = fell_back["method"]
    assert isinstance(method, dict) and method["fell_back"] is True
    fallback_severity = _severity(fell_back)
    assert fallback_severity is not None and 0.15 <= fallback_severity <= 0.3
    flat = _payload(study, FLAT)
    assert isinstance(flat["method"], dict) and flat["method"]["searched"] is False


def test_selection_by_class_family_and_listed_key(study: StudyStore) -> None:
    choice = select_repeats(study, WORKS, SELECTION)
    assert [(r.key, r.reason, r.listed) for r in choice.repeats] == [
        (ZERO_ROLLOVER.key, RepeatReason.AUDIT_CLASS, False),
        (NO_RENEWAL.key, RepeatReason.AUDIT_CLASS, False),
        (CONTRADICTED.key, RepeatReason.CONTRADICTED, True),
    ]
    assert choice.repeats[0].point_class == CLASSES[0]
    assert choice.repeats[1].point_class == CLASSES[1]
    assert choice.repeats[2].point_class is None
    assert dict(choice.skipped) == {
        ZERO_ROLLOVER_FELL_BACK.key: SKIP_FULL_SCAN,
        FLAT.key: SKIP_FLAT,
    }
    assert choice.done == ()
    inside = RepeatSelection("waterfall", CLASSES, SearchFamily.parse("lev14-cash10:1:4"))
    assert [r.key for r in select_repeats(study, WORKS, inside).repeats] == [
        ZERO_ROLLOVER.key,
        NO_RENEWAL.key,
    ]
    outside = RepeatSelection("waterfall", CLASSES, SearchFamily.parse("lev14-cash10:5:4"))
    assert select_repeats(study, WORKS, outside).repeats == ()
    listed = RepeatSelection(keys=(CONTRADICTED.key,))
    assert [r.reason for r in select_repeats(study, WORKS, listed).repeats] == [
        RepeatReason.CONTRADICTED
    ]
    both = RepeatSelection("waterfall", CLASSES[:1], None, (ZERO_ROLLOVER.short_hash,))
    (repeat,) = select_repeats(study, WORKS, both).repeats
    assert repeat.reason is RepeatReason.AUDIT_CLASS and repeat.listed


def test_invalid_selections_are_refused(study: StudyStore) -> None:
    with pytest.raises(SearchError):
        RepeatSelection(None, CLASSES)
    with pytest.raises(SearchError):
        RepeatSelection("waterfall")
    with pytest.raises(SearchError):
        RepeatSelection(family=SearchFamily("lev14-cash10", 1, 4), keys=("x",))
    with pytest.raises(SearchError):
        PointClass.parse("rho")
    with pytest.raises(SearchError):
        PointClass.parse("speed=1")
    with pytest.raises(SearchError):
        SearchFamily.parse("lev14-cash10:5")
    with pytest.raises(SearchError):
        select_repeats(study, WORKS, RepeatSelection(keys=("0123456789abcdef",)))
    assert PointClass.parse("standby=0, rho=0").text == "rho=0.0,standby=0.0"


def test_full_scan_evaluations_by_formula() -> None:
    none = full_scan_evaluations(28, None, 0)
    assert none.scan_radii == 32 and none.expected == 28 * 32
    assert none.at_most == 28 * (32 + 5) + 6 * (100 + 64) + 2
    found = full_scan_evaluations(28, 0.6, 3)
    assert found.scan_radii == 3
    assert found.expected == 28 * 3 + 3 * 5 + 100 + 64 + 1
    assert full_scan_evaluations(28, 0.25, 1).scan_radii == 1
    with pytest.raises(ReverseError):
        full_scan_evaluations(-1, None, 0)
    with pytest.raises(ReverseError):
        full_scan_evaluations(28, math.inf, 1)


def test_dry_run_lists_the_repeats_with_their_expected_evaluations(study: StudyStore) -> None:
    choice = select_repeats(study, WORKS, SELECTION)
    before = {p.name: p.read_bytes() for p in (study.public / REVERSE_RECORD_KIND).glob("*")}
    listing = repeat_listing(study, WORKS, choice)
    after = {p.name: p.read_bytes() for p in (study.public / REVERSE_RECORD_KIND).glob("*")}
    assert before == after
    rows = {r["search"]: r for r in listing["repeats"]}  # type: ignore[attr-defined]
    assert listing["searches"] == 3
    # The sibling that fell back recorded the shell along the first axis near 0.2.
    assert rows[ZERO_ROLLOVER.key]["scan_radii_expected"] == 1
    # Listed alone, only its own record is evidence: the half-space near 3.
    own = ray_failures_of(_payload(study, CONTRADICTED))
    assert 3.0 <= min(own.values()) <= 3.01
    assert rows[CONTRADICTED.key]["scan_radii_expected"] == math.ceil(
        min(own.values()) / 0.25 - 1e-9
    )
    count = search_geometry(SOBOL).directions.count
    assert (
        rows[CONTRADICTED.key]["at_most_evaluations"]
        == full_scan_evaluations(count, None, 0).at_most
    )
    estimate = repeat_estimate(study, WORKS, choice.repeats[0])
    assert listing["expected_evaluations"] == sum(
        repeat_estimate(study, WORKS, r).expected for r in choice.repeats
    )
    assert estimate.expected < estimate.at_most
    assert listing["by_reason"] == {
        REPEAT_STATEMENTS[RepeatReason.AUDIT_CLASS]: 2,
        REPEAT_STATEMENTS[RepeatReason.CONTRADICTED]: 1,
    }
    assert {s["search"] for s in listing["skipped"]} == {  # type: ignore[attr-defined]
        ZERO_ROLLOVER_FELL_BACK.key,
        FLAT.key,
    }


def test_repeats_supersede_the_earlier_records(study: StudyStore) -> None:
    choice = select_repeats(study, WORKS, SELECTION)
    earlier = {r.key: _payload(study, r.work.target) for r in choice.repeats}
    session = run_repeats(choice.repeats, study, AnalyticSource(), MODEL, RUN_ID, concurrency=2)
    assert sorted(session.completed) == sorted(r.key for r in choice.repeats)
    assert session.evaluations > 0 and not session.stopped
    for repeat in choice.repeats:
        target = repeat.work.target
        marked = _payload(study, target)
        assert without_supersession(marked) == earlier[repeat.key]
        marker = marked[SUPERSEDED_BY]
        assert isinstance(marker, dict)
        assert marker["record"] == f"{REVERSE_RECORD_KIND}/{repeat_record_name(target)}"
        assert marker["reason"] == REPEAT_STATEMENTS[repeat.reason]
        found = current_search(study, target)
        assert found is not None
        current, name = found
        assert name == repeat_record_name(target)
        block = current[SUPERSEDES]
        assert isinstance(block, dict)
        assert block["record"] == f"{REVERSE_RECORD_KIND}/{target.short_hash}"
        assert block["reason"] == REPEAT_STATEMENTS[repeat.reason]
        assert block["earlier"]["severity"] == _severity(earlier[repeat.key])
        method = current["method"]
        assert isinstance(method, dict)
        assert method["requested"] == method["used"] == str(SearchMethod.FULL_SCAN)
        assert current["directions"] == earlier[repeat.key]["directions"]
        severity = _severity(dict(current))
        earlier_severity = _severity(earlier[repeat.key])
        assert severity is not None and earlier_severity is not None
        assert severity < earlier_severity
    zero = current_search(study, ZERO_ROLLOVER)
    assert zero is not None
    candidate = zero[0]["candidate"]
    assert isinstance(candidate, dict) and candidate["numerical_scale"] is True
    assert 0.15 <= candidate["severity"] <= 0.3
    renewal = current_search(study, NO_RENEWAL)
    assert renewal is not None
    economic = renewal[0]["least_severe_economic"]
    assert isinstance(economic, dict) and 0.9 <= economic["severity"] <= 1.1
    untouched = current_search(study, ZERO_ROLLOVER_FELL_BACK)
    assert untouched is not None and untouched[1] == ZERO_ROLLOVER_FELL_BACK.short_hash
    again = select_repeats(study, WORKS, SELECTION)
    assert again.repeats == () and sorted(again.done) == sorted(earlier)


def test_an_interrupted_repetition_is_resumed_without_running_again(study: StudyStore) -> None:
    (repeat,) = select_repeats(study, WORKS, RepeatSelection(keys=(CONTRADICTED.key,))).repeats
    first = run_repeat(repeat, study, AnalyticSource(), MODEL, RUN_ID)
    assert first is not None
    successor = study.record_path(REVERSE_RECORD_KIND, repeat.name)
    text = successor.read_bytes()
    # Undo the marking alone: the state of a session stopped between the two writes.
    marked = _payload(study, CONTRADICTED)
    path = study.record_path(REVERSE_RECORD_KIND, CONTRADICTED.short_hash)
    envelope = json.loads(path.read_text())
    unmarked = Envelope(
        REVERSE_RECORD_KIND,
        envelope["schema_version"],
        envelope["run_id"],
        without_supersession(marked),
    )
    study.write_record(unmarked, CONTRADICTED.short_hash)
    (pending,) = select_repeats(study, WORKS, RepeatSelection(keys=(CONTRADICTED.key,))).repeats
    assert run_repeat(pending, study, AnalyticSource(), MODEL, RUN_ID) is None
    assert successor.read_bytes() == text
    assert _payload(study, CONTRADICTED) == marked


def test_marking_is_idempotent_and_refuses_another_successor(study: StudyStore) -> None:
    path = mark_superseded(study, NO_RENEWAL, "elsewhere", RepeatReason.CONTRADICTED)
    text = path.read_bytes()
    assert mark_superseded(study, NO_RENEWAL, "elsewhere", RepeatReason.CONTRADICTED) == path
    assert path.read_bytes() == text
    with pytest.raises(ReverseError):
        mark_superseded(study, NO_RENEWAL, "another", RepeatReason.CONTRADICTED)
    with pytest.raises(SearchError):
        current_search(study, NO_RENEWAL)
    with pytest.raises(SearchError):
        select_repeats(study, WORKS, SELECTION)


def test_records_do_not_depend_on_the_number_of_workers(stored: Path, tmp_path: Path) -> None:
    texts = []
    for workers, concurrency in ((0, 1), (2, 3)):
        root = tmp_path / f"w{workers}"
        shutil.copytree(stored / "study", root / "study")
        store = StudyStore(root, study_root=root / "study")
        choice = select_repeats(store, WORKS, SELECTION)
        source = AnalyticSource(workers)
        try:
            run_repeats(choice.repeats, store, source, MODEL, RUN_ID, concurrency=concurrency)
        finally:
            source.close()
        texts.append(
            {
                p.name: p.read_bytes()
                for p in sorted((store.public / REVERSE_RECORD_KIND).glob("*.json"))
            }
        )
    assert texts[0] == texts[1]
    assert sum(name.endswith("-full-scan.json") for name in texts[0]) == 3


def test_the_results_build_reports_the_measured_non_monotonicity(study: StudyStore) -> None:
    choice = select_repeats(study, WORKS, SELECTION)
    run_repeats(choice.repeats, study, AnalyticSource(), MODEL, RUN_ID, concurrency=1)
    pairs = []
    for repeat in choice.repeats:
        found = current_search(study, repeat.work.target)
        assert found is not None
        pairs.append((_payload(study, repeat.work.target), found[0]))
    zero = repetition_of(*pairs[0])
    assert zero["reason"] == REPEAT_STATEMENTS[RepeatReason.AUDIT_CLASS]
    least = zero["least_severe"]
    assert isinstance(least, dict) and least["comparison"] == "smaller"
    assert least["difference"] == pytest.approx(least["earlier"] - least["current"])
    economic = zero["least_severe_economic"]
    assert isinstance(economic, dict)
    assert economic["comparison"] == "found only by probe and bisect"
    summary = repetition_summary(pairs)
    assert summary["searches_repeated"] == 3
    table = {
        (row["selection"], json.dumps(row["lattice_point_class"], sort_keys=True)): row
        for row in summary["non_monotonicity"]  # type: ignore[attr-defined]
    }
    numerical_class = table[("lattice-point class", json.dumps({"k": 1.0, "rho": 0.0}))]
    assert numerical_class["repeated"] == 1
    assert numerical_class["numerical_scale"]["searches"] == 1
    assert numerical_class["numerical_scale"]["smaller"] == 1
    assert numerical_class["economic"]["found_only_by_probe_and_bisect"] == 1
    renewal_class = table[
        ("lattice-point class", json.dumps({"renew": 0.0, "standby": 0.0}, sort_keys=True))
    ]
    assert renewal_class["economic"]["smaller"] == 1
    difference = renewal_class["economic"]["difference_where_smaller"]
    assert difference["count"] == 1 and 1.9 <= difference["largest"] <= 2.4
    assert difference["median"] == difference["largest"]
    listed = table[("listed as contradicted by an evaluation", "null")]
    assert listed["repeated"] == 1 and listed["economic"]["smaller_found_by_full_scan"] == 1


def test_the_command_checks_its_selection_before_running() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["stress", "repeat", "--class", "rho=0,k=1"])
    assert result.exit_code == 1 and "names its policy" in result.output
    result = runner.invoke(app, ["stress", "repeat", "--policy", "waterfall", "--class", "x"])
    assert result.exit_code == 1 and "name=value" in result.output
    assert runner.invoke(app, ["stress", "repeat", "--help"]).exit_code == 0


def test_the_build_uses_current_results_and_keeps_the_audit_as_audited(
    study: StudyStore,
) -> None:
    plan = cast(StudyPlan, SimpleNamespace(searches=lambda: WORKS, plans=lambda: {}))
    builder = ResultsBuilder(plan, study, ROOT)
    _, _, before = builder.search_sources()
    choice = select_repeats(study, WORKS, SELECTION)
    run_repeats(choice.repeats, study, AnalyticSource(), MODEL, RUN_ID, concurrency=1)
    builder = ResultsBuilder(plan, study, ROOT)
    sources, _, after = builder.search_sources()
    assert before.value is not None and after.value is not None
    assert after.value["audit"] == before.value["audit"]
    assert after.value["fell_back"] == before.value["fell_back"] == 1
    assert after.value["concentration"] == before.value["concentration"]
    repetition = after.value["repetition"]
    assert isinstance(repetition, dict) and repetition["searches_repeated"] == 3
    by_key = {s.target.key: s for s in sources}
    for repeat in choice.repeats:
        source = by_key[repeat.key]
        assert source.record_name == repeat.name
        assert source.record is not None and source.repetition is not None
        assert source.record["method"]["used"] == str(SearchMethod.FULL_SCAN)  # type: ignore[index]
        assert source.repetition["supersedes"] == (
            f"{REVERSE_RECORD_KIND}/{repeat.work.target.short_hash}"
        )
    kept = by_key[ZERO_ROLLOVER_FELL_BACK.key]
    assert kept.repetition is None and kept.record_name == ZERO_ROLLOVER_FELL_BACK.short_hash
    assert set(builder.superseded_payloads) == {r.key for r in choice.repeats}
    for key, payload in builder.search_payloads.items():
        if key in builder.superseded_payloads:
            assert SUPERSEDES in payload
    pooled = json.loads((study.public / "reverse_audit" / "pooled.json").read_text())
    assert pooled["payload"]["repetition"]["searches_repeated"] == 3
