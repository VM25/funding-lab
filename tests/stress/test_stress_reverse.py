"""Reverse-stress search on analytic failure regions: the specified full scan, and the
behaviour shared by both methods.

Regions are defined in whitened coordinates; with the identity covariance and a one-day
ramp the whitened coordinates are the moves themselves. Every reported severity is checked
against the true least severity of its region: never below it (a reported failure fails),
and above it by no more than the radial resolution plus the stated overstatement bound.
"""

from __future__ import annotations

import math
import multiprocessing.context
from dataclasses import dataclass
from functools import cache
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from marginbound.reporting.manifest import Envelope
from marginbound.stress import reverse as reverse_module
from marginbound.stress.cells import LatticePoint, ReverseTarget
from marginbound.stress.directions import Whitening, angle_between
from marginbound.stress.reverse import (
    AUDIT_DIRECTIONS,
    MAX_RESTARTS,
    RADIAL_RESOLUTION,
    REFINEMENT_EVALUATIONS,
    REVERSE_RECORD_KIND,
    REVERSE_SCHEMA_VERSION,
    SCAN_STEP,
    SEARCH_RADIUS,
    UNCONVERGED_STATEMENT,
    VERIFICATION_FRACTION,
    VERIFICATION_POINTS,
    Convergence,
    Moves,
    Outcome,
    Phase,
    PointOutcome,
    PoolEvaluator,
    ReverseError,
    ReverseResult,
    SearchGeometry,
    SearchMethod,
    SearchSettings,
    SearchStatus,
    SerialEvaluator,
    ShockModel,
    reverse_search,
    search_geometry,
    store_search,
)
from marginbound.stress.storage import StudyStore

IDENTITY = tuple(tuple(1.0 if i == j else 0.0 for j in range(4)) for i in range(4))
FLAT_LOADINGS = (0.0, 0.0, 0.0)
E1 = np.array([1.0, 0.0, 0.0, 0.0])
TARGET = ReverseTarget("lev14-cash10", LatticePoint(1.0, 0.05, 1.0, True, 1.0), 5.0, "waterfall", 1)
CORRELATED = (
    (1.0, 0.0, 0.0, 1.3e-3),
    (0.0, 1.0, 0.0, -1.0e-4),
    (0.0, 0.0, 1.0, -4.8e-4),
    (1.3e-3, -1.0e-4, -4.8e-4, 1.6e-4),
)


@cache
def geometry() -> SearchGeometry:
    return search_geometry()


def identity_model() -> ShockModel:
    return ShockModel(IDENTITY, FLAT_LOADINGS)


def unit(values: tuple[float, ...]) -> np.ndarray:
    vector = np.array(values, dtype=np.float64)
    return vector / np.linalg.norm(vector)


def outcome(fails: bool) -> PointOutcome:
    return PointOutcome.failure() if fails else PointOutcome.survival()


@dataclass(frozen=True)
class HalfSpace:
    """Fails where ``normal . u >= level``; least severity ``level``."""

    normal: tuple[float, ...]
    level: float

    def __call__(self, moves: Moves, /) -> PointOutcome:
        return outcome(float(np.dot(unit(self.normal), moves)) >= self.level)


@dataclass(frozen=True)
class MovesHalfSpace:
    """Fails where ``a . moves >= level`` in moves; least severity
    ``level / |S a|`` under the whitening ``S``."""

    a: tuple[float, ...]
    level: float

    def __call__(self, moves: Moves, /) -> PointOutcome:
        return outcome(float(np.dot(self.a, moves)) >= self.level)


@dataclass(frozen=True)
class Ball:
    """Fails inside the ball of ``radius`` around ``distance`` times ``direction``; least
    severity ``distance - radius``."""

    direction: tuple[float, ...]
    distance: float
    radius: float

    def __call__(self, moves: Moves, /) -> PointOutcome:
        centre = self.distance * unit(self.direction)
        return outcome(float(np.linalg.norm(np.array(moves) - centre)) <= self.radius)


@dataclass(frozen=True)
class NarrowSlab:
    """Fails where ``low <= u_1 <= high`` within ``max_angle`` of the first axis: a failure
    interval of width ``high - low`` along the axis."""

    low: float
    high: float
    max_angle: float

    def __call__(self, moves: Moves, /) -> PointOutcome:
        u = np.array(moves)
        if not np.any(u):
            return outcome(False)
        inside = self.low <= u[0] <= self.high and angle_between(u, E1) <= self.max_angle
        return outcome(inside)


@dataclass(frozen=True)
class Never:
    """Never fails."""

    def __call__(self, moves: Moves, /) -> PointOutcome:
        return outcome(False)


@dataclass(frozen=True)
class Always:
    """Fails everywhere, the flat market included."""

    def __call__(self, moves: Moves, /) -> PointOutcome:
        return PointOutcome.failure(2.5)


@dataclass(frozen=True)
class HiddenShell:
    """The half-space ``u_1 >= 4`` and a shell ``low < |u| < high`` on the directions at an
    angle between ``inner`` and ``outer`` from the first axis. No scan radius lies in the
    shell and no scanned direction meets it before the half-space, so only the verification
    cone around the first axis can find it."""

    low: float
    high: float
    inner: float
    outer: float

    def __call__(self, moves: Moves, /) -> PointOutcome:
        u = np.array(moves)
        if u[0] >= 4.0:
            return outcome(True)
        radius = float(np.linalg.norm(u))
        if not self.low < radius < self.high:
            return outcome(False)
        return outcome(self.inner <= angle_between(u, E1) <= self.outer)


def search(evaluation: object, **settings: object) -> ReverseResult:
    return reverse_search(
        TARGET,
        SerialEvaluator(evaluation),  # type: ignore[arg-type]
        identity_model(),
        geometry=geometry(),
        settings=SearchSettings(**settings),  # type: ignore[arg-type]
    )


def scan(evaluation: object, **settings: object) -> ReverseResult:
    """A search by the full scan."""
    return search(evaluation, method=SearchMethod.FULL_SCAN, **settings)


def assert_within_resolution(result: ReverseResult, least: float) -> None:
    """The reported severity is a failure and overstates the least severity by at most the
    radial resolution plus the angular overstatement bound."""
    assert result.candidate is not None
    severity = result.candidate.severity
    bound = result.overstatement_bound
    assert bound is not None
    assert least - 1e-12 <= severity <= least + RADIAL_RESOLUTION + bound


def test_settings_are_the_specified_ones() -> None:
    settings = SearchSettings()
    assert (settings.radius, settings.scan_step, settings.radial_resolution) == (8.0, 0.25, 0.01)
    assert (SEARCH_RADIUS, SCAN_STEP, RADIAL_RESOLUTION) == (8.0, 0.25, 0.01)
    assert (settings.verification_points, settings.verification_fraction) == (64, 0.98)
    assert (VERIFICATION_POINTS, VERIFICATION_FRACTION, MAX_RESTARTS) == (64, 0.98, 5)
    assert settings.max_restarts == 5
    assert settings.scan_steps == 32
    assert settings.method is SearchMethod.PROBE_BISECT
    assert settings.refinement_evaluations == REFINEMENT_EVALUATIONS == 100
    assert settings.audit_directions == AUDIT_DIRECTIONS == 8
    with pytest.raises(ReverseError):
        SearchSettings(radius=8.1)
    with pytest.raises(ReverseError):
        SearchSettings(radial_resolution=0.5)


def test_half_space() -> None:
    region = HalfSpace((0.3, -0.5, 0.2, 0.8), 3.0)
    result = scan(region)
    assert result.status is SearchStatus.COMPUTED
    assert result.outcome is Outcome.FAILURE_FOUND
    assert result.method is SearchMethod.FULL_SCAN and result.audit is None
    assert result.statement == (
        "least-severe failure found by this search at the stated resolution"
    )
    assert_within_resolution(result, 3.0)
    assert result.convergence is Convergence.CONVERGED and result.converged
    assert result.restarts == 0
    assert result.candidate is not None and result.candidate.fails
    assert angle_between(np.array(result.candidate.whitened), unit(region.normal)) < 0.1
    # Scanned to the first failing radius, 3.25, over every direction, and no further.
    assert result.first_failing_step == 13
    assert result.requested[str(Phase.ORIGIN)] == 1
    assert result.requested[str(Phase.SCAN)] == 13 * 1048
    assert result.directions_failing_at_first_step >= 1
    assert result.replays and result.replays[0].fails and result.replays[0].identical
    assert not result.flat_path_failure


def test_half_space_in_correlated_coordinates_with_a_five_day_ramp() -> None:
    a = (0.0, 0.0, 0.0, 1.0)
    level = 0.08
    model = ShockModel(CORRELATED, FLAT_LOADINGS)
    whitening = Whitening(np.array(CORRELATED), 5)
    least = level / float(np.linalg.norm(whitening.root @ np.array(a)))
    target = ReverseTarget(TARGET.configuration, TARGET.funding, 5.0, "waterfall", 5)
    for method in SearchMethod:
        result = reverse_search(
            target,
            SerialEvaluator(MovesHalfSpace(a, level)),
            model,
            geometry=geometry(),
            settings=SearchSettings(method=method),
        )
        assert_within_resolution(result, least)
        assert not result.fell_back
    assert result.candidate is not None
    assert result.candidate.moves[3] >= level
    assert whitening.severity(np.array(result.candidate.moves)) == pytest.approx(
        result.candidate.severity, rel=1e-12
    )


def test_failing_ball_offset_from_the_origin_by_the_full_scan() -> None:
    region = Ball((-1.0, 2.0, 0.5, 1.0), 4.0, 1.0)
    result = scan(region)
    assert_within_resolution(result, 3.0)
    assert result.converged
    assert result.candidate is not None
    assert angle_between(np.array(result.candidate.whitened), unit(region.direction)) < 0.1


def test_thin_slab_narrower_than_the_scan_step_can_be_missed() -> None:
    region = NarrowSlab(3.30, 3.40, 0.02)
    # The region exists: a point on the first axis inside the slab fails.
    assert region((3.35, 0.0, 0.0, 0.0)).fails
    # Only the first axis among the searched directions meets it.
    angles = [angle_between(v, E1) for v in geometry().directions.vectors]
    assert sum(angle <= region.max_angle for angle in angles) == 1
    result = scan(region)
    assert result.outcome is Outcome.NO_FAILURE_FOUND
    assert result.statement == (
        "no failure found within the searched ball at the stated resolution"
    )
    assert result.candidate is None
    assert result.convergence is Convergence.NOT_APPLICABLE
    payload = result.payload()
    resolution = payload["resolution"]
    assert isinstance(resolution, dict)
    assert resolution["radial_limitation"] == (
        "a failure interval narrower than 0.25 along a direction can be missed"
    )
    # A slab as thin but wide enough to cross other searched directions is found.
    wide = scan(NarrowSlab(3.30, 3.40, 1.0))
    assert wide.outcome is Outcome.FAILURE_FOUND
    assert wide.candidate is not None and wide.candidate.fails


def test_empty_region_by_the_full_scan() -> None:
    result = scan(Never())
    assert result.outcome is Outcome.NO_FAILURE_FOUND
    assert result.candidate is None
    assert result.requested == {str(Phase.ORIGIN): 1, str(Phase.SCAN): 32 * 1048}
    assert result.engine_runs == 1 + 32 * 1048
    assert result.replays == ()
    assert result.verification == ()
    assert result.directions_failing_within_radius == 0
    payload = result.payload()
    assert payload["candidate"] is None
    assert payload["least_severe_statement"] is False
    assert payload["first_failing_step"] is None


def test_flat_market_failure() -> None:
    for method in SearchMethod:
        result = search(Always(), method=method)
        assert result.flat_path_failure and result.outcome is Outcome.FLAT_PATH_FAILURE
        assert result.statement == "failure on the flat market path; severity zero"
        assert result.severity == 0.0
        assert result.first_failing_step == 0
        assert result.directions_failing_at_first_step == 1048
        assert result.directions_failing_within_radius == 1048
        assert result.payload()["share_failing_within_radius"] == 1.0
        assert result.converged and result.searched
        # Nothing beyond the origin is evaluated: no audit, refinement or verification.
        assert result.requested == {str(Phase.ORIGIN): 1, str(Phase.REPLAY): 1}
        assert result.engine_runs == 2
        assert result.verification == () and result.audit is None
        assert result.replays[0].fails and result.replays[0].identical
        assert result.overstatement_bound == 0.0


@pytest.mark.parametrize("method", list(SearchMethod))
def test_verification_replaces_a_candidate_when_a_closer_failure_exists(
    method: SearchMethod,
) -> None:
    angle = geometry().resolution.angle
    region = HiddenShell(3.76, 3.985, 0.3 * angle, 0.8 * angle)
    result = search(region, method=method)
    # The shell lies between grid radii and off every searched direction: neither the
    # probe nor the audit meets it.
    assert not result.fell_back
    first = result.verification[0]
    # Scan and refinement end on the half-space along the first axis at 4.
    assert first.candidate_severity == pytest.approx(4.0)
    assert first.radius == pytest.approx(0.98 * 4.0)
    assert first.closer > 0
    # The closer failure replaced the candidate; refinement located the shell's inner edge.
    assert result.restarts == 1
    assert result.convergence is Convergence.CONVERGED
    assert len(result.verification) == 2 and result.verification[1].closer == 0
    assert result.candidate is not None
    assert 3.76 < result.candidate.severity <= 3.76 + RADIAL_RESOLUTION
    assert result.verification_failures[: first.failing] == first.failures
    assert result.replays[0].fails


def test_unconverged_flag() -> None:
    angle = geometry().resolution.angle
    region = HiddenShell(3.76, 3.985, 0.3 * angle, 0.8 * angle)
    result = search(region, max_restarts=0)
    assert not result.fell_back
    assert result.convergence is Convergence.UNCONVERGED
    assert not result.converged
    assert result.restarts == 0
    # The closer failure found by the verification is the least-severe failure found.
    assert result.candidate is not None
    assert result.candidate.phase is Phase.VERIFICATION
    assert result.candidate.severity == pytest.approx(0.98 * 4.0)
    payload = result.payload()
    assert payload["least_severe_statement"] is False
    assert payload["statement"] == UNCONVERGED_STATEMENT
    assert "least-severe failure found" not in str(payload["statement"])
    verification = payload["verification"]
    assert isinstance(verification, dict) and verification["status"] == "unconverged"


def test_search_is_deterministic() -> None:
    region = Ball((0.2, 0.1, -0.7, 0.4), 5.0, 1.5)
    first = search(region).payload()
    second = search(region).payload()
    assert first == second
    text = Envelope(REVERSE_RECORD_KIND, REVERSE_SCHEMA_VERSION, "", first).text()
    assert text == Envelope(REVERSE_RECORD_KIND, REVERSE_SCHEMA_VERSION, "", second).text()


def test_the_worker_pool_starts_its_processes_by_spawn_on_every_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A forked child of a multi-threaded process can deadlock, and fork is the default on
    # Linux: the pool names its start method instead of taking the platform's default.
    seen: dict[str, object] = {}

    class Recorder:
        def __init__(self, **kwargs: object) -> None:
            seen.update(kwargs)

        def shutdown(self, wait: bool = True) -> None:
            seen["shutdown"] = wait

    monkeypatch.setattr(reverse_module, "ProcessPoolExecutor", Recorder)
    with PoolEvaluator(Ball((0.2, 0.1, -0.7, 0.4), 5.0, 1.5), 2):
        pass
    assert isinstance(seen["mp_context"], multiprocessing.context.SpawnContext)


def test_full_scan_result_does_not_depend_on_the_number_of_workers() -> None:
    region = Ball((0.2, 0.1, -0.7, 0.4), 5.0, 1.5)
    serial = scan(region).payload()
    for workers in (2, 3):
        with PoolEvaluator(region, workers) as evaluator:
            pooled = reverse_search(
                TARGET,
                evaluator,
                identity_model(),
                geometry=geometry(),
                settings=SearchSettings(method=SearchMethod.FULL_SCAN),
            )
        assert pooled.payload() == serial


def test_budget_gives_not_computed() -> None:
    ticks = count()

    def clock() -> float:
        return float(next(ticks))

    result = reverse_search(
        TARGET,
        SerialEvaluator(Never()),
        identity_model(),
        geometry=geometry(),
        settings=SearchSettings(budget_seconds=3.5),
        clock=clock,
    )
    assert result.status is SearchStatus.NOT_COMPUTED
    assert result.outcome is None and result.candidate is None
    assert result.statement == "not computed within the declared budget"
    assert result.reason == "budget"
    assert 0 < result.evaluations < 1 + 32 * 1048
    payload = result.payload()
    assert payload["status"] == "not_computed" and payload["candidate"] is None


def test_payload_is_a_record_and_counts_numerical_failures() -> None:
    @dataclass(frozen=True)
    class Sphere:
        """Fails beyond severity 2; of numerical scale on the half with u_1 > 0."""

        def __call__(self, moves: Moves, /) -> PointOutcome:
            u = np.array(moves)
            if float(np.linalg.norm(u)) < 2.0 - 1e-9:
                return PointOutcome.survival()
            return PointOutcome.failure(1e-9 if u[0] > 0.0 else 1.0)

    result = scan(Sphere())
    assert result.directions_failing_at_first_step == 1048
    assert result.candidate is not None and result.least_economic is not None
    assert result.candidate.severity == pytest.approx(2.0, abs=1e-12)
    assert result.least_economic.severity == pytest.approx(2.0, abs=1e-12)
    assert not result.least_economic.outcome.numerical
    assert 0 < result.numerical_failing_points < result.failing_points
    assert all(item.fails and item.identical for item in result.replays)
    assert len(result.replays) == (
        1 if result.candidate.moves == result.least_economic.moves else 2
    )
    payload = result.payload()
    counts = payload["counts"]
    assert isinstance(counts, dict)
    assert counts["economic_failing_points"] == (
        counts["failing_points"] - counts["numerical_failing_points"]
    )
    economic = payload["least_severe_economic"]
    assert isinstance(economic, dict) and economic["numerical_scale"] is False
    envelope = Envelope(REVERSE_RECORD_KIND, REVERSE_SCHEMA_VERSION, "", payload)
    restored = Envelope.from_text(envelope.text(), kind=REVERSE_RECORD_KIND)
    assert restored.payload["target"] == TARGET.key


def test_storing_needs_engine_summaries(tmp_path: Path) -> None:
    result = search(HalfSpace((1.0, 0.0, 0.0, 0.0), 2.0))
    with pytest.raises(ReverseError):
        store_search(StudyStore(tmp_path), result, "")


def test_point_outcome_is_consistent() -> None:
    with pytest.raises(ReverseError):
        PointOutcome(True, 0)
    with pytest.raises(ReverseError):
        PointOutcome(False, 9)
    assert PointOutcome(False, 4).computational
    assert not math.isnan(PointOutcome.failure(3.0).unmet_amount)
