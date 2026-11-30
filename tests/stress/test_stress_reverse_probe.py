"""Probe-and-bisect reverse-stress search on analytic failure regions.

Regions are defined in whitened coordinates (the identity covariance with a one-day ramp).
On regions where failure is monotone along every ray from the origin, probe and bisect must
give the full scan's result for every direction order and batch size; on a region that is
not, the audit must find the violation and send the search to the full scan.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

import numpy as np
import pytest

from marginbound.reporting.manifest import Envelope
from marginbound.stress.cells import LatticePoint, ReverseTarget
from marginbound.stress.directions import angle_between
from marginbound.stress.reverse import (
    AUDIT_DIRECTIONS,
    REVERSE_RECORD_KIND,
    REVERSE_SCHEMA_VERSION,
    AuditCounts,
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
    SerialEvaluator,
    ShockModel,
    audit_directions,
    audit_radii,
    pool_audits,
    preferred_order,
    ray_failures_of,
    reverse_search,
    search_geometry,
    study_sobol_count,
    violation_rate_bound,
)

IDENTITY = tuple(tuple(1.0 if i == j else 0.0 for j in range(4)) for i in range(4))
MODEL = ShockModel(IDENTITY, (0.0, 0.0, 0.0))
POINT = LatticePoint(1.0, 0.05, 1.0, True, 1.0)
TARGET = ReverseTarget("lev14-cash10", POINT, 5.0, "waterfall", 1)
FORBIDDEN_WORDS = ("minimum", "global", "guarantee")


@cache
def geometry(sobol: int) -> SearchGeometry:
    return search_geometry(sobol)


def unit(values: tuple[float, ...]) -> np.ndarray:
    vector = np.array(values, dtype=np.float64)
    return vector / np.linalg.norm(vector)


def outcome(fails: bool) -> PointOutcome:
    return PointOutcome.failure() if fails else PointOutcome.survival()


@dataclass(frozen=True)
class HalfSpace:
    """Fails where ``normal . u >= level``: monotone along every ray; least severity
    ``level``."""

    normal: tuple[float, ...]
    level: float

    def __call__(self, moves: Moves, /) -> PointOutcome:
        return outcome(float(np.dot(unit(self.normal), moves)) >= self.level)


@dataclass(frozen=True)
class OffsetBall:
    """Survives inside the ball of ``radius`` around ``distance`` times ``direction`` (which
    holds the origin) and fails outside it: monotone along every ray, as each ray leaves a
    convex set once; least severity ``radius - distance``."""

    direction: tuple[float, ...]
    distance: float
    radius: float

    def __call__(self, moves: Moves, /) -> PointOutcome:
        centre = self.distance * unit(self.direction)
        return outcome(float(np.linalg.norm(np.array(moves) - centre)) >= self.radius)


@dataclass(frozen=True)
class Never:
    """Never fails."""

    def __call__(self, moves: Moves, /) -> PointOutcome:
        return outcome(False)


@dataclass(frozen=True)
class BandOnRay:
    """A half-space ``u . normal >= level`` and, within ``width`` radians of ``axis``, a
    band ``low <= |u| <= high`` that fails and survives beyond: failure is not monotone
    along the rays through the band."""

    normal: tuple[float, ...]
    level: float
    axis: tuple[float, ...]
    width: float
    low: float
    high: float

    def __call__(self, moves: Moves, /) -> PointOutcome:
        u = np.array(moves)
        if float(np.dot(unit(self.normal), u)) >= self.level:
            return outcome(True)
        radius = float(np.linalg.norm(u))
        if radius == 0.0 or not self.low <= radius <= self.high:
            return outcome(False)
        return outcome(angle_between(u, np.array(self.axis)) <= self.width)


class Refused:
    """An evaluation that must not be called."""

    def __call__(self, moves: Moves, /) -> PointOutcome:
        raise AssertionError("no evaluation expected")


def run(
    region: object,
    sobol: int = 256,
    order: list[int] | None = None,
    **settings: object,
) -> ReverseResult:
    return reverse_search(
        TARGET,
        SerialEvaluator(region),  # type: ignore[arg-type]
        MODEL,
        geometry=geometry(sobol),
        settings=SearchSettings(**settings),  # type: ignore[arg-type]
        order=order,
    )


def same_result(first: ReverseResult, second: ReverseResult) -> None:
    """The reported result of two searches is the same: outcome, least-severe failure (its
    move, severity and direction), convergence and the verification rounds."""
    assert first.outcome is second.outcome
    assert (first.candidate is None) == (second.candidate is None)
    if first.candidate is not None and second.candidate is not None:
        assert first.candidate.moves == second.candidate.moves
        assert first.candidate.severity == second.candidate.severity
        assert first.candidate.direction == second.candidate.direction
    assert first.convergence is second.convergence
    assert first.restarts == second.restarts
    assert [(r.candidate_severity, r.closer) for r in first.verification] == [
        (r.candidate_severity, r.closer) for r in second.verification
    ]


def strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from strings(item)


MONOTONE_REGIONS = (
    HalfSpace((0.3, -0.5, 0.2, 0.8), 3.0),
    HalfSpace((-0.7, 0.1, 0.4, -0.2), 5.3),
    HalfSpace((1.0, 1.0, 1.0, 1.0), 6.5),
    OffsetBall((-1.0, 2.0, 0.5, 1.0), 2.0, 6.0),
    OffsetBall((0.2, -0.3, 0.9, 0.1), 3.5, 7.2),
)


@pytest.mark.parametrize("region", MONOTONE_REGIONS, ids=lambda r: repr(r))
def test_probe_equals_the_full_scan_for_any_order_on_monotone_regions(region: object) -> None:
    full = run(region, method=SearchMethod.FULL_SCAN)
    assert full.outcome is Outcome.FAILURE_FOUND
    count = geometry(256).directions.count
    generator = np.random.default_rng(20261130)
    orders: list[list[int] | None] = [None, list(range(count))[::-1]]
    orders += [[int(j) for j in generator.permutation(count)] for _ in range(24)]
    for index, order in enumerate(orders):
        batch = (1, 7, 16, 280)[index % 4]
        probed = run(region, order=order, probe_batch=batch)
        assert probed.method is SearchMethod.PROBE_BISECT and not probed.fell_back
        assert probed.audit is not None and probed.audit.violating == ()
        same_result(probed, full)
        assert probed.evaluations < full.evaluations


@pytest.mark.parametrize("region", MONOTONE_REGIONS[::2], ids=lambda r: repr(r))
def test_probe_equals_the_full_scan_on_the_larger_set(region: object) -> None:
    full = run(region, 1024, method=SearchMethod.FULL_SCAN)
    generator = np.random.default_rng(7)
    for _ in range(4):
        order = [int(j) for j in generator.permutation(1048)]
        same_result(run(region, 1024, order=order), full)


def test_least_severity_is_within_the_stated_resolution() -> None:
    for region, least in ((MONOTONE_REGIONS[0], 3.0), (MONOTONE_REGIONS[3], 4.0)):
        for sobol in (256, 1024):
            result = run(region, sobol)
            assert result.candidate is not None and result.candidate.fails
            bound = result.overstatement_bound
            assert bound is not None
            assert least - 1e-12 <= result.candidate.severity <= least + 0.01 + bound
            assert result.converged


def test_a_non_monotone_ray_is_caught_by_the_audit_and_sends_the_search_to_the_scan() -> None:
    count = geometry(256).directions.count
    audited = audit_directions(TARGET, count, AUDIT_DIRECTIONS)
    axis = tuple(float(v) for v in geometry(256).directions.vectors[audited[0]])
    # A band of failure at 2.0 to 2.6 on a thin cone around an audited direction, beyond
    # which that ray survives until it meets the half-space far away.
    normal = tuple(float(v) for v in unit((1.0, -1.0, 0.5, 0.2)))
    region = BandOnRay(normal, 6.0, axis, 0.01, 2.0, 2.6)
    assert region(tuple(2.3 * v for v in axis)).fails  # type: ignore[arg-type]
    assert not region(tuple(2.8 * v for v in axis)).fails  # type: ignore[arg-type]
    result = run(region)
    assert result.fell_back and result.method is SearchMethod.FULL_SCAN
    assert result.audit is not None and result.audit.violating == (audited[0],)
    counts = result.audit_counts
    assert counts == AuditCounts(1, AUDIT_DIRECTIONS, 1, 1)
    # The probe alone would have reported the half-space near 6; the scan finds the band.
    assert result.audit.radius > 5.9
    assert result.candidate is not None
    assert result.candidate.direction == audited[0]
    assert result.candidate.severity == pytest.approx(2.0, abs=1e-9)
    assert result.requested[str(Phase.PROBE)] == count
    assert result.requested[str(Phase.SCAN)] == 8 * count
    payload = result.payload()
    method = payload["method"]
    assert isinstance(method, dict)
    assert method == {
        "requested": "probe_bisect",
        "used": "full_scan",
        "fell_back": True,
        "searched": True,
        "probe_batch": 16,
        "order_digest": result.order_digest,
    }
    # Without the band the same search does not fall back.
    plain = run(HalfSpace(normal, 6.0))
    assert not plain.fell_back and plain.audit_counts.violations == 0


def test_empty_region_evaluations_by_kind() -> None:
    for sobol, count in ((256, 280), (1024, 1048)):
        result = run(Never(), sobol)
        assert result.outcome is Outcome.NO_FAILURE_FOUND and result.candidate is None
        assert result.statement == (
            "no failure found within the searched ball at the stated resolution"
        )
        assert result.convergence is Convergence.NOT_APPLICABLE
        # The origin, one probe per direction at radius 8, eight directions scanned to 8.
        assert result.requested == {
            str(Phase.ORIGIN): 1,
            str(Phase.PROBE): count,
            str(Phase.AUDIT): 8 * 32,
        }
        # The audit's points at radius 8 are the probes of the same directions.
        assert result.engine_runs == 1 + count + 8 * 31
        assert result.audit is not None and result.audit.radius == 8.0
        assert result.audit_counts == AuditCounts(1, 8, 0, 0)


def test_flat_path_failure_supplied_by_the_caller_is_not_searched() -> None:
    supplied = PointOutcome.failure(1.25)
    result = reverse_search(
        TARGET, SerialEvaluator(Refused()), MODEL, geometry=geometry(256), flat_path=supplied
    )
    assert result.outcome is Outcome.FLAT_PATH_FAILURE and not result.searched
    assert result.statement == "failure on the flat market path; severity zero; not searched"
    assert result.severity == 0.0 and result.converged
    assert result.candidate is not None and result.candidate.outcome == supplied
    assert result.evaluations == 0 and result.engine_runs == 0
    assert result.audit_counts == AuditCounts()
    # A surviving flat path spares the evaluation of the origin only.
    plain = run(Never())
    spared = reverse_search(
        TARGET,
        SerialEvaluator(Never()),
        MODEL,
        geometry=geometry(256),
        flat_path=PointOutcome.survival(),
    )
    assert spared.engine_runs == plain.engine_runs - 1
    first, second = spared.payload(), plain.payload()
    for payload in (first, second):
        counts = payload["counts"]
        assert isinstance(counts, dict)
        del counts["engine_runs"]
    assert first == second


def test_probe_is_deterministic_and_independent_of_the_number_of_workers() -> None:
    region = OffsetBall((0.2, -0.3, 0.9, 0.1), 3.5, 7.2)
    serial = run(region).payload()
    assert run(region).payload() == serial
    for workers in (2, 3):
        with PoolEvaluator(region, workers) as evaluator:
            pooled = reverse_search(TARGET, evaluator, MODEL, geometry=geometry(256))
        assert pooled.payload() == serial
    text = Envelope(REVERSE_RECORD_KIND, REVERSE_SCHEMA_VERSION, "", serial).text()
    assert Envelope.from_text(text, kind=REVERSE_RECORD_KIND).payload == serial


def test_refinement_is_capped() -> None:
    region = HalfSpace((0.11, 0.7, -0.3, 0.2), 7.3)
    wide = run(region, refinement_evaluations=1000)
    assert wide.requested[str(Phase.REFINEMENT)] > 100
    capped = run(region)
    assert capped.settings.refinement_evaluations == 100
    assert capped.requested[str(Phase.REFINEMENT)] == 100
    assert capped.candidate is not None and capped.candidate.fails
    for cap in (0, 5, 37):
        result = run(region, refinement_evaluations=cap)
        assert result.requested.get(str(Phase.REFINEMENT), 0) <= cap * (result.restarts + 1)
    payload = capped.payload()
    counts = payload["counts"]
    assert isinstance(counts, dict) and counts["refinement_cap"] == 100


def test_violation_rate_bound_against_the_binomial_tail() -> None:
    for directions in (1, 8, 192, 6000):
        assert violation_rate_bound(directions, 0) == pytest.approx(
            1.0 - 0.05 ** (1.0 / directions), rel=1e-12
        )
    for directions, violations in ((8, 1), (192, 1), (400, 3), (6000, 17)):
        bound = violation_rate_bound(directions, violations)
        # The exact bound p solves P(X <= x) = 0.05 for X binomial (n, p).
        tail = sum(
            math.comb(directions, k) * bound**k * (1.0 - bound) ** (directions - k)
            for k in range(violations + 1)
        )
        assert tail == pytest.approx(0.05, rel=1e-9)
    assert violation_rate_bound(8, 8) == 1.0 and violation_rate_bound(0, 0) == 1.0
    with pytest.raises(ReverseError):
        violation_rate_bound(3, 4)


def test_audit_counts_pool_over_searches() -> None:
    results = [run(region) for region in MONOTONE_REGIONS[:3]]
    flat = reverse_search(
        TARGET,
        SerialEvaluator(Refused()),
        MODEL,
        geometry=geometry(256),
        flat_path=PointOutcome.failure(),
    )
    pooled = pool_audits([*results, flat, AuditCounts(2, 16, 1, 1)])
    assert pooled == AuditCounts(5, 40, 1, 1)
    assert pooled.upper_bound() == violation_rate_bound(40, 1)
    from_payloads = pool_audits(AuditCounts.from_payload(r.payload()) for r in results)
    assert from_payloads == AuditCounts(3, 24, 0, 0)
    record = from_payloads.record()
    assert record["violation_rate_upper_bound"] == pytest.approx(1.0 - 0.05 ** (1.0 / 24))


def test_audit_draws_and_radii() -> None:
    drawn = audit_directions(TARGET, 280, 8)
    assert len(set(drawn)) == 8 and all(0 <= j < 280 for j in drawn)
    assert audit_directions(TARGET, 280, 8) == drawn
    other = ReverseTarget("lev14-cash10", POINT, 0.0, "waterfall", 1)
    assert audit_directions(other, 280, 8) != drawn
    assert audit_radii(8.0, 0.25) == tuple(k * 0.25 for k in range(1, 33))
    assert audit_radii(1.1, 0.25) == (0.25, 0.5, 0.75, 1.0, 1.1)
    assert audit_radii(0.0, 0.25) == ()


def test_preferred_order_places_earlier_failures_first() -> None:
    region = MONOTONE_REGIONS[1]
    earlier = run(region)
    rays = ray_failures_of(earlier.payload())
    assert rays == dict(earlier.ray_failures) and rays
    order = preferred_order(280, rays, {5: 0.5})
    assert order[0] == 5
    assert sorted(order) == list(range(280))
    listed = [j for j in order if j in rays or j == 5]
    assert order[: len(listed)] == tuple(listed)
    again = run(region, order=list(order))
    same_result(again, earlier)
    assert again.evaluations <= earlier.evaluations
    with pytest.raises(ReverseError):
        preferred_order(10, {12: 1.0})
    with pytest.raises(ReverseError):
        run(region, order=[0, 1, 2])


def test_result_states_its_coverage_and_never_claims_a_minimum() -> None:
    results = [
        run(MONOTONE_REGIONS[0]),
        run(MONOTONE_REGIONS[0], 1024),
        run(Never()),
        reverse_search(
            TARGET,
            SerialEvaluator(Refused()),
            MODEL,
            geometry=geometry(256),
            flat_path=PointOutcome.failure(),
        ),
    ]
    for result in results:
        payload = result.payload()
        for text in strings(payload):
            assert not any(word in text.lower() for word in FORBIDDEN_WORDS), text
        directions = payload["directions"]
        resolution = payload["resolution"]
        domain = payload["domain"]
        assert isinstance(directions, dict) and isinstance(resolution, dict)
        assert isinstance(domain, dict) and domain["radius"] == 8.0
        sobol = result.geometry.sobol_count
        assert directions["set"] == f"sobol{sobol}_axes_diagonals"
        assert directions["total"] == sobol + 24
        assert resolution["radial"] == 0.01
        assert resolution["angular"] == result.geometry.resolution.angle
        assert resolution["overstatement_fraction"] == pytest.approx(
            1.0 / math.cos(result.geometry.resolution.angle) - 1.0
        )
        for key in ("audit", "converged", "method", "counts", "statement", "candidate"):
            assert key in payload
    found = results[0].payload()
    candidate = found["candidate"]
    assert isinstance(candidate, dict)
    direction = candidate["direction"]
    assert isinstance(direction, list)
    assert math.isclose(math.fsum(v * v for v in direction), 1.0, rel_tol=1e-12)
    assert "binding" in candidate


def test_direction_set_of_each_search_of_the_study() -> None:
    named = (POINT,)
    reference = ReverseTarget("lev14-cash10", POINT, 5.0, "buffer", 5)
    assert study_sobol_count(reference, named) == 1024
    for other in (
        ReverseTarget("lev14-cash10", POINT, 5.0, "buffer", 1),
        ReverseTarget("lev14-cash10", POINT, 5.0, "no_sales", 5),
        ReverseTarget("lev14-cash10", POINT, 5.0, "rolling_horizon", 5),
        ReverseTarget("lev64-cash10", POINT, 5.0, "buffer", 5),
        ReverseTarget("lev14-cash10", LatticePoint(0.5, 0.07, 0.0, True, 1.0), 5.0, "buffer", 5),
    ):
        assert study_sobol_count(other, named) == 256
