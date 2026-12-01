"""Reverse stress: the least-severe market shock found to produce a liquidity failure.

For a configuration, policy, funding-lattice point, standby limit and ramp length (a
``ReverseTarget``), ``reverse_search`` searches the ball of severity at most ``radius`` in
the whitened shock coordinates of ``marginbound.stress.directions`` for a failing shock of
least severity along a set of directions. One point is evaluated by an ``Evaluation``: a
function of the total move that returns whether the shock fails. ``EngineEvaluation`` is the
evaluation of the study: one deterministic path of the event engine with the standard
components of the funding point under the target's policy, failure being a liquidity failure
under the contractual definition.

Direction sets. 256 or 1,024 scrambled Sobol directions, each with the 8 axes and 16 main
diagonals, chosen per search by passing the measured set (``search_geometry``). Each set
carries its angular resolution and the implied relative overstatement.

Flat market. The origin (the flat market) is evaluated first. If it fails, or if the caller
passes a failing flat-path outcome, the result is the flat-path failure at severity zero and
nothing else is searched.

Probe and bisect (the default method).

1. **Probe.** Directions are tried in a supplied order, in batches of fixed size. Every
   direction of a batch is evaluated once at the current best radius ``b`` (the radius of
   the search when there is no candidate). A direction that survives is left.
2. **Bisection.** Along a direction that fails at ``b``, the first failing point of the scan
   grid ``0, 0.25, 0.5, ...`` is found by bisection over grid indices (the grid point at or
   above ``b`` is taken to fail), and the grid bracket is then bisected to the radial
   resolution 0.01, exactly as the full scan bisects it. A bracket whose surviving end is not
   below the least severity found is left. During the probe ``b`` lies on the lattice of
   bisection points, so a bracket bisected in full ends on an evaluated failing point.
3. **Audit.** Eight directions drawn at random from the set, on a stream keyed by the
   target, are evaluated at every grid point up to the best radius ``B`` after the probe
   (and at ``B`` itself). A direction that fails at a radius and survives at a larger one is
   a violation. A search with a violation is repeated with the full scan and flagged as
   having fallen back.

When failure is monotone along every direction (it fails at every radius beyond its first
failing point), the probe finds the same grid brackets and the same bisection points as the
full scan, so its candidate, and hence the refinement and verification that follow, are
those of the full scan whatever the order of the directions and the batch size.

Full scan (the fall-back). Points at radii 0.25, 0.5, ..., 8 over every direction, one
radius at a time, stopping after the first radius ``R`` at which any direction fails; every
direction failing at ``R`` is bisected in ``(R - 0.25, R]`` to 0.01.

Then, for either method:

4. **Refinement** around the best candidate, derivative-free and bounded: a compass search
   on the sphere. From the candidate's direction ``v`` at severity ``c``, the six directions
   ``cos(a) v +- sin(a) t_i`` (``t_i`` an orthonormal basis orthogonal to ``v``) are
   evaluated at ``c - 0.01``; along each that fails, the boundary is located by stepping
   down by 0.25 to a surviving point and bisecting to 0.01. Any improvement keeps the step
   angle ``a``, otherwise it is halved. It starts at the angular resolution and stops when
   the arc ``a c`` is below the radial resolution or after 100 evaluations (a strict cap;
   a batch that would pass it is cut at the cap).
5. **Verification.** 64 points are drawn uniformly on the cap of half-angle equal to the
   angular resolution around the candidate's direction, at 0.98 of its severity, from the
   verification stream of the target and round. A failing point there replaces the
   candidate and refinement restarts. At most five replacements are made; a closer failure
   in the verification after the fifth flags the result unconverged.
6. **Replay.** The reported failures are evaluated again by the replay evaluator (a full
   engine run when evaluations stop at the first failure) and must give the same failure
   record.

The least-severe failure found is the failing evaluated point of smallest severity; equal
severities are ordered by direction index, then by order of evaluation. It is a failure
found by this search at its stated resolution: a failure interval narrower than the scan
step along a direction can be missed, and between directions the least severity can be
overstated by up to ``d (1 / cos(theta) - 1)`` at the angular resolution ``theta`` when the
boundary is locally flat.

Efficiency. Every batch is a fixed, ordered list of points; ``BatchEvaluator`` evaluates a
batch serially or on a process pool and returns the outcomes in order, so the result never
depends on the number of workers. Identical points are evaluated once per search.

Budget. A search that has not finished when its declared time budget is exceeded stops
before its next batch and is reported as not computed, with its evaluation counts and no
candidate.

Repetition. A stored search may be repeated with the full scan on the same direction set,
shock definition and evaluator. The new result is stored as a record of its own
(``repeat_record_name``) that names the record it supersedes and the reason
(``RepeatReason``); the earlier record is kept in place, its result unchanged, and marked
superseded with a pointer to its successor (``mark_superseded``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import multiprocessing
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Final, Protocol, Self

import numpy as np
import numpy.typing as npt
from scipy.stats import beta

from marginbound.institution.opening import open_institution
from marginbound.market.streams import ROOT_SEED
from marginbound.reporting.manifest import Envelope
from marginbound.simulation.engine import RunOptions
from marginbound.simulation.records import PathStatus
from marginbound.simulation.standard import run_standard
from marginbound.stress.cells import (
    DETERMINISTIC_PATH_ID,
    REFERENCE_CONFIGURATION,
    REVERSE_DIRECTIONS,
    REVERSE_VERIFICATION,
    RULE_DECISION_POLICIES,
    SHOCK_COORDINATES,
    Cell,
    CellResolver,
    LatticePoint,
    PathRole,
    ReverseTarget,
    reverse_generator,
)
from marginbound.stress.directions import (
    DIMENSION,
    SOBOL_DIRECTIONS,
    DirectionKind,
    MeasuredDirectionSet,
    Whitening,
    cap_directions,
    measured_direction_set,
    tangent_basis,
)
from marginbound.stress.storage import ChunkSpan, StudyStore
from marginbound.stress.summary import (
    NUMERICAL_UNMET_AMOUNT,
    STATUS_CODES,
    PathSummary,
    obligation_class_of,
    party_of,
    position_of,
    summarise,
    summary_array,
)

if TYPE_CHECKING:
    from marginbound.calibration.parameters import ParameterFile
    from marginbound.config.schema import FundConfig
    from marginbound.funding.regimes import FundingConditions

FloatArray = npt.NDArray[np.float64]
type Moves = tuple[float, float, float, float]

REVERSE_RECORD_KIND: Final = "reverse"
"""Record kind of a stored search."""
REVERSE_SCHEMA_VERSION: Final = 2
"""Schema version of the stored search payload."""
REVERSE_TIMING_KIND: Final = "reverse_timing"
"""Record kind of a search's measured time, kept unpublished."""

SEARCH_RADIUS: Final = 8.0
"""Radius of the searched ball in whitened coordinates (severity)."""
SCAN_STEP: Final = 0.25
"""Radial step of the scan grid."""
RADIAL_RESOLUTION: Final = 0.01
"""Width to which a failing bracket is bisected."""
VERIFICATION_POINTS: Final = 64
"""Points drawn in each verification cone."""
VERIFICATION_FRACTION: Final = 0.98
"""Severity of the verification points as a fraction of the candidate's."""
MAX_RESTARTS: Final = 5
"""Replacements of the candidate allowed before a search is flagged unconverged."""
REFINEMENT_EVALUATIONS: Final = 100
"""Evaluations one refinement may make (a strict cap)."""
AUDIT_DIRECTIONS: Final = 8
"""Directions of the set scanned in full by the audit of every probe-and-bisect search."""
PROBE_BATCH: Final = 16
"""Directions probed together at one radius."""
AUDIT_CONFIDENCE: Final = 0.95
"""Confidence level of the one-sided bound on the violation rate."""
LARGE_SET_SOBOL: Final = SOBOL_DIRECTIONS
"""Sobol directions at the reference configuration's named points for the selling policies
with the five-day ramp."""
SMALL_SET_SOBOL: Final = 256
"""Sobol directions of every other search."""
LARGE_SET_RAMP_DAYS: Final = 5
"""Ramp length of the searches that use the larger set."""
SHORT_END_INCONSISTENCY_PER_UNIT_MOVE: Final = 4.0
"""Approximate size, USD millions per dealer per unit (decimal) move of the 3-month zero
rate, of the difference in a swap's floating accrual between the constant overnight rate
and the moved short end of the discount curve (0.04 per 100 basis points)."""
SHORT_END_NODE: Final = 0
"""Index of the 3-month node among the zero-rate nodes and loading rows."""

FAILURE_CODE: Final = STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]
_TIE: Final = 1e-12
_AUDIT_LABEL: Final = "audit_{}"

FAILURE_RECORD_FIELDS: Final = (
    "status",
    "survival_days",
    "censored",
    "failure_day",
    "failure_position",
    "failure_class",
    "failure_counterparty",
    "failure_amount",
    "unmet_amount",
    "numerical_unmet",
    "nav_at_failure",
)
"""Summary fields of the failure record: identical whether or not the run stops at the
first failure."""


class ReverseError(ValueError):
    """Raised for invalid search inputs or a result that cannot be stored."""


class SearchMethod(StrEnum):
    """How a search covers its directions."""

    PROBE_BISECT = "probe_bisect"
    FULL_SCAN = "full_scan"


class Phase(StrEnum):
    """Kind of evaluation: the stage of the search at which a point is requested."""

    ORIGIN = "origin"
    PROBE = "probe"
    GRID_BISECTION = "grid_bisection"
    SCAN = "scan"
    BISECTION = "bisection"
    AUDIT = "audit"
    REFINEMENT = "refinement"
    VERIFICATION = "verification"
    REPLAY = "replay"


class SearchStatus(StrEnum):
    """Whether a search finished within its budget."""

    COMPUTED = "computed"
    NOT_COMPUTED = "not_computed"


class Outcome(StrEnum):
    """What a computed search found."""

    FAILURE_FOUND = "failure_found"
    FLAT_PATH_FAILURE = "flat_path_failure"
    NO_FAILURE_FOUND = "no_failure_found"


class Convergence(StrEnum):
    """Verification status of a search's candidate."""

    CONVERGED = "converged"
    UNCONVERGED = "unconverged"
    NOT_APPLICABLE = "not_applicable"


STATEMENTS: Final[dict[Outcome | SearchStatus, str]] = {
    Outcome.FAILURE_FOUND: "least-severe failure found by this search at the stated resolution",
    Outcome.FLAT_PATH_FAILURE: "failure on the flat market path; severity zero; not searched",
    Outcome.NO_FAILURE_FOUND: (
        "no failure found within the searched ball at the stated resolution"
    ),
    SearchStatus.NOT_COMPUTED: "not computed within the declared budget",
}
"""Statement of each result."""
UNCONVERGED_STATEMENT: Final = (
    "failure found by this search; not converged after five replacements: its final "
    "verification found a closer failure, so a less severe failure exists near the reported "
    "one and no least-severe statement is made"
)
"""Statement of a failure found whose final verification did not converge."""

SUPERSEDED_BY: Final = "superseded_by"
"""Key of the marker added to a search record that a later record supersedes."""
SUPERSEDES: Final = "supersedes"
"""Key of the block of a repeated search's record that names the record it supersedes."""
REPEAT_NAME_SUFFIX: Final = "full-scan"
"""Suffix of the record name of a search repeated with the full scan."""


class RepeatReason(StrEnum):
    """Why a stored search is repeated with the full scan."""

    AUDIT_CLASS = "audit_class"
    CONTRADICTED = "contradicting_evaluation"


REPEAT_STATEMENTS: Final[Mapping[RepeatReason, str]] = {
    RepeatReason.AUDIT_CLASS: (
        "repeated with the full scan after an audit violation in its lattice-point class"
    ),
    RepeatReason.CONTRADICTED: "repeated with the full scan after a contradicting evaluation",
}
"""Statement of each reason for a repetition."""


# Evaluations -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PointOutcome:
    """Outcome of evaluating one shock.

    Attributes:
        fails: Whether the shock produces a liquidity failure.
        status: Status code of ``STATUS_CODES``.
        unmet_amount: Unmet amount of the failure, USD millions; NaN without a failure.
        summary: Summary row of the engine path; None for an evaluation without one.
    """

    fails: bool
    status: int
    unmet_amount: float = math.nan
    summary: PathSummary | None = None

    def __post_init__(self) -> None:
        if self.status not in STATUS_CODES.values():
            raise ReverseError(f"unknown status code {self.status!r}")
        if self.fails != (self.status == FAILURE_CODE):
            raise ReverseError("a point fails exactly when its status is a liquidity failure")

    @classmethod
    def survival(cls) -> PointOutcome:
        """A valid path without failure."""
        return cls(False, STATUS_CODES[PathStatus.VALID])

    @classmethod
    def failure(cls, unmet_amount: float = 1.0) -> PointOutcome:
        """A liquidity failure with an unmet amount."""
        return cls(True, FAILURE_CODE, float(unmet_amount))

    @property
    def numerical(self) -> bool:
        """A failure with an unmet amount below ``NUMERICAL_UNMET_AMOUNT``."""
        return self.fails and self.unmet_amount < NUMERICAL_UNMET_AMOUNT

    @property
    def computational(self) -> bool:
        """A non-financial status."""
        return self.status > FAILURE_CODE


class Evaluation(Protocol):
    """Outcome of one total move ``(rate_factor_1, rate_factor_2, rate_factor_3,
    equity)``; a pure function of the move."""

    def __call__(self, moves: Moves, /) -> PointOutcome:
        """Evaluate one shock."""
        ...


class BatchEvaluator(Protocol):
    """Outcomes of a batch of moves, in the order given."""

    def __call__(self, batch: Sequence[Moves], /) -> list[PointOutcome]:
        """Evaluate a batch."""
        ...


@dataclass(frozen=True, slots=True)
class SerialEvaluator:
    """Evaluates a batch in one process, in order.

    Attributes:
        evaluation: The evaluation of one point.
    """

    evaluation: Evaluation

    def __call__(self, batch: Sequence[Moves], /) -> list[PointOutcome]:
        """Evaluate a batch."""
        return [self.evaluation(moves) for moves in batch]


_WORKER_EVALUATION: list[Evaluation] = []
"""The evaluation installed in a pool worker process by ``PoolEvaluator``; empty in every
other process."""


def _install(evaluation: Evaluation) -> None:
    _WORKER_EVALUATION.clear()
    _WORKER_EVALUATION.append(evaluation)


def _evaluate_installed(moves: Moves) -> PointOutcome:
    return _WORKER_EVALUATION[0](moves)


class PoolEvaluator:
    """Evaluates batches on a pool of worker processes; each worker receives the
    evaluation once. Outcomes are returned in the order of the batch, so a search gives
    the same result for any number of workers. Use as a context manager.

    Args:
        evaluation: The evaluation of one point; it must be picklable.
        workers: Worker processes.
    """

    def __init__(self, evaluation: Evaluation, workers: int) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ReverseError(f"workers is a positive integer, got {workers!r}")
        self.workers = workers
        self._executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_install,
            initargs=(evaluation,),
        )

    def __call__(self, batch: Sequence[Moves], /) -> list[PointOutcome]:
        """Evaluate a batch."""
        if not batch:
            return []
        chunk = max(1, len(batch) // (4 * self.workers))
        return list(self._executor.map(_evaluate_installed, batch, chunksize=chunk))

    def close(self) -> None:
        """Shut the pool down."""
        self._executor.shutdown(wait=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class EngineEvaluation:
    """One deterministic path of the event engine for a shock of a target: the target's
    cell with the shock, resolved to its configuration, parameters, funding conditions,
    market path and a fresh policy, run from a freshly opened institution with the standard
    components and summarised. A point fails when the path records a liquidity failure.

    By default the run stops at the first failure (the engine's ``stop_at_failure``): the
    status and the failure record are those of the full run, the post-failure summary
    columns are not. ``full_run`` gives the same evaluation without stopping, for replays
    and stored evidence.

    The configuration, parameters and funding conditions do not depend on the shock, so
    they are resolved once per instance; the market path, the opened institution and the
    policy are new for every point.

    Args:
        target: The search.
        resolver: The meaning of a cell for the engine.
        options: Run options of the engine; ``RunOptions(stop_at_failure=True)`` when None.
    """

    def __init__(
        self, target: ReverseTarget, resolver: CellResolver, options: RunOptions | None = None
    ) -> None:
        if not isinstance(target, ReverseTarget):
            raise ReverseError("an engine evaluation needs a ReverseTarget")
        self.target = target
        self.resolver = resolver
        self.options = RunOptions(stop_at_failure=True) if options is None else options
        self._fixed: tuple[FundConfig, ParameterFile, FundingConditions] | None = None

    def full_run(self) -> EngineEvaluation:
        """The same evaluation with every day of the horizon run."""
        return EngineEvaluation(
            self.target, self.resolver, dataclasses.replace(self.options, stop_at_failure=False)
        )

    def cell(self, moves: Moves) -> Cell:
        """The deterministic cell of a shock."""
        return self.target.cell(moves)

    def _inputs(self, cell: Cell) -> tuple[FundConfig, ParameterFile, FundingConditions]:
        if self._fixed is None:
            configuration = self.resolver.configuration(cell)
            parameters = self.resolver.parameters(cell)
            conditions = self.resolver.conditions(cell, configuration)
            self._fixed = (configuration, parameters, conditions)
        return self._fixed

    def run(self, moves: Moves) -> PathSummary:
        """The summary row of the shock's path."""
        cell = self.cell(moves)
        configuration, parameters, conditions = self._inputs(cell)
        path = self.resolver.scenario_path(cell, configuration, parameters)
        policy = self.resolver.policy(cell, configuration, parameters)
        opened = open_institution(configuration, parameters)
        opening_nav = opened.state.nav()
        record = run_standard(opened, path, conditions, policy, self.options)
        return summarise(
            record,
            path_id=DETERMINISTIC_PATH_ID,
            opening_nav=opening_nav,
            beyond_range=None,
            policy=policy,
        )

    def __call__(self, moves: Moves, /) -> PointOutcome:
        """Evaluate one shock."""
        summary = self.run(moves)
        return PointOutcome(
            fails=summary.status == FAILURE_CODE,
            status=summary.status,
            unmet_amount=summary.unmet_amount,
            summary=summary,
        )

    def __getstate__(self) -> tuple[ReverseTarget, CellResolver, RunOptions]:
        return (self.target, self.resolver, self.options)

    def __setstate__(self, state: tuple[ReverseTarget, CellResolver, RunOptions]) -> None:
        self.target, self.resolver, self.options = state
        self._fixed = None


# Settings and geometry ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SearchSettings:
    """Declared settings of a search.

    Attributes:
        method: Probe and bisect (default) or the full scan.
        radius: Radius of the searched ball (severity).
        scan_step: Radial step of the scan grid; ``radius`` is a whole number of steps.
        radial_resolution: Width to which failing brackets are bisected.
        verification_points: Points of each verification cone.
        verification_fraction: Severity of the cone points relative to the candidate.
        max_restarts: Replacements allowed before the result is flagged unconverged.
        refinement_evaluations: Evaluations one refinement may make.
        audit_directions: Directions scanned in full by the audit.
        probe_batch: Directions probed together at one radius.
        budget_seconds: Declared time budget of the search; None for no budget.
    """

    method: SearchMethod = SearchMethod.PROBE_BISECT
    radius: float = SEARCH_RADIUS
    scan_step: float = SCAN_STEP
    radial_resolution: float = RADIAL_RESOLUTION
    verification_points: int = VERIFICATION_POINTS
    verification_fraction: float = VERIFICATION_FRACTION
    max_restarts: int = MAX_RESTARTS
    refinement_evaluations: int = REFINEMENT_EVALUATIONS
    audit_directions: int = AUDIT_DIRECTIONS
    probe_batch: int = PROBE_BATCH
    budget_seconds: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", SearchMethod(self.method))
        for name in ("radius", "scan_step", "radial_resolution"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ReverseError(f"{name} is finite and positive, got {value!r}")
        steps = round(self.radius / self.scan_step)
        if steps < 1 or abs(steps * self.scan_step - self.radius) > 1e-12:
            raise ReverseError("the radius is a whole number of scan steps")
        if self.radial_resolution >= self.scan_step:
            raise ReverseError("the radial resolution is finer than the scan step")
        if not 0.0 < self.verification_fraction < 1.0:
            raise ReverseError("the verification fraction lies in (0, 1)")
        for name in (
            "verification_points",
            "max_restarts",
            "refinement_evaluations",
            "audit_directions",
            "probe_batch",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ReverseError(f"{name} is a non-negative integer, got {value!r}")
        if self.verification_points < 1:
            raise ReverseError("a verification cone has at least one point")
        if self.probe_batch < 1:
            raise ReverseError("a probe batch has at least one direction")
        if self.budget_seconds is not None and not (
            math.isfinite(self.budget_seconds) and self.budget_seconds > 0.0
        ):
            raise ReverseError("a budget is finite and positive")

    @property
    def scan_steps(self) -> int:
        """Scan radii beyond the origin."""
        return round(self.radius / self.scan_step)


SearchGeometry = MeasuredDirectionSet
"""Directions of a search and their measured angular resolution."""


def search_geometry(
    sobol_count: int = SOBOL_DIRECTIONS, *, root_seed: int = ROOT_SEED
) -> SearchGeometry:
    """The search set with ``sobol_count`` scrambled Sobol directions (256 or 1,024), the
    axes and the diagonals, with its measured angular resolution; computed once per
    process and shared among searches."""
    return measured_direction_set(sobol_count, root_seed=root_seed)


@dataclass(frozen=True, slots=True)
class ScanEstimate:
    """Evaluations a search by the full scan is expected to request.

    Attributes:
        scan_radii: Grid radii scanned over every direction.
        expected: Expected evaluations: the scan to ``scan_radii``, the bisection of the
            directions expected to fail there, one refinement at its cap, one verification
            cone and one replay; the scan alone when no failure is expected.
        at_most: Largest number the method can request: every grid radius over every
            direction, the bisection of every direction, every refinement at its cap, every
            verification cone and two replays.
    """

    scan_radii: int
    expected: int
    at_most: int


def full_scan_evaluations(
    count: int,
    least_failing_radius: float | None,
    failing_directions: int,
    settings: SearchSettings | None = None,
) -> ScanEstimate:
    """Evaluations of a full scan over ``count`` directions when its first failing grid
    radius is expected at ``least_failing_radius`` rounded up to the grid (the whole ball
    when None) with ``failing_directions`` directions failing there.

    Raises:
        ReverseError: If a count is negative or the radius is not finite and positive.
    """
    chosen = SearchSettings(method=SearchMethod.FULL_SCAN) if settings is None else settings
    for name, value in (("count", count), ("failing_directions", failing_directions)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ReverseError(f"{name} is a non-negative integer, got {value!r}")
    steps = chosen.scan_steps
    bisection = math.ceil(math.log2(chosen.scan_step / chosen.radial_resolution))
    rounds = chosen.max_restarts + 1
    at_most = (
        count * (steps + bisection)
        + rounds * (chosen.refinement_evaluations + chosen.verification_points)
        + 2
    )
    if least_failing_radius is None:
        return ScanEstimate(steps, count * steps, at_most)
    radius = float(least_failing_radius)
    if not (math.isfinite(radius) and radius > 0.0):
        raise ReverseError("a failing radius is finite and positive")
    radii = min(steps, max(1, math.ceil(radius / chosen.scan_step - 1e-9)))
    expected = (
        count * radii
        + max(1, failing_directions) * bisection
        + chosen.refinement_evaluations
        + chosen.verification_points
        + 1
    )
    return ScanEstimate(radii, expected, at_most)


def study_sobol_count(target: ReverseTarget, named_points: Iterable[LatticePoint]) -> int:
    """Sobol directions of a search of the study: 1,024 at the reference configuration's
    named points (``named_points``) for the three selling policies with the five-day ramp,
    256 for every other search."""
    named = set(named_points)
    large = (
        target.configuration == REFERENCE_CONFIGURATION
        and target.policy in RULE_DECISION_POLICIES
        and target.ramp_days == LARGE_SET_RAMP_DAYS
        and target.funding in named
    )
    return LARGE_SET_SOBOL if large else SMALL_SET_SOBOL


@dataclass(frozen=True, slots=True)
class ShockModel:
    """What the search needs of the calibration.

    Attributes:
        covariance: Full-sample daily covariance of ``(f1, f2, f3, e)``, 4 x 4.
        short_end_loadings: Loadings of the 3-month zero rate on the three factors.
    """

    covariance: tuple[tuple[float, ...], ...]
    short_end_loadings: tuple[float, float, float]

    def __post_init__(self) -> None:
        matrix = np.asarray(self.covariance, dtype=np.float64)
        if matrix.shape != (DIMENSION, DIMENSION) or not np.all(np.isfinite(matrix)):
            raise ReverseError(f"the covariance is a finite {DIMENSION} x {DIMENSION} matrix")
        object.__setattr__(
            self, "covariance", tuple(tuple(float(v) for v in row) for row in matrix)
        )
        loadings = _three(self.short_end_loadings)
        if not all(math.isfinite(v) for v in loadings):
            raise ReverseError("three finite short-end loadings")
        object.__setattr__(self, "short_end_loadings", loadings)

    def whitening(self, ramp_days: int) -> Whitening:
        """Whitened coordinates of a ramp length."""
        return Whitening(np.asarray(self.covariance, dtype=np.float64), ramp_days)

    def short_end_move(self, moves: Moves) -> float:
        """Move of the 3-month zero rate implied by the factor moves, decimal."""
        return float(
            sum(
                loading * move
                for loading, move in zip(self.short_end_loadings, moves[:3], strict=True)
            )
        )


def shock_model(parameters: ParameterFile) -> ShockModel:
    """The full-sample factor covariance and the 3-month loadings of a parameter file."""
    factors = parameters.factors
    return ShockModel(
        covariance=tuple(tuple(float(v) for v in row) for row in factors.covariance),
        short_end_loadings=_three(factors.loadings[SHORT_END_NODE]),
    )


def _three(values: Sequence[float]) -> tuple[float, float, float]:
    if len(values) != DIMENSION - 1:
        raise ReverseError("three short-end loadings")
    a, b, c = (float(v) for v in values)
    return (a, b, c)


# Direction order ---------------------------------------------------------------------------


def _order(order: Sequence[int] | None, count: int) -> tuple[int, ...]:
    if order is None:
        return tuple(range(count))
    chosen = tuple(order)
    if any(isinstance(j, bool) or not isinstance(j, int | np.integer) for j in chosen):
        raise ReverseError("a direction order lists integer indices")
    values = tuple(int(j) for j in chosen)
    if sorted(values) != list(range(count)):
        raise ReverseError(f"a direction order is a permutation of the {count} directions")
    return values


def order_digest(order: Sequence[int]) -> str:
    """SHA-256 digest of a direction order, as comma-separated decimal indices."""
    return hashlib.sha256(",".join(str(int(j)) for j in order).encode("ascii")).hexdigest()


def preferred_order(count: int, *earlier: Mapping[int, float]) -> tuple[int, ...]:
    """A probe order for a search over a set of ``count`` directions: first the directions
    that failed in earlier searches over the same set (a neighbouring lattice point,
    another policy at the same point, the other ramp), by the least failing radius recorded
    on them, then the others in index order; ties by index.

    Args:
        count: Directions of the set.
        earlier: Failing radius by direction index of each earlier search
            (``ReverseResult.ray_failures``).

    Raises:
        ReverseError: If an index lies outside the set or a radius is not finite.
    """
    least: dict[int, float] = {}
    for record in earlier:
        for index, radius in record.items():
            j = int(index)
            if not 0 <= j < count:
                raise ReverseError(f"direction {j} lies outside a set of {count}")
            value = float(radius)
            if not math.isfinite(value) or value < 0.0:
                raise ReverseError("a failing radius is finite and non-negative")
            least[j] = min(least.get(j, math.inf), value)
    failed = sorted(least, key=lambda j: (least[j], j))
    rest = [j for j in range(count) if j not in least]
    return (*failed, *rest)


# Audit -------------------------------------------------------------------------------------


def violation_rate_bound(
    directions: int, violations: int, confidence: float = AUDIT_CONFIDENCE
) -> float:
    """Exact one-sided upper confidence bound on a violation rate from ``violations`` among
    ``directions`` audited: the Clopper-Pearson bound, the ``confidence`` quantile of the
    beta distribution with parameters ``violations + 1`` and ``directions - violations``;
    1 when every direction (or none) is audited with a violation.

    Raises:
        ReverseError: If the counts are inconsistent or the level outside (0, 1).
    """
    for name, value in (("directions", directions), ("violations", violations)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ReverseError(f"{name} is a non-negative integer, got {value!r}")
    if violations > directions:
        raise ReverseError("violations cannot exceed the directions audited")
    if not 0.0 < confidence < 1.0:
        raise ReverseError("the confidence level lies in (0, 1)")
    if directions == 0 or violations == directions:
        return 1.0
    return float(beta.ppf(confidence, violations + 1, directions - violations))


@dataclass(frozen=True, slots=True)
class AuditCounts:
    """Audit counts of one or more searches, to be pooled over a study.

    Attributes:
        searches: Searches audited.
        directions: Directions audited.
        violations: Directions with a violation.
        searches_with_violation: Searches with at least one violation.
    """

    searches: int = 0
    directions: int = 0
    violations: int = 0
    searches_with_violation: int = 0

    def __post_init__(self) -> None:
        for name in ("searches", "directions", "violations", "searches_with_violation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ReverseError(f"{name} is a non-negative integer, got {value!r}")
        if self.violations > self.directions:
            raise ReverseError("violations cannot exceed the directions audited")
        if self.searches_with_violation > min(self.searches, self.violations):
            raise ReverseError("inconsistent counts of searches with a violation")

    def __add__(self, other: AuditCounts) -> AuditCounts:
        return AuditCounts(
            self.searches + other.searches,
            self.directions + other.directions,
            self.violations + other.violations,
            self.searches_with_violation + other.searches_with_violation,
        )

    def upper_bound(self, confidence: float = AUDIT_CONFIDENCE) -> float:
        """Exact one-sided upper bound on the violation rate per direction."""
        return violation_rate_bound(self.directions, self.violations, confidence)

    def record(self, confidence: float = AUDIT_CONFIDENCE) -> dict[str, object]:
        """Plain-data record with the bound."""
        return {
            "searches": self.searches,
            "directions": self.directions,
            "violations": self.violations,
            "searches_with_violation": self.searches_with_violation,
            "confidence": confidence,
            "violation_rate_upper_bound": self.upper_bound(confidence),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> AuditCounts:
        """The audit counts of a stored search payload.

        Raises:
            ReverseError: If the payload carries no audit counts.
        """
        audit = payload.get("audit")
        if not isinstance(audit, Mapping):
            raise ReverseError("the payload carries no audit")
        counts = audit.get("counts")
        if not isinstance(counts, Mapping):
            raise ReverseError("the payload carries no audit counts")
        values = []
        for name in ("searches", "directions", "violations", "searches_with_violation"):
            value = counts.get(name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ReverseError(f"audit count {name} is an integer")
            values.append(value)
        return cls(*values)


def pool_audits(items: Iterable[ReverseResult | AuditCounts]) -> AuditCounts:
    """Audit counts pooled over searches."""
    total = AuditCounts()
    for item in items:
        total = total + (item.audit_counts if isinstance(item, ReverseResult) else item)
    return total


@dataclass(frozen=True, slots=True)
class AuditRecord:
    """The audit of one search.

    Attributes:
        directions: Indices of the audited directions, in draw order.
        radius: Best radius up to which they were scanned.
        radii: Radii evaluated on each audited direction.
        violating: Audited directions that fail at a radius and survive at a larger one.
    """

    directions: tuple[int, ...]
    radius: float
    radii: tuple[float, ...]
    violating: tuple[int, ...]

    @property
    def counts(self) -> AuditCounts:
        """Counts of this audit."""
        return AuditCounts(1, len(self.directions), len(self.violating), int(bool(self.violating)))


def audit_directions(target: ReverseTarget, count: int, draws: int) -> tuple[int, ...]:
    """The directions audited in a search of ``target`` over a set of ``count``: ``draws``
    distinct indices drawn with equal probability on the direction stream labelled by the
    target's short hash."""
    generator = reverse_generator(REVERSE_DIRECTIONS, _AUDIT_LABEL.format(target.short_hash), 0)
    chosen = generator.choice(count, size=min(draws, count), replace=False)
    return tuple(int(j) for j in chosen)


def audit_radii(radius: float, step: float) -> tuple[float, ...]:
    """Radii of an audit up to ``radius``: every grid point ``k * step`` in ``(0, radius]``,
    then ``radius`` itself when it is not on the grid."""
    if radius <= 0.0:
        return ()
    top = math.floor(radius / step)
    radii = [k * step for k in range(1, top + 1)]
    if top * step < radius:
        radii.append(radius)
    return tuple(radii)


def _violates(fails: Sequence[bool]) -> bool:
    seen = False
    for item in fails:
        if item:
            seen = True
        elif seen:
            return True
    return False


# Results -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvaluatedPoint:
    """One evaluated point of a search.

    Attributes:
        sequence: Order of the request within the search.
        phase: Kind of evaluation.
        whitened: Whitened coordinates.
        moves: Total move in the coordinates of ``SHOCK_COORDINATES``.
        severity: Mahalanobis distance, ``|whitened|``.
        outcome: Outcome of the evaluation.
        direction: Index of the searched direction the point lies on; None off the
            searched directions.
        radius: Radius along that direction; None off the searched directions.
    """

    sequence: int
    phase: Phase
    whitened: tuple[float, ...]
    moves: Moves
    severity: float
    outcome: PointOutcome
    direction: int | None = None
    radius: float | None = None

    @property
    def fails(self) -> bool:
        """Whether the point fails."""
        return self.outcome.fails


def _before(point: EvaluatedPoint, best: EvaluatedPoint | None) -> bool:
    """Whether ``point`` ranks before ``best``: by severity, then direction index (points
    off the searched directions last), then order of evaluation."""
    if best is None:
        return True
    if point.severity != best.severity:
        return point.severity < best.severity
    first = math.inf if point.direction is None else point.direction
    second = math.inf if best.direction is None else best.direction
    return first < second


@dataclass(frozen=True, slots=True)
class VerificationRound:
    """One verification of a candidate.

    Attributes:
        round: Round index, 0 for the first.
        candidate_severity: Severity of the candidate verified.
        radius: Severity of the cone points.
        half_angle: Half-angle of the cone, radians.
        points: Points drawn.
        failing: Cone points that fail.
        closer: Cone points that fail closer than the candidate.
        failures: The failing cone points, in draw order.
    """

    round: int
    candidate_severity: float
    radius: float
    half_angle: float
    points: int
    failing: int
    closer: int
    failures: tuple[EvaluatedPoint, ...]


@dataclass(frozen=True, slots=True)
class Replay:
    """Replay of a reported failure.

    Attributes:
        severity: Severity of the replayed point.
        fails: Whether the replay fails.
        identical: Whether the replay's status and failure record equal the search's.
        outcome: The replay's outcome, from a full run when the replay evaluator runs one.
    """

    severity: float
    fails: bool
    identical: bool
    outcome: PointOutcome | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ReverseResult:
    """Result of one search.

    Attributes:
        target: The search.
        settings: Its settings (the method requested among them).
        geometry: Its direction set and the set's angular resolution.
        status: Computed or not computed within the budget.
        outcome: Failure found, flat-path failure or no failure; None when not computed.
        candidate: The least-severe failure found; None without one.
        least_economic: The least-severe failure found with an unmet amount of at least
            ``NUMERICAL_UNMET_AMOUNT``; None without one.
        convergence: Verification status of the candidate.
        restarts: Replacements of the candidate by a verification.
        verification: Every verification round.
        replays: Replays of the reported failures: the candidate, then the least economic
            failure when it is another point.
        first_failing_step: Least index of the scan grid found failing along a searched
            direction; None without one.
        directions_failing_at_first_step: Directions found failing first at that index.
        directions_failing_within_radius: Directions along which an evaluated point at
            most as severe as the candidate fails.
        requested: Points requested, by kind of evaluation.
        engine_runs: Evaluations computed (requests not answered from the search's own
            record of identical points), replays included.
        failing_points: Distinct failing points evaluated.
        numerical_failing_points: Of those, failures of numerical scale.
        computational_points: Distinct points with a non-financial status.
        short_end_move: 3-month zero-rate move of the candidate, decimal; None without one.
        elapsed_seconds: Wall time of the search.
        reason: Why the search was not computed; empty when computed.
        verification_failures: Every failing verification point, in order.
        method: The method that produced the result: the full scan after a fall-back.
        fell_back: True when a violation of monotonicity sent the search to the full scan.
        searched: False when the caller supplied a flat-path failure.
        audit: The audit; None when none was run.
        order_digest: Digest of the probe order.
        ray_failures: Least failing radius found on each searched direction, by index.
    """

    target: ReverseTarget
    settings: SearchSettings
    geometry: SearchGeometry
    status: SearchStatus
    outcome: Outcome | None
    candidate: EvaluatedPoint | None
    least_economic: EvaluatedPoint | None
    convergence: Convergence
    restarts: int
    verification: tuple[VerificationRound, ...]
    replays: tuple[Replay, ...]
    first_failing_step: int | None
    directions_failing_at_first_step: int
    directions_failing_within_radius: int
    requested: Mapping[str, int]
    engine_runs: int
    failing_points: int
    numerical_failing_points: int
    computational_points: int
    short_end_move: float | None
    elapsed_seconds: float
    reason: str = ""
    verification_failures: tuple[EvaluatedPoint, ...] = field(default=(), repr=False)
    method: SearchMethod = SearchMethod.PROBE_BISECT
    fell_back: bool = False
    searched: bool = True
    audit: AuditRecord | None = None
    order_digest: str = ""
    ray_failures: Mapping[int, float] = field(default_factory=dict, repr=False)

    @property
    def statement(self) -> str:
        """Statement of the result."""
        if self.status is SearchStatus.NOT_COMPUTED or self.outcome is None:
            return STATEMENTS[SearchStatus.NOT_COMPUTED]
        if self.outcome is Outcome.FLAT_PATH_FAILURE and self.searched:
            return "failure on the flat market path; severity zero"
        if self.outcome is Outcome.FAILURE_FOUND and not self.converged:
            return UNCONVERGED_STATEMENT
        return STATEMENTS[self.outcome]

    @property
    def severity(self) -> float | None:
        """Severity of the least-severe failure found."""
        return None if self.candidate is None else self.candidate.severity

    @property
    def converged(self) -> bool:
        """True when a candidate exists and its final verification found no closer
        failure (a flat-path failure, at severity zero, has none); only then may a
        least-severe statement be made."""
        return self.convergence is Convergence.CONVERGED

    @property
    def flat_path_failure(self) -> bool:
        """True when the flat market fails."""
        return self.outcome is Outcome.FLAT_PATH_FAILURE

    @property
    def overstatement_bound(self) -> float | None:
        """Bound on the overstatement of the candidate's severity at the angular
        resolution; None without a candidate."""
        if self.candidate is None:
            return None
        return self.geometry.overstatement_bound(self.candidate.severity)

    @property
    def evaluations(self) -> int:
        """Points requested over every kind of evaluation."""
        return sum(self.requested.values())

    @property
    def audit_counts(self) -> AuditCounts:
        """Audit counts of the search, zero when no audit was run."""
        return AuditCounts() if self.audit is None else self.audit.counts

    def payload(self) -> dict[str, object]:
        """Plain-data record of the search; the measured time is not part of it."""
        target = self.target
        directions = self.geometry.directions
        resolution = self.geometry.resolution
        count = directions.count
        audit = self.audit
        return {
            "target": target.key,
            "target_hash": target.hash,
            "configuration": target.configuration,
            "funding": target.funding.key,
            "standby_limit": float(target.standby_limit),
            "policy": target.policy,
            "ramp_days": target.ramp_days,
            "terms": target.terms.key,
            "sensitivity": target.sensitivity.key,
            "status": str(self.status),
            "reason": self.reason,
            "outcome": None if self.outcome is None else str(self.outcome),
            "statement": self.statement,
            "least_severe_statement": self.converged and self.candidate is not None,
            "converged": self.converged,
            "method": {
                "requested": str(self.settings.method),
                "used": str(self.method),
                "fell_back": self.fell_back,
                "searched": self.searched,
                "probe_batch": self.settings.probe_batch,
                "order_digest": self.order_digest,
            },
            "domain": {
                "radius": self.settings.radius,
                "coordinates": list(SHOCK_COORDINATES),
                "severity": "mahalanobis_ramp_covariance",
                "whitening": "symmetric_square_root",
            },
            "directions": {
                "set": self.geometry.name,
                "total": count,
                "sobol": directions.count_of(DirectionKind.SOBOL),
                "axes": directions.count_of(DirectionKind.AXIS),
                "diagonals": directions.count_of(DirectionKind.DIAGONAL),
                "digest": directions.digest,
            },
            "resolution": {
                "radial": self.settings.radial_resolution,
                "scan_step": self.settings.scan_step,
                "radial_limitation": (
                    "a failure interval narrower than "
                    f"{self.settings.scan_step!r} along a direction can be missed"
                ),
                "angular": resolution.angle,
                "angular_quantile": resolution.quantile,
                "angular_samples": resolution.samples,
                "overstatement_fraction": self.geometry.overstatement_fraction,
                "overstatement_bound": self.overstatement_bound,
            },
            "candidate": None if self.candidate is None else _point_record(self.candidate, target),
            "flat_path_failure": self.flat_path_failure,
            "least_severe_economic": (
                None if self.least_economic is None else _point_record(self.least_economic, target)
            ),
            "short_end_move": self.short_end_move,
            "short_end_inconsistency_per_dealer": (
                None
                if self.short_end_move is None
                else SHORT_END_INCONSISTENCY_PER_UNIT_MOVE * abs(self.short_end_move)
            ),
            "audit": {
                "directions": None if audit is None else list(audit.directions),
                "radius": None if audit is None else audit.radius,
                "radii": 0 if audit is None else len(audit.radii),
                "violating": [] if audit is None else list(audit.violating),
                "counts": self.audit_counts.record(),
            },
            "verification": {
                "status": str(self.convergence),
                "restarts": self.restarts,
                "max_restarts": self.settings.max_restarts,
                "points_per_round": self.settings.verification_points,
                "fraction": self.settings.verification_fraction,
                "rounds": [
                    {
                        "round": item.round,
                        "candidate_severity": item.candidate_severity,
                        "radius": item.radius,
                        "half_angle": item.half_angle,
                        "points": item.points,
                        "failing": item.failing,
                        "closer": item.closer,
                    }
                    for item in self.verification
                ],
                "failures": [_point_record(item, target) for item in self.verification_failures],
            },
            "replay": [
                {"severity": item.severity, "fails": item.fails, "identical": item.identical}
                for item in self.replays
            ],
            "counts": {
                "directions": count,
                "evaluations": self.evaluations,
                "by_kind": {str(phase): int(self.requested.get(str(phase), 0)) for phase in Phase},
                "engine_runs": self.engine_runs,
                "failing_points": self.failing_points,
                "numerical_failing_points": self.numerical_failing_points,
                "economic_failing_points": self.failing_points - self.numerical_failing_points,
                "computational_points": self.computational_points,
                "refinement_cap": self.settings.refinement_evaluations,
            },
            "first_failing_step": self.first_failing_step,
            "first_failing_radius": (
                None
                if self.first_failing_step is None
                else self.first_failing_step * self.settings.scan_step
            ),
            "directions_failing_at_first_step": self.directions_failing_at_first_step,
            "directions_failing_within_radius": self.directions_failing_within_radius,
            "share_failing_within_radius": self.directions_failing_within_radius / count,
            "ray_failures": [[j, self.ray_failures[j]] for j in sorted(self.ray_failures)],
        }


def ray_failures_of(payload: Mapping[str, object]) -> dict[int, float]:
    """The failing radius by direction index of a stored search payload, for
    ``preferred_order``.

    Raises:
        ReverseError: If the payload carries no such list.
    """
    rows = payload.get("ray_failures")
    if not isinstance(rows, list):
        raise ReverseError("the payload carries no ray failures")
    result: dict[int, float] = {}
    for row in rows:
        if not (isinstance(row, list | tuple) and len(row) == 2):
            raise ReverseError("a ray failure is an index and a radius")
        index, radius = row
        if isinstance(index, bool) or not isinstance(index, int):
            raise ReverseError("a ray failure index is an integer")
        if isinstance(radius, bool) or not isinstance(radius, int | float):
            raise ReverseError("a ray failure radius is a number")
        result[index] = float(radius)
    return result


def _failure_record(summary: PathSummary | None) -> dict[str, object] | None:
    if summary is None or summary.status != FAILURE_CODE:
        return None
    return {
        "day": summary.failure_day,
        "position": position_of(summary.failure_position).name.lower(),
        "obligation": str(obligation_class_of(summary.failure_class)),
        "counterparty": party_of(summary.failure_counterparty),
        "amount": summary.failure_amount,
        "unmet_amount": summary.unmet_amount,
        "numerical_scale": bool(summary.numerical_unmet),
        "nav_at_failure": summary.nav_at_failure,
    }


def _point_record(point: EvaluatedPoint, target: ReverseTarget) -> dict[str, object]:
    severity = point.severity
    direction = [value / severity for value in point.whitened] if severity > 0.0 else None
    cell = target.cell(point.moves)
    return {
        "severity": severity,
        "phase": str(point.phase),
        "direction_index": point.direction,
        "whitened": list(point.whitened),
        "direction": direction,
        "moves": dict(zip(SHOCK_COORDINATES, point.moves, strict=True)),
        "cell": cell.key,
        "cell_hash": cell.short_hash,
        "unmet_amount": point.outcome.unmet_amount,
        "numerical_scale": point.outcome.numerical,
        "binding": _failure_record(point.outcome.summary),
    }


# Search ------------------------------------------------------------------------------------


class _BudgetExceededError(Exception):
    """The declared budget ran out before a batch."""


class _AllowanceUsedError(Exception):
    """A refinement reached its cap on evaluations."""


def _moves(row: FloatArray) -> Moves:
    a, b, c, d = (0.0 if value == 0.0 else float(value) for value in row)
    return (a, b, c, d)


class _Work:
    """What every attempt of one search shares: the evaluator, the record of evaluated
    points, the counts by kind and the clock."""

    def __init__(
        self,
        evaluator: BatchEvaluator,
        settings: SearchSettings,
        clock: Callable[[], float],
    ) -> None:
        self.evaluator = evaluator
        self.settings = settings
        self.clock = clock
        self.start = clock()
        self.cache: dict[Moves, PointOutcome] = {}
        self.requested: Counter[str] = Counter()
        self.engine_runs = 0
        self.sequence = 0
        self.failing: set[Moves] = set()
        self.numerical: set[Moves] = set()
        self.computational: set[Moves] = set()

    def check_budget(self) -> None:
        budget = self.settings.budget_seconds
        if budget is not None and self.clock() - self.start > budget:
            raise _BudgetExceededError

    def outcomes(self, moves: Sequence[Moves], phase: Phase) -> list[PointOutcome]:
        self.check_budget()
        pending = list(dict.fromkeys(m for m in moves if m not in self.cache))
        if pending:
            results = self.evaluator(pending)
            if len(results) != len(pending):
                raise ReverseError("the evaluator returned a different number of outcomes")
            for item, outcome in zip(pending, results, strict=True):
                if not isinstance(outcome, PointOutcome):
                    raise ReverseError("an evaluation returns a PointOutcome")
                self.cache[item] = outcome
            self.engine_runs += len(pending)
        self.requested[str(phase)] += len(moves)
        found = [self.cache[item] for item in moves]
        for item, outcome in zip(moves, found, strict=True):
            if outcome.computational:
                self.computational.add(item)
            if outcome.fails:
                self.failing.add(item)
                if outcome.numerical:
                    self.numerical.add(item)
        return found


class _Search:
    """One attempt of a search with one method."""

    def __init__(
        self,
        target: ReverseTarget,
        work: _Work,
        whitening: Whitening,
        geometry: SearchGeometry,
        method: SearchMethod,
    ) -> None:
        self.target = target
        self.work = work
        self.whitening = whitening
        self.geometry = geometry
        self.settings = work.settings
        self.method = method
        self.best: EvaluatedPoint | None = None
        self.best_economic: EvaluatedPoint | None = None
        self.ray_failure = np.full(geometry.directions.count, math.inf)
        self.first_index: dict[int, int] = {}
        self.allowance: int | None = None

    # Evaluation ------------------------------------------------------------------------

    def evaluate(
        self,
        whitened: FloatArray,
        phase: Phase,
        directions: Sequence[int | None] | None = None,
        radii: Sequence[float | None] | None = None,
    ) -> list[EvaluatedPoint]:
        points = np.asarray(whitened, dtype=np.float64).reshape(-1, DIMENSION)
        total = points.shape[0]
        if total == 0:
            return []
        cut = total
        if phase is Phase.REFINEMENT and self.allowance is not None:
            cut = min(total, self.allowance)
            if cut == 0:
                raise _AllowanceUsedError
        labels: list[int | None] = [None] * total if directions is None else list(directions)
        along: list[float | None] = [None] * total if radii is None else list(radii)
        rows = points[:cut]
        moves = [_moves(row) for row in self.whitening.moves(rows)]
        outcomes = self.work.outcomes(moves, phase)
        if phase is Phase.REFINEMENT and self.allowance is not None:
            self.allowance -= cut
        evaluated: list[EvaluatedPoint] = []
        for row, item, outcome, label, radius in zip(
            rows, moves, outcomes, labels[:cut], along[:cut], strict=True
        ):
            point = EvaluatedPoint(
                sequence=self.work.sequence,
                phase=phase,
                whitened=tuple(0.0 if v == 0.0 else float(v) for v in row),
                moves=item,
                severity=float(np.linalg.norm(row)),
                outcome=outcome,
                direction=label,
                radius=radius,
            )
            self.work.sequence += 1
            self.note(point)
            evaluated.append(point)
        if cut < total:
            raise _AllowanceUsedError
        return evaluated

    def ray(
        self, indices: Sequence[int], radii: Sequence[float], phase: Phase
    ) -> list[EvaluatedPoint]:
        """Evaluate points ``radii[i]`` along searched direction ``indices[i]``."""
        vectors = self.geometry.directions.vectors
        rows = np.array([r * vectors[j] for j, r in zip(indices, radii, strict=True)])
        return self.evaluate(rows, phase, list(indices), list(radii))

    def note(self, point: EvaluatedPoint) -> None:
        if not point.fails:
            return
        if point.direction is not None and point.radius is not None:
            j = point.direction
            self.ray_failure[j] = min(self.ray_failure[j], point.radius)
        if _before(point, self.best):
            self.best = point
        if not point.outcome.numerical and _before(point, self.best_economic):
            self.best_economic = point

    def best_severity(self) -> float:
        return math.inf if self.best is None else self.best.severity

    def best_radius(self) -> float:
        """Radius of the candidate along its direction, or the search radius."""
        best = self.best
        if best is None:
            return self.settings.radius
        return best.severity if best.radius is None else best.radius

    def origin(self) -> EvaluatedPoint:
        return self.evaluate(np.zeros((1, DIMENSION)), Phase.ORIGIN)[0]

    # Full scan -------------------------------------------------------------------------

    def scan(self) -> None:
        """Scan every direction one grid radius at a time to the first failing radius,
        then bisect every direction failing there."""
        count = self.geometry.directions.count
        step = self.settings.scan_step
        indices = list(range(count))
        for index in range(1, self.settings.scan_steps + 1):
            radius = index * step
            points = self.ray(indices, [radius] * count, Phase.SCAN)
            failing = [j for j, point in enumerate(points) if point.fails]
            if failing:
                for j in failing:
                    self.first_index[j] = index
                self.bisect_rays(failing, [index] * len(failing))
                return

    def bisect_rays(
        self, failing: Sequence[int], index: Sequence[int]
    ) -> tuple[list[float], list[float]]:
        """Bisect the grid bracket ``((i - 1) step, i step]`` of each failing direction."""
        step = self.settings.scan_step
        vectors = self.geometry.directions.vectors
        return self.bisect(
            [vectors[j] for j in failing],
            [(i - 1) * step for i in index],
            [i * step for i in index],
            Phase.BISECTION,
            list(failing),
        )

    def bisect(
        self,
        units: Sequence[FloatArray],
        low: Sequence[float],
        high: Sequence[float],
        phase: Phase,
        directions: Sequence[int | None] | None = None,
    ) -> tuple[list[float], list[float]]:
        """Bisect each bracket ``(low, high]`` (``high`` failing, ``low`` surviving) to the
        radial resolution, in lockstep; a bracket whose surviving end is not below the
        least severity found is left as it is. Returns the surviving and failing ends."""
        lows = list(low)
        highs = list(high)
        labels: list[int | None] = [None] * len(units) if directions is None else list(directions)
        resolution = self.settings.radial_resolution
        while True:
            best = self.best_severity()
            active = [
                i for i in range(len(units)) if highs[i] - lows[i] > resolution and lows[i] < best
            ]
            if not active:
                return lows, highs
            middles = [0.5 * (lows[i] + highs[i]) for i in active]
            on_ray = [labels[i] for i in active]
            points = self.evaluate(
                np.array([m * units[i] for m, i in zip(middles, active, strict=True)]),
                phase,
                on_ray,
                [
                    m if label is not None else None
                    for m, label in zip(middles, on_ray, strict=True)
                ],
            )
            for i, middle, point in zip(active, middles, points, strict=True):
                if point.fails:
                    highs[i] = middle
                else:
                    lows[i] = middle

    # Probe and bisect ------------------------------------------------------------------

    def probe(self, order: Sequence[int]) -> None:
        """Probe the directions in order, in fixed batches, at the current best radius."""
        batch = self.settings.probe_batch
        for start in range(0, len(order), batch):
            block = list(order[start : start + batch])
            radius = self.best_radius()
            points = self.ray(block, [radius] * len(block), Phase.PROBE)
            failing = [j for j, point in zip(block, points, strict=True) if point.fails]
            if failing:
                self.locate(failing, radius)

    def locate(self, failing: Sequence[int], radius: float) -> None:
        """For directions failing at ``radius``: the first failing grid index by bisection
        over grid indices, then bisection of the grid bracket to the radial resolution."""
        step = self.settings.scan_step
        top = math.ceil(radius / step)
        lo = dict.fromkeys(failing, 0)
        hi = dict.fromkeys(failing, top)
        while True:
            best = self.best_severity()
            active = [j for j in failing if hi[j] - lo[j] > 1 and lo[j] * step < best]
            if not active:
                break
            middles = [(lo[j] + hi[j]) // 2 for j in active]
            points = self.ray(active, [m * step for m in middles], Phase.GRID_BISECTION)
            for j, middle, point in zip(active, middles, points, strict=True):
                if point.fails:
                    hi[j] = middle
                else:
                    lo[j] = middle
        bracketed = [j for j in failing if hi[j] - lo[j] == 1]
        for j in bracketed:
            self.first_index[j] = hi[j]
        if bracketed:
            self.bisect_rays(bracketed, [hi[j] for j in bracketed])

    def audit(self) -> AuditRecord:
        """Scan the audited directions in full grid steps up to the best radius."""
        count = self.geometry.directions.count
        chosen = audit_directions(self.target, count, self.settings.audit_directions)
        radius = self.best_radius()
        radii = audit_radii(radius, self.settings.scan_step)
        if not chosen or not radii:
            return AuditRecord(chosen, radius, radii, ())
        indices = [j for j in chosen for _ in radii]
        points = self.ray(indices, list(radii) * len(chosen), Phase.AUDIT)
        width = len(radii)
        violating = tuple(
            j
            for k, j in enumerate(chosen)
            if _violates([point.fails for point in points[k * width : (k + 1) * width]])
        )
        return AuditRecord(chosen, radius, radii, violating)

    # Refinement and verification -----------------------------------------------------

    def boundaries(self, units: Sequence[FloatArray], radius: float, phase: Phase) -> None:
        """Locate the boundary below a failing point at ``radius`` along each unit
        direction: step down by the scan step to a surviving point (or the origin), then
        bisect; in lockstep over the directions."""
        step = self.settings.scan_step
        count = len(units)
        highs = [radius] * count
        lows = [0.0] * count
        pending = list(range(count))
        while pending:
            trial = [max(highs[i] - step, 0.0) for i in pending]
            points = self.evaluate(
                np.array([t * units[i] for t, i in zip(trial, pending, strict=True)]), phase
            )
            following: list[int] = []
            for i, value, point in zip(pending, trial, points, strict=True):
                if point.fails:
                    highs[i] = value
                    if value > 0.0:
                        following.append(i)
                    else:
                        lows[i] = 0.0
                else:
                    lows[i] = value
            pending = following
        self.bisect(units, lows, highs, phase)

    def refine(self, locate_first: bool) -> None:
        """Compass search on the sphere around the best candidate, capped at the declared
        number of evaluations."""
        best = self.best
        if best is None or best.severity == 0.0:
            return
        self.allowance = self.settings.refinement_evaluations
        try:
            self._refine(locate_first)
        except _AllowanceUsedError:
            pass
        finally:
            self.allowance = None

    def _refine(self, locate_first: bool) -> None:
        best = self.best
        assert best is not None
        if locate_first:
            unit = np.asarray(best.whitened) / best.severity
            self.boundaries([unit], best.severity, Phase.REFINEMENT)
        angle = self.geometry.resolution.angle
        resolution = self.settings.radial_resolution
        while True:
            best = self.best
            assert best is not None
            severity = best.severity
            if angle * severity < resolution:
                return
            probe = severity - resolution
            if probe <= 0.0:
                return
            unit = np.asarray(best.whitened) / severity
            trials = []
            for tangent in tangent_basis(unit):
                for sign in (1.0, -1.0):
                    trial = math.cos(angle) * unit + sign * math.sin(angle) * tangent
                    trials.append(trial / np.linalg.norm(trial))
            points = self.evaluate(probe * np.array(trials), Phase.REFINEMENT)
            failing = [trial for trial, point in zip(trials, points, strict=True) if point.fails]
            if failing:
                self.boundaries(failing, probe, Phase.REFINEMENT)
            assert self.best is not None
            if self.best.severity >= severity:
                angle *= 0.5

    def verify(self) -> tuple[Convergence, int, list[VerificationRound], list[EvaluatedPoint]]:
        settings = self.settings
        half_angle = self.geometry.resolution.angle
        rounds: list[VerificationRound] = []
        failures: list[EvaluatedPoint] = []
        for round_index in range(settings.max_restarts + 1):
            best = self.best
            assert best is not None
            severity = best.severity
            axis = np.asarray(best.whitened) / severity
            generator = reverse_generator(REVERSE_VERIFICATION, self.target.short_hash, round_index)
            cone = cap_directions(axis, half_angle, settings.verification_points, generator)
            radius = settings.verification_fraction * severity
            points = self.evaluate(radius * cone, Phase.VERIFICATION)
            failing = [point for point in points if point.fails]
            closer = [point for point in failing if point.severity < severity]
            failures.extend(failing)
            rounds.append(
                VerificationRound(
                    round=round_index,
                    candidate_severity=severity,
                    radius=radius,
                    half_angle=half_angle,
                    points=len(points),
                    failing=len(failing),
                    closer=len(closer),
                    failures=tuple(failing),
                )
            )
            if not closer:
                return Convergence.CONVERGED, round_index, rounds, failures
            if round_index == settings.max_restarts:
                return Convergence.UNCONVERGED, round_index, rounds, failures
            self.refine(locate_first=True)
        raise AssertionError("unreachable")

    def finish(self) -> tuple[Convergence, int, list[VerificationRound], list[EvaluatedPoint]]:
        """Refinement and verification of the candidate, if any."""
        if self.best is None:
            return Convergence.NOT_APPLICABLE, 0, [], []
        self.refine(locate_first=False)
        return self.verify()

    def directions_within(self) -> int:
        if self.best is None:
            return 0
        return int(np.count_nonzero(self.ray_failure <= self.best.severity + _TIE))

    def first_failing(self) -> tuple[int | None, int]:
        if not self.first_index:
            return None, 0
        least = min(self.first_index.values())
        return least, sum(1 for value in self.first_index.values() if value == least)


def _same_outcome(first: PointOutcome, second: PointOutcome) -> bool:
    """Same status and failure record."""
    if first.fails != second.fails or first.status != second.status:
        return False
    if not _same_float(first.unmet_amount, second.unmet_amount):
        return False
    if (first.summary is None) != (second.summary is None):
        return False
    if first.summary is None or second.summary is None:
        return True
    for name in FAILURE_RECORD_FIELDS:
        a = getattr(first.summary, name)
        b = getattr(second.summary, name)
        if not (_same_float(a, b) if isinstance(a, float) else a == b):
            return False
    return True


def _same_float(first: float, second: float) -> bool:
    return (math.isnan(first) and math.isnan(second)) or first == second


def _replay(work: _Work, evaluator: BatchEvaluator, point: EvaluatedPoint) -> Replay:
    work.check_budget()
    outcome = evaluator([point.moves])[0]
    work.requested[str(Phase.REPLAY)] += 1
    work.engine_runs += 1
    return Replay(
        severity=point.severity,
        fails=outcome.fails,
        identical=_same_outcome(outcome, point.outcome),
        outcome=outcome,
    )


def reverse_search(
    target: ReverseTarget,
    evaluator: BatchEvaluator,
    model: ShockModel,
    *,
    geometry: SearchGeometry | None = None,
    settings: SearchSettings | None = None,
    order: Sequence[int] | None = None,
    flat_path: PointOutcome | None = None,
    replay_evaluator: BatchEvaluator | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> ReverseResult:
    """Search for the least-severe failing market shock of a target.

    Args:
        target: Configuration, policy, lattice point, standby limit, ramp length, terms
            and sensitivity of the search.
        evaluator: Evaluates batches of moves in order: ``SerialEvaluator`` or
            ``PoolEvaluator`` around an ``Evaluation``.
        model: The full-sample factor covariance and short-end loadings.
        geometry: Searched direction set with its angular resolution
            (``search_geometry(256)`` or ``search_geometry(1024)``); the 1,024 set when None.
        settings: Declared settings; the defaults are those of the study.
        order: Order in which the probe tries the directions, a permutation of their
            indices (``preferred_order``); index order when None. On a region where failure
            is monotone along every direction it changes only the work, not the result.
        flat_path: The known outcome of the flat market at this target. A failure is
            returned as the flat-path result at severity zero without any evaluation; a
            survival spares the evaluation of the origin.
        replay_evaluator: Evaluator of the replays; ``evaluator`` when None. Use a full
            run (``EngineEvaluation.full_run``) when evaluations stop at the first failure.
        clock: Clock of the budget and the measured time, seconds.

    Returns:
        The result: candidate, audit, verification, replays, coverage and resolution, or a
        not-computed result when the budget ran out.

    Raises:
        ReverseError: If an input is invalid.
    """
    if not isinstance(target, ReverseTarget):
        raise ReverseError("a search needs a ReverseTarget")
    chosen = SearchSettings() if settings is None else settings
    shared = search_geometry() if geometry is None else geometry
    sequence = _order(order, shared.directions.count)
    replayer = evaluator if replay_evaluator is None else replay_evaluator
    work = _Work(evaluator, chosen, clock)
    if flat_path is not None:
        if not isinstance(flat_path, PointOutcome):
            raise ReverseError("a flat-path outcome is a PointOutcome")
        if flat_path.fails:
            return _flat_result(target, chosen, shared, work, flat_path, sequence)
        work.cache[_moves(np.zeros(DIMENSION))] = flat_path
    try:
        return _run(target, work, model, shared, sequence, replayer)
    except _BudgetExceededError:
        return _not_computed(target, work, shared, sequence)


def _flat_result(
    target: ReverseTarget,
    settings: SearchSettings,
    geometry: SearchGeometry,
    work: _Work,
    outcome: PointOutcome,
    order: Sequence[int],
    *,
    searched: bool = False,
    point: EvaluatedPoint | None = None,
    replays: tuple[Replay, ...] = (),
) -> ReverseResult:
    origin = (
        EvaluatedPoint(
            sequence=0,
            phase=Phase.ORIGIN,
            whitened=(0.0,) * DIMENSION,
            moves=(0.0, 0.0, 0.0, 0.0),
            severity=0.0,
            outcome=outcome,
        )
        if point is None
        else point
    )
    count = geometry.directions.count
    return ReverseResult(
        target=target,
        settings=settings,
        geometry=geometry,
        status=SearchStatus.COMPUTED,
        outcome=Outcome.FLAT_PATH_FAILURE,
        candidate=origin,
        least_economic=None if outcome.numerical else origin,
        convergence=Convergence.CONVERGED,
        restarts=0,
        verification=(),
        replays=replays,
        first_failing_step=0,
        directions_failing_at_first_step=count,
        directions_failing_within_radius=count,
        requested=dict(work.requested),
        engine_runs=work.engine_runs,
        failing_points=len(work.failing),
        numerical_failing_points=len(work.numerical),
        computational_points=len(work.computational),
        short_end_move=0.0,
        elapsed_seconds=work.clock() - work.start,
        method=settings.method,
        searched=searched,
        order_digest=order_digest(order),
        ray_failures=dict.fromkeys(range(count), 0.0),
    )


def _run(
    target: ReverseTarget,
    work: _Work,
    model: ShockModel,
    geometry: SearchGeometry,
    order: Sequence[int],
    replayer: BatchEvaluator,
) -> ReverseResult:
    settings = work.settings
    whitening = model.whitening(target.ramp_days)
    search = _Search(target, work, whitening, geometry, settings.method)
    origin = search.origin()
    if origin.fails:
        replay = _replay(work, replayer, origin)
        return _flat_result(
            target,
            settings,
            geometry,
            work,
            origin.outcome,
            order,
            searched=True,
            point=origin,
            replays=(replay,),
        )
    audit: AuditRecord | None = None
    fell_back = False
    if settings.method is SearchMethod.PROBE_BISECT:
        search.probe(order)
        audit = search.audit()
        if audit.violating:
            fell_back = True
            search = _Search(target, work, whitening, geometry, SearchMethod.FULL_SCAN)
            search.scan()
    else:
        search.scan()
    convergence, restarts, rounds, failures = search.finish()
    candidate = search.best
    economic = search.best_economic
    replays: list[Replay] = []
    if candidate is not None:
        replays.append(_replay(work, replayer, candidate))
        if economic is not None and economic.moves != candidate.moves:
            replays.append(_replay(work, replayer, economic))
    step, at_step = search.first_failing()
    rays = {j: float(r) for j, r in enumerate(search.ray_failure) if math.isfinite(r)}
    return ReverseResult(
        target=target,
        settings=settings,
        geometry=geometry,
        status=SearchStatus.COMPUTED,
        outcome=Outcome.NO_FAILURE_FOUND if candidate is None else Outcome.FAILURE_FOUND,
        candidate=candidate,
        least_economic=economic,
        convergence=convergence,
        restarts=restarts,
        verification=tuple(rounds),
        replays=tuple(replays),
        first_failing_step=step,
        directions_failing_at_first_step=at_step,
        directions_failing_within_radius=search.directions_within(),
        requested=dict(work.requested),
        engine_runs=work.engine_runs,
        failing_points=len(work.failing),
        numerical_failing_points=len(work.numerical),
        computational_points=len(work.computational),
        short_end_move=None if candidate is None else model.short_end_move(candidate.moves),
        elapsed_seconds=work.clock() - work.start,
        verification_failures=tuple(failures),
        method=search.method,
        fell_back=fell_back,
        audit=audit,
        order_digest=order_digest(order),
        ray_failures=rays,
    )


def _not_computed(
    target: ReverseTarget, work: _Work, geometry: SearchGeometry, order: Sequence[int]
) -> ReverseResult:
    return ReverseResult(
        target=target,
        settings=work.settings,
        geometry=geometry,
        status=SearchStatus.NOT_COMPUTED,
        outcome=None,
        candidate=None,
        least_economic=None,
        convergence=Convergence.NOT_APPLICABLE,
        restarts=0,
        verification=(),
        replays=(),
        first_failing_step=None,
        directions_failing_at_first_step=0,
        directions_failing_within_radius=0,
        requested=dict(work.requested),
        engine_runs=work.engine_runs,
        failing_points=len(work.failing),
        numerical_failing_points=len(work.numerical),
        computational_points=len(work.computational),
        short_end_move=None,
        elapsed_seconds=work.clock() - work.start,
        reason="budget",
        method=work.settings.method,
        order_digest=order_digest(order),
    )


# Storage -----------------------------------------------------------------------------------


def evidence_summaries(result: ReverseResult) -> tuple[tuple[EvaluatedPoint, PathSummary], ...]:
    """The summaries stored as evidence: the full-run summary of each replayed failure (the
    candidate, then the least economic failure when it is another point), or, for a
    flat-path failure supplied by the caller, the summary supplied.

    Raises:
        ReverseError: If an evidence point carries no engine summary.
    """
    candidate = result.candidate
    if candidate is None:
        return ()
    points = [candidate]
    economic = result.least_economic
    if economic is not None and economic.moves != candidate.moves:
        points.append(economic)
    evidence: list[tuple[EvaluatedPoint, PathSummary]] = []
    for index, point in enumerate(points):
        if index < len(result.replays):
            outcome = result.replays[index].outcome
        else:
            outcome = point.outcome if not result.searched else None
        summary = None if outcome is None else outcome.summary
        if summary is None:
            raise ReverseError("an evidence point needs the engine summary of its path")
        evidence.append((point, summary))
    return tuple(evidence)


def repeat_record_name(target: ReverseTarget) -> str:
    """Name of the record of a search repeated with the full scan."""
    return f"{target.short_hash}-{REPEAT_NAME_SUFFIX}"


def store_search(
    store: StudyStore,
    result: ReverseResult,
    run_id: str,
    *,
    name: str | None = None,
    supersedes: Mapping[str, object] | None = None,
) -> tuple[Path, ...]:
    """Store a search: its record (kind ``reverse``, named by the target's short hash
    unless ``name`` is given), the full-run summary row of each reported failure as the
    single chunk of its deterministic cell, and the measured time as an unpublished record
    of the same name.

    Args:
        store: Storage of the study.
        result: The search.
        run_id: Run identifier of the record.
        name: Record name; the target's short hash when None.
        supersedes: Block naming the record this one supersedes and why, stored under
            ``SUPERSEDES``; none when None.

    Returns:
        The files written: the record, the chunks, the timing record.

    Raises:
        ReverseError: If an evidence point carries no engine summary.
        StorageError: If a stored chunk differs from the one computed.
    """
    target = result.target
    record_name = target.short_hash if name is None else name
    evidence = evidence_summaries(result)
    payload = result.payload()
    if supersedes is not None:
        payload[SUPERSEDES] = dict(supersedes)
    written = [
        store.write_record(
            Envelope(REVERSE_RECORD_KIND, REVERSE_SCHEMA_VERSION, run_id, payload),
            record_name,
        )
    ]
    for point, summary in evidence:
        cell = target.cell(point.moves)
        written.append(
            store.write_chunk(cell, PathRole.FINAL, 0, ChunkSpan(0, 1), summary_array([summary]))
        )
    timing = Envelope(
        REVERSE_TIMING_KIND,
        REVERSE_SCHEMA_VERSION,
        run_id,
        {
            "target": target.key,
            "elapsed_seconds": result.elapsed_seconds,
            "evaluations": result.evaluations,
            "engine_runs": result.engine_runs,
        },
    )
    written.append(store.write_record(timing, record_name, published=False))
    return tuple(written)


def supersession_marker(successor: str, reason: RepeatReason) -> dict[str, object]:
    """The marker of a record superseded by the record ``successor`` of kind ``reverse``."""
    reason = RepeatReason(reason)
    return {
        "record": f"{REVERSE_RECORD_KIND}/{successor}",
        "reason": REPEAT_STATEMENTS[reason],
        "basis": str(reason),
        "statement": (
            "superseded: this result is kept as computed; the current result of the search "
            "is the record named here"
        ),
    }


def mark_superseded(
    store: StudyStore, target: ReverseTarget, successor: str, reason: RepeatReason
) -> Path:
    """Mark the stored record of a search superseded by the record ``successor``: the
    record is rewritten with the marker under ``SUPERSEDED_BY`` and is otherwise unchanged.
    Marking a record again with the same marker changes nothing.

    Raises:
        ReverseError: If the record is not stored, holds another search, or is already
            superseded by another record.
    """
    path = store.record_path(REVERSE_RECORD_KIND, target.short_hash)
    found = store.read_record(
        REVERSE_RECORD_KIND, target.short_hash, schema_version=REVERSE_SCHEMA_VERSION
    )
    if found is None:
        raise ReverseError(f"the record {target.short_hash} is not stored")
    if found.payload.get("target") != target.key:
        raise ReverseError(f"the record {target.short_hash} holds another search")
    marker = supersession_marker(successor, reason)
    existing = found.payload.get(SUPERSEDED_BY)
    if existing is not None:
        if existing != marker:
            raise ReverseError(f"the record {target.short_hash} is superseded by another record")
        return path
    payload = {**found.payload, SUPERSEDED_BY: marker}
    return store.write_record(
        Envelope(found.kind, found.schema_version, found.run_id, payload), target.short_hash
    )


def without_supersession(payload: Mapping[str, object]) -> dict[str, object]:
    """A stored search payload without the marker of its supersession: the payload the
    search wrote."""
    return {k: v for k, v in payload.items() if k != SUPERSEDED_BY}


__all__ = [
    "AUDIT_CONFIDENCE",
    "AUDIT_DIRECTIONS",
    "FAILURE_RECORD_FIELDS",
    "LARGE_SET_SOBOL",
    "MAX_RESTARTS",
    "PROBE_BATCH",
    "RADIAL_RESOLUTION",
    "REFINEMENT_EVALUATIONS",
    "REPEAT_NAME_SUFFIX",
    "REPEAT_STATEMENTS",
    "REVERSE_RECORD_KIND",
    "REVERSE_SCHEMA_VERSION",
    "REVERSE_TIMING_KIND",
    "SCAN_STEP",
    "SEARCH_RADIUS",
    "SHORT_END_INCONSISTENCY_PER_UNIT_MOVE",
    "SMALL_SET_SOBOL",
    "STATEMENTS",
    "SUPERSEDED_BY",
    "SUPERSEDES",
    "UNCONVERGED_STATEMENT",
    "VERIFICATION_FRACTION",
    "VERIFICATION_POINTS",
    "AuditCounts",
    "AuditRecord",
    "BatchEvaluator",
    "Convergence",
    "EngineEvaluation",
    "EvaluatedPoint",
    "Evaluation",
    "Moves",
    "Outcome",
    "Phase",
    "PointOutcome",
    "PoolEvaluator",
    "RepeatReason",
    "Replay",
    "ReverseError",
    "ReverseResult",
    "ScanEstimate",
    "SearchGeometry",
    "SearchMethod",
    "SearchSettings",
    "SearchStatus",
    "SerialEvaluator",
    "ShockModel",
    "VerificationRound",
    "audit_directions",
    "audit_radii",
    "evidence_summaries",
    "full_scan_evaluations",
    "mark_superseded",
    "order_digest",
    "pool_audits",
    "preferred_order",
    "ray_failures_of",
    "repeat_record_name",
    "reverse_search",
    "search_geometry",
    "shock_model",
    "store_search",
    "study_sobol_count",
    "supersession_marker",
    "violation_rate_bound",
    "without_supersession",
]
