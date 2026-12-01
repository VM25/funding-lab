"""Execution of the reverse-stress searches of the plan on a shared pool of worker processes.

Every search of the plan is a ``study.SearchWork``. A search whose flat market fails (from
the stored flat-market cell of design A) is recorded as a flat-path failure at severity
zero without any evaluation. Every other search runs ``reverse.reverse_search`` with:

* its direction set (``reverse.search_geometry``) and the full-sample shock model;
* the stored flat-market outcome, which spares the evaluation of the origin;
* the probe order of ``reverse.preferred_order`` from the stored records of the searches
  it names in ``after``, which are complete before it starts (records of searches that
  did not search, a supplied flat-path failure, are left out);
* evaluations that stop at the first failure, and replays on full runs.

Searches run concurrently, at most ``concurrency`` at a time, each started in plan order as
soon as the searches it names are stored. Their points are evaluated on one pool of worker
processes shared by every running search; each batch is returned in its order, so a
search's result depends on nothing but its inputs, whatever the number of workers or of
concurrent searches. A search is stored (``reverse.store_search``) as it finishes and a
stored search is never run again, so a resumed session repeats no completed search and
gives byte-identical records.

Repetition with the full scan. ``select_repeats`` chooses stored searches to repeat: every
searched search of a policy whose lattice point belongs to a class given by coordinate
values (``PointClass``), in one family (``SearchFamily``: configuration, ramp length and
direction set) or in all, and any search listed by key; a search whose flat market fails
or that already used the full scan is skipped. ``run_repeats`` runs each with the full scan
on the same direction set, shock definition and evaluator as the earlier search, stores
the result as a new record naming the record it supersedes and the reason, and marks the
earlier record superseded; a repeat whose new record is stored is not run again, so a
session can be stopped and resumed.
"""

from __future__ import annotations

import concurrent.futures as cf
import math
import multiprocessing
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol

from marginbound.stress.cells import Cell, CellResolver, ReverseTarget
from marginbound.stress.reverse import (
    FAILURE_CODE,
    REPEAT_STATEMENTS,
    REVERSE_RECORD_KIND,
    REVERSE_SCHEMA_VERSION,
    SUPERSEDED_BY,
    BatchEvaluator,
    EngineEvaluation,
    Moves,
    PointOutcome,
    RepeatReason,
    ReverseError,
    ReverseResult,
    ScanEstimate,
    SearchMethod,
    SearchSettings,
    SerialEvaluator,
    ShockModel,
    full_scan_evaluations,
    mark_superseded,
    preferred_order,
    ray_failures_of,
    repeat_record_name,
    reverse_search,
    search_geometry,
    store_search,
)
from marginbound.stress.runner import RunnerError, read_cell_rows
from marginbound.stress.storage import StorageError, StudyStore
from marginbound.stress.study import SearchWork, expected_evaluations
from marginbound.stress.summary import row

EVALUATION_CACHE_SIZE: Final = 32
"""Engine evaluations a worker keeps, by target and kind of run."""


class SearchError(RuntimeError):
    """Raised when a search cannot be started or stored."""


# Worker processes ----------------------------------------------------------------------------

_RESOLVER: list[CellResolver] = []
_EVALUATIONS: OrderedDict[tuple[str, bool], EngineEvaluation] = OrderedDict()


def _initialise(resolver_factory: Callable[[], CellResolver]) -> None:
    _RESOLVER.clear()
    _RESOLVER.append(resolver_factory())
    _EVALUATIONS.clear()


def _evaluation(target: ReverseTarget, full: bool) -> EngineEvaluation:
    key = (target.key, full)
    found = _EVALUATIONS.get(key)
    if found is not None:
        _EVALUATIONS.move_to_end(key)
        return found
    evaluation = EngineEvaluation(target, _RESOLVER[0])
    if full:
        evaluation = evaluation.full_run()
    _EVALUATIONS[key] = evaluation
    while len(_EVALUATIONS) > EVALUATION_CACHE_SIZE:
        _EVALUATIONS.popitem(last=False)
    return evaluation


def _evaluate(target: ReverseTarget, full: bool, moves: Moves) -> tuple[PointOutcome, float]:
    started = time.perf_counter()
    outcome = _evaluation(target, full)(moves)
    return outcome, time.perf_counter() - started


# Shared pool ---------------------------------------------------------------------------------


@dataclass
class EvaluationCounts:
    """Evaluations computed by a pool and the worker-seconds they took, by cost class."""

    evaluations: dict[str, int] = field(default_factory=dict)
    machine_seconds: dict[str, float] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, kind: str, count: int, seconds: float) -> None:
        """Count a batch."""
        with self.lock:
            self.evaluations[kind] = self.evaluations.get(kind, 0) + count
            self.machine_seconds[kind] = self.machine_seconds.get(kind, 0.0) + seconds

    def snapshot(self) -> tuple[dict[str, float], dict[str, int]]:
        """Worker-seconds and evaluations so far, by cost class."""
        with self.lock:
            return dict(self.machine_seconds), dict(self.evaluations)

    def seconds_per_evaluation(self) -> dict[str, float]:
        """Measured worker-seconds an evaluation, by cost class."""
        with self.lock:
            return {
                k: self.machine_seconds[k] / n
                for k, n in self.evaluations.items()
                if n > 0 and self.machine_seconds.get(k, 0.0) > 0.0
            }


def evaluation_class(target: ReverseTarget) -> str:
    """Cost class of a search's evaluations: that of the deterministic cells of its policy."""
    return "rolling_horizon_scenario" if target.policy == "rolling_horizon" else "rule_scenario"


class SearchPool:
    """Engine evaluations of every running search on one pool of worker processes (none
    when ``workers`` is 0: evaluations run in the calling thread).

    Args:
        resolver_factory: Picklable callable that builds the cell resolver, once in every
            worker.
        workers: Worker processes.
    """

    def __init__(self, resolver_factory: Callable[[], CellResolver], workers: int) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
            raise SearchError(f"workers is a non-negative integer, got {workers!r}")
        self.workers = workers
        self.counts = EvaluationCounts()
        self._resolver_factory = resolver_factory
        self._serial: CellResolver | None = None
        self._pool: cf.ProcessPoolExecutor | None = None
        if workers > 0:
            self._pool = cf.ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialise,
                initargs=(resolver_factory,),
            )

    def evaluator(self, target: ReverseTarget, *, full: bool = False) -> BatchEvaluator:
        """Batch evaluator of a target's points; ``full`` runs every day of the horizon."""
        kind = evaluation_class(target)
        if self._pool is None:
            if self._serial is None:
                self._serial = self._resolver_factory()
            evaluation = EngineEvaluation(target, self._serial)
            single = SerialEvaluator(evaluation.full_run() if full else evaluation)

            def serial(batch: Sequence[Moves], /) -> list[PointOutcome]:
                started = time.perf_counter()
                found = single(batch)
                self.counts.add(kind, len(batch), time.perf_counter() - started)
                return found

            return serial
        pool = self._pool

        def parallel(batch: Sequence[Moves], /) -> list[PointOutcome]:
            futures = [pool.submit(_evaluate, target, full, moves) for moves in batch]
            found = [future.result() for future in futures]
            self.counts.add(kind, len(found), math.fsum(seconds for _, seconds in found))
            return [outcome for outcome, _ in found]

        return parallel

    def close(self) -> None:
        """Shut the pool down."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None


# Stored searches -----------------------------------------------------------------------------


def stored_search(store: StudyStore, target: ReverseTarget) -> Mapping[str, object] | None:
    """The stored record of a search; None when it has not been stored."""
    try:
        found = store.read_record(
            REVERSE_RECORD_KIND, target.short_hash, schema_version=REVERSE_SCHEMA_VERSION
        )
    except StorageError as exc:
        raise SearchError(f"{target.short_hash}: {exc}") from None
    if found is None:
        return None
    if found.payload.get("target") != target.key:
        raise SearchError(f"the record {target.short_hash} holds another search")
    return found.payload


def flat_outcome(store: StudyStore, cell: Cell) -> PointOutcome | None:
    """The stored flat-market outcome of a search's point; None before design A stored it."""
    try:
        rows = read_cell_rows(store, cell)
    except RunnerError:
        return None
    summary = row(rows, 0)
    return PointOutcome(
        fails=summary.status == FAILURE_CODE,
        status=summary.status,
        unmet_amount=summary.unmet_amount,
        summary=summary,
    )


def probe_order(
    store: StudyStore,
    work: SearchWork,
    count: int,
    targets: Mapping[str, ReverseTarget],
) -> tuple[int, ...]:
    """Probe order of a search from the stored records of the searches it names: the
    directions that failed there first, by least failing radius.

    Raises:
        SearchError: If a named search is unknown or not stored.
    """
    earlier: list[dict[int, float]] = []
    for key in work.after:
        target = targets.get(key)
        if target is None:
            raise SearchError(f"{work.target.short_hash} names an unknown search")
        payload = stored_search(store, target)
        if payload is None:
            raise SearchError(
                f"search {target.short_hash} is needed before {work.target.short_hash}"
            )
        method = payload.get("method")
        if isinstance(method, Mapping) and method.get("searched") is False:
            continue
        earlier.append(ray_failures_of(payload))
    return preferred_order(count, *earlier)


def run_search(
    work: SearchWork,
    store: StudyStore,
    pool: SearchPool,
    model: ShockModel,
    run_id: str,
    targets: Mapping[str, ReverseTarget],
) -> ReverseResult:
    """Run one search of the plan and store it.

    Raises:
        SearchError: If its flat-market cell or a search it names is not stored.
    """
    flat = flat_outcome(store, work.flat_cell)
    if flat is None:
        raise SearchError(f"the flat-market cell of {work.target.short_hash} is not stored")
    geometry = search_geometry(work.sobol)
    order = probe_order(store, work, geometry.directions.count, targets)
    result = reverse_search(
        work.target,
        pool.evaluator(work.target),
        model,
        geometry=geometry,
        order=order,
        flat_path=flat,
        replay_evaluator=pool.evaluator(work.target, full=True),
    )
    store_search(store, result, run_id)
    return result


# Scheduling ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SearchSession:
    """What a session of searches did.

    Attributes:
        completed: Searches run and stored in the session, by key.
        evaluations: Evaluations requested by those searches.
        machine_seconds: Worker-seconds of their evaluations, by cost class.
        evaluations_by_class: Engine evaluations computed, by cost class.
        wall_seconds: Elapsed time of the session.
        stopped: Whether the session stopped before every search was stored.
    """

    completed: tuple[str, ...]
    evaluations: int
    machine_seconds: Mapping[str, float]
    evaluations_by_class: Mapping[str, int]
    wall_seconds: float
    stopped: bool


def pending_searches(store: StudyStore, works: Sequence[SearchWork]) -> tuple[SearchWork, ...]:
    """Searches of the plan not yet stored, in plan order."""
    return tuple(w for w in works if stored_search(store, w.target) is None)


def remaining_evaluations(store: StudyStore, works: Sequence[SearchWork]) -> dict[str, int]:
    """Expected evaluations of the searches not yet stored, by cost class: none for a
    search whose stored flat market fails, ``study.expected_evaluations`` otherwise."""
    out: dict[str, int] = {}
    for work in pending_searches(store, works):
        flat = flat_outcome(store, work.flat_cell)
        if flat is not None and flat.fails:
            continue
        kind = evaluation_class(work.target)
        out[kind] = out.get(kind, 0) + expected_evaluations(work.sobol)
    return out


def run_searches(
    works: Sequence[SearchWork],
    store: StudyStore,
    pool: SearchPool,
    model: ShockModel,
    run_id: str,
    *,
    concurrency: int,
    should_stop: Callable[[], bool] = lambda: False,
    on_done: Callable[[SearchWork, ReverseResult], None] | None = None,
) -> SearchSession:
    """Run every search of the plan not yet stored, concurrently, each once the searches it
    names are stored; stop starting searches when ``should_stop`` says so, and return when
    the running ones are stored.

    Raises:
        SearchError: If a search cannot be run or stored.
    """
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise SearchError("the concurrency is a positive integer")
    targets = {w.key: w.target for w in works}
    started = time.perf_counter()
    before = dict(pool.counts.machine_seconds), dict(pool.counts.evaluations)
    pending = list(pending_searches(store, works))
    keys = {w.key for w in works}
    finished = {w.key for w in works} - {w.key for w in pending}
    running: dict[cf.Future[ReverseResult], SearchWork] = {}
    completed: list[str] = []
    evaluations = 0
    stopped = False
    with cf.ThreadPoolExecutor(max_workers=concurrency) as threads:
        while pending or running:
            if not stopped and should_stop():
                stopped = True
            if not stopped:
                for work in list(pending):
                    if len(running) >= concurrency:
                        break
                    if all(k in finished or k not in keys for k in work.after):
                        pending.remove(work)
                        future = threads.submit(
                            run_search, work, store, pool, model, run_id, targets
                        )
                        running[future] = work
            if not running:
                if stopped or not pending:
                    break
                raise SearchError("no pending search can start: a search it names is missing")
            done, _ = cf.wait(tuple(running), return_when=cf.FIRST_COMPLETED)
            for future in done:
                work = running.pop(future)
                result = future.result()
                finished.add(work.key)
                completed.append(work.key)
                evaluations += result.evaluations
                if on_done is not None:
                    on_done(work, result)
    seconds = {k: v - before[0].get(k, 0.0) for k, v in pool.counts.machine_seconds.items()}
    counts = {k: v - before[1].get(k, 0) for k, v in pool.counts.evaluations.items()}
    return SearchSession(
        completed=tuple(completed),
        evaluations=evaluations,
        machine_seconds=seconds,
        evaluations_by_class=counts,
        wall_seconds=time.perf_counter() - started,
        stopped=stopped and bool(pending),
    )


# Repetition with the full scan ---------------------------------------------------------------

POINT_COORDINATES: Final = ("rho", "h", "k", "renew", "m", "standby")
"""Coordinates of a lattice-point class: overnight rollover, repo haircut, uncommitted
availability, term renewal (0 or 1), independent-amount multiplier and standby limit."""
SKIP_FLAT: Final = "the flat market fails: not searched"
SKIP_FULL_SCAN: Final = "already searched with the full scan after its audit"
EXPECTATION_BASIS: Final = (
    "expected evaluations assume the full scan first fails at the least failing radius "
    "recorded on any direction by the earlier search, or by a search of the same family "
    "and policy at a point of the same class that used the full scan, rounded up to the "
    "0.25 grid (the whole ball when none is recorded); at_most is the largest number the "
    "method can request"
)


def point_coordinates(target: ReverseTarget) -> dict[str, float]:
    """The coordinates ``POINT_COORDINATES`` of a search's lattice point."""
    funding = target.funding
    return {
        "rho": funding.overnight_rollover,
        "h": funding.repo_haircut,
        "k": funding.uncommitted_availability,
        "renew": float(funding.term_renewal),
        "m": funding.ia_multiplier,
        "standby": float(target.standby_limit),
    }


@dataclass(frozen=True, slots=True)
class PointClass:
    """A class of lattice points given by values of some of their coordinates.

    Attributes:
        values: Coordinate name and value, in the order of ``POINT_COORDINATES``.
    """

    values: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        names = [name for name, _ in self.values]
        if not names:
            raise SearchError("a lattice-point class gives at least one coordinate")
        if len(set(names)) != len(names) or any(n not in POINT_COORDINATES for n in names):
            raise SearchError(f"lattice-point coordinates are among {POINT_COORDINATES}")
        if any(not math.isfinite(value) for _, value in self.values):
            raise SearchError("a coordinate value is finite")
        order = {name: index for index, name in enumerate(POINT_COORDINATES)}
        object.__setattr__(
            self,
            "values",
            tuple(sorted(((n, float(v)) for n, v in self.values), key=lambda i: order[i[0]])),
        )

    @classmethod
    def parse(cls, text: str) -> PointClass:
        """The class of a text such as ``rho=0,k=1``.

        Raises:
            SearchError: If the text is not such a list.
        """
        values: list[tuple[str, float]] = []
        for part in text.split(","):
            name, sep, value = part.strip().partition("=")
            if not sep:
                raise SearchError(f"a lattice-point class lists name=value pairs, got {text!r}")
            try:
                values.append((name.strip(), float(value)))
            except ValueError:
                raise SearchError(f"{name.strip()}: {value!r} is not a number") from None
        return cls(tuple(values))

    @property
    def text(self) -> str:
        """Canonical text."""
        return ",".join(f"{name}={value!r}" for name, value in self.values)

    def contains(self, target: ReverseTarget) -> bool:
        """Whether the search's lattice point belongs to the class."""
        coordinates = point_coordinates(target)
        return all(coordinates[name] == value for name, value in self.values)

    def as_record(self) -> dict[str, float]:
        """Plain-data form."""
        return dict(self.values)


@dataclass(frozen=True, slots=True)
class SearchFamily:
    """Searches of one configuration and ramp length over one direction set.

    Attributes:
        configuration: Grid identifier.
        ramp_days: Ramp length.
        sobol: Scrambled Sobol directions of the set.
    """

    configuration: str
    ramp_days: int
    sobol: int

    @classmethod
    def parse(cls, text: str) -> SearchFamily:
        """The family of a text ``configuration:ramp:sobol``, such as
        ``lev14-cash10:5:256``.

        Raises:
            SearchError: If the text is not of that form.
        """
        parts = text.split(":")
        if len(parts) != 3 or not parts[0]:
            raise SearchError(f"a family is configuration:ramp:sobol, got {text!r}")
        try:
            return cls(parts[0], int(parts[1]), int(parts[2]))
        except ValueError:
            raise SearchError(f"a family's ramp and set size are integers, got {text!r}") from None

    @property
    def text(self) -> str:
        """Canonical text."""
        return f"{self.configuration}:{self.ramp_days}:{self.sobol}"

    def contains(self, work: SearchWork) -> bool:
        """Whether a search of the plan belongs to the family."""
        target = work.target
        return (
            target.configuration == self.configuration
            and target.ramp_days == self.ramp_days
            and work.sobol == self.sobol
        )


@dataclass(frozen=True, slots=True)
class RepeatSelection:
    """Which stored searches to repeat with the full scan.

    Attributes:
        policy: Policy of the searches selected by class.
        classes: Lattice-point classes; every searched search of ``policy`` at a point of
            any of them is selected.
        family: Family the class selection is limited to; every family when None.
        keys: Searches listed by target key or short hash, selected whatever their class.
    """

    policy: str | None = None
    classes: tuple[PointClass, ...] = ()
    family: SearchFamily | None = None
    keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.classes and not self.policy:
            raise SearchError("a selection by lattice-point class names its policy")
        if not self.classes and not self.keys:
            raise SearchError("a selection gives a lattice-point class or a search")
        if self.family is not None and not self.classes:
            raise SearchError("a family limits a selection by lattice-point class")

    def class_of(self, work: SearchWork) -> PointClass | None:
        """The first class of the selection holding a search; None when it is not
        selected by class."""
        if work.target.policy != self.policy:
            return None
        if self.family is not None and not self.family.contains(work):
            return None
        for item in self.classes:
            if item.contains(work.target):
                return item
        return None

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "policy": self.policy,
            "classes": [c.text for c in self.classes],
            "family": None if self.family is None else self.family.text,
            "listed": list(self.keys),
        }


def _method(payload: Mapping[str, object]) -> Mapping[str, object]:
    method = payload.get("method")
    return method if isinstance(method, Mapping) else {}


def _severity(item: object) -> float | None:
    if not isinstance(item, Mapping):
        return None
    value = item.get("severity")
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def earlier_summary(payload: Mapping[str, object]) -> dict[str, object]:
    """What a superseded search found, as stored: outcome, statement, the least-severe
    failure found and whether it is of numerical scale, the least-severe economically
    significant failure, convergence, method and audit."""
    candidate = payload.get("candidate")
    audit = payload.get("audit")
    method = _method(payload)
    return {
        "outcome": payload.get("outcome"),
        "statement": payload.get("statement"),
        "severity": _severity(candidate),
        "numerical_scale": (
            candidate.get("numerical_scale") if isinstance(candidate, Mapping) else None
        ),
        "least_severe_economic": _severity(payload.get("least_severe_economic")),
        "converged": payload.get("converged"),
        "method": method.get("used"),
        "fell_back": method.get("fell_back"),
        "audit_violating": audit.get("violating") if isinstance(audit, Mapping) else None,
    }


@dataclass(frozen=True, slots=True)
class RepeatWork:
    """A stored search to repeat with the full scan.

    Attributes:
        work: The search of the plan.
        reason: Why it is repeated.
        point_class: The selected class its lattice point belongs to; None when it is
            selected only as listed.
        listed: Whether it was listed as contradicted by an evaluation.
        earlier: The stored record it supersedes.
    """

    work: SearchWork
    reason: RepeatReason
    point_class: PointClass | None
    listed: bool
    earlier: Mapping[str, object]

    @property
    def key(self) -> str:
        """Key of the search."""
        return self.work.key

    @property
    def name(self) -> str:
        """Name of the new record."""
        return repeat_record_name(self.work.target)

    def supersedes(self, code_version: str = "") -> dict[str, object]:
        """The block of the new record naming the record it supersedes and why."""
        return {
            "record": f"{REVERSE_RECORD_KIND}/{self.work.target.short_hash}",
            "reason": REPEAT_STATEMENTS[self.reason],
            "basis": str(self.reason),
            "lattice_point_class": (
                None if self.point_class is None else self.point_class.as_record()
            ),
            "listed_as_contradicted": self.listed,
            "earlier": earlier_summary(self.earlier),
            "code_version": code_version,
        }


@dataclass(frozen=True, slots=True)
class RepeatChoice:
    """The searches a selection repeats.

    Attributes:
        repeats: Searches to repeat (or whose repetition is to be finished), in plan order.
        skipped: Selected searches not repeated, by key, with the reason.
        done: Selected searches already repeated and marked superseded.
    """

    repeats: tuple[RepeatWork, ...]
    skipped: tuple[tuple[str, str], ...]
    done: tuple[str, ...]


def select_repeats(
    store: StudyStore, works: Sequence[SearchWork], selection: RepeatSelection
) -> RepeatChoice:
    """The stored searches of the plan a selection repeats.

    Raises:
        SearchError: If a listed search is not in the plan, a selected search is not
            stored, or a record is superseded by another record than its repetition.
    """
    by_key = {w.key: w for w in works}
    by_hash = {w.target.short_hash: w for w in works}
    listed: set[str] = set()
    for item in selection.keys:
        found = by_key.get(item) or by_hash.get(item)
        if found is None:
            raise SearchError(f"{item!r} is not a search of the plan")
        listed.add(found.key)
    repeats: list[RepeatWork] = []
    skipped: list[tuple[str, str]] = []
    done: list[str] = []
    for work in works:
        point_class = selection.class_of(work)
        is_listed = work.key in listed
        if point_class is None and not is_listed:
            continue
        payload = stored_search(store, work.target)
        if payload is None:
            raise SearchError(f"search {work.target.short_hash} is not stored")
        method = _method(payload)
        if method.get("searched") is False:
            skipped.append((work.key, SKIP_FLAT))
            continue
        if method.get("fell_back") is True or method.get("used") == str(SearchMethod.FULL_SCAN):
            skipped.append((work.key, SKIP_FULL_SCAN))
            continue
        name = repeat_record_name(work.target)
        marker = payload.get(SUPERSEDED_BY)
        if marker is not None:
            pointer = marker.get("record") if isinstance(marker, Mapping) else None
            if pointer != f"{REVERSE_RECORD_KIND}/{name}":
                raise SearchError(f"the record {work.target.short_hash} is superseded elsewhere")
            if _stored_repeat(store, work.target) is None:
                raise SearchError(f"the successor of {work.target.short_hash} is not stored")
            done.append(work.key)
            continue
        reason = RepeatReason.AUDIT_CLASS if point_class is not None else RepeatReason.CONTRADICTED
        repeats.append(RepeatWork(work, reason, point_class, is_listed, payload))
    return RepeatChoice(tuple(repeats), tuple(skipped), tuple(done))


def _stored_repeat(store: StudyStore, target: ReverseTarget) -> Mapping[str, object] | None:
    try:
        found = store.read_record(
            REVERSE_RECORD_KIND, repeat_record_name(target), schema_version=REVERSE_SCHEMA_VERSION
        )
    except StorageError as exc:
        raise SearchError(f"{repeat_record_name(target)}: {exc}") from None
    if found is None:
        return None
    if found.payload.get("target") != target.key:
        raise SearchError(f"the record {repeat_record_name(target)} holds another search")
    return found.payload


def current_search(
    store: StudyStore, target: ReverseTarget
) -> tuple[Mapping[str, object], str] | None:
    """The current record of a search and its name: the stored record, or the record it is
    superseded by; None when the search is not stored.

    Raises:
        SearchError: If a record cannot be read or a superseding record is missing.
    """
    payload = stored_search(store, target)
    if payload is None:
        return None
    marker = payload.get(SUPERSEDED_BY)
    if marker is None:
        return payload, target.short_hash
    pointer = marker.get("record") if isinstance(marker, Mapping) else None
    name = repeat_record_name(target)
    if pointer != f"{REVERSE_RECORD_KIND}/{name}":
        raise SearchError(f"the record {target.short_hash} points to an unknown record")
    successor = _stored_repeat(store, target)
    if successor is None:
        raise SearchError(f"the record superseding {target.short_hash} is not stored")
    return successor, name


def _ray_failures(payload: Mapping[str, object]) -> dict[int, float]:
    try:
        return ray_failures_of(payload)
    except ReverseError:
        return {}


def repeat_estimate(
    store: StudyStore, works: Sequence[SearchWork], repeat: RepeatWork
) -> ScanEstimate:
    """Expected evaluations of a repetition (``EXPECTATION_BASIS``)."""
    least: dict[int, float] = dict(_ray_failures(repeat.earlier))
    target = repeat.work.target
    if repeat.point_class is not None:
        for other in works:
            item = other.target
            if (
                other.key == repeat.key
                or item.configuration != target.configuration
                or item.policy != target.policy
                or item.ramp_days != target.ramp_days
                or other.sobol != repeat.work.sobol
                or not repeat.point_class.contains(item)
            ):
                continue
            payload = stored_search(store, item)
            if payload is None or _method(payload).get("used") != str(SearchMethod.FULL_SCAN):
                continue
            for index, radius in _ray_failures(payload).items():
                least[index] = min(least.get(index, math.inf), radius)
    directions = repeat.earlier.get("directions")
    total = directions.get("total") if isinstance(directions, Mapping) else None
    if not isinstance(total, int) or isinstance(total, bool):
        raise SearchError(f"the record {target.short_hash} gives no direction count")
    settings = SearchSettings(method=SearchMethod.FULL_SCAN)
    positive = [r for r in least.values() if r > 0.0]
    if not positive:
        return full_scan_evaluations(total, None, 0, settings)
    radius = min(positive)
    reach = math.ceil(radius / settings.scan_step - 1e-9) * settings.scan_step
    failing = sum(1 for r in positive if r <= reach + 1e-12)
    return full_scan_evaluations(total, radius, failing, settings)


def repeat_listing(
    store: StudyStore, works: Sequence[SearchWork], choice: RepeatChoice
) -> dict[str, object]:
    """What a selection would repeat, each search with its reason, its earlier result and
    its expected evaluations, with the totals; nothing is run."""
    rows: list[dict[str, object]] = []
    expected = at_most = 0
    for repeat in choice.repeats:
        target = repeat.work.target
        estimate = repeat_estimate(store, works, repeat)
        expected += estimate.expected
        at_most += estimate.at_most
        rows.append(
            {
                "search": repeat.key,
                "record": target.short_hash,
                "new_record": repeat.name,
                "configuration": target.configuration,
                "policy": target.policy,
                "ramp_days": target.ramp_days,
                "directions": repeat.work.sobol,
                "funding": target.funding.key,
                "standby_limit": target.standby_limit,
                "reason": REPEAT_STATEMENTS[repeat.reason],
                "lattice_point_class": (
                    None if repeat.point_class is None else repeat.point_class.text
                ),
                "listed_as_contradicted": repeat.listed,
                "earlier": earlier_summary(repeat.earlier),
                "scan_radii_expected": estimate.scan_radii,
                "expected_evaluations": estimate.expected,
                "at_most_evaluations": estimate.at_most,
            }
        )
    by_reason: dict[str, int] = {}
    for repeat in choice.repeats:
        text = REPEAT_STATEMENTS[repeat.reason]
        by_reason[text] = by_reason.get(text, 0) + 1
    return {
        "repeats": rows,
        "searches": len(rows),
        "by_reason": dict(sorted(by_reason.items())),
        "expected_evaluations": expected,
        "at_most_evaluations": at_most,
        "skipped": [{"search": key, "reason": why} for key, why in choice.skipped],
        "already_repeated": list(choice.done),
        "basis": EXPECTATION_BASIS,
    }


class EvaluatorSource(Protocol):
    """Batch evaluators of a search's points (``SearchPool``)."""

    def evaluator(self, target: ReverseTarget, *, full: bool = False) -> BatchEvaluator:
        """Batch evaluator of a target; ``full`` runs every day of the horizon."""
        ...


def run_repeat(
    repeat: RepeatWork,
    store: StudyStore,
    source: EvaluatorSource,
    model: ShockModel,
    run_id: str,
    *,
    code_version: str = "",
) -> ReverseResult | None:
    """Repeat one search with the full scan and store it as a new record that supersedes
    the earlier one, then mark the earlier record superseded; when the new record is
    already stored only the marking is done and None is returned.

    Raises:
        SearchError: If the flat market is not stored or fails, or the direction set
            differs from the earlier search's.
    """
    work = repeat.work
    target = work.target
    result: ReverseResult | None = None
    if _stored_repeat(store, target) is None:
        flat = flat_outcome(store, work.flat_cell)
        if flat is None or flat.fails:
            raise SearchError(f"{target.short_hash} has no stored surviving flat market")
        geometry = search_geometry(work.sobol)
        directions = repeat.earlier.get("directions")
        digest = directions.get("digest") if isinstance(directions, Mapping) else None
        if digest != geometry.directions.digest:
            raise SearchError(f"{target.short_hash}: the direction set differs from the earlier")
        result = reverse_search(
            target,
            source.evaluator(target),
            model,
            geometry=geometry,
            settings=SearchSettings(method=SearchMethod.FULL_SCAN),
            flat_path=flat,
            replay_evaluator=source.evaluator(target, full=True),
        )
        store_search(
            store, result, run_id, name=repeat.name, supersedes=repeat.supersedes(code_version)
        )
    try:
        mark_superseded(store, target, repeat.name, repeat.reason)
    except ReverseError as exc:
        raise SearchError(str(exc)) from None
    return result


@dataclass(frozen=True, slots=True)
class RepeatSession:
    """What a session of repetitions did.

    Attributes:
        completed: Repetitions stored and marked in the session, by key.
        evaluations: Evaluations requested by the searches run.
        engine_runs: Evaluations computed by them.
        wall_seconds: Elapsed time of the session.
        stopped: Whether the session stopped before every repetition was stored.
    """

    completed: tuple[str, ...]
    evaluations: int
    engine_runs: int
    wall_seconds: float
    stopped: bool


def run_repeats(
    repeats: Sequence[RepeatWork],
    store: StudyStore,
    source: EvaluatorSource,
    model: ShockModel,
    run_id: str,
    *,
    concurrency: int,
    code_version: str = "",
    should_stop: Callable[[], bool] = lambda: False,
    on_done: Callable[[RepeatWork, ReverseResult | None], None] | None = None,
) -> RepeatSession:
    """Run the repetitions concurrently, at most ``concurrency`` at a time, their points
    evaluated in fixed batches by ``source`` so that each result is independent of the
    number of workers; stop starting repetitions when ``should_stop`` says so and return
    once the running ones are stored.

    Raises:
        SearchError: If a repetition cannot be run or stored.
    """
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise SearchError("the concurrency is a positive integer")
    started = time.perf_counter()
    pending = list(repeats)
    running: dict[cf.Future[ReverseResult | None], RepeatWork] = {}
    completed: list[str] = []
    evaluations = engine_runs = 0
    stopped = False
    with cf.ThreadPoolExecutor(max_workers=concurrency) as threads:
        while pending or running:
            if not stopped and should_stop():
                stopped = True
            while not stopped and pending and len(running) < concurrency:
                repeat = pending.pop(0)
                future = threads.submit(
                    run_repeat, repeat, store, source, model, run_id, code_version=code_version
                )
                running[future] = repeat
            if not running:
                break
            done, _ = cf.wait(tuple(running), return_when=cf.FIRST_COMPLETED)
            for future in done:
                repeat = running.pop(future)
                result = future.result()
                completed.append(repeat.key)
                if result is not None:
                    evaluations += result.evaluations
                    engine_runs += result.engine_runs
                if on_done is not None:
                    on_done(repeat, result)
    return RepeatSession(
        completed=tuple(completed),
        evaluations=evaluations,
        engine_runs=engine_runs,
        wall_seconds=time.perf_counter() - started,
        stopped=stopped and bool(pending),
    )


__all__ = [
    "EVALUATION_CACHE_SIZE",
    "EXPECTATION_BASIS",
    "POINT_COORDINATES",
    "SKIP_FLAT",
    "SKIP_FULL_SCAN",
    "EvaluationCounts",
    "EvaluatorSource",
    "PointClass",
    "RepeatChoice",
    "RepeatSelection",
    "RepeatSession",
    "RepeatWork",
    "SearchError",
    "SearchFamily",
    "SearchPool",
    "SearchSession",
    "current_search",
    "earlier_summary",
    "evaluation_class",
    "flat_outcome",
    "pending_searches",
    "point_coordinates",
    "probe_order",
    "remaining_evaluations",
    "repeat_estimate",
    "repeat_listing",
    "run_repeat",
    "run_repeats",
    "run_search",
    "run_searches",
    "select_repeats",
    "stored_search",
]
