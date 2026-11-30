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
from typing import Final

from marginbound.stress.cells import Cell, CellResolver, ReverseTarget
from marginbound.stress.reverse import (
    FAILURE_CODE,
    REVERSE_RECORD_KIND,
    REVERSE_SCHEMA_VERSION,
    BatchEvaluator,
    EngineEvaluation,
    Moves,
    PointOutcome,
    ReverseResult,
    SerialEvaluator,
    ShockModel,
    preferred_order,
    ray_failures_of,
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


__all__ = [
    "EVALUATION_CACHE_SIZE",
    "EvaluationCounts",
    "SearchError",
    "SearchPool",
    "SearchSession",
    "evaluation_class",
    "flat_outcome",
    "pending_searches",
    "probe_order",
    "remaining_evaluations",
    "run_search",
    "run_searches",
    "stored_search",
]
