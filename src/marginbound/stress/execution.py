"""Execution of the study plan: checkpointed and resumable, with the computing guard.

``run_study`` executes the groups of a ``study.StudyPlan`` in their order: the runner
computes designs A and C; the reverse-stress searches of B follow on a shared pool; the
runner computes designs D to H; the scenario catalogue is then computed a second time in a
separate store and compared file by file with the first. Designs I and J need no run.

**Checkpoints.** Every result is stored as it is completed (a piece of paths, a chunk, a
cell state, a search record), atomically. A resumed run reads what is stored and repeats
no completed work; its results are byte-identical to those of an uninterrupted run,
whatever the number of workers.

**Computing guard.** Fixed in advance: during the first ``GUARD_MEASURE_SECONDS`` (five
minutes) of a run the throughput is measured at the working number of workers. At that
moment the remaining work of the whole plan is projected from the measured rates (paths
per worker-second by cost class, the occupancy of the workers, worker-seconds per search
evaluation) and the elapsed time added; the projection is written to the progress file and
the log and stored with the measured rates. If it exceeds ``GUARD_LIMIT_SECONDS`` (3 hours
43 minutes) the run stops cleanly at the next checkpoint: no further piece or search is
started, the running ones are stored, and everything stays resumable. Escalations to every
path of a cell that are not yet decided are not in the projection, since they are
conditional; the projection says so.

**Records.** Before any work the plan (its canonical record and digest) and the
reproduction sample drawn from it are stored; a study root that holds another plan is
refused. Every runner session writes the run manifest with the SHA-256 checksum of the
protocol document given on the command line (never its text or path), and the progress
file ``progress.json`` in the runner's shape, covering every group of the plan.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from marginbound.calibration.parameters import ParameterFile, read_parameters
from marginbound.config.lattice import load_funding_lattice
from marginbound.market.streams import ROOT_SEED
from marginbound.reporting.manifest import (
    Envelope,
    code_digest,
    content_hash,
    file_sha256,
    run_identifier,
)
from marginbound.stress.cells import CONSTRUCTIBLE_CONFIGURATIONS, DesignGroup
from marginbound.stress.family import configuration_path
from marginbound.stress.reproduction import store_sample
from marginbound.stress.reverse import shock_model
from marginbound.stress.runner import (
    GUARD_LIMIT_SECONDS,
    GUARD_MEASURE_SECONDS,
    PIECE_PATHS,
    PRIOR_SECONDS_PER_PATH,
    ManifestInputs,
    Projection,
    StudyOutcome,
    StudyRunner,
    Throughput,
    cost_class,
    project,
    read_cell_rows,
)
from marginbound.stress.scenarios import (
    LATTICE_FILE,
    PARAMETER_FILE,
    REGIME_FILE,
    ResolverFactory,
)
from marginbound.stress.searching import (
    SearchPool,
    evaluation_class,
    pending_searches,
    remaining_evaluations,
    run_searches,
)
from marginbound.stress.storage import (
    GroupStatus,
    Progress,
    ProgressGroup,
    ProgressState,
    StudyStore,
    now_iso,
    npy_bytes,
)
from marginbound.stress.study import (
    StudyGroup,
    StudyPlan,
    StudyScale,
    build_plan,
    expected_evaluations,
)

PLAN_KIND: Final = "study_plan"
"""Kind of the stored plan record."""
PLAN_RECORD: Final = "plan"
GUARD_KIND: Final = "guard"
"""Kind of the unpublished record of the guard's measurement."""
REPLICATE_KIND: Final = "catalogue_replicate"
"""Kind of the record of the second computation of the scenario catalogue."""
REPLICATE_DIRECTORY: Final = "catalogue_replicate"
"""Study root, under the unpublished files, of the second computation of the catalogue."""
RUNNER_LETTERS: Final = (("A", "C"), ("D", "E", "F", "G", "H"))
"""Groups computed by the runner before and after the searches."""
CATALOGUE_LETTER: Final = "H"


class StudyRunError(RuntimeError):
    """Raised when the study cannot be run or resumed."""


def study_inputs(root: Path) -> tuple[ParameterFile, Mapping[str, str]]:
    """The parameter file and the content hashes of every input of the study.

    Raises:
        StudyRunError: If an input cannot be read.
    """
    try:
        parameters = read_parameters(root / PARAMETER_FILE)
        hashes = {
            "parameters": file_sha256(root / PARAMETER_FILE),
            "regimes": file_sha256(root / REGIME_FILE),
            "lattice": file_sha256(root / LATTICE_FILE),
            **{
                f"configuration:{cfg}": file_sha256(configuration_path(root, cfg))
                for cfg in CONSTRUCTIBLE_CONFIGURATIONS
            },
        }
    except (OSError, ValueError) as exc:
        raise StudyRunError(f"an input of the study cannot be read: {exc}") from exc
    return parameters, hashes


def load_plan(root: Path, scale: StudyScale) -> StudyPlan:
    """The plan of the study at a scale, from the repository's inputs."""
    parameters, _ = study_inputs(root)
    return build_plan(load_funding_lattice(root / LATTICE_FILE), parameters, scale)


def manifest_inputs(root: Path, protocol_checksum: str) -> ManifestInputs:
    """Inputs of the run manifest: content hashes of the configurations and of the
    parameter file, the protocol checksum and the code digest, fixed when the run starts
    so that every record of the run carries one run identifier."""
    _, hashes = study_inputs(root)
    configurations = {k: v for k, v in hashes.items() if k.startswith("configuration:")}
    return ManifestInputs(
        configuration_hash=content_hash(configurations),
        parameter_hash=hashes["parameters"],
        protocol_checksum=protocol_checksum,
        inputs={k: v for k, v in hashes.items() if not k.startswith("configuration:")},
        seeds={"principal": ROOT_SEED},
        code_version=code_digest(),
    )


def run_id_of(inputs: ManifestInputs) -> str:
    """Run identifier of the manifest inputs at the installed code."""
    return run_identifier(
        inputs.configuration_hash,
        inputs.parameter_hash,
        dict(inputs.seeds or {"principal": ROOT_SEED}),
        inputs.code_version or code_digest(),
    )


def store_plan(store: StudyStore, plan: StudyPlan) -> None:
    """Store the plan record; refuse a store that holds another plan.

    Raises:
        StudyRunError: If the store holds the record of another plan.
    """
    existing = store.read_record(PLAN_KIND, PLAN_RECORD)
    if existing is not None:
        if existing.payload.get("digest") != plan.digest:
            raise StudyRunError(
                "the study root holds the results of another plan; use another study root"
            )
        return
    payload = {"digest": plan.digest, "plan": plan.as_record()}
    store.write_record(Envelope(PLAN_KIND, 1, "", payload), PLAN_RECORD)


# Guard -----------------------------------------------------------------------------------


@dataclass
class Rates:
    """Throughput measured in this run.

    Attributes:
        runner_machine: Worker-seconds of runner pieces by cost class.
        runner_paths: Path runs of runner pieces by cost class.
        runner_wall: Elapsed seconds of runner sessions.
        search_machine: Worker-seconds of search evaluations by cost class.
        search_evaluations: Engine evaluations by cost class.
        search_wall: Elapsed seconds of search sessions.
    """

    runner_machine: dict[str, float] = field(default_factory=dict)
    runner_paths: dict[str, int] = field(default_factory=dict)
    runner_wall: float = 0.0
    search_machine: dict[str, float] = field(default_factory=dict)
    search_evaluations: dict[str, int] = field(default_factory=dict)
    search_wall: float = 0.0

    def add_runner(self, throughput: Throughput) -> None:
        """Count a runner session."""
        for kind, seconds in throughput.class_machine_seconds.items():
            self.runner_machine[kind] = self.runner_machine.get(kind, 0.0) + seconds
        for kind, runs in throughput.class_path_runs.items():
            self.runner_paths[kind] = self.runner_paths.get(kind, 0) + runs
        self.runner_wall += throughput.wall_seconds

    def add_search(
        self, machine: Mapping[str, float], evaluations: Mapping[str, int], wall: float
    ) -> None:
        """Count a search session."""
        for kind, seconds in machine.items():
            self.search_machine[kind] = self.search_machine.get(kind, 0.0) + seconds
        for kind, count in evaluations.items():
            self.search_evaluations[kind] = self.search_evaluations.get(kind, 0) + count
        self.search_wall += wall

    def seconds_per_path(self) -> dict[str, float]:
        """Measured worker-seconds a path, by cost class."""
        return {
            k: self.runner_machine[k] / n
            for k, n in self.runner_paths.items()
            if n > 0 and self.runner_machine.get(k, 0.0) > 0.0
        }

    def seconds_per_evaluation(self) -> dict[str, float]:
        """Measured worker-seconds a search evaluation, by cost class."""
        return {
            k: self.search_machine[k] / n
            for k, n in self.search_evaluations.items()
            if n > 0 and self.search_machine.get(k, 0.0) > 0.0
        }

    def _occupancy(self, machine: float, wall: float, workers: int) -> float | None:
        if wall > 0.0 and machine > 0.0:
            return min(float(max(workers, 1)), machine / wall)
        return None

    def runner_occupancy(self, workers: int) -> float:
        """Worker-seconds per elapsed second of runner sessions; that of the searches
        before any runner session is measured, and the worker count before either is."""
        runner = self._occupancy(math.fsum(self.runner_machine.values()), self.runner_wall, workers)
        search = self._occupancy(math.fsum(self.search_machine.values()), self.search_wall, workers)
        return runner or search or float(max(workers, 1))

    def search_occupancy(self, workers: int) -> float:
        """Worker-seconds per elapsed second of search sessions; that of the runner before
        any search session is measured, and the worker count before either is."""
        runner = self._occupancy(math.fsum(self.runner_machine.values()), self.runner_wall, workers)
        search = self._occupancy(math.fsum(self.search_machine.values()), self.search_wall, workers)
        return search or runner or float(max(workers, 1))

    def as_record(self, workers: int) -> dict[str, object]:
        """Plain-data form with the derived rates."""
        return {
            "workers": workers,
            "runner_machine_seconds": dict(self.runner_machine),
            "runner_path_runs": dict(self.runner_paths),
            "runner_wall_seconds": self.runner_wall,
            "runner_seconds_per_path": self.seconds_per_path(),
            "runner_paths_per_second_per_worker": {
                k: 1.0 / v for k, v in self.seconds_per_path().items() if v > 0.0
            },
            "runner_occupancy": self.runner_occupancy(workers),
            "search_machine_seconds": dict(self.search_machine),
            "search_evaluations": dict(self.search_evaluations),
            "search_wall_seconds": self.search_wall,
            "search_seconds_per_evaluation": self.seconds_per_evaluation(),
            "search_occupancy": self.search_occupancy(workers),
        }


@dataclass(frozen=True, slots=True)
class PlanProjection:
    """Projected remaining time of the whole plan.

    Attributes:
        runner: Projection of the runner's remaining path runs.
        search_evaluations: Expected evaluations of the searches not yet stored, by cost
            class.
        search_seconds_per_evaluation: Worker-seconds an evaluation used, by cost class.
        search_machine_seconds: Worker-seconds of the remaining searches.
        search_occupancy: Worker-seconds per elapsed second of searches.
        search_wall_seconds: Elapsed seconds of the remaining searches.
        elapsed_seconds: Elapsed seconds of the run.
        total_seconds: Elapsed plus every remaining wall time.
    """

    runner: Projection
    search_evaluations: Mapping[str, int]
    search_seconds_per_evaluation: Mapping[str, float]
    search_machine_seconds: float
    search_occupancy: float
    search_wall_seconds: float
    elapsed_seconds: float
    total_seconds: float

    @property
    def remaining_wall_seconds(self) -> float:
        """Remaining wall seconds of the plan."""
        return self.runner.wall_seconds + self.search_wall_seconds

    @property
    def remaining_machine_seconds(self) -> float:
        """Remaining worker-seconds of the plan."""
        return self.runner.machine_seconds + self.search_machine_seconds

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "runner": self.runner.as_record(),
            "search_evaluations": dict(self.search_evaluations),
            "search_seconds_per_evaluation": dict(self.search_seconds_per_evaluation),
            "search_machine_seconds": self.search_machine_seconds,
            "search_occupancy": self.search_occupancy,
            "search_wall_seconds": self.search_wall_seconds,
            "elapsed_seconds": self.elapsed_seconds,
            "remaining_wall_seconds": self.remaining_wall_seconds,
            "total_seconds": self.total_seconds,
            "escalations": "undecided escalations to every path of a cell are not counted",
        }


def search_rates(rates: Rates, runner: Mapping[str, float]) -> dict[str, float]:
    """Worker-seconds a search evaluation by cost class: measured on searches, else the
    measured cost of a deterministic cell of the same class, else its prior."""
    out = dict(PRIOR_SECONDS_PER_PATH)
    out.update({k: v for k, v in runner.items() if k.endswith("_scenario")})
    out.update(rates.seconds_per_evaluation())
    return out


@dataclass(frozen=True, slots=True)
class GuardDecision:
    """The guard's measurement and decision.

    Attributes:
        projection: Projection of the whole plan.
        limit_seconds: The limit.
        stopped: Whether the run stops.
        rates: The measured rates.
        message: Plain statement of the decision.
    """

    projection: PlanProjection
    limit_seconds: float
    stopped: bool
    rates: Mapping[str, object]
    message: str

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "projection": self.projection.as_record(),
            "limit_seconds": self.limit_seconds,
            "stopped": self.stopped,
            "rates": dict(self.rates),
            "message": self.message,
        }


def hours(seconds: float) -> str:
    """Seconds as hours and minutes, for messages."""
    minutes = round(seconds / 60.0)
    return f"{minutes // 60} h {minutes % 60:02d} min"


# Study run -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StudyRunOutcome:
    """What a run of the study did.

    Attributes:
        finished: Whether every group of the plan is complete.
        stopped_by_guard: Whether the guard stopped the run.
        guard: The guard's decision; None when it did not measure.
        rates: Throughput measured in the run.
        sessions: Runner sessions of the run.
        searches_completed: Searches stored in the run.
        replicate_identical: Whether the second computation of the catalogue was
            byte-identical; None when not made.
        elapsed_seconds: Elapsed time of the run.
    """

    finished: bool
    stopped_by_guard: bool
    guard: GuardDecision | None
    rates: Mapping[str, object]
    sessions: tuple[StudyOutcome, ...]
    searches_completed: int
    replicate_identical: bool | None
    elapsed_seconds: float


class StudyExecution:
    """One run of the study plan in a store.

    Args:
        plan: The plan.
        store: Storage of the study.
        root: Repository root (inputs of the cell resolver).
        protocol_checksum: SHA-256 checksum of the protocol document.
        workers: Worker processes.
        concurrency: Searches run at once; the worker count when None.
        piece_paths: Paths of a runner piece.
        guard_measure_seconds: Elapsed seconds after which the guard measures.
        guard_limit_seconds: Largest projected wall time of the whole plan.
        stop_after_seconds: Stop cleanly at the next checkpoint after this many seconds;
            the run stays resumable. No limit when None.
        log: Receives one line per event.
    """

    def __init__(
        self,
        plan: StudyPlan,
        store: StudyStore,
        root: Path,
        protocol_checksum: str,
        *,
        workers: int = 8,
        concurrency: int | None = None,
        piece_paths: int = PIECE_PATHS,
        guard_measure_seconds: float = GUARD_MEASURE_SECONDS,
        guard_limit_seconds: float = GUARD_LIMIT_SECONDS,
        stop_after_seconds: float | None = None,
        log: Callable[[str], None] = lambda line: None,
    ) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", protocol_checksum):
            raise StudyRunError("the protocol checksum is a SHA-256 hexadecimal digest")
        self.plan = plan
        self.store = store
        self.root = Path(root)
        self.workers = int(workers)
        self.concurrency = max(1, self.workers) if concurrency is None else int(concurrency)
        self.piece_paths = int(piece_paths)
        self.measure_seconds = float(guard_measure_seconds)
        self.limit_seconds = float(guard_limit_seconds)
        self.stop_after = stop_after_seconds
        self.log = log
        self.manifest = manifest_inputs(self.root, protocol_checksum)
        self.run_id = run_id_of(self.manifest)
        self.factory = ResolverFactory(self.root)
        self.rates = Rates()
        self.live: tuple[dict[str, float], dict[str, int], float] | None = None
        self.decision: GuardDecision | None = None
        self.started = time.perf_counter()
        self.sessions: list[StudyOutcome] = []
        self.plans = plan.plans()
        self.searches = plan.searches()
        self.searches_completed = 0

    # Helpers ---------------------------------------------------------------------------

    def measured(self) -> Rates:
        """The rates measured so far, the running search session included."""
        if self.live is None:
            return self.rates
        machine, evaluations, wall = self.live
        found = Rates(
            dict(self.rates.runner_machine),
            dict(self.rates.runner_paths),
            self.rates.runner_wall,
            dict(self.rates.search_machine),
            dict(self.rates.search_evaluations),
            self.rates.search_wall,
        )
        found.add_search(machine, evaluations, wall)
        return found

    def elapsed(self) -> float:
        """Elapsed seconds of the run."""
        return time.perf_counter() - self.started

    def runner(self, store: StudyStore | None = None) -> StudyRunner:
        """A study runner on the store."""
        return StudyRunner(
            self.store if store is None else store,
            self.factory,
            workers=self.workers,
            piece_paths=self.piece_paths,
        )

    def groups(self, letters: Sequence[str]) -> tuple[DesignGroup, ...]:
        """Design groups of some letters."""
        return self.plan.design_groups(letters)

    def all_groups(self) -> tuple[DesignGroup, ...]:
        """Every design group with runner work."""
        return self.plan.design_groups()

    def search_progress(self) -> ProgressGroup:
        """Progress entry of the searches."""
        group = self.plan.find("B") or StudyGroup(
            "B", "reverse", "Reverse-stress searches", DesignGroup("reverse", "Reverse stress")
        )
        pending = pending_searches(self.store, self.searches)
        remaining = remaining_evaluations(self.store, self.searches)
        measured = self.measured()
        rates = search_rates(measured, measured.seconds_per_path())
        seconds = math.fsum(rates.get(k, 0.065) * n for k, n in remaining.items())
        done = len(self.searches) - len(pending)
        done_machine = math.fsum(measured.search_machine.values())
        status = (
            GroupStatus.DONE
            if not pending
            else GroupStatus.RUNNING
            if done
            else GroupStatus.PENDING
        )
        return ProgressGroup(
            id=group.id,
            title=group.title,
            cells_total=len(self.searches),
            cells_done=done,
            cells_not_computed=0,
            path_runs_done=sum(measured.search_evaluations.values()),
            path_runs_remaining_estimate=sum(remaining.values()),
            machine_seconds_done=done_machine,
            machine_seconds_remaining_estimate=seconds,
            status=status,
        )

    def other_progress(self, letters: Sequence[str]) -> tuple[ProgressGroup, ...]:
        """Progress entries of the runner groups of some letters, from what is stored."""
        groups = self.groups(letters)
        if not groups:
            return ()
        return self.runner().progress_groups(
            groups,
            self.plan.plans_for(groups),
            seconds_per_path=self.rates.seconds_per_path(),
        )

    def projection(self) -> PlanProjection:
        """Projection of the remaining work of the whole plan at the rates measured."""
        rates = self.measured()
        groups = self.all_groups()
        runner = self.runner().projection(
            groups,
            self.plan.plans_for(groups),
            occupancy=rates.runner_occupancy(self.workers),
            seconds_per_path=rates.seconds_per_path(),
        )
        replicate = self.replicate_remaining()
        if replicate:
            runs = dict(runner.path_runs)
            for kind, count in replicate.items():
                runs[kind] = runs.get(kind, 0) + count
            runner = project(
                runs,
                runner.seconds_per_path,
                runner.occupancy,
                runner.workers,
                measured=runner.measured,
            )
        evaluations = remaining_evaluations(self.store, self.searches)
        per = search_rates(rates, runner.seconds_per_path)
        machine = math.fsum(per.get(k, 0.065) * n for k, n in evaluations.items())
        occupancy = rates.search_occupancy(self.workers)
        wall = machine / occupancy
        elapsed = self.elapsed()
        return PlanProjection(
            runner=runner,
            search_evaluations=evaluations,
            search_seconds_per_evaluation={k: per[k] for k in evaluations if k in per},
            search_machine_seconds=machine,
            search_occupancy=occupancy,
            search_wall_seconds=wall,
            elapsed_seconds=elapsed,
            total_seconds=elapsed + runner.wall_seconds + wall,
        )

    def replicate_remaining(self) -> dict[str, int]:
        """Path runs of the second computation of the scenario catalogue, by cost class,
        while it is not stored."""
        group = self.plan.find(CATALOGUE_LETTER)
        if group is None or self.store.read_record(REPLICATE_KIND, "replicate") is not None:
            return {}
        out: dict[str, int] = {}
        for cell in group.design.deterministic_cells:
            kind = cost_class(cell)
            out[kind] = out.get(kind, 0) + 1
        return out

    def write_progress(self, state: ProgressState, groups: Sequence[ProgressGroup]) -> None:
        """Write the progress file for the whole plan."""
        remaining = math.fsum(g.machine_seconds_remaining_estimate for g in groups)
        occupancy = self.rates.runner_occupancy(self.workers)
        self.store.write_progress(
            Progress(
                updated_at=now_iso(),
                workers=self.workers,
                state=state,
                groups=tuple(groups),
                wall_seconds_remaining_estimate=remaining / occupancy,
            )
        )

    def guard_due(self) -> bool:
        """True when the guard has not measured and its measuring time has passed."""
        return self.decision is None and self.elapsed() >= self.measure_seconds

    def measure(self) -> GuardDecision:
        """Measure, project and decide; store and log the decision."""
        projection = self.projection()
        stopped = projection.total_seconds > self.limit_seconds
        rates = self.measured().as_record(self.workers)
        message = (
            f"guard: projected wall time of the whole plan {hours(projection.total_seconds)} "
            f"(elapsed {hours(projection.elapsed_seconds)}, remaining "
            f"{hours(projection.remaining_wall_seconds)}) against the limit "
            f"{hours(self.limit_seconds)} at {self.workers} workers; "
            + (
                "the run stops at the next checkpoint and stays resumable"
                if stopped
                else "the run continues"
            )
        )
        decision = GuardDecision(projection, self.limit_seconds, stopped, rates, message)
        self.decision = decision
        stamp = re.sub(r"[^0-9]", "", now_iso())[:14]
        self.store.write_record(
            Envelope(GUARD_KIND, 1, self.run_id, decision.as_record()),
            f"guard-{stamp}",
            published=False,
        )
        self.log(message)
        self.log(f"guard: measured rates {rates}")
        return decision

    def until_guard(self) -> float | None:
        """Seconds a session may run before the guard measures or the run's own limit;
        None when neither applies."""
        limits = []
        if self.decision is None:
            limits.append(self.measure_seconds - self.elapsed())
        if self.stop_after is not None:
            limits.append(self.stop_after - self.elapsed())
        if not limits:
            return None
        return max(1.0, min(limits))

    def out_of_time(self) -> bool:
        """True when the run's own limit is reached."""
        return self.stop_after is not None and self.elapsed() >= self.stop_after

    # Phases ----------------------------------------------------------------------------

    def run_groups(self, letters: Sequence[str], *, others: Sequence[str]) -> bool:
        """Compute the runner groups of some letters, measuring at the guard's moment, with
        the progress of the other groups of the plan in the progress file; False when the
        guard stops the run."""
        groups = self.groups(letters)
        if not groups:
            return True
        plans = self.plan.plans_for(groups)
        static = self.other_progress([x for x in others if x != "B"])

        def external() -> tuple[ProgressGroup, ...]:
            return (self.search_progress(), *static)

        while True:
            stop_after = self.until_guard()
            outcome = self.runner().run(
                groups,
                plans,
                manifest=self.manifest,
                stop_after_seconds=stop_after,
                external_progress=external,
            )
            self.sessions.append(outcome)
            self.rates.add_runner(outcome.throughput)
            unfinished = outcome.interrupted
            if self.guard_due():
                decision = self.measure()
                self.write_progress(
                    ProgressState.IDLE if decision.stopped else ProgressState.RUNNING,
                    [*outcome.progress.groups],
                )
                if decision.stopped:
                    return False
            if not unfinished:
                return True
            if self.out_of_time():
                self.log("study: stopped at the requested time; resume with the same command")
                return False
            if stop_after is None:
                raise StudyRunError("a runner session ended with cells unfinished")

    def run_search_phase(self, later: Sequence[str], done: Sequence[str]) -> bool:
        """Run every search not yet stored; False when the guard stops the run."""
        if not self.searches:
            return True
        static_after = self.other_progress(later)
        static_before = self.other_progress(done)
        model = shock_model(read_parameters(self.root / PARAMETER_FILE))
        last = [time.perf_counter()]

        def progress(state: ProgressState) -> None:
            self.write_progress(state, [*static_before, self.search_progress(), *static_after])
            last[0] = time.perf_counter()

        stop = [False]
        pool = SearchPool(self.factory, self.workers)
        started = time.perf_counter()

        def observe() -> None:
            machine, evaluations = pool.counts.snapshot()
            self.live = (machine, evaluations, time.perf_counter() - started)

        def should_stop() -> bool:
            observe()
            if self.guard_due():
                decision = self.measure()
                stop[0] = decision.stopped
            if self.out_of_time():
                stop[0] = True
            if time.perf_counter() - last[0] >= 60.0:
                progress(ProgressState.RUNNING)
            return stop[0]

        def on_done(work: object, result: object) -> None:
            observe()
            if time.perf_counter() - last[0] >= 60.0:
                progress(ProgressState.RUNNING)

        progress(ProgressState.RUNNING)
        try:
            session = run_searches(
                self.searches,
                self.store,
                pool,
                model,
                self.run_id,
                concurrency=self.concurrency,
                should_stop=should_stop,
                on_done=on_done,
            )
        finally:
            pool.close()
            self.live = None
        self.rates.add_search(
            session.machine_seconds, session.evaluations_by_class, session.wall_seconds
        )
        self.searches_completed = len(session.completed)
        if self.guard_due():
            self.measure()
            stop[0] = stop[0] or bool(self.decision and self.decision.stopped)
        stop[0] = stop[0] or (session.stopped and self.out_of_time())
        progress(ProgressState.IDLE if stop[0] else ProgressState.RUNNING)
        self.log(
            f"searches: {len(session.completed)} stored in this run, "
            f"{len(pending_searches(self.store, self.searches))} remaining"
        )
        return not stop[0]

    def replicate_catalogue(self) -> bool:
        """Compute the scenario catalogue a second time in a separate store and compare
        every cell's stored path byte for byte; store the comparison."""
        group = self.plan.find(CATALOGUE_LETTER)
        if group is None or not group.design.deterministic_cells:
            return True
        cells = group.design.deterministic_cells
        twin = StudyStore(self.root, study_root=self.store.local / REPLICATE_DIRECTORY)
        design = DesignGroup(group.id, group.title, cells)
        self.runner(twin).run([design], {})
        differing: list[str] = []
        for cell in cells:
            first = npy_bytes(read_cell_rows(self.store, cell))
            second = npy_bytes(read_cell_rows(twin, cell))
            if first != second:
                differing.append(cell.key)
        payload = {
            "cells": len(cells),
            "identical": len(cells) - len(differing),
            "differing": differing,
            "statement": (
                "every catalogue scenario computed twice gave byte-identical results"
                if not differing
                else f"{len(differing)} catalogue scenarios differed between the two runs"
            ),
        }
        self.store.write_record(Envelope(REPLICATE_KIND, 1, self.run_id, payload), "replicate")
        self.log(f"catalogue: {payload['statement']}")
        return not differing

    def execute(self) -> StudyRunOutcome:
        """Run the plan; resume from what is stored."""
        store_plan(self.store, self.plan)
        store_sample(self.store, self.plan)
        self.log(
            f"study: plan {self.plan.digest[:16]}, {len(self.plan.cells())} cells, "
            f"{len(self.searches)} searches, {self.workers} workers"
        )
        replicate: bool | None = None
        finished = False
        stopped = not self.run_groups(RUNNER_LETTERS[0], others=RUNNER_LETTERS[1])
        if not stopped:
            stopped = not self.run_search_phase(RUNNER_LETTERS[1], RUNNER_LETTERS[0])
        if not stopped:
            stopped = not self.run_groups(RUNNER_LETTERS[1], others=RUNNER_LETTERS[0])
        if not stopped:
            replicate = self.replicate_catalogue()
            finished = True
            every = [
                *self.other_progress(RUNNER_LETTERS[0]),
                self.search_progress(),
                *self.other_progress(RUNNER_LETTERS[1]),
            ]
            self.write_progress(ProgressState.FINISHED, every)
            self.log("study: every group of the plan is complete")
        elif self.decision is not None and self.decision.stopped:
            self.log(self.decision.message)
        return StudyRunOutcome(
            finished=finished,
            stopped_by_guard=bool(stopped and self.decision is not None and self.decision.stopped),
            guard=self.decision,
            rates=self.rates.as_record(self.workers),
            sessions=tuple(self.sessions),
            searches_completed=self.searches_completed,
            replicate_identical=replicate,
            elapsed_seconds=self.elapsed(),
        )


def expected_search_evaluations(plan: StudyPlan) -> dict[int, int]:
    """Expected evaluations of the plan's searches by direction set, before any runs."""
    out: dict[int, int] = {}
    for work in plan.searches():
        out[work.sobol] = out.get(work.sobol, 0) + expected_evaluations(work.sobol)
    return out


__all__ = [
    "CATALOGUE_LETTER",
    "GUARD_KIND",
    "PLAN_KIND",
    "PLAN_RECORD",
    "REPLICATE_DIRECTORY",
    "REPLICATE_KIND",
    "RUNNER_LETTERS",
    "GuardDecision",
    "PlanProjection",
    "Rates",
    "ResolverFactory",
    "StudyExecution",
    "StudyRunError",
    "StudyRunOutcome",
    "evaluation_class",
    "expected_search_evaluations",
    "hours",
    "load_plan",
    "manifest_inputs",
    "run_id_of",
    "search_rates",
    "store_plan",
    "study_inputs",
]
