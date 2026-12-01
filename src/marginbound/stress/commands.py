"""Command line of the study: ``run`` (scenario, study, budget, results, publish),
``stress`` (run, reverse, repeat, recompute) and ``verify`` (invariants, reproduction,
published).

``run study`` executes the plan with a chosen number of workers; it is checkpointed and
resumable, writes per-path summaries under ``data/local/study`` and aggregates and study
records under ``data/study`` (or under a separate study root for trials), the run manifest
with the SHA-256 checksum of the protocol document given (never its text or path), the
progress file, and applies the computing guard. ``run results`` builds every aggregate,
comparison and the claim register from the stored results. ``run budget`` prints the
work of the plan and its cost at given unit costs without running anything.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final

import typer

from marginbound.calibration.parameters import read_parameters
from marginbound.counterparty.dependence import study as dependence_study_command
from marginbound.reporting.manifest import ManifestError, code_digest, file_sha256
from marginbound.reporting.release import (
    DEFAULT_MANIFEST,
    ReleaseError,
    compare_release_manifest,
    write_release_manifest,
)
from marginbound.reporting.results import ResultsBuilder, ResultsError
from marginbound.stress.cells import (
    Cell,
    CellError,
    LatticePoint,
    ReverseTarget,
    named_lattice_points,
)
from marginbound.stress.execution import (
    PLAN_KIND,
    PLAN_RECORD,
    StudyExecution,
    StudyRunError,
    hours,
    load_plan,
)
from marginbound.stress.exposure import (
    EXPOSURE_PATHS,
    ExposureStudyError,
    compute_exposure,
    default_public,
    write_exposure,
)
from marginbound.stress.publish import (
    EXCLUDED_FOLDERS,
    PUBLICATION_KIND,
    PUBLISHED_FOLDERS,
    RECORDS_KIND,
    RESULT_ROLE,
    PublishError,
    check_publication,
    compare_trees,
    json_files,
    pack_records,
    read_publication,
    restore_records,
    write_publication,
    write_repeat_session,
)
from marginbound.stress.recompute import RecomputeError, recomputation_record, recompute_cells
from marginbound.stress.reproduction import Platform, ReproductionError, verify_reproduction
from marginbound.stress.reverse import (
    EngineEvaluation,
    PoolEvaluator,
    ReverseResult,
    SerialEvaluator,
    reverse_search,
    search_geometry,
    shock_model,
    study_sobol_count,
)
from marginbound.stress.runner import (
    PIECE_PATHS,
    PRIOR_SECONDS_PER_PATH,
    RunnerError,
    StudyRunner,
    read_cell_rows,
    stored_plan,
)
from marginbound.stress.scenarios import (
    PARAMETER_FILE,
    ResolverFactory,
    StudyResolver,
    run_deterministic,
)
from marginbound.stress.searching import (
    PointClass,
    RepeatSelection,
    RepeatWork,
    SearchError,
    SearchFamily,
    SearchPool,
    repeat_listing,
    run_repeats,
    select_repeats,
)
from marginbound.stress.storage import PUBLIC_STUDY_DIR, StudyStore, now_iso
from marginbound.stress.study import (
    StudyError,
    StudyPlan,
    StudyScale,
    expected_evaluations,
)
from marginbound.stress.summary import computational_mask

ROOT: Final = Path(".")
"""Repository root: the commands run from it."""
DEFAULT_WORKERS: Final = 8


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=1)


def _scale(
    fraction: float,
    paths_floor: int,
    sample_floor: int,
    lattice_points: int | None,
    scenario_shocks: int | None,
    sobol: int | None,
) -> StudyScale:
    try:
        return StudyScale(
            fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol
        )
    except StudyError as exc:
        raise _fail(str(exc)) from None


def _store(study_root: Path | None) -> StudyStore:
    return StudyStore(ROOT, study_root=study_root)


def _plan(scale: StudyScale) -> StudyPlan:
    try:
        return load_plan(ROOT, scale)
    except (StudyError, StudyRunError) as exc:
        raise _fail(str(exc)) from None


StudyRootOption = Annotated[
    Path | None,
    typer.Option(
        "--study-root",
        help="Separate study root for a trial, under data/local; the principal layout when "
        "not given.",
    ),
]
FractionOption = Annotated[
    float, typer.Option("--scale", min=0.0, max=1.0, help="Share of every path count kept.")
]
FloorOption = Annotated[
    int, typer.Option("--paths-floor", min=1, help="Least path count of a reduced plan.")
]
SampleFloorOption = Annotated[
    int, typer.Option("--sample-floor", min=1, help="Least size of a reduced sample stratum.")
]
LatticeOption = Annotated[
    int | None, typer.Option("--lattice-points", min=4, help="Lattice points kept.")
]
ShocksOption = Annotated[
    int | None, typer.Option("--scenario-shocks", min=1, help="Scenario shocks kept.")
]
SobolOption = Annotated[
    int | None, typer.Option("--sobol", min=1, help="Sobol directions of every search.")
]


run_app = typer.Typer(no_args_is_help=True, add_completion=False, help="Run the study.")
stress_app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="Stress cells and reverse-stress searches."
)
verify_app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="Verify the stored results."
)
run_app.command("dependence")(dependence_study_command)


@run_app.command("scenario")
def scenario(
    configuration: Annotated[str, typer.Option("--configuration")] = "lev14-cash10",
    point: Annotated[str, typer.Option("--point", help="Named lattice point.")] = "tightened",
    standby: Annotated[float, typer.Option("--standby", min=0.0)] = 5.0,
    policy: Annotated[str, typer.Option("--policy")] = "waterfall",
    moves: Annotated[
        str,
        typer.Option(
            "--moves",
            help="Total move: three rate-factor moves and the equity log return, comma-separated.",
        ),
    ] = "0,0,0,0",
    ramp: Annotated[int, typer.Option("--ramp", help="Ramp length, 1 or 5 days.")] = 5,
) -> None:
    """Run one deterministic market scenario and print its outcome."""
    try:
        resolver = StudyResolver.from_root(ROOT)
        values = tuple(float(v) for v in moves.split(","))
        target = ReverseTarget(
            configuration,
            _named(resolver, point),
            standby,
            policy,
            ramp,
        )
        cell = target.cell(values)
        run = run_deterministic(resolver, cell)
    except (ValueError, StudyError, CellError) as exc:
        raise _fail(str(exc)) from None
    summary = run.summary
    typer.echo(
        json.dumps(
            {
                "cell": cell.key,
                "flat": cell.shock is not None and cell.shock.is_flat,
                "status": summary.status,
                "failure_day": summary.failure_day,
                "unmet_amount": summary.unmet_amount,
                "min_headroom": summary.min_headroom,
                "nav_horizon": summary.nav_horizon,
                "opening_nav": run.opening_nav,
            },
            indent=1,
        )
    )


def _named(resolver: StudyResolver, name: str) -> LatticePoint:
    try:
        return LatticePoint.named(resolver.lattice, name)
    except CellError as exc:
        raise _fail(str(exc)) from None


@run_app.command("study")
def study(
    protocol: Annotated[
        Path,
        typer.Option(
            "--protocol", help="The study design document; only its SHA-256 checksum is stored."
        ),
    ],
    workers: Annotated[int, typer.Option("--workers", min=1)] = DEFAULT_WORKERS,
    study_root: StudyRootOption = None,
    fraction: FractionOption = 1.0,
    paths_floor: FloorOption = 1,
    sample_floor: SampleFloorOption = 1,
    lattice_points: LatticeOption = None,
    scenario_shocks: ShocksOption = None,
    sobol: SobolOption = None,
    concurrency: Annotated[
        int | None, typer.Option("--concurrency", min=1, help="Searches run at once.")
    ] = None,
    stop_after: Annotated[
        float | None,
        typer.Option("--stop-after", min=1.0, help="Stop cleanly after this many seconds."),
    ] = None,
) -> None:
    """Run the study plan: checkpointed, resumable, with the computing guard."""
    scale = _scale(fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol)
    if study_root is None and not scale.principal:
        raise _fail("a reduced plan runs under a separate --study-root")
    try:
        checksum = file_sha256(protocol)
    except ManifestError as exc:
        raise _fail(str(exc)) from None
    plan = _plan(scale)
    try:
        execution = StudyExecution(
            plan,
            _store(study_root),
            ROOT,
            checksum,
            workers=workers,
            concurrency=concurrency,
            piece_paths=PIECE_PATHS,
            stop_after_seconds=stop_after,
            log=typer.echo,
        )
        outcome = execution.execute()
    except (StudyRunError, RunnerError, ReproductionError) as exc:
        raise _fail(str(exc)) from None
    typer.echo(json.dumps({"rates": outcome.rates}, indent=1, default=str))
    if outcome.stopped_by_guard and outcome.guard is not None and outcome.guard.stopped:
        typer.echo(outcome.guard.message)
        raise typer.Exit(code=2)
    state = "complete" if outcome.finished else "stopped; resume with the same command"
    typer.echo(f"study: {state} after {hours(outcome.elapsed_seconds)}")


@dataclass(frozen=True, slots=True)
class UnitCosts:
    """Unit costs of the budget, worker-seconds.

    Attributes:
        rule: A path under a rule policy.
        optimised: A path under the rolling-horizon policy.
        scenario: A deterministic cell under a rule policy.
        optimised_scenario: A deterministic cell under the rolling-horizon policy.
        evaluation: A search evaluation under a rule policy.
        optimised_evaluation: A search evaluation under the rolling-horizon policy.
        evaluations: Evaluations of one search by direction set size; the plan's estimate
            for a size not given.
    """

    rule: float
    optimised: float
    scenario: float
    optimised_scenario: float
    evaluation: float
    optimised_evaluation: float
    evaluations: dict[int, float]

    def per_path(self, kind: str) -> float:
        """Cost of a path run of a cost class."""
        return {
            "rule": self.rule,
            "rolling_horizon": self.optimised,
            "rule_scenario": self.scenario,
            "rolling_horizon_scenario": self.optimised_scenario,
        }.get(kind, PRIOR_SECONDS_PER_PATH.get(kind, self.rule))

    def per_search(self, sobol: int) -> float:
        """Evaluations of one search over a set."""
        return self.evaluations.get(sobol, float(expected_evaluations(sobol)))


def budget_table(
    plan: StudyPlan, costs: UnitCosts, occupancy: float, search_occupancy: float
) -> list[dict[str, object]]:
    """The work of every group with its machine and wall hours at given unit costs."""
    rows: list[dict[str, object]] = []
    optimised_searches = {w.key for w in plan.searches() if w.target.policy == "rolling_horizon"}
    for count in plan.counts():
        group = plan.group(count.letter)
        machine = math.fsum(costs.per_path(k) * n for k, n in count.path_runs.items())
        conditional = math.fsum(
            costs.per_path(k) * n for k, n in count.escalation_path_runs.items()
        )
        evaluations = 0.0
        search_machine = 0.0
        for work in group.searches:
            n = costs.per_search(work.sobol)
            evaluations += n
            unit = (
                costs.optimised_evaluation if work.key in optimised_searches else costs.evaluation
            )
            search_machine += n * unit
        wall = machine / occupancy + search_machine / search_occupancy
        rows.append(
            {
                "group": count.letter,
                "id": count.id,
                "cells": count.cells,
                "path_runs": sum(count.path_runs.values()),
                "path_runs_by_class": dict(count.path_runs),
                "conditional_escalation_path_runs": sum(count.escalation_path_runs.values()),
                "searches": sum(count.searches.values()),
                "searches_by_set": {str(k): v for k, v in count.searches.items()},
                "expected_evaluations": round(evaluations),
                "machine_hours": (machine + search_machine) / 3600.0,
                "wall_hours": wall / 3600.0,
                "conditional_machine_hours": conditional / 3600.0,
                "conditional_wall_hours": conditional / occupancy / 3600.0,
            }
        )
    return rows


@run_app.command("budget")
def budget(
    workers: Annotated[int, typer.Option("--workers", min=1)] = DEFAULT_WORKERS,
    rule: Annotated[
        float, typer.Option("--rule-seconds", help="Worker-seconds of a rule-policy path.")
    ] = PRIOR_SECONDS_PER_PATH["rule"],
    optimised: Annotated[
        float, typer.Option("--optimised-seconds", help="Worker-seconds of an optimised path.")
    ] = PRIOR_SECONDS_PER_PATH["rolling_horizon"],
    scenario_seconds: Annotated[
        float, typer.Option("--scenario-seconds", help="Worker-seconds of a rule scenario.")
    ] = PRIOR_SECONDS_PER_PATH["rule_scenario"],
    optimised_scenario: Annotated[
        float,
        typer.Option(
            "--optimised-scenario-seconds", help="Worker-seconds of an optimised scenario."
        ),
    ] = PRIOR_SECONDS_PER_PATH["rolling_horizon_scenario"],
    evaluation: Annotated[
        float, typer.Option("--evaluation-seconds", help="Worker-seconds of a search evaluation.")
    ] = PRIOR_SECONDS_PER_PATH["rule_scenario"],
    optimised_evaluation: Annotated[
        float,
        typer.Option(
            "--optimised-evaluation-seconds",
            help="Worker-seconds of an optimised search evaluation.",
        ),
    ] = PRIOR_SECONDS_PER_PATH["rolling_horizon_scenario"],
    evaluations_small: Annotated[
        float | None,
        typer.Option("--evaluations-256", help="Evaluations of a search over the 256 set."),
    ] = None,
    evaluations_large: Annotated[
        float | None,
        typer.Option("--evaluations-1024", help="Evaluations of a search over the 1,024 set."),
    ] = None,
    occupancy: Annotated[
        float | None,
        typer.Option("--occupancy", help="Worker-seconds per elapsed second of the runner."),
    ] = None,
    search_occupancy: Annotated[
        float | None,
        typer.Option("--search-occupancy", help="Worker-seconds per elapsed second of searches."),
    ] = None,
    fraction: FractionOption = 1.0,
    paths_floor: FloorOption = 1,
    sample_floor: SampleFloorOption = 1,
    lattice_points: LatticeOption = None,
    scenario_shocks: ShocksOption = None,
    sobol: SobolOption = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Print the plan's groups with their cells, path runs, searches, expected evaluations
    and machine and wall hours at given unit costs; nothing is run."""
    scale = _scale(fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol)
    plan = _plan(scale)
    evaluations: dict[int, float] = {}
    if evaluations_small is not None:
        evaluations[256] = evaluations_small
    if evaluations_large is not None:
        evaluations[1024] = evaluations_large
    costs = UnitCosts(
        rule,
        optimised,
        scenario_seconds,
        optimised_scenario,
        evaluation,
        optimised_evaluation,
        evaluations,
    )
    occ = float(workers) if occupancy is None else occupancy
    search_occ = occ if search_occupancy is None else search_occupancy
    rows = budget_table(plan, costs, occ, search_occ)
    totals = {
        "cells": sum(int(str(r["cells"])) for r in rows),
        "path_runs": sum(int(str(r["path_runs"])) for r in rows),
        "searches": sum(int(str(r["searches"])) for r in rows),
        "expected_evaluations": sum(int(str(r["expected_evaluations"])) for r in rows),
        "machine_hours": math.fsum(float(str(r["machine_hours"])) for r in rows),
        "wall_hours": math.fsum(float(str(r["wall_hours"])) for r in rows),
        "conditional_escalation_path_runs": sum(
            int(str(r["conditional_escalation_path_runs"])) for r in rows
        ),
        "conditional_wall_hours": math.fsum(float(str(r["conditional_wall_hours"])) for r in rows),
    }
    if as_json:
        typer.echo(json.dumps({"plan": plan.digest, "groups": rows, "totals": totals}, indent=1))
        return
    header = (
        f"{'group':<14}{'cells':>8}{'path runs':>11}{'searches':>9}{'evaluations':>13}"
        f"{'machine h':>11}{'wall h':>9}{'escalation runs':>17}"
    )
    typer.echo(f"plan {plan.digest[:16]} at {workers} workers, occupancy {occ:.2f}")
    typer.echo(header)
    for r in rows:
        typer.echo(
            f"{str(r['group']) + ' ' + str(r['id']):<14}{r['cells']:>8}{r['path_runs']:>11}"
            f"{r['searches']:>9}{r['expected_evaluations']:>13}"
            f"{float(str(r['machine_hours'])):>11.2f}{float(str(r['wall_hours'])):>9.2f}"
            f"{r['conditional_escalation_path_runs']:>17}"
        )
    typer.echo(
        f"{'total':<14}{totals['cells']:>8}{totals['path_runs']:>11}{totals['searches']:>9}"
        f"{totals['expected_evaluations']:>13}{totals['machine_hours']:>11.2f}"
        f"{totals['wall_hours']:>9.2f}{totals['conditional_escalation_path_runs']:>17}"
    )
    typer.echo(
        f"projected wall time {hours(float(totals['wall_hours']) * 3600.0)}; escalations, if "
        f"every one is triggered, add up to "
        f"{hours(float(totals['conditional_wall_hours']) * 3600.0)}"
    )


@run_app.command("exposure")
def exposure(
    protocol: Annotated[
        Path,
        typer.Option(
            "--protocol", help="The study design document; only its SHA-256 checksum is stored."
        ),
    ],
    paths: Annotated[int, typer.Option("--paths", min=1, help="Production paths.")] = (
        EXPOSURE_PATHS
    ),
) -> None:
    """Exposure profiles of the reference book by the exposure-only engine, stored with
    their run manifest under data/study/exposure; no event-engine run."""
    try:
        checksum = file_sha256(protocol)
        started = time.perf_counter()
        computed = compute_exposure(ROOT, protocol_checksum=checksum, n_paths=paths)
        record, manifest = write_exposure(default_public(ROOT), computed)
    except (ManifestError, ExposureStudyError) as exc:
        raise _fail(str(exc)) from None
    payload = computed.record.payload
    exposure_part = payload.get("exposure")
    profiles = exposure_part.get("profiles") if isinstance(exposure_part, dict) else None
    typer.echo(
        json.dumps(
            {
                "record": record.as_posix(),
                "manifest": manifest.as_posix(),
                "paths": paths,
                "profiles": len(profiles) if isinstance(profiles, list) else 0,
                "elapsed_seconds": round(time.perf_counter() - started, 1),
            },
            indent=1,
        )
    )


PUBLISHED_REBUILD: Final = Path("data/local/published_rebuild")
"""Default study root of a build from the published records."""
PUBLISHED_REPRODUCTION: Final = Path("data/local/published_reproduction")
"""Study root of a sample-based verification from the published records."""


@run_app.command("results")
def results(
    study_root: StudyRootOption = None,
    fraction: FractionOption = 1.0,
    paths_floor: FloorOption = 1,
    sample_floor: SampleFloorOption = 1,
    lattice_points: LatticeOption = None,
    scenario_shocks: ShocksOption = None,
    sobol: SobolOption = None,
    allow_incomplete: Annotated[
        bool,
        typer.Option(
            "--allow-incomplete", help="Enter cells and searches not finished as not computed."
        ),
    ] = False,
    published: Annotated[
        Path | None,
        typer.Option(
            "--published",
            help="Build from the published records under this folder alone: they are "
            "restored into the study root (data/local/published_rebuild when not given) and "
            "the results are written there.",
        ),
    ] = None,
) -> None:
    """Build every aggregate, comparison, the sizing comparison, the claim register and
    the headline record from the stored results, or from the published records alone."""
    scale = _scale(fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol)
    plan = _plan(scale)
    if published is not None and study_root is None:
        study_root = PUBLISHED_REBUILD
    store = _store(study_root)
    try:
        if published is not None:
            restored = restore_records(published, store, log=typer.echo)
            typer.echo(json.dumps({"restored": dataclasses.asdict(restored)}, indent=1))
        run_id = _run_id(store)
        summary = ResultsBuilder(
            plan,
            store,
            ROOT,
            run_id=run_id,
            allow_incomplete=allow_incomplete,
            published=published,
            log=typer.echo,
        ).build()
    except (ResultsError, RunnerError, PublishError) as exc:
        raise _fail(str(exc)) from None
    typer.echo(
        json.dumps(
            {
                "aggregates": summary.aggregates,
                "contrasts": summary.contrasts,
                "not_finished": summary.not_finished,
                "register": summary.register.as_posix(),
                "coverage": summary.coverage,
            },
            indent=1,
        )
    )


@run_app.command("publish")
def publish(
    study_root: StudyRootOption = None,
    fraction: FractionOption = 1.0,
    paths_floor: FloorOption = 1,
    sample_floor: SampleFloorOption = 1,
    lattice_points: LatticeOption = None,
    scenario_shocks: ShocksOption = None,
    sobol: SobolOption = None,
) -> None:
    """Write the per-path records every result is built from into a few compressed,
    deterministic files under the published study folder, with their manifest, the run
    sessions, and the manifest of the published set: every published file with its size
    and SHA-256 digest, and the rule that decides what is published. Run after the results
    are built."""
    scale = _scale(fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol)
    plan = _plan(scale)
    store = _store(study_root)
    try:
        run_id = _run_id(store)
        packed = pack_records(plan, store, run_id=run_id, log=typer.echo)
        publication = write_publication(store.public, run_id=run_id)
    except (ResultsError, PublishError) as exc:
        raise _fail(str(exc)) from None
    largest = publication.largest
    typer.echo(
        json.dumps(
            {
                "records": {
                    "cells": packed.cells,
                    "chunks": packed.chunks,
                    "states": packed.states,
                    "rows": packed.rows,
                    "files": [f.as_record() for f in packed.files],
                    "total_bytes": packed.total_bytes,
                },
                "published_set": {
                    "manifest": f"{PUBLICATION_KIND}/manifest.json",
                    "files": len(publication.files),
                    "total_bytes": publication.total_bytes,
                    "by_folder": publication.by_folder(),
                    "largest": None if largest is None else largest.as_record(),
                    "excluded": [dict(e) for e in publication.excluded],
                },
            },
            indent=1,
        )
    )


def _run_id(store: StudyStore) -> str:
    """The run identifier of the study's stored records (its manifest's)."""
    if store.read_record(PLAN_KIND, PLAN_RECORD) is None:
        raise ResultsError("no study is stored under this root")
    manifests = sorted((store.public / "run_manifest").glob("*.json"))
    if not manifests:
        raise ResultsError("no run manifest is stored")
    record = json.loads(manifests[0].read_text(encoding="utf-8"))
    return str(record.get("run_id", ""))


@stress_app.command("run")
def stress_run(
    group: Annotated[str, typer.Option("--group", help="Letter of a group of the plan.")],
    workers: Annotated[int, typer.Option("--workers", min=0)] = DEFAULT_WORKERS,
    study_root: StudyRootOption = None,
    fraction: FractionOption = 1.0,
    paths_floor: FloorOption = 1,
    sample_floor: SampleFloorOption = 1,
    lattice_points: LatticeOption = None,
    scenario_shocks: ShocksOption = None,
    sobol: SobolOption = None,
) -> None:
    """Compute the cells of one group of the plan, resuming from stored work."""
    scale = _scale(fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol)
    plan = _plan(scale)
    groups = plan.design_groups((group,))
    if not groups:
        raise _fail(f"group {group!r} has no cells")
    runner = StudyRunner(_store(study_root), ResolverFactory(ROOT), workers=workers)
    try:
        outcome = runner.run(groups, plan.plans_for(groups))
    except RunnerError as exc:
        raise _fail(str(exc)) from None
    done = sum(1 for c in outcome.cells.values() if c.status.value == "done")
    typer.echo(f"{group}: {done} of {len(outcome.cells)} cells done")
    typer.echo(json.dumps(outcome.throughput.as_record(), indent=1))


@stress_app.command("reverse")
def stress_reverse(
    configuration: Annotated[str, typer.Option("--configuration")] = "lev14-cash10",
    point: Annotated[str, typer.Option("--point", help="Named lattice point.")] = "severe",
    standby: Annotated[float, typer.Option("--standby", min=0.0)] = 5.0,
    policy: Annotated[str, typer.Option("--policy")] = "waterfall",
    ramp: Annotated[int, typer.Option("--ramp")] = 5,
    sobol: Annotated[
        int | None,
        typer.Option("--sobol", help="Sobol directions; the design's set when not given."),
    ] = None,
    workers: Annotated[int, typer.Option("--workers", min=0)] = DEFAULT_WORKERS,
) -> None:
    """Run one reverse-stress search and print its result; nothing is stored."""
    resolver = StudyResolver.from_root(ROOT)
    target = ReverseTarget(configuration, _named(resolver, point), standby, policy, ramp)
    count = sobol or study_sobol_count(target, named_lattice_points(resolver.lattice))
    geometry = search_geometry(count)
    model = shock_model(resolver.base_parameters)
    evaluation = EngineEvaluation(target, ResolverFactory(ROOT)())
    started = time.perf_counter()
    if workers == 0:
        result = reverse_search(
            target,
            SerialEvaluator(evaluation),
            model,
            geometry=geometry,
            replay_evaluator=SerialEvaluator(evaluation.full_run()),
        )
    else:
        with PoolEvaluator(evaluation, workers) as pool:
            result = reverse_search(
                target,
                pool,
                model,
                geometry=geometry,
                replay_evaluator=SerialEvaluator(evaluation.full_run()),
            )
    elapsed = time.perf_counter() - started
    payload = result.payload()
    typer.echo(
        json.dumps(
            {
                "target": target.key,
                "set": payload["directions"],
                "statement": payload["statement"],
                "severity": result.severity,
                "converged": result.converged,
                "evaluations": result.evaluations,
                "engine_runs": result.engine_runs,
                "by_kind": payload["counts"],
                "audit": payload["audit"],
                "elapsed_seconds": elapsed,
                "workers": workers,
            },
            indent=1,
            default=str,
        )
    )


@stress_app.command("repeat")
def stress_repeat(
    policy: Annotated[
        str | None,
        typer.Option("--policy", help="Policy of the searches selected by lattice-point class."),
    ] = None,
    point_class: Annotated[
        list[str] | None,
        typer.Option(
            "--class",
            help="Lattice-point class as coordinate values, such as rho=0,k=1 or "
            "renew=0,standby=0 (coordinates rho, h, k, renew, m, standby); repeatable.",
        ),
    ] = None,
    family: Annotated[
        str | None,
        typer.Option(
            "--family",
            help="Limit the class selection to one family, configuration:ramp:sobol such as "
            "lev14-cash10:5:256; every family when not given.",
        ),
    ] = None,
    search: Annotated[
        list[str] | None,
        typer.Option(
            "--search",
            help="A search contradicted by an evaluation, by target key or short hash; repeatable.",
        ),
    ] = None,
    search_file: Annotated[
        Path | None,
        typer.Option("--search-file", help="File listing such searches, one per line."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="List what would be repeated with its expected evaluations."
        ),
    ] = False,
    workers: Annotated[int, typer.Option("--workers", min=0)] = DEFAULT_WORKERS,
    concurrency: Annotated[
        int, typer.Option("--concurrency", min=1, help="Searches repeated at once.")
    ] = DEFAULT_WORKERS,
    study_root: StudyRootOption = None,
    fraction: FractionOption = 1.0,
    paths_floor: FloorOption = 1,
    sample_floor: SampleFloorOption = 1,
    lattice_points: LatticeOption = None,
    scenario_shocks: ShocksOption = None,
    sobol: SobolOption = None,
) -> None:
    """Repeat stored searches with the full scan on the same direction set, shock
    definition and evaluator: each new result is stored as a new record naming the record
    it supersedes and why, and the earlier record is kept, marked superseded. The session's
    start, finish, wall time and counts are stored as its session record. Checkpointed and
    resumable; --dry-run runs nothing."""
    scale = _scale(fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol)
    plan = _plan(scale)
    store = _store(study_root)
    keys = list(search or [])
    try:
        if search_file is not None:
            lines = search_file.read_text(encoding="utf-8").splitlines()
            keys += [line.strip() for line in lines if line.strip()]
        selection = RepeatSelection(
            policy=policy,
            classes=tuple(PointClass.parse(text) for text in point_class or ()),
            family=None if family is None else SearchFamily.parse(family),
            keys=tuple(keys),
        )
        works = plan.searches()
        choice = select_repeats(store, works, selection)
        listing = repeat_listing(store, works, choice)
    except OSError as exc:
        raise _fail(f"cannot read the search file: {exc.strerror}") from None
    except SearchError as exc:
        raise _fail(str(exc)) from None
    listing["selection"] = selection.as_record()
    if dry_run:
        typer.echo(json.dumps(listing, indent=1))
        return
    try:
        run_id = _run_id(store)
    except ResultsError as exc:
        raise _fail(str(exc)) from None
    model = shock_model(read_parameters(ROOT / PARAMETER_FILE))
    pool = SearchPool(ResolverFactory(ROOT), workers)

    def report(repeat: RepeatWork, result: ReverseResult | None) -> None:
        state = "marked" if result is None else f"{result.statement}: {result.severity}"
        typer.echo(f"repeat {repeat.work.target.short_hash}: {state}")

    started_at = now_iso()
    try:
        session = run_repeats(
            choice.repeats,
            store,
            pool,
            model,
            run_id,
            concurrency=concurrency,
            code_version=code_digest(),
            on_done=report,
        )
    except SearchError as exc:
        raise _fail(str(exc)) from None
    finally:
        pool.close()
    write_repeat_session(
        store,
        started_at=started_at,
        finished_at=now_iso(),
        wall_seconds=session.wall_seconds,
        workers=workers,
        concurrency=concurrency,
        repeated=len(session.completed),
        evaluations=session.evaluations,
        engine_runs=session.engine_runs,
        stopped=session.stopped,
        selection=selection.as_record(),
        run_id=run_id,
    )
    typer.echo(
        json.dumps(
            {
                "selection": selection.as_record(),
                "repeated": len(session.completed),
                "already_repeated": len(choice.done),
                "skipped": len(choice.skipped),
                "evaluations": session.evaluations,
                "engine_runs": session.engine_runs,
                "wall_seconds": session.wall_seconds,
                "workers": workers,
            },
            indent=1,
        )
    )


@stress_app.command("recompute")
def stress_recompute(
    cell: Annotated[
        list[str],
        typer.Option("--cell", help="A cell of the plan, by key or short hash; repeatable."),
    ],
    reason: Annotated[
        str, typer.Option("--reason", help="Why the cells are computed again; stored with each.")
    ],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="List the cells, their plans and paths only.")
    ] = False,
    workers: Annotated[int, typer.Option("--workers", min=0)] = DEFAULT_WORKERS,
    study_root: StudyRootOption = None,
    fraction: FractionOption = 1.0,
    paths_floor: FloorOption = 1,
    sample_floor: SampleFloorOption = 1,
    lattice_points: LatticeOption = None,
    scenario_shocks: ShocksOption = None,
    sobol: SobolOption = None,
) -> None:
    """Compute finished cells again at the current code on exactly the paths their stored
    plans name: the earlier per-path files and states are kept beside the new ones, marked
    superseded, and each cell's state records why and at which code it was computed again
    and its statuses before and after. Resumable; --dry-run runs nothing."""
    scale = _scale(fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol)
    plan = _plan(scale)
    store = _store(study_root)
    by_name: dict[str, Cell] = {}
    for item in plan.cells():
        by_name[item.key] = item
        by_name[item.short_hash] = item
    unknown = [name for name in cell if name not in by_name]
    if unknown:
        raise _fail(f"not cells of the plan: {unknown}")
    cells = list(dict.fromkeys(by_name[name] for name in cell))
    specs = plan.plans()
    if dry_run:
        listing = []
        for item in cells:
            names = [spec.name for spec in specs.get(item.key, ())]
            stored = [stored_plan(store, item, name) for name in names]
            listing.append(
                {
                    "cell": item.key,
                    "record": item.short_hash,
                    "plans": [
                        {"name": name, "path_count": None if p is None else p.path_count}
                        for name, p in zip(names, stored, strict=True)
                    ],
                    "earlier": recomputation_record(store, item),
                }
            )
        typer.echo(json.dumps({"cells": listing, "reason": reason}, indent=1))
        return
    try:
        outcome = recompute_cells(
            store,
            cells,
            specs,
            ResolverFactory(ROOT),
            reason=reason,
            code_version=code_digest(),
            workers=workers,
            piece_paths=PIECE_PATHS,
        )
    except RecomputeError as exc:
        raise _fail(str(exc)) from None
    typer.echo(
        json.dumps(
            {
                "cells": [
                    {
                        "cell": item.cell.key,
                        "record": item.cell.short_hash,
                        "index": item.index,
                        "earlier": item.earlier,
                        "current": item.current,
                        "escalation": item.escalation,
                    }
                    for item in outcome.cells
                ],
                "path_runs": outcome.path_runs,
                "machine_seconds": outcome.machine_seconds,
                "wall_seconds": outcome.wall_seconds,
                "workers": workers,
            },
            indent=1,
        )
    )


@verify_app.command("invariants")
def verify_invariants(
    study_root: StudyRootOption = None,
    fraction: FractionOption = 1.0,
    paths_floor: FloorOption = 1,
    sample_floor: SampleFloorOption = 1,
    lattice_points: LatticeOption = None,
    scenario_shocks: ShocksOption = None,
    sobol: SobolOption = None,
) -> None:
    """Check the stored per-path records: every stored plan is the plan's, every path is
    stored once in identifier order, and no stored path breaks the engine's cash and
    collateral reconciliation."""
    scale = _scale(fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol)
    plan = _plan(scale)
    store = _store(study_root)
    specs = plan.plans()
    cells = stored = paths = violations = computational = 0
    problems: list[str] = []
    for cell in plan.cells():
        cells += 1
        names = tuple(spec.name for spec in specs.get(cell.key, ()))
        try:
            rows = (
                read_cell_rows(store, cell, names)
                if cell.stochastic
                else read_cell_rows(store, cell)
            )
        except RunnerError:
            continue
        stored += 1
        paths += int(rows.shape[0])
        bad = int((rows["reconciliation_violations"] > 0).sum())
        violations += bad
        computational += int(computational_mask(rows).sum())
        if bad:
            problems.append(f"{cell.short_hash}: {bad} paths break the reconciliation")
    record = {
        "cells": cells,
        "cells_stored": stored,
        "paths": paths,
        "paths_breaking_reconciliation": violations,
        "computational_paths": computational,
        "problems": problems[:50],
        "passed": violations == 0,
    }
    typer.echo(json.dumps(record, indent=1))
    if violations:
        raise typer.Exit(code=1)


@verify_app.command("published")
def verify_published(
    published: Annotated[
        Path, typer.Option("--published", help="Folder of the published records.")
    ] = PUBLIC_STUDY_DIR,
    study_root: StudyRootOption = None,
    fraction: FractionOption = 1.0,
    paths_floor: FloorOption = 1,
    sample_floor: SampleFloorOption = 1,
    lattice_points: LatticeOption = None,
    scenario_shocks: ShocksOption = None,
    sobol: SobolOption = None,
) -> None:
    """Check the published set against its manifest, rebuild every result from the
    published records alone in a separate study root, and compare each published result
    file byte for byte with the one rebuilt. The per-cell aggregates are rebuilt but not
    published, so they are counted, not compared."""
    scale = _scale(fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol)
    plan = _plan(scale)
    store = _store(PUBLISHED_REBUILD if study_root is None else study_root)
    principal = (ROOT / PUBLIC_STUDY_DIR).resolve()
    if store.public.resolve() in (principal, published.resolve()):
        raise _fail("the rebuild is written to a separate study root")
    if store.public.exists():
        shutil.rmtree(store.public)
    try:
        check = check_publication(published)
        listing = read_publication(published)
        restored = restore_records(published, store, log=typer.echo)
        inputs = json_files(store.public)
        ResultsBuilder(
            plan, store, ROOT, run_id=_run_id(store), published=published, log=typer.echo
        ).build()
    except (ResultsError, RunnerError, PublishError) as exc:
        raise _fail(str(exc)) from None
    written = json_files(store.public) - inputs
    listed = listing.paths()
    compared = listing.paths(RESULT_ROLE) | (written & listed)
    same, differing = compare_trees(published, store.public, compared)
    unlisted = sorted(
        n for n in written if n.split("/", 1)[0] in PUBLISHED_FOLDERS and n not in listed
    )
    not_published = sum(1 for n in written if n.split("/", 1)[0] in EXCLUDED_FOLDERS)
    passed = check.passed and not differing and not unlisted
    record = {
        "published_set": check.as_record(),
        "restored": dataclasses.asdict(restored),
        "records": RECORDS_KIND,
        "rebuilt_files": len(written),
        "compared": len(compared),
        "identical": same,
        "differing": differing[:50],
        "rebuilt_in_published_folders_but_not_listed": unlisted[:50],
        "rebuilt_not_published": not_published,
        "passed": passed,
    }
    typer.echo(json.dumps(record, indent=1))
    if not passed:
        raise typer.Exit(code=1)


@verify_app.command("reproduction")
def verify_reproduction_command(
    workers: Annotated[int, typer.Option("--workers", min=0)] = DEFAULT_WORKERS,
    study_root: StudyRootOption = None,
    fraction: FractionOption = 1.0,
    paths_floor: FloorOption = 1,
    sample_floor: SampleFloorOption = 1,
    lattice_points: LatticeOption = None,
    scenario_shocks: ShocksOption = None,
    sobol: SobolOption = None,
    generated_on: Annotated[
        str | None,
        typer.Option(
            "--generated-on",
            help="Platform on which the stored sample was generated, system/machine such as "
            "Darwin/arm64; recorded on a stored sample that does not record it.",
        ),
    ] = None,
    published: Annotated[
        Path | None,
        typer.Option(
            "--published",
            help="Verify from the published records under this folder alone: they are "
            "restored into data/local/published_reproduction and the rebuilt results are "
            "compared with the published ones. The default when the principal layout holds "
            "no per-path records.",
        ),
    ] = None,
) -> None:
    """Sample-based verification: re-simulate the declared sample of paths, scenarios and
    searches and compare it with the stored records, and rebuild every result from the
    stored per-path records. The comparison is bit for bit on the platform on which the
    stored sample was generated and within a stated numerical tolerance on any other. This
    is not a full computational reproduction. Rebuilt per-cell aggregates are compared
    where they are stored and counted otherwise, since they are not published."""
    scale = _scale(fraction, paths_floor, sample_floor, lattice_points, scenario_shocks, sobol)
    plan = _plan(scale)
    store = _store(study_root)
    source = published
    if source is None and study_root is None and not (store.local / "cells").is_dir():
        source = PUBLIC_STUDY_DIR
    results_folder = store.public
    try:
        if source is not None:
            restored_root = ROOT / PUBLISHED_REPRODUCTION
            if (restored_root / "study").resolve() == source.resolve():
                raise _fail("the published records are restored into a separate study root")
            if restored_root.exists():
                shutil.rmtree(restored_root)
            store = _store(PUBLISHED_REPRODUCTION)
            restored = restore_records(source, store, log=typer.echo)
            typer.echo(json.dumps({"restored": dataclasses.asdict(restored)}, indent=1))
            results_folder = source
        run_id = _run_id(store)
        reference = None if generated_on is None else Platform.parse(generated_on)
        verified = store

        def rebuild(twin: StudyStore) -> None:
            ResultsBuilder(
                plan, verified, ROOT, out=twin, run_id=run_id, published=results_folder
            ).build()

        verification = verify_reproduction(
            plan,
            store,
            ROOT,
            rebuild=rebuild,
            workers=workers,
            generated_on=reference,
            results=results_folder,
            not_published=tuple(EXCLUDED_FOLDERS),
            log=typer.echo,
        )
    except (ReproductionError, ResultsError, RunnerError, PublishError) as exc:
        raise _fail(str(exc)) from None
    typer.echo(json.dumps(verification.as_record(), indent=1))
    typer.echo(f"This is {verification.statement}.")
    if not verification.passed:
        raise typer.Exit(code=1)


@verify_app.command("release")
def verify_release(
    manifest: Annotated[
        str,
        typer.Option("--manifest", help="Release manifest, relative to the repository root."),
    ] = DEFAULT_MANIFEST,
    write: Annotated[
        bool, typer.Option("--write", help="Write the release manifest of the tree.")
    ] = False,
) -> None:
    """Check the release manifest against the tree: every file git tracks, less the
    manifest itself, with its size and SHA-256 checksum, and the package version, lock
    file checksum, source digest, published-set checksum and tree digest. With --write,
    write the manifest of the tree instead."""
    try:
        if write:
            path = write_release_manifest(ROOT, manifest)
            record = json.loads(path.read_text(encoding="utf-8"))
            summary = {
                "written": manifest,
                "files": record["file_count"],
                "total_bytes": record["total_bytes"],
                "tree_sha256": record["tree_sha256"],
            }
            typer.echo(json.dumps(summary, indent=1))
            return
        comparison = compare_release_manifest(ROOT, manifest)
    except ReleaseError as exc:
        raise _fail(str(exc)) from None
    typer.echo(json.dumps(comparison.as_record(), indent=1))
    if not comparison.passed:
        raise typer.Exit(code=1)


__all__ = [
    "DEFAULT_WORKERS",
    "ROOT",
    "UnitCosts",
    "budget_table",
    "run_app",
    "stress_app",
    "verify_app",
]
