"""Parallel runner: invariance to workers, blocks, pieces, order and resumption; explicit
identifiers; paired policies, laws and default arms; deterministic scenarios; fixed path
plans with seed blocks; precision, budgets, faults, throughput, projection and the guard.

Every run is small (a handful of paths of the reference fund) and compared byte for byte:
with the reference single-process runner of ``stress_testing``, across worker counts,
piece sizes and block sizes, and between an uninterrupted and a resumed study.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import json
import math
import shutil

import numpy as np
import pytest
from stress_testing import (
    flat_cell,
    lattice,
    reference_config,
    reference_parameters,
    regimes,
    run_reference_block,
    stochastic_cell,
    summaries_identical,
)
from test_stress_runner_resolvers import (
    CrashingResolver,
    FaultyResolver,
    ReferenceResolver,
    study_files,
)

from marginbound.counterparty.study import CounterpartyModel, DealerIntensity
from marginbound.institution.opening import open_institution
from marginbound.market.paths import configured_market_model, innovation_draws, simulate
from marginbound.reporting.manifest import sha256_text
from marginbound.simulation.records import PathStatus
from marginbound.simulation.standard import (
    run_standard,
    run_with_defaults,
    scenario_conditions,
    standard_policy,
)
from marginbound.stress.cells import (
    DEALERS,
    DETERMINISTIC_PATH_ID,
    NO_DEFAULT,
    Cell,
    CellError,
    Contrast,
    DefaultDesign,
    DefaultMode,
    DesignGroup,
    Factor,
    PathRole,
    role_block,
    role_path_ids,
)
from marginbound.stress.runner import (
    PATH_OPTIONS,
    PRIOR_SECONDS_PER_PATH,
    STATE_FAULTS,
    STATE_PRECISION,
    STATE_STATUS,
    STATE_TIMING,
    Arm,
    Budget,
    CellStatus,
    Guard,
    ManifestInputs,
    PolicySpec,
    Regimes,
    RunnerError,
    StudyOutcome,
    StudyRunner,
    Throughput,
    arm_inputs,
    check_default_pairing,
    paired_market_models,
    plan_file,
    plan_state_name,
    project,
    read_cell_rows,
    read_plan_rows,
    resolve_cell,
    run_block,
    run_many,
    run_paired,
    same_market_model,
    status_of_exception,
    stored_plan,
    unavailable_row,
    with_design_weights,
    write_piece,
)
from marginbound.stress.sampling import (
    PathPlan,
    block_plan,
    fixed_plan,
    paired_precision,
    selection_plan,
)
from marginbound.stress.storage import Progress, StudyStore, chunk_spans
from marginbound.stress.summary import STATUS_CODES, failure_mask, summarise, summary_array


def _regimes(funding: str = "severe", covariance: str = "equity_stressed") -> Regimes:
    return Regimes(funding, regimes(), lattice(), covariance, "student_t")


# Function boundary ---------------------------------------------------------------------------


def test_run_many_is_the_reference_runner_for_any_workers_blocks_and_order() -> None:
    reference = run_reference_block("severe", "equity_stressed", "waterfall", count=8)
    assert int(np.count_nonzero(failure_mask(reference.summaries))) == 2
    ids = role_path_ids(PathRole.FINAL, 0, 8)
    for workers, block, seed in ((0, 8, None), (2, 1, 3), (3, 3, 7)):
        result = run_many(
            reference_config(),
            reference_parameters(),
            "waterfall",
            _regimes(),
            ids,
            workers=workers,
            block_size=block,
            submission_seed=seed,
        )
        assert summaries_identical(result.summaries, reference.summaries)
        assert result.statuses()["liquidity_failure"] == 2
        throughput = result.throughput
        assert throughput.path_runs == 8 and throughput.machine_seconds > 0.0
        assert throughput.paths_per_second_per_worker > 0.0
        assert throughput.class_path_runs == {"rule": 8}
        assert throughput.speed_up() == pytest.approx(
            8 * PRIOR_SECONDS_PER_PATH["rule"] / throughput.wall_seconds
        )
    with pytest.raises(RunnerError):
        run_many(reference_config(), reference_parameters(), "waterfall", _regimes(), ids[::-1])
    # Every path runs to the horizon; the engine's stop at the first failure is not used.
    assert PATH_OPTIONS.stop_at_failure is False


def test_an_explicit_list_of_identifiers_is_its_own_paths() -> None:
    chosen = [1, 2, 5, 7]
    ids = np.concatenate([role_path_ids(PathRole.FINAL, i, 1) for i in chosen])
    result = run_many(
        reference_config(), reference_parameters(), "waterfall", _regimes(), ids, workers=0
    )
    full = run_reference_block("severe", "equity_stressed", "waterfall", count=8)
    assert np.array_equal(result.summaries["path_id"], ids)
    assert summaries_identical(result.summaries, full.summaries[chosen])
    pilot = role_path_ids(PathRole.PILOT, 2, 2)
    mixed = np.sort(np.concatenate([role_path_ids(PathRole.FINAL, 0, 2), pilot]))
    both = run_many(
        reference_config(), reference_parameters(), "waterfall", _regimes(), mixed, workers=0
    )
    single = run_reference_block(
        "severe", "equity_stressed", "waterfall", role=PathRole.PILOT, start=2, count=2
    )
    rows = both.summaries[np.isin(both.summaries["path_id"], pilot)]
    assert summaries_identical(rows, single.summaries)


def test_paired_arms_share_market_paths_and_thresholds() -> None:
    config = reference_config()
    parameters = reference_parameters()
    arms = (
        Arm("waterfall", config, PolicySpec("waterfall")),
        Arm("buffer", config, PolicySpec("buffer")),
        Arm("no_sales", config, PolicySpec("no_sales")),
        Arm("waterfall_standby_0", config, PolicySpec("waterfall"), standby_limit=0.0),
    )
    ids = role_path_ids(PathRole.FINAL, 0, 4)
    paired = run_paired(arms, parameters, _regimes(), ids, workers=2, block_size=2)
    for arm in arms:
        single = run_many(
            config,
            parameters,
            arm.policy,
            _regimes(),
            ids,
            standby_limit=arm.standby_limit,
            workers=0,
        )
        assert summaries_identical(paired.summaries[arm.name], single.summaries)
    block = role_block(PathRole.FINAL, 0, 4)
    markets = [simulate(arm_inputs(arm, parameters, _regimes()).model, block) for arm in arms]  # type: ignore[arg-type]
    for market in markets[1:]:
        assert np.array_equal(market.node_rates, markets[0].node_rates)
        assert np.array_equal(market.equity_index, markets[0].equity_index)
    assert paired.throughput.path_runs == 16
    full = configured_market_model(config, parameters, "full", "student_t")
    stressed = configured_market_model(config, parameters, "equity_stressed", "student_t")
    assert same_market_model(full, full)
    assert not same_market_model(full, stressed)
    with pytest.raises(RunnerError):
        run_paired((arms[0], arms[0]), parameters, _regimes(), ids, workers=0)


def test_gaussian_arm_runs_on_the_normals_of_the_student_t_arm() -> None:
    config = reference_config()
    parameters = reference_parameters()
    arms = (
        Arm("student_t", config, PolicySpec("waterfall")),
        Arm("gaussian", config, PolicySpec("waterfall"), law="gaussian"),
    )
    ids = role_path_ids(PathRole.FINAL, 0, 4)
    paired = run_paired(arms, parameters, _regimes(), ids, workers=2, block_size=2)
    student = configured_market_model(config, parameters, "equity_stressed", "student_t")
    gaussian = configured_market_model(config, parameters, "equity_stressed", "gaussian")
    assert not same_market_model(student, gaussian)
    assert paired_market_models(student, gaussian)
    other = configured_market_model(config, parameters, "full", "gaussian")
    assert not paired_market_models(student, other)
    block = role_block(PathRole.FINAL, 0, 4)
    assert np.array_equal(
        innovation_draws(student, block).normals, innovation_draws(gaussian, block).normals
    )
    alone = run_reference_block("severe", "equity_stressed", "waterfall", count=4, law="gaussian")
    assert summaries_identical(paired.summaries["gaussian"], alone.summaries)
    reference = run_reference_block("severe", "equity_stressed", "waterfall", count=4)
    assert summaries_identical(paired.summaries["student_t"], reference.summaries)


def test_forced_default_arm_on_the_identifiers_of_the_no_default_arm() -> None:
    config = reference_config()
    parameters = reference_parameters()
    forced = DefaultDesign(DefaultMode.FORCED, "dealer_a", "high", 1.0, keep_other_defaults=False)
    arms = (
        Arm("forced", config, PolicySpec("waterfall"), default=forced),
        Arm("none", config, PolicySpec("waterfall"), default=NO_DEFAULT),
        Arm("suppressed", config, PolicySpec("waterfall"), default=forced.paired()),
        Arm(
            "unconditional",
            config,
            PolicySpec("waterfall"),
            default=DefaultDesign(DefaultMode.UNCONDITIONAL, None, "high", 1.0),
        ),
    )
    regime = _regimes("tightened", "full")
    ids = role_path_ids(PathRole.FINAL, 0, 3)
    paired = run_paired(arms, parameters, regime, ids, workers=2, block_size=1)
    with_default = paired.summaries["forced"]
    without = paired.summaries["none"]
    weights = with_default["default_weight"]
    assert np.all(np.isfinite(weights)) and np.all(weights > 0.0) and np.all(weights < 1.0)
    assert np.all(np.isnan(without["default_weight"]))
    assert np.array_equal(weights, paired.summaries["suppressed"]["default_weight"])
    assert np.all((with_default["default_day_a"] >= 1) & (with_default["default_day_a"] <= 30))
    assert np.all(without["default_day_a"] == 0)
    assert np.all(np.isnan(paired.summaries["unconditional"]["default_weight"]))
    # The forced arm runs on the market paths of the no-default arm.
    assert np.array_equal(with_default["beyond_range"], without["beyond_range"])
    weighted = with_design_weights(without, with_default)
    assert np.array_equal(weighted["default_weight"], weights)
    assert np.array_equal(weighted["min_headroom"], without["min_headroom"], equal_nan=True)
    with pytest.raises(RunnerError):
        with_design_weights(without, without)
    with pytest.raises(RunnerError):
        with_design_weights(without[:2], with_default)
    base = stochastic_cell("waterfall", "tightened", "full")
    check_default_pairing(base, base.but(default=forced))
    with pytest.raises(RunnerError):
        check_default_pairing(base, base.but(default=forced, policy="buffer"))
    with pytest.raises(RunnerError):
        check_default_pairing(base, base.but(default=forced.paired()))
    # Independent recomputation of the forced arm.
    model = CounterpartyModel.build(
        config,
        parameters,
        [DealerIntensity.of(dealer, "high", 1.0) for dealer in DEALERS],
        regime="full",
        law="student_t",
    )
    paths = model.simulate(role_block(PathRole.FINAL, 0, 3), exposures=False)
    sample = paths.conditional("dealer_a")
    conditions = scenario_conditions(config, "tightened", regimes=regimes(), lattice=lattice())
    rows = []
    for row in range(3):
        opened = open_institution(config, parameters)
        nav = opened.state.nav()
        policy = standard_policy("waterfall", config, parameters=parameters)
        run = run_with_defaults(
            opened, paths.states(row), conditions, policy, sample.forced_schedule(row, None)
        )
        rows.append(
            summarise(
                run,
                path_id=int(ids[row]),
                opening_nav=nav,
                beyond_range=paths.market.beyond_range[row],
                policy=policy,
                default_weight=float(sample.weights[row]),
            )
        )
    assert summaries_identical(with_default, summary_array(rows))


def test_deterministic_scenario_is_one_path() -> None:
    resolver = ReferenceResolver()
    cell = flat_cell("waterfall", "severe")
    inputs = resolve_cell(resolver, cell)
    result = run_block(inputs, None)
    assert result.rows.shape == (1,)
    assert int(result.rows["path_id"][0]) == DETERMINISTIC_PATH_ID
    assert int(result.rows["beyond_range"][0]) == -1
    config = reference_config()
    parameters = reference_parameters()
    opened = open_institution(config, parameters)
    nav = opened.state.nav()
    policy = standard_policy("waterfall", config, parameters=parameters)
    record = run_standard(
        opened,
        resolver.scenario_path(cell, config, parameters),
        resolver.conditions(cell, config),
        policy,
    )
    expected = summarise(
        record, path_id=DETERMINISTIC_PATH_ID, opening_nav=nav, beyond_range=None, policy=policy
    )
    assert summaries_identical(result.rows, summary_array([expected]))
    misused = run_block(inputs, role_block(PathRole.FINAL, 0, 2))
    assert list(misused.rows["status"]) == [STATUS_CODES[PathStatus.COMPUTATIONAL_ERROR]] * 2
    assert [fault.error for fault in misused.faults] == ["RunnerError"]


def test_engine_assigned_status_is_recorded_as_a_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    from marginbound.simulation.records import ErrorRecord
    from marginbound.stress import runner as runner_module

    resolver = ReferenceResolver()
    cell = flat_cell("waterfall", "severe")
    inputs = resolve_cell(resolver, cell)
    clean = run_block(inputs, None)
    assert clean.faults == ()
    row = unavailable_row(DETERMINISTIC_PATH_ID, PathStatus.COMPUTATIONAL_ERROR)
    error = ErrorRecord(
        PathStatus.COMPUTATIONAL_ERROR,
        "ObligationError",
        "variation margin is overdue since day 21, step 9",
        21,
        None,
    )

    def engine_status(inputs: object, setup: object) -> tuple[object, ErrorRecord]:
        return row, error

    monkeypatch.setattr(runner_module, "_run_one", engine_status)
    result = run_block(inputs, None)
    assert list(result.rows["status"]) == [STATUS_CODES[PathStatus.COMPUTATIONAL_ERROR]]
    assert [f.as_record() for f in result.faults] == [
        {
            "first_path_id": DETERMINISTIC_PATH_ID,
            "last_path_id": DETERMINISTIC_PATH_ID,
            "status": str(PathStatus.COMPUTATIONAL_ERROR),
            "error": "ObligationError",
            "message": "variation margin is overdue since day 21, step 9",
        }
    ]


def test_unavailable_rows_and_statuses_of_errors() -> None:
    from marginbound.simulation.errors import InvalidInputError, OptimiserError

    assert status_of_exception(InvalidInputError("x")) is PathStatus.INVALID_INPUT
    assert status_of_exception(CellError("x")) is PathStatus.INVALID_INPUT
    assert status_of_exception(OptimiserError("x")) is PathStatus.OPTIMISER_ERROR
    assert status_of_exception(ZeroDivisionError()) is PathStatus.COMPUTATIONAL_ERROR
    row = unavailable_row(7, PathStatus.COMPUTATIONAL_ERROR, default_weight=0.25)
    assert row.status == STATUS_CODES[PathStatus.COMPUTATIONAL_ERROR]
    assert row.survival_days == -1 and math.isnan(row.unmet_amount)
    assert row.default_weight == 0.25 and row.engine_rejections == -1
    with pytest.raises(RunnerError):
        unavailable_row(7, PathStatus.VALID)


# Study runner ------------------------------------------------------------------------------

HEADLINE = block_plan((6, 3, 3))
"""A small headline layout: seed blocks of 6, 3 and 3 paths."""
OTHER = fixed_plan(6)


def _cells() -> tuple[Cell, Cell, Cell]:
    return (
        stochastic_cell("waterfall", "severe", "equity_stressed"),
        stochastic_cell("buffer", "severe", "equity_stressed"),
        flat_cell("waterfall", "severe"),
    )


def _groups() -> list[DesignGroup]:
    waterfall, buffer, flat = _cells()
    contrast = Contrast(Factor.POLICY, waterfall, buffer)
    return [
        DesignGroup(
            "decisions", "Policies under severe funding", (waterfall, buffer), (), (contrast,)
        ),
        DesignGroup("flat", "Flat market", (flat, waterfall)),
    ]


def _plans() -> dict[str, PathPlan]:
    waterfall, buffer, _ = _cells()
    return {waterfall.key: HEADLINE, buffer.key: OTHER}


def _manifest() -> ManifestInputs:
    return ManifestInputs(
        configuration_hash=sha256_text("configuration"),
        parameter_hash=sha256_text("parameters"),
        protocol_checksum=sha256_text("study design"),
    )


def _run(
    root: Path,
    workers: int,
    *,
    seed: int | None = None,
    pieces: int = 2,
    manifest: ManifestInputs | None = None,
    stop_after_seconds: float | None = None,
    guard: Guard | None = None,
) -> StudyOutcome:
    runner = StudyRunner(StudyStore(root), ReferenceResolver, workers=workers, piece_paths=pieces)
    return runner.run(
        _groups(),
        _plans(),
        manifest=manifest,
        guard=guard,
        stop_after_seconds=stop_after_seconds,
        submission_seed=seed,
    )


def test_study_runs_fixed_plans_in_seed_blocks_and_records_precision(tmp_path: Path) -> None:
    outcome = _run(tmp_path, 2, seed=5, manifest=_manifest())
    store = StudyStore(tmp_path)
    waterfall, buffer, flat = _cells()
    cells = outcome.cells
    assert {c.status for c in cells.values()} == {CellStatus.DONE}
    assert cells[flat.key].path_count == 1
    assert cells[waterfall.key].path_count == 12 and cells[waterfall.key].plans == ("principal",)
    assert cells[buffer.key].path_count == 6
    # Exactly the plan's identifiers of the final role, equal to the reference runner.
    for cell, plan, policy in ((waterfall, HEADLINE, "waterfall"), (buffer, OTHER, "buffer")):
        assert stored_plan(store, cell, "principal") == plan
        rows = read_cell_rows(store, cell)
        assert np.array_equal(rows["path_id"], role_path_ids(PathRole.FINAL, 0, plan.path_count))
        reference = run_reference_block("severe", "equity_stressed", policy, count=plan.path_count)
        assert summaries_identical(rows, reference.summaries)
        assert store.read_state(cell, STATE_STATUS) == {"state": "done", "reason": ""}
        timing = store.read_state(cell, STATE_TIMING)
        assert timing is not None and float(timing["machine_seconds"]) > 0.0  # type: ignore[arg-type]
        assert timing["path_runs"] == plan.path_count
    # No piece file is left once its chunk is assembled.
    assert not list((tmp_path / "data" / "local" / "study").rglob("*-piece-*.npy"))
    # Precision of every seed block and of the paired contrast on the common paths.
    precision = store.read_state(waterfall, STATE_PRECISION)
    assert precision is not None
    plans = precision["plans"]
    assert isinstance(plans, dict)
    blocks = plans["principal"]["blocks"]
    rows = read_cell_rows(store, waterfall)
    events = [int(np.count_nonzero(failure_mask(rows[a:b]))) for a, b in ((0, 6), (6, 9), (9, 12))]
    assert [b["events"] for b in blocks] == events
    assert [(b["start"], b["stop"]) for b in blocks] == [(0, 6), (6, 9), (9, 12)]
    contrasts = precision["contrasts"]
    assert isinstance(contrasts, dict)
    (entry,) = contrasts.values()
    assert entry["common_paths"] == 6
    expected = paired_precision(rows[:6], read_cell_rows(store, buffer)).as_record()
    assert entry["paired"] == json.loads(json.dumps(expected))
    assert store.read_state(buffer, STATE_PRECISION) is not None
    # Progress, manifest and session record.
    progress = store.read_progress()
    assert progress is not None and progress.state == "finished"
    record = json.loads(store.progress_path.read_text())
    assert list(record) == [
        "updated_at",
        "workers",
        "state",
        "groups",
        "wall_seconds_remaining_estimate",
    ]
    assert Progress.from_record(record) == progress
    decisions, flat_group = progress.groups
    assert (decisions.cells_total, decisions.cells_done, decisions.status) == (2, 2, "done")
    assert decisions.path_runs_done == 18 and decisions.path_runs_remaining_estimate == 0
    assert (flat_group.cells_total, flat_group.cells_done, flat_group.path_runs_done) == (2, 2, 1)
    manifest = outcome.manifest
    assert manifest is not None
    assert sum(manifest.status_counts.values()) == 19 == outcome.throughput.path_runs
    assert outcome.throughput.class_path_runs == {"rule": 18, "rule_scenario": 1}
    sessions = list(
        (tmp_path / "data" / "local" / "study" / "records" / "study_run").glob("*.json")
    )
    assert len(sessions) == 1
    # A second session finds everything stored and computes nothing.
    again = _run(tmp_path, 2)
    assert again.throughput.path_runs == 0 and not again.interrupted


def test_study_is_identical_for_any_workers_pieces_order_and_resumption(tmp_path: Path) -> None:
    first = tmp_path / "first"
    _run(first, 2, seed=11, pieces=2)
    serial = tmp_path / "serial"
    _run(serial, 0, pieces=5)
    assert study_files(first) == study_files(serial)
    resumed = tmp_path / "resumed"
    shutil.copytree(first, resumed)
    base = resumed / "data" / "local" / "study"
    removed = 0
    for path in base.rglob("*"):
        if path.is_file() and (
            "-final-" in path.name
            or path.name.endswith(".state.json")
            or path.name == "progress.json"
        ):
            path.unlink()
            removed += 1
    assert removed > 0
    stopped = _run(resumed, 1, stop_after_seconds=0.0)
    assert stopped.interrupted and stopped.throughput.path_runs == 0
    progress = StudyStore(resumed).read_progress()
    assert progress is not None and progress.state == "idle"
    outcome = _run(resumed, 1, seed=2, pieces=4)
    assert not outcome.interrupted and outcome.throughput.path_runs == 19
    assert study_files(first) == study_files(resumed)


def test_resumption_never_repeats_stored_work(tmp_path: Path) -> None:
    _run(tmp_path, 0)
    store = StudyStore(tmp_path)
    waterfall = _cells()[0]
    rows = read_cell_rows(store, waterfall)
    before = study_files(tmp_path)
    # An interrupted chunk: its file lost, two pieces of it stored.
    (chunk,) = chunk_spans(12)
    store.chunk_path(waterfall, PathRole.FINAL, 0, chunk).unlink()
    for name in ("status", "precision"):
        (store.cell_directory(waterfall) / f"{name}.state.json").unlink()
    write_piece(store, waterfall, HEADLINE, 0, rows[0:3])
    write_piece(store, waterfall, HEADLINE, 7, rows[7:9])
    outcome = _run(tmp_path, 0, pieces=2)
    assert outcome.throughput.path_runs == 12 - 5
    assert study_files(tmp_path) == before
    assert not plan_file(store, waterfall, "piece", HEADLINE, 0, 3).exists()


def test_plans_are_required_fixed_and_checked(tmp_path: Path) -> None:
    waterfall, buffer, _ = _cells()
    runner = StudyRunner(StudyStore(tmp_path), ReferenceResolver, workers=0)
    with pytest.raises(RunnerError, match="no plan"):
        runner.run(_groups(), {waterfall.key: HEADLINE})
    with pytest.raises(RunnerError, match="in no group"):
        runner.run(_groups(), {**_plans(), stochastic_cell("no_sales").key: OTHER})
    with pytest.raises(RunnerError, match="at most one block plan"):
        runner.run(_groups(), {**_plans(), waterfall.key: (HEADLINE, fixed_plan(3, "second"))})
    _run(tmp_path, 0)
    with pytest.raises(RunnerError, match="differs from the stored plan"):
        runner.run(_groups(), {**_plans(), buffer.key: fixed_plan(5)})
    with pytest.raises(RunnerError):
        StudyRunner(StudyStore(tmp_path), ReferenceResolver, piece_paths=3)


def test_a_cell_on_an_explicit_selection_and_a_second_plan(tmp_path: Path) -> None:
    waterfall, buffer, _ = _cells()
    chosen = selection_plan("picked", [8, 1, 4])
    groups = [DesignGroup("picked", "Selected paths", (waterfall, buffer))]
    plans: dict[str, PathPlan | tuple[PathPlan, ...]] = {
        waterfall.key: (fixed_plan(1), chosen),
        buffer.key: chosen,
    }
    runner = StudyRunner(StudyStore(tmp_path), ReferenceResolver, workers=2, piece_paths=2)
    outcome = runner.run(groups, plans)
    assert {c.status for c in outcome.cells.values()} == {CellStatus.DONE}
    store = StudyStore(tmp_path)
    full = run_reference_block("severe", "equity_stressed", "buffer", count=9)
    assert summaries_identical(read_plan_rows(store, buffer, chosen), full.summaries[[1, 4, 8]])
    both = read_cell_rows(store, waterfall, ("principal", "picked"))
    assert np.array_equal(both["path_id"], role_path_ids(PathRole.FINAL, 0, 9)[[0, 1, 4, 8]])
    overlapping = selection_plan("overlap", [0, 3])
    again = runner.run(
        groups, {waterfall.key: (fixed_plan(1), chosen, overlapping), buffer.key: chosen}
    )
    assert again.throughput.path_runs == 2
    with pytest.raises(RunnerError, match="same path twice"):
        read_cell_rows(store, waterfall, ("principal", "overlap"))
    precision = store.read_state(buffer, STATE_PRECISION)
    assert precision is not None
    assert precision["plans"]["picked"]["kind"] == "selection"  # type: ignore[index]
    assert store.read_state(buffer, plan_state_name("picked")) == chosen.as_state()


def test_budgets_record_cells_not_computed(tmp_path: Path) -> None:
    waterfall, buffer, flat = _cells()
    runner = StudyRunner(StudyStore(tmp_path), ReferenceResolver, workers=0, piece_paths=2)
    outcome = runner.run(
        _groups(), _plans(), budgets={"decisions": Budget(cell_machine_seconds=1e-6)}
    )
    store = StudyStore(tmp_path)
    for cell in (waterfall, buffer):
        result = outcome.cells[cell.key]
        assert result.status is CellStatus.NOT_COMPUTED
        assert "cell budget" in result.reason
        state = store.read_state(cell, STATE_STATUS)
        assert state is not None and state["state"] == "not_computed"
        assert not store.has_chunk(cell, PathRole.FINAL, 0, chunk_spans(6)[0])
    assert outcome.cells[flat.key].status is CellStatus.DONE
    progress = outcome.progress
    decisions, flat_group = progress.groups
    assert (decisions.cells_not_computed, decisions.status) == (2, "not_computed")
    assert (flat_group.cells_done, flat_group.cells_not_computed) == (1, 1)
    assert progress.state == "finished"
    resumed = StudyRunner(StudyStore(tmp_path), ReferenceResolver, workers=0)
    later = resumed.run(
        _groups(), _plans(), budgets={"decisions": Budget(group_machine_seconds=1e6)}
    )
    assert {c.status for c in later.cells.values()} == {CellStatus.DONE}


def test_a_path_that_raises_is_recorded_and_the_cell_finishes(tmp_path: Path) -> None:
    cell = stochastic_cell("waterfall", "normal", "full")
    runner = StudyRunner(StudyStore(tmp_path), FaultyResolver, workers=2, piece_paths=2)
    outcome = runner.run([DesignGroup("faults", "Faulty policy", (cell,))], {cell.key: OTHER})
    assert outcome.cells[cell.key].status is CellStatus.DONE
    store = StudyStore(tmp_path)
    config = reference_config()
    model = configured_market_model(config, reference_parameters(), "full", "student_t")
    rows = read_cell_rows(store, cell)
    market = simulate(model, role_block(PathRole.FINAL, 0, 6))
    expected = market.equity_index[:, 1] > config.equity.index_level
    computational = rows["status"] == STATUS_CODES[PathStatus.COMPUTATIONAL_ERROR]
    assert np.array_equal(computational, expected)
    raised = int(np.count_nonzero(expected))
    assert 0 < raised < 6
    faults = store.read_state(cell, STATE_FAULTS)
    assert faults is not None
    pieces = faults["pieces"]
    assert isinstance(pieces, dict)
    entries = [item for piece in pieces.values() for item in piece]
    assert len(entries) == raised and {item["error"] for item in entries} == {"RuntimeError"}
    precision = store.read_state(cell, STATE_PRECISION)
    assert precision is not None
    assert precision["plans"]["principal"]["all"]["computational"] == raised  # type: ignore[index]


def test_a_worker_process_that_ends_is_isolated_and_recorded(tmp_path: Path) -> None:
    cells = (
        stochastic_cell("waterfall", "normal", "full"),
        stochastic_cell("buffer", "normal", "full"),
    )
    runner = StudyRunner(StudyStore(tmp_path), CrashingResolver, workers=2, piece_paths=4)
    plan = fixed_plan(4)
    outcome = runner.run(
        [DesignGroup("crash", "Crashing policy", cells)], {c.key: plan for c in cells}
    )
    store = StudyStore(tmp_path)
    waterfall, buffer = cells
    assert {c.status for c in outcome.cells.values()} == {CellStatus.DONE}
    reference = run_reference_block("normal", "full", "waterfall", count=4)
    assert summaries_identical(read_cell_rows(store, waterfall), reference.summaries)
    crashed = read_cell_rows(store, buffer)
    assert np.all(crashed["status"] == STATUS_CODES[PathStatus.COMPUTATIONAL_ERROR])
    faults = store.read_state(buffer, STATE_FAULTS)
    assert faults is not None
    pieces = faults["pieces"]
    assert isinstance(pieces, dict)
    assert all("ended abnormally" in item["message"] for piece in pieces.values() for item in piece)
    timing = store.read_state(buffer, STATE_TIMING)
    assert timing is not None
    entries = timing["pieces"]
    assert isinstance(entries, dict)
    assert all(entry["isolated"] for entry in entries.values())


# Throughput, projection and the guard ------------------------------------------------------


def test_throughput_and_projection_arithmetic() -> None:
    measured = Throughput(
        workers=4,
        path_runs=300,
        machine_seconds=30.0,
        wall_seconds=10.0,
        class_path_runs={"rule": 200, "rolling_horizon": 100},
        class_machine_seconds={"rule": 12.0, "rolling_horizon": 18.0},
    )
    assert measured.paths_per_second_per_worker == 10.0
    assert measured.paths_per_second == 30.0 and measured.occupancy == 3.0
    assert measured.seconds_per_path() == {"rule": 0.06, "rolling_horizon": 0.18}
    serial = {"rule": 0.05, "rolling_horizon": 0.5}
    assert measured.speed_up(serial) == pytest.approx((200 * 0.05 + 100 * 0.5) / 10.0)
    record = measured.as_record(serial)
    assert record["occupancy"] == 3.0 and record["speed_up"] == pytest.approx(6.0)
    plan = project({"rule": 1_000, "rolling_horizon": 10}, {"rule": 0.06}, 4.0, 8)
    assert plan.seconds_per_path["rolling_horizon"] == PRIOR_SECONDS_PER_PATH["rolling_horizon"]
    machine = 1_000 * 0.06 + 10 * PRIOR_SECONDS_PER_PATH["rolling_horizon"]
    assert plan.machine_seconds == pytest.approx(machine)
    assert plan.wall_seconds == pytest.approx(machine / 4.0)
    extra = project({"rule": 0}, {}, 2.0, 8, extra_machine_seconds=10.0)
    assert extra.wall_seconds == 5.0
    with pytest.raises(RunnerError):
        project({"rule": 1}, {}, 0.0, 8)


def test_projection_of_pending_cells_and_the_guard(tmp_path: Path) -> None:
    runner = StudyRunner(StudyStore(tmp_path), ReferenceResolver, workers=2, piece_paths=2)
    before = runner.projection(_groups(), _plans(), occupancy=1.5)
    assert before.path_runs == {"rule": 18, "rule_scenario": 1} and before.measured == ()
    assert before.wall_seconds == pytest.approx(19 * PRIOR_SECONDS_PER_PATH["rule"] / 1.5)
    assert not (tmp_path / "data").exists()
    stopped = _run(tmp_path, 2, guard=Guard(measure_seconds=1e-9, limit_seconds=1e-9))
    assert stopped.interrupted
    guard = stopped.guard
    assert guard is not None and guard.stopped
    assert guard.projected_total_seconds > guard.limit_seconds
    assert "rule" in guard.projection.measured
    assert stopped.throughput.path_runs < 19
    session = json.loads(
        next(
            (tmp_path / "data" / "local" / "study" / "records" / "study_run").glob("*")
        ).read_text()
    )
    assert session["payload"]["diagnostics"]["guard"]["stopped"] is True
    middle = runner.projection(_groups(), _plans(), occupancy=1.5)
    assert sum(middle.path_runs.values()) == 19 - stopped.throughput.path_runs
    assert set(middle.measured) == set(stopped.throughput.class_path_runs)
    finished = _run(tmp_path, 2, guard=Guard(measure_seconds=1e-9, limit_seconds=1e9))
    assert not finished.interrupted
    assert finished.guard is not None and not finished.guard.stopped
    after = runner.projection(_groups(), _plans(), occupancy=1.5)
    assert set(after.path_runs.values()) == {0} and after.wall_seconds == 0.0
