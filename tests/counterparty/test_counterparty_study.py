"""The counterparty study pipeline from a configuration and the calibrated parameters to
exposure, default timing, the integrated run with defaults and the conditional-on-default
estimators, on a small calibration written for the test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from counterparty_testing import (
    DEALER_A,
    DEALER_B,
    conditions,
    reference_config,
    reference_parameters,
)

from marginbound.counterparty.calibrate import (
    CalibrationRunError,
    CalibrationSettings,
    load_scale_curve,
    run_calibration,
)
from marginbound.counterparty.distress import distress_index
from marginbound.counterparty.estimators import (
    SMALL_UNMET_AMOUNT,
    dependence_measure,
    expected_credit_loss,
    joint_default,
    path_outcome,
)
from marginbound.counterparty.exposure import netting_set_paths
from marginbound.counterparty.intensity import ProductAccumulator, joint_ratio_matrix
from marginbound.counterparty.sampling import (
    NO_DEFAULT,
    ThresholdSet,
    first_passage_days,
)
from marginbound.counterparty.study import (
    CounterpartyModel,
    CounterpartyPaths,
    DealerIntensity,
    ScaleChoice,
    frozen_curve,
    paired_default_effect,
    run_integrated,
    spread_over_calibration_sets,
)
from marginbound.counterparty.types import (
    DEPENDENCE_TOLERANCE,
    CounterpartyError,
    DefaultSchedule,
    ExposureBasis,
    close_out_exposure,
    intensity_paths,
    intensity_preset,
)
from marginbound.market.paths import market_states, simulate
from marginbound.market.streams import PRODUCTION, PathBlock
from marginbound.simulation import PathRecord, PathStatus

TOL = 1e-9
SETTINGS = CalibrationSettings(
    regimes=("full",),
    presets=(intensity_preset("high"),),
    betas=(0.0, 1.0, 2.0),
    table_paths=3_000,
    calibration_paths=2_000,
    calibration_sets=2,
    verification_paths=12_000,
    chunk_paths=900,
    batch_paths=1_000,
    table_days_per_pass=15,
)


@pytest.fixture(scope="module")
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("study") / "intensity"
    run_calibration(SETTINGS, out, workers=1)
    return out


def _model(
    directory: Path,
    beta_a: float = 1.0,
    beta_b: float = 2.0,
    *,
    law: str = "student_t",
    choice: ScaleChoice = ScaleChoice.MATCHED,
    calibration_set: int = 0,
) -> CounterpartyModel:
    return CounterpartyModel.build(
        reference_config(),
        reference_parameters(),
        (
            DealerIntensity.of(DEALER_A, "high", beta_a),
            DealerIntensity.of(DEALER_B, "high", beta_b),
        ),
        regime="full",
        law=law,  # type: ignore[arg-type]
        choice=choice,
        calibration_set=calibration_set,
        directory=directory,
    )


def test_pipeline_quantities_are_those_of_the_parts(directory: Path) -> None:
    model = _model(directory)
    assert (model.law, model.regime, model.dealers) == ("student_t", "full", (DEALER_A, DEALER_B))
    assert model.table is not None
    block = PathBlock(PRODUCTION, 5, 40)
    paths = model.simulate(block)
    market = simulate(model.market, block)
    np.testing.assert_array_equal(paths.market.equity_index, market.equity_index)
    distress = distress_index(market, model.market, model.table)
    np.testing.assert_array_equal(paths.distress.values, distress.values)
    for dealer, beta in ((DEALER_A, 1.0), (DEALER_B, 2.0)):
        curve = load_scale_curve("student_t", "full", "high", beta, directory=directory)
        expected = intensity_paths(dealer, curve, distress, model.timeline)
        np.testing.assert_array_equal(paths.intensities[dealer].cumulative, expected.cumulative)
        thresholds = ThresholdSet.for_block(block).of(dealer)
        days = first_passage_days(expected.cumulative, thresholds)
        np.testing.assert_array_equal(paths.defaults.days[dealer], days)
    netting = netting_set_paths(model.exposure, market)
    assert paths.netting_sets is not None
    for dealer in (DEALER_A, DEALER_B):
        np.testing.assert_array_equal(paths.netting_sets[dealer].value, netting[dealer].value)
        for period, move in ((10, 0.0), (5, -0.05), (1, -0.10)):
            ours = paths.close_out(dealer, period, move)
            theirs = close_out_exposure(
                netting[dealer], model.exposure.timing(dealer, period), 30, move
            )
            np.testing.assert_array_equal(ours.collateralised, theirs.collateralised)
            np.testing.assert_array_equal(ours.uncollateralised, theirs.uncollateralised)
    states = paths.states(3)
    assert states == market_states(model.market, market, 3)
    assert states[0] == model.market.initial


def test_results_do_not_depend_on_the_block(directory: Path) -> None:
    model = _model(directory)
    whole = model.simulate(PathBlock(PRODUCTION, 0, 30))
    first = model.simulate(PathBlock(PRODUCTION, 0, 12), exposures=False)
    second = model.simulate(PathBlock(PRODUCTION, 12, 18), exposures=False)
    assert first.netting_sets is None
    for dealer in (DEALER_A, DEALER_B):
        joined = np.concatenate(
            (first.intensities[dealer].cumulative, second.intensities[dealer].cumulative)
        )
        np.testing.assert_array_equal(whole.intensities[dealer].cumulative, joined)
        np.testing.assert_array_equal(
            whole.defaults.days[dealer],
            np.concatenate((first.defaults.days[dealer], second.defaults.days[dealer])),
        )


def test_independence_gives_the_target_and_a_unit_dependence_measure(directory: Path) -> None:
    model = _model(directory, 0.0, 0.0)
    paths = model.simulate(PathBlock(PRODUCTION, 0, 200))
    target = intensity_preset("high").annual_intensity
    intensity = paths.intensities[DEALER_A].intensity[:, 1:]
    np.testing.assert_allclose(intensity, target, rtol=1e-12)
    for basis in ExposureBasis:
        measure = dependence_measure(
            paths.intensities[DEALER_A], paths.close_out(DEALER_A, 10), basis, batches=20
        )
        assert abs(measure.value - 1.0) <= DEPENDENCE_TOLERANCE
    joint = joint_default(paths.intensities[DEALER_A], paths.intensities[DEALER_B], batches=20)
    assert joint.ratio == pytest.approx(1.0, abs=1e-12)


def test_scale_choices_and_calibration_sets(directory: Path) -> None:
    matched = _model(directory)
    terminal = _model(directory, choice=ScaleChoice.TERMINAL_ONLY)
    second = _model(directory, calibration_set=1)
    a = matched.curves[DEALER_A].scale
    b = terminal.curves[DEALER_A].scale
    assert np.all(b[1:] == b[1]) and not np.array_equal(a, b)
    assert second.curves[DEALER_A].calibration_set == 1
    gaussian = _model(directory, law="gaussian")
    assert gaussian.table is None and gaussian.law == "gaussian"
    other = matched.with_curves(
        (DealerIntensity.of(DEALER_A, "high", 2.0),),
        {
            DEALER_A: frozen_curve(
                "student_t", "full", DealerIntensity.of(DEALER_A, "high", 2.0), directory=directory
            )
        },
    )
    assert other.dealers == (DEALER_A,)
    with pytest.raises(CounterpartyError):
        matched.with_curves((DealerIntensity.of(DEALER_A, "high", 1.0),), dict(other.curves))
    with pytest.raises(CounterpartyError):
        frozen_curve(
            "student_t",
            "full",
            DealerIntensity.of(DEALER_A, "high", 1.0),
            calibration_set=1,
            choice=ScaleChoice.TERMINAL_ONLY,
            directory=directory,
        )
    with pytest.raises(CalibrationRunError):
        CounterpartyModel.build(
            reference_config(),
            reference_parameters(),
            (DealerIntensity.of(DEALER_A, "low", 1.0),),
            directory=directory,
        )
    with pytest.raises(CounterpartyError):
        CounterpartyModel.build(
            reference_config(),
            reference_parameters(),
            (
                DealerIntensity.of(DEALER_A, "high", 1.0),
                DealerIntensity.of(DEALER_A, "high", 2.0),
            ),
            directory=directory,
        )
    with pytest.raises(CounterpartyError):
        CounterpartyModel.build(
            reference_config(),
            reference_parameters(),
            (DealerIntensity.of("dealer_z", "high", 1.0),),
            directory=directory,
        )


def test_integrated_run_of_sampled_defaults(directory: Path) -> None:
    model = _model(directory, 2.0, 2.0)
    paths = model.simulate(PathBlock(PRODUCTION, 0, 400))
    rows = [r for r in range(paths.n_paths) if paths.schedule(r).any_default][:4]
    assert rows, "the distressed preset gives sampled defaults on 400 paths"
    funding = conditions("normal", model.configuration)
    for row in rows:
        run = run_integrated(paths, row, funding, "waterfall")
        assert run.schedule == paths.schedule(row)
        assert run.record.status in (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE)
        assert run.record.reconciliation_violations == 0
        if run.record.status is not PathStatus.VALID:
            continue
        assert paths.netting_sets is not None
        for record in run.close_outs:
            if not record.fixed:
                continue
            tau, dealer = record.dates.default_day, record.dealer
            exposure = paths.close_out(dealer)
            assert max(record.settlement_amount or 0.0, 0.0) == pytest.approx(
                float(exposure.collateralised[row, tau]), abs=TOL
            )
    with pytest.raises(CounterpartyError):
        run_integrated(paths, 400, funding, "waterfall")


def test_paired_default_effect_end_to_end(directory: Path) -> None:
    model = _model(directory, 1.0, 1.0)
    paths = model.simulate(PathBlock(PRODUCTION, 0, 30), exposures=False)
    funding = conditions("tightened", model.configuration)
    records: list[PathRecord] = []

    def recorded(record: PathRecord) -> float:
        records.append(record)
        return path_outcome(record)

    result = paired_default_effect(
        paths, DEALER_A, funding, "waterfall", move=-0.05, batches=10, outcome=recorded
    )
    small = [
        r
        for r in records
        if r.status is PathStatus.LIQUIDITY_FAILURE
        and r.failure is not None
        and r.failure.unmet_amount < SMALL_UNMET_AMOUNT
    ]
    assert len(records) == 60
    assert result.small_failures_with_default + result.small_failures_without_default == len(small)
    sample = result.sample
    assert sample.n_paths == 30
    forced = np.asarray(sample.days)
    assert np.all((forced >= 1) & (forced <= 30))
    weights = paths.intensities[DEALER_A].horizon_probability()
    np.testing.assert_array_equal(sample.weights, weights)
    conditional = result.conditional
    assert conditional.n_paths + conditional.computational_paths == 30
    assert 0.0 <= conditional.estimate <= 1.0
    assert np.isfinite(conditional.standard_error)
    ess = float(weights.sum() ** 2 / np.sum(weights**2))
    assert conditional.effective_sample_size == pytest.approx(ess, rel=1e-12)
    effect = result.effect
    assert effect.effect == pytest.approx(effect.with_default - effect.without_default, abs=1e-12)
    assert effect.market_selection == pytest.approx(
        effect.without_default - effect.unweighted_without_default, abs=1e-12
    )
    assert np.isfinite(effect.standard_error) and np.isfinite(effect.market_selection_error)
    assert result.move == -0.05 and effect.move == -0.05
    assert result.arms.move == -0.05
    again = paired_default_effect(paths, DEALER_A, funding, "waterfall", move=-0.05, batches=10)
    np.testing.assert_array_equal(again.arms.with_default, result.arms.with_default)
    np.testing.assert_array_equal(again.arms.without_default, result.arms.without_default)
    # The no-default arm keeps dealer B's sampled defaults and no default of dealer A.
    others = paths.others(DEALER_A)
    assert others is not None and others.dealers == (DEALER_B,)
    schedule = sample.no_default_schedule(0, others)
    assert schedule.default_day(DEALER_A) is None
    assert schedule.default_day(DEALER_B) == (
        None
        if int(paths.defaults.days[DEALER_B][0]) == NO_DEFAULT
        else int(paths.defaults.days[DEALER_B][0])
    )
    assert isinstance(schedule, DefaultSchedule)


def test_one_joint_default_ratio_in_both_parts(directory: Path) -> None:
    """The calibration's streaming ratio and the estimator's ratio are the same quantity."""
    model = _model(directory, 1.0, 2.0)
    paths = model.simulate(PathBlock(PRODUCTION, 0, 500), exposures=False)
    first, second = paths.intensities[DEALER_A], paths.intensities[DEALER_B]
    joint = joint_default(first, second, batches=10)
    accumulator = ProductAccumulator(2)
    probabilities = np.column_stack((first.horizon_probability(), second.horizon_probability()))
    for start in range(0, 500, 50):
        accumulator.add(probabilities[start : start + 50])
    means, products = accumulator.means()
    assert joint_ratio_matrix(means, products)[0, 1] == pytest.approx(joint.ratio, rel=1e-12)


def test_spread_across_calibration_sets(directory: Path) -> None:
    """Set 0 reproduces the production value; every set's value is the estimator with that
    set's frozen curves on the same paths; at beta = 0 the dependence measure is exactly
    one with every set."""
    model = _model(directory, 2.0, 0.0)
    paths = model.simulate(PathBlock(PRODUCTION, 0, 300))

    def loss(p: CounterpartyPaths) -> float:
        return expected_credit_loss(p.intensities[DEALER_A], p.close_out(DEALER_A)).expected_loss

    def measure(p: CounterpartyPaths) -> float:
        return dependence_measure(p.intensities[DEALER_B], p.close_out(DEALER_B), batches=10).value

    spread = spread_over_calibration_sets(paths, loss, sets=(0, 1))
    assert spread.sets == (0, 1)
    assert spread.production == loss(paths)
    other = _model(directory, 2.0, 0.0, calibration_set=1).simulate(PathBlock(PRODUCTION, 0, 300))
    assert spread.values[1] == pytest.approx(loss(other), rel=1e-12)
    assert spread.values[0] != spread.values[1]
    independent = spread_over_calibration_sets(paths, measure, sets=(0, 1))
    assert independent.values == (1.0, 1.0) and independent.standard_deviation == 0.0
    moved = paths.with_model(paths.model.with_calibration_set(1))
    np.testing.assert_array_equal(moved.market.equity_index, paths.market.equity_index)
    assert moved.model.curves[DEALER_A].calibration_set == 1
    with pytest.raises(CounterpartyError):
        spread_over_calibration_sets(paths, loss, sets=())
    with pytest.raises(CounterpartyError):
        paths.with_model(_model(directory, 2.0, 0.0))
