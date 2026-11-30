"""Shared counterparty definitions: declared values, day conventions, close-out timing,
default schedules, intensity and exposure containers, and the shared test helper."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import numpy.typing as npt
import pytest
from counterparty_testing import (
    DEALER_A,
    DEALER_B,
    ScheduleProbe,
    conditions,
    engine_path,
    model,
    opened,
    reference_config,
    run_with_defaults,
    sample,
)

from marginbound.calibration.parameters import DistributionName
from marginbound.counterparty import (
    BETA_GRID,
    DEALER_DEFAULT_NOTICE,
    DEFAULT_MOVES,
    HORIZON_DAYS,
    INTENSITY_PRESETS,
    MARKET_DAYS,
    SENSITIVITY_GRID,
    CloseOutExposure,
    CloseOutRecord,
    CloseOutReporter,
    CloseOutTiming,
    CounterpartyError,
    CounterpartyTimeline,
    DealerDefault,
    DefaultSchedule,
    DistressIndex,
    ExposureBasis,
    IntensityPaths,
    NettingSetPaths,
    ScaleCurve,
    close_out_exposure,
    dealer_default_notice,
    intensity_paths,
    intensity_preset,
    parse_dealer_default_notice,
)
from marginbound.market.streams import PRODUCTION
from marginbound.simulation import run_standard

FloatArray = npt.NDArray[np.float64]


def timeline() -> CounterpartyTimeline:
    return CounterpartyTimeline(model().dates)


# Declared values ----------------------------------------------------------------------------


def test_declared_grid_and_presets() -> None:
    assert BETA_GRID == (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
    assert [p.annual_intensity for p in INTENSITY_PRESETS] == [0.001, 0.02, 0.10]
    assert all(p.synthetic for p in INTENSITY_PRESETS)
    assert intensity_preset("medium").annual_intensity == 0.02
    assert DEFAULT_MOVES == (0.0, -0.05, -0.10)
    assert SENSITIVITY_GRID.margin_periods == (10, 5, 1)
    assert SENSITIVITY_GRID.dependence_periods == (1, 5, 10)
    assert SENSITIVITY_GRID.recoveries == (0.40, 0.15, 0.55)
    assert SENSITIVITY_GRID.books == ("reference", "right_way_control")
    assert len(list(SENSITIVITY_GRID.matching_cases())) == 2 * 3 * 7
    with pytest.raises(CounterpartyError):
        intensity_preset("none")


def test_configured_close_out_terms_are_the_declared_reference() -> None:
    for agreement in reference_config().agreements:
        terms = agreement.close_out
        assert CloseOutTiming.from_terms(terms) == CloseOutTiming()
        assert terms.recovery_rate == SENSITIVITY_GRID.recoveries[0]
        assert tuple(terms.recovery_rate_sensitivities) == SENSITIVITY_GRID.recoveries[1:]
        assert (terms.margin_period_days, *terms.margin_period_sensitivity_days) == (10, 5, 1)


# Day conventions ----------------------------------------------------------------------------


def test_intensity_year_fractions_and_targets() -> None:
    line = timeline()
    delta = line.intensity_year_fractions()
    assert line.last_day == MARKET_DAYS
    assert delta[0] == 0.0
    assert delta[1] == 2.0 / 365.0
    assert math.fsum(delta[1 : HORIZON_DAYS + 1]) == pytest.approx(44.0 / 365.0, abs=1e-15)
    expected = {0.001: 1.2054e-4, 0.02: 2.4081e-3, 0.10: 1.1982e-2}
    for preset in INTENSITY_PRESETS:
        target = line.target_cumulative_probability(preset.annual_intensity)
        assert target.shape == (HORIZON_DAYS + 1,)
        assert target[30] == pytest.approx(
            -math.expm1(-preset.annual_intensity * 44.0 / 365.0), rel=1e-14
        )
        assert target[30] == pytest.approx(expected[preset.annual_intensity], rel=5e-4)
    with pytest.raises(CounterpartyError):
        line.target_cumulative_probability(-0.1)


def test_epe_weights_are_calendar_days_to_the_next_business_day() -> None:
    line = timeline()
    weights = line.epe_weights()
    assert weights.shape == (HORIZON_DAYS + 1,)
    assert weights[0] == 0.0
    assert weights[1] == 3.0  # Friday 2 January to Monday 5 January
    assert weights[30] == 4.0  # Friday 13 February to Tuesday 17 February
    assert weights.sum() == (dt.date(2026, 2, 17) - dt.date(2026, 1, 2)).days
    with pytest.raises(CounterpartyError):
        CounterpartyTimeline(line.dates[:31])


# Close-out timing ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("period", "tau", "collateral", "valuation", "payment", "release"),
    [
        (10, 1, 0, 10, 11, 11),
        (10, 2, 0, 10, 11, 11),
        (10, 3, 1, 11, 12, 12),
        (10, 21, 19, 29, 30, 30),
        (10, 22, 20, 30, 31, 31),
        (10, 30, 28, 38, 39, 39),
        (5, 10, 8, 13, 14, 15),
        (1, 1, 0, 1, 2, 6),
        (1, 2, 0, 1, 2, 7),
        (1, 5, 3, 4, 5, 10),
    ],
)
def test_close_out_dates(
    period: int, tau: int, collateral: int, valuation: int, payment: int, release: int
) -> None:
    dates = CloseOutTiming(margin_period=period).dates(tau)
    assert (dates.collateral_day, dates.valuation_day) == (collateral, valuation)
    assert (dates.payment_day, dates.ia_release_day) == (payment, release)
    assert dates.ia_free_day == release + 1
    assert dates.fixed_at_open == (valuation == tau - 1)
    assert dates.shift_applies == (valuation >= tau)
    assert dates.settles_in_horizon() == (tau <= 31 - period or payment <= 30)
    vector = CloseOutTiming(margin_period=period).valuation_days(np.array([tau]))
    assert int(vector[0]) == valuation


def test_close_out_in_horizon_boundary_is_day_31_less_the_period() -> None:
    for period in (10, 5):
        timing = CloseOutTiming(margin_period=period)
        inside = [tau for tau in range(3, 31) if timing.dates(tau).settles_in_horizon()]
        assert max(inside) == 31 - period
    with pytest.raises(CounterpartyError):
        CloseOutTiming().dates(0)
    with pytest.raises(CounterpartyError):
        CloseOutTiming(margin_period=0)


def test_dealer_default_notice_round_trip() -> None:
    dates = CloseOutTiming().dates(7)
    value = dealer_default_notice(DEALER_A, dates)
    assert DEALER_DEFAULT_NOTICE == "dealer_default"
    assert parse_dealer_default_notice(value) == (DEALER_A, dates)
    with pytest.raises(CounterpartyError):
        parse_dealer_default_notice((DEALER_A, 1, 2))


# Default schedule ---------------------------------------------------------------------------


def test_default_schedule() -> None:
    schedule = DefaultSchedule.from_days({DEALER_B: 12, DEALER_A: 4}, path_id=9)
    assert [d.dealer for d in schedule.defaults] == [DEALER_A, DEALER_B]
    assert schedule.default_day(DEALER_A) == 4 and schedule.default_day("other") is None
    assert schedule.defaults_on(12) == (DEALER_B,)
    assert schedule.defaulted_by(11) == frozenset({DEALER_A})
    assert schedule.any_default
    none = DefaultSchedule.from_days({DEALER_A: 0, DEALER_B: 0})
    assert not none.any_default and none == DefaultSchedule.none()
    assert DealerDefault(DEALER_A, 30, threshold=0.5, forced=True).forced
    for day in (0, 31):
        with pytest.raises(CounterpartyError):
            DealerDefault(DEALER_A, day)
    with pytest.raises(CounterpartyError):
        DefaultSchedule((DealerDefault(DEALER_A, 3), DealerDefault(DEALER_A, 5)))
    with pytest.raises(CounterpartyError):
        DealerDefault(DEALER_A, 3, threshold=0.0)


# Intensity ----------------------------------------------------------------------------------


def distress(values: FloatArray, law: DistributionName = "student_t") -> DistressIndex:
    return DistressIndex(law, "full", np.arange(values.shape[0]), values)


def curve(beta: float, annual: float = 0.02, law: DistributionName = "student_t") -> ScaleCurve:
    scale = np.full(HORIZON_DAYS + 1, annual)
    scale[0] = 0.0
    return ScaleCurve(law, "full", annual, beta, scale, 0, 1000, 0.0)


def test_intensity_for_day_t_uses_the_index_at_the_close_of_t_minus_one() -> None:
    rng = np.random.default_rng(3)
    z = np.zeros((5, MARKET_DAYS + 1))
    z[:, 1:] = rng.standard_normal((5, MARKET_DAYS)) * 0.3
    line = timeline()
    paths = intensity_paths(DEALER_A, curve(1.0), distress(z), line)
    delta = line.intensity_year_fractions()
    assert paths.intensity.shape == (5, HORIZON_DAYS + 1)
    assert np.all(paths.intensity[:, 0] == 0.0)
    assert np.all(paths.intensity[:, 1] == 0.02)
    for t in range(1, HORIZON_DAYS + 1):
        assert np.allclose(paths.intensity[:, t], 0.02 * np.exp(z[:, t - 1]), rtol=1e-15)
    moved = z.copy()
    moved[:, 12] += 1.0
    other = intensity_paths(DEALER_A, curve(1.0), distress(moved), line)
    assert np.array_equal(other.intensity[:, :13], paths.intensity[:, :13])
    assert not np.any(other.intensity[:, 13] == paths.intensity[:, 13])
    assert np.allclose(paths.cumulative, np.cumsum(paths.intensity * delta[:31], axis=1))
    assert np.allclose(
        paths.step_probability[:, 1:], 1 - np.exp(-paths.intensity[:, 1:] * delta[1:31])
    )


def test_at_independence_the_intensity_is_the_target_on_every_path() -> None:
    z = np.zeros((3, MARKET_DAYS + 1))
    z[:, 1:] = 2.0
    line = timeline()
    paths = intensity_paths(DEALER_A, curve(0.0), distress(z), line)
    target = line.target_cumulative_probability(0.02)
    assert np.allclose(-np.expm1(-paths.cumulative), target, rtol=1e-14, atol=0.0)
    assert np.array_equal(paths.survival(), np.exp(-paths.cumulative))
    weights = paths.default_weights()
    assert weights[:, 0].sum() == 0.0
    assert np.allclose(weights.sum(axis=1), paths.horizon_probability(), rtol=1e-13)
    assert np.allclose(paths.horizon_probability(), target[30], rtol=1e-14)


def test_intensity_inputs_must_agree() -> None:
    z = np.zeros((2, MARKET_DAYS + 1))
    with pytest.raises(CounterpartyError):
        intensity_paths(DEALER_A, curve(1.0, law="gaussian"), distress(z), timeline())
    with pytest.raises(CounterpartyError):
        distress(np.ones((2, 5)))
    with pytest.raises(CounterpartyError):
        ScaleCurve("gaussian", "full", 0.02, 0.0, np.ones(31), 0, 10, 0.0)
    with pytest.raises(CounterpartyError):
        IntensityPaths(DEALER_A, 0.02, 0.0, np.arange(2), *(np.ones((2, 31)),) * 3)


# Close-out exposure -------------------------------------------------------------------------


def netting_set(rows: int = 40, seed: int = 11) -> NettingSetPaths:
    rng = np.random.default_rng(seed)
    days = MARKET_DAYS + 1
    value = np.cumsum(rng.normal(0.0, 0.3, (rows, days)), axis=1)
    value[:, 0] = 0.0
    collateral = np.zeros((rows, days))
    collateral[:, 2:] = np.round(value[:, :-2], 2)
    posted = np.maximum(-collateral, 0.0)
    unpaid = np.zeros((rows, days))
    unpaid[:, 1:] = rng.normal(0.0, 0.001, (rows, days - 1))
    equity = -20.0 * (1.0 + rng.normal(0.0, 0.05, (rows, days)))
    return NettingSetPaths(DEALER_A, np.arange(rows), value, collateral, posted, unpaid, equity)


@pytest.mark.parametrize("period", [10, 5, 1])
@pytest.mark.parametrize("jump", [0.0, -0.05, -0.10])
def test_close_out_exposure_equals_a_brute_force_recomputation(period: int, jump: float) -> None:
    paths = netting_set()
    timing = CloseOutTiming(margin_period=period)
    exposure = close_out_exposure(paths, timing, jump=jump)
    assert exposure.collateralised.shape == (40, HORIZON_DAYS + 1)
    assert np.all(exposure.collateralised[:, 0] == 0.0)
    for n in range(40):
        for tau in range(1, HORIZON_DAYS + 1):
            dates = timing.dates(tau)
            tx = dates.valuation_day
            v = paths.value[n, tx] + (jump * paths.equity_exposure[n, tx] if tx >= tau else 0.0)
            xe = max(v + paths.unpaid_at_open[n, tau] - paths.collateral[n, tau - 1], 0.0)
            q = min(paths.posted[n, tau - 1], xe)
            assert abs(exposure.collateralised[n, tau] - xe) <= 1e-12
            assert abs(exposure.posted_part[n, tau] - q) <= 1e-12
            assert abs(exposure.replacement_part[n, tau] - (xe - q)) <= 1e-12
            assert abs(exposure.uncollateralised[n, tau] - max(v, 0.0)) <= 1e-12
    assert exposure.exposure(ExposureBasis.UNCOLLATERALISED) is exposure.uncollateralised


def test_a_one_day_close_out_is_fixed_before_the_default_contingent_move() -> None:
    paths = netting_set()
    timing = CloseOutTiming(margin_period=1)
    base = close_out_exposure(paths, timing)
    moved = close_out_exposure(paths, timing, jump=-0.10)
    assert np.array_equal(base.collateralised[:, 2:], moved.collateralised[:, 2:])
    long = close_out_exposure(paths, CloseOutTiming(), jump=-0.10)
    assert not np.array_equal(
        long.collateralised, close_out_exposure(paths, CloseOutTiming()).collateralised
    )


def test_exposure_inputs_are_checked() -> None:
    paths = netting_set()
    short = NettingSetPaths(
        DEALER_A,
        paths.path_ids,
        paths.value[:, :30],
        paths.collateral[:, :30],
        paths.posted[:, :30],
        paths.unpaid_at_open[:, :30],
        paths.equity_exposure[:, :30],
    )
    with pytest.raises(CounterpartyError):
        close_out_exposure(short, CloseOutTiming())
    with pytest.raises(CounterpartyError):
        close_out_exposure(paths, CloseOutTiming(), jump=-1.0)
    with pytest.raises(CounterpartyError):
        NettingSetPaths(
            DEALER_A,
            paths.path_ids,
            paths.value,
            paths.collateral,
            -paths.posted - 1,
            paths.unpaid_at_open,
            paths.equity_exposure,
        )
    with pytest.raises(CounterpartyError):
        CloseOutExposure(DEALER_A, 10, 0.0, np.arange(2), *(-np.ones((2, 31)),) * 4)
    current = paths.current_exposure()
    assert np.array_equal(current, np.maximum(paths.value - paths.collateral, 0.0))
    assert np.array_equal(paths.uncollateralised_exposure(), np.maximum(paths.value, 0.0))


def close_out_record(fixed: bool, amount: float | None) -> CloseOutRecord:
    return CloseOutRecord(
        dealer=DEALER_A,
        dates=CloseOutTiming().dates(3),
        value_at_default=1.0,
        received=0.5,
        posted=0.0,
        unpaid=0.0,
        independent_amount=3.75,
        fixed=fixed,
        replacement_cost=None if amount is None else amount + 0.5,
        settlement_amount=amount,
        fund_payable=0.0,
        payable_paid=False,
        loss_replacement_cost=0.0,
        loss_posted_collateral=0.0,
        recovery_claim=0.0,
        credit_loss=0.3,
        claim_outstanding=0.2 if amount is None else None,
        ia_free_day=None,
        ia_trapped_days=28,
        settled_in_horizon=False,
    )


def test_a_close_out_record_carries_its_amount_exactly_when_fixed() -> None:
    assert not close_out_record(False, None).fixed
    assert close_out_record(True, 0.5).settlement_amount == 0.5
    with pytest.raises(CounterpartyError):
        close_out_record(True, None)
    with pytest.raises(CounterpartyError):
        close_out_record(False, 0.5)


# Shared test helper -------------------------------------------------------------------------


def test_sampled_paths_drive_the_engine_with_a_default_schedule() -> None:
    paths = sample("reference", n_paths=4)
    path = engine_path(paths, 2)
    institution = opened("reference")
    assert path[0] == institution.state.market_state
    schedule = DefaultSchedule.from_days({DEALER_B: 6}, path_id=PRODUCTION.path_id(2))
    probes: list[ScheduleProbe] = []

    def factory(given: DefaultSchedule) -> ScheduleProbe:
        probe = ScheduleProbe(given)
        probes.append(probe)
        return probe

    run = run_with_defaults(
        institution, conditions("normal", reference_config()), schedule, factory, path=path
    )
    probe = probes[0]
    assert run.default_component is probe
    assert run.components[1] is probe
    assert [day for day, _, _ in probe.seen] == list(range(1, HORIZON_DAYS + 1))
    assert {position for _, position, _ in probe.seen} == {2}
    assert [dealers for day, _, dealers in probe.seen if dealers] == [(DEALER_B,)]
    assert not isinstance(probe, CloseOutReporter)
    plain = run_standard(
        opened("reference"), path, conditions("normal", reference_config()), "waterfall"
    )
    assert run.record.status == plain.status
    assert [d.nav for d in run.record.daily] == [d.nav for d in plain.daily]
