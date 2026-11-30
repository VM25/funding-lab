"""Market factor paths under the calibrated model: factorisation, dynamics, the three
forms of generation, invariance to chunking, and the statistical checks of the simulated
innovations."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from market_testing import ROOT, calibrated_parameters
from scipy import special

from marginbound.calibration.parameters import (
    INNOVATION_COMPONENTS,
    REGIME_NAMES,
    DistributionName,
)
from marginbound.config.schema import load_fund_config
from marginbound.market.calendar import simulation_grid
from marginbound.market.paths import (
    DRAW_ORDER,
    EQUITY_COLUMN,
    EQUITY_PREMIUM_SENSITIVITY,
    REFERENCE_NODE_COLUMN,
    MarketModel,
    PathError,
    configured_market_model,
    covariance_test,
    innovation_checks,
    innovation_draws,
    innovations,
    market_model,
    market_states,
    mixing_test,
    path_states,
    paths_from_innovations,
    simulate,
    simulate_equity,
    truncated_chi2_cdf,
    truncated_chi2_inverse,
)
from marginbound.market.state import MarketState, flat_path, step
from marginbound.market.streams import PILOT, PRODUCTION, ROOT_SEED, PathBlock

LAWS: tuple[DistributionName, ...] = ("student_t", "gaussian")


def reference_model(regime: str = "full", law: DistributionName | None = None) -> MarketModel:
    config = load_fund_config(ROOT / "config" / "reference.json")
    return configured_market_model(config, calibrated_parameters(), regime, law)


def test_paths_cover_the_horizon_and_the_close_out_extension() -> None:
    model = reference_model()
    assert model.n_days == 40
    assert model.dates[30].isoformat() == "2026-02-13"
    assert model.dates[40].isoformat() == "2026-03-02"
    assert model.law == calibrated_parameters().distribution.selected == "student_t"
    assert model.initial == MarketState.from_parameters(calibrated_parameters())


@pytest.mark.parametrize("regime", REGIME_NAMES)
@pytest.mark.parametrize("law", LAWS)
def test_the_factor_is_an_equity_first_root_of_the_covariance(
    regime: str, law: DistributionName
) -> None:
    model = reference_model(regime, law)
    omega = np.array(calibrated_parameters().regimes.by_name()[regime].omega)
    k = calibrated_parameters().distribution.tail.mixing.scale_adjustment
    target = (omega / k if law == "student_t" else omega)[np.ix_(DRAW_ORDER, DRAW_ORDER)]
    assert np.allclose(model.factor @ model.factor.T, target, rtol=1e-12, atol=1e-20)
    assert np.all(np.triu(model.factor, 1) == 0.0)
    assert DRAW_ORDER[0] == EQUITY_COLUMN == INNOVATION_COMPONENTS.index("equity_log_return")


def test_the_scale_adjustment_is_the_mean_of_nu_over_the_truncated_mixing_variable() -> None:
    tail = calibrated_parameters().distribution.tail
    nu, q, w_q = tail.nu, tail.mixing.truncation_quantile, tail.mixing.truncation_point
    assert special.gammainc(nu / 2.0, w_q / 2.0) == pytest.approx(q, rel=1e-9)
    survival = special.gammaincc(nu / 2.0 - 1.0, w_q / 2.0) / special.gammaincc(nu / 2.0, w_q / 2.0)
    assert nu / (nu - 2.0) * survival == pytest.approx(tail.mixing.scale_adjustment, rel=1e-10)


def test_truncated_mixing_inverse_and_distribution_agree() -> None:
    tail = calibrated_parameters().distribution.tail
    args = (tail.nu, tail.mixing.truncation_quantile, tail.mixing.truncation_point)
    u = np.linspace(1e-6, 1.0 - 1e-6, 101)
    w = truncated_chi2_inverse(u, *args)
    assert np.all(w >= tail.mixing.truncation_point)
    assert np.allclose(truncated_chi2_cdf(w, *args), u, atol=1e-12)
    assert truncated_chi2_cdf(np.array([0.5 * tail.mixing.truncation_point]), *args)[0] == 0.0


@pytest.mark.parametrize("law", LAWS)
def test_equity_only_generation_reproduces_the_full_paths_exactly(law: DistributionName) -> None:
    model = reference_model("equity_stressed", law)
    block = PathBlock(PRODUCTION, 100, 300)
    full = simulate(model, block)
    equity = simulate_equity(model, block)
    assert np.array_equal(equity.path_ids, full.path_ids)
    assert np.array_equal(equity.equity_index, full.equity_index)
    assert np.array_equal(equity.equity_innovation_sum, full.equity_innovation_sum)
    assert np.array_equal(equity.equity_beyond_range, full.equity_beyond_range)
    single = simulate_equity(model, PathBlock(PRODUCTION, 250, 1))
    assert np.array_equal(single.equity_index[0], full.equity_index[150])


@pytest.mark.parametrize("law", LAWS)
def test_a_path_does_not_depend_on_the_block_or_the_days_requested(law: DistributionName) -> None:
    model = reference_model("rate_stressed", law)
    whole = simulate(model, PathBlock(PILOT, 0, 120))
    chunks = [simulate(model, chunk) for chunk in PathBlock(PILOT, 0, 120).chunks(37)]
    for name in ("node_rates", "equity_index", "equity_innovation_sum", "node_beyond_range"):
        joined = np.concatenate([getattr(chunk, name) for chunk in chunks])
        assert np.array_equal(joined, getattr(whole, name)), name
    short = simulate(model, PathBlock(PILOT, 40, 10), 30)
    assert short.n_days == 30
    assert np.array_equal(short.node_rates, whole.node_rates[40:50, :31])
    assert np.array_equal(short.equity_index, whole.equity_index[40:50, :31])


def test_the_two_laws_share_their_normals_path_by_path() -> None:
    block = PathBlock(PRODUCTION, 0, 50)
    student = innovation_draws(reference_model(law="student_t"), block)
    gaussian = innovation_draws(reference_model(law="gaussian"), block)
    assert np.array_equal(student.normals, gaussian.normals)
    assert gaussian.mixing is None and student.mixing is not None
    x_t = innovations(reference_model(law="student_t"), student)
    x_g = innovations(reference_model(law="gaussian"), gaussian)
    k = calibrated_parameters().distribution.tail.mixing.scale_adjustment
    nu = calibrated_parameters().distribution.tail.nu
    scale = np.sqrt(student.mixing / nu)[:, :, None]
    size = np.sqrt(np.diag(reference_model(law="gaussian").covariance))
    assert np.all(np.abs(x_t * scale * math.sqrt(k) - x_g) <= 1e-12 * size)


def test_the_dynamics_follow_the_one_day_step() -> None:
    model = reference_model()
    block = PathBlock(PRODUCTION, 7, 1)
    x = innovations(model, innovation_draws(model, block))[0]
    paths = simulate(model, block)
    states = market_states(model, paths, 0)
    stepped = [model.initial]
    for day in range(1, model.n_days + 1):
        stepped.append(
            step(stepped[-1], x[day - 1, :8], x[day - 1, EQUITY_COLUMN], model.dates[day])
        )
    for mine, theirs in zip(states, stepped, strict=True):
        assert mine.date == theirs.date and mine.day == theirs.day
        assert mine.equity_index == pytest.approx(theirs.equity_index, rel=1e-12)
        assert mine.node_rates == pytest.approx(theirs.node_rates, abs=1e-15)
    assert np.allclose(
        paths.equity_innovation_sum[0, 1:], np.cumsum(x[:, EQUITY_COLUMN]), rtol=0, atol=1e-15
    )


def test_carry_premium_and_add_on_enter_the_equity_drift() -> None:
    grid = simulation_grid(load_fund_config(ROOT / "config" / "reference.json").time)
    addon = tuple(0.001 * (day % 3) for day in range(grid.last_day + 1))
    assert addon[0] == 0.0
    model = market_model(
        calibrated_parameters(),
        grid,
        "full",
        equity_premium=EQUITY_PREMIUM_SENSITIVITY,
        overnight_addon=addon,
    )
    zero = np.zeros((1, model.n_days, 9))
    paths = paths_from_innovations(model, np.array([0]), zero)
    states = market_states(model, paths, 0)
    expected = [model.initial]
    for day in range(1, model.n_days + 1):
        expected.append(
            step(
                expected[-1],
                (0.0,) * 8,
                0.0,
                grid.date_of(day),
                equity_premium=EQUITY_PREMIUM_SENSITIVITY,
                overnight_addon=addon[day],
            )
        )
    for mine, theirs in zip(states, expected, strict=True):
        assert mine.overnight_addon == theirs.overnight_addon
        assert mine.equity_index == pytest.approx(theirs.equity_index, rel=1e-13)
        assert mine.node_rates == theirs.node_rates
    plain = reference_model()
    flat = flat_path(plain.initial, plain.grid)
    flat_paths = paths_from_innovations(plain, np.array([0]), zero)
    assert flat_paths.equity_index[0] == pytest.approx([s.equity_index for s in flat], rel=1e-13)
    assert np.all(flat_paths.equity_innovation_sum == 0.0)


def test_engine_states_start_at_the_opening_state_on_the_grid() -> None:
    model = reference_model()
    states = path_states(model, PRODUCTION, 3)
    assert len(states) == 41
    assert states[0] == model.initial
    for day, state in enumerate(states):
        assert state.day == day and state.date == model.dates[day]
        assert state.node_maturities_years == model.node_years
    paths = simulate(model, PathBlock(PRODUCTION, 0, 5))
    assert states[12].equity_index == paths.equity_index[3, 12]
    assert states[12].node_rates == tuple(paths.node_rates[3, 12])
    assert paths.row(PRODUCTION.path_id(3)) == 3


def test_tail_attribution_flags_use_the_regime_window() -> None:
    model = reference_model("calm")
    block = PathBlock(PRODUCTION, 0, 400)
    x = innovations(model, innovation_draws(model, block))
    paths = simulate(model, block)
    window = model.window
    assert window.equity_smallest is not None and window.equity_largest is not None
    equity = x[:, :, EQUITY_COLUMN]
    node = x[:, :, REFERENCE_NODE_COLUMN]
    assert np.array_equal(
        paths.equity_beyond_range[:, 1:],
        (equity > window.equity_largest) | (equity < window.equity_smallest),
    )
    assert np.array_equal(
        paths.node_beyond_range[:, 1:],
        (node > window.node_largest) | (node < window.node_smallest),
    )
    assert not paths.beyond_range[:, 0].any()
    assert paths.beyond_range.any()


@pytest.mark.parametrize("regime", ("full", "equity_stressed", "rate_stressed", "calm"))
def test_gaussian_innovations_have_the_regime_covariance(regime: str) -> None:
    model = reference_model(regime, "gaussian")
    checks = innovation_checks(model, innovation_draws(model, PathBlock(PRODUCTION, 0, 2500)))
    assert checks.law == "gaussian" and checks.mixing is None
    assert checks.covariance.n_draws == 100_000
    assert checks.covariance.degrees_of_freedom == 45
    assert checks.passed


@pytest.mark.parametrize("regime", ("full", "equity_stressed", "rate_stressed", "calm"))
def test_student_t_normals_and_mixing_variable_follow_their_laws(regime: str) -> None:
    model = reference_model(regime, "student_t")
    checks = innovation_checks(model, innovation_draws(model, PathBlock(PRODUCTION, 0, 2500)))
    assert checks.law == "student_t" and checks.mixing is not None
    assert checks.covariance.passed
    assert checks.mixing.passed
    assert checks.passed


def test_the_statistical_checks_reject_a_wrong_law() -> None:
    model = reference_model(law="gaussian")
    draws = innovation_draws(model, PathBlock(PRODUCTION, 0, 2500))
    x = innovations(model, draws).reshape(-1, 9)
    assert not covariance_test(x, 1.05 * model.covariance).passed
    student = reference_model(law="student_t")
    mixing = innovation_draws(student, PathBlock(PRODUCTION, 0, 2500)).mixing
    assert mixing is not None
    wrong = dataclasses.replace(student, nu=student.nu + 0.5)
    assert not mixing_test(wrong, mixing).passed


def test_root_seed_changes_every_path() -> None:
    model = reference_model()
    block = PathBlock(PRODUCTION, 0, 20)
    first = simulate(model, block)
    second = simulate(model, block, root_seed=ROOT_SEED + 1)
    assert not np.any(first.equity_index[:, 1:] == second.equity_index[:, 1:])


def test_invalid_inputs_are_refused() -> None:
    params = calibrated_parameters()
    grid = simulation_grid(load_fund_config(ROOT / "config" / "reference.json").time)
    with pytest.raises(PathError):
        market_model(params, grid, "volatile")
    with pytest.raises(PathError):
        market_model(params, grid, "full", "laplace")  # type: ignore[arg-type]
    with pytest.raises(PathError):
        market_model(params, grid, "full", overnight_addon=(0.0,) * 3)
    with pytest.raises(PathError):
        market_model(params, grid, "full", overnight_addon=(0.001,) * (grid.last_day + 1))
    with pytest.raises(PathError):
        market_model(params, grid, "full", equity_premium=math.inf)
    model = reference_model()
    with pytest.raises(PathError):
        simulate(model, PathBlock(PRODUCTION, 0, 2), 41)
    with pytest.raises(PathError):
        paths_from_innovations(model, np.array([0]), np.zeros((1, 5, 8)))
    with pytest.raises(PathError):
        paths_from_innovations(model, np.array([0]), np.full((1, 5, 9), np.nan))
    paths = simulate(model, PathBlock(PRODUCTION, 0, 2))
    with pytest.raises(PathError):
        market_states(model, paths, 2)
    with pytest.raises(PathError):
        paths.row(PILOT.path_id(0))
    with pytest.raises(PathError):
        mixing_test(reference_model(law="gaussian"), np.ones(10))
    with pytest.raises(PathError):
        covariance_test(np.ones((3, 9)), np.eye(9))
