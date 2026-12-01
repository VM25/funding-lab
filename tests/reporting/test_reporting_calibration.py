"""Calibration spread of the default effects by reweighting."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from marginbound.counterparty.study import CounterpartyModel
from marginbound.reporting.calibration import (
    METHOD,
    SPREAD_QUANTITIES,
    CalibrationError,
    calibration_weights,
    default_effect_spread,
    forced_day_probability,
)
from marginbound.reporting.estimate import close_out_effect
from marginbound.reporting.paired import paired_binary
from marginbound.stress.cells import (
    REFERENCE_CONFIGURATION,
    Cell,
    DefaultDesign,
    DefaultMode,
    FundingRegimeRef,
    PathRole,
    role_block,
)
from marginbound.stress.runner import counterparty_model, resolve_cell
from marginbound.stress.scenarios import StudyResolver
from marginbound.stress.summary import SummaryArray, empty_summary

ROOT = Path(__file__).resolve().parents[2]


def test_reweighting_is_an_exact_change_of_measure() -> None:
    rng = np.random.default_rng(7)
    steps = rng.uniform(0.001, 0.02, size=(5, 31))
    steps[:, 0] = 0.0
    base = np.cumsum(steps, axis=1)
    other = np.cumsum(steps * rng.uniform(0.5, 1.5, size=steps.shape), axis=1)
    days = np.arange(1, 31, dtype=np.int64)
    for row in range(5):
        cumulative0 = np.repeat(base[row : row + 1], 30, axis=0)
        cumulative1 = np.repeat(other[row : row + 1], 30, axis=0)
        q0 = forced_day_probability(cumulative0, days)
        q1 = forced_day_probability(cumulative1, days)
        f0 = -math.expm1(-base[row, -1])
        f1 = -math.expm1(-other[row, -1])
        assert q0.sum() == pytest.approx(f0, rel=1e-12)
        conditional = q0 / f0
        weights = f0 * q1 / q0
        assert float(np.sum(conditional * weights)) == pytest.approx(f1, rel=1e-12)


def _forced_cell(beta: float) -> Cell:
    return Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef("tightened"),
        5.0,
        "waterfall",
        covariance="rate_stressed",
        law="student_t",
        default=DefaultDesign(
            mode=DefaultMode.FORCED,
            dealer="dealer_a",
            preset="medium",
            beta=beta,
            keep_other_defaults=False,
        ),
    )


def _rows(n: int, weights: np.ndarray, days: np.ndarray) -> SummaryArray:
    rows = empty_summary(n)
    rows["path_id"] = role_block(PathRole.FINAL, 0, n).path_ids
    for name in ("failure_amount", "unmet_amount", "nav_at_failure"):
        rows[name] = math.nan
    rows["survival_days"] = 30
    rows["min_headroom"] = np.linspace(-1.0, 3.0, n)
    rows["status"] = np.where(np.arange(n) % 4 == 0, 1, 0)
    rows["default_weight"] = weights
    rows["default_day_a"] = days
    rows["closeout_posted_a"] = 2.0
    rows["closeout_ia_a"] = 1.0
    rows["closeout_payable_a"] = math.nan
    return rows


def test_weights_of_a_forced_arm_and_the_spread() -> None:
    resolver = StudyResolver.from_root(ROOT)
    n = 24
    cell = _forced_cell(1.0)
    model = counterparty_model(resolve_cell(resolver, cell))
    sample = model.simulate(role_block(PathRole.FINAL, 0, n), exposures=False).conditional(
        "dealer_a"
    )
    forced = _rows(n, np.asarray(sample.weights), np.asarray(sample.days))
    weights, check = calibration_weights(model, "dealer_a", forced)
    assert check.paths == n and check.weights_identical == n and check.days_identical == n
    assert check.days_not_determined == 0
    assert sorted(weights) == list(range(10))
    assert np.array_equal(weights[0], np.asarray(sample.weights))
    assert all(np.all(w > 0.0) for w in weights.values())
    assert any(not np.allclose(weights[k], weights[0]) for k in range(1, 10))
    base = forced.copy()
    base["status"] = 0
    spread = {q.quantity: q for q in default_effect_spread(base, forced, "dealer_a", weights)}
    assert tuple(spread) == SPREAD_QUANTITIES
    incidence = spread["failure_with_default"]
    assert incidence.sets == tuple(range(10))
    expected = float(np.sum(weights[0] * (forced["status"] == 1)) / np.sum(weights[0]))
    assert incidence.production == pytest.approx(expected)
    assert spread["failure_without_default"].values == (0.0,) * 10
    assert spread["trapped_collateral_mean"].production == pytest.approx(3.0)
    assert all(size <= n for size in incidence.effective_sample_sizes)
    altered = forced.copy()
    altered["default_weight"][0] += 1e-9
    with pytest.raises(CalibrationError):
        calibration_weights(model, "dealer_a", altered)
    with pytest.raises(CalibrationError):
        calibration_weights(model, "dealer_a", forced, sets=(1, 2))


def test_beta_zero_spread_is_degenerate() -> None:
    resolver = StudyResolver.from_root(ROOT)
    n = 12
    model = counterparty_model(resolve_cell(resolver, _forced_cell(0.0)))
    sample = model.simulate(role_block(PathRole.FINAL, 0, n), exposures=False).conditional(
        "dealer_a"
    )
    forced = _rows(n, np.asarray(sample.weights), np.asarray(sample.days))
    weights, _ = calibration_weights(model, "dealer_a", forced)
    for k in range(1, 10):
        assert np.allclose(weights[k], weights[0], rtol=1e-12, atol=0.0)


def _kish(weights: np.ndarray) -> float:
    return float(np.sum(weights)) ** 2 / float(np.sum(weights * weights))


def _without_default(rows: SummaryArray, path: int) -> None:
    rows["default_day_a"][path] = 0
    for name in ("closeout_posted_a", "closeout_ia_a", "closeout_payable_a"):
        rows[name][path] = math.nan


def _reweighted_arms(n: int) -> tuple[SummaryArray, SummaryArray, dict[int, np.ndarray]]:
    """A no-default arm and a forced arm on the same paths under two weight vectors: the
    close-out amount is fixed on two paths in three, and on path 1 a liquidity failure
    comes before the forced day."""
    rng = np.random.default_rng(11)
    weights = {0: rng.uniform(0.2, 1.0, n), 1: rng.uniform(0.2, 1.0, n)}
    days = np.arange(n, dtype=np.int64) % 9 + 2
    forced = _rows(n, weights[0], days)
    forced["closeout_payable_a"] = np.where(np.arange(n) % 3 == 0, math.nan, 0.5)
    forced["status"][1] = 1
    forced["failure_day"][1] = days[1] - 1
    _without_default(forced, 1)
    base = forced.copy()
    base["status"] = 0
    return base, forced, weights


def _weighted(rows: SummaryArray, weights: np.ndarray) -> SummaryArray:
    copy = rows.copy()
    copy["default_weight"] = weights
    return copy


def test_effective_sample_size_is_over_the_paths_of_each_quantity() -> None:
    n = 18
    base, forced, weights = _reweighted_arms(n)
    spread = {q.quantity: q for q in default_effect_spread(base, forced, "dealer_a", weights)}
    determined = forced["default_day_a"] > 0
    fixed = determined & np.isfinite(forced["closeout_payable_a"])
    assert int(np.count_nonzero(determined)) == n - 1
    assert int(np.count_nonzero(fixed)) < n - 1
    for name in SPREAD_QUANTITIES:
        sizes = spread[name].effective_sample_sizes
        if name == "trapped_collateral_mean":
            assert sizes == tuple(_kish(weights[k][determined]) for k in (0, 1))
        elif name == "payable_mean":
            assert sizes == tuple(_kish(weights[k][fixed]) for k in (0, 1))
        else:
            assert sizes == tuple(_kish(weights[k]) for k in (0, 1))
    for k in (0, 1):
        effect = close_out_effect(_weighted(forced, weights[k]), "dealer_a")
        trapped, payable = effect.trapped_collateral, effect.payable
        assert trapped is not None and payable is not None
        assert trapped.n_paths == n - 1 and payable.n_paths == int(np.count_nonzero(fixed))
        found = spread["trapped_collateral_mean"]
        assert found.values[k] == trapped.estimate
        assert found.effective_sample_sizes[k] == pytest.approx(
            trapped.effective_sample_size, rel=1e-12
        )
        found = spread["payable_mean"]
        assert found.values[k] == payable.estimate
        assert found.effective_sample_sizes[k] == pytest.approx(
            payable.effective_sample_size, rel=1e-12
        )
    assert "effective sample size" in METHOD


def test_effective_sample_size_leaves_out_non_financial_paths() -> None:
    n = 18
    base, forced, weights = _reweighted_arms(n)
    base["status"][2] = 4
    forced["status"][5] = 3
    in_base = np.arange(n) != 2
    in_forced = np.arange(n) != 5
    spread = {q.quantity: q for q in default_effect_spread(base, forced, "dealer_a", weights)}
    determined = in_forced & (forced["default_day_a"] > 0)
    for k in (0, 1):
        w = weights[k]
        paired = paired_binary(_weighted(base, w), _weighted(forced, w), "failure")
        assert paired.n_pairs == n - 2
        for name in SPREAD_QUANTITIES[:4]:
            size = spread[name].effective_sample_sizes[k]
            assert size == _kish(w[in_base & in_forced])
            assert size == pytest.approx(paired.effective_sample_size, rel=1e-12)
        headroom = spread["min_headroom_mean_difference"].effective_sample_sizes[k]
        assert headroom == min(_kish(w[in_forced]), _kish(w[in_base]))
        trapped = spread["trapped_collateral_mean"].effective_sample_sizes[k]
        assert trapped == _kish(w[determined])


def _forced_arm(n: int) -> tuple[CounterpartyModel, SummaryArray]:
    resolver = StudyResolver.from_root(ROOT)
    model = counterparty_model(resolve_cell(resolver, _forced_cell(1.0)))
    sample = model.simulate(role_block(PathRole.FINAL, 0, n), exposures=False).conditional(
        "dealer_a"
    )
    return model, _rows(n, np.asarray(sample.weights), np.asarray(sample.days))


def test_default_not_determined_on_a_path_is_counted_apart() -> None:
    n = 24
    model, forced = _forced_arm(n)
    reference, _ = calibration_weights(model, "dealer_a", forced)
    days = forced["default_day_a"].copy()
    failed, errored = (int(i) for i in np.flatnonzero(days >= 2)[:2])
    stopped = forced.copy()
    stopped["status"][failed] = 1
    stopped["failure_day"][failed] = days[failed] - 1
    stopped["status"][errored] = 4
    for path in (failed, errored):
        _without_default(stopped, path)
    weights, check = calibration_weights(model, "dealer_a", stopped)
    assert check.paths == n and check.weights_identical == n
    assert check.days_identical == n - 2 and check.days_not_determined == 2
    assert all(np.array_equal(weights[k], reference[k]) for k in reference)


def test_other_differences_in_default_days_raise() -> None:
    n = 24
    model, forced = _forced_arm(n)
    path = int(np.flatnonzero(forced["default_day_a"] >= 2)[0])
    day = int(forced["default_day_a"][path])
    valid = forced.copy()
    valid["status"][path] = 0
    _without_default(valid, path)
    same_day = forced.copy()
    same_day["status"][path] = 1
    same_day["failure_day"][path] = day
    _without_default(same_day, path)
    moved = forced.copy()
    moved["default_day_a"][path] = day - 1
    errored = moved.copy()
    errored["status"][path] = 4
    for rows in (valid, same_day, moved, errored):
        with pytest.raises(CalibrationError, match="1 stored default days differ"):
            calibration_weights(model, "dealer_a", rows)
