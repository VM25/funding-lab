"""Calibration spread of the default effects by reweighting."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from marginbound.reporting.calibration import (
    SPREAD_QUANTITIES,
    CalibrationError,
    calibration_weights,
    default_effect_spread,
    forced_day_probability,
)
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
