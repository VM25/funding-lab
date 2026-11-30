"""Day-by-day matching of the marginal survival curve, its out-of-sample verification and
the terminal-only comparison.

Statistical tolerances. The calibration and verification sets of these tests have equal
size ``N``, so the out-of-sample gap carries the sampling error of both: its standard
deviation is about ``sqrt(2) se_t``. Gaps are compared with ``0.005 F*(t) + 4 sqrt(2) se_t``.
The full criterion, ``0.005 F*(t) + 3 se_t`` on 4,000,000 paths per set, is evaluated by
the calibration run.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import numpy.typing as npt
import pytest
from counterparty_testing import model
from scipy import optimize

from marginbound.calibration.parameters import DistributionName
from marginbound.counterparty.distress import distress_index, tabulate_distress
from marginbound.counterparty.intensity import (
    cumulative_default_probability,
    default_day_distribution,
    mean_default_day,
    scale_approximation,
)
from marginbound.counterparty.matching import (
    CurveAccumulator,
    MatchingError,
    _solve_day,
    batches,
    match_survival_curve,
    match_terminal_only,
    verify_scale_curve,
)
from marginbound.counterparty.types import (
    BETA_GRID,
    ROOT_RESIDUAL_TOLERANCE,
    CounterpartyError,
    CounterpartyTimeline,
    DistressIndex,
    intensity_paths,
)
from marginbound.market.paths import simulate_equity
from marginbound.market.streams import VERIFICATION, PathBlock, calibration_set

FloatArray = npt.NDArray[np.float64]

N = 20_000


def timeline() -> CounterpartyTimeline:
    return CounterpartyTimeline(model().dates)


@cache
def index(law: DistributionName, purpose: str, n: int = N) -> DistressIndex:
    """Distress index of days 0..29 of a calibration or verification block."""
    m = model("reference", "full", law)
    table = tabulate_distress(m, 20_000, diagnostics=False) if law == "student_t" else None
    block = PathBlock(calibration_set(0) if purpose == "calibration" else VERIFICATION, 0, n)
    return distress_index(simulate_equity(m, block, 29), m, table)


def constructed(values: FloatArray) -> DistressIndex:
    full = np.zeros((values.shape[0], 30))
    full[:, 1:] = values
    return DistressIndex("gaussian", "full", np.arange(values.shape[0]), full)


def test_at_zero_dependence_the_scale_is_the_target_intensity() -> None:
    tl = timeline()
    target = tl.target_cumulative_probability(0.02)
    result = match_survival_curve(0.02, 0.0, index("student_t", "calibration"), tl)
    np.testing.assert_allclose(result.curve.scale[1:], 0.02, rtol=1e-13, atol=0)
    assert result.curve.scale[0] == 0.0
    assert result.max_residual <= ROOT_RESIDUAL_TOLERANCE
    np.testing.assert_allclose(result.achieved, target, rtol=0, atol=ROOT_RESIDUAL_TOLERANCE)
    for day in result.days:
        # g_t(0) = F*(t - 1) - F*(t) once day t - 1 is matched.
        assert day.floor_value == pytest.approx(
            target[day.day - 1] - target[day.day], abs=ROOT_RESIDUAL_TOLERANCE
        )
        assert day.bracketed
    assert result.curve.law == "student_t" and result.curve.regime == "full"
    assert result.curve.n_paths == N and result.curve.calibration_set == 0


@pytest.mark.parametrize("law", ["gaussian", "student_t"])
@pytest.mark.parametrize("lam", [0.001, 0.02, 0.10])
def test_every_day_is_matched_to_the_root_tolerance_on_the_grid(
    law: DistributionName, lam: float
) -> None:
    tl = timeline()
    distress = index(law, "calibration")
    target = tl.target_cumulative_probability(lam)
    for beta in BETA_GRID:
        result = match_survival_curve(lam, beta, distress, tl)
        assert result.max_residual <= ROOT_RESIDUAL_TOLERANCE
        assert result.unique
        # Day 1 uses Z_0 = 0, so a(1) = lambda* for every beta.
        assert result.curve.scale[1] == pytest.approx(lam, rel=1e-13)
        # The frozen curve through the canonical intensity reproduces the target in sample.
        paths = intensity_paths("dealer_a", result.curve, distress, tl)
        achieved = cumulative_default_probability(paths).mean(axis=0)
        np.testing.assert_allclose(achieved, target, rtol=1e-12, atol=ROOT_RESIDUAL_TOLERANCE)


def test_two_path_case_against_an_independent_root_finder() -> None:
    tl = timeline()
    delta = tl.intensity_year_fractions()
    z = np.array([np.linspace(0.0, 1.8, 29), -(np.linspace(0.0, 0.9, 29) ** 2)], dtype=np.float64)
    distress = constructed(z)
    lam, beta = 0.10, 1.5
    target = tl.target_cumulative_probability(lam)
    result = match_survival_curve(lam, beta, distress, tl)
    cumulative = np.zeros(2)
    full = distress.values
    for day in range(1, 31):
        x = np.exp(beta * full[:, day - 1]) * delta[day]
        previous = cumulative.copy()

        def equation(
            a: float,
            previous: FloatArray = previous,
            x: FloatArray = x,
            goal: float = float(target[day]),
        ) -> float:
            return float(np.mean(1.0 - np.exp(-previous - a * x))) - goal

        root = optimize.brentq(equation, 0.0, 10.0, xtol=1e-18, rtol=1e-15, maxiter=500)
        assert result.curve.scale[day] == pytest.approx(root, rel=1e-12)
        cumulative = previous + root * x
    assert result.days[0].iterations >= 2 and all(d.slope > 0.0 for d in result.days)


def test_zero_target_gives_a_zero_scale() -> None:
    tl = timeline()
    result = match_survival_curve(0.0, 1.0, index("gaussian", "calibration"), tl)
    np.testing.assert_array_equal(result.curve.scale, 0.0)
    assert result.max_residual == 0.0 and result.unique
    verification = verify_scale_curve(result.curve, index("gaussian", "verification"), tl)
    assert verification.passed and verification.max_relative_gap == 0.0


@pytest.mark.parametrize("law", ["gaussian", "student_t"])
def test_matched_marginal_holds_out_of_sample(law: DistributionName) -> None:
    tl = timeline()
    calibration = index(law, "calibration")
    verification = index(law, "verification")
    for lam in (0.001, 0.10):
        for beta in BETA_GRID:
            curve = match_survival_curve(lam, beta, calibration, tl).curve
            result = verify_scale_curve(curve, verification, tl)
            assert result.n_paths == N
            target = result.target
            bound = 0.005 * target + 4.0 * math.sqrt(2.0) * result.standard_error
            assert np.all(np.abs(result.gap[1:]) <= bound[1:])
            if beta == 0.0:
                assert result.passed
                np.testing.assert_allclose(result.estimate, target, rtol=1e-12, atol=0)
                assert float(np.max(result.standard_error)) <= 1e-15


def test_verification_criterion_and_its_moments() -> None:
    tl = timeline()
    curve = match_survival_curve(0.02, 1.0, index("gaussian", "calibration"), tl).curve
    distress = index("gaussian", "verification")
    result = verify_scale_curve(curve, distress, tl, batch_paths=3_000)
    paths = intensity_paths("dealer_b", curve, distress, tl)
    pd = cumulative_default_probability(paths)
    exact = np.array([math.fsum(column) for column in pd.T]) / N
    np.testing.assert_allclose(result.estimate, exact, rtol=1e-14)
    np.testing.assert_allclose(
        result.standard_error, pd.std(axis=0, ddof=1) / math.sqrt(N), rtol=1e-10, atol=1e-17
    )
    weights = paths.default_weights()
    exact_weights = np.array([math.fsum(column) for column in weights.T]) / N
    np.testing.assert_allclose(result.mean_weights, exact_weights, rtol=1e-14)
    bound = 0.005 * result.target + 3.0 * result.standard_error
    np.testing.assert_allclose(result.bound, bound, rtol=1e-15)
    assert result.passed == bool(np.all(np.abs(result.gap[1:]) <= bound[1:]))
    assert result.max_bound_ratio == pytest.approx(
        float(np.max(np.abs(result.gap[1:]) / bound[1:])), rel=1e-12
    )
    assert result.horizon_mean == result.estimate[-1]
    # Accumulating batch by batch from two workers' halves is bit-identical.
    first, second = CurveAccumulator(curve, tl), CurveAccumulator(curve, tl)
    parts = list(batches(distress, 3_000))
    for part in parts[:3]:
        first.add(part)
    for part in parts[3:]:
        second.add(part)
    first.extend(second)
    merged = first.result()
    np.testing.assert_array_equal(merged.estimate, result.estimate)
    np.testing.assert_array_equal(merged.standard_error, result.standard_error)
    other = match_survival_curve(0.02, 2.0, index("gaussian", "calibration"), tl).curve
    with pytest.raises(CounterpartyError):
        first.extend(CurveAccumulator(other, tl))


def test_scale_profile_follows_its_approximation() -> None:
    tl = timeline()
    n = N
    for beta in (-1.0, 1.0, 2.0):
        curve = match_survival_curve(0.001, beta, index("gaussian", "calibration"), tl).curve
        profile = curve.scale / 0.001
        approximation = scale_approximation(beta)
        days = np.arange(1, 31)
        # a(t) / lambda* is about 1 / mean(exp(beta Z_{t-1})); its relative sampling error is
        # the coefficient of variation of exp(beta Z_{t-1}) over sqrt(N).
        cv = np.sqrt(np.expm1(beta**2 * (days - 1) / 30.0))
        tolerance = 4.0 * cv / math.sqrt(n) + 1e-3
        np.testing.assert_array_less(
            np.abs(profile[1:] / approximation[1:] - 1.0), tolerance + 1e-15
        )


def test_terminal_only_matching_hits_the_horizon_and_shifts_defaults_later() -> None:
    tl = timeline()
    calibration = index("gaussian", "calibration")
    verification = index("gaussian", "verification")
    lam, beta = 0.02, 2.0
    terminal = match_terminal_only(lam, beta, calibration, tl)
    target = tl.target_cumulative_probability(lam)
    assert terminal.terminal_only and len(terminal.days) == 1
    assert abs(terminal.achieved[30] - target[30]) <= ROOT_RESIDUAL_TOLERANCE
    assert terminal.in_sample_gap <= ROOT_RESIDUAL_TOLERANCE
    np.testing.assert_array_equal(terminal.curve.scale[1:], terminal.curve.scale[1])
    assert terminal.curve.scale[1] < lam
    matched = match_survival_curve(lam, beta, calibration, tl).curve
    flat = verify_scale_curve(terminal.curve, verification, tl)
    curve = verify_scale_curve(matched, verification, tl)
    assert flat.estimate[1] < 0.5 * target[1]
    later = mean_default_day(default_day_distribution(flat.mean_weights))
    earlier = mean_default_day(default_day_distribution(curve.mean_weights))
    assert later - earlier > 2.0
    at_zero = match_terminal_only(lam, 0.0, calibration, tl)
    assert at_zero.curve.scale[1] == pytest.approx(lam, rel=1e-13)


def test_matching_does_not_depend_on_how_the_index_was_computed() -> None:
    tl = timeline()
    m = model("reference", "full", "gaussian")
    block = PathBlock(calibration_set(3), 0, 6_000)
    whole = distress_index(simulate_equity(m, block, 29), m)
    pieces = np.vstack(
        [distress_index(simulate_equity(m, c, 29), m).values for c in block.chunks(1_700)]
    )
    joined = DistressIndex("gaussian", "full", block.path_ids, pieces)
    first = match_survival_curve(0.1, -2.0, whole, tl, calibration_set=3)
    second = match_survival_curve(0.1, -2.0, joined, tl, calibration_set=3)
    np.testing.assert_array_equal(first.curve.scale, second.curve.scale)
    assert first.curve.calibration_set == 3


def test_matching_errors() -> None:
    tl = timeline()
    distress = index("gaussian", "calibration")
    with pytest.raises(CounterpartyError):
        match_survival_curve(-0.01, 1.0, distress, tl)
    with pytest.raises(CounterpartyError):
        match_survival_curve(0.01, math.nan, distress, tl)
    with pytest.raises(CounterpartyError):
        match_survival_curve(0.01, 1.0, distress, tl, horizon=31)
    with pytest.raises(CounterpartyError):
        match_survival_curve(0.01, 1.0, distress, tl, tolerance=0.0)
    with pytest.raises(CounterpartyError):
        match_terminal_only(0.01, 1.0, distress, tl, tolerance=-1.0)
    short = DistressIndex("gaussian", "full", np.arange(3), np.zeros((3, 10)))
    with pytest.raises(CounterpartyError):
        match_survival_curve(0.01, 1.0, short, tl)
    with pytest.raises(CounterpartyError):
        match_survival_curve(0.01, 1.0, distress, tl, calibration_set=10)
    curve = match_survival_curve(0.01, 1.0, distress, tl).curve
    with pytest.raises(CounterpartyError):
        verify_scale_curve(curve, index("student_t", "verification"), tl)
    with pytest.raises(CounterpartyError):
        list(batches(distress, 0))
    with pytest.raises(MatchingError):
        _solve_day(5, np.full(4, 1.0), np.full(4, 0.01), 0.1, 0.1, ROOT_RESIDUAL_TOLERANCE)
