"""Selection rules on synthetic test tables."""

import numpy as np
import pytest

from marginbound.calibration.backtest import (
    COVERAGE_LEVELS,
    CoverageTest,
    Distribution,
    KupiecResult,
    Tail,
    simulate_t_sum_quantiles,
)
from marginbound.calibration.selection import (
    N_TESTS,
    CandidateTable,
    CoverageOutcome,
    SelectionError,
    SeriesInput,
    candidate_table,
    coverage_rule,
    likelihood_ratio_rule,
    select_distribution,
    student_t_table,
)
from marginbound.calibration.student_t import LR_CRITICAL, StudentTFit


def table(
    distribution: Distribution, statistics: list[float], p_values: list[float]
) -> CandidateTable:
    tests = [
        CoverageTest(
            series="s",
            horizon=1,
            level=0.01,
            tail=Tail.LOWER,
            model_quantile=-1.0,
            mc_standard_error=None,
            result=KupiecResult(
                n_obs=1000,
                exceedances=10,
                expected_rate=0.01,
                statistic=s,
                p_value=p,
                binomial_p_value=p,
            ),
        )
        for s, p in zip(statistics, p_values, strict=True)
    ]
    return candidate_table(distribution, tests)


CALM = ([0.5] * 16, [0.5] * 16)
ONE_REJECTION = ([12.0] + [0.5] * 15, [1e-4] + [0.5] * 15)
MILD_REJECTION = ([9.0] + [0.5] * 15, [1e-3] + [0.5] * 15)
MARGINAL = ([5.0] + [0.5] * 15, [0.01] + [0.5] * 15)
"""0.01 > 0.05 / 16: not rejected after the Holm correction."""


def test_gaussian_branch() -> None:
    d = coverage_rule(table(Distribution.GAUSSIAN, *MARGINAL), table(Distribution.STUDENT_T, *CALM))
    assert d.outcome is CoverageOutcome.GAUSSIAN_NOT_REJECTED
    assert d.selected is Distribution.GAUSSIAN
    assert not d.limitation


def test_student_t_branch() -> None:
    d = coverage_rule(
        table(Distribution.GAUSSIAN, *ONE_REJECTION), table(Distribution.STUDENT_T, *CALM)
    )
    assert d.outcome is CoverageOutcome.STUDENT_T_NOT_REJECTED
    assert d.selected is Distribution.STUDENT_T
    assert not d.limitation


@pytest.mark.parametrize(
    ("gaussian", "student_t", "selected"),
    [
        (ONE_REJECTION, MILD_REJECTION, Distribution.STUDENT_T),
        (MILD_REJECTION, ONE_REJECTION, Distribution.GAUSSIAN),
        (ONE_REJECTION, ONE_REJECTION, Distribution.GAUSSIAN),
    ],
)
def test_both_rejected_branch(
    gaussian: tuple[list[float], list[float]],
    student_t: tuple[list[float], list[float]],
    selected: Distribution,
) -> None:
    d = coverage_rule(
        table(Distribution.GAUSSIAN, *gaussian), table(Distribution.STUDENT_T, *student_t)
    )
    assert d.outcome is CoverageOutcome.BOTH_REJECTED
    assert d.selected is selected
    assert d.limitation


def test_tables_in_wrong_order() -> None:
    with pytest.raises(SelectionError):
        coverage_rule(table(Distribution.STUDENT_T, *CALM), table(Distribution.GAUSSIAN, *CALM))


def fit_with_gain(gain: float) -> StudentTFit:
    return StudentTFit(
        nu=4.0,
        log_likelihood=-100.0 + gain,
        gaussian_log_likelihood=-100.0,
        grid=np.array([4.0]),
        profile=np.array([-100.0 + gain]),
        at_bound=False,
        n_obs=100,
        dimension=4,
    )


def test_likelihood_ratio_rule_branches() -> None:
    above = likelihood_ratio_rule(fit_with_gain(0.5 * LR_CRITICAL + 0.01))
    assert above.gaussian_rejected
    assert above.selected is Distribution.STUDENT_T
    below = likelihood_ratio_rule(fit_with_gain(0.5 * LR_CRITICAL - 0.01))
    assert not below.gaussian_rejected
    assert below.selected is Distribution.GAUSSIAN
    negative = likelihood_ratio_rule(fit_with_gain(-3.0))
    assert negative.statistic == 0.0
    assert negative.p_value == 1.0
    assert negative.selected is Distribution.GAUSSIAN


def test_select_distribution_builds_sixteen_tests_per_candidate() -> None:
    rng = np.random.default_rng(0)
    series = {
        "a": SeriesInput(values=rng.standard_normal(2000), daily_sd=1.0),
        "b": SeriesInput(values=0.5 * rng.standard_normal(2000), daily_sd=0.5),
    }
    fit = fit_with_gain(10.0)
    sim = simulate_t_sum_quantiles(fit.nu, 5, COVERAGE_LEVELS, 1, "t", n_sums=100_000)
    selection = select_distribution(fit, series, {5: sim})
    assert len(selection.gaussian_table.tests) == N_TESTS == 16
    assert len(selection.student_t_table.tests) == N_TESTS
    assert selection.selected is Distribution.STUDENT_T
    five_day = [t for t in selection.student_t_table.tests if t.horizon == 5]
    assert all(t.mc_standard_error is not None for t in five_day)
    assert all(t.result.n_obs == 400 for t in five_day)
    with pytest.raises(SelectionError):
        select_distribution(fit, series, {})


def test_holm_uses_exact_binomial_p_values() -> None:
    """Asymptotic p-values all 0.5, exact binomial 1e-4 on one test: Holm rejects it."""
    tests = [
        CoverageTest(
            series="s",
            horizon=1,
            level=0.01,
            tail=Tail.LOWER,
            model_quantile=-1.0,
            mc_standard_error=None,
            result=KupiecResult(
                n_obs=1000,
                exceedances=10,
                expected_rate=0.01,
                statistic=0.5,
                p_value=0.5,
                binomial_p_value=1e-4 if i == 0 else 0.5,
            ),
        )
        for i in range(16)
    ]
    t = candidate_table(Distribution.GAUSSIAN, tests)
    assert t.holm_reject[0] and not any(t.holm_reject[1:])
    assert t.holm_adjusted[0] == pytest.approx(16e-4)


def test_coverage_at_a_separate_nu() -> None:
    """The likelihood-ratio decision comes from the fit; the Student-t coverage tests use
    the given nu and its simulated quantiles."""
    rng = np.random.default_rng(1)
    series = {
        "a": SeriesInput(values=rng.standard_normal(2000), daily_sd=1.0),
        "b": SeriesInput(values=rng.standard_normal(2000), daily_sd=1.0),
    }
    fit = fit_with_gain(10.0)
    nu = fit.nu + 3.0
    sim = simulate_t_sum_quantiles(nu, 5, COVERAGE_LEVELS, 1, "t", n_sums=100_000)
    selection = select_distribution(fit, series, {5: sim}, nu=nu)
    assert selection.primary.nu == fit.nu
    direct = student_t_table(series, nu, {5: sim})
    assert [t.model_quantile for t in selection.student_t_table.tests] == [
        t.model_quantile for t in direct.tests
    ]
    with pytest.raises(SelectionError):
        select_distribution(fit, series, {5: sim})
    with pytest.raises(SelectionError):
        student_t_table({"a": series["a"]}, nu, {5: sim})
