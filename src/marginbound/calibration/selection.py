"""Selection of the innovation distribution.

Primary rule: likelihood-ratio test of the Gaussian against the multivariate Student-t on
the simulated innovations, with ``nu`` by profile likelihood. The statistic is twice the
log-likelihood gain; its null distribution is the equal mixture of a point mass at zero
and chi-square(1), because the Gaussian lies on the boundary of the family. The Gaussian
is rejected at 5% when the statistic exceeds the critical value, and the Student-t family
is then adopted; otherwise the Gaussian is adopted. The test decides the family only: the
degrees of freedom of the adopted Student-t may be estimated on other series and are
passed to the coverage tests separately.

Coverage rule, reported beside the primary rule: sixteen unconditional-coverage tests per
candidate (two series, one-day and non-overlapping five-day horizons, four quantile
levels). Each test records the exact two-sided binomial p-value and the asymptotic
chi-square(1) p-value of the Kupiec statistic; the Holm correction at a family level of
5% per candidate is applied to the exact binomial p-values. The Gaussian is adopted if none
of its tests rejects; otherwise the Student-t if none of its tests rejects; otherwise the
candidate with the smaller largest Kupiec statistic, with the rejection recorded as a
limitation (an exact tie selects the Gaussian, the simpler candidate).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from marginbound.calibration.backtest import (
    COVERAGE_LEVELS,
    FAMILY_LEVEL,
    HORIZONS_DAYS,
    CoverageTest,
    Distribution,
    SimulatedQuantiles,
    coverage_test,
    gaussian_quantile,
    holm,
    student_t_quantile,
)
from marginbound.calibration.factors import FloatArray
from marginbound.calibration.series import block_sums
from marginbound.calibration.student_t import LR_CRITICAL, StudentTFit

N_TESTS = len(COVERAGE_LEVELS) * len(HORIZONS_DAYS) * 2


class SelectionError(ValueError):
    """Raised when the inputs of a selection rule are incomplete."""


class CoverageOutcome(StrEnum):
    """Branch reached by the coverage rule."""

    GAUSSIAN_NOT_REJECTED = "gaussian_not_rejected"
    STUDENT_T_NOT_REJECTED = "student_t_not_rejected"
    BOTH_REJECTED = "both_rejected"


@dataclass(frozen=True, slots=True)
class SeriesInput:
    """Daily observations of one test series and its model standard deviation.

    Attributes:
        values: Daily observations, currency units.
        daily_sd: Model one-day standard deviation ``sqrt(w' Sigma w)``.
    """

    values: FloatArray
    daily_sd: float


@dataclass(frozen=True, slots=True)
class CandidateTable:
    """Coverage tests of one candidate with the Holm outcome.

    Attributes:
        distribution: Candidate.
        tests: The coverage tests.
        holm_reject: Holm rejection flag per test.
        holm_adjusted: Holm-adjusted p-value per test.
    """

    distribution: Distribution
    tests: tuple[CoverageTest, ...]
    holm_reject: tuple[bool, ...]
    holm_adjusted: tuple[float, ...]

    @property
    def any_rejected(self) -> bool:
        """Whether Holm rejects at least one test."""
        return any(self.holm_reject)

    @property
    def max_statistic(self) -> float:
        """Largest Kupiec statistic in the table."""
        return max(t.result.statistic for t in self.tests)


def candidate_table(
    distribution: Distribution,
    tests: Sequence[CoverageTest],
    level: float = FAMILY_LEVEL,
) -> CandidateTable:
    """Apply the Holm correction to the exact binomial p-values of ``tests``."""
    if not tests:
        raise SelectionError("a candidate table needs at least one test")
    reject, adjusted = holm([t.result.binomial_p_value for t in tests], level)
    return CandidateTable(
        distribution=distribution,
        tests=tuple(tests),
        holm_reject=tuple(reject),
        holm_adjusted=tuple(adjusted),
    )


def coverage_tests(
    distribution: Distribution,
    series: Mapping[str, SeriesInput],
    nu: float | None,
    simulated: Mapping[int, SimulatedQuantiles] | None = None,
) -> list[CoverageTest]:
    """The coverage tests of one candidate for every series, horizon and level.

    Args:
        distribution: Candidate.
        series: Test series by name.
        nu: Degrees of freedom, required for the Student-t.
        simulated: Simulated unit-variance Student-t sum quantiles by horizon, required
            for the Student-t at horizons above one day.

    Raises:
        SelectionError: If a required input is missing.
    """
    tests: list[CoverageTest] = []
    for name, data in series.items():
        for horizon in HORIZONS_DAYS:
            values = data.values if horizon == 1 else block_sums(data.values, horizon)
            for i, level in enumerate(COVERAGE_LEVELS):
                se: float | None = None
                if distribution is Distribution.GAUSSIAN:
                    q = gaussian_quantile(level, data.daily_sd, horizon)
                elif nu is None:
                    raise SelectionError("the Student-t candidate needs nu")
                elif horizon == 1:
                    q = student_t_quantile(level, data.daily_sd, nu)
                else:
                    sim = None if simulated is None else simulated.get(horizon)
                    if sim is None or sim.levels != COVERAGE_LEVELS or sim.nu != nu:
                        raise SelectionError(f"no simulated quantiles for horizon {horizon}")
                    q = data.daily_sd * float(sim.quantiles[i])
                    se = data.daily_sd * float(sim.standard_errors[i])
                tests.append(coverage_test(name, values, horizon, level, q, se))
    return tests


@dataclass(frozen=True, slots=True)
class CoverageDecision:
    """Outcome of the coverage rule."""

    outcome: CoverageOutcome
    selected: Distribution
    limitation: bool


def coverage_rule(gaussian: CandidateTable, student_t: CandidateTable) -> CoverageDecision:
    """Apply the coverage rule to the two candidate tables.

    Raises:
        SelectionError: If a table is for the wrong candidate.
    """
    if (
        gaussian.distribution is not Distribution.GAUSSIAN
        or student_t.distribution is not Distribution.STUDENT_T
    ):
        raise SelectionError("tables must be the Gaussian and the Student-t, in that order")
    if not gaussian.any_rejected:
        return CoverageDecision(
            CoverageOutcome.GAUSSIAN_NOT_REJECTED, Distribution.GAUSSIAN, limitation=False
        )
    if not student_t.any_rejected:
        return CoverageDecision(
            CoverageOutcome.STUDENT_T_NOT_REJECTED, Distribution.STUDENT_T, limitation=False
        )
    selected = (
        Distribution.GAUSSIAN
        if gaussian.max_statistic <= student_t.max_statistic
        else Distribution.STUDENT_T
    )
    return CoverageDecision(CoverageOutcome.BOTH_REJECTED, selected, limitation=True)


@dataclass(frozen=True, slots=True)
class LikelihoodRatioDecision:
    """Outcome of the primary likelihood-ratio rule.

    Attributes:
        statistic: ``2 max(gain, 0)``.
        p_value: Mixture p-value.
        critical_value: Rejection threshold at 5%.
        gaussian_rejected: Whether the statistic exceeds the critical value.
        selected: Adopted distribution.
        nu: Degrees of freedom of the Student-t fit.
    """

    statistic: float
    p_value: float
    critical_value: float
    gaussian_rejected: bool
    selected: Distribution
    nu: float


def likelihood_ratio_rule(
    fit: StudentTFit, critical_value: float = LR_CRITICAL
) -> LikelihoodRatioDecision:
    """Apply the primary rule to a profile-likelihood fit."""
    statistic = fit.lr_statistic
    if not np.isfinite(statistic):
        raise SelectionError("non-finite likelihood-ratio statistic")
    rejected = statistic > critical_value
    return LikelihoodRatioDecision(
        statistic=statistic,
        p_value=fit.lr_p_value,
        critical_value=critical_value,
        gaussian_rejected=rejected,
        selected=Distribution.STUDENT_T if rejected else Distribution.GAUSSIAN,
        nu=fit.nu,
    )


@dataclass(frozen=True, slots=True)
class Selection:
    """Selected distribution with the outcome of both rules and the coverage tables."""

    primary: LikelihoodRatioDecision
    coverage: CoverageDecision
    gaussian_table: CandidateTable
    student_t_table: CandidateTable

    @property
    def selected(self) -> Distribution:
        """Distribution adopted by the primary rule."""
        return self.primary.selected


def student_t_table(
    series: Mapping[str, SeriesInput],
    nu: float,
    simulated: Mapping[int, SimulatedQuantiles],
) -> CandidateTable:
    """The sixteen coverage tests of the Student-t with ``nu``, Holm-corrected.

    Raises:
        SelectionError: If there are not exactly two series or a required simulated
            quantile set is missing.
    """
    if len(series) != 2:
        raise SelectionError(f"expected two test series, got {len(series)}")
    table = candidate_table(
        Distribution.STUDENT_T, coverage_tests(Distribution.STUDENT_T, series, nu, simulated)
    )
    if len(table.tests) != N_TESTS:
        raise SelectionError(f"expected {N_TESTS} tests per candidate")
    return table


def select_distribution(
    fit: StudentTFit,
    series: Mapping[str, SeriesInput],
    simulated: Mapping[int, SimulatedQuantiles],
    nu: float | None = None,
) -> Selection:
    """Evaluate both rules and return the decision with the full test tables.

    Args:
        fit: Profile-likelihood fit on which the likelihood-ratio test is evaluated.
        series: The two test series.
        simulated: Simulated Student-t sum quantiles at the Student-t ``nu``.
        nu: Degrees of freedom of the Student-t candidate in the coverage tests;
            ``fit.nu`` when ``None``.

    Raises:
        SelectionError: If there are not exactly two series, or a candidate does not have
            the expected number of tests.
    """
    if len(series) != 2:
        raise SelectionError(f"expected two test series, got {len(series)}")
    gaussian = candidate_table(
        Distribution.GAUSSIAN, coverage_tests(Distribution.GAUSSIAN, series, None)
    )
    student_t = student_t_table(series, fit.nu if nu is None else nu, simulated)
    if len(gaussian.tests) != N_TESTS:
        raise SelectionError(f"expected {N_TESTS} tests per candidate")
    return Selection(
        primary=likelihood_ratio_rule(fit),
        coverage=coverage_rule(gaussian, student_t),
        gaussian_table=gaussian,
        student_t_table=student_t,
    )
