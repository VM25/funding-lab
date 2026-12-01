"""Estimators of targeted paired samples on constructed data with known answers."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from marginbound.reporting.estimate import (
    NO_FAILURE_OBSERVED,
    NOT_VERIFIED,
    REPORTED,
    distribution,
    proportion,
    quantiles,
)
from marginbound.reporting.paired import (
    FORECAST_DISCLOSURE,
    NEWCOMBE,
    mcnemar_exact,
    paired_binary,
    paired_bootstrap,
)
from marginbound.reporting.weighted import (
    DESIGN_AND_SIMULATION,
    ESCALATION_NOTE,
    NO_ESCALATION_NOTE,
    VARIANCE_NOTE,
    Stratum,
    TargetedSample,
    WeightedError,
    census_sample,
    computational_share,
    remainder_bound,
    reweighted_mean,
    reweighted_quantile,
    targeted_binary,
    targeted_compare,
    targeted_sample,
    weighted_incidence,
    weighted_mean,
    weighted_paired_bootstrap,
    weighted_quantile,
    weighted_sign_test,
    weighted_total,
)
from marginbound.stress.cells import REFERENCE_CONFIGURATION, Cell, FundingRegimeRef
from marginbound.stress.summary import SummaryArray, empty_summary

NAN = math.nan


def summary(ids: Sequence[int], failing: Sequence[int] = ()) -> SummaryArray:
    a = empty_summary(len(ids))
    a["path_id"] = np.asarray(ids)
    a["survival_days"] = 30
    a["censored"] = 1
    for name in ("failure_amount", "unmet_amount", "nav_at_failure", "default_weight"):
        a[name] = NAN
    a["min_headroom"] = 10.0
    a["nav_horizon"] = 101.0
    a["terminal_free_cash"] = 10.0
    a["terminal_free_cash_net"] = 9.0
    position = {int(p): i for i, p in enumerate(ids)}
    for p in failing:
        i = position[int(p)]
        a["status"][i] = 1
        a["survival_days"][i] = 10
        a["censored"][i] = 0
        a["failure_day"][i] = 10
        a["unmet_amount"][i] = 0.5
        a["min_headroom"][i] = -0.5
        a["terminal_free_cash"][i] = NAN
        a["terminal_free_cash_net"][i] = NAN
    return a


def two_strata() -> TargetedSample:
    """Stratum A taken whole (3 of 3), stratum B drawn at random (2 of 10)."""
    return targeted_sample(
        [0, 1, 2, 7, 11],
        ["a", "a", "a", "b", "b"],
        [1.0, 1.0, 1.0, 0.2, 0.2],
        {"a": 3, "b": 10},
        remainder="b",
    )


def cell(policy: str) -> Cell:
    return Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef("tightened"),
        5.0,
        policy,
        covariance="rate_stressed",
        law="student_t",
    )


# Design --------------------------------------------------------------------------------------


def test_sample_design_is_validated() -> None:
    sample = two_strata()
    assert sample.population == 13 and sample.size == 5 and not sample.census
    assert sample.weights.tolist() == [1.0, 1.0, 1.0, 5.0, 5.0]
    assert sample.strata[0].whole and not sample.strata[1].whole
    with pytest.raises(WeightedError, match="n_h / N_h"):
        targeted_sample([0, 1], ["a", "b"], [1.0, 0.5], {"a": 1, "b": 4})
    with pytest.raises(WeightedError, match="without a size"):
        targeted_sample([0], ["a"], [1.0], {"b": 1})
    with pytest.raises(WeightedError):
        Stratum("x", 2, 3)
    with pytest.raises(WeightedError, match="declared"):
        TargetedSample(
            np.arange(2, dtype=np.int64),
            np.zeros(2, dtype=np.int64),
            np.ones(2),
            (Stratum("a", 3, 3),),
        )
    with pytest.raises(WeightedError, match="remainder"):
        TargetedSample(
            np.arange(2, dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            np.array([0.5, 0.5]),
            (Stratum("a", 2, 1, True), Stratum("b", 2, 1, True)),
        )


# Horvitz-Thompson estimators -----------------------------------------------------------------


def test_horvitz_thompson_hand_case() -> None:
    sample = two_strata()
    y = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    total, variance = weighted_total(sample, y)
    # T = 1 + 2 + 3 + 5 (4 + 6); V = 10^2 (1 - 0.2) var(4, 6) / 2
    assert total == 56.0
    assert variance == pytest.approx(100 * 0.8 * 2.0 / 2)
    mean = weighted_mean(sample, y)
    assert mean.estimate == pytest.approx(56 / 13)
    assert mean.design_variance == pytest.approx(80 / 169)
    w = sample.weights
    spread = float(np.sum(w * (y - 56 / 13) ** 2)) / 12
    assert mean.simulation_variance == pytest.approx(spread / 13)
    assert mean.standard_error == pytest.approx(math.sqrt(spread / 13 + 80 / 169))
    assert mean.effective_sample_size == pytest.approx(169 / 53)
    whole, drawn = mean.strata
    assert whole.design_variance == 0.0 and drawn.design_variance == pytest.approx(80 / 169)
    assert mean.precision.target is None and mean.precision.target_met is None


def test_weighted_incidence_on_effective_counts() -> None:
    sample = targeted_sample(
        [0, 1, 2, 3], ["a", "a", "b", "b"], [1.0, 1.0, 0.25, 0.25], {"a": 2, "b": 8}
    )
    found = weighted_incidence(sample, np.array([1.0, 0.0, 1.0, 0.0]))
    # p = (1 + 4) / 10; design 8^2 (1 - 1/4) 0.5 / 2 / 100; binomial p (1 - p) / 10
    assert found.estimate == pytest.approx(0.5)
    assert found.design_variance == pytest.approx(0.12)
    assert found.simulation_variance == pytest.approx(0.025)
    trials, count = 10 / 5.8, 5 / 5.8
    assert found.effective_trials == pytest.approx(trials)
    assert found.effective_events == pytest.approx(count)
    assert found.lower == pytest.approx(float(stats.beta.ppf(0.025, count, trials - count + 1)))
    assert found.upper == pytest.approx(float(stats.beta.ppf(0.975, count + 1, trials - count)))
    none = weighted_incidence(sample, np.zeros(4))
    kish = 100 / (2 + 2 * 16)
    assert none.one_sided and none.wording == NO_FAILURE_OBSERVED
    assert none.upper == pytest.approx(1 - 0.05 ** (1 / kish))
    assert none.precision.statement.startswith("no failure observed: one-sided 95% upper bound")


def test_weighted_quantile_hand_case() -> None:
    sample = two_strata()
    y = np.array([1.0, 2.0, 3.0, 20.0, 10.0])
    # sorted 1, 2, 3, 10, 20 with weights 1, 1, 1, 5, 5: cumulative 1, 2, 3, 8, 13
    assert weighted_quantile(sample, y, 0.2) == 3.0
    assert weighted_quantile(sample, y, 0.5) == 10.0
    assert weighted_quantile(sample, y, 0.9) == 20.0
    assert weighted_quantile(sample, y, 3 / 13 - 1e-9) == 3.0


# Reduction to the plain estimators -----------------------------------------------------------


def test_every_estimator_reduces_exactly_when_every_probability_is_one() -> None:
    rng = np.random.default_rng(7)
    n = 777
    x = rng.normal(size=n)
    y = x + 0.3 * rng.normal(size=n)
    sample = census_sample(np.arange(n))
    mean = weighted_mean(sample, x)
    plain = distribution(x)
    assert plain is not None
    assert mean.estimate == plain.mean and mean.standard_error == plain.standard_error
    assert mean.design_variance == 0.0
    assert (mean.lower, mean.upper) == (plain.mean_lower, plain.mean_upper)
    for level in (0.01, 0.05, 0.5, 0.99):
        assert weighted_quantile(sample, x, level) == quantiles(x, (level,))[0].value
    indicator = (rng.random(n) < 0.03).astype(np.float64)
    incidence = weighted_incidence(sample, indicator)
    exact = proportion(int(indicator.sum()), n)
    assert (incidence.estimate, incidence.lower, incidence.upper) == (
        exact.estimate,
        exact.lower,
        exact.upper,
    )
    assert incidence.effective_trials == n
    statistics = ("mean", 0.05, 0.5)
    weighted = weighted_paired_bootstrap(
        sample, x, y, outcome="o", label="t", statistics=statistics, resamples=300
    )
    unweighted = paired_bootstrap(
        x, y, outcome="o", label="t", statistics=statistics, resamples=300
    )
    assert weighted == unweighted
    base = summary(range(200), failing=range(0, 200, 9))
    other = summary(range(200), failing=range(0, 200, 7))
    changed = targeted_binary(census_sample(np.arange(200)), base, other)
    reference = paired_binary(base, other)
    assert changed.change == reference.difference
    assert (changed.lower, changed.upper) == (reference.lower, reference.upper)
    assert changed.interval_method == NEWCOMBE and changed.design_variance == 0.0
    assert changed.p_value == reference.p_value
    assert changed.remainder_bound is None and not changed.escalation


def test_strata_taken_whole_carry_no_design_variance() -> None:
    sample = targeted_sample(
        [0, 1, 2, 3, 4], ["a", "a", "b", "b", "b"], [1.0] * 5, {"a": 2, "b": 3}
    )
    assert sample.census
    y = np.array([1.0, 5.0, 2.0, 8.0, 3.0])
    found = weighted_mean(sample, y)
    assert found.design_variance == 0.0
    assert all(s.design_variance == 0.0 for s in found.strata)
    assert weighted_total(sample, y) == (19.0, 0.0)
    rng = np.random.default_rng(3)
    x, z = rng.normal(size=5), rng.normal(size=5)
    assert weighted_paired_bootstrap(
        sample, x, z, outcome="o", label="w", resamples=40
    ) == paired_bootstrap(x, z, outcome="o", label="w", resamples=40)


# Difference estimator and the unsampled remainder --------------------------------------------


CERTAINTY = list(range(1000))
REMAINDER_SAMPLE = list(range(1000, 8000, 7))


def remainder_design() -> TargetedSample:
    ids = CERTAINTY + REMAINDER_SAMPLE
    return targeted_sample(
        ids,
        ["certainty"] * 1000 + ["remainder"] * 1000,
        [1.0] * 1000 + [1000 / 7000] * 1000,
        {"certainty": 1000, "remainder": 7000},
        remainder="remainder",
    )


def test_remainder_with_no_change_is_bounded() -> None:
    sample = remainder_design()
    assert len(REMAINDER_SAMPLE) == 1000
    reference = summary(range(8000), failing=range(50))
    other = summary(CERTAINTY + REMAINDER_SAMPLE, failing=range(60))
    found = targeted_binary(sample, reference, other)
    bound = (7000 / 8000) * (1 - 0.05 ** (1 / 1000))
    assert remainder_bound(8000, 7000, 1000) == pytest.approx(bound, rel=1e-15)
    assert found.change == pytest.approx(10 / 8000)
    assert found.design_variance == 0.0
    assert found.remainder_bound == pytest.approx(bound, rel=1e-15)
    assert not found.escalation and found.remainder_changes == 0
    assert found.reference is not None and found.reference.events == 50
    assert found.other_rate == pytest.approx(60 / 8000)
    assert found.interval_method == DESIGN_AND_SIMULATION
    assert found.precision.target == 0.005 and found.precision.target_met is True
    assert found.target_met_with_remainder is True
    assert "could contribute at most" in found.statement
    (certainty, rest) = found.strata
    assert (certainty.to_event, certainty.bound) == (10, None)
    assert rest.to_event == 0 and rest.bound == pytest.approx(bound)


def test_a_change_in_the_random_stratum_is_estimated_and_flagged() -> None:
    sample = remainder_design()
    reference = summary(range(8000), failing=range(50))
    changed_path = REMAINDER_SAMPLE[10]
    other = summary(CERTAINTY + REMAINDER_SAMPLE, failing=[*range(50), changed_path])
    found = targeted_binary(sample, reference, other, escalate=True)
    assert found.change == pytest.approx(7.0 / 8000)
    assert found.escalation and found.escalation_rule and found.remainder_changes == 1
    assert found.subsampled_changes == 0
    assert found.remainder_bound is None and found.target_met_with_remainder is None
    d = np.zeros(1000)
    d[10] = 1.0
    expected = 7000**2 * (1 - 1 / 7) * float(np.var(d, ddof=1)) / 1000 / 8000**2
    assert found.design_variance == pytest.approx(expected)
    assert ESCALATION_NOTE in found.statement
    plain = targeted_binary(sample, reference, other)
    assert not plain.escalation and not plain.escalation_rule and plain.remainder_changes == 1
    assert NO_ESCALATION_NOTE in plain.statement and ESCALATION_NOTE not in plain.statement
    assert plain.design_lower is not None and plain.design_upper is not None
    half = float(stats.norm.ppf(0.975)) * math.sqrt(expected)
    assert plain.design_lower == pytest.approx(plain.change - half)
    assert plain.upper - plain.lower > plain.design_upper - plain.design_lower
    assert plain.variance_note == VARIANCE_NOTE


def test_weighted_sign_test_is_exact_on_the_weighted_statistic() -> None:
    assert weighted_sign_test([]) == 1.0
    assert weighted_sign_test([(Fraction(1), 0, 0)]) == 1.0
    assert weighted_sign_test([(Fraction(5, 2), 7, 2), (Fraction(5, 2), 1, 3)]) == mcnemar_exact(
        8, 5
    )
    strata = [(Fraction(1), 3, 8), (Fraction(25, 2), 1, 0)]
    observed = abs(1 * (3 - 8) + 12.5 * (1 - 0))
    tail = 0.0
    for signs in itertools.product((-1, 1), repeat=12):
        total = sum(signs[:11]) + 12.5 * signs[11]
        if abs(total) >= observed:
            tail += 0.5**12
    assert weighted_sign_test(strata) == pytest.approx(tail, rel=1e-12)
    assert tail == pytest.approx(1 - (1 + 11 + 55) / 2048)
    assert mcnemar_exact(4, 8) != pytest.approx(tail)
    with pytest.raises(WeightedError):
        weighted_sign_test([(Fraction(0), 1, 0)])


def test_changes_in_a_capped_stratum_are_not_counted_as_the_remainder() -> None:
    ids = list(range(0, 2000, 4)) + list(range(2000, 8000, 10))
    sample = targeted_sample(
        ids,
        ["certainty"] * 500 + ["random"] * 600,
        [0.25] * 500 + [0.1] * 600,
        {"certainty": 2000, "random": 6000},
        remainder="random",
    )
    reference = summary(range(8000), failing=range(2000))
    other = summary(ids, failing=range(0, 2000, 8))
    found = targeted_binary(sample, reference, other)
    assert found.subsampled_changes == 250 and found.remainder_changes == 0
    assert found.change == pytest.approx(-0.125)
    assert found.remainder_bound == pytest.approx(remainder_bound(8000, 6000, 600))
    assert not found.escalation
    assert found.p_value == pytest.approx(2.0 * 0.5**250, rel=1e-9)
    assert "of a stratum sampled with equal probability" in found.statement


def test_a_remainder_bound_above_the_target_is_stated() -> None:
    sample = targeted_sample(
        list(range(0, 2000, 10)),
        ["random"] * 200,
        [0.1] * 200,
        {"random": 2000},
        remainder="random",
    )
    reference = summary(range(2000), failing=[])
    other = summary(range(0, 2000, 10), failing=[])
    found = targeted_binary(sample, reference, other)
    assert found.precision.target_met is True
    assert found.target_met_with_remainder is False
    assert "target not met once the remainder bound is included" in found.statement


def test_targeted_binary_refuses_an_incomplete_reference() -> None:
    sample = remainder_design()
    with pytest.raises(WeightedError, match="every path"):
        targeted_binary(sample, summary(range(7999)), summary(CERTAINTY + REMAINDER_SAMPLE))
    with pytest.raises(WeightedError, match="missing"):
        targeted_binary(sample, summary(range(8000)), summary(CERTAINTY))


# Computational statuses ----------------------------------------------------------------------


def test_computational_share_raw_and_weighted() -> None:
    sample = remainder_design()
    arm = summary(CERTAINTY + REMAINDER_SAMPLE)
    arm["status"][1500] = 4
    one = computational_share(sample, arm)
    assert one.computational == 1 and one.raw_share == 1 / 2000
    assert one.weighted_share == pytest.approx(7 / 8000)
    assert one.verified and one.status == REPORTED
    assert one.exact_upper == proportion(1, 2000).upper
    arm["status"][1600] = 4
    two = computational_share(sample, arm)
    assert two.weighted_share == pytest.approx(14 / 8000)
    assert not two.verified and two.status == NOT_VERIFIED
    heavy = targeted_sample(
        list(range(11)), ["a"] + ["b"] * 10, [1.0] + [10 / 4000] * 10, {"a": 1, "b": 4000}
    )
    single = summary(range(11))
    single["status"][5] = 4
    lone = computational_share(heavy, single)
    assert lone.weighted_share > 0.001 and lone.verified


# Weighted bootstrap and the targeted contrast ------------------------------------------------


def test_weighted_bootstrap_is_seeded_and_weighted() -> None:
    sample = two_strata()
    base = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    other = base + np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    first = weighted_paired_bootstrap(
        sample, base, other, outcome="o", label="s", statistics=("mean", 0.5), resamples=200
    )
    again = weighted_paired_bootstrap(
        sample, base, other, outcome="o", label="s", statistics=("mean", 0.5), resamples=200
    )
    assert first == again
    mean = first[0]
    assert mean.weighted and mean.difference == pytest.approx(10 / 13)
    assert mean.base_value == pytest.approx(56 / 13)
    median = first[1]
    # base: cumulative 1, 2, 3, 8, 13 reaches 6.5 at 4; other at 5
    assert (median.base_value, median.other_value) == (4.0, 5.0)


def test_targeted_compare_end_to_end() -> None:
    sample = remainder_design()
    reference = summary(range(8000), failing=range(50))
    other = summary(CERTAINTY + REMAINDER_SAMPLE, failing=range(55))
    result = targeted_compare(
        cell("waterfall"),
        cell("rolling_horizon"),
        sample,
        reference,
        other,
        opening_nav=100.0,
        resamples=50,
    )
    assert result.disclosure == FORECAST_DISCLOSURE
    assert [b.outcome for b in result.binary] == [
        "failure",
        "economic_failure",
        "numerical_failure",
    ]
    assert result.binary[0].change == pytest.approx(5 / 8000)
    outcomes = {(c.outcome, c.statistic) for c in result.continuous}
    assert ("terminal_free_cash", "mean") in outcomes
    assert ("terminal_free_cash_net", "mean") in outcomes
    assert ("min_headroom", "quantile:0.05") in outcomes
    record = result.as_record()
    assert record["kind"] == "targeted" and record["status"] == REPORTED
    assert (
        targeted_compare(
            cell("waterfall"),
            cell("buffer"),
            sample,
            reference,
            other,
            opening_nav=100.0,
            resamples=20,
        ).disclosure
        is None
    )


# Reweighting ---------------------------------------------------------------------------------


def test_reweighted_mean_and_quantile() -> None:
    values = np.array([1.0, 2.0, NAN, 4.0])
    weights = np.array([1.0, 3.0, 5.0, 0.0])
    found = reweighted_mean(values, weights)
    assert found.estimate == pytest.approx(7 / 4)
    assert found.effective_sample_size == pytest.approx(16 / 10)
    assert found.included == 3
    assert reweighted_quantile(values, weights, 0.25).estimate == 1.0
    assert reweighted_quantile(values, weights, 0.3).estimate == 2.0
    with pytest.raises(WeightedError):
        reweighted_mean(values, -weights)
