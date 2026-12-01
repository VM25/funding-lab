"""Paired comparisons: the exact test, the paired interval, the bootstrap, contrasts and
the sizing-model comparison, on hand cases."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

from stress_testing import lattice, reference_config, reference_parameters, regimes

from marginbound.market.paths import configured_market_model, simulate
from marginbound.reporting.estimate import wilson_interval
from marginbound.reporting.paired import (
    FORECAST_DISCLOSURE,
    JACKKNIFE,
    NEWCOMBE,
    PairedError,
    SearchOutcome,
    compare,
    contrast_family,
    holm_adjusted,
    mcnemar_exact,
    newcombe_interval,
    paired_binary,
    paired_bootstrap,
    search_outcome,
    severity_change,
    sizing_comparison,
    sizing_market_paths,
    sizing_outcomes,
)
from marginbound.sizing.funding import regime_scenario
from marginbound.sizing.model import Policy, SizingOptions, prepare_book
from marginbound.stress.cells import (
    REFERENCE_CONFIGURATION,
    Cell,
    Contrast,
    Factor,
    FundingRegimeRef,
    PathRole,
    role_block,
)
from marginbound.stress.summary import SummaryArray, empty_summary

NAN = math.nan


def build(n: int) -> SummaryArray:
    a = empty_summary(n)
    a["path_id"] = np.arange(n)
    a["survival_days"] = 30
    a["censored"] = 1
    a["unmet_amount"] = NAN
    a["default_weight"] = NAN
    a["min_headroom"] = 10.0
    a["nav_horizon"] = 101.0
    a["terminal_free_cash"] = 10.0
    a["terminal_free_cash_net"] = 10.0
    return a


def fail(a: SummaryArray, i: int, unmet: float = 1.0, day: int = 10) -> None:
    a["status"][i] = 1
    a["survival_days"][i] = day
    a["censored"][i] = 0
    a["failure_day"][i] = day
    a["unmet_amount"][i] = unmet
    a["numerical_unmet"][i] = int(unmet < 1e-6)
    a["min_headroom"][i] = -unmet
    a["terminal_free_cash"][i] = NAN
    a["terminal_free_cash_net"][i] = NAN


def cell(policy: str) -> Cell:
    return Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef("tightened"),
        5.0,
        policy,
        covariance="full",
        law="student_t",
    )


# Exact test and interval ---------------------------------------------------------------------


def test_mcnemar_exact_hand_cases() -> None:
    assert mcnemar_exact(7, 1) == pytest.approx(18 / 256, abs=1e-15)
    assert mcnemar_exact(3, 1) == pytest.approx(10 / 16, abs=1e-15)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 12) == pytest.approx(2 * 0.5**12, abs=1e-15)


def _newcombe_reference(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """Newcombe's method 10 written out independently."""
    n = a + b + c + d
    z = float(stats.norm.ppf(0.975))

    def wilson(k: int) -> tuple[float, float]:
        p = k / n
        root = math.sqrt(4 * n * p * (1 - p) + z * z)
        return (
            (2 * n * p + z * z - z * root) / (2 * (n + z * z)),
            (2 * n * p + z * z + z * root) / (2 * (n + z * z)),
        )

    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b)
    l2, u2 = wilson(a + c)
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if denom == 0 else (a * d - b * c) / math.sqrt(denom)
    delta = math.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    eps = math.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    return (p1 - p2) - delta, (p1 - p2) + eps


@pytest.mark.parametrize("table", [(2, 3, 1, 4), (36, 12, 2, 0), (0, 0, 0, 50), (5, 0, 7, 88)])
def test_newcombe_interval_against_independent_formula(
    table: tuple[int, int, int, int],
) -> None:
    low, high = newcombe_interval(*table)
    ref_low, ref_high = _newcombe_reference(*table)
    assert low == pytest.approx(ref_low, abs=1e-12)
    assert high == pytest.approx(ref_high, abs=1e-12)
    a, b, c, _ = table
    n = sum(table)
    assert low <= (b - c) / n <= high
    assert wilson_interval(a + b, n)[0] <= (a + b) / n
    assert wilson_interval(0, n)[0] == 0.0 and wilson_interval(n, n)[1] == 1.0


def test_holm_adjustment_hand_case() -> None:
    assert holm_adjusted([0.01, 0.04, 0.03]) == pytest.approx((0.03, 0.06, 0.06))


# Binary comparison ---------------------------------------------------------------------------


def test_paired_binary_hand_case_with_bounds() -> None:
    base, other = build(10), build(10)
    for i in (0, 1, 2):
        fail(base, i)
    for i in (1, 2, 3, 4, 5):
        fail(other, i, unmet=1e-9 if i == 5 else 1.0)
    result = paired_binary(base, other)
    assert (result.both, result.other_only, result.base_only, result.neither) == (2, 3, 1, 4)
    assert result.difference == pytest.approx(0.2)
    assert result.p_value == pytest.approx(10 / 16)
    assert (result.lower, result.upper) == newcombe_interval(2, 3, 1, 4)
    assert result.interval_method == NEWCOMBE
    assert not result.target_met
    economic = paired_binary(base, other, "economic_failure")
    assert economic.other_only == 2
    numerical = paired_binary(base, other, "numerical_failure")
    assert (numerical.other_only, numerical.base_only) == (1, 0)
    base["status"][9] = 4
    bounded = paired_binary(base, other)
    assert bounded.excluded == 1 and bounded.n_pairs == 9
    assert bounded.bound_low == pytest.approx(0.1)
    assert bounded.bound_high == pytest.approx(0.2)


def test_paired_binary_weighted_matches_hand_values() -> None:
    base, other = build(4), build(4)
    for a in (base, other):
        a["default_weight"] = [1.0, 1.0, 2.0, 2.0]
    fail(base, 0)
    for i in (0, 1, 2):
        fail(other, i)
    result = paired_binary(base, other)
    assert result.weighted and result.interval_method == JACKKNIFE
    assert result.base_rate == pytest.approx(1 / 6)
    assert result.other_rate == pytest.approx(4 / 6)
    assert result.difference == pytest.approx(0.5)
    assert result.market_selection == pytest.approx(1 / 6 - 1 / 4)
    plain = build(4)
    with pytest.raises(PairedError):
        paired_binary(base, plain)


def test_precision_target_is_checked() -> None:
    base, other = build(200_000), build(200_000)
    for i in range(0, 200_000, 400):
        fail(other, i)
    result = paired_binary(base, other)
    assert result.half_width < 0.005 and result.target_met
    assert result.precision_target == 0.005
    assert result.precision.target_rule.startswith("half-width at most the larger of 0.5")
    assert result.precision.statement.endswith("target 0.005 met")
    assert result.precision.relative == pytest.approx(result.half_width / 0.0025)


def test_precision_target_scales_with_a_large_difference_and_is_stated_when_unmet() -> None:
    base, other = build(10), build(10)
    for i in (1, 2, 3, 4, 5):
        fail(other, i)
    fail(base, 0)
    result = paired_binary(base, other)
    assert result.difference == pytest.approx(0.4)
    assert result.precision_target == pytest.approx(0.04)
    assert not result.target_met and result.precision.target_met is False
    assert "not met" in result.precision.statement
    quiet = paired_binary(build(2000), build(2000))
    assert quiet.wording == "no failure observed"
    assert quiet.resolution_bound == pytest.approx(1 - 0.05 ** (1 / 2000))
    assert quiet.resolution_note is not None


def test_arms_on_other_paths_are_refused() -> None:
    base, other = build(5), build(5)
    other["path_id"] = np.arange(1, 6)
    with pytest.raises(PairedError):
        paired_binary(base, other)


# Bootstrap -----------------------------------------------------------------------------------


def test_bootstrap_is_reproducible_and_exact_for_a_constant_difference() -> None:
    generator = np.random.default_rng(3)
    base = generator.normal(size=500)
    other = base + 0.3
    first = paired_bootstrap(base, other, outcome="x", label="case.a", statistics=("mean", 0.05))
    again = paired_bootstrap(base, other, outcome="x", label="case.a", statistics=("mean", 0.05))
    assert first == again
    mean, quantile = first
    assert mean.difference == pytest.approx(0.3)
    assert mean.lower == pytest.approx(0.3) and mean.upper == pytest.approx(0.3)
    assert quantile.base_value == float(np.sort(base)[24])
    assert quantile.difference == pytest.approx(0.3)


def test_bootstrap_error_against_the_analytic_standard_error() -> None:
    generator = np.random.default_rng(11)
    base = generator.normal(size=4000)
    other = base + generator.normal(scale=2.0, size=4000)
    (result,) = paired_bootstrap(base, other, outcome="x", label="case.b")
    analytic = float(np.std(other - base, ddof=1)) / math.sqrt(4000)
    assert result.standard_error == pytest.approx(analytic, rel=0.06)
    assert result.lower < result.difference < result.upper
    (other_label,) = paired_bootstrap(base, other, outcome="x", label="case.c")
    assert other_label.lower != result.lower


def test_weighted_bootstrap_mean() -> None:
    base = np.array([1.0, 2.0, 3.0, np.nan])
    other = np.array([2.0, 2.0, 5.0, 1.0])
    w = np.array([1.0, 1.0, 2.0, 1.0])
    (result,) = paired_bootstrap(
        base, other, outcome="x", label="case.d", base_weights=w, other_weights=w
    )
    assert result.n_pairs == 3
    assert result.base_value == pytest.approx(9.0 / 4.0)
    assert result.other_value == pytest.approx(14.0 / 4.0)
    with pytest.raises(PairedError):
        paired_bootstrap(
            base,
            other,
            outcome="x",
            label="case.d",
            statistics=(0.5,),
            base_weights=w,
            other_weights=w,
        )
    with pytest.raises(PairedError):
        paired_bootstrap(base, other, outcome="x", label="Bad Label")


def test_bootstrap_time_at_the_path_cap() -> None:
    generator = np.random.default_rng(5)
    base = generator.normal(size=320_000)
    other = base + generator.normal(size=320_000)
    start = time.perf_counter()
    (result,) = paired_bootstrap(base, other, outcome="x", label="timing", resamples=50)
    elapsed = time.perf_counter() - start
    assert result.resamples == 50
    assert elapsed < 30.0


# Contrasts -----------------------------------------------------------------------------------


def test_compare_carries_the_disclosure_and_every_outcome() -> None:
    base, other = build(60), build(50)
    fail(base, 1, 0.4)
    fail(base, 3, 0.2)
    fail(other, 1, 0.6)
    fail(other, 3, 0.4)
    fail(other, 2, 1e-12)
    base["funding_cost"] = 0.1
    other["funding_cost"] = 0.2
    contrast = Contrast(Factor.POLICY, cell("buffer"), cell("rolling_horizon"))
    result = compare(contrast, base, other, opening_nav=100.0, resamples=200)
    assert result.disclosure == FORECAST_DISCLOSURE
    assert result.n_paths == 50 and result.base_paths == 60
    assert result.binary_outcome("failure").other_only == 1
    outcomes = {(c.outcome, c.statistic) for c in result.continuous}
    assert ("min_headroom", "quantile:0.01") in outcomes
    assert ("terminal_free_cash_net", "mean") in outcomes
    shortfall = next(c for c in result.continuous if c.outcome == "shortfall_share")
    assert shortfall.n_pairs == 2 and shortfall.difference == pytest.approx(0.002)
    cost = next(c for c in result.continuous if c.outcome == "total_cost")
    assert cost.difference == pytest.approx(0.1)
    rule = compare(
        Contrast(Factor.POLICY, cell("waterfall"), cell("buffer")),
        base,
        other,
        opening_nav=100.0,
        continuous=False,
    )
    assert rule.disclosure is None and rule.continuous == ()
    family = contrast_family("policies", [result, rule])
    assert family.size == 2 and family.disclosure == FORECAST_DISCLOSURE
    assert "2 contrasts" in family.note


def test_severity_change_statements() -> None:
    def outcome(key: str, severity: float | None, converged: bool = True) -> SearchOutcome:
        return SearchOutcome(key, True, severity is not None, converged, severity, 0.01, 0.02, 8.0)

    change = severity_change(outcome("a", 2.0), outcome("b", 1.5))
    assert change.difference == pytest.approx(-0.5)
    assert change.resolution == pytest.approx(0.06)
    assert severity_change(outcome("a", 2.0), outcome("b", 1.5, False)).difference is None
    none = severity_change(outcome("a", None), outcome("b", None))
    assert none.statement.startswith("no failure found")
    assert none.bound is None and none.direction is None
    up = severity_change(outcome("a", 6.9053), outcome("b", None))
    assert up.difference is None and up.direction == "increase"
    assert up.bound == pytest.approx(8.0 - 6.9053)
    assert "exceeds +1.0947" in up.statement
    assert (up.base_severity, up.other_severity) == (6.9053, None)
    flat = severity_change(outcome("a", None), outcome("b", 0.0))
    assert flat.direction == "decrease" and flat.bound == pytest.approx(8.0)
    assert "fails on the flat market path" in flat.statement and "below -8" in flat.statement
    to_flat = severity_change(outcome("a", 6.9053), outcome("b", 0.0))
    assert to_flat.difference == pytest.approx(-6.9053) and to_flat.direction is None


# Sizing model against the engine -------------------------------------------------------------


def test_sizing_paths_and_comparison_on_engine_paths() -> None:
    config = reference_config()
    params = reference_parameters()
    model = configured_market_model(config, params, "equity_stressed", "student_t")
    paths = simulate(model, role_block(PathRole.FINAL, 0, 40))
    converted = sizing_market_paths(paths, 30)
    assert np.allclose(converted.equity_ratio, np.exp(paths.equity_innovation_sum[:, :31]))
    node = paths.node_years.index(5.0)
    assert np.allclose(
        converted.node_change[:, :, 1],
        paths.node_rates[:, :31, node] - paths.node_rates[:, :1, node],
    )
    flags = paths.beyond_range[:, 1:31]
    expected = np.where(flags.any(axis=1), np.argmax(flags, axis=1) + 1, 0)
    assert np.array_equal(converted.first_beyond_day, expected)
    book = prepare_book(config, params, SizingOptions(standby_limit=5.0))
    scenario = regime_scenario(regimes(), lattice(), "severe")
    outcomes = sizing_outcomes(book, scenario, Policy.WATERFALL, paths)
    engine = build(40)
    engine["path_id"] = paths.path_ids
    for i in range(0, 40, 3):
        fail(engine, i, day=12)
    result = sizing_comparison(engine, outcomes)
    sized = np.asarray(outcomes.failed)
    engine_failed = np.zeros(40, dtype=bool)
    engine_failed[::3] = True
    assert result.both == int(np.count_nonzero(sized & engine_failed))
    assert result.sizing_only == int(np.count_nonzero(sized & ~engine_failed))
    assert result.engine.events == 14
    assert (result.engine_economic, result.engine_numerical) == (14, 0)
    assert result.n_paths == 40


def test_search_outcome_reads_a_stored_record() -> None:
    record: dict[str, object] = {
        "target": "reverse/1|x",
        "status": "computed",
        "outcome": "failure_found",
        "verification": {"status": "converged"},
        "candidate": {"severity": 2.25},
        "resolution": {"radial": 0.01, "overstatement_bound": 0.18},
        "domain": {"radius": 8.0},
    }
    found = search_outcome(record)
    assert found == SearchOutcome("reverse/1|x", True, True, True, 2.25, 0.01, 0.18, 8.0)
    none = dict(record, outcome="no_failure_found", candidate=None)
    none["verification"] = {"status": "not_applicable"}
    none["resolution"] = {"radial": 0.01, "overstatement_bound": None}
    quiet = search_outcome(none)
    assert quiet.severity is None and not quiet.failure_found and quiet.angular_bound == 0.0
    change = severity_change(found, search_outcome(dict(record, candidate={"severity": 3.0})))
    assert change.difference == pytest.approx(0.75)
    assert change.resolution == pytest.approx(0.02 + 0.36)
    with pytest.raises(PairedError, match="domain"):
        search_outcome({k: v for k, v in record.items() if k != "domain"})
