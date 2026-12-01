"""Per-cell estimates on constructed summaries with known answers."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from marginbound.counterparty.exposure import (
    ExposureKey,
    ExposureMeasure,
    exposure_profile,
    order_statistic_ranks,
)
from marginbound.reporting.estimate import (
    NO_FAILURE_OBSERVED,
    NOT_VERIFIED,
    REPORTED,
    EstimateError,
    FlatPathOutcome,
    cell_aggregate,
    close_out_effect,
    conditional_estimate,
    costs,
    distribution,
    exposure_profile_record,
    failure_causes,
    failure_incidence,
    flat_path_label,
    headroom,
    nav_outcomes,
    paired_target,
    precision_of,
    proportion,
    quantiles,
    shortfall,
    solvency_at_failure,
    survival,
    tail_attribution,
    terminal_liquidity,
    wilson_interval,
    zero_event_bound,
)
from marginbound.reporting.manifest import Envelope
from marginbound.stress.cells import (
    REFERENCE_CONFIGURATION,
    Cell,
    DefaultDesign,
    DefaultMode,
    FundingRegimeRef,
    MarketShock,
)
from marginbound.stress.summary import SummaryArray, empty_summary, obligation_class_of

NAN = math.nan


def build(n: int) -> SummaryArray:
    """``n`` valid, censored paths with plain values."""
    a = empty_summary(n)
    a["path_id"] = np.arange(n)
    a["survival_days"] = 30
    a["censored"] = 1
    for name in ("failure_amount", "unmet_amount", "nav_at_failure", "default_weight"):
        a[name] = NAN
    for suffix in ("_a", "_b"):
        for name in ("closeout_posted", "closeout_ia", "closeout_payable"):
            a[name + suffix] = NAN
        a["closeout_in_horizon" + suffix] = -1
    a["policy_rejections"] = -1
    a["policy_clips"] = -1
    a["min_headroom"] = 10.0
    a["nav_min"] = 99.0
    a["nav_horizon"] = 101.0
    a["terminal_free_cash"] = 10.0
    a["terminal_free_cash_net"] = 10.0
    return a


def fail(
    a: SummaryArray,
    i: int,
    day: int,
    unmet: float,
    *,
    kind: int = 1,
    party: int = 1,
    position: int = 9,
    nav: float = 50.0,
) -> None:
    """Make path ``i`` a liquidity failure."""
    a["status"][i] = 1
    a["survival_days"][i] = day
    a["censored"][i] = 0
    a["failure_day"][i] = day
    a["failure_class"][i] = kind
    a["failure_counterparty"][i] = party
    a["failure_position"][i] = position
    a["failure_amount"][i] = unmet + 1.0
    a["unmet_amount"][i] = unmet
    a["numerical_unmet"][i] = int(unmet < 1e-6)
    a["nav_at_failure"][i] = nav
    a["min_headroom"][i] = -unmet
    a["nav_horizon"][i] = nav
    a["terminal_free_cash"][i] = NAN
    a["terminal_free_cash_net"][i] = NAN


def computational(a: SummaryArray, i: int) -> None:
    """Make path ``i`` a computational-error path."""
    a["status"][i] = 4
    a["survival_days"][i] = -1
    a["censored"][i] = 0
    a["min_headroom"][i] = NAN
    a["terminal_free_cash"][i] = NAN
    a["terminal_free_cash_net"][i] = NAN


def stochastic(policy: str = "waterfall", default: DefaultDesign | None = None) -> Cell:
    cell = Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef("tightened"),
        5.0,
        policy,
        covariance="full",
        law="student_t",
    )
    return cell if default is None else cell.but(default=default)


# Proportions ---------------------------------------------------------------------------------


def test_clopper_pearson_against_beta_quantiles_and_binomial_tails() -> None:
    p = proportion(3, 1000)
    assert p.lower == pytest.approx(float(stats.beta.ppf(0.025, 3, 998)), abs=1e-15)
    assert p.upper == pytest.approx(float(stats.beta.ppf(0.975, 4, 997)), abs=1e-15)
    assert float(stats.binom.sf(2, 1000, p.lower)) == pytest.approx(0.025, abs=1e-10)
    assert float(stats.binom.cdf(3, 1000, p.upper)) == pytest.approx(0.025, abs=1e-10)
    assert not p.one_sided and p.wording is None


def test_zero_events_give_the_one_sided_bound_and_no_failure_wording() -> None:
    p = proportion(0, 20_000, zero_wording=NO_FAILURE_OBSERVED)
    assert p.one_sided and p.lower == 0.0
    assert p.upper == pytest.approx(1.0 - 0.05 ** (1.0 / 20_000), rel=1e-12)
    assert p.upper == pytest.approx(1.4978e-4, rel=1e-4)
    assert p.wording == NO_FAILURE_OBSERVED


def test_wilson_interval_against_hand_formula() -> None:
    z = float(stats.norm.ppf(0.975))
    k, n = 3, 1000
    phat = k / n
    centre = (phat + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    low, high = wilson_interval(k, n)
    assert low == pytest.approx(centre - half, abs=1e-15)
    assert high == pytest.approx(centre + half, abs=1e-15)


# Incidence, survival -------------------------------------------------------------------------


def test_incidence_splits_numerical_and_economic_beside_the_contractual_total() -> None:
    a = build(10)
    fail(a, 0, 5, 1e-9)
    fail(a, 1, 7, 0.5)
    computational(a, 2)
    estimate = failure_incidence(a)
    assert estimate.counts.paths == 10
    assert estimate.counts.financial == 9 and estimate.counts.computational == 1
    assert estimate.contractual is not None and estimate.contractual.events == 2
    assert estimate.contractual.trials == 9
    assert estimate.numerical is not None and estimate.numerical.events == 1
    assert estimate.economic is not None and estimate.economic.events == 1
    assert estimate.bound_as_failures == pytest.approx(3 / 10)
    assert estimate.bound_as_survivors == pytest.approx(2 / 10)
    assert estimate.status == NOT_VERIFIED


def test_incidence_is_reported_below_the_computational_limit() -> None:
    a = build(2000)
    computational(a, 0)
    estimate = failure_incidence(a)
    assert estimate.status == REPORTED
    assert estimate.contractual is not None and estimate.contractual.events == 0
    assert estimate.contractual.wording == NO_FAILURE_OBSERVED


def test_survival_function_and_restricted_mean_hand_case() -> None:
    a = build(6)
    fail(a, 0, 3, 1.0)
    fail(a, 1, 3, 1.0)
    fail(a, 2, 10, 1.0)
    computational(a, 5)
    s = survival(a)
    assert s is not None
    assert s.n_paths == 5 and s.computational == 1
    assert s.survival[0] == 1.0 and s.survival[1] == 1.0
    assert s.survival[2] == pytest.approx(0.6) and s.survival[8] == pytest.approx(0.6)
    assert s.survival[9] == pytest.approx(0.4) and s.survival[29] == pytest.approx(0.4)
    assert s.rmst == pytest.approx(15.2)
    sum_survival = 1.0 + sum(s.survival[:29])
    assert s.rmst == pytest.approx(sum_survival)
    assert s.rmst_standard_error == pytest.approx(
        float(np.std([3, 3, 10, 30, 30], ddof=1)) / math.sqrt(5)
    )
    assert s.rmst_bound_low == pytest.approx((76 + 1) / 6)
    assert s.rmst_bound_high == pytest.approx((76 + 30) / 6)
    assert s.failed_by_day[2] == 2 and s.failed_by_day[9] == 3
    interval = proportion(2, 5)
    assert s.lower[2] == pytest.approx(1.0 - interval.upper)
    assert s.upper[2] == pytest.approx(1.0 - interval.lower)
    assert s.survival_bound_low[29] == pytest.approx(1.0 - 4 / 6)


# Distributions and headroom ------------------------------------------------------------------


def test_quantile_and_order_statistic_interval() -> None:
    values = np.arange(1.0, 101.0)
    (q,) = quantiles(values[::-1], (0.05,))
    assert q.rank == 5 and q.value == 5.0
    low, high, coverage = order_statistic_ranks(0.05, 100, 0.95)
    assert low is not None and high is not None
    assert q.lower == float(low) and q.upper == float(high)
    law = stats.binom(100, 0.05)
    assert float(law.cdf(high - 1) - law.cdf(low - 1)) == pytest.approx(coverage)
    assert coverage >= 0.95


def test_distribution_mean_interval() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])
    d = distribution(values, (0.5,))
    assert d is not None
    se = float(np.std(values, ddof=1)) / 2.0
    assert d.mean == 2.5 and d.standard_error == pytest.approx(se)
    assert d.mean_lower == pytest.approx(2.5 - float(stats.norm.ppf(0.975)) * se)
    assert distribution(np.array([])) is None


def test_headroom_quantiles_with_computational_bounds() -> None:
    a = build(5)
    a["min_headroom"][:4] = [5.0, -2.0, 3.0, 1.0]
    computational(a, 4)
    h = headroom(a, (0.5,))
    assert h.n_paths == 4 and h.computational == 1
    assert h.distribution is not None
    assert h.distribution.quantile(0.5).value == 1.0
    assert h.negative is not None and h.negative.events == 1
    (bound,) = h.bounds
    assert bound.as_failures == 1.0 and bound.as_survivors == 3.0


def test_negative_headroom_of_numerical_scale_is_counted_separately() -> None:
    a = build(6)
    a["min_headroom"][:] = [-2.7e-15, -2.8e-17, -1e-6, -1.0000001e-6, -0.5, 0.0]
    h = headroom(a, (0.5,))
    assert h.threshold == 1e-6
    assert h.negative is not None and h.negative.events == 2
    assert h.negative_numerical is not None and h.negative_numerical.events == 3
    assert h.negative.trials == h.negative_numerical.trials == 6


# Shortfall, solvency, NAV, terminal liquidity, costs, tail -----------------------------------


def test_shortfall_share_and_causes() -> None:
    a = build(5)
    fail(a, 0, 5, 0.5, kind=1, party=1, position=9, nav=30.0)
    fail(a, 1, 6, 2.0, kind=12, party=2, position=12, nav=-5.0)
    fail(a, 2, 7, 1e-10, kind=1, party=1, position=9, nav=40.0)
    s = shortfall(a, 100.0)
    assert (s.failures, s.numerical, s.economic) == (3, 1, 2)
    assert s.share_all is not None and s.share_all.maximum == pytest.approx(0.02)
    assert s.share_economic is not None and s.share_economic.mean == pytest.approx(0.0125)
    causes = failure_causes(a)
    assert causes[0].failures == 2 and causes[0].numerical == 1 and causes[0].economic == 1
    assert causes[0].obligation_class == str(obligation_class_of(1))
    assert causes[0].counterparty == "repo_lender"
    assert causes[1].counterparty == "dealer_a" and causes[1].failures == 1
    assert causes[0].share.estimate == pytest.approx(2 / 3)
    sol = solvency_at_failure(a, 100.0)
    assert sol.positive_all is not None and sol.positive_all.events == 2
    assert sol.ratio_all is not None and sol.ratio_all.minimum == pytest.approx(-0.05)
    assert sol.positive_economic is not None and sol.positive_economic.trials == 2
    with pytest.raises(EstimateError):
        shortfall(a, 0.0)


def test_nav_terminal_liquidity_and_costs() -> None:
    a = build(4)
    a["max_drawdown"] = [1.0, 2.0, 3.0, 10.0]
    a["first_insolvent_day"] = [0, 0, 0, 12]
    a["terminal_new_borrowing"] = [0.0, 5.0, 0.0, 0.0]
    a["terminal_new_standby"] = [0.0, 0.0, 2.0, 0.0]
    a["terminal_free_cash_net"] = a["terminal_free_cash"] - [0.0, 5.0, 2.0, 0.0]
    a["funding_cost"] = [0.1, 0.2, 0.3, 0.4]
    a["liquidation_cost"] = [0.0, 0.1, 0.0, 0.1]
    a["credit_loss"] = 0.0
    fail(a, 3, 20, 1.0)
    nav = nav_outcomes(a, 100.0)
    assert nav.insolvency is not None and nav.insolvency.events == 1
    assert nav.drawdown_share is not None and nav.drawdown_share.maximum == pytest.approx(0.1)
    assert nav.horizon_nav_survivors is not None and nav.horizon_nav_survivors.n_paths == 3
    t = terminal_liquidity(a)
    assert t.survivors == 3
    assert t.gross is not None and t.gross.mean == pytest.approx(10.0)
    assert t.net is not None and t.net.mean == pytest.approx((10 + 5 + 8) / 3)
    assert t.with_new_financing is not None and t.with_new_financing.events == 2
    c = costs(a)
    assert c.total is not None and c.total.mean == pytest.approx(1.2 / 4)


def test_tail_attribution_shares() -> None:
    a = build(6)
    a["beyond_range"] = [1, 0, 1, 0, 0, 0]
    fail(a, 0, 3, 1.0)
    fail(a, 1, 4, 1.0)
    t = tail_attribution(a)
    assert t is not None
    assert t.failing is not None and (t.failing.events, t.failing.trials) == (1, 2)
    assert t.all_paths is not None and (t.all_paths.events, t.all_paths.trials) == (2, 6)
    det = build(1)
    det["beyond_range"] = -1
    assert tail_attribution(det) is None


# Conditional on a default --------------------------------------------------------------------


def test_weighted_conditional_incidence_and_close_out() -> None:
    a = build(4)
    a["default_weight"] = [0.1, 0.2, 0.3, 0.4]
    fail(a, 0, 5, 1.0)
    fail(a, 2, 6, 1.0)
    a["default_day_a"] = [3, 3, 25, 25]
    a["closeout_posted_a"] = [1.0, 2.0, 0.0, 0.0]
    a["closeout_ia_a"] = [3.6, 3.6, 3.6, 3.6]
    a["closeout_payable_a"] = [0.5, NAN, NAN, NAN]
    a["closeout_in_horizon_a"] = [1, 1, 0, 0]
    design = DefaultDesign(DefaultMode.FORCED, "dealer_a", "medium", 0.0)
    result = conditional_estimate(stochastic(default=design), a)
    assert result is not None and result.incidence is not None
    assert result.incidence.estimate == pytest.approx(0.4)
    assert result.incidence.effective_sample_size == pytest.approx(1.0 / 0.3)
    assert result.incidence.events == 2
    close = close_out_effect(a, "dealer_a")
    assert close.trapped_collateral is not None
    assert close.trapped_collateral.estimate == pytest.approx(
        (0.1 * 4.6 + 0.2 * 5.6 + 0.3 * 3.6 + 0.4 * 3.6) / 1.0
    )
    assert close.payable is None
    assert close.in_horizon_share is not None
    assert close.in_horizon_share.estimate == pytest.approx(0.3)
    assert close.failure_in_horizon is not None
    assert close.failure_in_horizon.estimate == pytest.approx(0.1 / 0.3)
    assert close.failure_outside_horizon is not None
    assert close.failure_outside_horizon.estimate == pytest.approx(0.3 / 0.7)
    assert conditional_estimate(stochastic(), a) is None


def test_weighted_close_out_counts_paths_without_the_quantity_apart_from_computational() -> None:
    a = build(7)
    a["default_weight"] = [0.1, 0.2, 0.3, 0.1, 0.2, 0.1, 0.2]
    a["default_day_a"] = [3, 3, 25, 25, 3, 3, 0]
    a["closeout_posted_a"] = [1.0, 2.0, 0.0, 0.0, 1.0, 1.0, NAN]
    a["closeout_ia_a"] = [3.6, 3.6, 3.6, 3.6, 3.6, 3.6, NAN]
    a["closeout_payable_a"] = [0.5, 0.7, NAN, NAN, 0.9, 0.4, NAN]
    a["closeout_in_horizon_a"] = [1, 1, 0, 0, 1, 1, -1]
    computational(a, 5)
    # Path 6 fails before the dealer's default day, so no default is determined on it.
    fail(a, 6, 2, 1.0)
    close = close_out_effect(a, "dealer_a")
    # Three financial paths fixed the amount, three financial paths did not (two defaulted
    # too late, one never reached its default), one path has a computational status: the
    # last two counts are different things and are kept apart.
    assert close.payable is not None
    assert close.payable.n_paths == 3
    assert close.payable.not_defined == 3
    assert close.payable.computational == 1
    assert close.payable.estimate == pytest.approx((0.1 * 0.5 + 0.2 * 0.7 + 0.2 * 0.9) / 0.5)
    assert close.payable.bound_low is None and close.payable.bound_high is None
    assert close.trapped_collateral is not None
    assert close.trapped_collateral.n_paths == 5
    assert close.trapped_collateral.not_defined == 1
    assert close.trapped_collateral.computational == 1
    assert close.in_horizon_share is not None
    assert close.in_horizon_share.n_paths == 5
    assert close.in_horizon_share.not_defined == 1
    assert close.in_horizon_share.bound_low is None
    assert close.failure_in_horizon is not None
    assert close.failure_in_horizon.n_paths == 3
    assert close.failure_in_horizon.not_defined == 3
    assert close.failure_in_horizon.computational == 1


def test_weighted_incidence_keeps_its_bounds_when_only_computational_paths_are_left_out() -> None:
    a = build(5)
    a["default_weight"] = [0.2, 0.2, 0.2, 0.2, 0.2]
    fail(a, 0, 5, 1.0)
    computational(a, 4)
    design = DefaultDesign(DefaultMode.FORCED, "dealer_a", "medium", 0.0)
    result = conditional_estimate(stochastic(default=design), a)
    assert result is not None and result.incidence is not None
    assert result.incidence.computational == 1 and result.incidence.not_defined == 0
    assert result.incidence.estimate == pytest.approx(0.25)
    assert result.incidence.bound_low == pytest.approx(0.2)
    assert result.incidence.bound_high == pytest.approx(0.4)


# Flat-path labels ----------------------------------------------------------------------------


def flat_cell(policy: str = "waterfall") -> Cell:
    return Cell(
        REFERENCE_CONFIGURATION, FundingRegimeRef("severe"), 5.0, policy, shock=MarketShock.flat()
    )


def flat_row(day: int | None) -> SummaryArray:
    a = build(1)
    a["path_id"] = -1
    a["beyond_range"] = -1
    if day is not None:
        fail(a, 0, day, 8.3, kind=3)
    return a


def test_flat_path_labels() -> None:
    cell = flat_cell()
    assert flat_path_label(cell, flat_row(None)).label is FlatPathOutcome.NO_FAILURE
    assert flat_path_label(cell, flat_row(10)).label is FlatPathOutcome.FLAT_PATH_FAILURE
    early = flat_path_label(cell, flat_row(1))
    assert early.label is FlatPathOutcome.DETERMINISTIC_BOUNDARY and early.before_market_inflow
    every = build(3)
    for i in range(3):
        fail(every, i, 10, 8.0, kind=3)
    sto = Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef("severe"),
        5.0,
        "waterfall",
        covariance="full",
        law="student_t",
    )
    label = flat_path_label(cell, flat_row(10), sto, every)
    assert label.label is FlatPathOutcome.DETERMINISTIC_BOUNDARY and label.every_path_fails
    some = build(3)
    fail(some, 0, 10, 8.0, kind=3)
    label = flat_path_label(cell, flat_row(10), sto, some)
    assert label.label is FlatPathOutcome.FLAT_PATH_FAILURE
    assert label.stochastic is not None and label.stochastic.contractual is not None
    assert label.stochastic.contractual.events == 1
    with pytest.raises(EstimateError):
        flat_path_label(cell, flat_row(10), sto.but(policy="buffer"), some)


# Aggregate -----------------------------------------------------------------------------------


def test_cell_aggregate_round_trips_through_an_envelope() -> None:
    a = build(50)
    fail(a, 3, 8, 0.2)
    fail(a, 7, 9, 1e-11)
    a["beyond_range"][3] = 1
    cell = stochastic()
    aggregate = cell_aggregate(cell, a, opening_nav=100.0)
    text = Envelope("cell_aggregate", 1, "", {"aggregate": aggregate}).text()
    restored = Envelope.from_text(text).payload["aggregate"]
    assert isinstance(restored, dict)
    assert restored["status"] == REPORTED
    incidence = restored["failure_incidence"]
    assert incidence["contractual"]["events"] == 2
    assert incidence["numerical"]["events"] == 1
    assert restored["context"]["key"] == cell.key
    flat = cell_aggregate(flat_cell(), flat_row(10), opening_nav=100.0)
    assert flat["scenario"]["failed"] is True  # type: ignore[index]
    with pytest.raises(EstimateError):
        cell_aggregate(cell, a[::-1].copy(), opening_nav=100.0)


def test_exposure_profile_record() -> None:
    generator = np.random.default_rng(7)
    series = np.abs(generator.normal(size=(400, 4)))
    series[:, 0] = 0.0
    weights = np.array([0.0, 1.0, 3.0, 1.0])
    key = ExposureKey("dealer_a", ExposureMeasure.CURRENT, None, 0.0)
    profile = exposure_profile(series, weights, key, levels=(0.95,))
    record = exposure_profile_record(profile)
    expected = series.mean(axis=0)
    assert record["epe"] == pytest.approx(float((expected[1:] * weights[1:]).sum() / 5.0))
    levels = record["potential_future_exposure"]
    assert isinstance(levels, list) and len(levels) == 1
    pfe = levels[0]
    assert pfe["level"] == 0.95
    assert pfe["value"][1] == float(np.sort(series[:, 1])[379])


# Precision -----------------------------------------------------------------------------------


def test_every_proportion_states_its_precision() -> None:
    none = proportion(0, 2000, zero_wording="no failure observed")
    assert none.precision.one_sided and none.precision.half_width == none.upper
    assert none.precision.statement.startswith("no failure observed: one-sided 95% upper bound")
    assert none.precision.target is None and none.precision.target_met is None
    assert zero_event_bound(2000) == none.upper
    some = proportion(3, 1000)
    assert some.precision.half_width == pytest.approx((some.upper - some.lower) / 2)
    assert some.precision.relative == pytest.approx(some.precision.half_width / 0.003)
    assert "no half-width target applies" in some.precision.statement
    assert paired_target(0.01) == 0.005 and paired_target(-0.2) == pytest.approx(0.02)
    unbounded = precision_of(1.0, -math.inf, 2.0)
    assert unbounded.half_width == math.inf and unbounded.relative is None


def test_incidence_carries_its_resolution_bound() -> None:
    a = empty_summary(2000)
    a["path_id"] = np.arange(2000)
    a["survival_days"] = 30
    a["unmet_amount"] = math.nan
    found = failure_incidence(a)
    assert found.resolution_bound == pytest.approx(1 - 0.05 ** (1 / 2000))
    assert found.resolution_bound == pytest.approx(0.0015, rel=0.01)
    assert found.contractual is not None and found.contractual.wording == "no failure observed"
