"""Exposure statistics against a brute-force recomputation on the same paths, and the
order-statistic and proportion intervals."""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))

import numpy as np
import pytest
from counterparty_testing import DEALER_A, configuration, parameters, sample
from scipy import stats

from marginbound.counterparty.exposure import (
    AGGREGATE,
    CLOSE_OUT_MEASURES,
    CURRENT_MEASURES,
    ExposureConfiguration,
    ExposureKey,
    ExposureMeasure,
    ExposureResult,
    exposure_profile,
    exposure_profiles,
    order_statistic_ranks,
    proportion_profile,
    quantile_rank,
)
from marginbound.counterparty.types import (
    CLOSE_OUT_PERIODS,
    EXPOSURE_TOLERANCE,
    PFE_LEVELS,
    CounterpartyError,
    CounterpartyTimeline,
)

M = ExposureMeasure


def _result(regime: str = "equity_stressed", n_paths: int = 64) -> ExposureResult:
    setting = ExposureConfiguration.build(configuration("reference"), parameters("reference"))
    return exposure_profiles(
        setting, sample("reference", regime, None, n_paths), moves=(0.0, -0.05, -0.10)
    )


def _brute_series(result: ExposureResult, key: ExposureKey) -> list[list[float]]:
    """Per-path exposure recomputed element by element from the netting-set arrays."""
    dealers = result.dealers if key.netting_set == AGGREGATE else (key.netting_set,)
    rows: list[list[float]] = []
    for row in range(result.n_paths):
        values = [0.0] * 31
        for dealer in dealers:
            item = result.netting_sets[dealer]
            timing = result.timing(dealer, key.margin_period or 10)
            for day in range(31):
                if key.measure is M.CURRENT:
                    amount = max(float(item.value[row, day] - item.collateral[row, day]), 0.0)
                elif key.measure is M.CURRENT_UNCOLLATERALISED:
                    amount = max(float(item.value[row, day]), 0.0)
                elif day == 0:
                    amount = 0.0
                else:
                    dates = timing.dates(day)
                    tx = dates.valuation_day
                    value = float(item.value[row, tx])
                    if tx >= day:
                        value += key.jump * float(item.equity_exposure[row, tx])
                    total = max(
                        value
                        + float(item.unpaid_at_open[row, day])
                        - float(item.collateral[row, day - 1]),
                        0.0,
                    )
                    posted = min(float(item.posted[row, day - 1]), total)
                    amount = {
                        M.CLOSE_OUT: total,
                        M.CLOSE_OUT_POSTED_COLLATERAL: posted,
                        M.CLOSE_OUT_REPLACEMENT_COST: total - posted,
                        M.CLOSE_OUT_UNCOLLATERALISED: max(value, 0.0),
                    }[key.measure]
                values[day] += amount
        rows.append(values)
    return rows


def test_every_profile_equals_a_brute_force_recomputation() -> None:
    """EE, PFE at 95% and 99% with the interval bounds, the count and share of positive
    exposure, EPE and effective EPE of every measure, netting set, close-out period and move,
    within 1e-12 of an element-by-element recomputation on the same paths."""
    result = _result()
    timeline = CounterpartyTimeline(result.dates)
    weights = timeline.epe_weights()
    assert len(result.profiles) == 3 * (2 + 4 * len(CLOSE_OUT_PERIODS) * 3)
    for key, profile in result.profiles.items():
        rows = _brute_series(result, key)
        n = len(rows)
        for day in range(31):
            column = sorted(row[day] for row in rows)
            mean = math.fsum(column) / n
            assert abs(profile.expected[day] - mean) <= EXPOSURE_TOLERANCE, (key, day)
            for quantile in profile.quantiles:
                rank = math.ceil(Fraction(str(quantile.level)) * n)
                assert profile.quantile(quantile.level).value[day] == column[rank - 1]
                if quantile.lower_rank is not None:
                    assert quantile.lower[day] == column[quantile.lower_rank - 1]
                if quantile.upper_rank is not None:
                    assert quantile.upper[day] == column[quantile.upper_rank - 1]
            assert profile.positive.count[day] == sum(1 for x in column if x > 0.0)
        expected = [math.fsum(row[day] for row in rows) / n for day in range(31)]
        epe = math.fsum(e * w for e, w in zip(expected[1:], weights[1:], strict=True)) / 46.0
        assert abs(profile.epe - epe) <= EXPOSURE_TOLERANCE
        running = [max(expected[1 : day + 1]) for day in range(1, 31)]
        effective = math.fsum(e * w for e, w in zip(running, weights[1:], strict=True)) / 46.0
        assert abs(profile.effective_epe - effective) <= EXPOSURE_TOLERANCE
        assert profile.effective_epe >= profile.epe - EXPOSURE_TOLERANCE


def test_split_and_aggregation_are_additive() -> None:
    result = _result("rate_stressed")
    for period in CLOSE_OUT_PERIODS:
        for move in result.moves:
            for netting_set in (*result.dealers, AGGREGATE):
                total = result.series(M.CLOSE_OUT, netting_set, period, move)
                posted = result.series(M.CLOSE_OUT_POSTED_COLLATERAL, netting_set, period, move)
                replacement = result.series(M.CLOSE_OUT_REPLACEMENT_COST, netting_set, period, move)
                assert np.max(np.abs(posted + replacement - total)) <= EXPOSURE_TOLERANCE
                ee = result.profile(M.CLOSE_OUT, netting_set, period, move).expected
                parts = (
                    result.profile(
                        M.CLOSE_OUT_POSTED_COLLATERAL, netting_set, period, move
                    ).expected
                    + result.profile(
                        M.CLOSE_OUT_REPLACEMENT_COST, netting_set, period, move
                    ).expected
                )
                assert np.max(np.abs(parts - ee)) <= EXPOSURE_TOLERANCE
    for measure in (*CURRENT_MEASURES, *CLOSE_OUT_MEASURES):
        chosen: int | None = 10 if measure.is_close_out else None
        aggregate = result.profile(measure, AGGREGATE, chosen)
        each = [result.profile(measure, d, chosen) for d in result.dealers]
        assert np.max(np.abs(aggregate.expected - sum(p.expected for p in each))) <= 1e-12
        summed = result.series(measure, AGGREGATE, chosen)
        order = np.sort(summed, axis=0)
        rank = quantile_rank(0.99, result.n_paths)
        assert np.array_equal(aggregate.quantile(0.99).value, order[rank - 1])


def test_aggregate_quantiles_come_from_the_summed_paths() -> None:
    """The aggregate PFE is the order statistic of the path-by-path sum, which is not the
    sum of the netting sets' PFEs."""
    result = _result()
    profile = result.profile(M.CURRENT_UNCOLLATERALISED, AGGREGATE)
    summed = np.sort(result.series(M.CURRENT_UNCOLLATERALISED, AGGREGATE), axis=0)
    for level in PFE_LEVELS:
        rank = quantile_rank(level, result.n_paths)
        assert np.array_equal(profile.quantile(level).value, summed[rank - 1])
    parts = sum(
        result.profile(M.CURRENT_UNCOLLATERALISED, d).quantile(0.95).value for d in result.dealers
    )
    assert np.max(np.abs(profile.quantile(0.95).value - parts)) > 1e-3


def test_order_statistic_interval_ranks() -> None:
    """``l`` is the largest rank with ``P(B <= l - 1) <= 2.5%`` and ``u`` the smallest with
    ``P(B <= u - 1) >= 97.5%``, ``B ~ Binomial(N, q)``; the coverage is at least 95%."""
    for n in (20, 64, 100, 1000, 20_000):
        for level in PFE_LEVELS:
            lower, upper, coverage = order_statistic_ranks(level, n)
            law = stats.binom(n, level)
            if lower is not None:
                assert law.cdf(lower - 1) <= 0.025 < law.cdf(lower)
            else:
                assert law.cdf(0) > 0.025
            if upper is not None:
                assert law.cdf(upper - 1) >= 0.975 > law.cdf(upper - 2)
            else:
                assert law.cdf(n - 1) < 0.975
            assert coverage >= 0.95 or upper is None or lower is None
    lower, upper, coverage = order_statistic_ranks(0.95, 1000)
    assert (lower, upper) == (936, 964)
    assert coverage == pytest.approx(
        stats.binom(1000, 0.95).cdf(963) - stats.binom(1000, 0.95).cdf(935)
    )
    assert order_statistic_ranks(0.99, 64)[1] is None


def test_quantile_rank_reads_the_level_as_written() -> None:
    assert quantile_rank(0.95, 100) == 95
    assert quantile_rank(0.99, 100) == 99
    assert quantile_rank(0.95, 64) == 61
    assert quantile_rank(0.99, 1000) == 990
    assert quantile_rank(0.5, 1) == 1
    with pytest.raises(CounterpartyError):
        quantile_rank(1.0, 10)
    with pytest.raises(CounterpartyError):
        quantile_rank(0.5, 0)


def test_proportion_intervals() -> None:
    counts = np.array([0, 1, 7, 32, 64], dtype=np.int64)
    profile = proportion_profile(counts, 64)
    for i, k in enumerate(counts):
        exact = stats.binomtest(int(k), 64).proportion_ci(0.95, method="exact")
        wilson = stats.binomtest(int(k), 64).proportion_ci(0.95, method="wilson")
        assert profile.clopper_pearson_lower[i] == pytest.approx(exact.low, abs=1e-12)
        assert profile.clopper_pearson_upper[i] == pytest.approx(exact.high, abs=1e-12)
        assert profile.wilson_lower[i] == pytest.approx(wilson.low, abs=1e-12)
        assert profile.wilson_upper[i] == pytest.approx(wilson.high, abs=1e-12)
    assert profile.upper_bound[0] == pytest.approx(1.0 - 0.05 ** (1.0 / 64.0), abs=1e-12)
    assert profile.upper_bound[-1] == 1.0
    assert profile.zero_mass == pytest.approx(1.0 - counts / 64.0)
    with pytest.raises(CounterpartyError):
        proportion_profile(np.array([65], dtype=np.int64), 64)


def test_profile_of_a_constructed_series() -> None:
    """Twenty paths, path ``k`` with exposure ``k t`` on day ``t``: ``EE(t) = 9.5 t``,
    ``PFE_95(t) = 18 t`` (rank 19), ``PFE_99(t) = 19 t`` (rank 20) and, with unit weights,
    ``EPE = 9.5 x 15.5``."""
    n = 20
    series = np.zeros((n, 31))
    for row in range(n):
        series[row, 1:] = float(row) * np.arange(1, 31)
    weights = np.zeros(31)
    weights[1:] = 1.0
    key = ExposureKey(DEALER_A, M.CURRENT, None, 0.0)
    profile = exposure_profile(series, weights, key)
    days = np.arange(31, dtype=np.float64)
    assert profile.expected == pytest.approx(9.5 * days, abs=1e-12)
    assert profile.quantile(0.95).rank == 19
    assert profile.quantile(0.95).value == pytest.approx(18.0 * days, abs=1e-12)
    assert profile.quantile(0.99).value == pytest.approx(19.0 * days, abs=1e-12)
    assert profile.positive.count[1:].tolist() == [19] * 30
    assert profile.epe == pytest.approx(9.5 * 15.5, abs=1e-12)
    assert profile.effective_epe == pytest.approx(profile.epe, abs=1e-12)
    sd = np.std(np.arange(n, dtype=np.float64), ddof=1)
    assert profile.expected_standard_error[1] == pytest.approx(sd / math.sqrt(n), abs=1e-12)
    falling = series[:, ::-1].copy()
    falling[:, 0] = 0.0
    other = exposure_profile(falling, weights, key)
    assert other.effective_epe > other.epe
    assert np.all(np.diff(other.effective_expected[1:]) >= 0.0)


def test_precision_target_of_a_quantile() -> None:
    key = ExposureKey(DEALER_A, M.CURRENT, None, 0.0)
    weights = np.ones(2)
    weights[0] = 0.0
    tight = exposure_profile(np.column_stack([np.zeros(2000), np.full(2000, 3.0)]), weights, key)
    assert bool(tight.quantile(0.95).precision_met()[1])
    assert bool(tight.quantile(0.95).precision_met()[0])
    spread = np.column_stack([np.zeros(2000), np.linspace(0.0, 10.0, 2000)])
    wide = exposure_profile(spread, weights, key)
    width = wide.quantile(0.95).relative_width()[1]
    assert width == pytest.approx(
        (wide.quantile(0.95).upper[1] - wide.quantile(0.95).lower[1]) / wide.quantile(0.95).value[1]
    )
    assert bool(wide.quantile(0.95).precision_met()[1]) == (width <= 0.10)


def test_profile_rejects_invalid_series() -> None:
    key = ExposureKey(DEALER_A, M.CURRENT, None, 0.0)
    weights = np.ones(31)
    with pytest.raises(CounterpartyError):
        exposure_profile(np.zeros((0, 31)), weights, key)
    with pytest.raises(CounterpartyError):
        exposure_profile(-np.ones((3, 31)), weights, key)
    with pytest.raises(CounterpartyError):
        exposure_profile(np.full((3, 31), np.nan), weights, key)
    with pytest.raises(CounterpartyError):
        exposure_profile(np.zeros((3, 30)), weights, key)


def test_profiles_are_deterministic() -> None:
    first = _result()
    second = _result()
    for key, profile in first.profiles.items():
        other = second.profiles[key]
        assert np.array_equal(profile.expected, other.expected)
        assert profile.epe == other.epe
