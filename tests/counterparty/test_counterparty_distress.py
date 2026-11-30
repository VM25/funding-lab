"""Market-distress index: the cumulative sell-off, its distribution by day (closed form
under Gaussian innovations, tabulated under the Student-t), the index and its clipping.

Statistical tolerances. A Kolmogorov-Smirnov statistic of ``n`` values is compared with
``c(alpha) / sqrt(n)``, ``c(alpha) = sqrt(-ln(alpha / 2) / 2)``, at ``alpha = 1%``
Bonferroni-corrected over the days tested.
"""

from __future__ import annotations

import dataclasses
import math
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from counterparty_testing import configuration, model, parameters, sample
from scipy import integrate, special, stats

from marginbound.calibration.parameters import DistributionName
from marginbound.counterparty.distress import (
    DistressTable,
    SellOffDistribution,
    distress_index,
    distress_values,
    read_distress_table,
    sell_off,
    table_ranks,
    tabulate_distress,
    write_distress_table,
)
from marginbound.counterparty.types import (
    DISTRESS_HORIZON_DAYS,
    DISTRESS_INDEX_CLIP,
    CounterpartyError,
)
from marginbound.market.paths import (
    MarketModel,
    configured_market_model,
    simulate,
    simulate_equity,
)
from marginbound.market.streams import DISTRESS_TABLE, PRODUCTION, VERIFICATION, PathBlock

FloatArray = npt.NDArray[np.float64]

H = DISTRESS_HORIZON_DAYS
TABLE_PATHS = 4_000
LEVEL = 0.01


def ks_critical(n: int, tests: int = 1, level: float = LEVEL) -> float:
    """Kolmogorov critical value at ``level / tests``."""
    return math.sqrt(-math.log(level / tests / 2.0) / 2.0) / math.sqrt(n)


@cache
def table(
    regime: str = "full", n_paths: int = TABLE_PATHS, diagnostics: bool = False
) -> DistressTable:
    """A small Student-t table of a regime, cached."""
    return tabulate_distress(
        model("reference", regime, "student_t"), n_paths, diagnostics=diagnostics
    )


# Gaussian closed form -------------------------------------------------------------------------


def test_gaussian_index_is_the_standardised_sell_off() -> None:
    m = model("reference", "full", "gaussian")
    paths = sample("reference", "full", "gaussian")
    index = distress_index(paths, m)
    g = -paths.equity_innovation_sum
    sigma = math.sqrt(float(m.covariance[8, 8]))
    assert float(m.factor[0, 0]) == pytest.approx(sigma, rel=1e-15)
    assert np.all(index.values[:, 0] == 0.0)
    for day in range(1, paths.n_days + 1):
        definition = math.sqrt(day / H) * special.ndtri(
            special.ndtr(g[:, day] / (sigma * math.sqrt(day)))
        )
        np.testing.assert_allclose(index.values[:, day], definition, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            index.values[:, day], g[:, day] / (sigma * math.sqrt(H)), rtol=1e-15, atol=0
        )
    assert index.law == "gaussian" and index.regime == "full"
    assert index.table_ks_distance is None and index.clipped_share is None
    np.testing.assert_array_equal(index.path_ids, paths.path_ids)


def test_gaussian_index_is_normal_with_variance_t_over_h() -> None:
    m = model("reference", "equity_stressed", "gaussian")
    n = 20_000
    paths = simulate_equity(m, PathBlock(PRODUCTION, 0, n))
    index = distress_index(paths, m)
    days = (1, 10, 29, 40)
    for day in days:
        standardised = index.values[:, day] / math.sqrt(day / H)
        statistic = stats.kstest(standardised, "norm").statistic
        assert statistic <= ks_critical(n, len(days))
        # Sample variance of n normals: standard error sqrt(2 / n) of the variance.
        assert abs(float(np.var(standardised)) - 1.0) <= 4.0 * math.sqrt(2.0 / n)


@pytest.mark.parametrize("law", ["gaussian", "student_t"])
def test_index_excludes_carry_premium_and_index_level(law: DistributionName) -> None:
    base = model("reference", "full", law)
    premium = configured_market_model(
        configuration("reference"),
        parameters("reference"),
        "full",
        law,
        equity_premium=0.05,
    )
    block = PathBlock(PRODUCTION, 0, 200)
    first = simulate(base, block)
    second = simulate(premium, block)
    assert not np.array_equal(first.equity_index, second.equity_index)
    t = table() if law == "student_t" else None
    np.testing.assert_array_equal(
        distress_index(first, base, t).values, distress_index(second, premium, t).values
    )


@pytest.mark.parametrize("law", ["gaussian", "student_t"])
def test_market_and_equity_paths_give_the_same_index(law: DistributionName) -> None:
    m = model("reference", "rate_stressed", law)
    t = table("rate_stressed") if law == "student_t" else None
    block = PathBlock(PRODUCTION, 17, 150)
    full = distress_index(simulate(m, block), m, t)
    equity = distress_index(simulate_equity(m, block), m, t)
    np.testing.assert_array_equal(full.values, equity.values)
    np.testing.assert_array_equal(sell_off(simulate_equity(m, block))[:, 0], 0.0)


def test_index_of_a_path_does_not_depend_on_the_block() -> None:
    m = model("reference", "full", "student_t")
    t = table()
    whole = distress_index(simulate_equity(m, PathBlock(VERIFICATION, 0, 2_500)), m, t)
    parts = [
        distress_index(simulate_equity(m, chunk), m, t).values
        for chunk in PathBlock(VERIFICATION, 0, 2_500).chunks(700)
    ]
    np.testing.assert_array_equal(whole.values, np.vstack(parts))
    single = distress_index(simulate_equity(m, PathBlock(VERIFICATION, 1234, 1)), m, t)
    np.testing.assert_array_equal(single.values[0], whole.values[1234])


# Model distribution of the sell-off ---------------------------------------------------------


def untruncated(nu: float) -> SellOffDistribution:
    return SellOffDistribution("student_t", 1.0, nu, 0.0, 0.0)


def test_student_t_distribution_of_one_day_is_the_student_t() -> None:
    nu = model("reference", "full", "student_t").nu
    y = np.linspace(-80.0, 80.0, 4001) + 0.0017
    np.testing.assert_allclose(untruncated(nu).cdf(1, y), stats.t.cdf(y, nu), rtol=0, atol=1e-11)


def test_student_t_distribution_of_two_days_is_the_convolution() -> None:
    nu = model("reference", "full", "student_t").nu
    points = np.array([-25.0, -6.0, -2.2, -0.4, 0.0, 0.35, 1.3, 4.1, 9.0, 40.0])

    def convolution(x: float) -> float:
        value, _ = integrate.quad(
            lambda s: stats.t.pdf(s, nu) * stats.t.cdf(x - s, nu),
            -np.inf,
            np.inf,
            epsabs=1e-14,
            limit=400,
        )
        return float(value)

    expected = np.array([convolution(x) for x in points])
    np.testing.assert_allclose(untruncated(nu).cdf(2, points), expected, rtol=0, atol=1e-10)


def test_truncation_moves_the_distribution_by_less_than_its_quantile() -> None:
    m = model("reference", "full", "student_t")
    truncated = SellOffDistribution.from_model(m)
    plain = SellOffDistribution("student_t", truncated.scale, m.nu, 0.0, 0.0)
    g = np.linspace(-0.3, 0.3, 801)
    for day in (1, 5, 30):
        difference = np.abs(truncated.cdf(day, g) - plain.cdf(day, g))
        assert float(np.max(difference)) <= day * m.truncation_quantile


def test_sell_off_distribution_is_symmetric_monotone_and_gaussian_in_closed_form() -> None:
    m = model("reference", "calm", "student_t")
    exact = SellOffDistribution.from_model(m)
    g = np.linspace(-0.25, 0.25, 501)
    for day in (1, 7, 40):
        values = exact.cdf(day, g)
        np.testing.assert_allclose(values + exact.cdf(day, -g), 1.0, rtol=0, atol=1e-14)
        assert np.all(np.diff(values) >= 0.0)
    gaussian = SellOffDistribution.from_model(model("reference", "calm", "gaussian"))
    sigma = gaussian.scale
    np.testing.assert_allclose(
        gaussian.cdf(9, g), stats.norm.cdf(g / (sigma * 3.0)), rtol=0, atol=1e-15
    )
    with pytest.raises(CounterpartyError):
        exact.cdf(0, g)
    with pytest.raises(CounterpartyError):
        SellOffDistribution("student_t", -1.0, 4.0, 0.0, 0.0)
    with pytest.raises(CounterpartyError):
        SellOffDistribution("laplace", 1.0, 4.0, 0.0, 0.0)  # type: ignore[arg-type]


# Tabulated distribution ---------------------------------------------------------------------


def test_table_ranks_follow_the_spacing_rule() -> None:
    n = 10_000_000
    ranks = table_ranks(n)
    assert ranks[0] == 1 and ranks[-1] == n
    assert np.all(np.diff(ranks) >= 1)
    np.testing.assert_array_equal(ranks, (n + 1 - ranks)[::-1])
    gaps = np.diff(ranks)
    lower = ranks[:-1][ranks[:-1] < n // 2]
    for rank, gap in zip(lower[:2000], gaps[: min(2000, lower.size)], strict=False):
        assert gap == min(max(int(0.01 * rank), 1), 2000)
    assert int(np.max(gaps)) <= 2000
    np.testing.assert_array_equal(ranks[:100], np.arange(1, 101))
    with pytest.raises(CounterpartyError):
        table_ranks(1)


def test_table_holds_order_statistics_with_plotting_positions() -> None:
    m = model("reference", "full", "student_t")
    t = table()
    assert t.n_paths == TABLE_PATHS and t.n_days == m.n_days and t.regime == "full"
    assert t.matches(m) and not t.matches(model("reference", "calm", "student_t"))
    block = PathBlock(DISTRESS_TABLE, 0, TABLE_PATHS)
    g = sell_off(simulate_equity(m, block))
    for day in (1, 13, 40):
        ordered = np.sort(g[:, day])
        np.testing.assert_array_equal(t.values[day], ordered[t.ranks - 1])
        lower, upper, outside = t.cdf(day, t.values[day])
        np.testing.assert_allclose(lower, (t.ranks - 0.5) / TABLE_PATHS, rtol=0, atol=1e-15)
        np.testing.assert_allclose(lower + upper, 1.0, rtol=0, atol=1e-15)
        assert not np.any(outside)
        # Linear interpolation between neighbouring order statistics.
        middle = 0.5 * (t.values[day][10] + t.values[day][11])
        expected = 0.5 * ((t.ranks[10] - 0.5) + (t.ranks[11] - 0.5)) / TABLE_PATHS
        assert float(t.cdf(day, np.array([middle]))[0][0]) == pytest.approx(expected, abs=1e-15)
        beyond = np.array([ordered[0] - 1.0, ordered[-1] + 1.0])
        lower, upper, outside = t.cdf(day, beyond)
        np.testing.assert_allclose(lower, [0.5 / TABLE_PATHS, 1.0 - 0.5 / TABLE_PATHS])
        np.testing.assert_allclose(upper, [1.0 - 0.5 / TABLE_PATHS, 0.5 / TABLE_PATHS])
        assert np.all(outside)
    np.testing.assert_array_equal(t.values[0], 0.0)


def test_table_does_not_depend_on_chunks_or_passes() -> None:
    m = model("reference", "full", "student_t")
    reference = table()
    other = tabulate_distress(m, TABLE_PATHS, chunk_paths=777, days_per_pass=3, diagnostics=False)
    np.testing.assert_array_equal(other.values, reference.values)
    np.testing.assert_array_equal(other.ranks, reference.ranks)


def test_table_kolmogorov_distances_are_within_their_sampling_law() -> None:
    n = 20_000
    t = table("equity_stressed", n, diagnostics=True)
    assert len(t.days) == t.n_days
    critical = ks_critical(n, t.n_days)
    for day in t.days:
        assert day.sample_ks_distance <= critical
        assert day.table_ks_distance <= critical
        # Between stored ranks r_i < r_{i+1} both interpolants are monotone with the same
        # end values, so they differ by at most (r_{i+1} - r_i) / N.
        assert day.interpolation_error <= float(np.max(np.diff(t.ranks))) / n + 1e-15
        assert day.smallest == t.values[day.day][0] and day.largest == t.values[day.day][-1]
    assert t.ks_distance == max(day.table_ks_distance for day in t.days)


def test_student_t_index_is_normal_with_variance_t_over_h() -> None:
    n_table = 20_000
    t = table("equity_stressed", n_table, diagnostics=True)
    m = model("reference", "equity_stressed", "student_t")
    n = 5_000
    index = distress_index(simulate_equity(m, PathBlock(PRODUCTION, 0, n)), m, t)
    assert index.law == "student_t" and index.table_ks_distance == t.ks_distance
    assert index.clipped_share is not None and 0.0 <= index.clipped_share < 0.01
    days = (1, 5, 20, 40)
    assert t.ks_distance is not None
    for day in days:
        standardised = index.values[:, day] / math.sqrt(day / H)
        statistic = stats.kstest(standardised, "norm").statistic
        # Sampling error of the test sample plus the table's own distance from F_t.
        assert statistic <= ks_critical(n, len(days)) + t.ks_distance


def test_index_clipping_to_the_table_range_and_to_the_bound() -> None:
    m = model("reference", "full", "student_t")
    t = table()
    g = np.zeros((3, 41))
    g[0, 1:] = -1.0
    g[1, 1:] = 1.0
    g[2, 1:] = t.values[1:, 5]
    z, counts = distress_values(g, m, t)
    days = np.arange(1, 41)
    root = np.sqrt(days / H)
    np.testing.assert_allclose(z[0, 1:], root * special.ndtri(0.5 / TABLE_PATHS), rtol=1e-15)
    np.testing.assert_allclose(z[1, 1:], -root * special.ndtri(0.5 / TABLE_PATHS), rtol=1e-15)
    np.testing.assert_allclose(
        z[2, 1:], root * special.ndtri((t.ranks[5] - 0.5) / TABLE_PATHS), rtol=1e-12
    )
    assert counts.values == 120 and counts.outside_table == 80 and counts.index_bound == 0
    assert counts.clipped == 80 and counts.share == pytest.approx(80 / 120)
    bound = 3.2
    z, counts = distress_values(g, m, t, clip=bound)
    np.testing.assert_allclose(z[0, 1:], -bound * root, rtol=0, atol=0)
    np.testing.assert_allclose(z[1, 1:], bound * root, rtol=0, atol=0)
    assert counts.index_bound == 80 and counts.clipped == 80
    assert DISTRESS_INDEX_CLIP == 5.612


# Storage and errors -------------------------------------------------------------------------


def test_table_round_trips_through_its_files(tmp_path: Path) -> None:
    t = table("equity_stressed", 20_000, diagnostics=True)
    paths = write_distress_table(tmp_path, t)
    assert [p.name for p in paths] == [
        "student_t-equity_stressed.json",
        "student_t-equity_stressed.ranks.npy",
        "student_t-equity_stressed.values.npy",
    ]
    loaded = read_distress_table(tmp_path, "equity_stressed")
    np.testing.assert_array_equal(loaded.values, t.values)
    np.testing.assert_array_equal(loaded.ranks, t.ranks)
    assert loaded.days == t.days and loaded.scale == t.scale and loaded.nu == t.nu
    assert loaded.root_seed == t.root_seed and loaded.first_path_id == t.first_path_id
    assert loaded.matches(model("reference", "equity_stressed", "student_t"))
    with pytest.raises(CounterpartyError):
        read_distress_table(tmp_path, "full")
    (tmp_path / "student_t-equity_stressed.json").write_text('{"schema_version": 99}')
    with pytest.raises(CounterpartyError):
        read_distress_table(tmp_path, "equity_stressed")


def _shorter_table(m: MarketModel) -> DistressTable:
    t = table()
    return DistressTable(
        law="student_t",
        regime=t.regime,
        n_paths=t.n_paths,
        scale=t.scale,
        nu=t.nu,
        root_seed=t.root_seed,
        first_path_id=t.first_path_id,
        ranks=t.ranks,
        values=t.values[:11],
    )


def test_index_errors() -> None:
    gaussian = model("reference", "full", "gaussian")
    student = model("reference", "full", "student_t")
    paths = sample("reference", "full", "student_t")
    with pytest.raises(CounterpartyError):
        distress_index(paths, gaussian, table())
    with pytest.raises(CounterpartyError):
        distress_index(paths, student)
    with pytest.raises(CounterpartyError):
        distress_index(paths, model("reference", "calm", "student_t"), table())
    with pytest.raises(CounterpartyError):
        distress_index(paths, student, _shorter_table(student))
    bad = np.zeros((2, 41))
    bad[0, 3] = np.nan
    with pytest.raises(CounterpartyError):
        distress_values(bad, gaussian)
    with pytest.raises(CounterpartyError):
        distress_values(np.zeros(5), gaussian)
    with pytest.raises(CounterpartyError):
        tabulate_distress(gaussian, 100)
    with pytest.raises(CounterpartyError):
        table().cdf(41, np.zeros(1))


def test_table_validation() -> None:
    t = table()
    base = DistressTable(
        law="student_t",
        regime=t.regime,
        n_paths=t.n_paths,
        scale=t.scale,
        nu=t.nu,
        root_seed=t.root_seed,
        first_path_id=t.first_path_id,
        ranks=t.ranks,
        values=t.values,
    )
    unsorted = np.array(t.values)
    unsorted[3, [0, 1]] = unsorted[3, [1, 0]]
    shifted = np.array(t.ranks)
    shifted[0] = 2
    nonzero = np.array(t.values)
    nonzero[0, 0] = 1.0
    changes: tuple[dict[str, Any], ...] = (
        {"law": "gaussian"},
        {"values": unsorted},
        {"ranks": shifted},
        {"values": nonzero},
        {"n_paths": t.n_paths + 1},
        {"scale": 0.0},
        {"values": t.values[:, :-1]},
    )
    for change in changes:
        with pytest.raises(CounterpartyError):
            dataclasses.replace(base, **change)
