"""Keyed random streams: identification, disjoint path identifiers and invariance of every
path's numbers to path count, chunking, order and worker count."""

from __future__ import annotations

import itertools
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest
from scipy import special, stats

from marginbound.market.streams import (
    CALIBRATION_SET_COUNT,
    CALIBRATION_SETS,
    DISTRESS_TABLE,
    PATH_SET_CAPACITY,
    PILOT,
    PRODUCTION,
    PURPOSES,
    ROOT_SEED,
    STREAM_DAYS,
    VERIFICATION,
    PathBlock,
    PathSet,
    Purpose,
    Source,
    StreamError,
    calibration_set,
    default_thresholds,
    market_uniforms,
    purpose_of,
    stream_key,
    threshold_source,
    to_uniform,
)


def test_every_purpose_owns_a_disjoint_identifier_range() -> None:
    starts = sorted(purpose.first_path_id for purpose in PURPOSES)
    assert len(set(starts)) == len(PURPOSES) == 4 + CALIBRATION_SET_COUNT
    assert all(b - a >= PATH_SET_CAPACITY for a, b in itertools.pairwise(starts))
    for purpose in PURPOSES:
        for local in (0, 17, PATH_SET_CAPACITY - 1):
            assert purpose_of(purpose.path_id(local)) == (purpose, local)
    assert len(CALIBRATION_SETS) == 10
    assert len({purpose.label for purpose in PURPOSES}) == len(PURPOSES)


def test_block_identifiers_are_the_purpose_range() -> None:
    block = PathBlock(VERIFICATION, 5, 3)
    expected = VERIFICATION.first_path_id + np.arange(5, 8)
    assert np.array_equal(block.path_ids, expected)
    assert not set(PathBlock(PRODUCTION, 0, 100).path_ids) & set(
        PathBlock(calibration_set(0), 0, 100).path_ids
    )


def test_keys_differ_by_seed_source_and_purpose() -> None:
    keys = {
        stream_key(seed, source, purpose)
        for seed in (ROOT_SEED, ROOT_SEED + 1)
        for source in (Source.MARKET_EQUITY, Source.MARKET_RATES, threshold_source("dealer_a"))
        for purpose in PURPOSES
    }
    assert len(keys) == 2 * 3 * len(PURPOSES)
    assert stream_key(ROOT_SEED, Source.MARKET_EQUITY, PILOT) >> 64 == ROOT_SEED


@pytest.mark.parametrize("source", [Source.MARKET_EQUITY, Source.MARKET_RATES])
def test_a_path_is_the_same_for_any_count_start_or_chunking(source: Source) -> None:
    whole = market_uniforms(ROOT_SEED, source, PathBlock(PRODUCTION, 0, 50), 40)
    part = market_uniforms(ROOT_SEED, source, PathBlock(PRODUCTION, 20, 7), 40)
    assert np.array_equal(whole[20:27], part)
    chunks = [
        market_uniforms(ROOT_SEED, source, chunk, 40)
        for chunk in PathBlock(PRODUCTION, 0, 50).chunks(9)
    ]
    assert np.array_equal(np.concatenate(chunks), whole)


def test_a_path_does_not_depend_on_the_order_or_the_worker() -> None:
    block = PathBlock(PRODUCTION, 0, 48)
    whole = market_uniforms(ROOT_SEED, Source.MARKET_EQUITY, block, 40)
    chunks = list(block.chunks(5))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda c: (c.start, market_uniforms(ROOT_SEED, Source.MARKET_EQUITY, c, 40)),
                reversed(chunks),
            )
        )
    assembled = np.concatenate([values for _, values in sorted(results, key=lambda r: r[0])])
    assert np.array_equal(assembled, whole)


def test_fewer_days_are_a_prefix_of_the_reserved_days() -> None:
    block = PathBlock(PILOT, 3, 4)
    long = market_uniforms(ROOT_SEED, Source.MARKET_RATES, block, STREAM_DAYS)
    short = market_uniforms(ROOT_SEED, Source.MARKET_RATES, block, 10)
    assert short.shape == (4, 10, 8)
    assert np.array_equal(long[:, :10], short)


def test_purposes_and_seeds_give_different_numbers() -> None:
    first = market_uniforms(ROOT_SEED, Source.MARKET_EQUITY, PathBlock(PRODUCTION, 0, 10), 5)
    other_set = market_uniforms(ROOT_SEED, Source.MARKET_EQUITY, PathBlock(PILOT, 0, 10), 5)
    other_seed = market_uniforms(
        ROOT_SEED + 1, Source.MARKET_EQUITY, PathBlock(PRODUCTION, 0, 10), 5
    )
    assert not np.any(first == other_set)
    assert not np.any(first == other_seed)


def test_uniforms_lie_strictly_inside_the_unit_interval() -> None:
    top = np.iinfo(np.uint64).max
    words = np.array([0, top, top >> 1, (top >> 1) + 1, (2**53 - 1) << 11], dtype=np.uint64)
    extremes = to_uniform(words)
    assert extremes[0] == 2.0**-53
    assert extremes[1] == 1.0 - 2.0**-53
    assert extremes[1] < 1.0 and extremes[4] < 1.0
    # Each value is the exact centre of its 52-bit cell, and the grid is symmetric.
    for word, value in zip(words.tolist(), extremes.tolist(), strict=True):
        assert Fraction(value) == (Fraction(word >> 12) + Fraction(1, 2)) / 2**52
    assert extremes[2] + extremes[3] == 1.0 and extremes[0] + extremes[1] == 1.0
    assert np.all(np.isfinite(special.ndtri(extremes)))
    assert np.all(-np.log(extremes) > 0.0)
    values = market_uniforms(ROOT_SEED, Source.MARKET_RATES, PathBlock(PRODUCTION, 0, 500), 40)
    assert values.min() > 0.0 and values.max() < 1.0


def test_uniforms_are_uniform() -> None:
    values = market_uniforms(ROOT_SEED, Source.MARKET_EQUITY, PathBlock(PRODUCTION, 0, 2000), 40)
    assert stats.kstest(values.ravel(), "uniform").pvalue >= 0.01


def test_thresholds_are_unit_exponential_and_reproducible() -> None:
    block = PathBlock(PRODUCTION, 0, 50_000)
    first = default_thresholds(ROOT_SEED, "dealer_a", block)
    again = default_thresholds(ROOT_SEED, "dealer_a", PathBlock(PRODUCTION, 1000, 10))
    assert np.array_equal(first[1000:1010], again)
    assert first.min() > 0.0
    assert stats.kstest(first, "expon").pvalue >= 0.01
    other_dealer = default_thresholds(ROOT_SEED, "dealer_b", block)
    assert abs(stats.pearsonr(first, other_dealer).statistic) < 4.0 / np.sqrt(block.count)
    verification = default_thresholds(ROOT_SEED, "dealer_a", PathBlock(VERIFICATION, 0, 50_000))
    assert not np.any(first == verification)


def test_invalid_streams_are_refused() -> None:
    with pytest.raises(StreamError):
        Purpose(PathSet.PRODUCTION, 1)
    with pytest.raises(StreamError):
        calibration_set(CALIBRATION_SET_COUNT)
    with pytest.raises(StreamError):
        PathBlock(PRODUCTION, -1, 3)
    with pytest.raises(StreamError):
        PathBlock(PRODUCTION, 0, 0)
    with pytest.raises(StreamError):
        PathBlock(PRODUCTION, PATH_SET_CAPACITY - 1, 2)
    with pytest.raises(StreamError):
        stream_key(-1, Source.MARKET_EQUITY, PRODUCTION)
    with pytest.raises(StreamError):
        stream_key(1 << 64, Source.MARKET_EQUITY, PRODUCTION)
    with pytest.raises(StreamError):
        market_uniforms(
            ROOT_SEED, Source.MARKET_EQUITY, PathBlock(PRODUCTION, 0, 1), STREAM_DAYS + 1
        )
    with pytest.raises(StreamError):
        market_uniforms(ROOT_SEED, Source.THRESHOLD, PathBlock(PRODUCTION, 0, 1), 1)
    with pytest.raises(StreamError):
        threshold_source(" ")
    with pytest.raises(StreamError):
        purpose_of((4 + CALIBRATION_SET_COUNT) * PATH_SET_CAPACITY)
    with pytest.raises(StreamError):
        list(PathBlock(DISTRESS_TABLE, 0, 3).chunks(0))
