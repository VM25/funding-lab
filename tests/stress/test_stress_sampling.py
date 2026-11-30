"""Path plans with fixed counts and seed blocks, and the precision each figure achieves:
exact intervals checked against the beta quantiles, the paired target against its
definition."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from marginbound.simulation.records import PathStatus
from marginbound.stress.cells import ROLE_CAPACITY, PathRole, role_path_ids
from marginbound.stress.sampling import (
    CELL_PATHS,
    HEADLINE_BLOCK_PATHS,
    HEADLINE_PATHS,
    NO_FAILURE_OBSERVED,
    PRINCIPAL_PLAN,
    PathPlan,
    SamplingError,
    SeedBlock,
    block_plan,
    empty_plan,
    fixed_plan,
    global_ids,
    headline_plan,
    incidence_precision,
    local_ids,
    paired_precision,
    paired_target,
    plan_precision,
    selection_plan,
)
from marginbound.stress.summary import STATUS_CODES, SummaryArray, empty_summary

VALID = STATUS_CODES[PathStatus.VALID]
FAILED = STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]
BROKEN = STATUS_CODES[PathStatus.COMPUTATIONAL_ERROR]


def rows(statuses: list[int], *, first: int = 0, numerical: tuple[int, ...] = ()) -> SummaryArray:
    """Summary rows of final-role paths ``first ..`` with the given statuses."""
    array = empty_summary(len(statuses))
    array["path_id"] = role_path_ids(PathRole.FINAL, first, len(statuses))
    array["status"] = statuses
    for index in numerical:
        array["numerical_unmet"][index] = 1
    return array


# Plans -------------------------------------------------------------------------------------


def test_headline_plan_has_three_seed_blocks_of_fixed_size() -> None:
    plan = headline_plan()
    assert HEADLINE_BLOCK_PATHS == (4_000, 2_000, 2_000) and HEADLINE_PATHS == 8_000
    assert plan.name == PRINCIPAL_PLAN and plan.kind == "blocks" and plan.contiguous
    assert plan.blocks == (SeedBlock(0, 4_000), SeedBlock(4_000, 2_000), SeedBlock(6_000, 2_000))
    assert plan.block_positions() == ((0, 4_000), (4_000, 6_000), (6_000, 8_000))
    assert plan.path_count == 8_000
    assert np.array_equal(plan.path_ids, role_path_ids(PathRole.FINAL, 0, 8_000))
    # Other cells: one block; its paths are the first paths of the headline plan.
    other = fixed_plan(CELL_PATHS)
    assert other.blocks == (SeedBlock(0, 2_000),)
    assert np.array_equal(other.path_ids, plan.path_ids[:2_000])
    assert block_plan((4_000, 2_000, 2_000)).digest == plan.digest
    assert fixed_plan(4_000).digest != block_plan((4_000,), name="other").digest


def test_plans_are_validated() -> None:
    with pytest.raises(SamplingError):
        PathPlan("principal", (SeedBlock(1, 10),))
    with pytest.raises(SamplingError):
        PathPlan("principal", (SeedBlock(0, 10), SeedBlock(11, 5)))
    with pytest.raises(SamplingError):
        PathPlan("principal", (SeedBlock(0, 10),), (1, 2))
    with pytest.raises(SamplingError):
        PathPlan("principal", selection=(3, 3))
    with pytest.raises(SamplingError):
        PathPlan("principal", selection=(ROLE_CAPACITY,))
    with pytest.raises(SamplingError):
        PathPlan("Principal")
    with pytest.raises(SamplingError):
        block_plan(())
    with pytest.raises(SamplingError):
        fixed_plan(0)
    with pytest.raises(SamplingError):
        selection_plan("sample", [4, 4])
    with pytest.raises(SamplingError):
        empty_plan("extension", " ")


def test_selection_plans_and_identifiers() -> None:
    plan = selection_plan("targeted.terms", [9, 2, 5], origin="sample.targeted.terms@x:y")
    assert plan.kind == "selection" and not plan.contiguous
    assert plan.selection == (2, 5, 9) and plan.path_count == 3
    assert np.array_equal(plan.local_ids, [2, 5, 9])
    expected = np.concatenate([role_path_ids(PathRole.FINAL, i, 1) for i in (2, 5, 9)])
    assert np.array_equal(plan.path_ids, expected)
    assert np.array_equal(local_ids(plan.path_ids), [2, 5, 9])
    assert np.array_equal(global_ids([2, 5, 9]), expected)
    assert plan.block_positions() == ((0, 3),)
    with pytest.raises(SamplingError):
        local_ids(role_path_ids(PathRole.PILOT, 0, 1))
    empty = empty_plan("escalation.terms", "not escalated")
    assert empty.kind == "empty" and empty.path_count == 0 and empty.block_positions() == ()


def test_plan_state_round_trip_and_digest() -> None:
    for plan in (
        headline_plan(),
        selection_plan("random.terms", [1, 7]),
        empty_plan("escalation.terms", "not escalated"),
    ):
        state = plan.as_state()
        assert PathPlan.from_state(state) == plan
        assert len(plan.short_digest) == 16 and plan.digest.startswith(plan.short_digest)
        tampered = {**state, "origin": "other"}
        with pytest.raises(SamplingError):
            PathPlan.from_state(tampered)
    assert selection_plan("a", [1]).digest != selection_plan("a", [1], origin="o").digest


# Precision --------------------------------------------------------------------------------


def test_incidence_precision_is_the_exact_interval() -> None:
    statuses = [VALID] * 1_000
    for index in (3, 50, 700):
        statuses[index] = FAILED
    statuses[999] = BROKEN
    result = incidence_precision(rows(statuses, numerical=(50,)))
    assert (result.paths, result.financial, result.computational) == (1_000, 999, 1)
    assert (result.events, result.numerical_events, result.economic_events) == (3, 1, 2)
    lower = float(stats.beta.ppf(0.025, 3, 997))
    upper = float(stats.beta.ppf(0.975, 4, 996))
    assert result.estimate == 3 / 999
    assert math.isclose(result.lower, lower, rel_tol=1e-12)
    assert math.isclose(result.upper, upper, rel_tol=1e-12)
    assert math.isclose(result.half_width, (upper - lower) / 2.0, rel_tol=1e-12)
    assert math.isclose(result.relative_half_width, result.half_width / (3 / 999), rel_tol=1e-12)
    assert not result.one_sided and result.wording is None


@pytest.mark.parametrize(("paths", "bound"), [(2_000, 0.0015), (4_000, 0.00075), (8_000, 0.00037)])
def test_no_failure_gives_the_one_sided_bound(paths: int, bound: float) -> None:
    result = incidence_precision(rows([VALID] * paths))
    assert result.events == 0 and result.one_sided and result.wording == NO_FAILURE_OBSERVED
    assert result.upper == 1.0 - 0.05 ** (1.0 / paths)
    assert abs(result.upper - bound) < 0.00002
    assert math.isnan(result.half_width) and math.isnan(result.relative_half_width)
    record = result.as_record()
    assert record["half_width"] is None and record["wording"] == NO_FAILURE_OBSERVED


def test_paired_precision_and_target() -> None:
    assert paired_target(0.0) == 0.005
    assert paired_target(-0.04) == 0.005
    assert math.isclose(paired_target(0.2), 0.02)
    base = [VALID] * 400
    other = [VALID] * 400
    for index in range(40):
        base[index] = FAILED
    for index in range(20, 100):
        other[index] = FAILED
    other[399] = BROKEN
    result = paired_precision(rows(base), rows(other))
    assert (result.pairs, result.excluded) == (399, 1)
    assert (result.both, result.base_only, result.other_only) == (20, 20, 60)
    assert result.difference == 40 / 399
    assert math.isclose(result.target, 0.1 * 40 / 399)
    assert result.target_met is (result.half_width <= result.target)
    assert result.lower < result.difference < result.upper
    quiet = paired_precision(rows([VALID] * 10), rows([VALID] * 10))
    assert quiet.difference == 0.0 and quiet.wording == NO_FAILURE_OBSERVED
    assert quiet.target == 0.005
    with pytest.raises(SamplingError):
        paired_precision(rows([VALID] * 3), rows([VALID] * 3, first=1))


def test_plan_precision_by_seed_block() -> None:
    plan = block_plan((4, 2, 2))
    statuses = [VALID] * 8
    statuses[1] = FAILED
    statuses[6] = FAILED
    record = plan_precision(plan, rows(statuses))
    assert record["path_count"] == 8 and record["kind"] == "blocks"
    overall = record["all"]
    assert isinstance(overall, dict) and overall["events"] == 2
    blocks = record["blocks"]
    assert isinstance(blocks, list)
    assert [(b["start"], b["stop"], b["events"]) for b in blocks] == [
        (0, 4, 1),
        (4, 6, 0),
        (6, 8, 1),
    ]
    assert blocks[1]["wording"] == NO_FAILURE_OBSERVED
    with pytest.raises(SamplingError):
        plan_precision(fixed_plan(8), rows(statuses, first=1))
