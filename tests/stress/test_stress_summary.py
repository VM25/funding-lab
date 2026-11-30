"""Per-path summary: exact extraction from the path record and the close-out records."""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stress_testing import (
    DEALER_A,
    hand_record,
    lattice,
    reference_config,
    reference_parameters,
    regimes,
    run_reference_block,
)

from marginbound.counterparty.types import DealerDefault, DefaultSchedule
from marginbound.funding.actions import BORROW, DRAW_STANDBY
from marginbound.institution.opening import open_institution
from marginbound.market.paths import configured_market_model, market_states, simulate
from marginbound.policies.optimised import RollingHorizonPolicy
from marginbound.simulation.records import PathRecord, PathStatus
from marginbound.simulation.standard import run_with_defaults, scenario_conditions
from marginbound.stress.cells import DETERMINISTIC_PATH_ID, PathRole, role_block
from marginbound.stress.summary import (
    NOT_RECORDED,
    NUMERICAL_UNMET_AMOUNT,
    PARTIES,
    STATUS_CODES,
    SUMMARY_COLUMNS,
    SUMMARY_DTYPE,
    PathSummary,
    SummaryError,
    check_summary,
    computational_mask,
    economic_failure_mask,
    failure_mask,
    financial_mask,
    numerical_failure_mask,
    obligation_class_of,
    party_of,
    position_of,
    row,
    status_of,
    summarise,
    summary_array,
    trapped_collateral,
)


def _amount(value: object) -> float:
    assert isinstance(value, int | float) and not isinstance(value, bool)
    return float(value)


def _same(value: float, expected: float) -> bool:
    return (math.isnan(value) and math.isnan(expected)) or value == expected


def test_columns_are_fixed_width_and_documented() -> None:
    names = [c.name for c in SUMMARY_COLUMNS]
    assert tuple(names) == PathSummary._fields
    assert len(set(names)) == len(names)
    assert SUMMARY_DTYPE.itemsize == sum(np.dtype(c.dtype).itemsize for c in SUMMARY_COLUMNS)
    assert all(c.unit and c.definition for c in SUMMARY_COLUMNS)
    assert SUMMARY_DTYPE.itemsize <= 320


def test_hand_record_surviving() -> None:
    summary = summarise(hand_record(fail=False), path_id=7, opening_nav=100.0, beyond_range=None)
    assert summary.status == STATUS_CODES[PathStatus.VALID]
    assert (summary.survival_days, summary.censored, summary.failure_day) == (4, 1, 0)
    assert math.isnan(summary.unmet_amount) and summary.numerical_unmet == 0
    assert (summary.min_headroom, summary.min_headroom_day) == (5.0, 2)
    assert (summary.nav_min, summary.nav_min_day) == (97.0, 4)
    assert summary.max_drawdown == 4.0
    assert summary.nav_horizon == 97.0
    assert summary.funding_cost == pytest.approx(0.04, abs=1e-15)
    assert summary.liquidation_cost == 0.002
    assert summary.credit_loss == 0.0
    assert summary.terminal_free_cash == summary.terminal_free_cash_net == 7.0
    assert summary.policy_rejections == summary.policy_clips == NOT_RECORDED
    assert summary.beyond_range == -1
    assert math.isnan(summary.default_weight)
    assert summary.default_day_a == summary.default_day_b == 0
    assert summary.closeout_in_horizon_a == summary.closeout_in_horizon_b == -1


def test_hand_record_failing() -> None:
    summary = summarise(hand_record(fail=True), path_id=7, opening_nav=100.0, beyond_range=None)
    assert summary.status == STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]
    assert (summary.survival_days, summary.censored, summary.failure_day) == (3, 0, 3)
    assert position_of(summary.failure_position).step == "9"
    assert obligation_class_of(summary.failure_class).value == "variation_margin"
    assert party_of(summary.failure_counterparty) == DEALER_A
    assert (summary.failure_amount, summary.unmet_amount, summary.nav_at_failure) == (
        2.5,
        0.75,
        101.0,
    )
    assert (summary.min_headroom, summary.min_headroom_day) == (-0.75, 3)
    assert (summary.nav_min, summary.nav_min_day) == (98.0, 2)
    assert summary.max_drawdown == 2.0
    assert summary.nav_horizon == 97.0
    assert summary.funding_cost == pytest.approx(0.03, abs=1e-15)
    assert summary.numerical_unmet == 0


def test_numerical_scale_failure_is_flagged_and_counted_separately() -> None:
    record = hand_record(fail=True)
    assert record.failure is not None
    tiny = dataclasses.replace(record.failure, unmet_amount=0.5 * NUMERICAL_UNMET_AMOUNT)
    small = dataclasses.replace(record, failure=tiny)
    rows = [
        summarise(small, path_id=1, opening_nav=100.0, beyond_range=None),
        summarise(record, path_id=2, opening_nav=100.0, beyond_range=None),
        summarise(hand_record(fail=False), path_id=3, opening_nav=100.0, beyond_range=None),
    ]
    array = summary_array(rows)
    assert rows[0].numerical_unmet == 1
    assert failure_mask(array).tolist() == [True, True, False]
    assert numerical_failure_mask(array).tolist() == [True, False, False]
    assert economic_failure_mask(array).tolist() == [False, True, False]
    assert financial_mask(array).all() and not computational_mask(array).any()
    assert summary_array([row(array, 1)]).tobytes() == summary_array([rows[1]]).tobytes()


def test_beyond_range_counts_days_up_to_failure() -> None:
    record = hand_record(fail=True)
    late = [False, False, False, False, True]
    early = [False, False, True, False, False]
    assert summarise(record, path_id=0, opening_nav=100.0, beyond_range=late).beyond_range == 0
    assert summarise(record, path_id=0, opening_nav=100.0, beyond_range=early).beyond_range == 1
    survive = hand_record(fail=False)
    assert summarise(survive, path_id=0, opening_nav=100.0, beyond_range=late).beyond_range == 1
    with pytest.raises(SummaryError):
        summarise(survive, path_id=0, opening_nav=100.0, beyond_range=[False, False])


def _check_against_record(
    summary: PathSummary, record: PathRecord, path_id: int, opening: float
) -> None:
    assert summary.path_id == path_id
    assert status_of(summary.status) is record.status
    failure = record.failure
    if failure is None:
        assert (summary.failure_day, summary.failure_class, summary.failure_position) == (0, 0, 0)
        assert math.isnan(summary.unmet_amount) and math.isnan(summary.nav_at_failure)
    else:
        assert summary.failure_day == failure.day == record.survival_days
        assert obligation_class_of(summary.failure_class) is failure.kind
        assert position_of(summary.failure_position) is failure.position
        assert PARTIES[summary.failure_counterparty - 1] == failure.counterparty
        assert summary.unmet_amount == failure.unmet_amount
        assert summary.failure_amount == failure.amount
        assert summary.nav_at_failure == failure.nav
        assert summary.numerical_unmet == int(failure.unmet_amount < NUMERICAL_UNMET_AMOUNT)
    assert summary.survival_days == record.survival_days
    assert summary.censored == int(record.censored)
    live = [d for d in record.daily if not d.post_failure]
    navs = [d.nav for d in live]
    assert summary.nav_min == min(navs)
    peaks = np.maximum.accumulate(np.array([opening, *navs]))
    assert summary.max_drawdown == max(0.0, float(np.max(peaks[:-1] - np.array(navs))))
    headroom = [d.free_cash for d in live if not d.obligations_overdue]
    if failure is not None:
        headroom.append(-failure.unmet_amount)
    assert summary.min_headroom == min(headroom)
    horizon = record.day(record.horizon_days)
    assert summary.nav_horizon == horizon.nav
    assert summary.terminal_free_cash == horizon.free_cash
    funding = math.fsum(d.attribution.get("funding_cost", 0.0) for d in live)
    assert summary.funding_cost == 0.0 - funding
    borrowed = math.fsum(
        _amount(a.action["amount"])
        for a in record.actions
        if a.day == record.horizon_days and a.accepted and a.kind == BORROW
    )
    drawn = math.fsum(
        _amount(a.action["amount"])
        for a in record.actions
        if a.day == record.horizon_days and a.accepted and a.kind == DRAW_STANDBY
    )
    assert summary.terminal_new_borrowing == borrowed
    assert summary.terminal_new_standby == drawn
    assert summary.terminal_free_cash_net == horizon.free_cash - borrowed - drawn
    assert summary.engine_rejections == sum(not a.accepted for a in record.actions)
    assert summary.reconciliation_violations == record.reconciliation_violations
    assert summary.first_insolvent_day == (record.first_insolvent_day or 0)


def test_engine_block_with_failures_is_reproduced_exactly() -> None:
    block = run_reference_block("severe", "equity_stressed", "waterfall", count=8)
    statuses = {record.status for record in block.records}
    assert PathStatus.LIQUIDITY_FAILURE in statuses and PathStatus.VALID in statuses
    ids = role_block(PathRole.FINAL, 0, 8).path_ids
    for index, (summary, record) in enumerate(zip(block.rows, block.records, strict=True)):
        _check_against_record(summary, record, int(ids[index]), block.opening_nav)
        last = record.failure.day if record.failure is not None else record.horizon_days
        assert summary.beyond_range == int(any(block.beyond[index][1 : last + 1]))
        assert summary.policy_rejections == summary.policy_clips == NOT_RECORDED
    assert np.array_equal(check_summary(block.summaries)["path_id"], ids)
    again = run_reference_block("severe", "equity_stressed", "waterfall", count=8)
    assert again.summaries.tobytes() == block.summaries.tobytes()


def test_rolling_horizon_counts_and_terminal_financing() -> None:
    block = run_reference_block("normal", "full", "rolling_horizon", count=1)
    summary, record, policy = block.rows[0], block.records[0], block.policies[0]
    assert isinstance(policy, RollingHorizonPolicy)
    _check_against_record(summary, record, int(block.summaries["path_id"][0]), block.opening_nav)
    entries = [e for d in policy.decisions for e in d.validation.entries]
    assert summary.policy_rejections == sum(not e.validation.accepted for e in entries)
    assert summary.policy_clips == sum(len(e.clips) for e in entries)
    assert summary.status == STATUS_CODES[PathStatus.VALID]
    assert summary.terminal_new_borrowing + summary.terminal_new_standby > 0.0
    assert summary.terminal_free_cash_net < summary.terminal_free_cash


def test_default_run_close_out_columns() -> None:
    config, parameters = reference_config(), reference_parameters()
    model = configured_market_model(config, parameters, "equity_stressed")
    paths = simulate(model, role_block(PathRole.FINAL, 0, 1))
    conditions = scenario_conditions(config, "normal", regimes=regimes(), lattice=lattice())
    schedule = DefaultSchedule((DealerDefault(DEALER_A, 3),), int(paths.path_ids[0]))
    opened = open_institution(config, parameters)
    opening = opened.state.nav()
    run = run_with_defaults(
        opened, market_states(model, paths, 0), conditions, "waterfall", schedule
    )
    summary = summarise(
        run,
        path_id=int(paths.path_ids[0]),
        opening_nav=opening,
        beyond_range=paths.beyond_range[0],
        default_weight=0.25,
    )
    (closeout,) = run.close_outs
    assert summary.default_day_a == closeout.dates.default_day == 3
    assert summary.closeout_posted_a == closeout.posted
    assert summary.closeout_ia_a == closeout.independent_amount
    assert _same(summary.closeout_payable_a, closeout.fund_payable if closeout.fixed else math.nan)
    assert summary.closeout_in_horizon_a == int(closeout.settled_in_horizon)
    assert summary.default_day_b == 0 and summary.closeout_in_horizon_b == -1
    assert math.isnan(summary.closeout_posted_b)
    assert summary.default_weight == 0.25
    array = summary_array([summary])
    assert trapped_collateral(array, DEALER_A)[0] == closeout.posted + closeout.independent_amount
    assert math.isnan(trapped_collateral(array, "dealer_b")[0])
    credit = math.fsum(
        d.attribution.get("credit_loss", 0.0) for d in run.record.daily if not d.post_failure
    )
    assert summary.credit_loss == 0.0 - credit


def test_invalid_inputs_are_refused() -> None:
    record = hand_record(fail=False)
    with pytest.raises(SummaryError):
        summarise(record, path_id=0, opening_nav=math.nan, beyond_range=None)
    with pytest.raises(SummaryError):
        summarise(record, path_id=0, opening_nav=100.0, beyond_range=None, default_weight=1.5)
    with pytest.raises(SummaryError):
        check_summary(np.zeros(2, dtype=np.float64))
    with pytest.raises(SummaryError):
        status_of(9)
    deterministic = summarise(
        record, path_id=DETERMINISTIC_PATH_ID, opening_nav=100.0, beyond_range=None
    )
    assert deterministic.path_id == -1
