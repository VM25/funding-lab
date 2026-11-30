"""Scaling property of the integrated run with dealer defaults: under each rule policy,
scaling every contractual amount and threshold by a positive constant scales every monetary
output of the path and of its close-outs and leaves every status, failure, default date and
close-out case unchanged. Plain setting, generated market paths and default schedules."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))

from collections.abc import Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from integration_testing import (
    DEALER_A,
    DEALER_B,
    TOLERANCE,
    conditions,
    flat,
    open_plain_funding,
    plain_config,
    scaled_config,
    shifted,
)

from marginbound.config.schema import FundConfig
from marginbound.counterparty.types import CloseOutRecord, DefaultSchedule
from marginbound.market.state import MarketState
from marginbound.simulation import STANDARD_POLICIES, RunOptions
from marginbound.simulation.standard import DefaultPathRun, run_with_defaults

RULE_POLICIES = STANDARD_POLICIES
REGIMES = ("normal", "tightened", "severe")

type Shock = tuple[int, float]


def _path(opened_path: Sequence[MarketState], shocks: Sequence[Shock]) -> tuple[MarketState, ...]:
    path = tuple(opened_path)
    for day, equity in shocks:
        path = shifted(path, day, equity_factor=1.0 + equity)
    return path


def _run(
    regime: str,
    policy: str,
    shocks: Sequence[Shock],
    schedule: DefaultSchedule,
    config: FundConfig | None = None,
) -> DefaultPathRun:
    opened = open_plain_funding(config)
    funding = conditions(regime, opened.state.configuration)
    path = _path(flat(opened), shocks)
    return run_with_defaults(
        opened, path, funding, policy, schedule, options=RunOptions(event_log=False)
    )


_AMOUNTS = (
    "value_at_default",
    "received",
    "posted",
    "unpaid",
    "independent_amount",
    "fund_payable",
    "loss_replacement_cost",
    "loss_posted_collateral",
    "recovery_claim",
    "credit_loss",
    "voided_amount",
)


def _same_close_out(base: CloseOutRecord, scaled: CloseOutRecord, factor: float) -> None:
    assert (scaled.dealer, scaled.dates, scaled.fixed) == (base.dealer, base.dates, base.fixed)
    assert (scaled.ia_outcome, scaled.ia_free_day, scaled.ia_trapped_days) == (
        base.ia_outcome,
        base.ia_free_day,
        base.ia_trapped_days,
    )
    assert (scaled.payable_paid, scaled.settled_in_horizon) == (
        base.payable_paid,
        base.settled_in_horizon,
    )
    for name in _AMOUNTS:
        assert getattr(scaled, name) == pytest.approx(
            factor * getattr(base, name), abs=factor * TOLERANCE
        ), name
    for name in ("settlement_amount", "replacement_cost", "claim_outstanding"):
        one, other = getattr(base, name), getattr(scaled, name)
        assert (one is None) == (other is None), name
        if one is not None:
            assert other == pytest.approx(factor * one, abs=factor * TOLERANCE), name


@settings(max_examples=24, deadline=None, derandomize=True)
@given(
    regime=st.sampled_from(REGIMES),
    policy=st.sampled_from(RULE_POLICIES),
    shocks=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=29),
            st.floats(min_value=-0.2, max_value=0.2, allow_nan=False),
        ),
        min_size=1,
        max_size=3,
    ),
    tau_a=st.integers(min_value=1, max_value=30),
    tau_b=st.one_of(st.none(), st.integers(min_value=1, max_value=30)),
    factor=st.sampled_from((0.5, 2.0, 4.0)),
)
def test_scaling_with_dealer_defaults(
    regime: str,
    policy: str,
    shocks: list[Shock],
    tau_a: int,
    tau_b: int | None,
    factor: float,
) -> None:
    days = {DEALER_A: tau_a} if tau_b is None else {DEALER_A: tau_a, DEALER_B: tau_b}
    schedule = DefaultSchedule.from_days(days)
    base = _run(regime, policy, shocks, schedule)
    scaled = _run(regime, policy, shocks, schedule, scaled_config(plain_config(), factor))
    assert scaled.record.status is base.record.status
    for one, other in zip(base.record.daily, scaled.record.daily, strict=True):
        assert other.free_cash == pytest.approx(factor * one.free_cash, abs=factor * TOLERANCE)
        assert other.nav == pytest.approx(factor * one.nav, abs=factor * TOLERANCE)
    if base.record.failure is not None:
        failure = scaled.record.failure
        assert failure is not None
        assert (failure.day, failure.position, failure.obligation) == (
            base.record.failure.day,
            base.record.failure.position,
            base.record.failure.obligation,
        )
        assert failure.unmet_amount == pytest.approx(
            factor * base.record.failure.unmet_amount, abs=factor * TOLERANCE
        )
    assert len(scaled.close_outs) == len(base.close_outs)
    for one_record, other_record in zip(base.close_outs, scaled.close_outs, strict=True):
        _same_close_out(one_record, other_record, factor)
