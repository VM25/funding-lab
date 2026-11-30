"""Dealer default on stochastic paths of the calibrated reference setting.

A small block of equity-stressed Student-t paths under tightened funding, the waterfall
policy, defaults of both dealers on days spread over the horizon and close-out periods of
10, 5 and 1 days: every path ends with a financial status, the identities hold after every
position, and each close-out record satisfies its definitions. Rounding residue left by
revaluation below zero is moved within its pair before the termination.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "margin"))

import math

import pytest
from counterparty_testing import (
    DEALER_A,
    DEALER_B,
    ScheduleProbe,
    conditions,
    engine_path,
    opened,
    run_with_defaults,
    sample,
)

from marginbound.counterparty.default import DealerDefaultComponent, default_component_factory
from marginbound.counterparty.types import CloseOutReporter, DefaultSchedule
from marginbound.funding.actions import variation_margin_contract
from marginbound.institution.accounts import AccountType
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.margin.termination import residue_entries
from marginbound.simulation import PathStatus

ROWS = 24
REGIME = "equity_stressed"
TOL = 1e-9


def _schedule(row: int) -> DefaultSchedule:
    return DefaultSchedule.from_days({DEALER_A: 1 + (row * 7) % 30, DEALER_B: 1 + (row * 11) % 30})


@pytest.mark.parametrize("margin_period", [10, 5, 1])
def test_defaults_on_stochastic_paths(margin_period: int) -> None:
    paths = sample("reference", REGIME, None, ROWS)
    factory = default_component_factory(margin_period=margin_period)
    for row in range(ROWS):
        op = opened("reference")
        run = run_with_defaults(
            op,
            conditions("tightened", op.state.configuration),
            _schedule(row),
            factory,
            "waterfall",
            path=engine_path(paths, row, "reference", REGIME),
            event_log=False,
        )
        record = run.record
        assert record.status in (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE), record.error
        assert record.reconciliation_violations == 0
        component = run.default_component
        assert isinstance(component, CloseOutReporter)
        assert isinstance(component, DealerDefaultComponent)
        for item in component.close_out_records():
            assert item.dates.margin_period == margin_period
            if item.fixed:
                assert item.replacement_cost is not None and item.settlement_amount is not None
                assert item.settlement_amount == pytest.approx(
                    item.replacement_cost - item.received + item.posted, abs=TOL
                )
                claim = max(item.settlement_amount, 0.0)
                assert item.credit_loss == pytest.approx(0.6 * claim, abs=TOL)
                assert item.recovery_claim == pytest.approx(0.4 * claim, abs=TOL)
                assert item.loss_replacement_cost + item.loss_posted_collateral == pytest.approx(
                    item.credit_loss, abs=TOL
                )
            else:
                assert item.dates.valuation_day > record.daily[-1].day or record.failure
                assert item.claim_outstanding is not None
            assert math.isfinite(item.value_at_default)


def test_rounding_residue_is_moved_within_its_pair() -> None:
    """Path 14 leaves dealer B's derivative payable a few units of the last place below
    zero; the residue entry debits the receivable and credits the payable by that amount,
    leaving the net value and NAV unchanged, and a default there terminates cleanly."""
    paths = sample("reference", REGIME, None, ROWS)
    row = 14
    op = opened("reference")
    run_with_defaults(
        op,
        conditions("tightened", op.state.configuration),
        DefaultSchedule.none(),
        ScheduleProbe,
        "waterfall",
        path=engine_path(paths, row, "reference", REGIME),
        event_log=False,
    )
    state = op.state
    payable = state.ledger.balance(
        next(
            a
            for a in state.ledger.balances()
            if a.kind is AccountType.DERIVATIVE_PAYABLE and a.key == DEALER_B
        )
    )
    assert -1e-12 <= payable < 0.0
    entries = residue_entries(
        state, DEALER_B, variation_margin_contract(DEALER_B), day=31, position=EventPosition.OPEN
    )
    assert len(entries) == 1
    (entry,) = entries
    assert entry.category is EntryCategory.RECLASSIFICATION
    assert (entry.debit.kind, entry.credit.kind) == (
        AccountType.DERIVATIVE_RECEIVABLE,
        AccountType.DERIVATIVE_PAYABLE,
    )
    assert entry.amount == -payable
    op = opened("reference")
    run = run_with_defaults(
        op,
        conditions("tightened", op.state.configuration),
        _schedule(row),
        DealerDefaultComponent.factory(),
        "waterfall",
        path=engine_path(paths, row, "reference", REGIME),
    )
    assert run.record.status is PathStatus.VALID, run.record.error
    events = run.record.events
    assert events is not None
    assert [e.detail["dealer"] for e in events if e.event == "rounding_residue_moved"] == [DEALER_B]
