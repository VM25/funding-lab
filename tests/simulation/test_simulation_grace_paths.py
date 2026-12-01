"""Grace sensitivity on production paths: an overdue margin call followed by a failure at the
same cash deadline.

Reference configuration, severe funding, rate-stressed covariance, Student-t paths, the
waterfall policy, standby 5 and a one-day grace period on both dealer agreements. On each
of the three paths below, a variation-margin call to a dealer is not met at the cash
deadline and becomes overdue; a later obligation of the same deadline that has no grace (the
standby commitment fee, or collateral interest to dealer B) then cannot be paid and is the
liquidity failure. The overdue call is recorded unpaid at that failure and the path ends
with a financial status, with the failure record of the obligation that failed.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Final

import pytest

from marginbound.institution.positions import EventPosition
from marginbound.simulation import PathStatus
from marginbound.simulation.obligations import ObligationKind
from marginbound.stress.cells import Cell
from marginbound.stress.execution import load_plan
from marginbound.stress.runner import BlockResult, resolve_cell, run_ids
from marginbound.stress.scenarios import StudyResolver
from marginbound.stress.study import StudyScale
from marginbound.stress.summary import PARTIES, STATUS_CODES

ROOT: Final = Path(__file__).resolve().parents[2]
CELL_PREFIX: Final = (
    "cell/1|cfg=lev14-cash10|fund=regime:severe|standby=5.0|policy=waterfall"
    "|cov=rate_stressed|law=student_t|shock=none|terms=grace_period_days:1|default=none"
)

FAILURES: Final = {
    2868: (21, ObligationKind.COMMITMENT_FEE, "repo_lender", 0.0006901816025135097),
    3431: (23, ObligationKind.COLLATERAL_INTEREST, "dealer_b", 0.0013992763888888893),
    5208: (21, ObligationKind.COMMITMENT_FEE, "repo_lender", 0.0006086778539727448),
}
"""Failure day, class, counterparty and amount of each path, by local path identifier."""


@cache
def _cell() -> Cell:
    cells = [
        cell for cell in load_plan(ROOT, StudyScale()).cells() if cell.key.startswith(CELL_PREFIX)
    ]
    assert len(cells) == 1
    return cells[0]


@cache
def _result() -> BlockResult:
    inputs = resolve_cell(StudyResolver.from_root(ROOT), _cell())
    return run_ids(inputs, sorted(FAILURES))


def test_paths_end_with_a_financial_status() -> None:
    result = _result()
    assert result.faults == ()
    assert [int(row["path_id"]) for row in result.rows] == sorted(FAILURES)
    assert {int(row["status"]) for row in result.rows} == {
        STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]
    }


@pytest.mark.parametrize("path_id", sorted(FAILURES))
def test_failure_is_the_later_obligation_without_grace(path_id: int) -> None:
    day, kind, counterparty, amount = FAILURES[path_id]
    (row,) = [row for row in _result().rows if int(row["path_id"]) == path_id]
    assert int(row["failure_day"]) == day
    assert int(row["survival_days"]) == day
    assert int(row["failure_position"]) == int(EventPosition.CASH_DEADLINE)
    assert int(row["failure_class"]) == kind.rank
    assert int(row["failure_counterparty"]) == PARTIES.index(counterparty) + 1
    assert float(row["failure_amount"]) == pytest.approx(amount, rel=1e-9)
    assert 0.0 < float(row["unmet_amount"]) < float(row["failure_amount"])
