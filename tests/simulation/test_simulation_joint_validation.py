"""Joint validation of a decision's actions: the changes and running totals an action makes
are discarded when the action is rejected, by its handler or on the joint check of free cash
and quantity, so that no later action is validated against collateral that will not arrive
or a reduction of the amount secured that will not be made.

Plain setting, normal funding, flat path. The repo pool holds T5 25 and T10 20 at par
against 40 secured at a 5% haircut: collateral 42.75, excess 2.75 after haircut, 2.89 units
of T5. Free cash 10; free T2 24 and T5 15.
"""

from __future__ import annotations

import pytest
from integration_testing import Integrated, conditions, integrated, open_plain_funding, scripted

from marginbound.funding.actions import borrow, draw_standby, pledge, release, repay, repay_standby
from marginbound.institution.inventory import REPO_POOL, STANDBY_POOL
from marginbound.policies import ActionValidator
from marginbound.simulation import (
    Action,
    InvalidInputError,
    PathStatus,
    PendingChange,
    PendingChanges,
    PendingMark,
)


def _run(actions: dict[int, list[Action]]) -> Integrated:
    opened = open_plain_funding()
    return integrated(
        opened, conditions("normal", opened.state.configuration), None, scripted(actions)
    )


def _outcomes(run: Integrated, day: int) -> list[tuple[str, bool]]:
    return [(record.kind, record.accepted) for record in run.actions(day)]


def _test(run: Integrated, source: str, day: int) -> dict[str, object]:
    (event,) = run.events(source, "coverage_test", day)
    return dict(event.detail)


def test_release_after_a_repayment_rejected_for_cash() -> None:
    """Repaying 16 of the overnight tranche needs 16 of free cash, 10 is available: the
    repayment is rejected jointly, so the release of 15 of T5 that its lower amount secured
    would have allowed is measured against the 2.89 units of true excess and rejected. The
    next day's test finds the pool covered."""
    run = _run({3: [repay("overnight", 16.0), release(REPO_POOL, [("T5", 15.0)])]})
    assert _outcomes(run, 3) == [("repay", False), ("release_repo", False)]
    assert "jointly need 16.0 of free cash" in run.actions(3)[0].reason
    assert "exceeds the excess" in run.actions(3)[1].reason
    day4 = _test(run, "repo", 4)
    assert day4["collateral"] == pytest.approx(42.75)
    assert day4["called"] is False
    assert run.record.status is PathStatus.VALID


def test_release_after_a_pledge_rejected_for_quantity() -> None:
    """20 of the 24 free T2 go to the standby pool; a repo pledge of 10 more T2 is rejected
    jointly, so a release of 12 of T5 cannot rely on it and is rejected."""
    run = _run(
        {
            3: [
                pledge(STANDBY_POOL, [("T2", 20.0)]),
                pledge(REPO_POOL, [("T2", 10.0)]),
                release(REPO_POOL, [("T5", 12.0)]),
            ]
        }
    )
    assert _outcomes(run, 3) == [
        ("pledge_standby", True),
        ("pledge_repo", False),
        ("release_repo", False),
    ]
    assert "jointly need more of T2 at free" in run.actions(3)[1].reason
    assert _test(run, "repo", 4)["called"] is False
    assert run.record.status is PathStatus.VALID


def test_release_after_a_borrowing_rejected_for_quantity() -> None:
    """With 24 T2 pledged, borrowing 10 against 11 more T2 is rejected jointly; the release
    of T5 25 and T10 2.3 that the borrowing's over-collateralisation would have covered is
    rejected as without it."""
    proposals: list[Action] = [
        pledge(REPO_POOL, [("T2", 24.0)]),
        borrow(10.0, [("T2", 11.0)]),
        release(REPO_POOL, [("T5", 25.0), ("T10", 2.3)]),
    ]
    run = _run({3: proposals})
    assert _outcomes(run, 3) == [("pledge_repo", True), ("borrow", False), ("release_repo", False)]
    assert _test(run, "repo", 4)["called"] is False
    without = _run({3: [proposals[0], proposals[2]]})
    assert _outcomes(without, 3) == [("pledge_repo", True), ("release_repo", False)]


def test_policy_validator_rolls_back_the_same_borrowing() -> None:
    """The common validator gives the same outcomes on the same observation: the borrowing's
    changes are recorded only once it passes the joint check."""
    opened = open_plain_funding()
    config = opened.state.configuration
    observation = integrated(opened, conditions("normal", config), None, None).observation(3)
    proposals: list[Action] = [
        pledge(REPO_POOL, [("T2", 24.0)]),
        borrow(10.0, [("T2", 11.0)]),
        release(REPO_POOL, [("T5", 25.0), ("T10", 2.3)]),
    ]
    validator = ActionValidator(config)
    view = validator.view(observation)
    outcomes = [validator.check(action, view).accepted for action in proposals]
    assert outcomes == [True, False, False]
    assert view.borrowed_today() == 0.0
    assert {change.kind for change in view.pending} == {"pledge_repo"}


def test_standby_release_after_a_repayment_rejected_for_cash() -> None:
    """A draw of 5 against 6 T2 on day 2 leaves free cash at 15. On day 4 repaying 15 of the
    overnight tranche is accepted; repaying the 5 drawn then needs 20 and is rejected
    jointly, so the release of the 6 T2 securing the draw is rejected and the day-5 standby
    test finds the pool covered."""
    run = _run(
        {
            2: [draw_standby(5.0, [("T2", 6.0)])],
            4: [
                repay("overnight", 15.0),
                repay_standby(5.0),
                release(STANDBY_POOL, [("T2", 6.0)]),
            ],
        }
    )
    assert _outcomes(run, 2) == [("draw_standby", True)]
    assert _outcomes(run, 4) == [
        ("repay", True),
        ("repay_standby", False),
        ("release_standby", False),
    ]
    day5 = _test(run, "standby", 5)
    assert day5["deficit"] == 0.0
    assert day5["collateral"] == pytest.approx(6.0 * 0.93)
    assert run.record.status is PathStatus.VALID


def test_pending_changes_roll_back_to_a_mark() -> None:
    pending = PendingChanges()
    pending.record(PendingChange("pledge_repo", REPO_POOL, "T2", 5.0))
    pending.add("repo", "elected", 1.0)
    mark = pending.mark()
    pending.record(PendingChange("borrow", REPO_POOL, None, 0.0, 10.0))
    pending.add("repo", "elected", 2.0)
    assert pending.secured(REPO_POOL) == 10.0
    assert pending.total("repo", "elected") == 3.0
    pending.rollback(mark)
    assert pending.secured(REPO_POOL) == 0.0
    assert pending.quantities(REPO_POOL) == {"T2": 5.0}
    assert pending.total("repo", "elected") == 1.0
    assert pending.total("sales", "equity_sold") == 0.0
    with pytest.raises(InvalidInputError):
        pending.rollback(PendingMark(5, 0))
    with pytest.raises(InvalidInputError):
        pending.add("repo", "elected", float("nan"))
