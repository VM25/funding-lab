"""Dealer default and close-out on the event engine: the six hand-calculated cases of the
close-out accounting with every figure as a formula, in the plain setting.

Dealer A defaults at the open of day 4 with the reference close-out period M = 10:
``t_c = 2``, ``t_x = 12``, payment at the cash deadline of day 13, independent amount
released on ``max(4 + 5, 13) = 13`` and free from day 14. The index is at ``c`` times its
opening level at closes 1 and 2, so the day-2 call sets ``R_A`` or ``Q_A`` to the rounded
``V_A(c)`` and nothing moves on day 3; at ``x`` at close 3, at 0.95 at closes 4 to 11 (the
claim is re-marked and the allowance re-measured) and at ``x`` again from close 12. Rates
are zero, so ``U_A = 0``; the recovery rate is 40%. The policy holds.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "margin"))

import math

import pytest
from counterparty_testing import DEALER_A, opened
from margin_default_testing import account, delivered, run_default, value_a
from margin_testing import walk

from marginbound.counterparty.closeout import CloseOutCase
from marginbound.counterparty.default import DEALER_DEFAULT
from marginbound.counterparty.types import (
    DEALER_DEFAULT_NOTICE,
    DefaultSchedule,
    dealer_default_notice,
    parse_dealer_default_notice,
)
from marginbound.funding.actions import obligation_identifier
from marginbound.institution.accounts import AccountType, AttributionCategory
from marginbound.institution.inventory import FREE, custodian
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.simulation import ObligationKind, ObligationStatus, PathStatus

TOL = 1e-9
RHO = 0.40
TAU, T_X, PAY, RELEASE = 4, 12, 13, 13
MIDDLE = 0.95
IA_FACE_A = 3.75

# (name, c, x, table: RC, R, Q, N, cash paid, loss RC, loss Q, recovery claim)
CASES = (
    ("return of excess margin", 0.87, 0.90, (2.00, 2.60, 0.00, -0.60, 0.60, 0.00, 0.00, 0.00)),
    ("under-collateralised claim", 0.93, 0.90, (2.00, 1.40, 0.00, 0.60, 0.00, 0.36, 0.00, 0.24)),
    ("over-posted margin", 1.105, 1.075, (-1.50, 0.00, 2.10, 0.60, 0.00, 0.00, 0.36, 0.24)),
    ("fund payable", 1.045, 1.075, (-1.50, 0.00, 0.90, -0.60, 0.60, 0.00, 0.00, 0.00)),
    ("claim with margin posted", 1.025, 0.90, (2.00, 0.00, 0.50, 2.50, 0.00, 1.20, 0.30, 1.00)),
    ("zero replacement cost", 1.025, 1.00, (0.00, 0.00, 0.50, 0.50, 0.00, 0.00, 0.30, 0.20)),
)


def _path(c: float, x: float) -> list[float]:
    return [c, c, x, *([MIDDLE] * (T_X - TAU)), x]


@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_worked_case_on_the_engine(case: tuple[str, float, float, tuple[float, ...]]) -> None:
    name, c, x, table = case
    op = opened("plain")
    run = run_default(op, DefaultSchedule.from_days({DEALER_A: TAU}), path=walk(op, _path(c, x)))
    record, state = run.record, run.state
    assert record.status is PathStatus.VALID, record.error
    assert record.reconciliation_violations == 0
    # Formulae.
    received = delivered(max(value_a(c), 0.0))
    posted = delivered(max(-value_a(c), 0.0))
    v_before = value_a(x)
    v_middle = value_a(MIDDLE)
    v_tx = value_a(x)
    rc = v_tx
    n = rc - received + posted
    claim_0 = v_before - received + posted
    posted_part = min(posted, max(n, 0.0))
    rc_part = max(n, 0.0) - posted_part
    # The formulae give the table's round figures.
    assert (rc, received, posted, n) == pytest.approx(table[:4], abs=TOL)
    assert max(-n, 0.0) == pytest.approx(table[4], abs=TOL)
    assert ((1 - RHO) * rc_part, (1 - RHO) * posted_part) == pytest.approx(table[5:7], abs=TOL)
    assert RHO * max(n, 0.0) == pytest.approx(table[7], abs=TOL)

    (result,) = run.component.close_out_records()
    assert result.dealer == DEALER_A
    dates = result.dates
    assert (dates.default_day, dates.collateral_day, dates.valuation_day) == (TAU, 2, T_X)
    assert (dates.payment_day, dates.ia_release_day, dates.ia_free_day) == (PAY, RELEASE, 14)
    assert result.value_at_default == pytest.approx(v_before, abs=TOL)
    assert (result.received, result.posted, result.unpaid) == pytest.approx(
        (received, posted, 0.0), abs=TOL
    )
    assert result.fixed
    assert result.replacement_cost == pytest.approx(rc, abs=TOL)
    assert result.settlement_amount == pytest.approx(n, abs=TOL)
    assert result.fund_payable == pytest.approx(max(-n, 0.0), abs=TOL)
    assert result.payable_paid is (n < 0.0)
    assert result.loss_replacement_cost == pytest.approx((1 - RHO) * rc_part, abs=TOL)
    assert result.loss_posted_collateral == pytest.approx((1 - RHO) * posted_part, abs=TOL)
    assert result.recovery_claim == pytest.approx(RHO * max(n, 0.0), abs=TOL)
    assert result.credit_loss == pytest.approx((1 - RHO) * max(n, 0.0), abs=TOL)
    assert result.claim_outstanding is None
    assert result.settled_in_horizon
    assert (result.ia_free_day, result.ia_trapped_days) == (14, 14 - TAU)
    expected_case = (
        CloseOutCase.UNSECURED_CLAIM
        if n > 0
        else (CloseOutCase.RETURN_OF_EXCESS_MARGIN if rc >= 0 else CloseOutCase.FUND_PAYABLE)
    )
    assert run.component.settlements()[DEALER_A].case is expected_case

    entries = state.ledger.entries
    # Open of tau: reclassification into the signed claim, allowance on its positive part.
    at_default = [
        e for e in entries if (e.day, e.position) == (TAU, EventPosition.DEFAULT_AND_TERMINATION)
    ]
    claim_moves = [e for e in at_default if e.category is EntryCategory.RECLASSIFICATION]
    assert claim_moves and all(
        AccountType.CLAIM_ON_ESTATE in (e.debit.kind, e.credit.kind) for e in claim_moves
    )
    allowance_0 = [
        e for e in at_default if AccountType.LOSS_ALLOWANCE in (e.debit.kind, e.credit.kind)
    ]
    assert math.fsum(e.amount for e in allowance_0) == pytest.approx(
        (1 - RHO) * max(claim_0, 0.0), abs=TOL
    )
    # Each close from tau to t_x: re-mark against derivative value.
    remarks = {
        e.day: (e.amount if e.debit.kind is AccountType.CLAIM_ON_ESTATE else -e.amount)
        for e in entries
        if e.memo == "estate claim re-marked"
    }
    assert set(remarks) <= set(range(TAU, T_X + 1))
    assert remarks.get(TAU, 0.0) == pytest.approx(v_middle - v_before, abs=TOL)
    assert remarks.get(T_X, 0.0) == pytest.approx(v_tx - v_middle, abs=TOL)
    # Close of t_x: a negative amount becomes the close-out payable.
    recognised = [e for e in entries if e.category is EntryCategory.RECOGNITION]
    if n < 0:
        assert [(e.day, e.position, e.credit.kind) for e in recognised] == [
            (T_X, EventPosition.CLOSE, AccountType.CLOSE_OUT_PAYABLE)
        ]
        assert recognised[0].amount == pytest.approx(-n, abs=TOL)
        identifier = obligation_identifier(DEALER_DEFAULT, ObligationKind.CLOSE_OUT, PAY, DEALER_A)
        item = {i.obligation.identifier: i for i in record.obligations}[identifier]
        assert item.status is ObligationStatus.PAID
        assert item.obligation.amount == pytest.approx(-n, abs=TOL)
        paid = [e for e in entries if e.category is EntryCategory.CLOSE_OUT_PAID]
        assert [(e.day, e.position) for e in paid] == [(PAY, EventPosition.CASH_DEADLINE)]
        assert paid[0].amount == pytest.approx(-n, abs=TOL)
    else:
        assert recognised == []
        assert not [i for i in record.obligations if i.obligation.kind is ObligationKind.CLOSE_OUT]
    # Balances at day 30: the claim at N with the allowance, nothing payable.
    assert account(state, AccountType.CLAIM_ON_ESTATE, DEALER_A) == pytest.approx(
        max(n, 0.0), abs=TOL
    )
    assert account(state, AccountType.LOSS_ALLOWANCE, DEALER_A) == pytest.approx(
        (1 - RHO) * max(n, 0.0), abs=TOL
    )
    assert account(state, AccountType.CLOSE_OUT_PAYABLE, DEALER_A) == pytest.approx(0.0, abs=TOL)
    for kind in (
        AccountType.DERIVATIVE_RECEIVABLE,
        AccountType.DERIVATIVE_PAYABLE,
        AccountType.VARIATION_MARGIN_RECEIVED,
        AccountType.VARIATION_MARGIN_POSTED,
    ):
        assert account(state, kind, DEALER_A) == 0.0
    # Cumulative credit loss over tau..t_x, through the allowance and not again at t_x.
    credit = math.fsum(
        record.day(d).attribution[str(AttributionCategory.CREDIT_LOSS)] for d in range(TAU, 31)
    )
    assert credit == pytest.approx(-(1 - RHO) * max(n, 0.0), abs=TOL)
    # Independent amount: at the custodian until the release day, free from the next.
    moves = [r for r in state.inventory.records if r.source == custodian(DEALER_A)]
    assert [(r.day, r.position, r.destination) for r in moves] == [
        (RELEASE, EventPosition.CASH_DEADLINE, FREE)
    ]
    assert moves[0].quantity == pytest.approx(IA_FACE_A, abs=TOL)
    assert name


def test_net_position_of_the_second_case() -> None:
    """Close before default: receivable 2.00 against margin held 1.40, net +0.60; close of
    t_x: recovery claim 0.24; cumulative credit loss 0.36, recognised through the
    allowance."""
    op = opened("plain")
    run = run_default(
        op, DefaultSchedule.from_days({DEALER_A: TAU}), path=walk(op, [0.93, 0.93, 0.90])
    )
    record, state = run.record, run.state
    assert record.status is PathStatus.VALID
    received = delivered(value_a(0.93))
    before = value_a(0.90) - received
    assert before == pytest.approx(0.60, abs=TOL)
    after = account(state, AccountType.CLAIM_ON_ESTATE, DEALER_A) - account(
        state, AccountType.LOSS_ALLOWANCE, DEALER_A
    )
    assert after == pytest.approx(RHO * before, abs=TOL)
    assert after == pytest.approx(0.24, abs=TOL)
    losses = [
        record.day(d).attribution[str(AttributionCategory.CREDIT_LOSS)] for d in range(TAU, T_X + 1)
    ]
    assert math.fsum(losses) == pytest.approx(-0.36, abs=TOL)
    assert losses[0] == pytest.approx(-0.36, abs=TOL)
    assert record.day(T_X).attribution[str(AttributionCategory.CREDIT_LOSS)] == pytest.approx(
        0.0, abs=TOL
    )


def test_the_notice_carries_the_close_out_dates() -> None:
    op = opened("plain")
    run = run_default(op, DefaultSchedule.from_days({DEALER_A: TAU}), path=walk(op, [0.93]))
    events = run.record.events
    assert events is not None
    given = [
        e
        for e in events
        if e.event == "notice" and e.detail.get("subject") == DEALER_DEFAULT_NOTICE
    ]
    assert [(e.day, e.position, e.source) for e in given] == [
        (TAU, EventPosition.DEFAULT_AND_TERMINATION, DEALER_DEFAULT)
    ]
    (record,) = run.component.close_out_records()
    assert parse_dealer_default_notice(dealer_default_notice(DEALER_A, record.dates)) == (
        DEALER_A,
        record.dates,
    )
    determined = [e for e in events if e.source == DEALER_DEFAULT and e.event == "dealer_default"]
    assert [(e.day, e.detail["valuation_day"]) for e in determined] == [(TAU, T_X)]


def test_identity_holds_after_every_position_and_attribution_closes() -> None:
    """The engine checks assets - liabilities = NAV, the free-cash identity, the balance
    floors and inventory conservation after every state-changing position; the path stays
    valid with no violation, and each day's attribution sums to its NAV change."""
    op = opened("plain")
    run = run_default(
        op,
        DefaultSchedule.from_days({DEALER_A: TAU}),
        path=walk(op, _path(1.045, 1.075)),
    )
    record = run.record
    assert record.status is PathStatus.VALID
    assert record.reconciliation_violations == 0
    assert record.reconciliation_checks > 30 * 6
    previous = op.state.nav_history()[0]
    for daily in record.daily:
        assert math.fsum(daily.attribution.values()) == pytest.approx(daily.nav - previous, abs=TOL)
        previous = daily.nav
