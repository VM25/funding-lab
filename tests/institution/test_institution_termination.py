"""Termination of a netting set: reclassification into the claim on a defaulted dealer's
estate with its loss allowance, or into the close-out balance of a termination without
default, and removal of the trades from valuation.

Plain setting: zero rates, so dealer A's netting set is worth ``-0.2 (S - 100)`` (a short
forward of 20 on an index at 100; the swaps are worth nothing on the flat zero curve) and
dealer B's ``-0.1 (S - 100)``. The six worked cases of the close-out accounting use
``rho_R = 0.40`` and ``U_k = 0``: replacement cost ``+2.00`` at index 90, ``-1.50`` at index
107.5 and ``0`` at 100, with the margin balances of each case.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

import pytest
from simulation_testing import DEALER_A, DEALER_B, flat, open_plain, open_reference

from marginbound.institution.accounts import FREE_CASH, Account, AccountType, AttributionCategory
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.positions import EventPosition
from marginbound.institution.postings import (
    NettingSetBalances,
    accrue_collateral_interest,
    estate_claim_change,
    estate_claim_to_payable,
    loss_allowance_change,
    termination_entries,
)
from marginbound.institution.reconciliation import reconcile
from marginbound.institution.revaluation import revalue
from marginbound.institution.state import (
    InstitutionState,
    StateError,
    TerminationBalance,
    estate_allowance,
)
from marginbound.margin.termination import close_out_balances, close_out_entries

TOLERANCE = 1e-9
RECOVERY = 0.40
OPEN_2 = EventPosition.DEFAULT_AND_TERMINATION


def interest(dealer: str) -> str:
    return f"variation_margin.{dealer}"


def balance(state: InstitutionState, kind: AccountType, key: str | None = None) -> float:
    return state.ledger.balance(Account(kind, key))


def prepared(
    index: float, received: float = 0.0, posted: float = 0.0, unpaid: float = 0.0
) -> OpenedInstitution:
    """Plain institution revalued at the day-1 close with the index at ``index``, with
    margin ``received`` from and ``posted`` to dealer A at the day-1 cash deadline and
    collateral interest ``unpaid`` (owed to the fund when positive) accrued at the day-2
    open."""
    opened = open_plain()
    state = opened.state
    market = dataclasses.replace(flat(opened)[1], equity_index=index)
    revalue(state, market, 1)
    entries: list[Entry] = []
    if received:
        entries.append(
            Entry(
                1,
                EventPosition.CASH_DEADLINE,
                EntryCategory.VARIATION_MARGIN_RECEIVED,
                FREE_CASH,
                Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A),
                received,
            )
        )
    if posted:
        entries.append(
            Entry(
                1,
                EventPosition.CASH_DEADLINE,
                EntryCategory.VARIATION_MARGIN_POSTED,
                Account(AccountType.VARIATION_MARGIN_POSTED, DEALER_A),
                FREE_CASH,
                posted,
            )
        )
    state.ledger.post_all(entries)
    if unpaid:
        state.ledger.post_all(
            accrue_collateral_interest(2, EventPosition.OPEN, interest(DEALER_A), unpaid)
        )
    return opened


def default_dealer_a(opened: OpenedInstitution, recovery: float = RECOVERY) -> None:
    opened.state.terminate_netting_set(
        DEALER_A,
        day=2,
        position=OPEN_2,
        interest_contract=interest(DEALER_A),
        into=TerminationBalance.ESTATE_CLAIM,
        recovery_rate=recovery,
    )


WORKED_CASES = (
    # index, replacement cost, R, Q, N
    pytest.param(90.0, 2.00, 2.60, 0.00, -0.60, id="return-of-excess-margin"),
    pytest.param(90.0, 2.00, 1.40, 0.00, 0.60, id="under-collateralised-claim"),
    pytest.param(107.5, -1.50, 0.00, 2.10, 0.60, id="over-posted-margin"),
    pytest.param(107.5, -1.50, 0.00, 0.90, -0.60, id="fund-payable"),
    pytest.param(90.0, 2.00, 0.00, 0.50, 2.50, id="claim-with-margin-posted"),
    pytest.param(100.0, 0.00, 0.00, 0.50, 0.50, id="zero-replacement-cost-margin-posted"),
)


@pytest.mark.parametrize(("index", "rc", "received", "posted", "amount"), WORKED_CASES)
def test_default_reclassifies_into_the_signed_estate_claim_with_its_allowance(
    index: float, rc: float, received: float, posted: float, amount: float
) -> None:
    opened = prepared(index, received, posted)
    state = opened.state
    value = state.netting_set_values()[DEALER_A]
    assert value == pytest.approx(rc, abs=TOLERANCE)
    nav_before = state.nav()
    cash_before = state.free_cash()
    termination = state.terminate_netting_set(
        DEALER_A,
        day=2,
        position=OPEN_2,
        interest_contract=interest(DEALER_A),
        into=TerminationBalance.ESTATE_CLAIM,
        recovery_rate=RECOVERY,
    )
    claim = value - received + posted
    assert claim == pytest.approx(amount, abs=TOLERANCE)
    assert termination.amount == pytest.approx(claim, abs=1e-12)
    assert balance(state, AccountType.CLAIM_ON_ESTATE, DEALER_A) == pytest.approx(claim, abs=1e-12)
    allowance = (1.0 - RECOVERY) * max(claim, 0.0)
    assert termination.allowance == pytest.approx(allowance, abs=1e-12)
    assert balance(state, AccountType.LOSS_ALLOWANCE, DEALER_A) == pytest.approx(
        allowance, abs=1e-12
    )
    net = claim - allowance
    assert net == pytest.approx(RECOVERY * amount if amount > 0 else amount, abs=TOLERANCE)
    for kind in (
        AccountType.DERIVATIVE_RECEIVABLE,
        AccountType.DERIVATIVE_PAYABLE,
        AccountType.VARIATION_MARGIN_RECEIVED,
        AccountType.VARIATION_MARGIN_POSTED,
    ):
        assert balance(state, kind, DEALER_A) == 0.0
    assert state.nav() == pytest.approx(nav_before - allowance, abs=TOLERANCE)
    assert state.ledger.attribution(2)[AttributionCategory.CREDIT_LOSS] == pytest.approx(
        -allowance, abs=TOLERANCE
    )
    assert state.free_cash() == cash_before
    assert DEALER_A not in state.portfolio.netting_sets
    assert DEALER_A not in state.netting_set_values()
    assert state.portfolio.netting_sets == (DEALER_B,)
    assert reconcile(state, state.market_state).passed


def test_the_under_collateralised_case_nets_to_the_recovery_claim_through_the_allowance() -> None:
    """Second worked case: before the default a receivable of 2.00 against a margin
    liability of 1.40 (net +0.60); after, a recovery claim of 0.24 carried as the claim
    of 0.60 less an allowance of 0.36; cumulative credit loss 0.36."""
    opened = prepared(90.0, received=1.40)
    state = opened.state
    receivable = balance(state, AccountType.DERIVATIVE_RECEIVABLE, DEALER_A)
    margin = balance(state, AccountType.VARIATION_MARGIN_RECEIVED, DEALER_A)
    assert receivable - margin == pytest.approx(0.60, abs=TOLERANCE)
    default_dealer_a(opened)
    claim = balance(state, AccountType.CLAIM_ON_ESTATE, DEALER_A)
    allowance = balance(state, AccountType.LOSS_ALLOWANCE, DEALER_A)
    assert (claim, allowance, claim - allowance) == pytest.approx((0.60, 0.36, 0.24), abs=1e-9)


def test_unpaid_collateral_interest_joins_the_claim() -> None:
    opened = prepared(90.0, posted=0.50, unpaid=0.003)
    state = opened.state
    termination = state.terminate_netting_set(
        DEALER_A,
        day=2,
        position=OPEN_2,
        interest_contract=interest(DEALER_A),
        into=TerminationBalance.ESTATE_CLAIM,
        recovery_rate=RECOVERY,
    )
    assert termination.balances.unpaid == pytest.approx(0.003, abs=1e-15)
    assert termination.amount == pytest.approx(2.0 + 0.003 + 0.5, abs=TOLERANCE)
    assert balance(state, AccountType.COLLATERAL_INTEREST_RECEIVABLE, interest(DEALER_A)) == 0.0
    payable = prepared(107.5, received=0.0, posted=0.0, unpaid=-0.002).state
    owed = payable.terminate_netting_set(
        DEALER_A,
        day=2,
        position=OPEN_2,
        interest_contract=interest(DEALER_A),
        into=TerminationBalance.ESTATE_CLAIM,
        recovery_rate=RECOVERY,
    )
    assert owed.amount == pytest.approx(-1.5 - 0.002, abs=TOLERANCE)
    assert owed.allowance == 0.0
    assert balance(payable, AccountType.COLLATERAL_INTEREST_PAYABLE, interest(DEALER_A)) == 0.0


@pytest.mark.parametrize("recovery", [0.0, 0.15, 0.55, 1.0])
def test_recovery_at_its_bounds(recovery: float) -> None:
    opened = prepared(90.0)
    default_dealer_a(opened, recovery)
    assert balance(opened.state, AccountType.LOSS_ALLOWANCE, DEALER_A) == pytest.approx(
        (1.0 - recovery) * 2.0, abs=TOLERANCE
    )
    assert estate_allowance(2.0, recovery) == pytest.approx((1.0 - recovery) * 2.0, abs=1e-15)
    assert estate_allowance(-1.0, recovery) == 0.0


def test_default_on_day_one_with_no_collateral_and_zero_value_posts_nothing() -> None:
    opened = open_plain()
    state = opened.state
    termination = state.terminate_netting_set(
        DEALER_B,
        day=1,
        position=OPEN_2,
        interest_contract=interest(DEALER_B),
        into=TerminationBalance.ESTATE_CLAIM,
        recovery_rate=RECOVERY,
    )
    assert termination.entries == ()
    assert termination.amount == 0.0
    assert state.portfolio.netting_sets == (DEALER_A,)
    assert len(termination.trades) == 2


def test_terminated_trades_leave_revaluation_and_are_kept_for_the_re_mark() -> None:
    opened = prepared(90.0, received=1.40)
    state = opened.state
    value_before = state.netting_set_values()[DEALER_A]
    default_dealer_a(opened)
    assert state.terminated_value(DEALER_A) == pytest.approx(value_before, abs=1e-12)
    later = dataclasses.replace(flat(open_plain())[2], equity_index=85.0)
    revaluation = revalue(state, later, 2)
    assert [item.dealer for item in revaluation.netting_sets] == [DEALER_B]
    assert balance(state, AccountType.DERIVATIVE_RECEIVABLE, DEALER_A) == 0.0
    v_a = state.terminated_value(DEALER_A)
    assert v_a == pytest.approx(-0.2 * (85.0 - 100.0), abs=TOLERANCE)
    assert state.netting_set_values()[DEALER_B] == pytest.approx(-0.1 * (85.0 - 100.0), abs=1e-9)
    change = v_a - value_before
    claim = balance(state, AccountType.CLAIM_ON_ESTATE, DEALER_A) + change
    allowance = estate_allowance(claim, RECOVERY)
    entries = (
        *estate_claim_change(2, EventPosition.CLOSE, DEALER_A, change),
        *loss_allowance_change(
            2,
            EventPosition.CLOSE,
            DEALER_A,
            allowance - balance(state, AccountType.LOSS_ALLOWANCE, DEALER_A),
        ),
    )
    nav = state.nav()
    state.ledger.post_all(entries)
    assert balance(state, AccountType.CLAIM_ON_ESTATE, DEALER_A) == pytest.approx(1.6, abs=1e-9)
    assert balance(state, AccountType.LOSS_ALLOWANCE, DEALER_A) == pytest.approx(0.96, abs=1e-9)
    assert state.nav() - nav == pytest.approx(change * RECOVERY, abs=1e-9)
    assert reconcile(state, state.market_state).passed
    assert dict(state.terminated_netting_sets()).keys() == {DEALER_A}


def test_a_claim_fixed_at_an_amount_owed_by_the_fund_becomes_the_close_out_payable() -> None:
    opened = prepared(90.0, received=2.60)
    state = opened.state
    default_dealer_a(opened)
    owed = -balance(state, AccountType.CLAIM_ON_ESTATE, DEALER_A)
    assert owed == pytest.approx(0.60, abs=TOLERANCE)
    nav = state.nav()
    state.ledger.post_all(estate_claim_to_payable(2, EventPosition.CLOSE, DEALER_A, owed))
    assert balance(state, AccountType.CLAIM_ON_ESTATE, DEALER_A) == pytest.approx(0.0, abs=1e-15)
    assert balance(state, AccountType.CLOSE_OUT_PAYABLE, DEALER_A) == pytest.approx(0.6, abs=1e-9)
    assert state.nav() == nav
    assert estate_claim_to_payable(2, EventPosition.CLOSE, DEALER_A, 0.0) == ()


@pytest.mark.parametrize(
    ("index", "received", "posted"),
    [(90.0, 2.60, 0.0), (90.0, 1.40, 0.0), (107.5, 0.0, 2.10), (107.5, 0.0, 0.90)],
)
def test_termination_without_default_matches_the_close_out_reclassification(
    index: float, received: float, posted: float
) -> None:
    opened = prepared(index, received, posted, unpaid=0.001)
    state = opened.state
    expected = close_out_entries(2, EventPosition.CLOSE, close_out_balances(state, DEALER_A))
    amount = close_out_balances(state, DEALER_A).amount
    nav = state.nav()
    termination = state.terminate_netting_set(
        DEALER_A,
        day=2,
        position=EventPosition.CLOSE,
        interest_contract=interest(DEALER_A),
        into=TerminationBalance.CLOSE_OUT,
    )
    assert termination.entries == expected
    assert termination.allowance == 0.0
    kind = AccountType.CLOSE_OUT_PAYABLE if amount <= 0 else AccountType.CLOSE_OUT_RECEIVABLE
    assert termination.account == Account(kind, DEALER_A)
    assert balance(state, kind, DEALER_A) == pytest.approx(abs(amount), abs=1e-12)
    assert state.nav() == pytest.approx(nav, abs=1e-12)
    assert DEALER_A not in state.portfolio.netting_sets


def test_terminating_one_dealer_leaves_the_other_untouched() -> None:
    opened = prepared(90.0, received=1.40)
    state = opened.state
    before = {
        kind: balance(state, kind, DEALER_B)
        for kind in (AccountType.DERIVATIVE_RECEIVABLE, AccountType.DERIVATIVE_PAYABLE)
    }
    value_b = state.netting_set_values()[DEALER_B]
    trades_b = state.portfolio.netting_set_trades(DEALER_B)
    default_dealer_a(opened)
    assert state.netting_set_values()[DEALER_B] == value_b
    assert state.portfolio.netting_set_trades(DEALER_B) == trades_b
    for kind, amount in before.items():
        assert balance(state, kind, DEALER_B) == amount


def test_reference_setting_termination_reconciles() -> None:
    opened = open_reference()
    state = opened.state
    revalue(state, dataclasses.replace(flat(opened)[1], equity_index=96.0), 1)
    value = state.netting_set_values()[DEALER_B]
    termination = state.terminate_netting_set(
        DEALER_B,
        day=2,
        position=OPEN_2,
        interest_contract=interest(DEALER_B),
        into=TerminationBalance.ESTATE_CLAIM,
        recovery_rate=RECOVERY,
    )
    assert termination.amount == pytest.approx(value, abs=1e-12)
    assert termination.allowance == pytest.approx(0.6 * max(value, 0.0), abs=1e-12)
    assert math.isfinite(state.terminated_value(DEALER_B))
    assert reconcile(state, state.market_state).passed


def test_invalid_terminations_are_refused_and_leave_the_state_unchanged() -> None:
    opened = prepared(90.0, received=1.40)
    state = opened.state
    entries = len(state.ledger.entries)

    def attempt(into: TerminationBalance, recovery: float | None) -> None:
        state.terminate_netting_set(
            DEALER_A,
            day=2,
            position=OPEN_2,
            interest_contract=interest(DEALER_A),
            into=into,
            recovery_rate=recovery,
        )

    for into, recovery in (
        (TerminationBalance.ESTATE_CLAIM, None),
        (TerminationBalance.CLOSE_OUT, 0.4),
        (TerminationBalance.ESTATE_CLAIM, 1.5),
        (TerminationBalance.ESTATE_CLAIM, math.nan),
    ):
        with pytest.raises(StateError):
            attempt(into, recovery)
    with pytest.raises(StateError):
        state.terminate_netting_set(
            DEALER_A,
            day=0,
            position=EventPosition.OPEN,
            interest_contract=interest(DEALER_A),
            into=TerminationBalance.ESTATE_CLAIM,
            recovery_rate=RECOVERY,
        )
    with pytest.raises(StateError):
        state.terminate_netting_set(
            "dealer_c",
            day=2,
            position=OPEN_2,
            interest_contract=interest("dealer_c"),
            into=TerminationBalance.ESTATE_CLAIM,
            recovery_rate=RECOVERY,
        )
    assert len(state.ledger.entries) == entries
    assert DEALER_A in state.portfolio.netting_sets
    default_dealer_a(opened)
    with pytest.raises(StateError):
        default_dealer_a(opened)
    with pytest.raises(StateError):
        state.terminated_value(DEALER_B)


def test_termination_entries_refuse_a_foreign_target() -> None:
    balances = NettingSetBalances(DEALER_A, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, "c")
    with pytest.raises(ValueError, match="termination balance"):
        termination_entries(2, OPEN_2, balances, Account(AccountType.CLAIM_ON_ESTATE, DEALER_B))
    with pytest.raises(ValueError, match="termination balance"):
        termination_entries(2, OPEN_2, balances, Account(AccountType.SECURITIES, DEALER_A))
    with pytest.raises(ValueError):
        NettingSetBalances(DEALER_A, 1.0, 1.0, 0.0, -0.1, 0.0, 0.0, 0.0, "c")
