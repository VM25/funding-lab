"""Close-out arithmetic: the six hand-calculated cases, the split of a claim, its credit
loss and recovery, the independent amount held by the dealer, and the boundaries.

Every expected figure is a formula in the case's inputs, evaluated to 1e-9, and agrees with
the round figure of the case table.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from marginbound.counterparty.closeout import (
    CloseOutCase,
    CloseOutSettlement,
    check_recovery_rate,
    close_out_settlement,
    estate_claim,
    loss_allowance,
)
from marginbound.counterparty.types import RECOVERY_RATE, CounterpartyError

TOL = 1e-9
RHO = RECOVERY_RATE

Case = tuple[str, float, float, float, float, float, float, float, float]
"""(name, RC, R, Q, N, cash paid by the fund, loss RC, loss Q, recovery claim)."""
CASES: tuple[Case, ...] = (
    ("return of excess margin", 2.00, 2.60, 0.00, -0.60, 0.60, 0.00, 0.00, 0.00),
    ("under-collateralised claim", 2.00, 1.40, 0.00, 0.60, 0.00, 0.36, 0.00, 0.24),
    ("over-posted margin", -1.50, 0.00, 2.10, 0.60, 0.00, 0.00, 0.36, 0.24),
    ("fund payable", -1.50, 0.00, 0.90, -0.60, 0.60, 0.00, 0.00, 0.00),
    ("claim with margin posted", 2.00, 0.00, 0.50, 2.50, 0.00, 1.20, 0.30, 1.00),
    ("zero replacement cost, margin posted", 0.00, 0.00, 0.50, 0.50, 0.00, 0.00, 0.30, 0.20),
)


@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_the_six_worked_cases(case: Case) -> None:
    """N = RC - R + Q; a negative N is paid in full in cash; a positive N splits into the
    posted-collateral part min(Q, N) and the replacement-cost part N - min(Q, N), each with
    loss (1 - rho) and recovery rho."""
    _, rc, r, q, n_table, cash_table, loss_rc_table, loss_q_table, recovery_table = case
    result = close_out_settlement(rc, r, q, RHO)
    n = rc - r + q
    posted_part = min(q, max(n, 0.0))
    rc_part = max(n, 0.0) - posted_part
    assert result.settlement_amount == pytest.approx(n, abs=TOL)
    assert result.settlement_amount == pytest.approx(n_table, abs=TOL)
    assert result.fund_payment == pytest.approx(max(-n, 0.0), abs=TOL)
    assert result.fund_payment == pytest.approx(cash_table, abs=TOL)
    assert result.loss_replacement_cost == pytest.approx((1 - RHO) * rc_part, abs=TOL)
    assert result.loss_replacement_cost == pytest.approx(loss_rc_table, abs=TOL)
    assert result.loss_posted_collateral == pytest.approx((1 - RHO) * posted_part, abs=TOL)
    assert result.loss_posted_collateral == pytest.approx(loss_q_table, abs=TOL)
    assert result.recovery_claim == pytest.approx(RHO * max(n, 0.0), abs=TOL)
    assert result.recovery_claim == pytest.approx(recovery_table, abs=TOL)
    assert result.recovery_posted_collateral == pytest.approx(RHO * posted_part, abs=TOL)
    assert result.recovery_replacement_cost == pytest.approx(RHO * rc_part, abs=TOL)
    assert result.credit_loss == pytest.approx(
        result.loss_replacement_cost + result.loss_posted_collateral, abs=TOL
    )


def test_the_case_labels() -> None:
    labels = [close_out_settlement(c[1], c[2], c[3], RHO).case for c in CASES]
    assert labels == [
        CloseOutCase.RETURN_OF_EXCESS_MARGIN,
        CloseOutCase.UNSECURED_CLAIM,
        CloseOutCase.UNSECURED_CLAIM,
        CloseOutCase.FUND_PAYABLE,
        CloseOutCase.UNSECURED_CLAIM,
        CloseOutCase.UNSECURED_CLAIM,
    ]


def test_unpaid_amounts_enter_the_replacement_cost() -> None:
    """RC = V + U: interest owed to the fund raises the claim, interest it owes lowers it."""
    owed_to_fund = CloseOutSettlement(1.70, 0.03, 1.40, 0.0, RHO)
    assert owed_to_fund.replacement_cost == pytest.approx(1.73, abs=TOL)
    assert owed_to_fund.settlement_amount == pytest.approx(1.70 + 0.03 - 1.40, abs=TOL)
    owed_by_fund = CloseOutSettlement(1.70, -0.03, 1.40, 0.0, RHO)
    assert owed_by_fund.settlement_amount == pytest.approx(1.70 - 0.03 - 1.40, abs=TOL)


def test_a_settlement_amount_of_exactly_zero_is_owed_by_nobody() -> None:
    result = close_out_settlement(2.0, 2.0, 0.0, RHO)
    assert result.settlement_amount == 0.0
    assert result.case is CloseOutCase.RETURN_OF_EXCESS_MARGIN
    assert result.fund_payment == 0.0 and result.claim == 0.0
    assert result.credit_loss == 0.0 and result.recovery_claim == 0.0


@pytest.mark.parametrize("rho", [0.0, 1.0, 0.15, 0.55])
def test_recovery_boundaries(rho: float) -> None:
    """Recovery 0 loses the whole claim, recovery 1 none of it; the parts always add up."""
    result = close_out_settlement(2.0, 0.0, 0.5, rho)
    assert result.credit_loss == pytest.approx((1 - rho) * 2.5, abs=TOL)
    assert result.recovery_claim == pytest.approx(rho * 2.5, abs=TOL)
    assert result.credit_loss + result.recovery_claim == pytest.approx(result.claim, abs=TOL)
    payable = close_out_settlement(-1.5, 0.0, 0.9, rho)
    assert payable.credit_loss == 0.0 and payable.fund_payment == pytest.approx(0.6, abs=TOL)


def test_independent_amount_held_by_the_dealer_joins_the_claim_first() -> None:
    """Dealer-held I = 3.75: N' = N + I. RC = -1.5, Q = 0.9: N = -0.6, N' = 3.15, all of
    it independent amount. RC = 2.0, Q = 0.5, I = 1.0: N' = 3.5 split 1.0 / 0.5 / 2.0. A
    large negative RC leaves N' <= 0: the fund pays -N' and the amount is applied."""
    first = close_out_settlement(-1.5, 0.0, 0.9, RHO, independent_amount=3.75)
    assert first.settlement_amount == pytest.approx(-0.6, abs=TOL)
    assert first.branch_amount == pytest.approx(3.15, abs=TOL)
    assert first.independent_amount_claim == pytest.approx(3.15, abs=TOL)
    assert first.posted_collateral_claim == pytest.approx(0.0, abs=TOL)
    assert first.replacement_cost_claim == pytest.approx(0.0, abs=TOL)
    assert first.loss_independent_amount == pytest.approx((1 - RHO) * 3.15, abs=TOL)
    second = close_out_settlement(2.0, 0.0, 0.5, RHO, independent_amount=1.0)
    assert (
        second.independent_amount_claim,
        second.posted_collateral_claim,
        second.replacement_cost_claim,
    ) == pytest.approx((1.0, 0.5, 2.0), abs=TOL)
    assert second.recovery_independent_amount == pytest.approx(RHO * 1.0, abs=TOL)
    third = close_out_settlement(-5.0, 0.0, 0.5, RHO, independent_amount=3.75)
    assert third.branch_amount == pytest.approx(-0.75, abs=TOL)
    assert third.fund_payment == pytest.approx(0.75, abs=TOL)
    assert third.case is CloseOutCase.FUND_PAYABLE
    assert third.claim == 0.0


def test_estate_claim_and_allowance() -> None:
    assert estate_claim(2.0, 0.01, 1.4, 0.0) == pytest.approx(0.61, abs=TOL)
    assert estate_claim(-1.5, 0.0, 0.0, 0.9, 3.75) == pytest.approx(3.15, abs=TOL)
    assert loss_allowance(0.6, RHO) == pytest.approx(0.36, abs=TOL)
    assert loss_allowance(-0.6, RHO) == 0.0


@pytest.mark.parametrize(
    "arguments",
    [
        (float("nan"), 0.0, 0.0, RHO),
        (1.0, -0.1, 0.0, RHO),
        (1.0, 0.0, -0.1, RHO),
        (1.0, 0.0, 0.0, 1.5),
        (1.0, 0.0, 0.0, -0.1),
    ],
)
def test_invalid_inputs_are_refused(arguments: tuple[float, float, float, float]) -> None:
    with pytest.raises(CounterpartyError):
        close_out_settlement(*arguments)


def test_invalid_recovery_and_independent_amount() -> None:
    with pytest.raises(CounterpartyError):
        check_recovery_rate(float("inf"))
    with pytest.raises(CounterpartyError):
        close_out_settlement(1.0, 0.0, 0.0, RHO, independent_amount=-1.0)
    with pytest.raises(CounterpartyError):
        loss_allowance(float("nan"), RHO)


amounts = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False)
balances = st.floats(min_value=0.0, max_value=50.0, allow_nan=False)
rates = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)


@given(amounts, amounts, balances, balances, balances, rates)
def test_every_input_falls_in_exactly_one_case(
    value: float, unpaid: float, received: float, posted: float, ia: float, rho: float
) -> None:
    """The branch is on the sign of N' alone; the parts of a claim are non-negative and sum
    to it; loss and recovery sum to it; nothing is lost on an amount the fund owes."""
    result = CloseOutSettlement(value, unpaid, received, posted, rho, ia)
    n_prime = result.branch_amount
    assert (result.case is CloseOutCase.UNSECURED_CLAIM) == (n_prime > 0.0)
    assert result.claim * result.fund_payment == 0.0
    assert result.claim - result.fund_payment == pytest.approx(n_prime, abs=1e-9)
    parts = (
        result.independent_amount_claim,
        result.posted_collateral_claim,
        result.replacement_cost_claim,
    )
    assert all(part >= 0.0 for part in parts)
    assert sum(parts) == pytest.approx(result.claim, abs=1e-9)
    assert result.independent_amount_claim <= ia + 1e-12
    assert result.posted_collateral_claim <= posted + 1e-12
    assert result.credit_loss + result.recovery_claim == pytest.approx(result.claim, abs=1e-9)
    if n_prime <= 0.0:
        assert result.credit_loss == 0.0
