"""Uncommitted incremental borrowing: capacity under the lender cap, settlement against
collateral at the draws, the daily roll at the availability fraction, repayment and the
lender exposure limit.

Hand cases (plain setting unless stated, asserted to 1e-9):

* capacity: ``kappa x max(cap - repo principal, 0)``, cap ``40 + 20 = 60``; 20 at
  ``kappa = 1`` on the opening principal, less what was borrowed earlier at the decision.
* roll, reference setting: 4.00 borrowed on day 3 accrues ``4 (r_3 + 0.001) dt / 360`` at
  the open of day 4, due that day with nothing of principal at ``kappa = 1``; under tightened
  funding ``kappa = 0`` from day 5, so the whole 4.00 is due on day 5 with its interest.
* collateral: the pool's excess of ``45 x 0.95 - 40 = 2.75`` supports 2.75 of borrowing
  without new collateral; beyond it each 1.00 borrowed needs ``1 / (1 - h)`` of Treasuries.
"""

from __future__ import annotations

import math

import pytest
from funding_testing import (
    TOLERANCE,
    conditions,
    config_with,
    flat,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
)
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from test_funding_repo_support import lattice_conditions, pool_config, repo_id, run_repo

from marginbound.funding.actions import INCREMENTAL, borrow, repay
from marginbound.funding.collateral import repo_principal
from marginbound.funding.incremental import (
    INCREMENTAL_ACCRUED,
    INCREMENTAL_PRINCIPAL,
    borrowing_capacity,
    borrowing_entry,
    repayment_obligation,
    roll_obligation,
)
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.simulation import Action, ObligationKind, ObligationStatus, PathStatus

_DECISION = "the uncommitted capacity"


def test_capacity_is_the_availability_fraction_of_the_headroom_under_the_cap() -> None:
    config = plain_config()
    balances = {
        Account(AccountType.REPO_PRINCIPAL, "overnight"): 16.0,
        Account(AccountType.REPO_PRINCIPAL, "term_1"): 12.0,
        Account(AccountType.REPO_PRINCIPAL, "term_2"): 12.0,
        INCREMENTAL_PRINCIPAL: 5.0,
    }
    assert config.uncommitted_cap == 60.0
    assert borrowing_capacity(1.0, balances, config) == 15.0
    assert borrowing_capacity(0.5, balances, config) == 7.5
    assert borrowing_capacity(1.0, balances, config, 10.0) == 5.0
    assert borrowing_capacity(1.0, balances, config, 20.0) == 0.0
    assert borrowing_capacity(0.0, balances, config) == 0.0
    over = dict(balances) | {INCREMENTAL_PRINCIPAL: 25.0}
    assert borrowing_capacity(1.0, over, config) == 0.0


def test_roll_and_repayment_obligations_list_interest_before_principal() -> None:
    config = plain_config()
    balances = {INCREMENTAL_PRINCIPAL: 4.0, INCREMENTAL_ACCRUED: 0.01}
    rolled = roll_obligation(5, config, balances, 0.25)
    assert rolled is not None
    assert rolled.kind is ObligationKind.INCREMENTAL_BORROWING
    assert rolled.counterparty == config.repo.lender_id
    assert rolled.contract == INCREMENTAL
    assert [(leg.category, leg.debit, leg.amount) for leg in rolled.settlement] == [
        (EntryCategory.INCREMENTAL_INTEREST_PAID, INCREMENTAL_ACCRUED, 0.01),
        (EntryCategory.INCREMENTAL_PRINCIPAL_REPAID, INCREMENTAL_PRINCIPAL, 3.0),
    ]
    assert rolled.amount == pytest.approx(3.01)
    assert roll_obligation(5, config, {INCREMENTAL_PRINCIPAL: 4.0}, 1.0) is None
    repaid = repayment_obligation(5, config, 1.5, 2)
    assert repaid.identifier == repo_id(ObligationKind.INCREMENTAL_BORROWING, 5, "repay", "2")
    assert [leg.category for leg in repaid.settlement] == [
        EntryCategory.INCREMENTAL_PRINCIPAL_REPAID
    ]
    entry = borrowing_entry(3, 2.0)
    assert (entry.position, entry.category, entry.debit, entry.credit) == (
        EventPosition.DRAWS,
        EntryCategory.INCREMENTAL_BORROWING,
        FREE_CASH,
        INCREMENTAL_PRINCIPAL,
    )


def test_borrowing_settles_at_the_draws_against_its_collateral_within_the_capacity() -> None:
    opened = open_plain_funding()
    actions = {
        3: [
            borrow(15.0, [("T2", 15.0 / 0.95)]),
            borrow(6.0, [("T5", 6.0 / 0.95)]),
            borrow(5.0, [("T5", 5.0 / 0.95)]),
        ],
        4: [borrow(0.5, [("T5", 1.0)])],
    }
    result = run_repo(opened, conditions(), actions)
    assert result.record.status is PathStatus.VALID
    assert result.terms(3)["uncommitted_capacity"] == 20.0
    assert result.terms(3)["cap"] == 60.0
    assert result.accepted(3) == [True, False, True]
    assert _DECISION in result.reasons(3)[1] and "5.0" in result.reasons(3)[1]
    cash = result.entries(3, EventPosition.DRAWS, EntryCategory.INCREMENTAL_BORROWING)
    assert [entry.amount for entry in cash] == [15.0, 5.0]
    moves = [
        (record.line, record.position, record.source, record.destination)
        for record in opened.state.inventory.records
        if record.day == 3
    ]
    assert moves == [
        ("T2", EventPosition.DRAWS, FREE, REPO_POOL),
        ("T5", EventPosition.DRAWS, FREE, REPO_POOL),
    ]
    assert result.observation(4).free_cash == 30.0
    assert result.terms(4)["uncommitted_capacity"] == pytest.approx(0.0, abs=TOLERANCE)
    assert result.terms(4)["incremental_principal"] == 20.0
    assert result.accepted(4) == [False]


def test_no_availability_means_no_borrowing() -> None:
    result = run_repo(
        open_plain_funding(),
        conditions("complete_withdrawal"),
        {4: [borrow(1.0, [("T2", 2.0)])], 5: [borrow(1.0, [("T2", 2.0)])]},
    )
    assert result.accepted(4) == [True]
    assert result.accepted(5) == [False]
    assert result.terms(5)["uncommitted_capacity"] == 0.0
    assert "availability 0.0" in result.reasons(5)[0]


def test_incremental_borrowing_rolls_at_the_availability_fraction_with_its_interest() -> None:
    config = reference_config()
    opened = open_reference_funding()
    path = flat(opened)
    grid = opened.state.grid
    actions: dict[int, list[Action]] = {
        3: [borrow(4.0, [("T2", 4.5)])],
        4: [repay(INCREMENTAL, 5.0), repay(INCREMENTAL, 1.0)],
    }
    result = run_repo(opened, conditions("tightened", config), actions, path=path)
    assert result.record.status is PathStatus.VALID

    def interest(day: int, principal: float) -> float:
        days = (grid.date_of(day) - grid.date_of(day - 1)).days
        return principal * (path[day - 1].overnight_rate + 0.001) * days / 360.0

    day4 = result.obligation(repo_id(ObligationKind.INCREMENTAL_BORROWING, 4))
    assert day4.obligation.amount == pytest.approx(interest(4, 4.0), abs=TOLERANCE)
    assert [leg.category for leg in day4.obligation.settlement] == [
        EntryCategory.INCREMENTAL_INTEREST_PAID
    ]
    assert result.accepted(4) == [False, True]
    voluntary = result.obligation(repo_id(ObligationKind.INCREMENTAL_BORROWING, 4, "repay", "1"))
    assert voluntary.obligation.amount == 1.0
    assert voluntary.status is ObligationStatus.PAID
    day5 = result.obligation(repo_id(ObligationKind.INCREMENTAL_BORROWING, 5))
    assert day5.obligation.amount == pytest.approx(3.0 + interest(5, 3.0), abs=TOLERANCE)
    assert [leg.amount for leg in day5.obligation.settlement] == [
        pytest.approx(interest(5, 3.0), abs=TOLERANCE),
        3.0,
    ]
    assert day5.status is ObligationStatus.PAID
    assert opened.state.ledger.balance(INCREMENTAL_PRINCIPAL) == 0.0
    assert opened.state.ledger.balance(INCREMENTAL_ACCRUED) == 0.0
    assert not result.has_obligation(repo_id(ObligationKind.INCREMENTAL_BORROWING, 6))
    assert result.terms(6)["uncommitted_capacity"] == 0.0


def test_excess_collateral_in_the_pool_supports_borrowing() -> None:
    opened = open_plain_funding()
    result = run_repo(opened, conditions(), {2: [borrow(2.75), borrow(0.01)]})
    assert result.accepted(2) == [True, False]
    assert "does not cover it" in result.reasons(2)[1]
    test3 = result.coverage_test(3)
    assert test3["requirement"] == pytest.approx(42.75, abs=TOLERANCE)
    assert test3["deficit"] == pytest.approx(0.0, abs=TOLERANCE)
    assert result.record.status is PathStatus.VALID


def test_borrowing_into_a_pool_short_by_an_uncalled_amount_must_carry_its_own_collateral() -> None:
    config = pool_config(39.95 / 0.93 - 20.0)
    result = run_repo(
        open_plain_funding(config),
        lattice_conditions(config, haircut=0.07),
        {6: [borrow(1.0, [("T2", 1.0 / 0.93 - 0.01)]), borrow(1.0, [("T2", 1.0 / 0.93)])]},
    )
    assert result.coverage_test(6)["deficit"] == pytest.approx(0.05, abs=TOLERANCE)
    assert result.coverage_test(6)["called"] is False
    assert result.accepted(6) == [False, True]
    assert result.coverage_test(7)["deficit"] == pytest.approx(0.05, abs=TOLERANCE)


def test_borrowing_on_a_deficit_day_counts_the_cash_part_still_due() -> None:
    config = pool_config(22.2)
    opened = open_plain_funding(config)
    result = run_repo(
        opened,
        lattice_conditions(config, haircut=0.07),
        {6: [borrow(1.0), borrow(1.0, [("T2", 1.0 / 0.93)])]},
    )
    assert result.record.status is PathStatus.VALID
    assert result.accepted(6) == [False, True]
    assert result.terms(6)["excess"] == pytest.approx(0.0, abs=TOLERANCE)
    test7 = result.coverage_test(7)
    assert test7["called"] is False
    assert test7["deficit"] == pytest.approx(0.0, abs=TOLERANCE)


def test_borrowing_collateral_must_be_free_and_eligible() -> None:
    result = run_repo(
        open_plain_funding(),
        conditions(),
        {
            2: [
                borrow(5.0, [("EQ", 0.1)]),
                borrow(5.0, [("T2", 24.5)]),
                borrow(5.0, [("T2", 3.0), ("T10", 1.0)]),
            ]
        },
    )
    assert result.accepted(2) == [False, False, False]
    reasons = result.reasons(2)
    assert "not eligible" in reasons[0]
    assert "free" in reasons[1]
    assert "free" in reasons[2]


@given(
    requests=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=30), st.floats(min_value=0.01, max_value=25.0)
        ),
        min_size=1,
        max_size=8,
    ),
    availability=st.sampled_from([1.0, 0.0]),
)
@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_repo_principal_never_exceeds_the_lender_cap(
    requests: list[tuple[int, float]], availability: float
) -> None:
    config = plain_config()
    actions: dict[int, list[Action]] = {}
    for day, amount in requests:
        actions.setdefault(day, []).append(borrow(amount, [("T2", min(amount, 22.0) / 0.95)]))
    result = run_repo(
        open_plain_funding(), lattice_conditions(config, availability=availability), actions
    )
    assert result.record.status is PathStatus.VALID
    assert result.record.reconciliation_violations == 0
    borrowed: dict[int, float] = {}
    for record in result.record.actions:
        if record.accepted:
            accepted = record.action["amount"]
            assert isinstance(accepted, float)
            borrowed[record.day] = borrowed.get(record.day, 0.0) + accepted
    for observation in result.policy.observations:
        terms = observation.terms["repo"]
        principal, cap = terms["repo_principal"], terms["cap"]
        capacity = terms["uncommitted_capacity"]
        assert isinstance(principal, float) and isinstance(cap, float)
        assert isinstance(capacity, float)
        assert principal <= cap + TOLERANCE
        assert borrowed.get(observation.day, 0.0) <= capacity + TOLERANCE
        if observation.day >= 5 and availability == 0.0:
            assert capacity == 0.0
    total = math.fsum(borrowed.values())
    assert total <= 20.0 + TOLERANCE
    final = repo_principal(result.opened.state.ledger.balances(), config)
    assert final == pytest.approx(40.0 + (total if availability == 1.0 else 0.0), abs=TOLERANCE)


def test_opening_incremental_borrowing_counts_under_the_cap_and_rolls() -> None:
    config = config_with(plain_config(), {"uncommitted.opening_drawn": 2.0})
    result = run_repo(open_plain_funding(config), conditions("complete_withdrawal", config))
    assert result.terms(1)["incremental_principal"] == 2.0
    assert result.terms(1)["uncommitted_capacity"] == pytest.approx(18.0, abs=TOLERANCE)
    assert not result.has_obligation(repo_id(ObligationKind.INCREMENTAL_BORROWING, 4))
    due = result.obligation(repo_id(ObligationKind.INCREMENTAL_BORROWING, 5))
    assert due.obligation.amount == 2.0
    assert due.status is ObligationStatus.UNPAID
    failure = result.record.failure
    assert failure is not None
    assert failure.obligation == repo_id(ObligationKind.OVERNIGHT_REPO, 5, "overnight")


def test_a_zero_cap_headroom_leaves_no_capacity() -> None:
    config = config_with(plain_config(), {"uncommitted.cap_headroom": 0.0})
    result = run_repo(open_plain_funding(config), conditions("normal", config), {3: [borrow(0.5)]})
    assert result.terms(3)["cap"] == 40.0
    assert result.terms(3)["uncommitted_capacity"] == 0.0
    assert result.accepted(3) == [False]
