"""Repo tranches, interest, rollover, term maturity and renewal, cash margin, releases and
substitution on the event engine.

Hand cases (expected values as formulae in the inputs, asserted to 1e-9):

* repo interest, reference setting: interest accrued at the open of day ``t`` on principal
  ``P`` is ``P (r_{t-1} + s) (d_t - d_{t-1}) / 360``; across the four calendar days from
  Friday 16 January to Tuesday 20 January 2026 the factor is ``4 / 360``. A renewed term
  tranche accrues at the renewal spread from its first maturity.
* complete withdrawal of overnight funding, plain setting: rollover 0 on day 5 with no
  uncommitted availability; 16.00 due at the secured-funding payments against 10.00 of free
  cash with no standby facility: failure with exactly 6.00 unmet. Reference setting: unmet
  ``16 + I_5 - (10 - I_1 - ... - I_4) = 6 + sum_{t<=5} 16 (r_{t-1} + 0.001) dt / 360``.
* term non-renewal, plain setting: 12.00 due on day 10 against 10.00: 2.00 unmet.
* cash margin, plain setting: a pool of 22.2 T5 and 20 T10 at a 7% haircut from day 6 is
  short by ``40 - 42.2 x 0.93 = 0.754``, paid in cash; the cash counts at 100%, is released
  only as excess and on request, returned with a repayment, and in full once every repo
  debt is repaid.
* coverage deficit in two forms, plain setting: 0.5 of T2 elected against that deficit is
  ``0.5 x 0.93 = 0.465`` judged at the securities top-ups, the remainder ``0.289`` in cash
  at the cash deadline.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
from funding_testing import (
    LENDER,
    TOLERANCE,
    conditions,
    config_with,
    flat,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
)
from test_funding_repo_support import (
    lattice_conditions,
    pool_config,
    repo_id,
    run_repo,
)

from marginbound.funding.actions import (
    INCREMENTAL,
    REPO_CASH_MARGIN_CONTRACT,
    borrow,
    pledge,
    release,
    repay,
    substitute,
)
from marginbound.funding.coverage import RepoConfigurationError
from marginbound.funding.repo import (
    CASH_MARGIN_ACCOUNT,
    CASH_MARGIN_INTEREST_ACCOUNT,
    RepoComponent,
)
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition, Moment
from marginbound.simulation import Action, ObligationKind, ObligationStatus, PathStatus

OVERNIGHT = "overnight"
TERM_1 = "term_1"
TERM_2 = "term_2"


def _accrued(contract: str) -> Account:
    return Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, contract)


def _principal(tranche: str) -> Account:
    return Account(AccountType.REPO_PRINCIPAL, tranche)


# Interest -------------------------------------------------------------------------------


def test_repo_interest_accrues_act_360_across_the_four_day_gap_before_day_12() -> None:
    config = config_with(reference_config(), {"repo.renewal_spread": 0.002})
    opened = open_reference_funding(config)
    path = flat(opened)
    grid = opened.state.grid
    result = run_repo(opened, conditions("normal", config), path=path)
    assert result.record.status is PathStatus.VALID

    def factor(day: int) -> float:
        return (grid.date_of(day) - grid.date_of(day - 1)).days / 360.0

    assert (grid.date_of(12) - grid.date_of(11)).days == 4
    rate = path[11].overnight_rate
    accruals = {
        entry.credit.key: entry.amount
        for entry in result.entries(12, EventPosition.OPEN, EntryCategory.ACCRUAL)
    }
    assert accruals[OVERNIGHT] == pytest.approx(16.0 * (rate + 0.001) * 4 / 360, abs=TOLERANCE)
    assert accruals[TERM_1] == pytest.approx(12.0 * (rate + 0.002) * 4 / 360, abs=TOLERANCE)
    assert accruals[TERM_2] == pytest.approx(12.0 * (rate + 0.0015) * 4 / 360, abs=TOLERANCE)
    overnight = result.obligation(repo_id(ObligationKind.OVERNIGHT_REPO, 12, OVERNIGHT))
    assert overnight.obligation.amount == pytest.approx(accruals[OVERNIGHT], abs=TOLERANCE)
    assert overnight.status is ObligationStatus.PAID

    def term_interest(first: int, last: int, spread: float) -> float:
        return math.fsum(
            12.0 * (path[day - 1].overnight_rate + spread) * factor(day)
            for day in range(first, last + 1)
        )

    expected = {
        (TERM_1, 10): term_interest(1, 10, 0.0015),
        (TERM_1, 20): term_interest(11, 20, 0.002),
        (TERM_2, 20): term_interest(1, 20, 0.0015),
        (TERM_1, 30): term_interest(21, 30, 0.002),
        (TERM_2, 30): term_interest(21, 30, 0.002),
    }
    for (tranche, day), interest in expected.items():
        record = result.obligation(repo_id(ObligationKind.TERM_REPO, day, tranche))
        legs = record.obligation.settlement
        assert [leg.category for leg in legs] == [EntryCategory.REPO_INTEREST_PAID]
        assert record.obligation.amount == pytest.approx(interest, abs=TOLERANCE)
        assert record.status is ObligationStatus.PAID
    balances = opened.state.ledger.balances()
    for tranche in (TERM_1, TERM_2):
        assert balances.get(_principal(tranche), 0.0) == 12.0
        assert balances.get(_accrued(tranche), 0.0) == 0.0
    overnight_paid = math.fsum(
        entry.amount
        for entry in opened.state.ledger.entries
        if entry.category is EntryCategory.REPO_INTEREST_PAID and entry.contract == OVERNIGHT
    )
    assert overnight_paid == pytest.approx(
        math.fsum(
            16.0 * (path[day - 1].overnight_rate + 0.001) * factor(day) for day in range(1, 31)
        ),
        abs=TOLERANCE,
    )


def test_repo_interest_is_listed_before_principal_in_every_obligation() -> None:
    config = plain_config()
    result = run_repo(open_plain_funding(), lattice_conditions(config, renewal=False))
    record = result.obligation(repo_id(ObligationKind.TERM_REPO, 10, TERM_1))
    assert [leg.category for leg in record.obligation.settlement] == [
        EntryCategory.REPO_PRINCIPAL_REPAID
    ]
    reference = reference_config()
    opened = open_reference_funding()
    run_ = run_repo(opened, lattice_conditions(reference, renewal=False))
    legs = run_.obligation(repo_id(ObligationKind.TERM_REPO, 10, TERM_1)).obligation.settlement
    assert [leg.category for leg in legs] == [
        EntryCategory.REPO_INTEREST_PAID,
        EntryCategory.REPO_PRINCIPAL_REPAID,
    ]
    assert [leg.debit for leg in legs] == [_accrued(TERM_1), _principal(TERM_1)]


# Overnight rollover and withdrawal -------------------------------------------------------


def test_complete_withdrawal_of_overnight_funding_fails_with_six_unmet_without_standby() -> None:
    result = run_repo(open_plain_funding(), conditions("complete_withdrawal"))
    failure = result.record.failure
    assert result.record.status is PathStatus.LIQUIDITY_FAILURE
    assert failure is not None
    assert (failure.day, failure.position) == (5, EventPosition.SECURED_FUNDING_PAYMENTS)
    assert failure.obligation == repo_id(ObligationKind.OVERNIGHT_REPO, 5, OVERNIGHT)
    assert failure.counterparty == LENDER
    assert failure.amount == pytest.approx(16.0, abs=TOLERANCE)
    assert failure.free_cash == pytest.approx(10.0, abs=TOLERANCE)
    assert failure.unmet_amount == pytest.approx(6.0, abs=TOLERANCE)
    assert result.record.survival_days == 5


def test_complete_withdrawal_unmet_amount_is_a_formula_in_the_overnight_rate() -> None:
    config = reference_config()
    opened = open_reference_funding()
    path = flat(opened)
    grid = opened.state.grid
    result = run_repo(opened, conditions("complete_withdrawal", config), path=path)
    interest = [
        16.0
        * (path[day - 1].overnight_rate + 0.001)
        * (grid.date_of(day) - grid.date_of(day - 1)).days
        / 360.0
        for day in range(1, 6)
    ]
    failure = result.record.failure
    assert failure is not None and failure.day == 5
    assert failure.amount == pytest.approx(16.0 + interest[-1], abs=TOLERANCE)
    assert failure.free_cash == pytest.approx(10.0 - math.fsum(interest[:-1]), abs=TOLERANCE)
    assert failure.unmet_amount == pytest.approx(6.0 + math.fsum(interest), abs=TOLERANCE)


def test_withdrawal_with_uncommitted_availability_is_met_by_borrowing_under_the_cap() -> None:
    config = plain_config()
    funding = lattice_conditions(config, rollover=0.0, availability=1.0)
    opened = open_plain_funding()
    collateral = 16.0 / 0.95
    result = run_repo(opened, funding, {5: [borrow(16.0, [("T2", collateral)])]})
    assert result.record.status is PathStatus.VALID
    assert result.accepted(5) == [True]
    terms = result.terms(5)
    assert terms["uncommitted_capacity"] == pytest.approx(20.0, abs=TOLERANCE)
    assert terms["overnight_principal_due"] == pytest.approx(16.0, abs=TOLERANCE)
    paid = result.obligation(repo_id(ObligationKind.OVERNIGHT_REPO, 5, OVERNIGHT))
    assert paid.status is ObligationStatus.PAID
    state = opened.state
    assert state.free_cash() == pytest.approx(10.0, abs=TOLERANCE)
    assert state.ledger.balance(_principal(OVERNIGHT)) == 0.0
    assert state.ledger.balance(Account(AccountType.INCREMENTAL_BORROWING)) == 16.0
    assert state.inventory.at("T2", REPO_POOL) == pytest.approx(collateral, abs=TOLERANCE)


def test_partial_rollover_and_repayment_of_the_rolled_part() -> None:
    funding = conditions("tightened")
    actions = {5: [repay(OVERNIGHT, 9.0), repay(OVERNIGHT, 2.0), repay(OVERNIGHT, 6.5)]}
    opened = open_plain_funding()
    result = run_repo(opened, funding, actions)
    assert result.record.status is PathStatus.VALID
    assert result.accepted(5) == [False, True, False]
    reasons = result.reasons(5)
    assert "the lender rolls today" in reasons[0] and "8.0" in reasons[0]
    assert "6.0" in reasons[2]
    due = result.obligation(repo_id(ObligationKind.OVERNIGHT_REPO, 5, OVERNIGHT))
    assert due.obligation.amount == pytest.approx(8.0, abs=TOLERANCE)
    voluntary = result.obligation(
        repo_id(ObligationKind.OVERNIGHT_REPO, 5, OVERNIGHT, "repay", "1")
    )
    assert voluntary.obligation.amount == 2.0
    assert voluntary.status is ObligationStatus.PAID
    assert opened.state.ledger.balance(_principal(OVERNIGHT)) == pytest.approx(6.0, abs=TOLERANCE)
    assert opened.state.free_cash() == pytest.approx(0.0, abs=TOLERANCE)
    assert not result.has_obligation(repo_id(ObligationKind.OVERNIGHT_REPO, 6, OVERNIGHT))


def test_term_tranches_cannot_be_prepaid_and_unknown_facilities_are_rejected() -> None:
    result = run_repo(
        open_plain_funding(),
        conditions(),
        {3: [repay(TERM_1, 1.0), repay("bridge", 1.0), repay(INCREMENTAL, 1.0)]},
    )
    assert result.accepted(3) == [False, False, False]
    reasons = result.reasons(3)
    assert "cannot be prepaid" in reasons[0]
    assert "no repo facility" in reasons[1]
    assert "the lender rolls today" in reasons[2]


# Term maturity and renewal ---------------------------------------------------------------


@pytest.mark.parametrize("notice_days", [0, 1, 2])
def test_term_tranche_not_renewed_is_due_in_full_at_maturity(notice_days: int) -> None:
    funding = lattice_conditions(plain_config(), renewal=False, renewal_notice_days=notice_days)
    assert funding.maturity(TERM_1, 10) is not None
    result = run_repo(open_plain_funding(), funding)
    failure = result.record.failure
    assert failure is not None
    assert (failure.day, failure.obligation) == (10, repo_id(ObligationKind.TERM_REPO, 10, TERM_1))
    assert failure.amount == 12.0
    assert failure.unmet_amount == pytest.approx(2.0, abs=TOLERANCE)


def test_term_maturity_not_renewed_is_met_by_incremental_borrowing() -> None:
    funding = lattice_conditions(plain_config(), renewal=False)
    actions = {
        10: [borrow(2.0, [("T2", 2.0 / 0.95)])],
        20: [borrow(12.0, [("T2", 12.0 / 0.95)])],
    }
    opened = open_plain_funding()
    result = run_repo(opened, funding, actions)
    assert result.record.status is PathStatus.VALID
    assert result.terms(20)["uncommitted_capacity"] == pytest.approx(30.0, abs=TOLERANCE)
    balances = opened.state.ledger.balances()
    assert balances.get(_principal(TERM_1), 0.0) == 0.0
    assert balances.get(_principal(TERM_2), 0.0) == 0.0
    assert balances[Account(AccountType.INCREMENTAL_BORROWING)] == pytest.approx(14.0)
    assert opened.state.free_cash() == pytest.approx(0.0, abs=TOLERANCE)
    assert not result.has_obligation(repo_id(ObligationKind.TERM_REPO, 30, TERM_1))


# Cash margin -----------------------------------------------------------------------------

DEFICIT = 40.0 - 42.2 * 0.93


def test_cash_margin_is_held_counted_at_par_and_released_only_as_excess_on_request() -> None:
    config = pool_config(22.2)
    funding = lattice_conditions(config, haircut=0.07)
    opened = open_plain_funding(config)
    actions: dict[int, list[Action]] = {
        7: [release(REPO_POOL, cash=DEFICIT)],
        8: [pledge(REPO_POOL, [("T2", 1.0)])],
        9: [release(REPO_POOL, cash=DEFICIT)],
    }
    result = run_repo(opened, funding, actions)
    assert result.record.status is PathStatus.VALID
    cash = result.obligation(repo_id(ObligationKind.REPO_DEFICIT_CASH, 6))
    assert cash.obligation.amount == pytest.approx(DEFICIT, abs=TOLERANCE)
    assert cash.resolved == Moment(6, EventPosition.CASH_DEADLINE)
    assert cash.status is ObligationStatus.PAID
    assert result.observation(7).balance(CASH_MARGIN_ACCOUNT) == pytest.approx(DEFICIT)
    assert result.observation(7).free_cash == pytest.approx(10.0 - DEFICIT, abs=TOLERANCE)
    test7 = result.coverage_test(7)
    assert test7["called"] is False
    assert test7["collateral"] == pytest.approx(40.0, abs=TOLERANCE)
    assert result.terms(7)["cash_margin"] == pytest.approx(DEFICIT, abs=TOLERANCE)
    assert result.terms(7)["excess"] == pytest.approx(0.0, abs=TOLERANCE)
    assert result.accepted(7) == [False]
    assert "exceeds the excess" in result.reasons(7)[0]
    assert result.accepted(8) == [True]
    assert result.terms(9)["excess"] == pytest.approx(0.93, abs=TOLERANCE)
    assert result.accepted(9) == [True]
    returned = result.entries(
        10, EventPosition.SECURITIES_INFLOWS, EntryCategory.CASH_MARGIN_RETURNED
    )
    assert [entry.amount for entry in returned] == [pytest.approx(DEFICIT, abs=TOLERANCE)]
    assert result.observation(10).balance(CASH_MARGIN_ACCOUNT) == pytest.approx(DEFICIT)
    assert result.observation(11).balance(CASH_MARGIN_ACCOUNT) == pytest.approx(0.0, abs=1e-12)
    assert opened.state.free_cash() == pytest.approx(10.0, abs=TOLERANCE)
    assert all(day.nav == pytest.approx(100.0, abs=TOLERANCE) for day in result.record.daily)


def test_cash_margin_is_returned_with_the_repayment_that_creates_the_excess() -> None:
    config = pool_config(22.2)
    funding = lattice_conditions(config, haircut=0.07)
    opened = open_plain_funding(config)
    actions = {
        8: [
            repay(OVERNIGHT, 0.5, release_cash=DEFICIT),
            repay(OVERNIGHT, 1.0, release_cash=DEFICIT),
        ]
    }
    result = run_repo(opened, funding, actions)
    assert result.record.status is PathStatus.VALID
    assert result.accepted(8) == [False, True]
    assert "the repayment creates" in result.reasons(8)[0]
    returned = result.entries(
        9, EventPosition.SECURITIES_INFLOWS, EntryCategory.CASH_MARGIN_RETURNED
    )
    assert sum(entry.amount for entry in returned) == pytest.approx(DEFICIT, abs=TOLERANCE)
    assert result.observation(9).free_cash == pytest.approx(9.0 - DEFICIT, abs=TOLERANCE)
    assert result.observation(10).free_cash == pytest.approx(9.0, abs=TOLERANCE)
    assert opened.state.ledger.balance(_principal(OVERNIGHT)) == pytest.approx(15.0)


def test_cash_margin_is_returned_in_full_once_every_repo_debt_is_repaid() -> None:
    config = config_with(
        plain_config(),
        {
            "repo.tranches.0.principal": 9.0,
            "repo.tranches.1.principal": 0.0,
            "repo.tranches.2.principal": 0.0,
            "inventory.3.market_value": 30.4,
            "inventory.4.market_value": 9.6,
            "inventory.5.location": "free",
        },
    )
    funding = lattice_conditions(config, haircut=0.10)
    opened = open_plain_funding(config)
    deficit = 9.0 - 9.6 * 0.90
    actions: dict[int, list[Action]] = {
        7: [repay(OVERNIGHT, 9.0)],
        8: [release(REPO_POOL, [("T5", 9.6)])],
    }
    result = run_repo(opened, funding, actions)
    assert result.record.status is PathStatus.VALID
    paid = result.obligation(repo_id(ObligationKind.REPO_DEFICIT_CASH, 6))
    assert paid.obligation.amount == pytest.approx(deficit, abs=TOLERANCE)
    assert result.accepted(7) == [True]
    returned = result.entries(
        8, EventPosition.SECURITIES_INFLOWS, EntryCategory.CASH_MARGIN_RETURNED
    )
    assert [entry.amount for entry in returned] == [pytest.approx(deficit, abs=TOLERANCE)]
    assert result.observation(8).free_cash == pytest.approx(1.0 - deficit, abs=TOLERANCE)
    assert result.observation(9).free_cash == pytest.approx(1.0, abs=TOLERANCE)
    assert result.terms(8)["excess"] == pytest.approx(9.6 * 0.9, abs=TOLERANCE)
    assert result.accepted(8) == [True]
    assert result.observation(9).quantity("T5", FREE) == pytest.approx(40.0)
    assert opened.state.ledger.balance(CASH_MARGIN_ACCOUNT) == 0.0


def test_cash_margin_interest_is_netted_against_overnight_interest_and_the_excess_paid() -> None:
    config = config_with(
        reference_config(),
        {
            "repo.tranches.0.principal": 4.0,
            "inventory.3.market_value": 30.0,
            "inventory.4.market_value": 10.0,
        },
    )
    funding = lattice_conditions(config, haircut=0.10)
    opened = open_reference_funding(config)
    path = flat(opened)
    grid = opened.state.grid
    result = run_repo(opened, funding, {7: [repay(OVERNIGHT, 4.0)]}, path=path)
    assert result.record.status is PathStatus.VALID
    margin = result.obligation(repo_id(ObligationKind.REPO_DEFICIT_CASH, 6)).obligation.amount
    assert margin > 0.5
    assert result.observation(7).balance(CASH_MARGIN_ACCOUNT) == margin

    def factor(day: int) -> float:
        return (grid.date_of(day) - grid.date_of(day - 1)).days / 360.0

    earned_7 = margin * path[6].overnight_rate * factor(7)
    overnight_7 = 4.0 * (path[6].overnight_rate + 0.001) * factor(7)
    netted = result.entries(7, EventPosition.NOTIFICATIONS, EntryCategory.NON_CASH_SETTLEMENT)
    assert [entry.amount for entry in netted] == [pytest.approx(earned_7, abs=TOLERANCE)]
    assert netted[0].debit == _accrued(OVERNIGHT)
    assert netted[0].credit == CASH_MARGIN_INTEREST_ACCOUNT
    due_7 = result.obligation(repo_id(ObligationKind.OVERNIGHT_REPO, 7, OVERNIGHT)).obligation
    assert due_7.amount == pytest.approx(overnight_7 - earned_7, abs=TOLERANCE)
    assert [leg.category for leg in due_7.settlement] == [EntryCategory.REPO_INTEREST_PAID]
    earned_8 = margin * path[7].overnight_rate * factor(8)
    assert not result.has_obligation(repo_id(ObligationKind.OVERNIGHT_REPO, 8, OVERNIGHT))
    assert not result.entries(8, EventPosition.NOTIFICATIONS, EntryCategory.NON_CASH_SETTLEMENT)
    assert result.repo.export_state()["interest_payments"] == [
        {
            "origin_day": 30,
            "pay_day": 31,
            "amount": pytest.approx(margin * path[29].overnight_rate * factor(30), abs=TOLERANCE),
            "reason": "cash margin interest",
        }
    ]
    paid = result.entries(
        9, EventPosition.SECURITIES_INFLOWS, EntryCategory.COLLATERAL_INTEREST_RECEIVED
    )
    assert [entry.amount for entry in paid] == [pytest.approx(earned_8, abs=TOLERANCE)]
    assert paid[0].contract == REPO_CASH_MARGIN_CONTRACT
    earned_9 = margin * path[8].overnight_rate * factor(9)
    assert result.observation(9).balance(CASH_MARGIN_INTEREST_ACCOUNT) == pytest.approx(
        earned_8 + earned_9, abs=TOLERANCE
    )


# Two-form deficit -------------------------------------------------------------------------


def test_coverage_deficit_met_partly_in_securities_and_partly_in_cash() -> None:
    config = pool_config(22.2)
    opened = open_plain_funding(config)
    result = run_repo(
        opened, lattice_conditions(config, haircut=0.07), {6: [pledge(REPO_POOL, [("T2", 0.5)])]}
    )
    assert result.record.status is PathStatus.VALID
    top_up = result.obligation(repo_id(ObligationKind.REPO_POOL_TOP_UP, 6, "1"))
    assert top_up.obligation.amount == pytest.approx(0.465, abs=TOLERANCE)
    assert top_up.resolved == Moment(6, EventPosition.SECURITIES_TOP_UPS)
    assert top_up.status is ObligationStatus.PAID
    cash = result.obligation(repo_id(ObligationKind.REPO_DEFICIT_CASH, 6))
    assert cash.original_amount == pytest.approx(DEFICIT, abs=TOLERANCE)
    assert cash.obligation.amount == pytest.approx(DEFICIT - 0.465, abs=TOLERANCE)
    assert cash.resolved == Moment(6, EventPosition.CASH_DEADLINE)
    assert cash.status is ObligationStatus.PAID
    assert result.observation(7).quantity("T2", REPO_POOL) == pytest.approx(0.5)
    assert result.observation(7).balance(CASH_MARGIN_ACCOUNT) == pytest.approx(
        DEFICIT - 0.465, abs=TOLERANCE
    )
    assert result.coverage_test(7)["deficit"] == pytest.approx(0.0, abs=TOLERANCE)


def test_each_part_of_a_deficit_is_judged_at_its_own_position() -> None:
    config = pool_config(22.2)
    opened = open_plain_funding(config)
    actions = {6: [pledge(REPO_POOL, [("T2", 0.5)]), repay(OVERNIGHT, 9.9)]}
    result = run_repo(opened, lattice_conditions(config, haircut=0.07), actions)
    failure = result.record.failure
    assert failure is not None
    assert (failure.day, failure.position) == (6, EventPosition.CASH_DEADLINE)
    assert failure.obligation == repo_id(ObligationKind.REPO_DEFICIT_CASH, 6)
    assert failure.unmet_amount == pytest.approx(DEFICIT - 0.465 - 0.1, abs=TOLERANCE)
    top_up = result.obligation(repo_id(ObligationKind.REPO_POOL_TOP_UP, 6, "1"))
    assert top_up.status is ObligationStatus.PAID
    assert opened.state.inventory.at("T2", REPO_POOL) == pytest.approx(0.5)


def test_successive_pledges_elect_what_remains_of_the_deficit() -> None:
    config = pool_config(22.2)
    opened = open_plain_funding(config)
    actions = {
        6: [
            pledge(REPO_POOL, [("T2", 0.5)]),
            pledge(REPO_POOL, [("T2", 10.0)]),
            pledge(REPO_POOL, [("T2", 1.0)]),
        ]
    }
    result = run_repo(opened, lattice_conditions(config, haircut=0.07), actions)
    assert result.record.status is PathStatus.VALID
    assert result.accepted(6) == [True, True, True]
    second = result.obligation(repo_id(ObligationKind.REPO_POOL_TOP_UP, 6, "2"))
    assert second.obligation.amount == pytest.approx(DEFICIT - 0.465, abs=TOLERANCE)
    assert second.status is ObligationStatus.PAID
    cash = result.obligation(repo_id(ObligationKind.REPO_DEFICIT_CASH, 6))
    assert cash.discharged and cash.status is ObligationStatus.PAID
    assert not result.has_obligation(repo_id(ObligationKind.REPO_POOL_TOP_UP, 6, "3"))
    moves = [
        (record.position, record.quantity)
        for record in opened.state.inventory.records
        if record.day == 6 and record.line == "T2"
    ]
    assert moves == [
        (EventPosition.DRAWS, 1.0),
        (EventPosition.SECURITIES_TOP_UPS, 0.5),
        (EventPosition.SECURITIES_TOP_UPS, 10.0),
    ]
    assert result.repo.export_state()["elections"] == {}
    assert result.coverage_test(7)["called"] is False
    assert opened.state.free_cash() == 10.0


# Releases and substitution ----------------------------------------------------------------


def test_released_securities_are_free_from_the_next_business_day() -> None:
    opened = open_plain_funding()
    actions = {
        3: [
            release(REPO_POOL, [("T5", 1.0)]),
            release(REPO_POOL, [("T5", 2.0)]),
            release(REPO_POOL, [("T2", 1.0)]),
            release(REPO_POOL, cash=1.0),
        ]
    }
    result = run_repo(opened, conditions(), actions)
    assert result.record.status is PathStatus.VALID
    assert result.terms(3)["excess"] == pytest.approx(45.0 * 0.95 - 40.0, abs=TOLERANCE)
    assert result.accepted(3) == [True, False, False, False]
    reasons = result.reasons(3)
    assert "exceeds the excess" in reasons[1]
    assert "pooled, unflagged and not released" in reasons[2]
    assert "cash margin" in reasons[3]
    moves = [
        record
        for record in opened.state.inventory.records
        if record.day == 3 and record.line == "T5" and record.source == REPO_POOL
    ]
    assert [(record.position, record.quantity) for record in moves] == [
        (EventPosition.SECURITIES_DEADLINE, 1.0)
    ]
    assert result.observation(3).quantity("T5", FREE) == 15.0
    assert result.observation(4).quantity("T5", FREE) == 16.0
    assert result.terms(4)["excess"] == pytest.approx(44.0 * 0.95 - 40.0, abs=TOLERANCE)


def test_substitution_delivers_in_the_window_and_releases_at_the_deadline() -> None:
    opened = open_plain_funding()
    actions = {
        4: [
            substitute([("T2", 1.0)], [("T5", 5.0)]),
            substitute([("T2", 6.0)], [("T5", 5.0)]),
            substitute([("EQ", 0.01)], [("T10", 1.0)]),
            substitute([("T5", 1.0)], [("T5", 1.0)]),
        ]
    }
    result = run_repo(opened, conditions(), actions)
    assert result.record.status is PathStatus.VALID
    assert result.accepted(4) == [False, True, False, False]
    reasons = result.reasons(4)
    assert "lowers the pool's coverage" in reasons[0]
    assert "not eligible" in reasons[2]
    assert "different lines" in reasons[3]
    records = [r for r in opened.state.inventory.records if r.day == 4]
    assert [(r.line, r.position, r.source, r.destination) for r in records] == [
        ("T2", EventPosition.DRAWS, FREE, REPO_POOL),
        ("T5", EventPosition.SECURITIES_DEADLINE, REPO_POOL, FREE),
    ]
    assert result.observation(5).quantity("T2", REPO_POOL) == 6.0
    assert result.observation(5).quantity("T5", REPO_POOL) == 20.0
    assert all(day.nav == pytest.approx(100.0, abs=TOLERANCE) for day in result.record.daily)


def test_substitution_is_refused_when_the_terms_allow_none() -> None:
    config = config_with(plain_config(), {"repo.substitution_allowed": False})
    result = run_repo(
        open_plain_funding(config),
        conditions("normal", config),
        {4: [substitute([("T2", 6.0)], [("T5", 5.0)])]},
    )
    assert result.accepted(4) == [False]
    assert "no substitution" in result.reasons(4)[0]


def test_release_with_repayment_is_refused_when_the_terms_allow_none() -> None:
    config = config_with(plain_config(), {"repo.release_on_repayment": False})
    result = run_repo(
        open_plain_funding(config),
        conditions("normal", config),
        {4: [repay(OVERNIGHT, 1.0, [("T5", 1.0)]), repay(OVERNIGHT, 1.0)]},
    )
    assert result.accepted(4) == [False, True]


def test_securities_released_with_a_repayment_leave_the_pool_after_it_is_paid() -> None:
    opened = open_plain_funding()
    actions = {4: [repay(OVERNIGHT, 2.0, [("T5", 4.0)]), repay(OVERNIGHT, 1.0, [("T5", 1.0)])]}
    result = run_repo(opened, conditions(), actions)
    assert result.accepted(4) == [False, True]
    assert result.record.status is PathStatus.VALID
    assert result.observation(5).quantity("T5", FREE) == 16.0
    assert opened.state.ledger.balance(_principal(OVERNIGHT)) == 15.0


def test_ineligible_or_unavailable_pledges_are_rejected() -> None:
    result = run_repo(
        open_plain_funding(),
        conditions(),
        {
            2: [
                pledge(REPO_POOL, [("EQ", 0.1)]),
                pledge(REPO_POOL, [("T2", 24.5)]),
                pledge(REPO_POOL, [("T2", 1.0)]),
            ]
        },
    )
    assert result.accepted(2) == [False, False, True]
    assert "not eligible" in result.reasons(2)[0]
    assert "free" in result.reasons(2)[1]
    assert result.observation(3).quantity("T2", REPO_POOL) == 1.0


# Configuration, errors and determinism ----------------------------------------------------


def test_terms_the_component_cannot_honour_give_invalid_input() -> None:
    for updates in ({"repo.coupon_pass_through": False}, {"repo.rollover_notice_days": 1}):
        config = config_with(plain_config(), updates)
        funding = conditions("normal", config)
        record = run_repo(open_plain_funding(config), funding).record
        assert record.status is PathStatus.INVALID_INPUT
        assert record.error is not None and record.error.day == 1
    other = conditions("normal", config_with(plain_config(), {"repo.haircut": 0.04}))
    record = run_repo(open_plain_funding(), other).record
    assert record.status is PathStatus.INVALID_INPUT
    with pytest.raises(RepoConfigurationError):
        RepoComponent("normal")  # type: ignore[arg-type]


def test_a_negative_funding_rate_on_the_path_is_invalid_input_before_day_one() -> None:
    """An overnight rate of -2% from the close of day 3 would make every repo rate negative
    from the accrual of day 4: the path is refused before day 1, not ended there."""
    opened = open_reference_funding()
    path = tuple(
        dataclasses.replace(state, base_overnight_rate=-0.02) if state.day >= 3 else state
        for state in flat(opened)
    )
    record = run_repo(opened, conditions("normal", reference_config()), path=path).record
    assert record.status is PathStatus.INVALID_INPUT
    assert record.error is not None and record.error.day is None
    assert "repo.overnight" in record.error.message
    assert record.daily == ()


@pytest.mark.parametrize(
    "spread",
    [
        "repo.tranches.0.spread",
        "repo.renewal_spread",
        "uncommitted.spread",
        "repo.cash_margin.interest_spread",
    ],
)
def test_a_negative_rate_from_a_spread_is_invalid_input(spread: str) -> None:
    """The schema admits spreads down to -5%; at the plain setting's zero overnight rate a
    spread of -0.1% makes its rate negative, which is refused before day 1."""
    config = config_with(plain_config(), {spread: -0.001})
    record = run_repo(open_plain_funding(config), conditions("normal", config)).record
    assert record.status is PathStatus.INVALID_INPUT
    assert record.error is not None and "negative" in record.error.message
    assert record.daily == ()
    reference = config_with(reference_config(), {spread: -0.001})
    record = run_repo(open_reference_funding(reference), conditions("normal", reference)).record
    assert record.status is PathStatus.VALID


def test_repo_paths_are_deterministic() -> None:
    config = pool_config(22.2, reference_config())
    actions: dict[int, list[Action]] = {
        6: [pledge(REPO_POOL, [("T2", 0.5)])],
        8: [release(REPO_POOL, [("T5", 0.1)]), borrow(1.0, [("T2", 1.2)])],
        9: [repay(INCREMENTAL, 0.5)],
    }
    runs = [
        run_repo(open_reference_funding(config), lattice_conditions(config, haircut=0.10), actions)
        for _ in range(2)
    ]
    first, second = runs
    assert first.record.status is PathStatus.VALID
    assert first.record.obligations == second.record.obligations
    assert first.record.daily == second.record.daily
    assert first.record.actions == second.record.actions
    assert first.opened.state.ledger.export_entries() == second.opened.state.ledger.export_entries()
    assert first.repo.export_state() == second.repo.export_state()
    assert first.record.reconciliation_violations == 0


# Sensitivities of the typed terms ---------------------------------------------------------


def test_interest_follows_the_configured_day_count() -> None:
    config = config_with(reference_config(), {"repo.interest_day_count": "ACT/365"})
    opened = open_reference_funding(config)
    path = flat(opened)
    result = run_repo(opened, conditions("normal", config), path=path)
    accruals = {
        entry.credit.key: entry.amount
        for entry in result.entries(12, EventPosition.OPEN, EntryCategory.ACCRUAL)
    }
    rate = path[11].overnight_rate
    assert accruals[OVERNIGHT] == pytest.approx(16.0 * (rate + 0.001) * 4 / 365, abs=TOLERANCE)


def test_term_interest_paid_daily_when_the_terms_say_so() -> None:
    config = config_with(reference_config(), {"repo.term_interest_payment": "daily_with_roll"})
    opened = open_reference_funding(config)
    path = flat(opened)
    grid = opened.state.grid
    result = run_repo(opened, conditions("normal", config), path=path)
    assert result.record.status is PathStatus.VALID
    for day in (1, 10, 11):
        days = (grid.date_of(day) - grid.date_of(day - 1)).days
        record = result.obligation(repo_id(ObligationKind.TERM_REPO, day, TERM_1))
        assert record.obligation.amount == pytest.approx(
            12.0 * (path[day - 1].overnight_rate + 0.0015) * days / 360, abs=TOLERANCE
        )
        assert record.status is ObligationStatus.PAID
    assert opened.state.ledger.balance(_accrued(TERM_1)) == 0.0


def test_release_and_payment_lags_follow_the_configured_terms() -> None:
    config = config_with(
        plain_config(),
        {"repo.release_lag_days": 2, "repo.cash_margin.release_payment_lag_days": 2},
    )
    pooled = pool_config(22.2, config)
    funding = lattice_conditions(pooled, haircut=0.07)
    opened = open_plain_funding(pooled)
    actions: dict[int, list[Action]] = {
        8: [pledge(REPO_POOL, [("T2", 2.0)])],
        9: [release(REPO_POOL, [("T2", 1.0)], cash=DEFICIT)],
        10: [release(REPO_POOL, [("T2", 0.2)]), release(REPO_POOL, [("T2", 0.1)])],
    }
    result = run_repo(opened, funding, actions)
    assert result.record.status is PathStatus.VALID
    assert result.accepted(9) == [True]
    assert result.terms(10)["cash_margin"] == pytest.approx(0.0, abs=TOLERANCE)
    assert result.terms(10)["collateral_value"] == pytest.approx((42.2 + 1.0) * 0.93, abs=TOLERANCE)
    assert result.terms(10)["excess"] == pytest.approx(43.2 * 0.93 - 40.0, abs=TOLERANCE)
    assert result.accepted(10) == [False, True]
    assert result.observation(10).quantity("T2", FREE) == 22.0
    assert result.observation(11).quantity("T2", FREE) == 23.0
    assert result.observation(12).quantity("T2", FREE) == pytest.approx(23.1)
    assert not result.entries(
        10, EventPosition.SECURITIES_INFLOWS, EntryCategory.CASH_MARGIN_RETURNED
    )
    returned = result.entries(
        11, EventPosition.SECURITIES_INFLOWS, EntryCategory.CASH_MARGIN_RETURNED
    )
    assert [entry.amount for entry in returned] == [pytest.approx(DEFICIT, abs=TOLERANCE)]


def test_a_zero_call_threshold_calls_any_deficit() -> None:
    config = pool_config(
        39.99 / 0.93 - 20.0, config_with(plain_config(), {"repo.call_threshold": 0.0})
    )
    result = run_repo(open_plain_funding(config), lattice_conditions(config, haircut=0.07))
    assert result.coverage_test(6)["called"] is True
    deficit = result.obligation(repo_id(ObligationKind.REPO_DEFICIT_CASH, 6))
    assert deficit.obligation.amount == pytest.approx(0.01, abs=TOLERANCE)
