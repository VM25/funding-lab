"""Coverage of the repo pool: the daily test, its pro forma requirement, haircut changes, the
call threshold, coupons on pooled collateral and the joint validation of changes at the
decision.

Hand cases (plain setting unless stated, asserted to 1e-9):

* haircut change: 7% notified on day 5 and applied to the day-6 test. The reference pool
  still covers, ``45 x 0.93 = 41.85 >= 40``; a pool of 22.2 T5 and 20 T10 does not, short by
  ``40 - 42.2 x 0.93 = 0.754``, met exactly by ``0.754 / 0.93`` of T2, after which the
  day-7 test finds ``(42.2 + 0.754 / 0.93) x 0.93 = 40``.
* call threshold: a deficit of 0.05 is not called; one of exactly 0.10 is.
* coupon on pledged collateral, reference setting: the day-10 T5 coupon is paid in cash to
  the fund; the day-10 test values the pool at the close of day 9, the day-11 test at the
  close of day 10, after the dirty price has fallen by the coupon.
* pro forma requirement: principal and accrued interest less the repo dues of the day's
  securities window less the overnight prepayment from unwind proceeds left after every
  amount due to the lender.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping

import pytest
from funding_testing import (
    TOLERANCE,
    RecordingPolicy,
    conditions,
    config_with,
    flat,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
    run,
)
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from test_funding_repo_support import (
    lattice_conditions,
    pool_config,
    repo_id,
    run_repo,
    scripted,
)

from marginbound.config.schema import DayCount
from marginbound.funding.actions import (
    FUNDING_CONDITIONS,
    REPO,
    SALES,
    STANDBY_INTEREST_CONTRACT,
    UNWIND,
    Unwind,
    pledge,
    release,
    resource_claim,
    sell,
    substitute,
)
from marginbound.funding.collateral import close_unit_value
from marginbound.funding.coverage import (
    COVERAGE_TOLERANCE,
    RepoError,
    accrual_fraction,
    period_interest,
    pool_position,
    pro_forma,
    secured_accounts,
)
from marginbound.funding.regimes import REPO_HAIRCUT
from marginbound.funding.repo import RepoComponent
from marginbound.funding.saleterms import SALE_SETTLEMENT, SaleSettlement
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL, Location, SaleStage
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition, Moment
from marginbound.institution.state import LineMark
from marginbound.simulation import (
    Action,
    Component,
    Notice,
    Obligation,
    ObligationBook,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
    PathStatus,
    SettlementLeg,
    StepContext,
    Validation,
)
from marginbound.simulation.components import ActionHandler, PendingChange

DEFICIT = 40.0 - 42.2 * 0.93


# Interest arithmetic --------------------------------------------------------------------


def test_accrual_fractions_follow_the_day_count() -> None:
    start, end = dt.date(2025, 12, 31), dt.date(2026, 1, 2)
    assert accrual_fraction(DayCount.ACT_360, start, end) == 2 / 360
    assert accrual_fraction(DayCount.ACT_365, start, end) == 2 / 365
    assert accrual_fraction(DayCount.ACT_ACT, start, end) == pytest.approx(2 / 365)
    leap = accrual_fraction(DayCount.ACT_ACT, dt.date(2027, 12, 30), dt.date(2028, 1, 2))
    assert leap == pytest.approx(2 / 365 + 1 / 366)
    assert accrual_fraction(DayCount.ACT_360, end, end) == 0.0
    with pytest.raises(RepoError):
        accrual_fraction(DayCount.ACT_360, end, start)


def test_period_interest_is_simple_and_refuses_invalid_inputs() -> None:
    start, end = dt.date(2026, 1, 16), dt.date(2026, 1, 20)
    assert period_interest(16.0, 0.0436, start, end, DayCount.ACT_360) == pytest.approx(
        16.0 * 0.0436 * 4 / 360, abs=1e-15
    )
    assert period_interest(0.0, -0.01, start, end, DayCount.ACT_360) == 0.0
    for balance, rate in ((-1.0, 0.04), (1.0, -0.001), (math.inf, 0.04), (1.0, math.nan)):
        with pytest.raises(RepoError):
            period_interest(balance, rate, start, end, DayCount.ACT_360)


# Pro forma requirement --------------------------------------------------------------------


def _due(identifier: str, kind: ObligationKind, legs: tuple[SettlementLeg, ...]) -> Obligation:
    return Obligation(
        identifier=identifier,
        day=5,
        kind=kind,
        counterparty="repo_lender",
        amount=math.fsum(leg.amount for leg in legs),
        form=ObligationForm.CASH,
        contract="test",
        settlement=legs,
    )


def _balances() -> dict[Account, float]:
    return {
        Account(AccountType.REPO_PRINCIPAL, "overnight"): 16.0,
        Account(AccountType.REPO_PRINCIPAL, "term_1"): 12.0,
        Account(AccountType.REPO_PRINCIPAL, "term_2"): 12.0,
        Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "overnight"): 0.02,
        Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "term_1"): 0.05,
        Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "term_2"): 0.06,
        Account(AccountType.INCREMENTAL_BORROWING): 3.0,
        Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "incremental"): 0.01,
        Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, STANDBY_INTEREST_CONTRACT): 0.1,
    }


def _unwind_notice(net: float) -> Notice:
    settlement = SaleSettlement("T10", REPO_POOL, 5.0, net + 0.01, 0.01, 4, 5)
    return Notice(4, EventPosition.CLOSE, SALES, SALE_SETTLEMENT, settlement.notice_value())


def test_pro_forma_requirement_removes_the_day_dues_and_the_unwind_prepayment() -> None:
    config = plain_config()
    book = ObligationBook()
    overnight = _due(
        "overnight",
        ObligationKind.OVERNIGHT_REPO,
        (
            SettlementLeg(
                EntryCategory.REPO_INTEREST_PAID,
                Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "overnight"),
                0.02,
            ),
            SettlementLeg(
                EntryCategory.REPO_PRINCIPAL_REPAID,
                Account(AccountType.REPO_PRINCIPAL, "overnight"),
                8.0,
            ),
        ),
    )
    book.add(overnight, Moment(5, EventPosition.NOTIFICATIONS))
    balances = _balances()
    secured = 40.0 + 0.02 + 0.05 + 0.06 + 3.0 + 0.01
    plain = pro_forma(balances, config, book, (), 5)
    assert plain.secured == pytest.approx(secured, abs=1e-15)
    assert plain.dues == pytest.approx(8.02, abs=1e-15)
    assert plain.prepayment == 0.0
    assert plain.requirement == pytest.approx(secured - 8.02, abs=1e-12)
    notices = (_unwind_notice(10.0),)
    with_unwind = pro_forma(balances, config, book, notices, 5)
    assert with_unwind.unwind_proceeds == pytest.approx(10.0)
    assert with_unwind.lender_dues == pytest.approx(8.02 + 0.1)
    assert with_unwind.prepayment == pytest.approx(10.0 - 8.12, abs=1e-12)
    assert with_unwind.requirement == pytest.approx(secured - 8.02 - (10.0 - 8.12), abs=1e-12)
    standby = _due(
        "standby",
        ObligationKind.STANDBY_INTEREST,
        (
            SettlementLeg(
                EntryCategory.STANDBY_INTEREST_PAID,
                Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, STANDBY_INTEREST_CONTRACT),
                0.07,
            ),
        ),
    )
    book.add(standby, Moment(5, EventPosition.NOTIFICATIONS))
    noticed = pro_forma(balances, config, book, notices, 5)
    assert noticed.lender_dues == pytest.approx(8.02 + 0.07)
    assert noticed.prepayment == pytest.approx(10.0 - 8.09, abs=1e-12)
    large = pro_forma(balances, config, book, (_unwind_notice(30.0),), 5)
    assert large.prepayment == pytest.approx(8.0, abs=1e-12)
    assert pro_forma(balances, config, book, notices, 6).unwind_proceeds == 0.0
    assert Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "incremental") in (
        secured_accounts(config)
    )


# Pool valuation ---------------------------------------------------------------------------


def _marks(unit: float = 1.0) -> dict[str, LineMark]:
    return {line: LineMark(line, unit, 0.0) for line in ("T2", "T5", "T10")} | {
        "EQ": LineMark("EQ", 100.0, 0.0)
    }


def test_pool_position_excludes_executed_sales_released_quantities_and_ineligible_lines() -> None:
    config = plain_config()
    holdings: dict[tuple[str, Location], float] = {
        ("T5", REPO_POOL): 25.0,
        ("T10", REPO_POOL): 20.0,
        ("EQ", REPO_POOL): 0.1,
        ("T2", FREE): 24.0,
    }
    flags = {
        ("T10", REPO_POOL, SaleStage.EXECUTED): 5.0,
        ("T5", REPO_POOL, SaleStage.ACCEPTED): 2.0,
    }
    balances = {Account(AccountType.CASH_MARGIN_REPO_LENDER): 1.5}
    pool = pool_position(
        config,
        holdings=holdings,
        flags=flags,
        marks=_marks(),
        balances=balances,
        haircut=0.05,
        requirement=40.0,
        released_securities={"T5": 3.0},
        released_cash=0.5,
        forthcoming_cash=0.25,
    )
    assert pool.quantity("T5") == 22.0
    assert pool.quantity("T10") == 15.0
    assert pool.quantity("EQ") == 0.0
    assert pool.collateral_value == pytest.approx(37.0 * 0.95)
    assert pool.cash == 1.0
    assert pool.coverage.collateral == pytest.approx(37.0 * 0.95 + 1.25)
    changed = pool.changed({"T2": 2.0, "T5": -1.0}, -0.5, -1.0, _marks(), config)
    assert changed.collateral_value == pytest.approx(38.0 * 0.95)
    assert changed.cash == 0.5
    assert changed.requirement == 39.0
    valued = config_with(config, {"repo.cash_margin.valuation": 0.9})
    haircut_cash = pool_position(
        valued,
        holdings=holdings,
        flags=flags,
        marks=_marks(),
        balances=balances,
        haircut=0.05,
        requirement=39.0,
    )
    assert haircut_cash.coverage.cash == pytest.approx(1.5 * 0.9)
    excess = 40.0 * 0.95 + 1.5 * 0.9 - 39.0
    assert haircut_cash.coverage.excess == pytest.approx(excess)
    assert haircut_cash.coverage.releasable_cash(1.5, 0.9) == pytest.approx(min(1.5, excess / 0.9))
    with pytest.raises(RepoError):
        pool_position(
            config,
            holdings=holdings,
            flags=flags,
            marks=_marks(),
            balances=balances,
            haircut=0.05,
            requirement=40.0,
            released_cash=2.0,
        )


@given(
    scale=st.floats(min_value=0.01, max_value=100.0),
    pooled=st.floats(min_value=0.0, max_value=60.0),
    cash=st.floats(min_value=0.0, max_value=5.0),
    haircut=st.sampled_from([0.05, 0.07, 0.10]),
)
def test_pool_coverage_scales_with_every_amount(
    scale: float, pooled: float, cash: float, haircut: float
) -> None:
    config = plain_config()

    def deficit(factor: float) -> tuple[float, float]:
        pool = pool_position(
            config,
            holdings={("T5", REPO_POOL): pooled * factor, ("T10", REPO_POOL): 10.0 * factor},
            flags={},
            marks=_marks(),
            balances={Account(AccountType.CASH_MARGIN_REPO_LENDER): cash * factor},
            haircut=haircut,
            requirement=40.0 * factor,
        )
        return pool.coverage.deficit, pool.coverage.excess

    base, scaled = deficit(1.0), deficit(scale)
    assert scaled[0] == pytest.approx(scale * base[0], rel=1e-12, abs=1e-12)
    assert scaled[1] == pytest.approx(scale * base[1], rel=1e-12, abs=1e-12)


# The daily test ---------------------------------------------------------------------------


def test_haircut_change_is_notified_a_day_ahead_and_the_reference_pool_still_covers() -> None:
    funding = lattice_conditions(plain_config(), haircut=0.07)
    result = run_repo(open_plain_funding(), funding)
    assert result.record.status is PathStatus.VALID
    notices = [
        (notice.day, notice.value)
        for notice in result.observation(6).notices
        if notice.source == FUNDING_CONDITIONS and notice.subject == REPO_HAIRCUT
    ]
    assert notices == [(5, (6, 0.07))]
    assert result.coverage_test(5)["haircut"] == 0.05
    assert result.coverage_test(5)["collateral"] == pytest.approx(42.75, abs=TOLERANCE)
    assert result.coverage_test(6)["haircut"] == 0.07
    assert result.coverage_test(6)["collateral"] == pytest.approx(41.85, abs=TOLERANCE)
    assert result.terms(6)["excess"] == pytest.approx(1.85, abs=TOLERANCE)
    assert not any(
        record.obligation.kind is ObligationKind.REPO_DEFICIT_CASH
        for record in result.record.obligations
    )


def test_haircut_change_on_a_short_pool_is_met_by_the_exact_top_up() -> None:
    config = pool_config(22.2)
    funding = lattice_conditions(config, haircut=0.07)
    opened = open_plain_funding(config)
    top_up = DEFICIT / 0.93
    result = run_repo(opened, funding, {6: [pledge(REPO_POOL, [("T2", top_up)])]})
    assert result.record.status is PathStatus.VALID
    assert result.coverage_test(5)["called"] is False
    test6 = result.coverage_test(6)
    assert test6["called"] is True
    assert test6["deficit"] == pytest.approx(DEFICIT, abs=TOLERANCE)
    assert result.terms(6)["deficit_called"] == pytest.approx(0.754, abs=TOLERANCE)
    cash = result.obligation(repo_id(ObligationKind.REPO_DEFICIT_CASH, 6))
    assert cash.discharged and cash.status is ObligationStatus.PAID
    delivered = result.obligation(repo_id(ObligationKind.REPO_POOL_TOP_UP, 6, "1"))
    assert delivered.obligation.amount == pytest.approx(DEFICIT, abs=TOLERANCE)
    assert delivered.resolved == Moment(6, EventPosition.SECURITIES_TOP_UPS)
    test7 = result.coverage_test(7)
    assert test7["collateral"] == pytest.approx(40.0, abs=TOLERANCE)
    assert test7["deficit"] == pytest.approx(0.0, abs=TOLERANCE)
    assert test7["called"] is False
    assert opened.state.free_cash() == 10.0


@pytest.mark.parametrize(("deficit", "called"), [(0.05, False), (0.10, True)])
def test_a_deficit_is_called_from_the_call_threshold(deficit: float, called: bool) -> None:
    config = pool_config((40.0 - deficit) / 0.93 - 20.0)
    result = run_repo(open_plain_funding(config), lattice_conditions(config, haircut=0.07))
    test6 = result.coverage_test(6)
    assert test6["deficit"] == pytest.approx(deficit, abs=TOLERANCE)
    assert test6["called"] is called
    assert result.has_obligation(repo_id(ObligationKind.REPO_DEFICIT_CASH, 6)) is called
    expected = deficit if called else 0.0
    assert result.terms(6)["deficit_called"] == pytest.approx(expected, abs=TOLERANCE)


def test_the_test_is_pro_forma_for_the_payments_due_in_the_window() -> None:
    funding = conditions("complete_withdrawal")
    result = run_repo(open_plain_funding(), funding)
    test5 = result.coverage_test(5)
    assert test5["requirement"] == pytest.approx(24.0, abs=TOLERANCE)
    assert result.terms(5)["secured_amount"] == pytest.approx(40.0, abs=TOLERANCE)
    assert result.terms(5)["secured_amount_pro_forma"] == pytest.approx(24.0, abs=TOLERANCE)
    assert result.terms(5)["overnight_principal_due"] == pytest.approx(16.0, abs=TOLERANCE)


def test_coupon_on_pledged_collateral_is_paid_to_the_fund_and_enters_the_next_test() -> None:
    opened = open_reference_funding()
    result = run_repo(opened, conditions("normal", reference_config()), path=flat(opened))
    assert result.record.status is PathStatus.VALID
    records = opened.state.coupon_records()
    assert [(record.line_id, record.payment_date) for record in records] == [
        ("T5", dt.date(2026, 1, 15))
    ]
    coupon = records[0].per_unit
    held = result.observation(10).quantity("T5", REPO_POOL) + result.observation(10).quantity(
        "T5", FREE
    )
    received = result.entries(10, EventPosition.SECURITIES_INFLOWS, EntryCategory.COUPON_RECEIVED)
    assert [entry.amount for entry in received] == [pytest.approx(held * coupon, abs=TOLERANCE)]
    assert received[0].debit == Account(AccountType.FREE_CASH)

    def expected_collateral(day: int) -> float:
        observation = result.observation(day)
        return 0.95 * math.fsum(
            observation.quantity(line, REPO_POOL) * close_unit_value(observation.line_marks[line])
            for line in ("T5", "T10")
        )

    for day in (9, 10, 11):
        assert result.terms(day)["collateral_value"] == pytest.approx(
            expected_collateral(day), abs=TOLERANCE
        )
    pooled = result.observation(11).quantity("T5", REPO_POOL)
    before, after = result.terms(10)["collateral_value"], result.terms(11)["collateral_value"]
    assert isinstance(before, float) and isinstance(after, float)
    fall = before - after
    assert fall == pytest.approx(0.95 * pooled * coupon, abs=0.01)


@given(
    pooled=st.floats(min_value=22.11, max_value=22.89),
    fraction=st.one_of(st.just(0.0), st.floats(min_value=1e-6, max_value=1.0)),
)
@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_a_deficit_met_in_full_leaves_no_deficit_at_the_next_test(
    pooled: float, fraction: float
) -> None:
    config = pool_config(pooled)
    deficit = 40.0 - (pooled + 20.0) * 0.93
    actions: dict[int, list[Action]] = {}
    if fraction > 0.0:
        actions[6] = [pledge(REPO_POOL, [("T2", fraction * deficit / 0.93)])]
    opened = open_plain_funding(config)
    result = run_repo(opened, lattice_conditions(config, haircut=0.07), actions)
    assert result.record.status is PathStatus.VALID
    assert result.coverage_test(6)["deficit"] == pytest.approx(deficit, abs=TOLERANCE)
    after = result.coverage_test(7)
    assert after["called"] is False
    assert after["deficit"] == pytest.approx(0.0, abs=TOLERANCE)
    assert opened.state.free_cash() == pytest.approx(10.0 - (1.0 - fraction) * deficit, abs=1e-9)
    assert result.record.reconciliation_violations == 0


@given(
    pledged=st.floats(min_value=0.01, max_value=20.0),
    released=st.floats(min_value=0.01, max_value=3.0),
    delivered=st.floats(min_value=0.01, max_value=10.0),
)
@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_pledges_releases_and_substitutions_never_change_nav(
    pledged: float, released: float, delivered: float
) -> None:
    config = reference_config()
    actions: dict[int, list[Action]] = {
        2: [pledge(REPO_POOL, [("T2", pledged)])],
        3: [release(REPO_POOL, [("T10", released)])],
        4: [substitute([("T2", delivered)], [("T5", delivered * 0.9)])],
    }
    held = run_repo(open_reference_funding(), conditions("normal", config))
    moved = run_repo(open_reference_funding(), conditions("normal", config), actions)
    assert moved.record.status is PathStatus.VALID
    assert len([a for a in moved.record.actions if a.accepted]) >= 1
    # A release can leave the pool short at a later test (the day-10 coupon lowers the
    # pool's value); cash margin delivered against that deficit then earns interest, a
    # contractual flow of its own. NAV is compared up to that day.
    called = [
        o.obligation.day
        for o in moved.record.obligations
        if o.obligation.kind is ObligationKind.REPO_DEFICIT_CASH
    ]
    last = min(called, default=len(moved.record.daily) + 1)
    for quiet, active in zip(held.record.daily, moved.record.daily, strict=True):
        if active.day <= last:
            assert active.nav == pytest.approx(quiet.nav, abs=TOLERANCE)


def test_repo_terms_see_no_haircut_change_before_it_is_notified() -> None:
    config = pool_config(22.2)
    normal = run_repo(open_plain_funding(config), lattice_conditions(config))
    tighter = run_repo(open_plain_funding(config), lattice_conditions(config, haircut=0.07))
    for day in range(1, 6):
        assert dict(normal.terms(day)) == dict(tighter.terms(day))
    assert normal.terms(6)["collateral_value"] != tighter.terms(6)["collateral_value"]
    assert tighter.terms(6)["deficit_called"] == pytest.approx(DEFICIT, abs=TOLERANCE)


# Joint validation with another component's pending change ---------------------------------


class _UnwindRecorder:
    """Records an unwind's pending change at the repo pool and executes nothing."""

    def validate(self, action: Action, context: StepContext) -> Validation:
        assert isinstance(action, Unwind)
        context.pending.record(
            PendingChange(UNWIND, REPO_POOL, action.line, -action.quantity, secured=-1.0)
        )
        return Validation.accept(resource_claim(action))

    def accept(self, action: Action, context: StepContext) -> None:
        """Nothing to execute."""


class _Sales(Component):
    def __init__(self) -> None:
        super().__init__(SALES)

    def action_handlers(self) -> Mapping[str, ActionHandler]:
        return {UNWIND: _UnwindRecorder()}


def test_a_release_is_validated_jointly_with_a_pending_unwind() -> None:
    funding = conditions()
    actions: list[Action] = [
        sell("T5", 2.0, REPO_POOL),
        release(REPO_POOL, [("T5", 23.5)]),
        release(REPO_POOL, [("T10", 1.0)]),
        release(REPO_POOL, [("T10", 1.5)]),
    ]
    policy = RecordingPolicy(scripted({3: actions}))
    record = run(open_plain_funding(), [RepoComponent(funding), _Sales()], policy, funding)
    assert record.status is PathStatus.VALID
    outcomes = [action.accepted for action in record.actions if action.day == 3]
    assert outcomes == [True, False, True, False]
    reasons = [action.reason for action in record.actions if action.day == 3]
    assert "pooled, unflagged and not released" in reasons[1]
    excess = policy.observations[2].terms[REPO]["excess"]
    assert excess == pytest.approx(45.0 * 0.95 - 40.0, abs=TOLERANCE)
    after_unwind = 45.0 * 0.95 - 40.0 - 2.0 * 0.95 + 1.0
    assert after_unwind - 1.0 * 0.95 >= -COVERAGE_TOLERANCE
    assert after_unwind - 1.0 * 0.95 - 1.5 * 0.95 < -COVERAGE_TOLERANCE
