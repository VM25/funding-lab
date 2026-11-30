"""Standby facility terms as functions: the conditions, the fee schedule, the pool coverage,
the grace sensitivity through the engine, and the error and boundary behaviour."""

from __future__ import annotations

import datetime as dt
import math

import pytest
from funding_testing import (
    LENDER,
    TOLERANCE,
    InjectingComponent,
    RecordingPolicy,
    conditions,
    config_with,
    open_plain_funding,
    plain_config,
    run,
)
from hypothesis import given, settings
from hypothesis import strategies as st
from simulation_testing import Inflow, principal_repaid, variation_margin

from marginbound.config.schema import DayCount, StandbyCondition
from marginbound.funding.actions import draw_standby
from marginbound.funding.standby import (
    StandbyError,
    StandbyFacilityComponent,
    StandbyTermsError,
    commitment_fee,
    evaluate_condition,
    fee_payment_days,
    fee_period_end,
    nav_floor_holds,
    standby_dues,
    standby_pool_coverage,
    year_fraction,
)
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import FREE, STANDBY_POOL, Location
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.positions import EventPosition, Moment
from marginbound.simulation import (
    Obligation,
    ObligationBook,
    ObligationForm,
    ObligationKind,
    Observation,
    PathStatus,
    SettlementLeg,
)

# Conditions -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("nav", "holds"),
    [(70.0, True), (70.0 + 1e-9, True), (70.0 - 1e-9, False), (95.0, True), (0.0, False)],
)
def test_nav_floor_at_its_boundary(nav: float, holds: bool) -> None:
    assert nav_floor_holds(nav, 100.0, 0.7) is holds


def test_the_collateral_condition_is_not_a_commitment_condition() -> None:
    opened = open_plain_funding()
    with pytest.raises(StandbyError):
        evaluate_condition(
            StandbyCondition.ELIGIBLE_COLLATERAL_DELIVERED,
            opened.state,
            ObligationBook(),
            Moment(1, EventPosition.NOTIFICATIONS),
        )
    with pytest.raises(StandbyError):
        evaluate_condition(
            StandbyCondition.NAV_FLOOR,
            opened.state,
            ObligationBook(),
            Moment(0, EventPosition.NOTIFICATIONS),
        )
    result = evaluate_condition(
        StandbyCondition.NAV_FLOOR, opened.state, ObligationBook(), Moment(1, EventPosition.OPEN)
    )
    assert result.holds and "close of day 0" in result.detail


@pytest.mark.parametrize(("blocks", "ended"), [(True, True), (False, False)])
def test_an_obligation_overdue_within_grace_blocks_the_facility_when_the_agreement_says_so(
    blocks: bool, ended: bool
) -> None:
    config = config_with(
        plain_config(),
        {
            "agreements.0.termination.grace_period_days": 1,
            "agreements.0.termination.grace_blocks_standby": blocks,
        },
    )
    opened = open_plain_funding(config)
    funding = conditions("normal", config)
    component = StandbyFacilityComponent(funding)
    injector = InjectingComponent(
        [(2, variation_margin("vm.d2", 2, "dealer_a", 11.0))],
        [Inflow(3, EventPosition.SECURITIES_INFLOWS, 2.0)],
    )
    policy = RecordingPolicy(lambda o: (draw_standby(1.0, [("T2", 2.0)]),) if o.day == 3 else ())
    record = run(opened, [injector, component], policy, funding)
    assert record.status is PathStatus.VALID
    vm = next(r for r in record.obligations if r.obligation.identifier == "vm.d2")
    assert vm.resolved == Moment(3, EventPosition.CASH_DEADLINE)
    [action] = [a for a in record.actions if a.day == 3]
    assert action.accepted is not ended
    assert component.commitment_in_force(3) is not ended
    if ended:
        assert "(no_obligation_past_deadline)" in action.reason and "vm.d2" in action.reason
        assert component.as_record()["commitment"] == {
            "ended_day": 3,
            "reason": "no_obligation_past_deadline",
            "detail": "no_obligation_past_deadline: unpaid past the deadline: vm.d2",
            "principal_due_day": 4,
        }


# Fee schedule ---------------------------------------------------------------------------


def test_fee_period_and_payment_days() -> None:
    assert fee_period_end(dt.date(2026, 2, 2)) == dt.date(2026, 1, 31)
    assert fee_period_end(dt.date(2026, 1, 2)) == dt.date(2025, 12, 31)
    opened = open_plain_funding()
    config, grid = opened.state.configuration, opened.state.grid
    assert fee_payment_days(config, grid) == (21,)
    assert grid.date_of(1) == dt.date(2026, 1, 2)
    moved = config_with(plain_config(), {"standby.fee_payment.day": 22})
    with pytest.raises(StandbyTermsError):
        fee_payment_days(moved, grid)
    assert commitment_fee(5.0, 0.003, 31 / 360) == pytest.approx(0.003 * 5 * 31 / 360)
    with pytest.raises(StandbyError):
        commitment_fee(-1.0, 0.003, 0.1)
    assert year_fraction(DayCount.ACT_360, dt.date(2026, 1, 16), dt.date(2026, 1, 20)) == 4 / 360
    assert year_fraction(DayCount.ACT_365, dt.date(2026, 1, 16), dt.date(2026, 1, 20)) == 4 / 365
    with pytest.raises(StandbyTermsError):
        year_fraction(DayCount.ACT_ACT, dt.date(2026, 1, 16), dt.date(2026, 1, 20))


# Pool coverage --------------------------------------------------------------------------


def _pool(
    quantities: dict[str, float], drawn: float, cash: float, interest: float = 0.0
) -> tuple[dict[tuple[str, Location], float], dict[Account, float]]:
    holdings = {(line, STANDBY_POOL): quantity for line, quantity in quantities.items()}
    holdings[("T5", FREE)] = 15.0
    balances = {
        Account(AccountType.STANDBY_DRAWN): drawn,
        Account(AccountType.CASH_MARGIN_STANDBY_LENDER): cash,
        Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "standby"): interest,
    }
    return holdings, balances


def test_pool_coverage_pro_forma_for_the_day_s_payments() -> None:
    opened = open_plain_funding()
    config, marks = opened.state.configuration, opened.state.line_marks()
    holdings, balances = _pool({"T2": 2.0, "EQ": 0.02}, drawn=3.0, cash=0.1, interest=0.01)
    result = standby_pool_coverage(config, holdings, {}, marks, balances)
    assert result.treasury_value == pytest.approx(2.0 * 0.93, abs=TOLERANCE)
    assert result.equity_value == pytest.approx(0.02 * 100 * 0.75, abs=TOLERANCE)
    assert result.equity_cap == pytest.approx(1.5, abs=TOLERANCE)
    assert result.requirement == pytest.approx(3.01, abs=TOLERANCE)
    assert result.collateral == pytest.approx(1.86 + 1.5 + 0.1, abs=TOLERANCE)
    paid = standby_pool_coverage(
        config, holdings, {}, marks, balances, principal_due=1.0, interest_due=0.01
    )
    assert paid.requirement == pytest.approx(2.0, abs=TOLERANCE)
    assert paid.equity_cap == pytest.approx(1.0, abs=TOLERANCE)
    assert paid.collateral == pytest.approx(1.86 + 1.0 + 0.1, abs=TOLERANCE)
    changed = standby_pool_coverage(
        config,
        holdings,
        {},
        marks,
        balances,
        quantity_changes={"T2": -1.0, "T5": 1.0},
        cash_change=-0.1,
    )
    assert changed.treasury_value == pytest.approx(2.0 * 0.93, abs=TOLERANCE)
    assert changed.cash == 0.0
    with pytest.raises(StandbyError):
        standby_pool_coverage(config, holdings, {}, marks, balances, cash_change=-0.2)


@settings(max_examples=60, deadline=None)
@given(
    factor=st.floats(min_value=0.01, max_value=100.0),
    t2=st.floats(min_value=0.0, max_value=10.0),
    equity=st.floats(min_value=0.0, max_value=0.1),
    drawn=st.floats(min_value=0.0, max_value=5.0),
    cash=st.floats(min_value=0.0, max_value=1.0),
)
def test_scaling_every_amount_scales_the_coverage_and_keeps_the_call(
    factor: float, t2: float, equity: float, drawn: float, cash: float
) -> None:
    opened = open_plain_funding()
    config, marks = opened.state.configuration, opened.state.line_marks()
    holdings, balances = _pool({"T2": t2, "EQ": equity}, drawn=drawn, cash=cash)
    base = standby_pool_coverage(config, holdings, {}, marks, balances)
    holdings, balances = _pool(
        {"T2": t2 * factor, "EQ": equity * factor}, drawn=drawn * factor, cash=cash * factor
    )
    scaled = standby_pool_coverage(config, holdings, {}, marks, balances)
    for name in ("treasury_value", "equity_value", "cash", "requirement"):
        assert getattr(scaled, name) == pytest.approx(factor * getattr(base, name), rel=1e-12)
    assert scaled.deficit == pytest.approx(factor * base.deficit, rel=1e-9, abs=1e-12)
    threshold = config.standby.call_threshold
    if abs(base.deficit - threshold) > 1e-9 * max(1.0, threshold):
        assert scaled.called(threshold * factor) is base.called(threshold)


def test_standby_dues_read_the_legs_of_the_day_s_lender_obligations() -> None:
    book = ObligationBook()
    at = Moment(4, EventPosition.NOTIFICATIONS)
    leg = SettlementLeg(
        EntryCategory.STANDBY_PRINCIPAL_REPAID, Account(AccountType.STANDBY_DRAWN), 1.5
    )
    principal = Obligation(
        "p",
        4,
        ObligationKind.STANDBY_PRINCIPAL,
        LENDER,
        1.5,
        ObligationForm.CASH,
        "standby",
        (leg,),
    )
    book.add(principal, at)
    book.add(principal_repaid("o", 4, "overnight", 2.0, ObligationKind.OVERNIGHT_REPO), at)
    assert standby_dues(book, 4, LENDER) == (1.5, 0.0)
    assert standby_dues(book, 5, LENDER) == (0.0, 0.0)
    assert standby_dues(book, 4, "someone_else") == (0.0, 0.0)


# Errors ---------------------------------------------------------------------------------


def test_terms_built_for_another_configuration_are_invalid_input() -> None:
    other = config_with(plain_config(), {"repo.haircut": 0.06})
    record = run(open_plain_funding(), [StandbyFacilityComponent(conditions("normal", other))])
    assert record.status is PathStatus.INVALID_INPUT
    assert record.error is not None and record.error.error_type == "FundingConditionsError"
    with pytest.raises(StandbyTermsError):
        StandbyFacilityComponent(object())  # type: ignore[arg-type]


@pytest.mark.parametrize("spread", ["standby.drawn_spread", "standby.cash_margin.interest_spread"])
def test_a_negative_standby_rate_is_invalid_input_before_day_one(spread: str) -> None:
    """At the plain setting's zero overnight rate a spread of -0.1% makes the drawn rate or
    the cash-margin rate negative: the path is refused before day 1, whether or not an
    amount is ever drawn."""
    config = config_with(plain_config(), {spread: -0.001})
    funding = conditions("normal", config)
    record = run(open_plain_funding(config), [StandbyFacilityComponent(funding)], None, funding)
    assert record.status is PathStatus.INVALID_INPUT
    assert record.error is not None and record.error.error_type == "NegativeRateError"
    assert record.error.day is None


def test_terms_in_force_are_plain_data_on_every_day() -> None:
    funding = conditions()
    component = StandbyFacilityComponent(funding)
    policy = RecordingPolicy()
    record = run(open_plain_funding(), [component], policy, funding)
    assert record.status is PathStatus.VALID
    for observation in policy.observations:
        assert isinstance(observation, Observation)
        terms = observation.terms["standby"]
        assert terms["commitment_in_force"] is True
        assert terms["limit"] == 5.0 and terms["available"] == 5.0
        assert all(
            value is None or isinstance(value, bool | int | float | str) for value in terms.values()
        )
        assert math.isfinite(float(terms["collateral"]))  # type: ignore[arg-type]
