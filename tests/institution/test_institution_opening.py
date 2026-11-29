"""Opening of the institutional state: balance sheet, encumbrance and feasibility."""

from __future__ import annotations

import math

import pytest
from institution_settings import (
    DEALER_A,
    DEALER_B,
    TOLERANCE,
    open_plain,
    open_reference,
    plain_parameters,
    reference_config,
    reference_parameters,
    superseded_pledge_config,
)

from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL, custodian
from marginbound.institution.opening import OpeningInfeasibleError, open_institution
from marginbound.institution.state import LiquidityFailureRecord, StateError
from marginbound.instruments.treasury import PRICE_BASIS


def test_opening_balance_sheet_reference_setting() -> None:
    """Assets 10 + 30 + 40 + 20 + 40 = 140.00; repo 16 + 12 + 12 = 40.00 by tranche;
    NAV 140 - 40 = 100.00; leverage 140 / 100 = 1.40."""
    opened = open_reference()
    state = opened.state
    ledger = state.ledger
    assert ledger.total_assets() == pytest.approx(140.0, abs=TOLERANCE)
    assert ledger.total_liabilities() == pytest.approx(40.0, abs=TOLERANCE)
    assert state.nav() == pytest.approx(100.0, abs=TOLERANCE)
    leverage = state.leverage()
    assert leverage is not None
    assert leverage == pytest.approx(1.40, abs=TOLERANCE)
    assert state.free_cash() == pytest.approx(10.0, abs=TOLERANCE)
    for tranche, principal in (("overnight", 16.0), ("term_1", 12.0), ("term_2", 12.0)):
        account = Account(AccountType.REPO_PRINCIPAL, tranche)
        assert ledger.balance(account) == pytest.approx(principal, abs=TOLERANCE)
    assert opened.report.reconciliation.passed
    assert opened.report.reconciliation.attribution_residual == pytest.approx(0.0, abs=TOLERANCE)
    assert not state.insolvent
    assert state.liquidity_failure is None


def test_opening_line_values_equal_configured_market_values() -> None:
    """Each line's ledger balance, face x dirty / 100 (units x index for equity), equals its
    configured market value: T2 30, T5 40, T10 20, EQ 40, to 1e-9."""
    state = open_reference().state
    for line in reference_config().treasuries:
        assert state.carrying_value(line.line_id) == pytest.approx(
            line.opening_market_value, abs=TOLERANCE
        )
        mark = state.line_mark(line.line_id)
        face = state.valued_quantity(line.line_id)
        assert face * mark.dirty_per_unit == pytest.approx(line.opening_market_value, abs=TOLERANCE)
        assert face == pytest.approx(state.portfolio.opening_faces[line.line_id], abs=TOLERANCE)
    assert state.carrying_value("EQ") == pytest.approx(40.0, abs=TOLERANCE)
    assert state.valued_quantity("EQ") == pytest.approx(0.4, abs=1e-15)


def test_opening_inventory_matches_encumbrance() -> None:
    """At market value: repo pool T5 25.00 + T10 20.00 = 45.00; custodian A 3.75 and B 2.25
    of T2; unencumbered Treasuries T2 24.00 + T5 15.00 = 39.00; equity 40.00 free.

    Face of each holding = market value / (dirty / 100): for T5 at the as-of dirty price
    101.14465, 25 / 1.0114465 = 24.71708 and 15 / 1.0114465 = 14.83025."""
    state = open_reference().state
    values = state.value_by_line_and_location()
    pool = values[("T5", REPO_POOL)] + values[("T10", REPO_POOL)]
    assert pool == pytest.approx(45.0, abs=TOLERANCE)
    assert values[("T2", custodian(DEALER_A))] == pytest.approx(3.75, abs=TOLERANCE)
    assert values[("T2", custodian(DEALER_B))] == pytest.approx(2.25, abs=TOLERANCE)
    unencumbered = values[("T2", FREE)] + values[("T5", FREE)]
    assert unencumbered == pytest.approx(39.0, abs=TOLERANCE)
    assert values[("EQ", FREE)] == pytest.approx(40.0, abs=TOLERANCE)
    dirty_t5 = state.portfolio.note("T5").dirty_price(state.context()) / PRICE_BASIS
    assert state.inventory.at("T5", REPO_POOL) == pytest.approx(25.0 / dirty_t5, abs=1e-12)
    assert state.inventory.check().passed


def test_opening_derivatives_at_zero() -> None:
    """Derivatives open at zero: no receivable or payable, netting-set values zero, every
    trade within 1e-10 of zero at the as-of close."""
    opened = open_reference()
    state = opened.state
    for dealer in (DEALER_A, DEALER_B):
        assert state.ledger.balance(Account(AccountType.DERIVATIVE_RECEIVABLE, dealer)) == 0.0
        assert state.ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer)) == 0.0
        assert state.netting_set_values()[dealer] == 0.0
    for check in opened.report.inception.derivative_values:
        assert abs(check.value) <= 1e-10


def test_superseded_pledge_is_refused_with_its_deficits() -> None:
    """Only 5.00 of T2 posted (3.10 and 1.90), valued at 98%:
    dealer A 3.60 - 3.10 x 0.98 = 3.60 - 3.038 = 0.562;
    dealer B 2.10 - 1.90 x 0.98 = 2.10 - 1.862 = 0.238. Nothing is adjusted."""
    with pytest.raises(OpeningInfeasibleError) as caught:
        open_institution(superseded_pledge_config(), reference_parameters())
    error = caught.value
    assert set(error.failures) == {"independent_amount.dealer_a", "independent_amount.dealer_b"}
    report = error.feasibility
    assert report.check("independent_amount.dealer_a").deficit == pytest.approx(0.562, abs=1e-12)
    assert report.check("independent_amount.dealer_b").deficit == pytest.approx(0.238, abs=1e-12)
    posted = {
        position.dealer_id: position.posted_securities for position in report.independent_amounts
    }
    assert posted == {DEALER_A: 3.10, DEALER_B: 1.90}


def test_plain_opening_has_round_values() -> None:
    """Zero rates: dirty prices are 100, so face equals market value (T2 30, T5 40, T10 20);
    coupons and swap fixed rates are zero; the independent-amount requirements stay at the
    configured 3.60 and 2.10, although the zero-coupon fixed legs have a duration of
    1834 / 365 = 5.0247 years on the plain curve."""
    opened = open_plain()
    state = opened.state
    assert state.nav() == pytest.approx(100.0, abs=TOLERANCE)
    for line, value in (("T2", 30.0), ("T5", 40.0), ("T10", 20.0)):
        assert state.valued_quantity(line) == pytest.approx(value, abs=1e-12)
        assert state.portfolio.note(line).coupon_rate == 0.0
    assert all(swap.fixed_rate == 0.0 for swap in state.portfolio.swaps)
    requirements = {
        p.dealer_id: p.requirement for p in opened.report.feasibility.independent_amounts
    }
    assert requirements[DEALER_A] == pytest.approx(3.60, abs=1e-12)
    assert requirements[DEALER_B] == pytest.approx(2.10, abs=1e-12)
    durations = [check.duration_years for check in opened.report.inception.duration_buckets]
    assert all(math.isclose(d, 1834 / 365, abs_tol=1e-12) for d in durations)


def test_plain_opening_with_bucket_check_is_refused() -> None:
    """The bucket check, required by default, fails on the plain curve and is named."""
    with pytest.raises(OpeningInfeasibleError) as caught:
        open_institution(reference_config(), plain_parameters())
    assert set(caught.value.failures) == {
        "inception.duration_bucket.A-OIS",
        "inception.duration_bucket.B-OIS",
    }


def test_daily_summary_is_plain_data() -> None:
    """The day-0 summary: free cash 10, assets 140, liabilities 40, NAV 100, no P&L."""
    state = open_reference().state
    record = state.daily_summary(0).as_record()
    assert record["date"] == "2025-12-31"
    assert record["free_cash"] == pytest.approx(10.0, abs=TOLERANCE)
    assert record["total_assets"] == pytest.approx(140.0, abs=TOLERANCE)
    assert record["nav"] == pytest.approx(100.0, abs=TOLERANCE)
    assert record["pnl_clean_price"] == 0.0
    assert record["insolvent"] is False
    assert record["liquidity_failure"] is False
    assert all(isinstance(v, str | int | float | bool) or v is None for v in record.values())


def test_liquidity_failure_is_recorded_once() -> None:
    state = open_reference().state
    record = LiquidityFailureRecord(
        day=5,
        position=state.ledger.entries[0].position,
        obligation="overnight_principal",
        counterparty="repo_lender",
        unmet_amount=1.0,
        free_cash=state.free_cash(),
        free_inventory_value=state.free_inventory_value(),
        nav=state.nav(),
    )
    state.record_liquidity_failure(record)
    assert state.liquidity_failure == record
    assert state.daily_summary(0).liquidity_failure
    with pytest.raises(StateError):
        state.record_liquidity_failure(record)
    assert state.ledger.balance(FREE_CASH) == pytest.approx(10.0, abs=TOLERANCE)
