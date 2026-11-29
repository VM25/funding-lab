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

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.schema import FundConfig
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL, custodian
from marginbound.institution.opening import (
    OpenedInstitution,
    OpeningInfeasibleError,
    open_institution,
)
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
    configured 3.60 and 2.10. Every discount factor is one, so the annuity-style fixed-leg
    duration is the accrual-weighted mean payment time,
    (372 x 365 + 737 x 365 + 1105 x 366 + 1470 x 367 + 1834 x 364) / (365 x 1827)
    = 2016281 / 666855 = 3.0236 years, inside the 2-to-5-year bucket."""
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
    checks = opened.report.inception.duration_buckets
    assert all(math.isclose(c.duration_years, 2016281 / 666855, abs_tol=1e-12) for c in checks)
    assert all(check.passed for check in checks)


def test_plain_opening_passes_the_bucket_check() -> None:
    """With the bucket check required (the default) the plain setting opens: its 3.0236-year
    duration is in the configured bucket, and the opened state equals the one opened
    with the check switched off."""
    required = open_institution(reference_config(), plain_parameters())
    assert required.report.inception.passed
    relaxed = open_institution(
        reference_config(), plain_parameters(), require_duration_buckets=False
    )
    assert required.state.nav() == pytest.approx(relaxed.state.nav(), abs=TOLERANCE)
    assert required.state.ledger.total_assets() == pytest.approx(
        relaxed.state.ledger.total_assets(), abs=TOLERANCE
    )


def _level_parameters(rate: float) -> ParameterFile:
    """The calibrated parameter file with every Treasury node at one rate; the short
    spread is restated as r_cc - z(0.25), as the spread model requires."""
    base = reference_parameters()
    as_of = base.as_of.model_copy(
        update={
            "node_values": tuple(rate for _ in base.as_of.node_values),
            "short_spread": base.as_of.overnight.r_cc - rate,
        }
    )
    return base.model_copy(update={"as_of": as_of})


def test_bucket_check_fails_and_is_named_on_a_steep_curve() -> None:
    """Treasury nodes at 70%, so the SOFR zero rate is about 70% from one year on:
    discount factors fall by about e^-0.7 a year, so the coupons' duration falls below two
    years and the 2-to-5-year bucket fails for
    both swaps. Only the bucket checks fail; switched off, the opening goes ahead and still
    reports them."""
    parameters = _level_parameters(0.70)
    with pytest.raises(OpeningInfeasibleError) as caught:
        open_institution(reference_config(), parameters)
    assert set(caught.value.failures) == {
        "inception.duration_bucket.A-OIS",
        "inception.duration_bucket.B-OIS",
    }
    durations = [check.duration_years for check in caught.value.inception.duration_buckets]
    assert all(1.5 < d < 2.0 for d in durations)
    opened = open_institution(reference_config(), parameters, require_duration_buckets=False)
    assert not any(check.passed for check in opened.report.inception.duration_buckets)
    assert opened.report.reconciliation.passed


def _with_opening_accrued_interest() -> FundConfig:
    """Reference configuration with 0.02, 0.03 and 0.05 accrued on the overnight, term_1
    and term_2 repo tranches at the as-of close."""
    data = reference_config().model_dump(mode="json")
    accrued = {"overnight": 0.02, "term_1": 0.03, "term_2": 0.05}
    for tranche in data["repo"]["tranches"]:
        tranche["opening_accrued_interest"] = accrued[tranche["tranche_id"]]
    return FundConfig.model_validate(data)


def _assert_report_matches_ledger(opened: OpenedInstitution) -> None:
    state = opened.state
    ledger = state.ledger
    report = opened.report.feasibility
    sheet = report.balance_sheet
    configuration = state.configuration
    assert sheet.total_assets == pytest.approx(ledger.total_assets(), abs=TOLERANCE)
    assert sheet.total_liabilities == pytest.approx(ledger.total_liabilities(), abs=TOLERANCE)
    assert sheet.nav == pytest.approx(state.nav(), abs=TOLERANCE)
    leverage = state.leverage()
    assert sheet.leverage is not None and leverage is not None
    assert sheet.leverage == pytest.approx(leverage, abs=TOLERANCE)
    threshold = configuration.failure.insolvency_nav_threshold
    assert report.check("balance_sheet.nav").surplus == pytest.approx(
        state.nav() - threshold, abs=TOLERANCE
    )
    condition = report.check("standby.nav_condition")
    fraction = configuration.standby.min_nav_fraction
    assert condition.requirement == pytest.approx(fraction * state.nav(), abs=TOLERANCE)
    assert condition.surplus == pytest.approx((1.0 - fraction) * state.nav(), abs=TOLERANCE)
    owed = sum(
        ledger.balance(Account(AccountType.REPO_PRINCIPAL, t.tranche_id))
        + ledger.balance(Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, t.tranche_id))
        for t in configuration.repo.tranches
    )
    assert report.check("repo.coverage").requirement == pytest.approx(owed, abs=TOLERANCE)


def test_opening_accrued_interest_agrees_with_the_ledger() -> None:
    """With 0.10 of repo interest accrued at the as-of close the configuration's report and
    the ledger opening agree to 1e-9: assets 140.00, liabilities 40.10, NAV 99.90, leverage
    1.401401, and the NAV-dependent margins (NAV 99.90 above the zero threshold, standby
    condition 29.97 above 0.7 x 99.90) and the repo requirement 40.10."""
    opened = open_institution(_with_opening_accrued_interest(), reference_parameters())
    _assert_report_matches_ledger(opened)
    state = opened.state
    assert state.nav() == pytest.approx(99.90, abs=TOLERANCE)
    assert state.ledger.total_liabilities() == pytest.approx(40.10, abs=TOLERANCE)
    assert state.leverage() == pytest.approx(140.0 / 99.90, abs=TOLERANCE)
    accrued = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "term_2")
    assert state.ledger.balance(accrued) == pytest.approx(0.05, abs=TOLERANCE)
    assert opened.report.reconciliation.passed


def test_reference_opening_agrees_with_the_ledger() -> None:
    """Regression: without accrued interest the reference opening is unchanged, NAV 100.00,
    leverage 1.40, standby condition 30.00 above 70.00, and the report equals the ledger."""
    opened = open_reference()
    _assert_report_matches_ledger(opened)
    report = opened.report.feasibility
    assert report.balance_sheet.repo_accrued_interest == 0.0
    assert report.balance_sheet.nav == pytest.approx(100.0, abs=1e-12)
    assert report.balance_sheet.leverage == pytest.approx(1.40, abs=1e-12)
    assert report.check("standby.nav_condition").surplus == pytest.approx(30.0, abs=1e-12)
    assert report.check("repo.coverage").requirement == pytest.approx(40.0, abs=1e-12)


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
