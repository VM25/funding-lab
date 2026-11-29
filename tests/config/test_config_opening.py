from typing import Any

import pytest
from config_testing import CONFIG_DIR, reference_config, scaled, with_inventory
from hypothesis import given, settings
from hypothesis import strategies as st

from marginbound.config.opening import Status, opening_report, treasury_valuation_percentage
from marginbound.config.schema import FundConfig, load_fund_config


@pytest.fixture
def reference() -> FundConfig:
    return reference_config()


def _reference_inventory() -> list[dict[str, Any]]:
    return [
        {"line_id": "T2", "location": "free", "market_value": 24.0},
        {"line_id": "T2", "location": "custodian", "dealer_id": "dealer_a", "market_value": 3.75},
        {"line_id": "T2", "location": "custodian", "dealer_id": "dealer_b", "market_value": 2.25},
        {"line_id": "T5", "location": "free", "market_value": 15.0},
        {"line_id": "T5", "location": "repo_pool", "market_value": 25.0},
        {"line_id": "T10", "location": "repo_pool", "market_value": 20.0},
        {"line_id": "EQ", "location": "free", "market_value": 40.0},
    ]


def _short_independent_amount(reference: FundConfig) -> FundConfig:
    """5.00 of T2 pledged: 3.10 x 0.98 = 3.038 against 3.60 and 1.90 x 0.98 = 1.862
    against 2.10, deficits 0.562 and 0.238."""
    inventory = _reference_inventory()
    inventory[0]["market_value"] = 25.0
    inventory[1]["market_value"] = 3.10
    inventory[2]["market_value"] = 1.90
    return with_inventory(reference, inventory)


def test_reference_is_feasible_with_exact_figures(reference: FundConfig) -> None:
    report = opening_report(reference)
    assert report.feasible
    sheet = report.balance_sheet
    assert sheet.total_assets == pytest.approx(140.0, abs=1e-12)
    assert sheet.total_liabilities == pytest.approx(40.0, abs=1e-12)
    assert sheet.nav == pytest.approx(100.0, abs=1e-12)
    assert sheet.leverage == pytest.approx(1.40, abs=1e-12)
    assert report.unencumbered_treasuries == pytest.approx(39.0, abs=1e-12)

    repo = report.check("repo.coverage")
    assert repo.provided == pytest.approx(42.75, abs=1e-12)
    assert repo.requirement == pytest.approx(40.0, abs=1e-12)
    assert report.check("repo.releasable_excess").surplus == pytest.approx(2.895, abs=1e-3)

    dealer_a = report.check("independent_amount.dealer_a")
    assert (dealer_a.provided, dealer_a.requirement) == pytest.approx((3.675, 3.60), abs=1e-12)
    dealer_b = report.check("independent_amount.dealer_b")
    assert (dealer_b.provided, dealer_b.requirement) == pytest.approx((2.205, 2.10), abs=1e-12)

    lender = report.check("lender.exposure")
    assert (lender.requirement, lender.provided) == pytest.approx((60.0, 40.0), abs=1e-12)
    assert report.uncommitted_cap == pytest.approx(60.0, abs=1e-12)
    assert all(check.status is Status.PASS for check in report.date_checks)

    assert report.repo_pool == pytest.approx(45.0, abs=1e-12)
    assert dict(report.unencumbered_by_line) == pytest.approx(
        {"T2": 24.0, "T5": 15.0, "T10": 0.0}, abs=1e-12
    )
    hedge = report.hedge
    assert hedge.treasury_sensitivity_per_bp == pytest.approx(0.0401, abs=1e-12)
    assert hedge.swap_sensitivity_per_bp == pytest.approx(0.0276, abs=1e-12)
    assert hedge.hedge_ratio == pytest.approx(0.0276 / 0.0401, abs=1e-12)


def test_reference_valuation_percentages(reference: FundConfig) -> None:
    """Residual maturity at 2025-12-31: T2 2.00 years, T5 5.04 years, T10 9.87 years."""
    terms = reference.agreement("dealer_a").independent_amount
    as_of = reference.time.as_of
    percentages = {
        line.line_id: treasury_valuation_percentage(line, terms, as_of)
        for line in reference.treasuries
    }
    assert percentages == {"T2": 0.98, "T5": 0.96, "T10": 0.96}


def test_five_year_note_posted_as_independent_amount(reference: FundConfig) -> None:
    """5.00 of T5 at Dealer A is valued at 96%, 4.80, against a requirement of 3.60."""
    inventory = _reference_inventory()
    inventory[0]["market_value"] = 27.75
    del inventory[1]
    inventory[2]["market_value"] = 10.0
    inventory.insert(
        3, {"line_id": "T5", "location": "custodian", "dealer_id": "dealer_a", "market_value": 5.0}
    )
    report = opening_report(with_inventory(reference, inventory))
    dealer_a = report.check("independent_amount.dealer_a")
    assert dealer_a.provided == pytest.approx(4.80, abs=1e-12)
    assert dealer_a.status is Status.PASS
    assert report.feasible


def test_cash_independent_amount_counts_at_full_value(reference: FundConfig) -> None:
    """Dealer B holds 2.25 of T2 plus 0.50 cash: 2.205 + 0.50 = 2.705; free cash 9.50."""
    data = reference.model_dump(mode="json")
    data["opening_cash"] = 9.5
    data["cash_independent_amounts"] = [{"dealer_id": "dealer_b", "amount": 0.5}]
    report = opening_report(FundConfig.model_validate(data))
    assert report.check("independent_amount.dealer_b").provided == pytest.approx(2.705, abs=1e-12)
    assert report.balance_sheet.nav == pytest.approx(100.0, abs=1e-12)
    assert report.balance_sheet.cash_independent_amount == pytest.approx(0.5, abs=1e-12)
    assert report.feasible


def test_lender_exposure_above_own_cap_is_infeasible(reference: FundConfig) -> None:
    """Incremental borrowing of 21 against headroom 20: exposure 61 against a cap of 60."""
    data = reference.model_dump(mode="json")
    data["uncommitted"]["opening_drawn"] = 21.0
    data["opening_cash"] = 31.0
    report = opening_report(FundConfig.model_validate(data))
    lender = report.check("lender.exposure")
    assert (lender.requirement, lender.provided) == pytest.approx((60.0, 61.0), abs=1e-12)
    assert lender.status is Status.FAIL
    assert report.check("repo.coverage").status is Status.FAIL


def test_short_independent_amount_is_infeasible(reference: FundConfig) -> None:
    report = opening_report(_short_independent_amount(reference))
    assert not report.feasible
    dealer_a = report.check("independent_amount.dealer_a")
    dealer_b = report.check("independent_amount.dealer_b")
    assert dealer_a.status is Status.FAIL
    assert dealer_b.status is Status.FAIL
    assert dealer_a.deficit == pytest.approx(0.562, abs=1e-12)
    assert dealer_b.deficit == pytest.approx(0.238, abs=1e-12)
    failing = {check.name for check in report.checks if check.status is Status.FAIL}
    assert failing == {"independent_amount.dealer_a", "independent_amount.dealer_b"}


def test_report_leaves_inputs_unchanged(reference: FundConfig) -> None:
    variant = _short_independent_amount(reference)
    before = variant.model_dump()
    opening_report(variant)
    assert variant.model_dump() == before


def test_double_pledging_is_infeasible(reference: FundConfig) -> None:
    inventory = _reference_inventory()
    inventory.append({"line_id": "T10", "location": "standby_pool", "market_value": 5.0})
    report = opening_report(with_inventory(reference, inventory))
    check = report.check("inventory.T10")
    assert check.status is Status.FAIL
    assert check.surplus == pytest.approx(5.0, abs=1e-12)
    assert "more than once" in check.note
    assert not report.feasible


def test_unallocated_holding_is_infeasible(reference: FundConfig) -> None:
    inventory = _reference_inventory()
    inventory[3]["market_value"] = 14.0
    check = opening_report(with_inventory(reference, inventory)).check("inventory.T5")
    assert check.status is Status.FAIL
    assert check.surplus == pytest.approx(-1.0, abs=1e-12)


def test_ineligible_collateral_is_reported(reference: FundConfig) -> None:
    inventory = _reference_inventory()
    inventory[-1]["market_value"] = 30.0
    inventory.append({"line_id": "EQ", "location": "repo_pool", "market_value": 10.0})
    report = opening_report(with_inventory(reference, inventory))
    check = report.check("collateral.eligibility")
    assert check.status is Status.FAIL
    assert check.provided == pytest.approx(10.0, abs=1e-12)
    assert report.check("repo.coverage").provided == pytest.approx(42.75, abs=1e-12)


def _with_change(config: FundConfig, path: tuple[str | int, ...], value: Any) -> FundConfig:
    data = config.model_dump(mode="json")
    node: Any = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return FundConfig.model_validate(data)


def test_maturity_on_holiday_is_rejected(reference: FundConfig) -> None:
    variant = _with_change(reference, ("repo", "tranches", 1, "maturity", "date"), "2026-01-19")
    report = opening_report(variant)
    assert not report.feasible
    assert report.check("calendar").status is Status.FAIL
    failed = [check for check in report.date_checks if check.status is Status.FAIL]
    assert [check.item for check in failed] == ["repo term_1 maturity"]
    assert "not a business day" in failed[0].note


def test_treasury_maturity_on_holiday_is_rejected(reference: FundConfig) -> None:
    data = reference.model_dump(mode="json")
    data["treasuries"][0]["maturity"] = "2026-02-16"
    data["treasuries"][0]["coupon_month_days"] = ["02-16", "08-16"]
    data["treasuries"][0]["coupon_payments"] = [{"date": "2026-02-16", "day": 30}]
    report = opening_report(FundConfig.model_validate(data))
    assert not report.feasible
    failed = {check.item for check in report.date_checks if check.status is Status.FAIL}
    assert failed == {"T2 maturity", "T2 coupon"}


def test_stated_day_index_mismatch_is_rejected(reference: FundConfig) -> None:
    variant = _with_change(reference, ("standby", "fee_payment", "day"), 22)
    report = opening_report(variant)
    assert not report.feasible
    failed = [check for check in report.date_checks if check.status is Status.FAIL]
    assert [check.item for check in failed] == ["standby commitment fee"]


def test_unlisted_coupon_is_rejected(reference: FundConfig) -> None:
    variant = _with_change(reference, ("treasuries", 1, "coupon_payments"), [])
    failed = [c for c in opening_report(variant).date_checks if c.status is Status.FAIL]
    assert [check.item for check in failed] == ["T5 coupon"]


def test_unadjusted_weekend_swap_maturity_is_rejected(reference: FundConfig) -> None:
    variant = _with_change(reference, ("trades", 1, "period_end_convention"), "unadjusted")
    failed = [c for c in opening_report(variant).date_checks if c.status is Status.FAIL]
    assert [check.item for check in failed] == ["A-OIS maturity"]


def _statuses(config: FundConfig) -> tuple[tuple[str, Status], ...]:
    report = opening_report(config)
    return tuple((check.name, check.status) for check in report.checks) + tuple(
        (check.item, check.status) for check in report.date_checks
    )


@settings(max_examples=60, deadline=None)
@given(factor=st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False))
def test_common_scaling_preserves_every_status(factor: float) -> None:
    reference = load_fund_config(CONFIG_DIR / "reference.json")
    for config in (reference, _short_independent_amount(reference)):
        assert _statuses(scaled(config, factor)) == _statuses(config)
