import types
import typing
from pathlib import Path
from typing import Any

import pytest
from config_testing import CONFIG_DIR, FUND_PRESET_PATHS, reference_config, with_inventory
from pydantic import BaseModel, ValidationError

from marginbound.config.schema import (
    CASH_DEADLINE_PAYMENT_ORDER,
    CASH_DEADLINE_RECEIPT_ORDER,
    CashCollateralScope,
    CashDeadlinePayment,
    ClaimPart,
    CollateralInterestSettlement,
    ConfigError,
    CostLevel,
    DeficitCashPayment,
    FundConfig,
    InterestPaidWith,
    LenderObligation,
    OvernightIndexSwap,
    RegimeSet,
    StandbyCondition,
    UnwindApplication,
    coverage_deficit_order,
    fund_config_json,
    load_fund_config,
    load_regime_set,
    regime_set_json,
)


@pytest.fixture
def reference() -> FundConfig:
    return reference_config()


def test_every_fund_preset_is_listed() -> None:
    assert len(FUND_PRESET_PATHS) == 13


@pytest.mark.parametrize("path", FUND_PRESET_PATHS, ids=lambda path: path.stem)
def test_fund_preset_json_round_trip(path: Path) -> None:
    config = load_fund_config(path)
    assert FundConfig.model_validate_json(config.model_dump_json()) == config
    assert path.read_text(encoding="utf-8") == fund_config_json(config)


def test_regime_preset_json_round_trip() -> None:
    regimes = load_regime_set(CONFIG_DIR / "regimes.json")
    assert RegimeSet.model_validate_json(regimes.model_dump_json()) == regimes
    assert (CONFIG_DIR / "regimes.json").read_text(encoding="utf-8") == regime_set_json(regimes)
    assert regimes.onset_day == 5
    tightened = regimes.regime("tightened")
    assert (tightened.overnight_rollover_onset, tightened.overnight_rollover_after) == (0.5, 1.0)
    assert tightened.uncommitted_availability == 0.0
    assert (tightened.repo_haircut, tightened.haircut_effective_lag_days) == (0.07, 1)
    assert [regime.name for regime in regimes.regimes] == ["normal", "tightened", "severe"]
    severe = regimes.regime("severe")
    assert severe.repo_haircut == 0.10
    assert severe.ia_multiplier == 1.5
    assert severe.liquidation_cost is CostLevel.SEVERE
    assert not severe.term_renewal


def _inventory(reference: FundConfig) -> list[dict[str, Any]]:
    return [entry.model_dump(mode="json") for entry in reference.inventory]


def test_duplicate_inventory_entry_is_rejected(reference: FundConfig) -> None:
    inventory = _inventory(reference)
    inventory.append(dict(inventory[-2]))
    with pytest.raises(ValidationError, match="duplicate inventory entry"):
        with_inventory(reference, inventory)


def test_negative_inventory_is_rejected(reference: FundConfig) -> None:
    inventory = _inventory(reference)
    inventory[0]["market_value"] = -1.0
    with pytest.raises(ValidationError):
        with_inventory(reference, inventory)


def test_unknown_dealer_and_line_are_rejected(reference: FundConfig) -> None:
    inventory = _inventory(reference)
    inventory[1]["dealer_id"] = "dealer_c"
    with pytest.raises(ValidationError, match="unknown dealer"):
        with_inventory(reference, inventory)
    inventory = _inventory(reference)
    inventory[0]["line_id"] = "T30"
    with pytest.raises(ValidationError, match="unknown line"):
        with_inventory(reference, inventory)


def test_custodian_entry_needs_dealer(reference: FundConfig) -> None:
    inventory = _inventory(reference)
    del inventory[1]["dealer_id"]
    with pytest.raises(ValidationError, match="dealer_id"):
        with_inventory(reference, inventory)


def test_extra_fields_are_forbidden(reference: FundConfig) -> None:
    data = reference.model_dump(mode="json")
    data["repo"]["haircut_override"] = 0.0
    with pytest.raises(ValidationError):
        FundConfig.model_validate(data)


def test_models_are_frozen(reference: FundConfig) -> None:
    with pytest.raises(ValidationError):
        reference.repo.haircut = 0.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("repo", "haircut"), 1.0),
        (("standby", "equity_max_share_of_drawn"), 1.5),
        (("agreements", 0, "close_out", "recovery_rate"), -0.1),
        (("trades", 0, "notional"), 0.0),
        (("time", "start"), "2026-01-05"),
        (("time", "holidays"), ["2026-01-19", "2026-01-01"]),
        (("schema_version",), 1),
        (("trades", 0, "settlement_date"), "2025-12-31"),
        (("trades", 1, "effective", "date"), "2025-12-31"),
        (("trades", 1, "duration_bucket"), "above_5y"),
        (("trades", 1, "duration_bucket"), "below_2y"),
        (("trades", 1, "first_order_sensitivity_per_bp"), 0.0006),
        (("trades", 1, "maturity"), "2026-01-31"),
        (("trades", 1, "maturity"), "2036-01-05"),
        (("trades", 1, "maturity"), "2033-01-05"),
        (("repo", "tranches", 1, "maturity"), {"date": "2025-12-31", "day": 0}),
        (("standby", "fee_payment"), {"date": "2025-12-31", "day": 0}),
        (("standby", "call_threshold"), -0.1),
        (("agreements", 0, "close_out", "ia_offsets_estate_claim"), True),
        (("failure", "partial_payment"), True),
        (("repo", "term_prepayment_allowed"), True),
        (("standby", "haircuts_fixed"), False),
        (("repo", "deficit_rule", "securities_deadline"), "19:00:00"),
        (("repo", "deficit_rule", "cash_deadline"), "17:00:00"),
        (("repo", "deficit_rule", "election_time"), "10:00:00"),
        (("repo", "deficit_rule", "remainder"), "securities_at_cash_deadline"),
        (("repo", "cash_margin", "scope"), "dealer_requirement"),
        (("repo", "cash_margin", "interest_paid_with"), "standby_interest"),
        (("repo", "cash_margin", "release_in_full_on_full_repayment"), False),
        (("repo", "cash_margin", "release_excess_on_request"), False),
        (("repo", "cash_margin", "release_payment_lag_days"), 0),
        (("repo", "cash_margin", "valuation"), 0.0),
        (("repo", "unwind_term_maturity_lead_days"), 2),
        (("repo", "unwind_flagged_releasable"), True),
        (("repo", "unwind_lender_due_scope"), ["repo", "repo"]),
        (("repo", "unwind_application_order"), ["free_cash", "lender_due_today"]),
        (("standby", "cash_margin", "interest_paid_with"), "overnight_repo_interest"),
        (("standby", "deficit_rule", "securities_deadline"), "14:00:00"),
        (
            ("standby", "commitment_conditions"),
            ["no_liquidity_failure", "nav_floor", "eligible_collateral_delivered"],
        ),
        (("standby", "draw_conditions"), ["nav_floor"]),
        (("standby", "failed_condition_effect"), "no_draw_or_renewal_from_failure_day"),
        (("agreements", 0, "independent_amount", "cash_collateral", "scope"), "pool_as_a_whole"),
        (
            ("agreements", 0, "independent_amount", "cash_collateral", "interest_paid_with"),
            "overnight_repo_interest",
        ),
        (
            ("agreements", 0, "independent_amount", "cash_collateral", "release_request_time"),
            "11:00:00",
        ),
        (
            ("agreements", 0, "close_out", "ia_held_by_dealer_claim_split"),
            ["posted_collateral", "independent_amount", "replacement_cost"],
        ),
        (
            ("agreements", 0, "close_out", "ia_held_by_dealer_claim_split"),
            ["independent_amount", "replacement_cost"],
        ),
        (("sales", "coupon_treatment"), "proceeds_include_coupons"),
        (("sales", "cost_and_limit_day"), "settlement_day"),
        (("sales", "excluded_coupon_booking"), "included_in_proceeds"),
        (("repo", "cash_margin", "interest_settlement"), "with_collateral_interest"),
        (("repo", "cash_margin", "unnetted_interest_payment_lag_days"), None),
        (("repo", "cash_margin", "unnetted_interest_payment_time"), "15:15:00"),
        (("standby", "cash_margin", "interest_settlement"), "with_collateral_interest"),
        (
            ("agreements", 0, "independent_amount", "cash_collateral", "interest_settlement"),
            "netted_when_covered_else_next_securities_window",
        ),
        (
            (
                "agreements",
                1,
                "independent_amount",
                "cash_collateral",
                "unnetted_interest_payment_lag_days",
            ),
            1,
        ),
        (("repo", "coverage_pro_forma_payments"), "none"),
        (("repo", "coverage_pro_forma_unwinds"), False),
        (("standby", "coverage_pro_forma_payments"), "none"),
        (("repo", "maturity_settlement"), "free_of_payment"),
        (("repo", "maturity_deadline"), "18:45:00"),
        (("repo", "unwind_lender_due_amounts"), "all_amounts_due_today"),
        (("repo", "unwind_deficit_cash_part"), "covered_by_proceeds"),
        (("repo", "unwind_acceptance_coupons"), "cum_coupon"),
        (("cash_deadline", "time"), "18:00:00"),
        (("cash_deadline", "receipts_after_payments"), False),
        (
            ("cash_deadline", "payment_order"),
            [
                "variation_margin",
                "coverage_deficit_cash",
                "close_out_owed_by_fund",
                "collateral_interest",
                "commitment_fee",
            ],
        ),
        (("cash_deadline", "payment_order"), ["coverage_deficit_cash", "variation_margin"]),
        (
            ("cash_deadline", "receipt_order"),
            ["collateral_interest", "variation_margin", "close_out_owed_to_fund"],
        ),
        (("cash_deadline", "coverage_deficit_order", 0, "dealer_id"), "dealer_a"),
        (("cash_deadline", "coverage_deficit_order", 2, "dealer_id"), None),
        (("cash_deadline", "coverage_deficit_order", 3, "dealer_id"), "dealer_a"),
        (("cash_deadline", "coverage_deficit_order", 3, "dealer_id"), "dealer_c"),
        (("agreements", 1, "close_out", "settlement_time"), "18:00:00"),
        (("standby", "fee_payment_time"), "18:00:00"),
        (("failure", "partial_settlement_exception"), "none"),
    ],
)
def test_field_bounds(reference: FundConfig, path: tuple[str | int, ...], value: Any) -> None:
    data = reference.model_dump(mode="json")
    node: Any = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValidationError):
        FundConfig.model_validate(data)


def test_committed_tranche_needs_maturity(reference: FundConfig) -> None:
    data = reference.model_dump(mode="json")
    data["repo"]["tranches"][1]["maturity"] = None
    with pytest.raises(ValidationError, match="maturity"):
        FundConfig.model_validate(data)


def test_load_errors_are_config_errors(tmp_path: Any) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(ConfigError):
        load_fund_config(missing)
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_fund_config(broken)
    with pytest.raises(ConfigError):
        load_fund_config(CONFIG_DIR / "regimes.json")


def test_forward_settling_inside_the_window_is_rejected(reference: FundConfig) -> None:
    data = reference.model_dump(mode="json")
    data["trades"][0]["settlement_date"] = "2026-02-27"
    with pytest.raises(ValidationError, match="inside the horizon"):
        FundConfig.model_validate(data)


def test_short_swap_cannot_claim_the_middle_bucket(reference: FundConfig) -> None:
    """A one-year annual swap has one fixed coupon, so a fixed-leg duration of at most one
    year at any par rate."""
    data = reference.model_dump(mode="json")
    data["trades"][1]["maturity"] = "2027-01-05"
    with pytest.raises(ValidationError, match="duration bucket"):
        FundConfig.model_validate(data)


def test_swap_annuity_bound_at_the_sanity_par_rate(reference: FundConfig) -> None:
    """At a 10% par rate a 5-year annual swap has an annuity of 3.79 years and a 10-year
    one 6.14 years, so 4.6e-4 per basis point fits the 5-year swap only."""
    swap = reference.trades[1]
    assert isinstance(swap, OvernightIndexSwap)
    lower, upper = swap.annuity_bounds_years
    assert (round(lower, 2), round(upper, 2)) == (3.79, 5.0)
    data = reference.model_dump(mode="json")
    data["trades"][1]["maturity"] = "2036-01-05"
    data["trades"][1]["duration_bucket"] = "above_5y"
    with pytest.raises(ValidationError, match=r"annuity of 4.60 years, outside \[6.14, 10.00\]"):
        FundConfig.model_validate(data)


def test_swap_duration_bounds_are_those_of_the_fixed_coupons_alone(
    reference: FundConfig,
) -> None:
    """Annuity-style fixed-leg duration of n = 4.9993 level annual coupons (tenor 1826 days
    over 365.25): (n + 1) / 2 = 3.00 years at a zero rate and
    1.1 / 0.1 - n / (1.1^n - 1) = 2.81 years at the 10% sanity bound. With the notional the
    duration would have been near the annuity (4.6 years); the coupons alone sit well
    inside the 2-to-5-year bucket. The stated 4.6e-4 per basis point is the annuity of a
    level curve at 2.84%, whose coupon duration is 2.94 years."""
    swap = reference.trades[1]
    assert isinstance(swap, OvernightIndexSwap)
    n = 1826 / 365.25
    lower, upper = swap.duration_bounds_years
    assert upper == pytest.approx((n + 1) / 2, abs=1e-12)
    assert lower == pytest.approx(1.1 / 0.1 - n / (1.1**n - 1), abs=1e-12)
    assert (round(lower, 2), round(upper, 2)) == (2.81, 3.0)
    rate = 0.0284
    annuity = (1 - (1 + rate) ** -n) / rate
    duration = (1 + rate) / rate - n / ((1 + rate) ** n - 1)
    assert annuity == pytest.approx(4.6, abs=1e-3)
    implied = swap.implied_duration_years
    assert implied == pytest.approx(duration, abs=1e-3)
    assert round(implied, 2) == 2.94
    assert swap.duration_bucket.contains(implied)


def test_ten_year_swap_bucket_follows_the_coupon_duration(reference: FundConfig) -> None:
    """A 10-year annual swap (3653 days, 10.0014 periods): coupon duration 4.72 years at 10%
    and 5.50 at zero. An annuity
    of 9.0 years implies a level rate of 1.97% and a duration of 5.34 years, above five;
    an annuity of 7.0 implies 7.07% and 4.94 years, inside the 2-to-5-year bucket."""
    data = reference.model_dump(mode="json")
    data["trades"][1]["maturity"] = "2036-01-05"
    data["trades"][1]["first_order_sensitivity_per_bp"] = 0.0009
    with pytest.raises(ValidationError, match=r"duration of 5.34 years, outside the from_2y"):
        FundConfig.model_validate(data)
    data["trades"][1]["duration_bucket"] = "above_5y"
    long_swap = FundConfig.model_validate(data).trades[1]
    assert isinstance(long_swap, OvernightIndexSwap)
    assert [round(b, 2) for b in long_swap.duration_bounds_years] == [4.72, 5.5]
    assert round(long_swap.implied_duration_years, 2) == 5.34
    data["trades"][1]["first_order_sensitivity_per_bp"] = 0.0007
    with pytest.raises(ValidationError, match=r"duration of 4.94 years, outside the above_5y"):
        FundConfig.model_validate(data)
    data["trades"][1]["duration_bucket"] = "from_2y_to_5y"
    accepted = FundConfig.model_validate(data).trades[1]
    assert isinstance(accepted, OvernightIndexSwap)
    assert accepted.duration_bucket.value == "from_2y_to_5y"


REQUIRED_FIELD_PATHS = (
    # time and date conventions
    "time.as_of",
    "time.start",
    "time.horizon_days",
    "time.closeout_extension_days",
    "time.holidays",
    "time.date_adjustment",
    "time.accrual_periods_adjusted",
    "time.money_market_day_count",
    "time.treasury_accrual_day_count",
    "time.default_intensity_day_count",
    "time.volatility_time",
    # opening balance sheet
    "opening_cash",
    "cash_independent_amounts.amount",
    "treasuries.maturity",
    "treasuries.coupon_month_days",
    "treasuries.coupon_payments",
    "treasuries.coupon_rate_increment",
    "treasuries.face_rule",
    "treasuries.opening_market_value",
    "treasuries.first_order_modified_duration",
    "equity.index_level",
    "equity.opening_market_value",
    "inventory.location",
    # trades
    "trades.position",
    "trades.notional",
    "trades.strike_rule",
    "trades.settlement_date",
    "trades.effective",
    "trades.maturity",
    "trades.period_end_convention",
    "trades.payment_convention",
    "trades.payment_lag_days",
    "trades.fixed_frequency_months",
    "trades.float_frequency_months",
    "trades.day_count",
    "trades.float_index",
    "trades.fixed_rate_rule",
    "trades.duration_bucket",
    "trades.first_order_sensitivity_per_bp",
    # variation margin
    "agreements.variation_margin.valuation_time",
    "agreements.variation_margin.call_lag_days",
    "agreements.variation_margin.call_time",
    "agreements.variation_margin.settlement_time",
    "agreements.variation_margin.threshold",
    "agreements.variation_margin.minimum_transfer_amount",
    "agreements.variation_margin.minimum_transfer_basis",
    "agreements.variation_margin.rounding",
    "agreements.variation_margin.return_rounding",
    "agreements.variation_margin.delivery_rounding",
    "agreements.variation_margin.balance_rule",
    "agreements.variation_margin.eligible_collateral",
    "agreements.variation_margin.interest_index",
    "agreements.variation_margin.interest_spread",
    "agreements.variation_margin.interest_day_count",
    "agreements.variation_margin.interest_accrual_start",
    "agreements.variation_margin.interest_payment_month_offset",
    "agreements.variation_margin.interest_payment_business_day",
    "agreements.variation_margin.interest_payment_time",
    "agreements.variation_margin.interest_payment",
    "agreements.variation_margin.received_cash_use",
    "agreements.variation_margin.received_cash_use_sensitivity",
    "margin_settlement.payment_order",
    "margin_settlement.tie_break",
    "margin_settlement.same_cutoff_netting",
    "margin_settlement.same_cutoff_netting_sensitivity",
    # independent amount
    "agreements.independent_amount.posted_by",
    "agreements.independent_amount.equity_forward_rate",
    "agreements.independent_amount.swap_rates.below_2y",
    "agreements.independent_amount.swap_rates.from_2y_to_5y",
    "agreements.independent_amount.swap_rates.above_5y",
    "agreements.independent_amount.notional_basis",
    "agreements.independent_amount.duration_measurement",
    "agreements.independent_amount.schedule_fixed_for_horizon",
    "agreements.independent_amount.cash_collateral.scope",
    "agreements.independent_amount.cash_collateral.valuation",
    "agreements.independent_amount.cash_collateral.interest_index",
    "agreements.independent_amount.cash_collateral.interest_spread",
    "agreements.independent_amount.cash_collateral.interest_day_count",
    "agreements.independent_amount.cash_collateral.interest_paid_with",
    "agreements.independent_amount.cash_collateral.interest_settlement",
    "agreements.independent_amount.cash_collateral.unnetted_interest_payment_lag_days",
    "agreements.independent_amount.cash_collateral.unnetted_interest_payment_time",
    "agreements.independent_amount.cash_collateral.release_excess_on_request",
    "agreements.independent_amount.cash_collateral.release_request_time",
    "agreements.independent_amount.cash_collateral.release_in_full_on_full_repayment",
    "agreements.independent_amount.cash_collateral.release_payment_lag_days",
    "agreements.independent_amount.cash_collateral.release_payment_time",
    "agreements.independent_amount.treasury_valuation.lower_years",
    "agreements.independent_amount.treasury_valuation.upper_years",
    "agreements.independent_amount.treasury_valuation.upper_inclusive",
    "agreements.independent_amount.treasury_valuation.percentage",
    "agreements.independent_amount.valuation_measurement",
    "agreements.independent_amount.custody",
    "agreements.independent_amount.custody_sensitivity",
    "agreements.independent_amount.test_time",
    "agreements.independent_amount.test_marks",
    "agreements.independent_amount.call_threshold",
    "agreements.independent_amount.deficit_rule.obligation",
    "agreements.independent_amount.deficit_rule.election_time",
    "agreements.independent_amount.deficit_rule.securities_election",
    "agreements.independent_amount.deficit_rule.securities_deadline",
    "agreements.independent_amount.deficit_rule.undelivered_election",
    "agreements.independent_amount.deficit_rule.remainder",
    "agreements.independent_amount.deficit_rule.without_election",
    "agreements.independent_amount.deficit_rule.cash_deadline",
    "agreements.independent_amount.release_request_time",
    "agreements.independent_amount.release_lag_days",
    "agreements.independent_amount.multiplier",
    "agreements.independent_amount.multiplier_notice_days",
    # fund failure, grace and NAV-decline termination
    "agreements.termination.grace_period_days",
    "agreements.termination.grace_sensitivity_days",
    "agreements.termination.grace_obligations",
    "agreements.termination.grace_cure_resources",
    "agreements.termination.grace_suspends_dealer_payments",
    "agreements.termination.grace_blocks_standby",
    "agreements.termination.uncured_failure_date",
    "agreements.termination.secured_funding_grace",
    "agreements.termination.nav_decline_enabled",
    "agreements.termination.nav_decline_fraction",
    "agreements.termination.nav_decline_test_marks",
    "agreements.termination.nav_decline_termination_time",
    "agreements.termination.nav_decline_margin_after_termination",
    "agreements.termination.nav_decline_valuation_lag_days",
    "agreements.termination.nav_decline_settlement_amount",
    "agreements.termination.nav_decline_credit_loss",
    "agreements.termination.nav_decline_settlement_lag_days",
    "agreements.termination.nav_decline_settlement_time",
    "agreements.termination.nav_decline_fund_nonpayment",
    "agreements.termination.nav_decline_ia_release",
    "agreements.termination.nav_decline_ia_free_lag_days",
    # dealer default and close-out
    "agreements.close_out.determination_time",
    "agreements.close_out.margin_after_determination",
    "agreements.close_out.unsettled_calls_void",
    "agreements.close_out.last_settled_valuation_lag_days",
    "agreements.close_out.last_settled_floor_day",
    "agreements.close_out.collateral_before_first_settlement",
    "agreements.close_out.margin_period_days",
    "agreements.close_out.margin_period_sensitivity_days",
    "agreements.close_out.valuation_floor_lag_days",
    "agreements.close_out.unpaid_amounts",
    "agreements.close_out.trade_cash_flow_in_window",
    "agreements.close_out.settlement_amount",
    "agreements.close_out.fund_payment",
    "agreements.close_out.settlement_lag_days",
    "agreements.close_out.settlement_time",
    "agreements.close_out.claim_on_dealer",
    "agreements.close_out.recovery_rate",
    "agreements.close_out.recovery_rate_sensitivities",
    "agreements.close_out.recovery_cash_in_horizon",
    "agreements.close_out.ia_return_lag_days",
    "agreements.close_out.ia_return_after_valuation_lag_days",
    "agreements.close_out.ia_free_lag_days",
    "agreements.close_out.ia_retained_if_fund_unpaid",
    "agreements.close_out.ia_offsets_estate_claim",
    "agreements.close_out.ia_held_by_dealer_treatment",
    "agreements.close_out.ia_held_by_dealer_branch_amount",
    "agreements.close_out.ia_held_by_dealer_fund_owes",
    "agreements.close_out.ia_held_by_dealer_claim_split",
    "agreements.close_out.replace_terminated_hedges",
    # repo
    "repo.tranches.principal",
    "repo.tranches.opening_accrued_interest",
    "repo.tranches.commitment",
    "repo.tranches.maturity",
    "repo.tranches.spread",
    "repo.eligible_collateral",
    "repo.single_pool",
    "repo.haircut",
    "repo.haircut_change_notice_time",
    "repo.haircut_change_lag_days",
    "repo.interest_index",
    "repo.interest_day_count",
    "repo.interest_accrual_start",
    "repo.overnight_interest_payment",
    "repo.term_interest_payment",
    "repo.rollover_decision",
    "repo.rollover_notice_time",
    "repo.rollover_notice_days",
    "repo.term_renewal_notice_days",
    "repo.term_renewal_notice_sensitivity_days",
    "repo.term_renewal_binding",
    "repo.renewal_term_days",
    "repo.renewal_spread",
    "repo.term_prepayment_allowed",
    "repo.coverage_test_time",
    "repo.coverage_marks",
    "repo.coverage_pro_forma_payments",
    "repo.coverage_pro_forma_unwinds",
    "repo.coverage_requirement",
    "repo.call_threshold",
    "repo.deficit_rule.obligation",
    "repo.deficit_rule.election_time",
    "repo.deficit_rule.securities_election",
    "repo.deficit_rule.securities_deadline",
    "repo.deficit_rule.undelivered_election",
    "repo.deficit_rule.remainder",
    "repo.deficit_rule.without_election",
    "repo.deficit_rule.cash_deadline",
    "repo.securities_deadline",
    "repo.cash_deadline",
    "repo.cash_margin.scope",
    "repo.cash_margin.valuation",
    "repo.cash_margin.interest_index",
    "repo.cash_margin.interest_spread",
    "repo.cash_margin.interest_day_count",
    "repo.cash_margin.interest_paid_with",
    "repo.cash_margin.interest_settlement",
    "repo.cash_margin.unnetted_interest_payment_lag_days",
    "repo.cash_margin.unnetted_interest_payment_time",
    "repo.cash_margin.release_excess_on_request",
    "repo.cash_margin.release_request_time",
    "repo.cash_margin.release_in_full_on_full_repayment",
    "repo.cash_margin.release_payment_lag_days",
    "repo.cash_margin.release_payment_time",
    "repo.excess_request_time",
    "repo.release_on_repayment",
    "repo.release_lag_days",
    "repo.maturity_deadline",
    "repo.maturity_settlement",
    "repo.rolled_amount_settles",
    "repo.dvp_unwind_allowed",
    "repo.unwind_settlement_lag_days",
    "repo.unwind_pending_location",
    "repo.unwind_flagged_releasable",
    "repo.unwind_proceeds",
    "repo.unwind_application_order",
    "repo.unwind_lender_due_scope",
    "repo.unwind_lender_due_amounts",
    "repo.unwind_deficit_cash_part",
    "repo.unwind_uncovered_due",
    "repo.unwind_acceptance_test",
    "repo.unwind_acceptance_marks",
    "repo.unwind_acceptance_coupons",
    "repo.unwind_acceptance_haircut",
    "repo.unwind_term_maturity_lead_days",
    "repo.unwind_later_shortfall",
    "repo.unwind_settlement_atomic",
    "repo.unwind_buyer_settlement_fails",
    "repo.substitution_allowed",
    "repo.substitution_request_time",
    "repo.substitution_release_lag_days",
    "repo.coupon_pass_through",
    "repo.lender_default",
    # uncommitted borrowing
    "uncommitted.cap_headroom",
    "uncommitted.opening_drawn",
    "uncommitted.spread",
    "uncommitted.tenor_days",
    "uncommitted.roll",
    "uncommitted.collateral",
    "uncommitted.availability_notice_time",
    "uncommitted.request_time",
    "uncommitted.settlement_time",
    # standby facility
    "standby.commitment_end",
    "standby.extension_allowed",
    "standby.cancellable",
    "standby.limit",
    "standby.limit_sensitivities",
    "standby.outside_uncommitted_cap",
    "standby.separate_pool",
    "standby.treasury_haircut",
    "standby.equity_haircut",
    "standby.haircuts_fixed",
    "standby.equity_max_share_of_drawn",
    "standby.conditions",
    "standby.commitment_conditions",
    "standby.draw_conditions",
    "standby.min_nav_fraction",
    "standby.test_time",
    "standby.test_marks",
    "standby.test_at_draw_request",
    "standby.failed_condition_effect",
    "standby.failed_condition_outstanding_draw",
    "standby.failed_condition_repayment_lag_days",
    "standby.failed_condition_fee",
    "standby.failed_draw_condition_effect",
    "standby.repayment_time",
    "standby.request_time",
    "standby.request_points_per_day",
    "standby.late_obligations_fundable_same_day",
    "standby.settlement_time",
    "standby.tenor_days",
    "standby.roll_time",
    "standby.interest_payment",
    "standby.permitted_use",
    "standby.commitment_fee_rate",
    "standby.fee_day_count",
    "standby.fee_accrual_start",
    "standby.fee_period",
    "standby.fee_payment_business_day",
    "standby.fee_payment_time",
    "standby.fee_payment",
    "standby.drawn_spread",
    "standby.drawn_day_count",
    "standby.coverage_test_time",
    "standby.coverage_marks",
    "standby.coverage_pro_forma_payments",
    "standby.coverage_requirement",
    "standby.call_threshold",
    "standby.deficit_rule.obligation",
    "standby.deficit_rule.election_time",
    "standby.deficit_rule.securities_election",
    "standby.deficit_rule.securities_deadline",
    "standby.deficit_rule.undelivered_election",
    "standby.deficit_rule.remainder",
    "standby.deficit_rule.without_election",
    "standby.deficit_rule.cash_deadline",
    "standby.cash_margin.scope",
    "standby.cash_margin.valuation",
    "standby.cash_margin.interest_index",
    "standby.cash_margin.interest_spread",
    "standby.cash_margin.interest_day_count",
    "standby.cash_margin.interest_paid_with",
    "standby.cash_margin.interest_settlement",
    "standby.cash_margin.unnetted_interest_payment_lag_days",
    "standby.cash_margin.unnetted_interest_payment_time",
    "standby.cash_margin.release_excess_on_request",
    "standby.cash_margin.release_request_time",
    "standby.cash_margin.release_in_full_on_full_repayment",
    "standby.cash_margin.release_payment_lag_days",
    "standby.cash_margin.release_payment_time",
    "standby.excess_request_time",
    "standby.release_lag_days",
    # sales
    "sales.decision_time",
    "sales.reservation",
    "sales.joint_validation",
    "sales.execution_time",
    "sales.execution_mark",
    "sales.settlement_lag_days",
    "sales.cash_arrival_time",
    "sales.costs.normal.treasury_rate",
    "sales.costs.stressed.equity_rate",
    "sales.costs.severe.equity_daily_limit_fraction",
    "sales.cost_and_limit_day",
    "sales.coupon_treatment",
    "sales.excluded_coupon_booking",
    "sales.derecognition",
    "sales.undelivered_quantity",
    "sales.booking",
    "sales.receivable_is_free_cash",
    # cash deadline
    "cash_deadline.time",
    "cash_deadline.payment_order",
    "cash_deadline.coverage_deficit_order.source",
    "cash_deadline.coverage_deficit_order.dealer_id",
    "cash_deadline.receipts_after_payments",
    "cash_deadline.receipt_order",
    # failure
    "failure.partial_payment",
    "failure.partial_settlement_exception",
    "failure.failure_priority",
    "failure.stop_on_liquidity_failure",
    "failure.post_failure_marking",
    "failure.pool_post_failure_with_surviving",
    "failure.post_failure_close_out",
    "failure.horizon_end_balances",
    "failure.survival_censoring",
    "failure.insolvency_nav_threshold",
    "failure.insolvency_stops_path",
)

REQUIRED_REGIME_PATHS = (
    "onset_day",
    "regimes.overnight_rollover_onset",
    "regimes.overnight_rollover_after",
    "regimes.term_renewal",
    "regimes.term_renewal_scope",
    "regimes.uncommitted_availability",
    "regimes.repo_haircut",
    "regimes.haircut_effective_lag_days",
    "regimes.liquidation_cost",
    "regimes.liquidation_lag_days",
    "regimes.liquidation_level_day",
    "regimes.ia_multiplier",
    "regimes.ia_multiplier_notice_offset_days",
)


def _models_in(annotation: Any) -> list[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    origin = typing.get_origin(annotation)
    if origin is None and not isinstance(annotation, types.UnionType):
        return []
    return [model for arg in typing.get_args(annotation) for model in _models_in(arg)]


def _required_field_exists(model: type[BaseModel], path: str) -> bool:
    """True when the dotted path names a required field, descending through nested models,
    tuples of models and unions (any member)."""
    head, _, rest = path.partition(".")
    field = model.model_fields.get(head)
    if field is None or not field.is_required():
        return False
    return not rest or any(
        _required_field_exists(sub, rest) for sub in _models_in(field.annotation)
    )


@pytest.mark.parametrize("path", REQUIRED_FIELD_PATHS)
def test_contract_term_is_a_required_field(path: str) -> None:
    assert _required_field_exists(FundConfig, path)


@pytest.mark.parametrize("path", REQUIRED_REGIME_PATHS)
def test_regime_term_is_a_required_field(path: str) -> None:
    assert _required_field_exists(RegimeSet, path)


def test_revised_contract_terms_in_the_reference(reference: FundConfig) -> None:
    repo, standby = reference.repo, reference.standby
    for rule in (
        repo.deficit_rule,
        standby.deficit_rule,
        *(agreement.independent_amount.deficit_rule for agreement in reference.agreements),
    ):
        assert rule.election_time.isoformat() == "10:30:00"
        assert rule.securities_deadline.isoformat() == "15:15:00"
        assert rule.cash_deadline.isoformat() == "18:45:00"
        assert rule.without_election == "whole_deficit_in_cash"
    margins = {
        "repo": repo.cash_margin,
        "standby": standby.cash_margin,
        "independent_amount": reference.agreements[0].independent_amount.cash_collateral,
    }
    assert {name: terms.interest_paid_with for name, terms in margins.items()} == {
        "repo": InterestPaidWith.OVERNIGHT_REPO_INTEREST,
        "standby": InterestPaidWith.STANDBY_INTEREST,
        "independent_amount": InterestPaidWith.COLLATERAL_INTEREST,
    }
    for terms in margins.values():
        assert terms.valuation == 1.0
        assert terms.interest_spread == 0.0
        assert (terms.release_payment_lag_days, terms.release_payment_time.isoformat()) == (
            1,
            "11:00:00",
        )
    assert repo.cash_margin.scope is CashCollateralScope.POOL_AS_A_WHOLE
    assert repo.cash_margin.release_in_full_on_full_repayment
    assert not margins["independent_amount"].release_in_full_on_full_repayment
    assert repo.unwind_application_order == (
        UnwindApplication.LENDER_DUE_TODAY,
        UnwindApplication.OVERNIGHT_PREPAYMENT,
        UnwindApplication.FREE_CASH,
    )
    assert set(repo.unwind_lender_due_scope) == set(LenderObligation)
    assert repo.unwind_term_maturity_lead_days == 1
    assert StandbyCondition.ELIGIBLE_COLLATERAL_DELIVERED not in standby.commitment_conditions
    assert standby.draw_conditions == (StandbyCondition.ELIGIBLE_COLLATERAL_DELIVERED,)
    assert len(standby.commitment_conditions) == 4
    assert standby.failed_condition_repayment_lag_days == 1
    close_out = reference.agreements[0].close_out
    assert close_out.ia_held_by_dealer_claim_split == (
        ClaimPart.INDEPENDENT_AMOUNT,
        ClaimPart.POSTED_COLLATERAL,
        ClaimPart.REPLACEMENT_COST,
    )


def _deficit_keys(config: FundConfig) -> list[tuple[str, str | None]]:
    return [
        (payment.source.value, payment.dealer_id)
        for payment in config.cash_deadline.coverage_deficit_order
    ]


def test_cash_deadline_order_in_the_reference(reference: FundConfig) -> None:
    deadline = reference.cash_deadline
    assert deadline.time.isoformat() == "18:45:00"
    assert deadline.payment_order == CASH_DEADLINE_PAYMENT_ORDER
    assert deadline.payment_order[0] is CashDeadlinePayment.COVERAGE_DEFICIT_CASH
    assert _deficit_keys(reference) == [
        ("repo_pool", None),
        ("standby_pool", None),
        ("independent_amount", "dealer_a"),
        ("independent_amount", "dealer_b"),
    ]
    assert deadline.receipts_after_payments
    assert deadline.receipt_order == CASH_DEADLINE_RECEIPT_ORDER
    assert coverage_deficit_order(["dealer_b", "dealer_a"]) == deadline.coverage_deficit_order


@pytest.mark.parametrize(
    "order",
    [
        [1, 0, 2, 3],
        [0, 1, 3, 2],
        [2, 0, 1, 3],
        [0, 1, 2],
        [0, 1, 2, 3, 3],
    ],
)
def test_coverage_deficit_order_is_validated(reference: FundConfig, order: list[int]) -> None:
    data = reference.model_dump(mode="json")
    entries = data["cash_deadline"]["coverage_deficit_order"]
    data["cash_deadline"]["coverage_deficit_order"] = [entries[i] for i in order]
    with pytest.raises(ValidationError, match="coverage_deficit_order"):
        FundConfig.model_validate(data)


def test_deficit_entry_names_a_dealer_only_for_independent_amount() -> None:
    with pytest.raises(ValidationError, match="names a dealer"):
        DeficitCashPayment.model_validate({"source": "repo_pool", "dealer_id": "dealer_a"})
    with pytest.raises(ValidationError, match="names a dealer"):
        DeficitCashPayment.model_validate({"source": "independent_amount", "dealer_id": None})


def test_cash_margin_interest_settlement_in_the_reference(reference: FundConfig) -> None:
    for terms in (reference.repo.cash_margin, reference.standby.cash_margin):
        assert (
            terms.interest_settlement
            is CollateralInterestSettlement.NETTED_WHEN_COVERED_ELSE_NEXT_WINDOW
        )
        assert terms.unnetted_interest_payment_lag_days == 1
        assert terms.unnetted_interest_payment_time == terms.release_payment_time
        assert terms.unnetted_interest_payment_time.isoformat() == "11:00:00"
    for agreement in reference.agreements:
        terms = agreement.independent_amount.cash_collateral
        assert terms.interest_settlement is CollateralInterestSettlement.WITH_COLLATERAL_INTEREST
        assert terms.unnetted_interest_payment_lag_days is None
        assert terms.unnetted_interest_payment_time is None


def test_unwind_and_coverage_terms_in_the_reference(reference: FundConfig) -> None:
    repo, sales = reference.repo, reference.sales
    assert repo.coverage_pro_forma_payments == "principal_and_interest_due_in_securities_window"
    assert repo.coverage_pro_forma_unwinds
    assert reference.standby.coverage_pro_forma_payments == repo.coverage_pro_forma_payments
    assert repo.maturity_settlement == "cash_against_lender_repayment_record"
    assert repo.maturity_deadline == repo.securities_deadline
    assert repo.unwind_lender_due_amounts == "principal_and_interest_due_in_securities_window"
    assert repo.unwind_deficit_cash_part == "stays_due_at_cash_deadline"
    assert repo.unwind_acceptance_coupons == "ex_coupon_on_or_before_settlement"
    assert sales.cost_and_limit_day == "execution_day"
    assert sales.excluded_coupon_booking == "coupon_receivable_from_execution_to_payment"
