import types
import typing
from pathlib import Path
from typing import Any

import pytest
from config_testing import CONFIG_DIR, FUND_PRESET_PATHS, reference_config, with_inventory
from pydantic import BaseModel, ValidationError

from marginbound.config.schema import (
    ConfigError,
    CostLevel,
    FundConfig,
    OvernightIndexSwap,
    RegimeSet,
    fund_config_json,
    load_fund_config,
    load_regime_set,
    regime_set_json,
)


@pytest.fixture
def reference() -> FundConfig:
    return reference_config()


def test_every_grid_preset_is_listed() -> None:
    assert len(FUND_PRESET_PATHS) == 12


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
    """A one-year annual swap has a fixed-leg duration of at most one year."""
    data = reference.model_dump(mode="json")
    data["trades"][1]["maturity"] = "2027-01-05"
    with pytest.raises(ValidationError, match="duration bucket"):
        FundConfig.model_validate(data)


def test_swap_duration_bound_at_the_sanity_par_rate(reference: FundConfig) -> None:
    """At a 10% par rate a 5-year annual par swap has an annuity of 3.79 years and a 10-year
    one 6.14 years, so 4.6e-4 per basis point fits the 5-year swap only."""
    swap = reference.trades[1]
    assert isinstance(swap, OvernightIndexSwap)
    lower, upper = swap.duration_bounds_years
    assert (round(lower, 2), round(upper, 2)) == (3.79, 5.0)
    data = reference.model_dump(mode="json")
    data["trades"][1]["maturity"] = "2036-01-05"
    data["trades"][1]["duration_bucket"] = "above_5y"
    with pytest.raises(ValidationError, match=r"4.60 years, outside \[6.14, 10.00\]"):
        FundConfig.model_validate(data)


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
    "agreements.independent_amount.cash_valuation",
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
    "agreements.independent_amount.deficit_delivery",
    "agreements.independent_amount.securities_delivery_time",
    "agreements.independent_amount.cash_delivery_time",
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
    "repo.coverage_pro_forma_unwinds",
    "repo.coverage_requirement",
    "repo.call_threshold",
    "repo.deficit_delivery",
    "repo.securities_deadline",
    "repo.cash_deadline",
    "repo.cash_margin_valuation",
    "repo.cash_margin_interest_spread",
    "repo.cash_margin_releasable_on_request",
    "repo.cash_margin_returned_on_repayment",
    "repo.excess_request_time",
    "repo.release_on_repayment",
    "repo.release_lag_days",
    "repo.maturity_deadline",
    "repo.rolled_amount_settles",
    "repo.dvp_unwind_allowed",
    "repo.unwind_settlement_lag_days",
    "repo.unwind_application_order",
    "repo.unwind_acceptance_marks",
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
    "standby.min_nav_fraction",
    "standby.test_time",
    "standby.test_marks",
    "standby.test_at_draw_request",
    "standby.failed_condition_effect",
    "standby.failed_condition_repayment_lag_days",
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
    "standby.coverage_requirement",
    "standby.call_threshold",
    "standby.deficit_delivery",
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
    "sales.booking",
    "sales.receivable_is_free_cash",
    # failure
    "failure.partial_payment",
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
    "regimes.uncommitted_availability",
    "regimes.repo_haircut",
    "regimes.haircut_effective_lag_days",
    "regimes.liquidation_cost",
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
