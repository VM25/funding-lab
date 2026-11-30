"""Tests of the planning inputs of the rolling-horizon program.

Hand cases in the plain setting (zero rates, spreads, coupons, fees and liquidation costs;
notes priced at 1.00 per unit, equity at 100): free cash 10; free T2 24, T5 15, equity 0.40;
repo pool T5 25 and T10 20 against 40 (overnight 16, two term tranches of 12); T2 3.75 and
2.25 at the custodians of dealers A and B against 3.60 and 2.10; standby limit 5, nothing
drawn; lender cap 60. Surpluses with no action: repo 45 x 0.95 - 40 = 2.75; dealer A
3.75 x 0.98 - 3.60 = 0.075; dealer B 2.25 x 0.98 - 2.10 = 0.105.

* Tightened, day 5: rollover 0.5 notified and forecast, so the overnight principal not
  rolled is 8, 4, 2, 1, 0.5 and the repo requirement 32, 28, 26, 25, 24.5; the repo haircut
  of 7% applies from day 6; equity sale limit 0.2 units (half of 0.40).
* Severe, day 5: rollover 0.25 (12 due today, then 3, 0.75, 0.1875, 0.046875); haircut 10%
  from day 6; multiplier 1.5 notified, so the independent amounts are 5.40 and 3.15 from
  day 6, deficits of 5.40 - 3.675 = 1.725 and 3.15 - 2.205 = 0.945 with no action.
* Severe, day 8: term 1 notified as not renewed, 12 due on day 10 (h = 2); requirement 28,
  28, 16, 16, 16.
* Complete withdrawal, day 5: 16 due today, no uncommitted capacity; requirement 24.
* An unwind of T10 5 decided on day 8 under severe funding settles on day 9: 4 prepays the
  overnight tranche and 1 is free cash.

Reference setting: the coupon of the 5-year note on day 10 is forgone by a sale decided on
day 8 (settling on day 9, before the coupon date) and kept by one decided on day 9; the
commitment fee due on day 21 is the fee accrued plus 5 x 0.30% x 5 / 360 seen from day 18,
and a draw on planning day ``s`` lowers it by 0.30% x (days to day 21) / 360.
"""

from __future__ import annotations

import dataclasses
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

import numpy as np
import pytest
from integration_testing import (
    Integrated,
    Recorder,
    conditions,
    config_with,
    flat,
    integrated,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    plain_parameters,
    reference_config,
    reference_parameters,
    scripted,
    shifted,
)

from marginbound.config.schema import FundConfig
from marginbound.counterparty.types import DealerDefault, DefaultSchedule
from marginbound.funding.actions import Unwind
from marginbound.funding.unwind import due_kinds_in_scope
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import REPO_POOL, STANDBY_POOL, custodian
from marginbound.institution.opening import OpenedInstitution
from marginbound.instruments.context import OvernightFixings
from marginbound.policies.forecast import (
    UncommittedForecast,
    projected_coverages,
    rolled_principal,
    standby_principal_due_next,
)
from marginbound.policies.marginforecast import MarginForecastModel
from marginbound.policies.planning import (
    COLLATERAL_RELEASE,
    COUPON_RECEIVABLE,
    UNWIND_SETTLEMENT,
    PlanningSettings,
    check_settlement_lags,
    planning_days,
    planning_inputs,
)
from marginbound.policies.plantypes import (
    DEADLINE_CLASSES,
    WINDOW_CLASSES,
    InflowPosition,
    PlanningInputError,
    PlanningInputs,
)
from marginbound.policies.rules import DecisionDraft, WaterfallPolicy, margin_receipts
from marginbound.policies.validator import ActionValidator, DecisionView
from marginbound.simulation import run_with_defaults
from marginbound.simulation.obligations import ObligationKind
from marginbound.simulation.policy import Observation

TOLERANCE = 1e-12
HORIZON = 30
DEALERS = ("dealer_a", "dealer_b")
CUSTODIAN_A = custodian("dealer_a")
CUSTODIAN_B = custodian("dealer_b")
REGIMES = ("normal", "tightened", "severe", "complete_withdrawal")
LENDER_CLASSES = WINDOW_CLASSES


def _model(opened: OpenedInstitution, setting: str) -> MarginForecastModel:
    parameters = plain_parameters() if setting == "plain" else reference_parameters()
    return MarginForecastModel.from_state(opened.state, parameters.regimes.full.omega)


def _run(
    setting: str, regime: str, policy: str | None = None, **kwargs: object
) -> tuple[Integrated, FundConfig, MarginForecastModel]:
    if setting == "plain":
        config, opened = plain_config(), open_plain_funding()
    else:
        config, opened = reference_config(), open_reference_funding()
    run = integrated(opened, conditions(regime, config), policy, **kwargs)  # type: ignore[arg-type]
    return run, config, _model(opened, setting)


def _inputs(
    setting: str, regime: str, day: int, policy: str | None = None, **kwargs: object
) -> tuple[PlanningInputs, Observation, FundConfig]:
    run, config, model = _run(setting, regime, policy, **kwargs)
    observation = run.observation(day)
    return planning_inputs(observation, config, margin_model=model), observation, config


def _close(actual: object, expected: object) -> None:
    assert actual is not None and expected is not None
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), rtol=0.0, atol=TOLERANCE
    )


# Shape and the plain hand cases ---------------------------------------------------------


def test_planning_days_truncate_at_the_horizon() -> None:
    assert planning_days(2, HORIZON) == (2, 3, 4, 5, 6)
    assert planning_days(27, HORIZON) == (27, 28, 29, 30)
    assert planning_days(30, HORIZON) == (30,)
    for day in (0, 31):
        with pytest.raises(PlanningInputError):
            planning_days(day, HORIZON)


def test_plain_normal_day_two() -> None:
    inputs, observation, config = _inputs("plain", "normal", 2)
    assert inputs.day == 2 and inputs.days == (2, 3, 4, 5, 6)
    assert inputs.calendar_days == (1, 1, 1, 1, 3)
    assert inputs.securities == ("T2", "T5", "T10", "EQ")
    assert inputs.locations == (REPO_POOL, STANDBY_POOL, CUSTODIAN_A, CUSTODIAN_B)
    _close(inputs.prices, (1.0, 1.0, 1.0, 100.0))
    _close(inputs.free_quantity, (24.0, 15.0, 0.0, 0.40))
    _close(
        inputs.pledged_quantity,
        ((0.0, 0.0, 3.75, 2.25), (25.0, 0.0, 0.0, 0.0), (20.0, 0.0, 0.0, 0.0), (0.0,) * 4),
    )
    assert inputs.eligible == (
        (True, True, True, True),
        (True, True, True, True),
        (True, True, True, True),
        (False, True, False, False),
    )
    assert inputs.haircuts[0][0] == (0.05,) * 5
    assert inputs.haircuts[3][1] == (0.25,) * 5
    assert inputs.haircuts[3][0] == (1.0,) * 5
    _close(inputs.haircuts[1][2], (0.04,) * 5)
    for h in range(5):
        _close(inputs.secured_requirement[0][h], 40.0)
        _close(inputs.secured_requirement[1][h], 0.0)
        _close(inputs.secured_requirement[2][h], 3.60)
        _close(inputs.secured_requirement[3][h], 2.10)
    _close(inputs.existing_surplus(REPO_POOL, 0), 2.75)
    _close(inputs.existing_surplus(CUSTODIAN_A, 0), 0.075)
    _close(inputs.existing_surplus(CUSTODIAN_B, 0), 0.105)
    assert inputs.called == (False,) * 4
    assert inputs.obligations == ()
    assert inputs.inflows == () and inputs.coupons == ()
    assert inputs.rollover == (1.0,) * 5 and inputs.availability == (1.0,) * 5
    _close(inputs.overnight_principal, (16.0,) * 5)
    _close(inputs.tranche_principal_at_decision, (40.0,) * 5)
    _close(inputs.lender_cap, 60.0)
    _close(inputs.incremental_capacity_today, 20.0)
    assert inputs.standby_in_force
    _close(inputs.standby_available, 5.0)
    _close(inputs.opening_free_cash, 10.0)
    assert inputs.equity_sale_room_today is None and inputs.equity_daily_limit is None
    assert inputs.release_lag == config.repo.substitution_release_lag_days
    assert inputs.unwind_due_classes == due_kinds_in_scope(config) & frozenset(WINDOW_CLASSES)
    assert inputs.netting_credit == (0.0,) * 5
    assert inputs.incremental_interest == (0.0,) * 5
    assert inputs.commitment_fee_accrual == (0.0,) * 5
    assert inputs.margin_quantile == 0.95
    assert inputs.margin_outflow[0] == 0.0 and inputs.margin_outflow[1] > 0.0
    assert inputs.becoming_free == ((0.0,) * 5,) * 4
    assert observation.day == 2


def test_plain_tightened_onset() -> None:
    inputs, _, _ = _inputs("plain", "tightened", 5)
    assert inputs.rollover == (0.5,) * 5
    assert inputs.availability == (0.0,) * 5
    assert inputs.haircuts[1][0] == (0.05, 0.07, 0.07, 0.07, 0.07)
    overnight = [inputs.obligation_amount(ObligationKind.OVERNIGHT_REPO, h) for h in range(5)]
    _close(overnight, (8.0, 4.0, 2.0, 1.0, 0.5))
    _close(inputs.secured_requirement[0], (32.0, 28.0, 26.0, 25.0, 24.5))
    _close(inputs.overnight_principal, (8.0, 4.0, 2.0, 1.0, 0.5))
    _close(inputs.tranche_principal_at_decision, (40.0, 32.0, 28.0, 26.0, 25.0))
    _close(inputs.incremental_capacity_today, 0.0)
    _close(inputs.equity_sale_room_today, 0.2)
    _close(inputs.equity_daily_limit, 0.2)
    _close(inputs.existing_surplus(REPO_POOL, 1), 45 * 0.93 - 28.0)


def test_no_uncommitted_rollover_sensitivity() -> None:
    run, config, model = _run("plain", "tightened")
    settings = PlanningSettings(uncommitted_forecast=UncommittedForecast.NO_ROLLOVER)
    inputs = planning_inputs(run.observation(5), config, margin_model=model, settings=settings)
    assert inputs.rollover == (0.5, 0.0, 0.0, 0.0, 0.0)
    overnight = [inputs.obligation_amount(ObligationKind.OVERNIGHT_REPO, h) for h in range(5)]
    _close(overnight, (8.0, 8.0, 0.0, 0.0, 0.0))
    _close(inputs.secured_requirement[0], (32.0, 24.0, 24.0, 24.0, 24.0))
    before = planning_inputs(run.observation(3), config, margin_model=model, settings=settings)
    _close(before.obligation_amount(ObligationKind.OVERNIGHT_REPO, 1), 16.0)
    assert before.availability == (1.0, 0.0, 0.0, 0.0, 0.0)


def test_plain_severe_onset() -> None:
    inputs, _, _ = _inputs("plain", "severe", 5)
    overnight = [inputs.obligation_amount(ObligationKind.OVERNIGHT_REPO, h) for h in range(5)]
    _close(overnight, (12.0, 3.0, 0.75, 0.1875, 0.046875))
    assert inputs.haircuts[2][0] == (0.05, 0.10, 0.10, 0.10, 0.10)
    _close(inputs.secured_requirement[2], (3.60, 5.40, 5.40, 5.40, 5.40))
    _close(inputs.secured_requirement[3], (2.10, 3.15, 3.15, 3.15, 3.15))
    _close(inputs.topup_bound(CUSTODIAN_A, 1), 1.725)
    _close(inputs.topup_bound(CUSTODIAN_B, 1), 0.945)
    _close(inputs.topup_bound(CUSTODIAN_A, 0), 0.0)
    _close(inputs.existing_surplus(REPO_POOL, 1), 45 * 0.90 - 25.0)


def test_plain_severe_non_renewal() -> None:
    inputs, _, _ = _inputs("plain", "severe", 8, "waterfall")
    _close(inputs.obligation_amount(ObligationKind.TERM_REPO, 2), 12.0)
    _close(inputs.obligation_amount(ObligationKind.TERM_REPO, 1), 0.0)
    _close(inputs.secured_requirement[0], (28.0, 28.0, 16.0, 16.0, 16.0))
    _close(inputs.tranche_principal_at_decision, (28.0, 28.0, 28.0, 16.0, 16.0))
    _close(inputs.lender_dues_data(2), 12.0)


def test_plain_complete_withdrawal() -> None:
    inputs, _, _ = _inputs("plain", "complete_withdrawal", 5)
    assert inputs.obligations[0].kind is ObligationKind.OVERNIGHT_REPO
    _close(inputs.obligation_amount(ObligationKind.OVERNIGHT_REPO, 0), 16.0)
    assert inputs.rollover[0] == 0.0
    _close(inputs.overnight_principal, (0.0,) * 5)
    _close(inputs.secured_requirement[0], (24.0,) * 5)
    _close(inputs.incremental_capacity_today, 0.0)
    _close(inputs.standby_available, 5.0)


def test_unwind_settling_today_hand_case() -> None:
    inputs, observation, _ = _inputs(
        "plain", "severe", 9, "no_sales", rule=scripted({8: [Unwind("T10", 5.0)]})
    )
    unwinds = [i for i in inputs.inflows if i.source == UNWIND_SETTLEMENT]
    assert len(unwinds) == 1 and unwinds[0].day == 0
    assert unwinds[0].position is InflowPosition.SECURITIES_WINDOW
    _close(unwinds[0].amount, 1.0)
    _close(inputs.overnight_principal[0], 0.0)
    _close(inputs.secured_requirement[0][0], 24.0)
    _close(inputs.pledged_quantity[2][0], 15.0)
    _close(inputs.opening_free_cash, observation.free_cash)


def test_called_repo_deficit_hand_case() -> None:
    opened = open_plain_funding()
    config = plain_config()
    path = shifted(flat(opened), 3, node_shift=(0.02,) * 8)
    run = integrated(opened, conditions("normal", config), path=path)
    observation = run.observation(4)
    deficits = [
        o for o in observation.obligations_outstanding if o.kind is ObligationKind.REPO_DEFICIT_CASH
    ]
    assert len(deficits) == 1
    inputs = planning_inputs(observation, config, margin_model=_model(opened, "plain"))
    assert inputs.called[0]
    _close(inputs.topup_bound(REPO_POOL, 0), deficits[0].amount)
    assert all(o.kind is not ObligationKind.REPO_DEFICIT_CASH for o in inputs.obligations)
    view = DecisionView(observation, config)
    assert inputs.inflow_amount(InflowPosition.CASH_DEADLINE, 0) == margin_receipts(view)
    assert margin_receipts(view) > 0.0


def test_closed_dealer_custodian_frees_on_its_day() -> None:
    opened = open_plain_funding()
    config = plain_config()
    recorder = Recorder()
    schedule = DefaultSchedule((DealerDefault("dealer_a", 3),))
    run_with_defaults(opened, flat(opened), conditions("normal", config), recorder, schedule)
    model = _model(opened, "plain")
    view = DecisionView(recorder.observations[4], config)
    free_day = view.dealer_defaults["dealer_a"].ia_free_day
    day = free_day - 2
    observation = recorder.observations[day]
    inputs = planning_inputs(observation, config, margin_model=model)
    assert inputs.locations == (REPO_POOL, STANDBY_POOL, CUSTODIAN_B)
    _close(inputs.becoming_free[0][2], 3.75)
    assert sum(inputs.becoming_free[0]) == pytest.approx(3.75)
    expected = model.forecast(observation.prior_close, ("dealer_b",), inputs.n).outflows
    assert inputs.margin_outflow == expected


# Reference hand cases -----------------------------------------------------------------------


def test_reference_coupon_forgone_by_an_earlier_sale() -> None:
    run, config, model = _run("reference", "normal")
    observation = run.observation(8)
    inputs = planning_inputs(observation, config, margin_model=model)
    (coupon,) = inputs.coupons
    view = DecisionView(observation, config)
    assert coupon.line == "T5" and coupon.day == 2 and coupon.forgone_through == 0
    assert coupon.per_unit == view.coupon_per_unit("T5")
    _close(coupon.per_unit, run.opened.state.portfolio.note("T5").coupon_amount / 100.0)
    i = inputs.security_index("T5")
    price, cost = inputs.prices[i], inputs.liquidation_cost[i]
    _close(inputs.sale_proceeds[i][0], price * (1.0 - cost))
    _close(inputs.sale_proceeds[i][1], (price - coupon.per_unit) * (1.0 - cost))
    _close(inputs.sale_cost[i][1], (price - coupon.per_unit) * cost)
    _close(inputs.unwind_proceeds[i][0], view.unwind_net_per_unit("T5"))
    held = sum(q for (line, _), q in observation.inventory.items() if line == "T5")
    _close(coupon.entitled_units, held)


def test_reference_commitment_fee_and_draw_reduction() -> None:
    inputs, observation, config = _inputs("reference", "normal", 18)
    view = DecisionView(observation, config)
    rate = config.standby.commitment_fee_rate
    accrued = view.pro_forma_balance(
        next(a for a in observation.balances if a.key == "standby_commitment_fee")
    )
    assert inputs.days[3] == 21
    _close(
        inputs.obligation_amount(ObligationKind.COMMITMENT_FEE, 3),
        accrued + 5.0 * rate * 5 / 360.0,
    )
    _close(
        inputs.commitment_fee_reduction[3][:3],
        (rate * 5 / 360.0, rate * 4 / 360.0, rate * 3 / 360.0),
    )
    assert inputs.commitment_fee_reduction[3][3:] == (0.0, 0.0)
    assert inputs.commitment_fee_reduction[1] == (0.0,) * 5
    _close(inputs.commitment_fee_accrual, tuple(rate * c / 360.0 for c in inputs.calendar_days))
    overnight = observation.prior_close.overnight_rate
    _close(
        inputs.incremental_interest,
        tuple((overnight + config.uncommitted.spread) * c / 360.0 for c in inputs.calendar_days),
    )


def test_settlement_lag_other_than_one_day_is_refused() -> None:
    config = config_with(plain_config(), {"sales.settlement_lag_days": 2})
    with pytest.raises(PlanningInputError):
        check_settlement_lags(config)
    run, _, model = _run("plain", "normal")
    with pytest.raises(PlanningInputError):
        planning_inputs(run.observation(2), config, margin_model=model)


def test_view_must_belong_to_the_observation() -> None:
    run, config, model = _run("plain", "normal")
    view = DecisionView(run.observation(3), config)
    with pytest.raises(PlanningInputError):
        planning_inputs(run.observation(2), config, view, margin_model=model)
    validator = ActionValidator(config)
    used = validator.view(run.observation(2))
    validator.check_action(Unwind("T10", 1.0), used)
    with pytest.raises(PlanningInputError):
        planning_inputs(run.observation(2), config, used, margin_model=model)
    with pytest.raises(PlanningInputError):
        PlanningSettings(margin_quantile=1.0)


def test_margin_quantile_sensitivities() -> None:
    run, config, model = _run("plain", "normal")
    observation = run.observation(4)
    median = planning_inputs(
        observation, config, margin_model=model, settings=PlanningSettings(margin_quantile=0.5)
    )
    assert median.margin_outflow == (0.0,) * 5
    high = planning_inputs(
        observation, config, margin_model=model, settings=PlanningSettings(margin_quantile=0.99)
    )
    base = planning_inputs(observation, config, margin_model=model)
    ratio = 2.3263478740408408 / 1.6448536269514722
    _close(high.margin_outflow[1], base.margin_outflow[1] * ratio)


# Fair comparison with the rule policies ------------------------------------------------------


def _check_agreement(
    observation: Observation,
    config: FundConfig,
    model: MarginForecastModel,
    forecast: UncommittedForecast,
) -> int:
    policy = WaterfallPolicy(config, uncommitted_forecast=forecast)
    draft = DecisionDraft(policy.validator, observation)
    view = draft.view
    rule = policy.forecast(draft)
    inputs = planning_inputs(
        observation,
        config,
        margin_model=model,
        settings=PlanningSettings(uncommitted_forecast=forecast),
    )
    assert inputs.rollover[1] == policy.rollover_forecast(view)
    assert inputs.availability[1] == policy.availability_forecast(view)
    generated = (
        1.0 - inputs.availability[1] + inputs.incremental_interest[0]
    ) * inputs.incremental_runoff(0) + inputs.standby_interest[0] * inputs.standby_runoff(0)
    lender = math.fsum(inputs.obligation_amount(k, 1) for k in LENDER_CLASSES) + generated
    assert lender == pytest.approx(rule.lender_dues, abs=TOLERANCE)
    later = math.fsum(inputs.obligation_amount(k, 1) for k in DEADLINE_CLASSES)
    other = rule.obligations - rule.lender_dues - rule.coverage_calls
    assert later == pytest.approx(other, abs=TOLERANCE)
    assert inputs.inflow_amount(InflowPosition.CASH_DEADLINE, 0) == rule.margin_receipts
    excluded = (COLLATERAL_RELEASE, COUPON_RECEIVABLE)
    window = math.fsum(i.amount for i in inputs.inflows if i.day == 0 and i.source not in excluded)
    called = math.fsum(
        inputs.topup_bound(loc, 0) for j, loc in enumerate(inputs.locations) if inputs.called[j]
    )
    today = math.fsum(o.amount for o in inputs.obligations if o.day == 0)
    projected = inputs.opening_free_cash + window - today - called
    assert projected == pytest.approx(rule.projected_cash, abs=TOLERANCE)
    if any(inputs.called):
        return 1
    dues = view.lender_dues_next(standby_principal_due=standby_principal_due_next(view))
    overnight = view.overnight_account
    on, inc = rolled_principal(
        None if overnight is None else view.pro_forma_balance(overnight),
        view.pro_forma_balance(Account(AccountType.INCREMENTAL_BORROWING)) + view.borrowed_today(),
        policy.rollover_forecast(view),
        policy.availability_forecast(view),
        {o.kind for o in view.obligations_next},
    )
    repo = view.repo_coverage(
        view.repo_haircut_next, secured=dues.repo_accrual - dues.repo - (0.0 + on + inc)
    )
    assert inputs.existing_surplus(REPO_POOL, 1) == pytest.approx(repo.surplus, abs=TOLERANCE)
    for dealer in view.open_dealers:
        cov = view.ia_coverage(dealer, requirement=view.ia_requirement(dealer, view.day + 1))
        surplus = inputs.existing_surplus(custodian(dealer), 1)
        assert surplus == pytest.approx(cov.surplus, abs=TOLERANCE)
    for projected_cov in projected_coverages(view, dues, 0.0 + on + inc):
        bound = inputs.topup_bound(projected_cov.location, 1)
        assert bound == pytest.approx(projected_cov.coverage.deficit, abs=TOLERANCE)
    return 1


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("forecast", list(UncommittedForecast))
def test_planning_inputs_agree_with_the_rule_policies(
    regime: str, forecast: UncommittedForecast
) -> None:
    for policy in ("waterfall", "buffer"):
        run, config, model = _run("reference", regime, policy)
        checked = 0
        for day, observation in sorted(run.recorder.observations.items()):
            if day >= config.time.horizon_days:
                continue
            checked += _check_agreement(observation, config, model, forecast)
        assert checked >= 4


@pytest.mark.parametrize("regime", ("normal", "severe"))
def test_planning_inputs_agree_on_a_shocked_path(regime: str) -> None:
    config = reference_config()
    opened = open_reference_funding()
    path = shifted(flat(opened), 3, equity_factor=0.9, node_shift=(0.015,) * 8)
    run = integrated(opened, conditions(regime, config), "buffer", path=path)
    model = _model(opened, "reference")
    called = receipts = 0
    for day, observation in sorted(run.recorder.observations.items()):
        if day >= config.time.horizon_days:
            continue
        _check_agreement(observation, config, model, UncommittedForecast.AS_TODAY)
        inputs = planning_inputs(observation, config, margin_model=model)
        called += any(inputs.called)
        receipts += inputs.inflow_amount(InflowPosition.CASH_DEADLINE, 0) > 0.0
    assert called >= 1 and receipts >= 1


# No future information ---------------------------------------------------------------------


def _inputs_by_day(
    run: Integrated | Recorder, config: FundConfig, model: MarginForecastModel
) -> dict[int, PlanningInputs]:
    recorder = run.recorder if isinstance(run, Integrated) else run
    return {
        day: planning_inputs(observation, config, margin_model=model)
        for day, observation in recorder.observations.items()
    }


def _identical(left: PlanningInputs, right: PlanningInputs) -> bool:
    return left == right and left.as_record() == right.as_record()


def test_later_marks_leave_inputs_bit_identical() -> None:
    config = reference_config()
    base_opened = open_reference_funding()
    base_run = integrated(base_opened, conditions("severe", config), "buffer")
    model = _model(base_opened, "reference")
    base = _inputs_by_day(base_run, config, model)
    generator = random.Random(20261130)
    compared = 0
    for _ in range(80):
        first = generator.randint(2, HORIZON)
        factor = math.exp(generator.gauss(0.0, 0.05))
        shift = tuple(generator.gauss(0.0, 0.002) for _ in range(8))
        opened = open_reference_funding()
        path = shifted(flat(opened), first, equity_factor=factor, node_shift=shift)
        run = integrated(opened, conditions("severe", config), "buffer", path=path)
        perturbed = _inputs_by_day(run, config, model)
        for day in range(1, first + 1):
            if day in base and day in perturbed:
                assert _identical(base[day], perturbed[day]), (first, day)
                compared += 1
        if first + 1 in base and first + 1 in perturbed:
            assert base[first + 1] != perturbed[first + 1]
    assert compared >= 1000


def test_regime_before_its_notice_leaves_inputs_bit_identical() -> None:
    config = reference_config()
    inputs: dict[str, dict[int, PlanningInputs]] = {}
    for regime in REGIMES:
        opened = open_reference_funding()
        run = integrated(opened, conditions(regime, config), "waterfall")
        inputs[regime] = _inputs_by_day(run, config, _model(opened, "reference"))
    for regime in REGIMES[1:]:
        for day in range(1, 5):
            assert _identical(inputs["normal"][day], inputs[regime][day]), (regime, day)
        assert inputs["normal"][5] != inputs[regime][5]


def test_later_default_leaves_inputs_bit_identical() -> None:
    config = plain_config()
    base_opened = open_plain_funding()
    base = integrated(base_opened, conditions("normal", config), "waterfall")
    model = _model(base_opened, "plain")
    reference = _inputs_by_day(base, config, model)
    for default_day in (3, 9, 17, 26):
        opened = open_plain_funding()
        recorder = Recorder(WaterfallPolicy(config))
        schedule = DefaultSchedule((DealerDefault("dealer_b", default_day),))
        run_with_defaults(opened, flat(opened), conditions("normal", config), recorder, schedule)
        perturbed = _inputs_by_day(recorder, config, model)
        for day in range(1, default_day):
            assert _identical(reference[day], perturbed[day]), (default_day, day)
        assert reference[default_day] != perturbed[default_day]


def test_later_fixings_leave_inputs_bit_identical() -> None:
    config = reference_config()
    states = flat(open_reference_funding())
    opened = open_reference_funding()
    run = integrated(opened, conditions("normal", config), "waterfall")
    fixings = OvernightFixings.from_states(states)
    model = MarginForecastModel.from_state(
        opened.state, reference_parameters().regimes.full.omega, fixings=fixings
    )
    for day in (2, 9, 21):
        observation = run.observation(day)
        later = dict(fixings.rates)
        for state in states:
            if state.date >= observation.date:
                later[state.date] = state.overnight_rate + 0.01
        leaked = MarginForecastModel.from_state(
            opened.state,
            reference_parameters().regimes.full.omega,
            fixings=OvernightFixings(later),
        )
        left = planning_inputs(observation, config, margin_model=model)
        right = planning_inputs(observation, config, margin_model=leaked)
        assert _identical(left, right)


def test_inputs_are_a_pure_function_of_the_observation() -> None:
    run, config, model = _run("reference", "severe", "buffer")
    observation = run.observation(9)
    first = planning_inputs(observation, config, margin_model=model)
    second = planning_inputs(dataclasses.replace(observation), config, margin_model=model)
    assert _identical(first, second)
    other = np.array(model.covariance) * 2.0
    scaled = MarginForecastModel(model.portfolio, model.spread, model.calendar, other)
    doubled = planning_inputs(observation, config, margin_model=scaled)
    _close(doubled.margin_outflow[1], first.margin_outflow[1] * math.sqrt(2.0))
