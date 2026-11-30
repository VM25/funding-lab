"""Fair comparison of the standard policies: the rule policies and the rolling-horizon
program on the same market path, funding scenario and default schedule.

* ``compare_policies`` runs every policy from a freshly opened institution with fresh
  components and returns exactly the records of separate runs.
* Identical state, identical observation: on every day on which two policies have taken
  the same actions so far, the observations the engine gives them are bit-identical; on
  day 1 that holds for all five.
* One definition per forecast: the forecasts the program reads (tomorrow's rollover and
  availability, the amounts due to the lender, the other obligations known for tomorrow,
  the margin the dealers pay today, the free cash projected for tomorrow and the coverage
  of tomorrow at notified terms) equal those of the rule policies on the same observation,
  under both forecasts of uncommitted funding.
* One validator: every policy's proposals pass the common validator of the configuration,
  with the same rule for every action kind.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "funding"))

import math

import pytest
from funding_testing import conditions, flat
from optimised_testing import (
    check_run,
    generated_path,
    recording_policy,
    setting,
)

from marginbound.counterparty.types import DealerDefault, DefaultSchedule
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import REPO_POOL, custodian
from marginbound.policies.forecast import (
    UncommittedForecast,
    projected_coverages,
    rolled_principal,
    standby_principal_due_next,
)
from marginbound.policies.optimised import (
    ROLLING_HORIZON,
    RollingHorizonPolicy,
    RollingHorizonSettings,
)
from marginbound.policies.planning import (
    COLLATERAL_RELEASE,
    COUPON_RECEIVABLE,
    PlanningSettings,
    planning_inputs,
)
from marginbound.policies.plantypes import (
    DEADLINE_CLASSES,
    WINDOW_CLASSES,
    InflowPosition,
    PlanningInputs,
)
from marginbound.policies.rules import DecisionDraft, WaterfallPolicy
from marginbound.policies.validator import ActionValidator
from marginbound.simulation import (
    POLICY_NAMES,
    ActionError,
    InvalidInputError,
    PathRecord,
    PathStatus,
    compare_policies,
    run_standard,
    run_with_defaults,
    standard_policy,
)
from marginbound.simulation.policy import Action, Observation, Policy

TOLERANCE = 1e-12
SCHEDULE = DefaultSchedule((DealerDefault("dealer_b", 10),))


def _conditions(name: str, regime: str) -> FundingConditions:
    return conditions(regime, setting(name).config)


def _same(left: PathRecord, right: PathRecord) -> None:
    assert left.status is right.status
    assert left.actions == right.actions
    assert left.daily == right.daily
    assert left.failure == right.failure


# The comparison function --------------------------------------------------------------------


@pytest.mark.parametrize("schedule", [None, SCHEDULE], ids=["no_default", "default"])
def test_comparison_equals_separate_runs(schedule: DefaultSchedule | None) -> None:
    """Every standard policy on one generated path under severe funding: the comparison
    returns, in the order requested, the records of separate runs with the same inputs."""
    chosen = setting("reference")
    path = generated_path("reference", 3)
    funding = _conditions("reference", "severe")
    result = compare_policies(
        chosen.config, chosen.parameters, path, funding, POLICY_NAMES, schedule=schedule
    )
    assert tuple(result.records) == POLICY_NAMES
    assert result.market_path == path and result.schedule == schedule
    for name, record in result.records.items():
        assert record.status in (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE)
        policy = standard_policy(name, chosen.config, parameters=chosen.parameters)
        opened = chosen.open()
        if schedule is None:
            separate = run_standard(opened, path, funding, policy)
        else:
            separate = run_with_defaults(opened, path, funding, policy, schedule).record
        _same(record, separate)
    run = result.runs[ROLLING_HORIZON]
    assert isinstance(run.policy, RollingHorizonPolicy)
    failure = run.record.failure
    assert len(run.policy.decisions) == (30 if failure is None else failure.day)
    if schedule is not None:
        assert all(
            r.close_outs for r in result.runs.values() if r.record.status is PathStatus.VALID
        )


def test_comparison_refuses_repeated_or_unknown_names() -> None:
    chosen = setting("plain")
    path = generated_path("plain", 0)
    funding = _conditions("plain", "normal")
    with pytest.raises(InvalidInputError):
        compare_policies(chosen.config, chosen.parameters, path, funding, ("buffer", "buffer"))
    with pytest.raises(InvalidInputError):
        compare_policies(chosen.config, chosen.parameters, path, funding, ())
    with pytest.raises(ActionError):
        compare_policies(chosen.config, chosen.parameters, path, funding, ("hedged",))
    with pytest.raises(InvalidInputError):
        compare_policies(
            chosen.config, chosen.parameters, path, funding, ("buffer",), recovery_rate=0.4
        )


# Identical state, identical observation ----------------------------------------------------


class _Observed:
    """A policy that records the observation of each decision before deciding."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self.observations: dict[int, Observation] = {}

    def decide(self, observation: Observation) -> tuple[Action, ...]:
        self.observations[observation.day] = observation
        return tuple(self.policy.decide(observation))


@pytest.mark.parametrize(
    ("name", "regime", "row"),
    [("plain", "normal", None), ("reference", "severe", 2), ("reference", "tightened", 0)],
)
def test_identical_state_gives_a_bit_identical_observation(
    name: str, regime: str, row: int | None
) -> None:
    """Every policy on the same path: on each day, policies whose accepted actions on every
    earlier day are identical (so their states are) receive bit-identical observations; on
    day 1 that is every policy."""
    chosen = setting(name)
    path = None if row is None else generated_path(name, row)
    funding = _conditions(name, regime)
    observed: dict[str, _Observed] = {}
    records: dict[str, PathRecord] = {}
    for policy_name in POLICY_NAMES:
        opened = chosen.open()
        states = path if path is not None else flat(opened)
        wrapper = _Observed(
            standard_policy(policy_name, chosen.config, parameters=chosen.parameters)
        )
        records[policy_name] = run_standard(opened, states, funding, wrapper)
        observed[policy_name] = wrapper
    first = {n: o.observations[1].as_record() for n, o in observed.items()}
    assert all(record == first[POLICY_NAMES[0]] for record in first.values())
    shared = 0
    for day in range(2, 31):
        groups: dict[object, list[str]] = {}
        for policy_name, record in records.items():
            if day not in observed[policy_name].observations:
                continue
            history = tuple(
                (a.day, repr(a.action)) for a in record.actions if a.day < day and a.accepted
            )
            groups.setdefault(history, []).append(policy_name)
        for members in groups.values():
            reference = observed[members[0]].observations[day].as_record()
            for member in members[1:]:
                assert observed[member].observations[day].as_record() == reference, (day, members)
                shared += 1
    if name == "plain":
        assert shared > 0


# One definition per forecast -------------------------------------------------------------


def _check_forecasts(
    inputs: PlanningInputs, observation: Observation, policy: RollingHorizonPolicy
) -> None:
    """The forecasts of the program's inputs against the waterfall policy's on the same
    observation, with the same forecast of uncommitted funding."""
    rule = WaterfallPolicy(policy.config, uncommitted_forecast=policy.settings.uncommitted_forecast)
    draft = DecisionDraft(rule.validator, observation)
    view = draft.view
    forecast = rule.forecast(draft)
    assert inputs.rollover[1] == rule.rollover_forecast(view)
    assert inputs.availability[1] == rule.availability_forecast(view)
    generated = (
        1.0 - inputs.availability[1] + inputs.incremental_interest[0]
    ) * inputs.incremental_runoff(0) + inputs.standby_interest[0] * inputs.standby_runoff(0)
    lender = math.fsum(inputs.obligation_amount(k, 1) for k in WINDOW_CLASSES) + generated
    assert lender == pytest.approx(forecast.lender_dues, abs=TOLERANCE)
    other = math.fsum(inputs.obligation_amount(k, 1) for k in DEADLINE_CLASSES)
    expected_other = forecast.obligations - forecast.lender_dues - forecast.coverage_calls
    assert other == pytest.approx(expected_other, abs=TOLERANCE)
    assert inputs.inflow_amount(InflowPosition.CASH_DEADLINE, 0) == forecast.margin_receipts
    excluded = (COLLATERAL_RELEASE, COUPON_RECEIVABLE)
    window = math.fsum(i.amount for i in inputs.inflows if i.day == 0 and i.source not in excluded)
    called = math.fsum(
        inputs.topup_bound(loc, 0) for j, loc in enumerate(inputs.locations) if inputs.called[j]
    )
    today = math.fsum(o.amount for o in inputs.obligations if o.day == 0)
    projected = inputs.opening_free_cash + window - today - called
    assert projected == pytest.approx(forecast.projected_cash, abs=TOLERANCE)
    if any(inputs.called):
        return
    dues = view.lender_dues_next(standby_principal_due=standby_principal_due_next(view))
    overnight = view.overnight_account
    on, inc = rolled_principal(
        None if overnight is None else view.pro_forma_balance(overnight),
        view.pro_forma_balance(Account(AccountType.INCREMENTAL_BORROWING)),
        rule.rollover_forecast(view),
        rule.availability_forecast(view),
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


@pytest.mark.parametrize("forecast", list(UncommittedForecast))
@pytest.mark.parametrize(
    ("name", "regime", "row"),
    [
        ("reference", "severe", None),
        ("reference", "tightened", 1),
        ("reference", "complete_withdrawal", 2),
        ("plain", "severe", 4),
    ],
)
def test_the_program_reads_the_rule_policies_forecasts(
    name: str, regime: str, row: int | None, forecast: UncommittedForecast
) -> None:
    """At every decision of a run of the rolling-horizon policy before the horizon, the
    inputs it planned on carry the rule policies' forecasts of the same observation, and
    they are the planning inputs of that observation under the same declared choices."""
    chosen = setting(name)
    policy = recording_policy(chosen, RollingHorizonSettings(uncommitted_forecast=forecast))
    opened = chosen.open()
    path = flat(opened) if row is None else generated_path(name, row)
    record = run_standard(opened, path, _conditions(name, regime), policy)
    check_run(record, policy, chosen.config)
    checked = 0
    for decision in policy.decisions:
        observation = policy.observations[decision.day]
        again = planning_inputs(
            observation,
            chosen.config,
            margin_model=policy.margin_model,
            settings=PlanningSettings(uncommitted_forecast=forecast),
        )
        assert again == decision.inputs
        if decision.day < chosen.config.time.horizon_days:
            _check_forecasts(decision.inputs, observation, policy)
            checked += 1
    assert checked >= 4


# One validator ------------------------------------------------------------------------------


def test_every_policy_uses_the_common_validator() -> None:
    """The rule policies and the rolling-horizon policy hold the common validator of the
    configuration, with the contract rule of every action kind; every action each proposes
    on a generated path under severe funding passes a fresh common validator unchanged and
    is accepted by the contract handlers."""
    chosen = setting("reference")
    kinds = set(ActionValidator(chosen.config).rules)
    path = generated_path("reference", 2)
    funding = _conditions("reference", "severe")
    for name in POLICY_NAMES:
        policy = standard_policy(name, chosen.config, parameters=chosen.parameters)
        assert isinstance(policy.validator, ActionValidator)
        assert set(policy.validator.rules) == kinds
        assert policy.validator.config is chosen.config
        wrapper = _Observed(policy)
        record = run_standard(chosen.open(), path, funding, wrapper)
        assert all(action.accepted for action in record.actions)
        validator = ActionValidator(chosen.config)
        for day, observation in wrapper.observations.items():
            proposed = [a for a in record.actions if a.day == day]
            actions = wrapper.policy.decide(observation)
            assert [a.as_record() for a in actions] == [a.action for a in proposed]
            validation = validator.validate(observation, actions)
            assert validation.accepted == tuple(actions)
            assert not validation.clips
