"""The waterfall and the policy that never sells: elections, the order of today's funding,
tomorrow's known obligations, the order in which a shortfall is raised, releases, purity
and the absence of lookahead.

Hand cases, plain setting (a unit of a note is worth 1.00; equity 100 a unit):

* complete withdrawal of overnight funding on day 5 with 16.00 due: 10.00 of cash, no
  uncommitted availability, the standby limit 5.00 drawn against ``5 / 0.93`` of T2;
  unmet 1.00, and 6.00 with no standby; with availability, 6.00 borrowed against
  ``6 / 0.95`` of T2 and nothing drawn;
* a repo deficit of 2.00 called: ``2 / 0.95`` of T2 pledged; with 0.50 of free T2 only,
  0.475 elected and 1.525 left in cash; a standby deficit of 4.00 on 4.00 drawn with only
  equity free: equity counts at most 2.00, ``2 / 75`` units pledged; an independent-amount
  deficit of 1.00 at dealer A: ``1 / 0.98`` of T2;
* 12.00 due tomorrow against 10.00 of cash: 2.00 of T2 sold; 60.00 and a term maturity of
  12.00 due tomorrow: T2 24.00, T5 15.00, 12.00 of T10 unwound, 0.11 equity units sold;
* severe regime, day 5: 0.25 of the overnight tranche rolled, so 12.00 due tomorrow; the
  multiplier 1.5 from day 6 implies independent-amount calls of ``5.40 - 3.675 = 1.725``
  and ``3.15 - 2.205 = 0.945``, for which ``1.725 / 0.98`` and ``0.945 / 0.98`` of T2 are
  set aside; 2.00 of T2 sold;
* releases on day 1: ``(42.75 - 40 - 0.02 x 40) / 0.95`` of T5 from the repo pool,
  ``(3.675 - 3.60 - 0.02 x 3.60) / 0.98`` and ``(2.205 - 2.10 - 0.02 x 2.10) / 0.98`` of
  T2 from the custodians;
* variation margin called from a dealer: 2.00 on a value of 2.00; nothing on 0.20; 0.26
  on an unrounded 0.2549; 1.00 of posted margin returned and 0.50 delivered on a value of
  0.50 with 1.00 posted.
"""

from __future__ import annotations

import math

import pytest
from policies_testing import (
    DEALER_A,
    DEALER_B,
    RecordingPolicy,
    cash_obligation,
    config_with,
    decisions,
    observe,
    open_plain_funding,
    plain_config,
    run_policy,
    shocked,
    standby_terms,
    with_state,
)

from marginbound.funding.actions import (
    Borrow,
    DrawStandby,
    PledgeIndependentAmount,
    PledgeRepo,
    PledgeStandby,
    ReleaseIndependentAmount,
    ReleaseRepo,
    Sell,
    Unwind,
    borrow,
)
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import FREE
from marginbound.policies import (
    UNWIND_ORDER,
    ActionValidator,
    DecisionDraft,
    NoSalesPolicy,
    PolicyName,
    UncommittedForecast,
    WaterfallPolicy,
    margin_receipts,
    pledge_order,
    rule_policy,
    unwind_order,
)
from marginbound.simulation import ActionError, Obligation, ObligationKind, Observation
from marginbound.sizing import model as sizing

TOL = 1e-9


def _waterfall() -> WaterfallPolicy:
    return WaterfallPolicy(plain_config())


def _of(actions: tuple[object, ...], cls: type) -> list[object]:
    return [a for a in actions if isinstance(a, cls)]


def _single[T](actions: tuple[object, ...], cls: type[T]) -> T:
    found = [a for a in actions if isinstance(a, cls)]
    assert len(found) == 1, actions
    return found[0]


def _overnight_due(day: int, amount: float) -> tuple[int, Obligation]:
    return day, cash_obligation(f"overnight.d{day}", day, ObligationKind.OVERNIGHT_REPO, amount)


def _close_out(day: int, amount: float, notified: int) -> tuple[int, Obligation]:
    obligation = cash_obligation(
        f"close_out.d{day}", day, ObligationKind.CLOSE_OUT, amount, counterparty=DEALER_A
    )
    return notified, obligation


# Names shared with the sizing model --------------------------------------------------------


def test_policy_names_and_orders_mean_what_the_sizing_model_means() -> None:
    assert [p.value for p in PolicyName] == [p.value for p in sizing.Policy]
    for ours in PolicyName:
        theirs = sizing.Policy(ours.value)
        assert (ours.sells, ours.restores_buffer) == (theirs.sells, theirs.restores_buffer)
    assert UNWIND_ORDER == sizing.UNWIND_ORDER
    assert pledge_order(plain_config()) == ("T2", "T5", "T10", "EQ")
    assert unwind_order(plain_config()) == ("T2", "T10", "T5")
    assert rule_policy("no_sales", plain_config()).name is PolicyName.NO_SALES
    with pytest.raises(ActionError):
        rule_policy("hold_everything", plain_config())


# Today's obligations --------------------------------------------------------------------------


def test_complete_withdrawal_draws_the_standby_after_free_cash() -> None:
    observation = observe(5, regime="complete_withdrawal", obligations=[_overnight_due(5, 16.0)])
    actions = _waterfall().decide(observation)
    draw = _single(actions, DrawStandby)
    assert math.isclose(draw.amount, 5.0, abs_tol=TOL)
    assert draw.collateral[0].line == "T2"
    assert math.isclose(draw.collateral[0].quantity, 5.0 / 0.93, abs_tol=TOL)
    assert not [a for a in actions if a.kind == "borrow"]
    draft = DecisionDraft(ActionValidator(plain_config()), observation)
    policy = _waterfall()
    policy.fund_today(draft)
    assert math.isclose(-draft.end_cash, 16.0 - 10.0 - 5.0, abs_tol=TOL)
    # the uncovered 1.00 is raised for tomorrow by selling, as the waterfall does
    assert math.isclose(_single(actions, Sell).quantity, 1.0, abs_tol=TOL)


def test_complete_withdrawal_without_standby_leaves_six_unmet() -> None:
    observation = observe(
        5,
        regime="complete_withdrawal",
        obligations=[_overnight_due(5, 16.0)],
        components=[standby_terms(available=0.0)],
    )
    draft = DecisionDraft(ActionValidator(plain_config()), observation)
    _waterfall().fund_today(draft)
    assert draft.actions == []
    assert math.isclose(-draft.end_cash, 6.0, abs_tol=TOL)


def test_uncommitted_borrowing_comes_before_the_standby() -> None:
    observation = observe(5, regime="normal", obligations=[_overnight_due(5, 16.0)])
    actions = _waterfall().decide(observation)
    assert actions[0] == borrow(6.0, [("T2", 6.0 / 0.95)])
    assert not _of(actions, DrawStandby)
    # with only 3.00 of capacity left (57 of principal), the standby takes the rest
    capped = with_state(observation, balances={Account(AccountType.REPO_PRINCIPAL, "term_2"): 29.0})
    actions = _waterfall().decide(capped)
    assert actions[0] == borrow(3.0, [("T2", 3.0 / 0.95)])
    draw = _single(actions, DrawStandby)
    assert math.isclose(draw.amount, 3.0, abs_tol=TOL)


def test_every_kind_of_cash_obligation_today_is_funded() -> None:
    day = 4
    due = [
        (
            day,
            cash_obligation(
                "vm.d4", day, ObligationKind.VARIATION_MARGIN, 4.0, counterparty=DEALER_A
            ),
        ),
        (day, cash_obligation("co.d4", day, ObligationKind.CLOSE_OUT, 3.0, counterparty=DEALER_B)),
        _overnight_due(day, 5.0),
    ]
    observation = observe(day, obligations=due)
    actions = _waterfall().decide(observation)
    assert actions[0] == borrow(2.0, [("T2", 2.0 / 0.95)])


def test_the_standby_draw_is_limited_by_the_collateral_it_needs() -> None:
    observation = observe(5, regime="complete_withdrawal", obligations=[_overnight_due(5, 16.0)])
    scarce = with_state(
        observation,
        inventory={("T2", FREE): 1.0, ("T5", FREE): 0.0, ("EQ", FREE): 0.4},
    )
    draw = _single(_waterfall().decide(scarce), DrawStandby)
    # T2 0.93 and equity counted up to half the draw: d = 0.93 / 0.5 = 1.86
    assert math.isclose(draw.amount, 1.86, abs_tol=TOL)
    quantities = {item.line: item.quantity for item in draw.collateral}
    assert math.isclose(quantities["T2"], 1.0, abs_tol=TOL)
    assert math.isclose(quantities["EQ"], 0.93 / 75.0, abs_tol=TOL)


# Elections --------------------------------------------------------------------------------------


def test_a_repo_deficit_is_met_in_securities_first() -> None:
    deficit = (2, cash_obligation("repo.d2", 2, ObligationKind.REPO_DEFICIT_CASH, 2.0))
    observation = observe(2, obligations=[deficit])
    actions = _waterfall().decide(observation)
    assert isinstance(actions[0], PledgeRepo)
    elected = _single(actions, PledgeRepo)
    assert elected.securities[0].line == "T2"
    assert math.isclose(elected.securities[0].quantity, 2.0 / 0.95, abs_tol=TOL)
    scarce = with_state(observation, inventory={("T2", FREE): 0.5, ("T5", FREE): 0.0})
    draft = DecisionDraft(ActionValidator(plain_config()), scarce)
    _waterfall().elect(draft)
    assert math.isclose(draft.elected, 0.475, abs_tol=TOL)
    assert math.isclose(draft.cash_due_today, 1.525, abs_tol=TOL)


def test_a_standby_deficit_counts_equity_up_to_its_share_of_the_draw() -> None:
    deficit = (2, cash_obligation("standby.d2", 2, ObligationKind.STANDBY_DEFICIT_CASH, 4.0))
    observation = with_state(
        observe(2, obligations=[deficit]),
        balances={Account(AccountType.STANDBY_DRAWN): 4.0},
        inventory={("T2", FREE): 0.0, ("T5", FREE): 0.0},
    )
    draft = DecisionDraft(ActionValidator(plain_config()), observation)
    _waterfall().elect(draft)
    elected = _single(tuple(draft.actions), PledgeStandby)
    assert elected.securities[0].line == "EQ"
    assert math.isclose(elected.securities[0].quantity, 2.0 / 75.0, abs_tol=TOL)
    assert math.isclose(draft.elected, 2.0, abs_tol=TOL)


def test_an_independent_amount_deficit_is_met_at_the_dealers_custodian() -> None:
    deficit = (
        2,
        cash_obligation(
            "ia.d2", 2, ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH, 1.0, counterparty=DEALER_A
        ),
    )
    actions = _waterfall().decide(observe(2, obligations=[deficit]))
    elected = actions[0]
    assert isinstance(elected, PledgeIndependentAmount) and elected.dealer == DEALER_A
    assert math.isclose(elected.securities[0].quantity, 1.0 / 0.98, abs_tol=TOL)


# Tomorrow's shortfall -----------------------------------------------------------------------


def test_tomorrows_known_obligation_is_raised_by_selling_the_shortest_treasury() -> None:
    observation = observe(3, obligations=[_close_out(4, 12.0, notified=3)])
    policy = _waterfall()
    forecast = policy.forecast(DecisionDraft(policy.validator, observation))
    assert math.isclose(forecast.obligations, 12.0, abs_tol=TOL)
    assert math.isclose(forecast.projected_cash, 10.0, abs_tol=TOL)
    assert forecast.lender_dues == 0.0
    sale = _single(policy.decide(observation), Sell)
    assert sale.line == "T2" and math.isclose(sale.quantity, 2.0, abs_tol=TOL)
    costly = config_with(plain_config(), {"sales.costs.normal.treasury_rate": 0.0012})
    sale = _single(
        WaterfallPolicy(costly).decide(
            observe(3, config=costly, obligations=[_close_out(4, 12.0, 3)])
        ),
        Sell,
    )
    assert math.isclose(sale.quantity, 2.0 / (1.0 - 0.0012), abs_tol=TOL)


def test_the_order_in_which_a_shortfall_is_raised() -> None:
    term = cash_obligation("term_1.d4", 4, ObligationKind.TERM_REPO, 12.0)
    observation = observe(3, obligations=[_close_out(4, 60.0, notified=3), (3, term)])
    actions = _waterfall().decide(observation)
    raised = [
        (a.kind, a.line, round(a.quantity, 9)) for a in actions if isinstance(a, Sell | Unwind)
    ]
    assert raised == [
        ("sell", "T2", 24.0),
        ("sell", "T5", 15.0),
        ("unwind", "T10", 12.0),
        ("sell", "EQ", 0.11),
    ]


def test_pool_collateral_is_unwound_only_against_tomorrows_lender_dues() -> None:
    observation = with_state(
        observe(3, obligations=[_close_out(4, 12.0, notified=3)]),
        inventory={("T2", FREE): 0.0, ("T5", FREE): 0.0},
    )
    actions = _waterfall().decide(observation)
    assert not _of(actions, Unwind)
    sale = _single(actions, Sell)
    assert sale.line == "EQ" and math.isclose(sale.quantity, 0.02, abs_tol=TOL)


def test_equities_are_sold_within_the_daily_limit() -> None:
    observation = with_state(
        observe(6, regime="tightened", obligations=[_close_out(7, 40.0, notified=6)]),
        inventory={("T2", FREE): 0.0, ("T5", FREE): 0.0},
    )
    sale = _single(_waterfall().decide(observation), Sell)
    assert sale.line == "EQ" and math.isclose(sale.quantity, 0.2, abs_tol=TOL)


def test_the_unwind_capacity_solves_the_acceptance_test() -> None:
    term = cash_obligation("term_1.d6", 6, ObligationKind.TERM_REPO, 12.0)
    observation = observe(5, regime="severe", obligations=[(5, term)])
    policy = _waterfall()
    draft = DecisionDraft(policy.validator, observation)
    assert math.isclose(policy.unwind_capacity(draft, "T10"), 20.0, abs_tol=TOL)
    assert draft.propose(Unwind("T10", 20.0))
    capacity = policy.unwind_capacity(draft, "T5")
    assert math.isclose(capacity, (25 * 0.9 - 12.0) / 0.9, abs_tol=1e-9)
    assert draft.propose(Unwind("T5", capacity * (1 - 1e-12)))
    short = with_state(observation, balances={Account(AccountType.REPO_PRINCIPAL, "term_2"): 15.0})
    draft = DecisionDraft(policy.validator, short)
    assert policy.unwind_capacity(draft, "T10") == 0.0


def test_severe_onset_forecast_sets_securities_aside_for_notified_calls() -> None:
    observation = observe(5, regime="severe")
    policy = _waterfall()
    draft = DecisionDraft(policy.validator, observation)
    forecast = policy.forecast(draft)
    assert math.isclose(forecast.obligations, 12.0, abs_tol=TOL)
    assert math.isclose(forecast.lender_dues, 12.0, abs_tol=TOL)
    assert forecast.coverage_calls == 0.0
    assert math.isclose(draft.reserved["T2"], (1.725 + 0.945) / 0.98, abs_tol=TOL)
    sale = _single(policy.decide(observation), Sell)
    assert sale.line == "T2" and math.isclose(sale.quantity, 2.0, abs_tol=TOL)
    # with 2.00 of free T2, the calls take it and T5 is sold instead
    scarce = with_state(observation, inventory={("T2", FREE): 2.0})
    draft = DecisionDraft(policy.validator, scarce)
    forecast = policy.forecast(draft)
    assert math.isclose(draft.reserved["T2"], 2.0, abs_tol=TOL)
    assert math.isclose(
        draft.reserved["T5"], (0.945 - (2.0 - 1.725 / 0.98) * 0.98) / 0.96, abs_tol=TOL
    )
    sale = _single(policy.decide(scarce), Sell)
    assert sale.line == "T5" and math.isclose(sale.quantity, 2.0, abs_tol=TOL)


def test_the_commitment_fee_is_a_known_obligation_on_its_payment_day() -> None:
    config = config_with(plain_config(), {"standby.commitment_fee_rate": 0.003})
    observation = observe(20, config=config)
    policy = WaterfallPolicy(config)
    forecast = policy.forecast(DecisionDraft(policy.validator, observation))
    # undrawn 5.00 at 0.30% for the three days from 30 January to 2 February
    assert math.isclose(forecast.obligations, 5.0 * 0.003 * 3 / 360, abs_tol=TOL)
    assert (
        policy.forecast(DecisionDraft(policy.validator, observe(19, config=config))).obligations
        == 0.0
    )


def test_no_sales_never_sells_or_unwinds() -> None:
    observation = observe(3, obligations=[_close_out(4, 30.0, notified=3)])
    actions = NoSalesPolicy(plain_config()).decide(observation)
    assert not _of(actions, Sell) and not _of(actions, Unwind)


# Margin receipts -------------------------------------------------------------------------------


def _receipts(observation: Observation, value: float, posted: float = 0.0) -> float:
    changed = with_state(
        observation,
        values={DEALER_A: value, DEALER_B: 0.0},
        balances={Account(AccountType.VARIATION_MARGIN_POSTED, DEALER_A): posted},
    )
    return margin_receipts(ActionValidator(plain_config()).view(changed))


def test_variation_margin_called_from_the_dealers() -> None:
    observation = observe(2)
    assert math.isclose(_receipts(observation, 2.0), 2.0, abs_tol=TOL)
    assert _receipts(observation, 0.2) == 0.0
    assert math.isclose(_receipts(observation, 0.2549), 0.26, abs_tol=TOL)
    assert math.isclose(_receipts(observation, -0.5, posted=1.0), 0.5, abs_tol=TOL)
    assert math.isclose(_receipts(observation, 0.5, posted=1.0), 1.5, abs_tol=TOL)
    restricted = config_with(
        plain_config(), {"agreements.0.variation_margin.received_cash_use": "restricted"}
    )
    changed = with_state(
        observation,
        values={DEALER_A: 0.5},
        balances={Account(AccountType.VARIATION_MARGIN_POSTED, DEALER_A): 1.0},
    )
    assert math.isclose(
        margin_receipts(ActionValidator(restricted).view(changed)), 1.0, abs_tol=TOL
    )


# Releases ----------------------------------------------------------------------------------------


def test_excess_above_the_cushion_is_released() -> None:
    actions = _waterfall().decide(observe(1))
    repo = _single(actions, ReleaseRepo)
    assert repo.securities[0].line == "T5"
    assert math.isclose(repo.securities[0].quantity, (42.75 - 40 - 0.8) / 0.95, abs_tol=TOL)
    released = {a.dealer: a.securities[0].quantity for a in _of(actions, ReleaseIndependentAmount)}  # type: ignore[attr-defined]
    assert math.isclose(released[DEALER_A], (3.675 - 3.6 - 0.072) / 0.98, abs_tol=TOL)
    assert math.isclose(released[DEALER_B], (2.205 - 2.1 - 0.042) / 0.98, abs_tol=TOL)
    assert repo.cash == 0.0


def test_releases_use_the_more_conservative_notified_terms() -> None:
    # severe, day 5: the 10% haircut of day 6 leaves 0.50 of excess, below the 0.80
    # cushion; the 1.5 multiplier of day 6 leaves no independent-amount excess
    actions = _waterfall().decide(observe(5, regime="severe"))
    assert not _of(actions, ReleaseRepo) and not _of(actions, ReleaseIndependentAmount)


# Purity and lookahead ---------------------------------------------------------------------------


def test_a_policy_is_a_pure_function_of_the_observation() -> None:
    observation = observe(5, regime="severe")
    record = observation.as_record()
    for name in PolicyName:
        policy = rule_policy(name, plain_config())
        first = policy.decide(observation)
        assert policy.decide(observation) == first
        assert rule_policy(name, plain_config()).decide(observation) == first
    assert observation.as_record() == record


def _decisions(
    policy: WaterfallPolicy, regime: str, path: object = None
) -> list[tuple[object, ...]]:
    recorder = RecordingPolicy(policy.decide)
    run_policy(recorder, regime=regime, path=path)  # type: ignore[arg-type]
    return [tuple(d) for d in recorder.decisions]


@pytest.mark.parametrize("name", list(PolicyName))
def test_no_lookahead_and_the_positive_control(name: PolicyName) -> None:
    opened = open_plain_funding()
    policy = rule_policy(name, plain_config())
    base = _decisions(policy, "severe")
    moved = _decisions(
        policy, "severe", shocked(opened, 10, equity_factor=1.2, node_shift=(0.01,) * 8)
    )
    assert moved[:10] == base[:10]
    normal = _decisions(policy, "normal")
    assert normal[:4] == base[:4]
    if name.sells:
        assert normal[4] != base[4]


def test_rule_policies_are_deterministic_and_pass_the_validator() -> None:
    validator = ActionValidator(plain_config())
    for name in PolicyName:
        for regime in ("normal", "tightened", "severe", "complete_withdrawal"):
            recorder = RecordingPolicy(rule_policy(name, plain_config()).decide)
            first = run_policy(recorder, regime=regime)
            again = run_policy(
                RecordingPolicy(rule_policy(name, plain_config()).decide), regime=regime
            )
            assert first.actions == again.actions
            for observation, actions in zip(recorder.observations, recorder.decisions, strict=True):
                result = validator.validate(observation, actions)
                assert len(result.accepted) == len(actions)


# Forecasting sensitivity: no uncommitted rollover beyond today ----------------------------


def test_no_uncommitted_rollover_beyond_today_counts_the_overnight_tranche_as_due() -> None:
    """Day 3 of the plain path: the overnight tranche of 16 is rolled at today's fraction of
    1 in the base forecast, so tomorrow needs nothing. Under the sensitivity none of it is
    assumed rolled: tomorrow's lender dues are 16 against 10 of cash, and the shortfall of
    6 is raised by selling T2."""
    observation = observe(3)
    base = WaterfallPolicy(plain_config())
    stressed = WaterfallPolicy(plain_config(), uncommitted_forecast=UncommittedForecast.NO_ROLLOVER)
    assert base.forecast(DecisionDraft(base.validator, observation)).shortfall == 0.0
    forecast = stressed.forecast(DecisionDraft(stressed.validator, observation))
    assert math.isclose(forecast.lender_dues, 16.0, abs_tol=TOL)
    assert math.isclose(forecast.shortfall, 6.0, abs_tol=TOL)
    assert not _of(base.decide(observation), Sell)
    sale = _single(stressed.decide(observation), Sell)
    assert sale.line == "T2" and math.isclose(sale.quantity, 6.0, abs_tol=TOL)


def test_no_rollover_counts_incremental_borrowing_as_due_tomorrow() -> None:
    """With 3 of incremental borrowing outstanding at an availability of 1, the base
    forecast assumes it rolls; under the sensitivity it is due tomorrow with the overnight
    tranche: lender dues of 16 + 3 = 19."""
    observation = with_state(observe(3), balances={Account(AccountType.INCREMENTAL_BORROWING): 3.0})
    base = WaterfallPolicy(plain_config())
    stressed = rule_policy(PolicyName.WATERFALL, plain_config(), uncommitted_forecast="no_rollover")
    assert stressed.uncommitted_forecast is UncommittedForecast.NO_ROLLOVER
    assert base.forecast(DecisionDraft(base.validator, observation)).lender_dues == 0.0
    dues = stressed.forecast(DecisionDraft(stressed.validator, observation)).lender_dues
    assert math.isclose(dues, 19.0, abs_tol=TOL)
    with pytest.raises(ActionError):
        rule_policy(PolicyName.WATERFALL, plain_config(), uncommitted_forecast="sometimes")


def test_no_rollover_gives_the_restoration_borrowing_no_rollover_credit() -> None:
    """Free cash 6 on day 3: the borrowed buffer restores the 4 missing by borrowing and, at
    an availability of 1, expects it rolled, so it sells nothing. Under the sensitivity the
    restoration borrowing and the overnight tranche are both due tomorrow, so it also
    sells."""
    observation = with_state(observe(3), balances={FREE_CASH: 6.0})
    base = rule_policy(PolicyName.BORROWED_BUFFER, plain_config()).decide(observation)
    stressed = rule_policy(
        PolicyName.BORROWED_BUFFER, plain_config(), uncommitted_forecast="no_rollover"
    ).decide(observation)
    assert math.isclose(_single(base, Borrow).amount, 4.0, abs_tol=TOL)
    assert not _of(base, Sell)
    assert _of(stressed, Borrow) and _of(stressed, Sell)


@pytest.mark.parametrize("regime", ["tightened", "severe"])
def test_the_sensitivity_changes_decisions_under_stress(regime: str) -> None:
    base = decisions(WaterfallPolicy(plain_config()).decide, regime=regime)
    stressed = decisions(
        WaterfallPolicy(plain_config(), uncommitted_forecast="no_rollover").decide,
        regime=regime,
    )
    assert base != stressed
