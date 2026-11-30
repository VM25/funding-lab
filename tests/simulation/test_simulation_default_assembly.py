"""Dealer default through the standard assembly of the event engine.

Every close-out figure is checked against the exposure-only run of the same market path:
``N_k = V_k(t_x) + U_k(tau) - C_k(tau - 1)`` with ``R_k`` and ``Q_k`` the balances after the
settlements of ``tau - 1``, so that the integrated close-out and the close-out exposure
``XE_k(tau) = max(N_k, 0)`` agree to 1e-9. In the plain setting the same figures are also the
round numbers of the hand-calculated table. Every run reconciles the accounting identity
after every state-changing position with no violation.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "margin"))

import dataclasses
import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pytest
from counterparty_testing import (
    DEALER_A,
    DEALER_B,
    conditions,
    configuration,
    engine_path,
    flat,
    model,
    opened,
    parameters,
    sample,
)
from counterparty_testing import (
    run_with_defaults as run_with_inserted_component,
)
from margin_testing import walk

from marginbound.calibration.parameters import DistributionName
from marginbound.counterparty.default import default_component_factory
from marginbound.counterparty.exposure import ExposureConfiguration, netting_set_paths
from marginbound.counterparty.types import (
    CloseOutRecord,
    DefaultSchedule,
    NettingSetPaths,
    close_out_exposure,
)
from marginbound.institution.accounts import AttributionCategory
from marginbound.institution.inventory import FREE, custodian
from marginbound.institution.positions import EventPosition
from marginbound.market.paths import MarketPaths
from marginbound.market.state import MarketState
from marginbound.simulation import (
    DEFAULT_COMPONENT_INDEX,
    STANDARD_POLICIES,
    DefaultPathRun,
    HoldPolicy,
    InvalidInputError,
    ObligationKind,
    ObligationStatus,
    PathStatus,
    default_schedule,
    run_standard,
    run_with_defaults,
    run_with_thresholds,
    standard_components,
)

TOL = 1e-9
RHO = 0.40
TAU = 4
MIDDLE = 0.95
Setting = Literal["plain", "reference"]
SETTINGS: tuple[Setting, ...] = ("plain", "reference")

# (name, c, x, plain table: RC, R, Q, N, cash paid, loss RC, loss Q, recovery claim)
CASES = (
    ("return of excess margin", 0.87, 0.90, (2.00, 2.60, 0.00, -0.60, 0.60, 0.00, 0.00, 0.00)),
    ("under-collateralised claim", 0.93, 0.90, (2.00, 1.40, 0.00, 0.60, 0.00, 0.36, 0.00, 0.24)),
    ("over-posted margin", 1.105, 1.075, (-1.50, 0.00, 2.10, 0.60, 0.00, 0.00, 0.36, 0.24)),
    ("fund payable", 1.045, 1.075, (-1.50, 0.00, 0.90, -0.60, 0.60, 0.00, 0.00, 0.00)),
    ("claim with margin posted", 1.025, 0.90, (2.00, 0.00, 0.50, 2.50, 0.00, 1.20, 0.30, 1.00)),
    ("zero replacement cost", 1.025, 1.00, (0.00, 0.00, 0.50, 0.50, 0.00, 0.00, 0.30, 0.20)),
)


def _case_path(c: float, x: float, t_x: int = 12) -> list[float]:
    """Index at ``c`` at closes 1-2 (the day-2 call sets the margin), ``x`` at close 3,
    0.95 at closes 4 to ``t_x - 1`` and ``x`` again from close ``t_x``."""
    return [c, c, x, *([MIDDLE] * (t_x - TAU)), x]


def _market_paths(states: Sequence[MarketState]) -> MarketPaths:
    """One-row market paths holding exactly the closes of ``states``."""
    days = len(states)
    return MarketPaths(
        path_ids=np.array([0], dtype=np.int64),
        dates=tuple(state.date for state in states),
        node_years=states[0].node_maturities_years,
        node_rates=np.array([[state.node_rates for state in states]], dtype=np.float64),
        equity_index=np.array([[state.equity_index for state in states]], dtype=np.float64),
        equity_innovation_sum=np.zeros((1, days)),
        equity_beyond_range=np.zeros((1, days), dtype=bool),
        node_beyond_range=np.zeros((1, days), dtype=bool),
    )


@dataclasses.dataclass(frozen=True)
class Expected:
    """Close-out figures of the exposure-only run of a path."""

    value_before: float
    value: float
    unpaid: float
    received: float
    posted: float
    exposure: float
    exposure_posted: float

    @property
    def settlement(self) -> float:
        return self.value + self.unpaid - self.received + self.posted


def _exposure_setting(setting: Setting) -> ExposureConfiguration:
    return ExposureConfiguration.build(configuration(setting), parameters(setting))


def _expected_from(
    netting: NettingSetPaths,
    exposure: ExposureConfiguration,
    dealer: str,
    tau: int,
    *,
    row: int = 0,
    margin_period: int | None = None,
    move: float = 0.0,
) -> Expected:
    timing = exposure.timing(dealer, margin_period)
    t_x = timing.dates(tau).valuation_day
    value = float(netting.value[row, t_x])
    if t_x >= tau:
        value += move * float(netting.equity_exposure[row, t_x])
    collateral = float(netting.collateral[row, tau - 1])
    posted = float(netting.posted[row, tau - 1])
    xe = close_out_exposure(netting, timing, exposure.horizon, move)
    return Expected(
        value_before=float(netting.value[row, tau - 1]),
        value=value,
        unpaid=float(netting.unpaid_at_open[row, tau]),
        received=collateral + posted,
        posted=posted,
        exposure=float(xe.collateralised[row, tau]),
        exposure_posted=float(xe.posted_part[row, tau]),
    )


def _expected(
    setting: Setting,
    states: Sequence[MarketState],
    dealer: str,
    tau: int,
    *,
    margin_period: int | None = None,
    move: float = 0.0,
) -> Expected:
    exposure = _exposure_setting(setting)
    netting = netting_set_paths(exposure, _market_paths(states))[dealer]
    return _expected_from(netting, exposure, dealer, tau, margin_period=margin_period, move=move)


def _run(
    setting: Setting,
    states: Sequence[MarketState],
    schedule: DefaultSchedule,
    *,
    funding: str = "normal",
    policy: object | None = None,
    margin_period: int | None = None,
    recovery_rate: float | None = None,
    move: float = 0.0,
) -> DefaultPathRun:
    op = opened(setting)
    config = op.state.configuration
    return run_with_defaults(
        op,
        states,
        conditions(funding, config),
        HoldPolicy() if policy is None else policy,  # type: ignore[arg-type]
        schedule,
        margin_period=margin_period,
        recovery_rate=recovery_rate,
        default_move=move,
    )


def _check_fixed(record: CloseOutRecord, expected: Expected, rho: float = RHO) -> None:
    n = expected.settlement
    claim = max(n, 0.0)
    posted_part = min(expected.posted, claim)
    assert record.fixed
    assert record.value_at_default == pytest.approx(expected.value_before, abs=TOL)
    assert (record.received, record.posted, record.unpaid) == pytest.approx(
        (expected.received, expected.posted, expected.unpaid), abs=TOL
    )
    assert record.replacement_cost == pytest.approx(expected.value + expected.unpaid, abs=TOL)
    assert record.settlement_amount == pytest.approx(n, abs=TOL)
    assert record.fund_payable == pytest.approx(max(-n, 0.0), abs=TOL)
    assert record.loss_posted_collateral == pytest.approx((1 - rho) * posted_part, abs=TOL)
    assert record.loss_replacement_cost == pytest.approx((1 - rho) * (claim - posted_part), abs=TOL)
    assert record.recovery_claim == pytest.approx(rho * claim, abs=TOL)
    assert record.credit_loss == pytest.approx((1 - rho) * claim, abs=TOL)
    assert record.claim_outstanding is None
    # The integrated close-out and the exposure-only close-out exposure agree.
    assert claim == pytest.approx(expected.exposure, abs=TOL)
    assert posted_part == pytest.approx(expected.exposure_posted, abs=TOL)


def _check_clean(run: DefaultPathRun) -> None:
    assert run.record.status is PathStatus.VALID, run.record.error
    assert run.record.reconciliation_checks > 0
    assert run.record.reconciliation_violations == 0


# Assembly -----------------------------------------------------------------------------------


def test_assembly_without_a_schedule_is_unchanged() -> None:
    op = opened("reference")
    config = op.state.configuration
    funding = conditions("normal", config)
    base = standard_components(config, funding)
    assert [c.name for c in base] == [
        "funding_conditions",
        "variation_margin",
        "independent_amount",
        "standby",
        "repo",
        "sales",
    ]
    with_default = standard_components(config, funding, DefaultSchedule.none())
    names = [c.name for c in with_default]
    assert names[DEFAULT_COMPONENT_INDEX] == "dealer_default"
    assert names[:1] + names[2:] == [c.name for c in base]
    with pytest.raises(InvalidInputError, match="only with a default schedule"):
        standard_components(config, funding, margin_period=5)
    with pytest.raises(InvalidInputError):
        standard_components(config, funding, "dealer_a")  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        standard_components(config, funding, DefaultSchedule.none(), margin_period=0)
    with pytest.raises(InvalidInputError):
        standard_components(config, funding, DefaultSchedule.none(), recovery_rate=1.5)


@pytest.mark.parametrize("policy", STANDARD_POLICIES)
def test_an_empty_schedule_changes_no_figure(policy: str) -> None:
    paths = sample("reference", "equity_stressed", "student_t")
    for row in range(3):
        states = engine_path(paths, row, "reference", "equity_stressed", "student_t")
        config = configuration("reference")
        plain = run_standard(opened("reference"), states, conditions("tightened", config), policy)
        run = run_with_defaults(
            opened("reference"),
            states,
            conditions("tightened", config),
            policy,
            DefaultSchedule.none(),
        )
        assert run.close_outs == () and run.not_determined == ()
        assert run.record.status is plain.status
        assert run.record.survival_days == plain.survival_days
        assert run.record.failure == plain.failure
        assert run.record.obligations == plain.obligations
        assert run.record.actions == plain.actions
        assert len(run.record.daily) == len(plain.daily)
        for ours, theirs in zip(run.record.daily, plain.daily, strict=True):
            assert (ours.free_cash, ours.nav, ours.total_assets) == (
                theirs.free_cash,
                theirs.nav,
                theirs.total_assets,
            )
            assert dict(ours.attribution) == dict(theirs.attribution)
        assert run.record.reconciliation_violations == 0


def test_the_assembly_equals_the_component_inserted_by_hand() -> None:
    op_a, op_b = opened("reference"), opened("reference")
    path = walk(op_a, _case_path(0.93, 0.90))
    schedule = DefaultSchedule.from_days({DEALER_A: TAU})
    ours = run_with_defaults(
        op_a, path, conditions("normal", op_a.state.configuration), "waterfall", schedule
    )
    theirs = run_with_inserted_component(
        op_b,
        conditions("normal", op_b.state.configuration),
        schedule,
        default_component_factory(),
        "waterfall",
        path=path,
        event_log=False,
    )
    assert ours.record == theirs.record
    assert ours.close_outs == theirs.default_component.close_out_records()  # type: ignore[attr-defined]


# Worked cases -------------------------------------------------------------------------------


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_worked_case(setting: Setting, case: tuple[str, float, float, tuple[float, ...]]) -> None:
    _, c, x, table = case
    op = opened(setting)
    states = walk(op, _case_path(c, x))
    run = _run(setting, states, DefaultSchedule.from_days({DEALER_A: TAU}))
    _check_clean(run)
    (record,) = run.close_outs
    dates = record.dates
    assert (dates.default_day, dates.collateral_day, dates.valuation_day) == (TAU, 2, 12)
    assert (dates.payment_day, dates.ia_release_day, dates.ia_free_day) == (13, 13, 14)
    expected = _expected(setting, states, DEALER_A, TAU)
    _check_fixed(record, expected)
    n = expected.settlement
    if setting == "plain":
        rc, received, posted, settlement, paid, loss_rc, loss_q, recovery = table
        assert (expected.value + expected.unpaid, expected.received, expected.posted) == (
            pytest.approx((rc, received, posted), abs=TOL)
        )
        assert n == pytest.approx(settlement, abs=TOL)
        assert record.fund_payable == pytest.approx(paid, abs=TOL)
        assert (record.loss_replacement_cost, record.loss_posted_collateral) == pytest.approx(
            (loss_rc, loss_q), abs=TOL
        )
        assert record.recovery_claim == pytest.approx(recovery, abs=TOL)
    else:
        # Collateral interest accrues in the reference setting.
        assert expected.unpaid != 0.0
    # An amount owed by the fund is paid in full at the cash deadline of t_x + 1.
    close_outs = [
        item for item in run.record.obligations if item.obligation.kind is ObligationKind.CLOSE_OUT
    ]
    if n < 0.0:
        (item,) = close_outs
        assert item.obligation.day == 13
        assert item.status is ObligationStatus.PAID
        assert item.obligation.amount == pytest.approx(-n, abs=TOL)
        assert record.payable_paid
    else:
        assert close_outs == []
        assert not record.payable_paid
    assert record.settled_in_horizon
    # Cumulative credit loss through the allowance from tau to the horizon.
    credit = math.fsum(
        run.record.day(d).attribution[str(AttributionCategory.CREDIT_LOSS)] for d in range(TAU, 31)
    )
    assert credit == pytest.approx(-(1 - RHO) * max(n, 0.0), abs=TOL)


# Boundaries ---------------------------------------------------------------------------------


@pytest.mark.parametrize("setting", SETTINGS)
def test_default_on_day_one_has_no_collateral(setting: Setting) -> None:
    op = opened(setting)
    states = walk(op, [0.95])
    run = _run(setting, states, DefaultSchedule.from_days({DEALER_A: 1}))
    _check_clean(run)
    (record,) = run.close_outs
    assert (record.dates.collateral_day, record.dates.valuation_day) == (0, 10)
    assert (record.received, record.posted) == (0.0, 0.0)
    expected = _expected(setting, states, DEALER_A, 1)
    _check_fixed(record, expected)
    if setting == "plain":
        assert record.settlement_amount == pytest.approx(1.00, abs=TOL)
        assert record.recovery_claim == pytest.approx(0.40, abs=TOL)


@pytest.mark.parametrize("setting", SETTINGS)
def test_default_on_day_thirty_is_outstanding(setting: Setting) -> None:
    op = opened(setting)
    states = walk(op, [*([0.95] * 29), 0.90])
    run = _run(setting, states, DefaultSchedule.from_days({DEALER_A: 30}))
    _check_clean(run)
    (record,) = run.close_outs
    assert (record.dates.valuation_day, record.dates.payment_day) == (38, 39)
    assert not record.fixed and record.settlement_amount is None
    assert not record.settled_in_horizon
    netting = netting_set_paths(_exposure_setting(setting), _market_paths(states))[DEALER_A]
    claim = (
        float(netting.value[0, 30])
        - float(netting.collateral[0, 29])
        + float(netting.unpaid_at_open[0, 30])
    )
    assert record.claim_outstanding == pytest.approx(claim - (1 - RHO) * max(claim, 0.0), abs=TOL)
    assert record.ia_free_day is None
    assert record.ia_trapped_days == 1


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize(("tau", "inside"), [(21, True), (22, False)])
def test_horizon_boundary_of_the_close_out(setting: Setting, tau: int, inside: bool) -> None:
    op = opened(setting)
    states = walk(op, [0.97, 0.97, *([1.02] * 23), 1.06])
    run = _run(setting, states, DefaultSchedule.from_days({DEALER_B: tau}))
    _check_clean(run)
    (record,) = run.close_outs
    assert record.dates.payment_day == tau + 9
    assert record.fixed
    _check_fixed(record, _expected(setting, states, DEALER_B, tau))
    assert record.settled_in_horizon is inside


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("tau", [1, 4, 17])
def test_one_day_close_out_period(setting: Setting, tau: int) -> None:
    op = opened(setting)
    states = walk(op, [1.02, 1.04, 0.96, *([0.94] * 14), 1.05])
    run = _run(
        setting, states, DefaultSchedule.from_days({DEALER_A: tau}), margin_period=1, move=-0.10
    )
    _check_clean(run)
    (record,) = run.close_outs
    t_x = max(max(tau - 2, 0) + 1, tau - 1)
    assert record.dates.valuation_day == t_x
    expected = _expected(setting, states, DEALER_A, tau, margin_period=1, move=-0.10)
    _check_fixed(record, expected)
    if tau > 1:
        # Fixed at the open of tau from the close of tau - 1: the move has no effect.
        assert expected.value == pytest.approx(
            float(
                netting_set_paths(_exposure_setting(setting), _market_paths(states))[
                    DEALER_A
                ].value[0, tau - 1]
            ),
            abs=TOL,
        )
        assert record.dates.payment_day == tau


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("rate", [0.0, 1.0, 0.15, 0.55])
def test_recovery_rate_bounds(setting: Setting, rate: float) -> None:
    op = opened(setting)
    states = walk(op, _case_path(1.025, 0.90))
    run = _run(setting, states, DefaultSchedule.from_days({DEALER_A: TAU}), recovery_rate=rate)
    _check_clean(run)
    (record,) = run.close_outs
    _check_fixed(record, _expected(setting, states, DEALER_A, TAU), rho=rate)
    if rate == 1.0:
        assert record.credit_loss == 0.0
    if rate == 0.0:
        assert record.recovery_claim == 0.0


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("case", [CASES[0], CASES[4]], ids=["fund pays", "claim"])
def test_independent_amount_on_default(
    setting: Setting, case: tuple[str, float, float, tuple[float, ...]]
) -> None:
    _, c, x, _ = case
    op = opened(setting)
    states = walk(op, _case_path(c, x))
    schedule = DefaultSchedule.from_days({DEALER_A: TAU})
    run = _run(setting, states, schedule)
    _check_clean(run)
    (record,) = run.close_outs
    assert record.independent_amount > 0.0
    # Never offset: the settlement amount excludes the independent amount.
    _check_fixed(record, _expected(setting, states, DEALER_A, TAU))
    # The same run with the component inserted by hand exposes the institution's state:
    # the securities stay at the custodian until the release day and are free the next.
    by_hand = run_with_inserted_component(
        opened(setting),
        conditions("normal", configuration(setting)),
        schedule,
        default_component_factory(),
        HoldPolicy(),
        path=states,
        event_log=False,
    )
    assert by_hand.record == run.record
    moves = [
        (item.day, item.position, item.destination)
        for item in by_hand.opened.state.inventory.records
        if item.source == custodian(DEALER_A)
    ]
    assert moves == [(13, EventPosition.CASH_DEADLINE, FREE)]
    assert (record.ia_free_day, record.ia_trapped_days) == (14, 10)


# Thresholds ---------------------------------------------------------------------------------


def test_default_day_from_thresholds() -> None:
    cumulative = np.concatenate(([0.0], np.cumsum(np.full(30, 0.01))))
    schedule = default_schedule(
        {DEALER_A: 0.035, DEALER_B: 5.0},
        {DEALER_A: cumulative, DEALER_B: cumulative},
        horizon=30,
        path_id=7,
    )
    assert schedule.default_day(DEALER_A) == 4
    assert schedule.default_day(DEALER_B) is None
    assert schedule.path_id == 7
    exact = default_schedule({DEALER_A: 0.01}, {DEALER_A: cumulative}, horizon=30)
    assert exact.default_day(DEALER_A) == 1
    last = default_schedule({DEALER_A: 0.30}, {DEALER_A: cumulative}, horizon=30)
    assert last.default_day(DEALER_A) == 30
    for thresholds, intensity in (
        ({DEALER_A: 0.0}, {DEALER_A: cumulative}),
        ({DEALER_A: math.inf}, {DEALER_A: cumulative}),
        ({DEALER_A: 0.1}, {DEALER_B: cumulative}),
        ({DEALER_A: 0.1}, {DEALER_A: cumulative[:20]}),
        ({DEALER_A: 0.1}, {DEALER_A: -cumulative}),
        ({DEALER_A: 0.1}, {DEALER_A: cumulative + 1.0}),
    ):
        with pytest.raises(InvalidInputError):
            default_schedule(thresholds, intensity, horizon=30)


def test_run_with_thresholds_is_the_run_of_its_schedule() -> None:
    op = opened("reference")
    states = walk(op, _case_path(0.93, 0.90))
    cumulative = np.concatenate(([0.0], np.cumsum(np.full(30, 0.02))))
    config = op.state.configuration
    from_thresholds = run_with_thresholds(
        op,
        states,
        conditions("normal", config),
        "buffer",
        {DEALER_A: 0.07, DEALER_B: 9.0},
        {DEALER_A: cumulative, DEALER_B: cumulative},
        path_id=3,
    )
    assert from_thresholds.schedule.default_day(DEALER_A) == 4
    direct = run_with_defaults(
        opened("reference"),
        states,
        conditions("normal", config),
        "buffer",
        from_thresholds.schedule,
    )
    assert from_thresholds.record == direct.record
    assert from_thresholds.close_outs == direct.close_outs


def test_invalid_runs() -> None:
    op = opened("plain")
    config = op.state.configuration
    funding = conditions("normal", config)
    with pytest.raises(InvalidInputError):
        run_with_defaults(
            op, flat(op), funding, "waterfall", DefaultSchedule.none(), default_move=-1.0
        )
    with pytest.raises(InvalidInputError):
        run_with_defaults(op, flat(op)[1:], funding, "waterfall", DefaultSchedule.none())
    with pytest.raises(InvalidInputError):
        run_with_defaults(object(), flat(op), funding, "waterfall", DefaultSchedule.none())  # type: ignore[arg-type]
    unknown = run_with_defaults(
        op, flat(op), funding, "waterfall", DefaultSchedule.from_days({"dealer_z": 3})
    )
    assert unknown.record.status is PathStatus.INVALID_INPUT


# Generated paths ----------------------------------------------------------------------------

REGIME = "equity_stressed"
LAW: DistributionName = "student_t"
FUNDING = ("normal", "tightened", "severe")


@pytest.mark.parametrize("funding", FUNDING)
@pytest.mark.parametrize("policy", STANDARD_POLICIES)
@pytest.mark.parametrize("dealer", [DEALER_A, DEALER_B])
def test_default_on_generated_paths(funding: str, policy: str, dealer: str) -> None:
    paths = sample("reference", REGIME, LAW)
    exposure = ExposureConfiguration.from_model(
        configuration("reference"),
        model("reference", REGIME, LAW),
        _exposure_setting("reference").spread,
    )
    netting = netting_set_paths(exposure, paths)[dealer]
    config = configuration("reference")
    for row, tau, move in ((0, 3, 0.0), (1, 9, -0.05), (2, 16, -0.10)):
        states = engine_path(paths, row, "reference", REGIME, LAW)
        run = run_with_defaults(
            opened("reference"),
            states,
            conditions(funding, config),
            policy,
            DefaultSchedule.from_days({dealer: tau}),
            default_move=move,
        )
        record = run.record
        assert record.status in (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE), record.error
        assert record.reconciliation_violations == 0
        if record.status is PathStatus.LIQUIDITY_FAILURE:
            assert record.failure is not None
            if record.failure.day < tau:
                assert run.close_outs == () and run.not_determined == (dealer,)
                continue
        (close_out,) = run.close_outs
        if record.status is PathStatus.VALID and close_out.fixed:
            expected = _expected_from(netting, exposure, dealer, tau, row=row, move=move)
            _check_fixed(close_out, expected)


def test_both_dealers_default_with_the_move_once_per_default() -> None:
    paths = sample("reference", REGIME, LAW)
    states = engine_path(paths, 4, "reference", REGIME, LAW)
    config = configuration("reference")
    schedule = DefaultSchedule.from_days({DEALER_A: 5, DEALER_B: 7})
    run = run_with_defaults(
        opened("reference"),
        states,
        conditions("normal", config),
        "waterfall",
        schedule,
        default_move=-0.05,
    )
    _check_clean(run)
    exposure = _exposure_setting("reference")
    shifted = [
        dataclasses.replace(
            state,
            equity_index=state.equity_index * 0.95 ** len(schedule.defaulted_by(state.day)),
        )
        for state in states
    ]
    netting = netting_set_paths(exposure, _market_paths(shifted))
    for record in run.close_outs:
        dealer, tau = record.dealer, record.dates.default_day
        t_x = record.dates.valuation_day
        n = (
            float(netting[dealer].value[0, t_x])
            + float(netting[dealer].unpaid_at_open[0, tau])
            - float(netting[dealer].collateral[0, tau - 1])
        )
        assert record.settlement_amount == pytest.approx(n, abs=TOL)
