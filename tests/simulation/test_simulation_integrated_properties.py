"""Properties of the funding and margin contracts over generated market paths and funding
scenarios, with every standard component on the same path and each standard policy.

A generated path applies, from up to four days of the horizon, a move of the equity index
(up to 25% either way) and a parallel move of the zero-rate nodes (up to 150 basis points
either way), held afterwards; both settings and every funding regime are drawn, with the
complete withdrawal of overnight funding.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from integration_testing import (
    DEALER_A,
    DEALER_B,
    TOLERANCE,
    Integrated,
    conditions,
    config_with,
    flat,
    integrated,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    shifted,
)

from marginbound.config.schema import FundConfig
from marginbound.institution.accounts import AccountClass
from marginbound.institution.inventory import REPO_POOL, STANDBY_POOL, custodian
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.positions import Moment
from marginbound.market.state import MarketState
from marginbound.policies import DecisionView
from marginbound.simulation import (
    STANDARD_POLICIES,
    ActionRecord,
    ObligationForm,
    ObligationKind,
    ObligationRecord,
    ObligationStatus,
    PathStatus,
)

REGIMES = ("normal", "tightened", "severe", "complete_withdrawal")
SETTINGS = ("plain", "reference")
PROPERTY = settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=True,
)

type Shock = tuple[int, float, float]


def _shocks() -> st.SearchStrategy[list[Shock]]:
    day = st.integers(min_value=1, max_value=29)
    equity = st.floats(min_value=-0.25, max_value=0.25, allow_nan=False)
    rates = st.floats(min_value=-0.015, max_value=0.015, allow_nan=False)
    return st.lists(st.tuples(day, equity, rates), min_size=0, max_size=4)


def _path(opened: OpenedInstitution, shocks: Sequence[Shock]) -> tuple[MarketState, ...]:
    path = flat(opened)
    nodes = len(path[0].node_rates)
    for day, equity, rate in shocks:
        path = shifted(path, day, equity_factor=1.0 + equity, node_shift=(rate,) * nodes)
    return path


def _open(setting: str, config: FundConfig | None = None) -> OpenedInstitution:
    return open_plain_funding(config) if setting == "plain" else open_reference_funding(config)


def _run(
    setting: str,
    regime: str,
    policy: str,
    shocks: Sequence[Shock],
    config: FundConfig | None = None,
) -> Integrated:
    opened = _open(setting, config)
    funding = conditions(regime, opened.state.configuration)
    return integrated(opened, funding, policy, path=_path(opened, shocks), event_log=False)


_cases = st.tuples(
    st.sampled_from(SETTINGS),
    st.sampled_from(REGIMES),
    st.sampled_from(STANDARD_POLICIES),
    _shocks(),
)


@PROPERTY
@given(case=_cases)
def test_state_identities_and_statuses(case: tuple[str, str, str, list[Shock]]) -> None:
    """Every path ends with a financial status: the ledger identity (to 1e-9), the free-cash
    identity, the balance floors and inventory conservation held after every
    state-changing position (the engine checks them there); every unit of every line is in
    exactly one location at the end; every action a standard policy proposes, checked by the
    common validator, is accepted by the contract handlers."""
    run = _run(*case)
    record = run.record
    assert record.status in (PathStatus.VALID, PathStatus.LIQUIDITY_FAILURE), record.error
    assert record.reconciliation_violations == 0
    assert record.reconciliation_checks > 0
    check = run.opened.state.inventory.check()
    assert all(abs(gap) <= 1e-9 for gap in check.conservation_gaps.values())
    assert not check.negative
    assert [a for a in record.actions if not a.accepted] == []


@PROPERTY
@given(case=_cases)
def test_failure_is_the_first_unmet_obligation(case: tuple[str, str, str, list[Shock]]) -> None:
    """A failure is the first obligation not met in full in settlement order, with its
    cause and unmet amount (for a cash obligation, its amount less the free cash at the
    position); every obligation of that day before it is paid and every one after it is
    unpaid; nothing settles, moves or is decided after it."""
    run = _run(*case)
    failure = run.record.failure
    if failure is None:
        return
    due = run.obligations(failure.day)
    statuses = [item.status for item in due]
    index = [item.obligation.identifier for item in due].index(failure.obligation)
    assert statuses[index] is ObligationStatus.FAILED
    assert all(s is ObligationStatus.PAID for s in statuses[:index])
    assert all(
        item.status is ObligationStatus.UNPAID or item.discharged for item in due[index + 1 :]
    )
    failed = due[index].obligation
    assert (failed.kind, failed.counterparty, failed.position) == (
        failure.kind,
        failure.counterparty,
        failure.position,
    )
    assert failure.unmet_amount > 0.0
    if failed.form is ObligationForm.CASH:
        assert failure.unmet_amount == pytest.approx(failed.amount - failure.free_cash, abs=1e-9)
    moment = Moment(failure.day, failure.position)
    state = run.opened.state
    assert [e for e in state.ledger.entries if e.moment > moment and e.free_cash_effect()] == []
    assert [r for r in state.inventory.records if r.moment > moment] == []
    assert all(a.day <= failure.day for a in run.record.actions)
    assert all(d.post_failure for d in run.record.daily if d.day > failure.day)


@PROPERTY
@given(case=_cases)
def test_coverage_is_never_silently_breached(case: tuple[str, str, str, list[Shock]]) -> None:
    """At every decision, the coverage of the repo pool, the standby pool and each
    custodian, recomputed independently from the observation by the common validator's
    view (prior-close marks, today's haircut, pro forma for today's payments), is short by
    the call threshold or more only when a deficit of that amount was called today, and a
    deficit is called only when it is so short."""
    run = _run(*case)
    config = run.opened.state.configuration
    thresholds = {
        REPO_POOL: config.repo.call_threshold,
        STANDBY_POOL: config.standby.call_threshold,
        **{custodian(a.dealer_id): a.independent_amount.call_threshold for a in config.agreements},
    }
    kinds = {
        ObligationKind.REPO_DEFICIT_CASH: REPO_POOL,
        ObligationKind.STANDBY_DEFICIT_CASH: STANDBY_POOL,
    }
    for day, observation in run.recorder.observations.items():
        view = DecisionView(observation, config)
        called: dict[object, float] = {}
        for item in run.obligations(day):
            obligation = item.obligation
            if obligation.kind is ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH:
                called[custodian(obligation.counterparty)] = item.original_amount
            elif obligation.kind in kinds:
                called[kinds[obligation.kind]] = item.original_amount
        measured = {
            REPO_POOL: view.repo_coverage(
                view.repo_haircut, cash=-view.deficit_cash_due(REPO_POOL)
            ).deficit,
            STANDBY_POOL: view.standby_coverage(cash=-view.deficit_cash_due(STANDBY_POOL)).deficit,
            **{
                custodian(d): view.ia_coverage(d, cash=-view.deficit_cash_due(custodian(d))).deficit
                for d in (DEALER_A, DEALER_B)
            },
        }
        for location, deficit in measured.items():
            if location in called:
                assert called[location] == pytest.approx(deficit, abs=1e-9), (day, location)
                assert deficit >= thresholds[location] - 1e-9
            else:
                assert deficit < thresholds[location] + 1e-9, (day, location, deficit)


@PROPERTY
@given(
    case=_cases,
    day=st.integers(min_value=1, max_value=29),
    equity=st.floats(min_value=-0.3, max_value=0.3, allow_nan=False),
    rate=st.floats(min_value=-0.02, max_value=0.02, allow_nan=False),
)
def test_no_lookahead(
    case: tuple[str, str, str, list[Shock]], day: int, equity: float, rate: float
) -> None:
    """Changing every mark from the close of day ``t`` onward leaves every decision up to
    day ``t`` bit-identical, under each standard policy."""
    setting, regime, policy, shocks = case
    base = _run(setting, regime, policy, shocks)
    moved_shocks = [*shocks, (day, equity, rate)]
    moved = _run(setting, regime, policy, moved_shocks)
    last = min(
        day,
        base.record.failure.day if base.record.failure else 30,
        moved.record.failure.day if moved.record.failure else 30,
    )
    for d in range(1, last + 1):
        assert base.recorder.decisions.get(d) == moved.recorder.decisions.get(d), d
        assert [a.as_record() for a in base.actions(d)] == [a.as_record() for a in moved.actions(d)]


@pytest.mark.parametrize("policy", ["waterfall", "buffer", "borrowed_buffer"])
def test_notified_terms_change_the_decision(policy: str) -> None:
    """Positive control of no lookahead: the severe regime's terms are notified on day 5;
    every decision before day 5 is that of normal funding, and the day-5 decision differs."""
    normal = _run("plain", "normal", policy, [])
    severe = _run("plain", "severe", policy, [])
    for d in range(1, 5):
        assert normal.recorder.decisions[d] == severe.recorder.decisions[d]
    assert normal.recorder.decisions[5] != severe.recorder.decisions[5]


@PROPERTY
@given(case=_cases)
def test_determinism(case: tuple[str, str, str, list[Shock]]) -> None:
    """The same inputs give the same path record and the same ledger, entry for entry."""
    first = _run(*case)
    second = _run(*case)
    assert first.record.as_record() == second.record.as_record()
    assert first.opened.state.ledger.export_entries() == second.opened.state.ledger.export_entries()


_TRANSFERS = frozenset(
    {
        EntryCategory.VARIATION_MARGIN_POSTED,
        EntryCategory.VARIATION_MARGIN_RECEIVED,
        EntryCategory.VARIATION_MARGIN_RETURNED_BY_FUND,
        EntryCategory.VARIATION_MARGIN_RETURNED_TO_FUND,
        EntryCategory.RESTRICTED_MARGIN_RECEIVED,
        EntryCategory.RESTRICTED_MARGIN_RETURNED,
        EntryCategory.CASH_MARGIN_DELIVERED,
        EntryCategory.CASH_MARGIN_RETURNED,
        EntryCategory.CASH_INDEPENDENT_AMOUNT_DELIVERED,
        EntryCategory.CASH_INDEPENDENT_AMOUNT_RETURNED,
    }
)


@PROPERTY
@given(case=_cases)
def test_collateral_movements_never_change_nav(case: tuple[str, str, str, list[Shock]]) -> None:
    """Pledges, releases, substitutions and deliveries move quantities between locations
    and post no entry; margin and collateral cash transfers post entries between asset and
    liability accounts only. Neither changes NAV."""
    run = _run(*case)
    state = run.opened.state
    for entry in state.ledger.entries:
        if entry.category in _TRANSFERS:
            assert entry.debit.account_class is not AccountClass.EQUITY
            assert entry.credit.account_class is not AccountClass.EQUITY
    navs = [run.opened.state.nav_history()[0], *(d.nav for d in run.record.daily)]
    for record in run.record.daily:
        attributed = math.fsum(record.attribution.values())
        assert attributed == pytest.approx(navs[record.day] - navs[record.day - 1], abs=1e-9)


def _scaled(base: FundConfig, factor: float) -> FundConfig:
    """Every contractual amount and threshold of a configuration times ``factor``."""
    data: dict[str, object] = {"opening_cash": base.opening_cash * factor}
    for i, line in enumerate(base.treasuries):
        data[f"treasuries.{i}.opening_market_value"] = line.opening_market_value * factor
    data["equity.opening_market_value"] = base.equity.opening_market_value * factor
    for i, trade in enumerate(base.trades):
        data[f"trades.{i}.notional"] = trade.notional * factor
    for i, agreement in enumerate(base.agreements):
        vm = agreement.variation_margin
        data[f"agreements.{i}.variation_margin.threshold"] = vm.threshold * factor
        data[f"agreements.{i}.variation_margin.minimum_transfer_amount"] = (
            vm.minimum_transfer_amount * factor
        )
        data[f"agreements.{i}.variation_margin.rounding"] = vm.rounding * factor
        data[f"agreements.{i}.independent_amount.call_threshold"] = (
            agreement.independent_amount.call_threshold * factor
        )
    for i, tranche in enumerate(base.repo.tranches):
        data[f"repo.tranches.{i}.principal"] = tranche.principal * factor
        data[f"repo.tranches.{i}.opening_accrued_interest"] = (
            tranche.opening_accrued_interest * factor
        )
    data["repo.call_threshold"] = base.repo.call_threshold * factor
    data["uncommitted.cap_headroom"] = base.uncommitted.cap_headroom * factor
    data["uncommitted.opening_drawn"] = base.uncommitted.opening_drawn * factor
    data["standby.limit"] = base.standby.limit * factor
    data["standby.limit_sensitivities"] = [x * factor for x in base.standby.limit_sensitivities]
    data["standby.opening_drawn"] = base.standby.opening_drawn * factor
    data["standby.call_threshold"] = base.standby.call_threshold * factor
    data["failure.insolvency_nav_threshold"] = base.failure.insolvency_nav_threshold * factor
    for i, holding in enumerate(base.inventory):
        data[f"inventory.{i}.market_value"] = holding.market_value * factor
    return config_with(base, data)


@settings(max_examples=20, deadline=None, derandomize=True)
@given(
    regime=st.sampled_from(REGIMES),
    policy=st.sampled_from(STANDARD_POLICIES),
    shocks=_shocks(),
    factor=st.sampled_from((0.5, 2.0, 4.0)),
)
def test_scaling(regime: str, policy: str, shocks: list[Shock], factor: float) -> None:
    """Plain setting. Scaling every contractual amount and threshold by a power of two
    scales free cash and NAV on every day, every amount due and every unmet amount, and
    leaves every status, failure day and position, obligation and action outcome unchanged.
    The numerical floors are not scaled: actions and obligations within them are left out
    of the comparison."""
    base = _run("plain", regime, policy, shocks)
    scaled = _run("plain", regime, policy, shocks, _scaled(plain_config(), factor))
    assert scaled.record.status is base.record.status
    assert len(scaled.record.daily) == len(base.record.daily)
    for one, other in zip(base.record.daily, scaled.record.daily, strict=True):
        assert other.free_cash == pytest.approx(factor * one.free_cash, abs=factor * TOLERANCE)
        assert other.nav == pytest.approx(factor * one.nav, abs=factor * TOLERANCE)
    if base.record.failure is not None:
        failure = scaled.record.failure
        assert failure is not None
        assert (failure.day, failure.position, failure.obligation) == (
            base.record.failure.day,
            base.record.failure.position,
            base.record.failure.obligation,
        )
        assert failure.unmet_amount == pytest.approx(
            factor * base.record.failure.unmet_amount, abs=factor * TOLERANCE
        )
    assert _material(scaled, factor) == _material(base, 1.0)
    assert [(o.obligation.identifier, o.status) for o in _due(scaled, factor)] == [
        (o.obligation.identifier, o.status) for o in _due(base, 1.0)
    ]
    for due_base, due_scaled in zip(_due(base, 1.0), _due(scaled, factor), strict=True):
        assert due_scaled.obligation.amount == pytest.approx(
            factor * due_base.obligation.amount, abs=factor * TOLERANCE
        )


def _size(action: ActionRecord) -> float:
    """Largest amount or quantity of an action."""
    sizes = [0.0]
    for value in action.action.values():
        if isinstance(value, int | float) and not isinstance(value, bool):
            sizes.append(abs(float(value)))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and isinstance(item.get("quantity"), int | float):
                    sizes.append(abs(float(item["quantity"])))  # type: ignore[arg-type]
    return max(sizes)


_MATERIAL = 1e-6
"""Actions and obligations at or below this size, USD millions or line units before
scaling, are decided by the numerical floors, which are not scaled."""


def _material(run: Integrated, factor: float) -> list[tuple[int, str, bool]]:
    return [
        (a.day, a.kind, a.accepted) for a in run.record.actions if _size(a) > factor * _MATERIAL
    ]


def _due(run: Integrated, factor: float) -> list[ObligationRecord]:
    return [o for o in run.record.obligations if o.original_amount > factor * _MATERIAL]


@PROPERTY
@given(case=_cases, notional=st.sampled_from((5.0, 8.0)))
def test_dealer_b_trades_leave_dealer_a_unchanged(
    case: tuple[str, str, str, list[Shock]], notional: float
) -> None:
    """Changing dealer B's forward (within the independent amount posted for it) leaves
    every variation-margin call, value, balance and requirement of dealer A unchanged while
    both paths survive."""
    setting, regime, policy, shocks = case
    base = _run(setting, regime, policy, shocks)
    reference = base.opened.state.configuration
    index = next(i for i, t in enumerate(reference.trades) if t.netting_set == DEALER_B)
    changed = _run(
        setting,
        regime,
        policy,
        shocks,
        config_with(reference, {f"trades.{index}.notional": notional}),
    )
    last = min(
        base.record.failure.day - 1 if base.record.failure else 30,
        changed.record.failure.day - 1 if changed.record.failure else 30,
    )

    def calls(run: Integrated) -> list[tuple[int, float]]:
        return [
            (o.obligation.day, o.original_amount)
            for o in run.record.obligations
            if o.obligation.kind is ObligationKind.VARIATION_MARGIN
            and o.obligation.counterparty == DEALER_A
            and o.obligation.day <= last
        ]

    assert calls(base) == calls(changed)
    for d in range(1, last + 1):
        one = base.recorder.observations[d]
        other = changed.recorder.observations[d]
        for key in ("call", "required_balance", "value", "balance"):
            name = f"{key}.{DEALER_A}"
            assert one.terms["variation_margin"].get(name) == other.terms["variation_margin"].get(
                name
            ), (d, name)
        assert (
            one.terms["independent_amount"][f"requirement.{DEALER_A}"]
            == other.terms["independent_amount"][f"requirement.{DEALER_A}"]
        )
