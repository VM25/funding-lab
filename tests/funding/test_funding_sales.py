"""Sales of free securities: validation, reservation, execution at the close and T+1
settlement through the event engine.

Hand cases (plain setting: notes at 1.00 per unit of face, the equity index at 100, no
coupons, no rates; free cash 10.00, free T2 24.00, free equity 0.40 units):

* settlement timing: a margin call of 12.00 due on day 3 against 10.00 of cash. A sale of
  5.00 of T2 decided on day 3 settles on day 4 and cannot meet it: failure at the cash
  deadline of day 3 with ``12.00 - 10.00 = 2.00`` unmet. Decided on day 2 it settles at the
  securities window of day 3: the call is met and ``10.00 + 5.00 - 12.00 = 3.00`` is left;
* reservation: 24.00 of T2 accepted for sale on day 3 moves to pending sale; a pledge of
  T2 proposed after it is rejected by the joint check, and a top-up of 1.00 due at 6d the
  same day finds no free T2: failure with 1.00 unmet. A pooled quantity flagged for unwind
  cannot be released;
* accounting, cost rates 0.10% (Treasuries) and 0.20% (equity): 10.00 of T2 and 0.10 units
  of equity sold on day 2: receivables ``10.00`` and ``0.10 x 100 = 10.00``, cost payable
  ``0.001 x 10 + 0.002 x 10 = 0.03``, NAV ``100 - 0.03``; on day 3 cash ``10 + 20 - 0.03``;
* equity daily limit: half of the opening 0.40 units from the onset day (day 5) of the
  tightened regime, 0.20 units summed over the day's sales; none on day 4.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import pytest
from funding_testing import (
    DEALER_A,
    HORIZON,
    ONSET,
    TOLERANCE,
    InjectingComponent,
    RecordingPolicy,
    conditions,
    config_with,
    open_plain_funding,
    plain_config,
    run,
)
from hypothesis import given, settings
from hypothesis import strategies as st
from simulation_testing import Pledge, repo_top_up, variation_margin

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import SALES, sell
from marginbound.funding.regimes import FundingConditions
from marginbound.funding.sales import SalesComponent
from marginbound.funding.saleterms import SALE_SETTLEMENT, SaleSettlement, sale_settlements
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import (
    FREE,
    PENDING_SALE,
    REPO_POOL,
    SOLD_AWAITING_DELIVERY,
    SaleStage,
)
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.positions import EventPosition
from marginbound.simulation import (
    Action,
    Component,
    Observation,
    PathRecord,
    PathStatus,
    StepContext,
)

OPENING_CASH = 10.0
OPENING_NAV = 100.0


def _rule(by_day: Mapping[int, Sequence[Action]]) -> RecordingPolicy:
    def decide(observation: Observation) -> Sequence[Action]:
        return tuple(by_day.get(observation.day, ()))

    return RecordingPolicy(decide)


def _run(
    by_day: Mapping[int, Sequence[Action]],
    *,
    config: FundConfig | None = None,
    funding: FundingConditions | None = None,
    extra: Sequence[Component] = (),
) -> tuple[OpenedInstitution, PathRecord, RecordingPolicy, SalesComponent]:
    opened = open_plain_funding(config)
    base = opened.state.configuration
    terms = conditions("normal", base) if funding is None else funding
    component = SalesComponent(terms)
    policy = _rule(by_day)
    record = run(opened, [*extra, component], policy, terms)
    return opened, record, policy, component


def _balance(opened: OpenedInstitution, account: Account) -> float:
    return opened.state.ledger.balance(account)


def _accepted(record: PathRecord, day: int) -> list[bool]:
    return [action.accepted for action in record.actions if action.day == day]


# Settlement timing ----------------------------------------------------------------------

CALL = 12.0
SOLD = 5.0


@pytest.mark.parametrize("decision_day", [2, 3])
def test_settlement_timing(decision_day: int) -> None:
    call = variation_margin("vm.d3", 3, DEALER_A, CALL)
    _, record, _, _ = _run(
        {decision_day: [sell("T2", SOLD)]}, extra=[InjectingComponent([(3, call)])]
    )
    if decision_day == 3:
        assert record.status is PathStatus.LIQUIDITY_FAILURE
        failure = record.failure
        assert failure is not None
        assert (failure.day, failure.position, failure.obligation) == (
            3,
            EventPosition.CASH_DEADLINE,
            "vm.d3",
        )
        assert failure.unmet_amount == pytest.approx(CALL - OPENING_CASH, abs=TOLERANCE)
        assert failure.free_cash == pytest.approx(OPENING_CASH, abs=TOLERANCE)
    else:
        assert record.status is PathStatus.VALID
        day3 = record.daily[2]
        assert day3.free_cash == pytest.approx(OPENING_CASH + SOLD - CALL, abs=TOLERANCE)
        assert "vm.d3" in day3.obligations_paid
    assert record.reconciliation_violations == 0


def test_sale_executed_before_a_failure_stays_a_receivable() -> None:
    call = variation_margin("vm.d3", 3, DEALER_A, CALL)
    opened, record, _, _ = _run({3: [sell("T2", SOLD)]}, extra=[InjectingComponent([(3, call)])])
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    state = opened.state
    assert _balance(opened, Account(AccountType.SALE_RECEIVABLE, "T2")) == pytest.approx(SOLD)
    assert state.inventory.at("T2", SOLD_AWAITING_DELIVERY) == pytest.approx(SOLD)
    assert state.free_cash() == pytest.approx(OPENING_CASH)
    assert record.daily[-1].day == HORIZON


# Reservation ----------------------------------------------------------------------------


def test_reserved_quantity_cannot_be_pledged_the_same_day() -> None:
    free_t2 = 24.0
    opened, record, policy, _ = _run(
        {3: [sell("T2", free_t2), Pledge("T2", 1.0)]}, extra=[InjectingComponent()]
    )
    assert record.status is PathStatus.VALID
    assert _accepted(record, 3) == [True, False]
    rejected = [a for a in record.actions if a.day == 3][1]
    assert "jointly need more of T2 at free" in rejected.reason
    assert opened.state.inventory.at("T2", REPO_POOL) == 0.0
    assert opened.state.inventory.delivered("T2") == pytest.approx(free_t2)
    observation = policy.observations[3]
    assert observation.quantity("T2", FREE) == 0.0


def test_reserved_quantity_cannot_be_delivered_the_same_day() -> None:
    top_up = repo_top_up("repo.top_up.d3", 3, 1.0)
    _, record, _, _ = _run({3: [sell("T2", 24.0)]}, extra=[InjectingComponent([(3, top_up)])])
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.position) == (3, EventPosition.SECURITIES_TOP_UPS)
    assert failure.unmet_amount == pytest.approx(1.0, abs=TOLERANCE)


class _ReleaseFlagged(Component):
    """Tries to release a pooled quantity at the securities deadline of a day."""

    def __init__(self, day: int, line: str, quantity: float) -> None:
        super().__init__("release_attempt")
        self.day, self.line, self.quantity = day, line, quantity

    def securities_deadline(self, context: StepContext) -> None:
        if context.day == self.day:
            context.state.inventory.move(
                context.day, context.position, self.line, self.quantity, REPO_POOL, FREE, "test"
            )


def test_quantity_flagged_for_unwind_cannot_be_released() -> None:
    # 10.00 of the 25.00 of T5 in the pool is flagged; releasing 16.00 would take flagged units.
    _, record, _, _ = _run(
        {3: [sell("T5", 10.0, REPO_POOL)]}, extra=[_ReleaseFlagged(3, "T5", 16.0)]
    )
    assert _accepted(record, 3) == [True]
    assert record.status is PathStatus.COMPUTATIONAL_ERROR
    assert record.error is not None and record.error.error_type == "SoldQuantityError"


def test_unflagged_pool_quantity_can_still_be_released() -> None:
    opened, record, _, _ = _run(
        {3: [sell("T5", 10.0, REPO_POOL)]}, extra=[_ReleaseFlagged(3, "T5", 1.0)]
    )
    assert record.status is PathStatus.VALID
    assert opened.state.inventory.at("T5", REPO_POOL) == pytest.approx(25.0 - 10.0 - 1.0)


# Accounting -----------------------------------------------------------------------------

TREASURY_RATE = 0.001
EQUITY_RATE = 0.002


def _costly_config() -> FundConfig:
    return config_with(
        plain_config(),
        {
            "sales.costs.normal.treasury_rate": TREASURY_RATE,
            "sales.costs.normal.equity_rate": EQUITY_RATE,
        },
    )


def test_execution_and_settlement_entries() -> None:
    config = _costly_config()
    t2, units, index = 10.0, 0.1, 100.0
    opened, record, policy, component = _run(
        {2: [sell("T2", t2), sell("EQ", units)]}, config=config
    )
    assert record.status is PathStatus.VALID
    assert record.reconciliation_violations == 0
    cost = TREASURY_RATE * t2 + EQUITY_RATE * units * index
    day2, day3 = record.daily[1], record.daily[2]
    assert day2.nav == pytest.approx(OPENING_NAV - cost, abs=TOLERANCE)
    assert day2.free_cash == pytest.approx(OPENING_CASH, abs=TOLERANCE)
    assert day2.attribution["transaction_cost"] == pytest.approx(-cost, abs=TOLERANCE)
    assert day3.free_cash == pytest.approx(OPENING_CASH + t2 + units * index - cost, abs=TOLERANCE)
    assert day3.nav == pytest.approx(OPENING_NAV - cost, abs=TOLERANCE)

    # Day 2's notices, as the policy observed them on day 3.
    observed = policy.observations[2]
    settling = sale_settlements(observed.notices, 3)
    assert [(s.line, s.source, s.quantity) for s in settling] == [
        ("T2", FREE, t2),
        ("EQ", FREE, units),
    ]
    assert [s.gross for s in settling] == pytest.approx([t2, units * index])
    assert [s.cost for s in settling] == pytest.approx([TREASURY_RATE * t2, EQUITY_RATE * 10.0])
    terms = observed.terms[SALES]
    assert terms["receivables_outstanding"] == pytest.approx(t2 + units * index)
    assert terms["sale_proceeds_settling_today"] == pytest.approx(t2 + units * index - cost)
    assert terms["settlement_day"] == 4

    state = opened.state
    for line, quantity in (("T2", t2), ("EQ", units)):
        assert _balance(opened, Account(AccountType.SALE_RECEIVABLE, line)) == pytest.approx(0.0)
        assert _balance(opened, Account(AccountType.SALE_COST_PAYABLE, line)) == pytest.approx(0.0)
        assert state.inventory.at(line, SOLD_AWAITING_DELIVERY) == 0.0
        assert state.inventory.delivered(line) == pytest.approx(quantity)
        assert state.inventory.total(line) == pytest.approx(
            state.portfolio.opening_quantity(line) - quantity
        )
    categories = [e.category for e in state.ledger.entries if e.day == 3 and e.contract == SALES]
    assert categories.count(EntryCategory.SALE_SETTLEMENT) == 2
    assert categories.count(EntryCategory.SALE_COST_PAID) == 2
    assert component.export()["coupon_receivables"] == []


def test_pending_quantity_is_valued_until_execution() -> None:
    opened, record, policy, _ = _run({2: [sell("T2", 10.0)]})
    assert record.status is PathStatus.VALID
    # On day 3 the policy sees the quantity sold awaiting delivery at zero value.
    observation = policy.observations[2]
    assert observation.quantity("T2", SOLD_AWAITING_DELIVERY) == pytest.approx(10.0)
    assert observation.balance(Account(AccountType.SECURITIES, "T2")) == pytest.approx(20.0)
    assert observation.balance(Account(AccountType.SALE_RECEIVABLE, "T2")) == pytest.approx(10.0)
    assert opened.state.inventory.at("T2", PENDING_SALE) == 0.0


# Equity limit and cost in force ---------------------------------------------------------


def _staged_config() -> FundConfig:
    return config_with(
        plain_config(),
        {"sales.costs.normal.equity_rate": 0.00075, "sales.costs.stressed.equity_rate": 0.004},
    )


def test_equity_daily_limit_from_the_onset_day() -> None:
    config = _staged_config()
    funding = conditions("tightened", config)
    limit = 0.5 * 0.4
    # Before onset there is no limit.
    _, before, observed_before, _ = _run(
        {ONSET - 1: [sell("EQ", 0.3)]}, config=config, funding=funding
    )
    assert _accepted(before, ONSET - 1) == [True]
    assert observed_before.observations[ONSET - 2].terms[SALES]["equity_daily_limit"] is None
    # From onset the limit binds on the day's sales together, and renews the next day.
    days = {
        ONSET: [sell("EQ", 0.15), sell("EQ", 0.1), sell("EQ", limit - 0.15)],
        ONSET + 1: [sell("EQ", 0.2)],
    }
    opened, record, policy, _ = _run(days, config=config, funding=funding)
    assert record.status is PathStatus.VALID
    assert _accepted(record, ONSET) == [True, False, True]
    assert "daily sale limit" in [a for a in record.actions if a.day == ONSET][1].reason
    assert _accepted(record, ONSET + 1) == [True]
    terms = policy.observations[ONSET - 1].terms[SALES]
    assert terms["equity_daily_limit"] == pytest.approx(limit)
    assert terms["equity_capacity"] == pytest.approx(limit)
    assert opened.state.inventory.total("EQ") == pytest.approx(0.4 - 2 * limit)


def test_cost_level_of_the_execution_day() -> None:
    config = _staged_config()
    funding = conditions("tightened", config)
    units = 0.1
    _, record, _, _ = _run(
        {ONSET - 1: [sell("EQ", units)], ONSET: [sell("EQ", units)]},
        config=config,
        funding=funding,
    )
    before, onset = record.daily[ONSET - 2], record.daily[ONSET - 1]
    assert before.attribution["transaction_cost"] == pytest.approx(-0.00075 * units * 100)
    assert onset.attribution["transaction_cost"] == pytest.approx(-0.004 * units * 100)


def test_sell_rejections() -> None:
    days = {3: [sell("T9", 1.0), sell("T10", 1.0), sell("T2", 24.5), sell("EQ", 0.5)]}
    opened, record, _, _ = _run(days)
    assert record.status is PathStatus.VALID
    reasons = [a.reason for a in record.actions]
    assert "not a security line" in reasons[0]
    assert "0.000000 is free" in reasons[1]
    assert "24.000000 is free" in reasons[2]
    assert "0.400000 is free" in reasons[3]
    assert opened.state.inventory.free("T2") == 24.0


def test_sale_on_the_last_day_is_outstanding_at_the_horizon() -> None:
    opened, record, _, _ = _run({HORIZON: [sell("T2", 4.0)]})
    assert record.status is PathStatus.VALID
    assert record.reconciliation_violations == 0
    assert _balance(opened, Account(AccountType.SALE_RECEIVABLE, "T2")) == pytest.approx(4.0)
    assert opened.state.inventory.at("T2", SOLD_AWAITING_DELIVERY) == pytest.approx(4.0)
    assert record.daily[-1].nav == pytest.approx(OPENING_NAV)


def test_notice_content_round_trips() -> None:
    _, record, policy, _ = _run({2: [sell("T2", 3.0)]})
    assert record.status is PathStatus.VALID
    notices = [n for n in policy.observations[2].notices if n.subject == SALE_SETTLEMENT]
    assert [(n.day, n.position, n.source) for n in notices] == [(2, EventPosition.CLOSE, SALES)]
    assert SaleSettlement.from_notice_value(notices[0].value) == SaleSettlement(
        "T2", FREE, 3.0, 3.0, 0.0, 2, 3
    )
    assert notices[0].value == ("T2", "free", 3.0, 3.0, 0.0, 2, 3)


# Properties -----------------------------------------------------------------------------

LINES = ("T2", "T5", "T10", "EQ")


@st.composite
def _orders(draw: st.DrawFn) -> dict[int, list[tuple[str, str, float]]]:
    count = draw(st.integers(min_value=1, max_value=6))
    orders: dict[int, list[tuple[str, str, float]]] = {}
    for _ in range(count):
        day = draw(st.integers(min_value=1, max_value=HORIZON))
        kind = draw(st.sampled_from(("sell", "unwind")))
        line = draw(st.sampled_from(LINES))
        fraction = draw(st.floats(min_value=0.05, max_value=1.2))
        orders.setdefault(day, []).append((kind, line, fraction))
    return orders


def _ordering(orders: dict[int, list[tuple[str, str, float]]]) -> RecordingPolicy:
    def decide(observation: Observation) -> Sequence[Action]:
        actions: list[Action] = []
        for kind, line, fraction in orders.get(observation.day, ()):
            source = FREE if kind == "sell" else REPO_POOL
            held = observation.quantity(line, source)
            if source == REPO_POOL:
                held -= math.fsum(
                    q
                    for (name, location, _), q in observation.sold_flags.items()
                    if name == line and location == REPO_POOL
                )
            quantity = fraction * max(held, 1.0)
            actions.append(sell(line, quantity, source))
        return actions

    return RecordingPolicy(decide)


def _run_orders(
    orders: dict[int, list[tuple[str, str, float]]],
) -> tuple[OpenedInstitution, PathRecord, SalesComponent, RecordingPolicy]:
    opened = open_plain_funding()
    funding = conditions("tightened", opened.state.configuration)
    component = SalesComponent(funding)
    policy = _ordering(orders)
    return opened, run(opened, [component], policy, funding), component, policy


@settings(max_examples=40, deadline=None)
@given(_orders())
def test_reservation_and_conservation_properties(
    orders: dict[int, list[tuple[str, str, float]]],
) -> None:
    opened, record, component, policy = _run_orders(orders)
    assert record.status is PathStatus.VALID
    assert record.reconciliation_violations == 0
    state = opened.state
    # Accepted sales never claim more than was free, nor unwinds more than was pooled.
    for observation in policy.observations:
        accepted = [a for a in record.actions if a.day == observation.day and a.accepted]
        for line in LINES:
            free = observation.quantity(line, FREE)
            sold = math.fsum(
                float(a.action["quantity"])  # type: ignore[arg-type]
                for a in accepted
                if a.kind == "sell" and a.action["line"] == line
            )
            assert sold <= free + 1e-12
            pooled = observation.quantity(line, REPO_POOL)
            unwound = math.fsum(
                float(a.action["quantity"])  # type: ignore[arg-type]
                for a in accepted
                if a.kind == "unwind" and a.action["line"] == line
            )
            assert unwound <= pooled + 1e-12
            if unwound > 0.0:
                assert line != "EQ"
    # Inventory is conserved: each line's total falls only by the quantities delivered.
    for line in LINES:
        opening = state.portfolio.opening_quantity(line)
        assert state.inventory.total(line) == pytest.approx(
            opening - state.inventory.delivered(line), abs=1e-9
        )
        assert state.inventory.at(line, PENDING_SALE) == 0.0
        assert state.inventory.flagged(line, REPO_POOL, SaleStage.ACCEPTED) == 0.0
    # Plain setting, no cost: NAV never moves; cash rises by the proceeds paid out.
    assert all(abs(day.nav - OPENING_NAV) <= TOLERANCE for day in record.daily)
    cash_in = math.fsum(
        e.amount
        for e in state.ledger.entries
        if e.category in (EntryCategory.SALE_SETTLEMENT, EntryCategory.UNWIND_REMAINDER)
    )
    assert state.free_cash() == pytest.approx(OPENING_CASH + cash_in, abs=TOLERANCE)
    assert _balance(opened, FREE_CASH) == state.free_cash()
    # Unwind proceeds not paid out reduced the overnight tranche.
    prepaid = math.fsum(
        e.amount
        for e in state.ledger.entries
        if e.category is EntryCategory.NON_CASH_SETTLEMENT
        and e.debit == Account(AccountType.REPO_PRINCIPAL, "overnight")
    )
    assert _balance(opened, Account(AccountType.REPO_PRINCIPAL, "overnight")) == pytest.approx(
        16.0 - prepaid, abs=TOLERANCE
    )
    assert component.export()["coupon_receivables"] == []


def test_runs_are_deterministic() -> None:
    orders = {2: [("sell", "T2", 0.5), ("unwind", "T5", 0.2)], 6: [("sell", "EQ", 0.9)]}
    first = _run_orders(orders)
    second = _run_orders(orders)
    assert first[1].daily == second[1].daily
    assert first[1].actions == second[1].actions
    assert first[1].obligations == second[1].obligations
    assert first[2].export() == second[2].export()
    assert first[0].state.ledger.entries == second[0].state.ledger.entries
