"""Collateral mathematics, amounts secured, the coverage-deficit election and the shared
accrual entries.

Hand cases, asserted to 1e-9:

* opening, reference setting: repo pool ``45 x 0.95 = 42.75 >= 40``, releasable excess
  ``45 - 40 / 0.95``; independent amount ``3.75 x 0.98 = 3.675 >= 3.60`` and
  ``2.25 x 0.98 = 2.205 >= 2.10``; the superseded 3.10 / 1.90 pledge short by
  ``3.60 - 3.10 x 0.98 = 0.562`` and ``2.10 - 1.90 x 0.98 = 0.238``;
* haircut change, plain setting: at 7% the reference pool covers, ``45 x 0.93 >= 40``; a
  pool of 42 is short by ``40 - 42 x 0.93 = 0.94``, met exactly by ``0.94 / 0.93`` of T2;
* cash margin: cash counts at 100%, is releasable only as excess and in full when nothing
  is secured;
* standby pool: equity counts at most half the drawn amount after its 25% haircut;
* repo interest across the four-calendar-day gap before day 12, ACT/360.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
from funding_testing import (
    LENDER,
    TOLERANCE,
    InjectingComponent,
    RecordingPolicy,
    conditions,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
    run,
)
from hypothesis import given
from hypothesis import strategies as st
from simulation_testing import repo_deficit_cash, repo_top_up

from marginbound.config.schedule import independent_amount_requirements
from marginbound.funding.actions import PledgeRepo, pledge
from marginbound.funding.collateral import (
    CALL_TOLERANCE,
    CollateralError,
    CollateralLine,
    cash_collateral,
    close_unit_value,
    collateral_value,
    coverage,
    deliverable_value,
    elect_securities,
    free_lines,
    held_lines,
    independent_amount_haircuts,
    interest,
    repo_accrued_interest,
    repo_haircuts,
    repo_principal,
    repo_secured_amount,
    standby_equity_cap,
    standby_haircuts,
    standby_secured_amount,
    top_up_quantities,
    uncommitted_capacity,
    unwind_prepayment,
    with_changes,
)
from marginbound.institution.accounts import Account, AccountType, AttributionCategory
from marginbound.institution.inventory import FREE, REPO_POOL, STANDBY_POOL, SaleStage, custodian
from marginbound.institution.ledger import EntryCategory, EntryError, Ledger
from marginbound.institution.positions import EventPosition
from marginbound.institution.postings import (
    accrue_collateral_interest,
    accrue_funding_cost,
    net_collateral_interest,
    opening_balance,
)
from marginbound.institution.state import LineMark
from marginbound.simulation import (
    Action,
    Component,
    ObligationKind,
    ObligationStatus,
    PathStatus,
    ResourceClaim,
    StepContext,
    Validation,
)

DEALERS = ("dealer_a", "dealer_b")


def _line(line: str, market_value: float, haircut: float, equity: bool = False) -> CollateralLine:
    return CollateralLine(line, market_value, 1.0, haircut, equity)


# Opening, reference setting -------------------------------------------------------------


def test_opening_repo_pool_coverage_and_releasable_excess() -> None:
    opened = open_reference_funding()
    state, config = opened.state, opened.state.configuration
    haircuts = repo_haircuts(config, config.repo.haircut)
    lines = held_lines(
        state.inventory.holdings(), state.inventory.flags(), state.line_marks(), REPO_POOL, haircuts
    )
    balances = state.ledger.balances()
    test = coverage(
        lines, repo_secured_amount(balances, config), cash=cash_collateral(balances, REPO_POOL)
    )
    assert [line.line for line in lines] == ["T5", "T10"]
    assert math.fsum(line.market_value for line in lines) == pytest.approx(45.0, abs=TOLERANCE)
    assert test.requirement == pytest.approx(40.0, abs=TOLERANCE)
    assert test.collateral == pytest.approx(45.0 * 0.95, abs=TOLERANCE)
    assert test.deficit == 0.0
    assert not test.called(config.repo.call_threshold)
    released = math.fsum(test.releasable_quantity(line) * line.unit_value for line in lines[:1])
    assert released == pytest.approx(45.0 - 40.0 / 0.95, abs=TOLERANCE)


def test_opening_independent_amount_coverage() -> None:
    opened = open_reference_funding()
    state, config = opened.state, opened.state.configuration
    requirements = {r.dealer_id: r.requirement for r in independent_amount_requirements(config)}
    expected = {"dealer_a": (3.75 * 0.98, 3.60), "dealer_b": (2.25 * 0.98, 2.10)}
    for dealer in DEALERS:
        haircuts = independent_amount_haircuts(config, dealer)
        assert haircuts == pytest.approx({"T2": 0.02, "T5": 0.04, "T10": 0.04})
        lines = held_lines(
            state.inventory.holdings(),
            state.inventory.flags(),
            state.line_marks(),
            custodian(dealer),
            haircuts,
        )
        test = coverage(lines, requirements[dealer])
        value, requirement = expected[dealer]
        assert test.collateral == pytest.approx(value, abs=TOLERANCE)
        assert test.requirement == pytest.approx(requirement, abs=TOLERANCE)
        assert test.deficit == 0.0


@pytest.mark.parametrize(
    ("posted", "requirement", "deficit"), [(3.10, 3.60, 0.562), (1.90, 2.10, 0.238)]
)
def test_superseded_pledge_deficits(posted: float, requirement: float, deficit: float) -> None:
    test = coverage([_line("T2", posted, 0.02)], requirement)
    assert test.deficit == pytest.approx(deficit, abs=TOLERANCE)
    assert test.called(0.10)


# Haircut change, plain setting ----------------------------------------------------------


def test_haircut_change_applies_from_the_day_after_its_notice() -> None:
    tightened = conditions("tightened")
    assert tightened.haircut_change is not None
    assert tightened.haircut_change.notice_day == 5
    assert tightened.repo_haircut_on(5) == 0.05
    assert tightened.repo_haircut_on(6) == 0.07
    opened = open_plain_funding()
    state, config = opened.state, plain_config()
    lines = held_lines(
        state.inventory.holdings(),
        state.inventory.flags(),
        state.line_marks(),
        REPO_POOL,
        repo_haircuts(config, tightened.repo_haircut_on(6)),
    )
    test = coverage(lines, repo_secured_amount(state.ledger.balances(), config))
    assert test.collateral == pytest.approx(45.0 * 0.93, abs=TOLERANCE)
    assert test.deficit == 0.0


def test_constructed_pool_short_at_seven_percent_has_the_exact_top_up() -> None:
    pool = [_line("T5", 25.0, 0.07), _line("T10", 17.0, 0.07)]
    test = coverage(pool, 40.0)
    assert test.deficit == pytest.approx(40.0 - 42.0 * 0.93, abs=TOLERANCE)
    assert test.deficit == pytest.approx(0.94, abs=TOLERANCE)
    assert test.called(0.10)
    free = [_line("T2", 24.0, 0.07), _line("T5", 15.0, 0.07)]
    quantities = top_up_quantities(test.deficit, free)
    assert [q.line for q in quantities] == ["T2"]
    assert quantities[0].quantity == pytest.approx(0.94 / 0.93, abs=TOLERANCE)
    after = coverage(
        with_changes(pool, {"T2": quantities[0].quantity}, _marks(), _haircuts(0.07)), 40.0
    )
    assert after.surplus == pytest.approx(0.0, abs=TOLERANCE)


def _marks() -> dict[str, LineMark]:
    return {line: LineMark(line, 1.0, 0.0) for line in ("T2", "T5", "T10", "EQ")}


def _haircuts(haircut: float) -> dict[str, float]:
    return {line: haircut for line in ("T2", "T5", "T10")}


# Cash margin ----------------------------------------------------------------------------


def test_cash_margin_counts_at_par_and_is_released_only_as_excess() -> None:
    pool = [_line("T5", 25.0, 0.07), _line("T10", 17.0, 0.07)]
    short = coverage(pool, 40.0)
    held = short.deficit
    met = coverage(pool, 40.0, cash=held)
    assert met.surplus == pytest.approx(0.0, abs=TOLERANCE)
    assert met.releasable_cash(held) == pytest.approx(0.0, abs=TOLERANCE)
    risen = coverage([line.with_quantity(line.quantity * 1.01) for line in pool], 40.0, cash=held)
    assert risen.releasable_cash(held) == pytest.approx(42.0 * 0.01 * 0.93, abs=TOLERANCE)
    repaid = coverage(pool, 0.0, cash=held)
    assert repaid.releasable_cash(held) == pytest.approx(held, abs=TOLERANCE)


# Standby pool ---------------------------------------------------------------------------


def test_standby_equity_counts_at_most_half_the_drawn_amount() -> None:
    config = plain_config()
    haircuts = standby_haircuts(config)
    assert haircuts == {"T2": 0.07, "T5": 0.07, "T10": 0.07, "EQ": 0.25}
    drawn = 3.0
    cap = standby_equity_cap(drawn, config.standby.equity_max_share_of_drawn)
    pool = [_line("T2", 2.0, 0.07), _line("EQ", 4.0, 0.25, equity=True)]
    test = coverage(pool, drawn, equity_cap=cap)
    assert cap == pytest.approx(1.5, abs=TOLERANCE)
    assert test.equity_value == pytest.approx(3.0, abs=TOLERANCE)
    assert test.collateral == pytest.approx(1.86 + 1.5, abs=TOLERANCE)
    assert test.excess == pytest.approx(0.36, abs=TOLERANCE)
    assert test.releasable_quantity(pool[1]) == pytest.approx((0.36 + 1.5) / 0.75, abs=TOLERANCE)
    assert test.releasable_quantity(pool[0]) == pytest.approx(0.36 / 0.93, abs=TOLERANCE)
    candidates = [_line("EQ", 10.0, 0.25, equity=True), _line("T5", 10.0, 0.07)]
    taken = top_up_quantities(2.0, candidates, equity_headroom=0.5)
    assert [q.line for q in taken] == ["EQ", "T5"]
    assert [q.quantity for q in taken] == pytest.approx([0.5 / 0.75, 1.5 / 0.93], abs=TOLERANCE)
    assert deliverable_value(candidates, equity_headroom=0.5) == pytest.approx(0.5 + 9.3)


def test_standby_secured_amount_reads_the_drawn_amount_and_its_interest() -> None:
    ledger = Ledger()
    ledger.post_all(opening_balance(Account(AccountType.FREE_CASH), 10.0))
    ledger.post_all(opening_balance(Account(AccountType.STANDBY_DRAWN), 2.0))
    ledger.post_all(accrue_funding_cost(1, EventPosition.OPEN, "standby", 0.001))
    assert standby_secured_amount(ledger.balances()) == pytest.approx(2.001, abs=TOLERANCE)


# Amounts secured and capacity -----------------------------------------------------------


def test_repo_amount_secured_and_uncommitted_capacity() -> None:
    opened = open_reference_funding()
    config = reference_config()
    balances = opened.state.ledger.balances()
    assert repo_principal(balances, config) == pytest.approx(40.0, abs=TOLERANCE)
    assert repo_accrued_interest(balances, config) == 0.0
    assert uncommitted_capacity(1.0, balances, config) == pytest.approx(20.0, abs=TOLERANCE)
    assert uncommitted_capacity(0.5, balances, config) == pytest.approx(10.0, abs=TOLERANCE)
    assert uncommitted_capacity(0.0, balances, config) == 0.0
    with pytest.raises(CollateralError):
        uncommitted_capacity(1.5, balances, config)


def test_unwind_prepayment_takes_what_the_amounts_due_leave() -> None:
    assert unwind_prepayment(15.0, 12.0, 16.0) == pytest.approx(3.0)
    assert unwind_prepayment(10.0, 12.0, 16.0) == 0.0
    assert unwind_prepayment(40.0, 12.0, 16.0) == pytest.approx(16.0)


def test_repo_interest_across_the_four_day_gap_before_day_twelve() -> None:
    opened = open_reference_funding()
    grid = opened.state.grid
    start, end = grid.date_of(11), grid.date_of(12)
    assert (end - start).days == 4
    rate = opened.state.market_state.overnight_rate + 0.001
    assert interest(16.0, rate, start, end) == pytest.approx(16.0 * rate * 4 / 360, abs=TOLERANCE)
    with pytest.raises(CollateralError):
        interest(16.0, rate, end, start)


# Marks ----------------------------------------------------------------------------------


def test_close_unit_value_adds_back_a_coupon_paid_since_the_close() -> None:
    mark = LineMark("T5", 1.02, 0.02)
    assert close_unit_value(mark) == 1.02
    assert close_unit_value(mark.after_coupon(0.0125)) == pytest.approx(1.02, abs=1e-15)


def test_executed_unwinds_carry_no_value_in_the_pool() -> None:
    holdings = {("T5", REPO_POOL): 25.0, ("T10", REPO_POOL): 20.0}
    flags = {("T5", REPO_POOL, SaleStage.EXECUTED): 5.0}
    lines = held_lines(holdings, flags, _marks(), REPO_POOL, _haircuts(0.05))
    assert [(line.line, line.quantity) for line in lines] == [("T5", 20.0), ("T10", 20.0)]
    free = free_lines({("T2", FREE): 3.0}, _marks(), _haircuts(0.05), claimed={"T2": 1.0})
    assert [(line.line, line.quantity) for line in free] == [("T2", 2.0)]


# Errors and boundaries ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("quantity", "unit", "haircut"),
    [
        (-1.0, 1.0, 0.05),
        (1.0, -1.0, 0.05),
        (1.0, 1.0, 1.0),
        (math.nan, 1.0, 0.05),
        (1.0, 1.0, -0.1),
    ],
)
def test_invalid_collateral_inputs_are_refused(
    quantity: float, unit: float, haircut: float
) -> None:
    with pytest.raises(CollateralError):
        collateral_value(quantity, unit, haircut)
    with pytest.raises(CollateralError):
        CollateralLine("T2", quantity, unit, haircut)


def test_zero_collateral_and_zero_requirement() -> None:
    empty = coverage([], 0.0)
    assert (empty.deficit, empty.excess, empty.called(0.1)) == (0.0, 0.0, False)
    assert coverage([], 0.099999).called(0.1) is False
    assert coverage([], 0.1 - CALL_TOLERANCE / 2).called(0.1) is True
    assert top_up_quantities(0.0, [_line("T2", 1.0, 0.05)]) == ()
    short = top_up_quantities(5.0, [_line("T2", 1.0, 0.05)])
    assert [(q.line, q.quantity) for q in short] == [("T2", 1.0)]


# Properties -----------------------------------------------------------------------------

amounts = st.floats(min_value=0.0, max_value=1e3, allow_nan=False)
haircut_values = st.floats(min_value=0.0, max_value=0.9, allow_nan=False)


@given(
    st.lists(st.tuples(amounts, haircut_values), min_size=1, max_size=4),
    amounts,
    amounts,
)
def test_release_of_the_releasable_quantity_leaves_the_location_covered(
    items: list[tuple[float, float]], requirement: float, cash: float
) -> None:
    lines = [CollateralLine(f"L{i}", q, 1.0, h) for i, (q, h) in enumerate(items)]
    test = coverage(lines, requirement, cash=cash)
    first = lines[0]
    released = test.releasable_quantity(first)
    after = coverage(
        [first.with_quantity(first.quantity - released), *lines[1:]], requirement, cash=cash
    )
    cash_release = test.releasable_cash(cash)
    cash_after = coverage(lines, requirement, cash=cash - cash_release)
    if test.surplus >= 0.0:
        assert after.surplus >= -1e-9 * max(1.0, requirement)
        assert cash_after.surplus >= -1e-9 * max(1.0, requirement)
    else:
        assert released == 0.0 and cash_release == 0.0


@given(st.lists(st.tuples(amounts, haircut_values), min_size=1, max_size=4), amounts)
def test_top_up_delivers_the_value_or_everything_available(
    items: list[tuple[float, float]], value: float
) -> None:
    lines = [CollateralLine(f"L{i}", q, 1.0, h) for i, (q, h) in enumerate(items)]
    taken = top_up_quantities(value, lines)
    by_line = {line.line: line for line in lines}
    delivered = math.fsum(by_line[q.line].unit_collateral_value * q.quantity for q in taken)
    assert delivered == pytest.approx(min(value, deliverable_value(lines)), rel=1e-12, abs=1e-12)
    assert all(q.quantity <= by_line[q.line].quantity for q in taken)


@given(
    st.lists(st.tuples(amounts, haircut_values), min_size=1, max_size=4),
    amounts,
    st.floats(min_value=0.01, max_value=100.0),
)
def test_scaling_every_amount_scales_coverage_and_keeps_the_call(
    items: list[tuple[float, float]], requirement: float, scale: float
) -> None:
    lines = [CollateralLine(f"L{i}", q, 1.0, h) for i, (q, h) in enumerate(items)]
    base = coverage(lines, requirement)
    scaled = coverage(
        [line.with_quantity(line.quantity * scale) for line in lines], requirement * scale
    )
    assert scaled.surplus == pytest.approx(base.surplus * scale, rel=1e-9, abs=1e-9)
    if abs(base.deficit - 0.1) > 1e-6:
        assert scaled.called(0.1 * scale) == base.called(0.1)


# Accrual entries ------------------------------------------------------------------------


def test_shared_accrual_and_netting_entries() -> None:
    ledger = Ledger()
    ledger.post_all(opening_balance(Account(AccountType.FREE_CASH), 10.0))
    ledger.post_all(opening_balance(Account(AccountType.REPO_PRINCIPAL, "overnight"), 10.0))
    day, position = 1, EventPosition.OPEN
    ledger.post_all(accrue_funding_cost(day, position, "overnight", 0.004))
    ledger.post_all(accrue_collateral_interest(day, position, "repo_cash_margin", 0.001))
    ledger.post_all(accrue_collateral_interest(day, position, "variation_margin.dealer_a", -0.002))
    assert (
        ledger.balance(Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "overnight")) == 0.004
    )
    assert (
        ledger.balance(Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, "repo_cash_margin"))
        == 0.001
    )
    assert (
        ledger.balance(
            Account(AccountType.COLLATERAL_INTEREST_PAYABLE, "variation_margin.dealer_a")
        )
        == 0.002
    )
    attribution = ledger.attribution(day)
    assert attribution[AttributionCategory.FUNDING_COST] == pytest.approx(-0.004)
    assert attribution[AttributionCategory.COLLATERAL_INTEREST] == pytest.approx(-0.001)
    nav = ledger.nav()
    netting = net_collateral_interest(
        day, EventPosition.NOTIFICATIONS, "repo_cash_margin", "overnight", 0.001
    )
    assert [entry.category for entry in netting] == [EntryCategory.NON_CASH_SETTLEMENT]
    ledger.post_all(netting)
    assert ledger.nav() == pytest.approx(nav, abs=1e-15)
    assert ledger.balance(
        Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "overnight")
    ) == pytest.approx(0.003)
    assert accrue_funding_cost(day, position, "overnight", 0.0) == ()
    assert accrue_collateral_interest(day, position, "x", 0.0) == ()
    with pytest.raises(EntryError):
        accrue_funding_cost(day, position, "overnight", -1.0)
    with pytest.raises(EntryError):
        net_collateral_interest(day, position, "a", "b", -1.0)


# Coverage-deficit election through the engine -------------------------------------------


class _Election(Component):
    """Executes ``pledge_repo`` as the election of today's repo deficit."""

    def __init__(self, raise_value: float | None = None) -> None:
        super().__init__("election")
        self.raise_value = raise_value

    def action_handlers(self) -> dict[str, _ElectionHandler]:
        return {PledgeRepo.kind: _ElectionHandler(self.raise_value)}


class _ElectionHandler:
    def __init__(self, value: float | None) -> None:
        self.value = value

    def validate(self, action: Action, context: StepContext) -> Validation:
        return Validation.accept(ResourceClaim())

    def accept(self, action: Action, context: StepContext) -> None:
        assert isinstance(action, PledgeRepo)
        value = action.securities[0].quantity if self.value is None else self.value
        elect_securities(context, "deficit", value, "deficit.securities")


def _elect(observation: object) -> Sequence[Action]:
    from marginbound.simulation import Observation

    assert isinstance(observation, Observation)
    if observation.day == 2:
        return (pledge(REPO_POOL, [("T2", 0.6)]),)
    return ()


def test_a_deficit_met_partly_in_securities_and_partly_in_cash() -> None:
    opened = open_plain_funding()
    injector = InjectingComponent([(2, repo_deficit_cash("deficit", 2, 1.0))])
    record = run(opened, [injector, _Election()], RecordingPolicy(_elect))
    assert record.status is PathStatus.VALID
    by_id = {r.obligation.identifier: r for r in record.obligations}
    cash, securities = by_id["deficit"], by_id["deficit.securities"]
    assert cash.original_amount == 1.0
    assert cash.obligation.amount == pytest.approx(0.4, abs=TOLERANCE)
    assert cash.status is ObligationStatus.PAID
    assert cash.resolved is not None and cash.resolved.position is EventPosition.CASH_DEADLINE
    assert securities.obligation.kind is ObligationKind.REPO_POOL_TOP_UP
    assert securities.obligation.amount == pytest.approx(0.6, abs=TOLERANCE)
    assert securities.obligation.counterparty == LENDER
    assert securities.resolved is not None
    assert securities.resolved.position is EventPosition.SECURITIES_TOP_UPS
    assert opened.state.ledger.balance(
        Account(AccountType.CASH_MARGIN_REPO_LENDER)
    ) == pytest.approx(0.4)


def test_each_part_of_the_deficit_is_judged_at_its_own_position() -> None:
    opened = open_plain_funding()
    injector = InjectingComponent([(2, repo_deficit_cash("deficit", 2, 10.8))])
    record = run(opened, [injector, _Election()], RecordingPolicy(_elect))
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    assert record.failure is not None
    assert record.failure.obligation == "deficit"
    assert record.failure.position is EventPosition.CASH_DEADLINE
    assert record.failure.unmet_amount == pytest.approx(10.8 - 0.6 - 10.0, abs=TOLERANCE)
    securities = next(
        r for r in record.obligations if r.obligation.identifier.endswith("securities")
    )
    assert securities.status is ObligationStatus.PAID


def test_an_elected_part_not_delivered_fails_at_the_securities_window() -> None:
    opened = open_plain_funding()
    free_t2 = opened.state.inventory.free("T2")
    value = free_t2 + 1.0
    injector = InjectingComponent([(2, repo_deficit_cash("deficit", 2, value + 1.0))])
    record = run(opened, [injector, _Election(value)], RecordingPolicy(_elect))
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    assert record.failure is not None
    assert record.failure.obligation == "deficit.securities"
    assert record.failure.position is EventPosition.SECURITIES_TOP_UPS
    assert record.failure.unmet_amount == pytest.approx(1.0, abs=TOLERANCE)


def test_an_election_covering_the_deficit_discharges_its_cash_part() -> None:
    opened = open_plain_funding()
    injector = InjectingComponent([(2, repo_deficit_cash("deficit", 2, 0.6))])
    record = run(opened, [injector, _Election()], RecordingPolicy(_elect))
    assert record.status is PathStatus.VALID
    cash = next(r for r in record.obligations if r.obligation.identifier == "deficit")
    assert cash.discharged and cash.status is ObligationStatus.PAID


def test_an_election_short_of_the_deficit_by_rounding_residue_discharges_it() -> None:
    """An elected value one unit in the last place below the cash amount leaves no cash
    remainder: the cash part is discharged and the securities obligation is for the whole
    amount."""
    amount = 1.0076008270989258
    value = math.nextafter(amount, 0.0)
    opened = open_plain_funding()
    injector = InjectingComponent([(2, repo_deficit_cash("deficit", 2, amount))])
    record = run(opened, [injector, _Election(value)], RecordingPolicy(_elect))
    assert record.status is PathStatus.VALID
    by_id = {r.obligation.identifier: r for r in record.obligations}
    cash, securities = by_id["deficit"], by_id["deficit.securities"]
    assert cash.discharged and cash.status is ObligationStatus.PAID
    assert cash.reductions == 0
    assert securities.obligation.amount == amount
    assert opened.state.ledger.balance(Account(AccountType.CASH_MARGIN_REPO_LENDER)) == 0.0


def test_an_election_outside_the_decision_or_beyond_the_deficit_is_refused() -> None:
    opened = open_plain_funding()
    injector = InjectingComponent([(2, repo_deficit_cash("deficit", 2, 0.5))])
    record = run(opened, [injector, _Election(0.6)], RecordingPolicy(_elect))
    assert record.status is PathStatus.COMPUTATIONAL_ERROR
    assert record.error is not None and record.error.error_type == "CollateralError"
    assert repo_top_up("x", 1, 1.0).kind is ObligationKind.REPO_POOL_TOP_UP
    with pytest.raises(CollateralError):
        coverage([], -1.0)
    assert standby_haircuts(plain_config())[plain_config().equity.line_id] == 0.25
    assert STANDBY_POOL.is_pool
