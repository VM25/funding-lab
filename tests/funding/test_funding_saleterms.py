"""Sale pricing, cost and limits in force, the notice of an executed sale and the
application of unwind proceeds to amounts due.

Hand cases:

* cost levels: normal 0.015% / 0.075% with no equity limit; stressed 0.12% / 0.40%;
  severe 0.25% / 1.00%, each with half the opening equity position a day; the regime's
  level applies from the onset day itself;
* sale across a coupon date, reference setting: 5 of T5 unwound at the day-9 decision for
  settlement on day 10 (the coupon date): acceptance proceeds at the day-8 close are
  ``q (D_8 - C P_T(t_8, pay)) / 100``; at the day-9 close the coupon receivable is
  ``q C P_T(t_9, pay) / 100``, the sale receivable ``q D_9 / 100`` less it, and NAV falls
  by the cost only; the coupon is received once, at its face ``q C / 100``;
* unwind proceeds of 15 against 8.01 due on the overnight tranche and 12.05 at a term
  maturity: the overnight amount is settled, the term amount falls to 5.06, interest
  paid before principal.
"""

from __future__ import annotations

import math

import pytest
from funding_testing import (
    LENDER,
    ONSET,
    TOLERANCE,
    conditions,
    flat,
    open_reference_funding,
    plain_config,
    reference_config,
)

from marginbound.config.schema import CostLevel
from marginbound.funding.saleterms import (
    LENDER_DUE_KINDS,
    SALE_SETTLEMENT,
    SaleSettlement,
    SaleTermsError,
    apply_proceeds,
    execution_entries,
    lender_dues,
    quote_sale,
    remaining_equity_capacity,
    sale_cost_in_force,
    sale_settlements,
    settlement_amounts,
    settlement_day,
)
from marginbound.institution.accounts import Account, AccountType, AttributionCategory
from marginbound.institution.inventory import FREE, REPO_POOL, STANDBY_POOL
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.positions import EventPosition, Moment
from marginbound.institution.postings import settle_coupon_receivable
from marginbound.institution.revaluation import revalue
from marginbound.instruments.treasury import PRICE_BASIS
from marginbound.market.state import MarketState
from marginbound.simulation import (
    Notice,
    Obligation,
    ObligationBook,
    ObligationForm,
    ObligationKind,
    SettlementLeg,
)


@pytest.mark.parametrize(
    ("level", "treasury", "equity", "limit"),
    [
        (CostLevel.NORMAL, 0.00015, 0.00075, None),
        (CostLevel.STRESSED, 0.0012, 0.004, 0.5),
        (CostLevel.SEVERE, 0.0025, 0.01, 0.5),
    ],
)
def test_cost_levels(level: CostLevel, treasury: float, equity: float, limit: float | None) -> None:
    cost = sale_cost_in_force(reference_config().sales, level)
    assert (cost.treasury_rate, cost.equity_rate, cost.equity_daily_limit_fraction) == (
        treasury,
        equity,
        limit,
    )
    assert cost.rate(equity=False) == treasury and cost.rate(equity=True) == equity
    expected = None if limit is None else limit * 0.4
    daily = cost.equity_daily_limit(0.4)
    assert daily == expected if expected is None else daily == pytest.approx(expected)


def test_cost_in_force_changes_on_the_onset_day_itself() -> None:
    terms = reference_config().sales
    for name, level in (("tightened", CostLevel.STRESSED), ("severe", CostLevel.SEVERE)):
        funding = conditions(name, reference_config())
        assert sale_cost_in_force(terms, funding.liquidation_cost_on(ONSET - 1)).level is (
            CostLevel.NORMAL
        )
        assert sale_cost_in_force(terms, funding.liquidation_cost_on(ONSET)).level is level


def test_equity_capacity_settlement_day_and_boundaries() -> None:
    assert remaining_equity_capacity(None, 5.0) == math.inf
    assert remaining_equity_capacity(0.2, 0.15) == pytest.approx(0.05)
    assert remaining_equity_capacity(0.2, 0.3) == 0.0
    assert settlement_day(9, reference_config().sales) == 10
    with pytest.raises(SaleTermsError):
        settlement_day(0, reference_config().sales)
    with pytest.raises(SaleTermsError):
        remaining_equity_capacity(0.2, -1.0)
    zero = sale_cost_in_force(plain_config().sales, CostLevel.SEVERE)
    assert (zero.treasury_rate, zero.equity_rate) == (0.0, 0.0)


# Sale across a coupon date, reference setting -------------------------------------------

QUANTITY = 5.0


def _valued_through(day: int) -> tuple[OpenedInstitution, tuple[MarketState, ...]]:
    """Reference institution revalued on the flat path through the close of ``day``."""
    opened = open_reference_funding()
    path = flat(opened)
    for d in range(1, day + 1):
        revalue(opened.state, path[d], d)
    return opened, path


def test_acceptance_proceeds_exclude_the_coupon_on_the_settlement_date() -> None:
    opened, _ = _valued_through(8)
    state = opened.state
    note = state.portfolio.note("T5")
    context = state.context()
    pay = state.grid.date_of(10)
    assert note.coupon_date_paid_on(pay, state.calendar) == pay
    coupon = note.coupon_amount
    discount = context.treasury_curve().discount_between(context.date, pay)
    dirty = note.dirty_price(context)
    cost = sale_cost_in_force(state.configuration.sales, CostLevel.NORMAL)
    quote = quote_sale(state, "T5", QUANTITY, 10, cost)
    assert quote.gross == pytest.approx(
        QUANTITY * (dirty - coupon * discount) / PRICE_BASIS, abs=TOLERANCE
    )
    assert quote.retained_value == pytest.approx(
        QUANTITY * coupon * discount / PRICE_BASIS, abs=TOLERANCE
    )
    assert quote.cost == pytest.approx(0.00015 * quote.gross, abs=TOLERANCE)
    assert quote.net == pytest.approx(quote.gross * (1 - 0.00015), abs=TOLERANCE)
    settling_before = quote_sale(state, "T5", QUANTITY, 9, cost)
    assert settling_before.retained == ()
    assert settling_before.gross == pytest.approx(QUANTITY * dirty / PRICE_BASIS, abs=TOLERANCE)


def test_execution_across_the_coupon_date_and_the_coupon_received_once() -> None:
    opened, path = _valued_through(8)
    state = opened.state
    state.inventory.flag_sold(9, EventPosition.DECISION, "T5", QUANTITY, REPO_POOL, "unwind")
    revalue(state, path[9], 9)
    note = state.portfolio.note("T5")
    context = state.context()
    pay = state.grid.date_of(10)
    discount = context.treasury_curve().discount_between(context.date, pay)
    dirty = note.dirty_price(context)
    cost = sale_cost_in_force(state.configuration.sales, CostLevel.NORMAL)
    quote = quote_sale(state, "T5", QUANTITY, 10, cost)
    carrying = state.carrying_value("T5")
    nav = state.nav()
    state.inventory.execute_sale(9, EventPosition.CLOSE, "T5", QUANTITY, REPO_POOL, "unwind")
    state.ledger.post_all(execution_entries(9, quote))
    receivable = QUANTITY * note.coupon_amount * discount / PRICE_BASIS
    coupon_account = Account(AccountType.COUPON_RECEIVABLE, "T5")
    assert state.ledger.balance(coupon_account) == pytest.approx(receivable, abs=TOLERANCE)
    assert state.ledger.balance(Account(AccountType.SALE_RECEIVABLE, "T5")) == pytest.approx(
        QUANTITY * dirty / PRICE_BASIS - receivable, abs=TOLERANCE
    )
    assert carrying - state.carrying_value("T5") == pytest.approx(
        QUANTITY * dirty / PRICE_BASIS, abs=TOLERANCE
    )
    assert state.nav() - nav == pytest.approx(-quote.cost, abs=TOLERANCE)
    assert state.ledger.attribution(9)[AttributionCategory.TRANSACTION_COST] == pytest.approx(
        -quote.cost, abs=TOLERANCE
    )
    assert state.inventory.valued("T5") == pytest.approx(
        state.inventory.total("T5") - QUANTITY, abs=TOLERANCE
    )
    face = QUANTITY * note.coupon_amount / PRICE_BASIS
    entries = settle_coupon_receivable(10, EventPosition.SECURITIES_INFLOWS, "T5", receivable, face)
    state.ledger.post_all(entries)
    assert state.ledger.balance(coupon_account) == pytest.approx(0.0, abs=TOLERANCE)
    received = [e for e in entries if e.category is EntryCategory.COUPON_RECEIVED]
    assert [e.amount for e in received] == [pytest.approx(face, abs=TOLERANCE)]


def test_an_equity_sale_has_no_coupon_and_the_equity_cost_rate() -> None:
    opened = open_reference_funding()
    state = opened.state
    cost = sale_cost_in_force(state.configuration.sales, CostLevel.SEVERE)
    quote = quote_sale(state, "EQ", 0.1, 1, cost)
    assert quote.retained == ()
    assert quote.gross == pytest.approx(0.1 * state.market_state.equity_index, abs=TOLERANCE)
    assert quote.cost == pytest.approx(0.01 * quote.gross, abs=TOLERANCE)
    with pytest.raises(SaleTermsError):
        quote_sale(state, "EQ", 0.0, 1, cost)


# Notices of executed sales --------------------------------------------------------------


def test_the_sale_settlement_notice_round_trips() -> None:
    settlement = SaleSettlement("T5", REPO_POOL, 5.0, 5.1, 0.01, 9, 10)
    value = settlement.notice_value()
    assert value == ("T5", "repo_pool", 5.0, 5.1, 0.01, 9, 10)
    assert SaleSettlement.from_notice_value(value) == settlement
    assert settlement.unwind and settlement.net == pytest.approx(5.09)
    notices = (
        Notice(9, EventPosition.CLOSE, "sales", SALE_SETTLEMENT, value),
        Notice(
            9, EventPosition.CLOSE, "sales", SALE_SETTLEMENT, ("T2", "free", 1.0, 1.0, 0.0, 9, 10)
        ),
        Notice(
            10, EventPosition.CLOSE, "sales", SALE_SETTLEMENT, ("T2", "free", 1.0, 1.0, 0.0, 10, 11)
        ),
        Notice(9, EventPosition.NOTIFICATIONS, "funding_conditions", "overnight_rollover", 1.0),
    )
    due = sale_settlements(notices, 10)
    assert [s.line for s in due] == ["T5", "T2"]
    assert settlement_amounts(due) == pytest.approx({"T5": 5.09, "T2": 1.0})
    with pytest.raises(SaleTermsError):
        SaleSettlement.from_notice_value(("T5", "standby_pool", 5.0, 5.1, 0.01, 9, 10))
    with pytest.raises(SaleTermsError):
        SaleSettlement.from_notice_value(("T5",))
    quote = quote_sale(
        open_reference_funding().state,
        "T2",
        1.0,
        1,
        sale_cost_in_force(reference_config().sales, CostLevel.NORMAL),
    )
    sold = SaleSettlement.from_quote(quote, FREE, 0)
    assert (sold.gross, sold.cost, sold.unwind) == (quote.gross, quote.cost, False)
    with pytest.raises(SaleTermsError):
        SaleSettlement.from_quote(quote, STANDBY_POOL, 0)


# Unwind proceeds ------------------------------------------------------------------------


def _interest_leg(contract: str, amount: float) -> SettlementLeg:
    return SettlementLeg(
        EntryCategory.REPO_INTEREST_PAID,
        Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, contract),
        amount,
    )


def _principal_leg(tranche: str, amount: float) -> SettlementLeg:
    return SettlementLeg(
        EntryCategory.REPO_PRINCIPAL_REPAID, Account(AccountType.REPO_PRINCIPAL, tranche), amount
    )


def _due(identifier: str, kind: ObligationKind, legs: tuple[SettlementLeg, ...]) -> Obligation:
    return Obligation(
        identifier=identifier,
        day=10,
        kind=kind,
        counterparty=LENDER,
        amount=math.fsum(leg.amount for leg in legs),
        form=ObligationForm.CASH,
        contract=identifier,
        settlement=legs,
    )


def test_proceeds_settle_dues_in_order_interest_first() -> None:
    overnight = _due(
        "overnight",
        ObligationKind.OVERNIGHT_REPO,
        (_interest_leg("overnight", 0.01), _principal_leg("overnight", 8.0)),
    )
    term = _due(
        "term",
        ObligationKind.TERM_REPO,
        (_interest_leg("term_1", 0.05), _principal_leg("term_1", 12.0)),
    )
    receivable = Account(AccountType.SALE_RECEIVABLE, "T5")
    application = apply_proceeds((overnight, term), 15.0, receivable, 10)
    assert application.applied == pytest.approx(15.0, abs=TOLERANCE)
    assert application.remaining == 0.0
    assert [e.debit for e in application.entries] == [
        overnight.settlement[0].debit,
        overnight.settlement[1].debit,
        term.settlement[0].debit,
        term.settlement[1].debit,
    ]
    assert [e.amount for e in application.entries] == pytest.approx(
        [0.01, 8.0, 0.05, 15.0 - 8.06], abs=TOLERANCE
    )
    assert all(
        e.category is EntryCategory.NON_CASH_SETTLEMENT
        and e.credit == receivable
        and e.position is EventPosition.UNWINDS
        for e in application.entries
    )
    revised = dict(application.revised)
    assert revised["overnight"] is None
    remaining = revised["term"]
    assert remaining is not None
    assert remaining.amount == pytest.approx(12.05 - (15.0 - 8.01), abs=TOLERANCE)
    assert [leg.amount for leg in remaining.settlement] == [pytest.approx(12.0 - 6.94)]
    book = ObligationBook()
    book.add(term, Moment(10, EventPosition.NOTIFICATIONS))
    book.reduce(remaining, Moment(10, EventPosition.UNWINDS))
    assert book.get("term").amount == pytest.approx(5.06, abs=TOLERANCE)


def test_proceeds_beyond_the_dues_are_left_over() -> None:
    term = _due("term", ObligationKind.TERM_REPO, (_principal_leg("term_1", 12.0),))
    application = apply_proceeds((term,), 20.0, Account(AccountType.SALE_RECEIVABLE, "T5"), 10)
    assert application.remaining == pytest.approx(8.0)
    assert application.revised == (("term", None),)
    assert (
        apply_proceeds((term,), 0.0, Account(AccountType.SALE_RECEIVABLE, "T5"), 10).entries == ()
    )
    with pytest.raises(SaleTermsError):
        apply_proceeds((term,), -1.0, Account(AccountType.SALE_RECEIVABLE, "T5"), 10)


def test_lender_dues_are_the_secured_funding_payments_owed_to_the_lender() -> None:
    book = ObligationBook()
    at = Moment(10, EventPosition.NOTIFICATIONS)
    overnight = _due("o", ObligationKind.OVERNIGHT_REPO, (_principal_leg("overnight", 1.0),))
    term = _due("t", ObligationKind.TERM_REPO, (_principal_leg("term_1", 1.0),))
    margin = Obligation(
        identifier="vm",
        day=10,
        kind=ObligationKind.VARIATION_MARGIN,
        counterparty="dealer_a",
        amount=1.0,
        form=ObligationForm.CASH,
        contract="vm",
        settlement=(
            SettlementLeg(
                EntryCategory.VARIATION_MARGIN_POSTED,
                Account(AccountType.VARIATION_MARGIN_POSTED, "dealer_a"),
                1.0,
            ),
        ),
    )
    for obligation in (term, margin, overnight):
        book.add(obligation, at)
    assert [o.identifier for o in lender_dues(book, 10, LENDER)] == ["o", "t"]
    assert lender_dues(book, 10, "another_lender") == ()
    assert LENDER_DUE_KINDS[0] is ObligationKind.OVERNIGHT_REPO
