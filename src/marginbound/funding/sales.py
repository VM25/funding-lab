"""Sales of free securities and unwinds of pledged repo collateral.

Decision (step 5). A sale of a free quantity is validated against the free quantity, the
security lines of the portfolio and, for equity, the daily sale limit in force, summed over
the day's sales; on acceptance the quantity moves to pending sale and can no longer be
pledged, delivered or released. An unwind of a pooled quantity is validated by the
acceptance test of ``marginbound.funding.unwind``; on acceptance the quantity stays in the
repo pool, flagged as sold, and can no longer be released or substituted. The handlers
state the resources each action uses, so the engine validates the decision's actions
jointly against free and pooled inventory.

Close (step 8). Every accepted sale executes at today's closing mark at the cost in force
today: coupons whose unadjusted date falls after the mark and on or before settlement stay
with the fund as coupon receivables, the rest of the carrying value is derecognised against
a sale receivable at gross proceeds, and the cost is payable. Each execution is notified
(``SALE_SETTLEMENT``) for the policy and the repo coverage test.

Settlement. On the settlement day (``sales.settlement_lag_days``, or
``repo.unwind_settlement_lag_days`` for an unwind, business days after execution):

* 6a: a sale of free securities settles at gross proceeds in cash, its cost is paid, and
  the securities sold are delivered; a coupon receivable settles on its payment date at the
  coupon paid, the difference from its carried value attributed to accrued interest;
* 6a': an unwind settles against the lender's dues of the day, the overnight prepayment and
  free cash, atomically with delivery from the pool.

The component keeps as private state only what the shared state cannot hold: the coupon
receivables of sales across a coupon date. The running totals of the current decision used
for the equity limit and for the joint acceptance of unwinds are kept in the decision's
pending record (``StepContext.pending``), so that the engine discards the total of an action
it rejects on the joint check of cash and inventory with the action's other changes.
Amounts are USD millions; quantities are line units.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import SALES, SELL, UNWIND, Sell, Unwind, resource_claim
from marginbound.funding.regimes import (
    FundingConditions,
    FundingConditionsError,
    NotifiedFunding,
)
from marginbound.funding.saleterms import (
    SALE_SETTLEMENT,
    SaleCostInForce,
    SaleSettlement,
    SaleTermsError,
    execution_entries,
    is_equity,
    quote_sale,
    remaining_equity_capacity,
    sale_cost_in_force,
    sale_settlements,
    settlement_day,
)
from marginbound.funding.unwind import (
    UNWIND_CONTRACT,
    assess_unwind,
    check_unwind_terms,
    pool_quantity_after,
    settle_unwind,
)
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import (
    FREE,
    PENDING_SALE,
    QUANTITY_TOLERANCE,
    REPO_POOL,
    SOLD_AWAITING_DELIVERY,
    SaleStage,
)
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.institution.postings import settle_coupon_receivable
from marginbound.institution.reconciliation import ReconciliationItem
from marginbound.institution.revaluation import RevaluationError
from marginbound.institution.state import STATE_TOLERANCE
from marginbound.market.state import MarketState
from marginbound.simulation.components import ActionHandler, Component, StepContext
from marginbound.simulation.plain import PlainValue
from marginbound.simulation.policy import Action, TermValue, Validation

SALE_CONTRACT: Final = SALES
"""Contract reference of the entries of a sale of free securities."""
EQUITY_SOLD: Final = "equity_sold"
"""Running total of a decision: equity accepted for sale, index units."""
UNWIND_NET: Final = "unwind_net"
"""Running total of a decision: net proceeds of the unwinds accepted, USD millions."""


@dataclass(frozen=True, slots=True)
class CouponReceivable:
    """A coupon kept by the fund on a quantity sold across its coupon date.

    Attributes:
        line: Security line.
        execution_day: Day the sale executed.
        payment_day: Day index of the coupon's payment date.
        quantity: Quantity sold, line units.
        carried_value: Receivable booked at execution: the coupon's value in the closing
            mark, USD millions.
        coupon: Coupon paid on the quantity on its payment date, USD millions.
    """

    line: str
    execution_day: int
    payment_day: int
    quantity: float
    carried_value: float
    coupon: float

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "line": self.line,
            "execution_day": self.execution_day,
            "payment_day": self.payment_day,
            "quantity": self.quantity,
            "carried_value": self.carried_value,
            "coupon": self.coupon,
        }


class SalesComponent(Component):
    """Sales, reservations, T+1 settlement and the unwind of pledged repo collateral.

    Args:
        conditions: Funding conditions of the path: the liquidation-cost level and sale
            limit of each execution day, and the haircut of the day's repo coverage test.
            An unwind is tested at the haircut notified, by the decision that accepts it,
            for its settlement day.

    Raises:
        FundingConditionsError: If ``conditions`` is not a FundingConditions, or on day 1
            if the conditions were built for another configuration.
    """

    def __init__(self, conditions: FundingConditions) -> None:
        super().__init__(SALES)
        if not isinstance(conditions, FundingConditions):
            raise FundingConditionsError("the sales component needs FundingConditions")
        self.conditions = conditions
        self._receivables: list[CouponReceivable] = []
        self._settled_receivables: list[CouponReceivable] = []

    # Terms ----------------------------------------------------------------------------

    def cost_in_force(self, context: StepContext) -> SaleCostInForce:
        """Liquidation cost and sale limit in force on the context's day."""
        config = context.state.configuration
        return sale_cost_in_force(config.sales, self.conditions.liquidation_cost_on(context.day))

    def equity_limit(self, context: StepContext) -> float | None:
        """Equity quantity saleable on the context's day, index units; None for no limit."""
        state = context.state
        line = state.portfolio.equity.line_id
        return self.cost_in_force(context).equity_daily_limit(
            state.portfolio.opening_quantity(line)
        )

    def terms_in_force(self, context: StepContext) -> Mapping[str, TermValue]:
        """Terms of today's sales, observed by the policy.

        ``settlement_day`` and ``unwind_settlement_day``; ``equity_daily_limit`` and
        ``equity_capacity`` (index units, None for no limit); the gross sale receivables
        and cost payable outstanding; the net proceeds settling today, of sales of free
        securities (free cash at 6a) and of unwinds (applied to the lender's dues first).
        """
        state = context.state
        config = state.configuration
        day = context.day
        limit = self.equity_limit(context)
        equity_line = state.portfolio.equity.line_id
        sold = state.inventory.at(equity_line, PENDING_SALE)
        capacity = None if limit is None else remaining_equity_capacity(limit, sold)
        outstanding = self._outstanding(context)
        settling = sale_settlements(context.journal.notices, day)
        return {
            "settlement_day": settlement_day(day, config.sales),
            "unwind_settlement_day": day + config.repo.unwind_settlement_lag_days,
            "equity_daily_limit": limit,
            "equity_capacity": capacity,
            "receivables_outstanding": math.fsum(s.gross for s in outstanding),
            "cost_payable_outstanding": math.fsum(s.cost for s in outstanding),
            "sale_proceeds_settling_today": math.fsum(s.net for s in settling if not s.unwind),
            "unwind_proceeds_settling_today": math.fsum(s.net for s in settling if s.unwind),
        }

    def action_handlers(self) -> Mapping[str, ActionHandler]:
        """Handlers of ``sell`` and ``unwind``."""
        return {SELL: _SellHandler(self), UNWIND: _UnwindHandler(self)}

    # Hooks ----------------------------------------------------------------------------

    def check_inputs(self, configuration: FundConfig, market_path: Sequence[MarketState]) -> None:
        """Refuse unwind terms other than the contract's T+1 settlement.

        Raises:
            InvalidInputError: If unwinds settle with another lag.
        """
        check_unwind_terms(configuration)

    def open(self, context: StepContext) -> None:
        """Check on day 1 that the conditions were built for the path's configuration."""
        if context.day == 1:
            self.conditions.check_configuration(context.state.configuration)

    def securities_inflows(self, context: StepContext) -> None:
        """Settle yesterday's sales of free securities and the coupon receivables due."""
        day = context.day
        position = context.position
        for settlement in sale_settlements(context.journal.notices, day):
            if settlement.unwind:
                continue
            line = settlement.line
            entries: list[Entry] = []
            if settlement.gross > 0.0:
                entries.append(
                    Entry(
                        day=day,
                        position=position,
                        category=EntryCategory.SALE_SETTLEMENT,
                        debit=FREE_CASH,
                        credit=Account(AccountType.SALE_RECEIVABLE, line),
                        amount=settlement.gross,
                        contract=SALE_CONTRACT,
                        memo="sale settled at gross proceeds",
                    )
                )
            if settlement.cost > 0.0:
                entries.append(
                    Entry(
                        day=day,
                        position=position,
                        category=EntryCategory.SALE_COST_PAID,
                        debit=Account(AccountType.SALE_COST_PAYABLE, line),
                        credit=FREE_CASH,
                        amount=settlement.cost,
                        contract=SALE_CONTRACT,
                        memo="sale cost paid",
                    )
                )
            context.post(entries)
            context.state.inventory.deliver(
                day,
                position,
                line,
                settlement.quantity,
                SOLD_AWAITING_DELIVERY,
                "sale delivered against payment",
            )
            context.record(SALES, "sale_settled", _settlement_detail(settlement))
        due = [r for r in self._receivables if r.payment_day == day]
        for receivable in due:
            date = context.grid.date_of(day)
            if not context.state.coupon_settled(receivable.line, date):
                raise SaleTermsError(
                    f"{receivable.line}: no coupon is paid on {date.isoformat()} to settle the "
                    "coupon receivable"
                )
            context.post(
                settle_coupon_receivable(
                    day,
                    position,
                    receivable.line,
                    receivable.carried_value,
                    receivable.coupon,
                    contract=SALE_CONTRACT,
                )
            )
            self._receivables.remove(receivable)
            self._settled_receivables.append(receivable)
            context.record(SALES, "coupon_receivable_settled", receivable.as_record())

    def unwinds(self, context: StepContext) -> None:
        """Settle yesterday's unwinds against the lender's dues of the day."""
        for settlement in sale_settlements(context.journal.notices, context.day):
            if not settlement.unwind:
                continue
            result = settle_unwind(context, settlement)
            detail = _settlement_detail(settlement)
            detail.update(
                {
                    "applied": result.applied,
                    "prepaid": result.prepaid,
                    "free_cash": result.free_cash,
                }
            )
            context.record(SALES, "unwind_settled", detail)

    def close(self, context: StepContext) -> None:
        """Execute every sale accepted today at today's closing mark and notify it."""
        state = context.state
        config = state.configuration
        day = context.day
        cost = self.cost_in_force(context)
        for line in state.portfolio.line_ids:
            quantity = state.inventory.at(line, PENDING_SALE)
            if quantity > 0.0:
                self._execute(
                    context, line, quantity, False, settlement_day(day, config.sales), cost
                )
        unwind_day = day + config.repo.unwind_settlement_lag_days
        for line in state.portfolio.line_ids:
            quantity = state.inventory.flagged(line, REPO_POOL, SaleStage.ACCEPTED)
            if quantity > 0.0:
                self._execute(context, line, quantity, True, unwind_day, cost)

    def _execute(
        self,
        context: StepContext,
        line: str,
        quantity: float,
        unwind: bool,
        settlement: int,
        cost: SaleCostInForce,
    ) -> None:
        state = context.state
        day = context.day
        quote = quote_sale(state, line, quantity, settlement, cost)
        contract = UNWIND_CONTRACT if unwind else SALE_CONTRACT
        context.post(execution_entries(day, quote, contract=contract))
        source = REPO_POOL if unwind else PENDING_SALE
        state.inventory.execute_sale(
            day, context.position, line, quantity, source, "sale executed at the closing mark"
        )
        notified = SaleSettlement.from_quote(quote, REPO_POOL if unwind else FREE, day)
        context.give_notice(SALES, SALE_SETTLEMENT, notified.notice_value())
        for coupon in quote.retained:
            self._receivables.append(
                CouponReceivable(
                    line=line,
                    execution_day=day,
                    payment_day=context.grid.day_of(coupon.payment_date),
                    quantity=quantity,
                    carried_value=coupon.value,
                    coupon=coupon.amount,
                )
            )
        context.record(SALES, "sale_executed", _settlement_detail(notified))

    # Identities -----------------------------------------------------------------------

    def _outstanding(self, context: StepContext) -> tuple[SaleSettlement, ...]:
        """Executed sales not yet settled at the context's position: settling after the
        last day whose securities window has passed, or after the day on which a liquidity
        failure was determined, after which nothing settles. A failure at the end of a grace
        period is determined on its last day, after that day's securities window."""
        failure = context.book.failure_moment()
        last = context.day if context.position >= EventPosition.UNWINDS else context.day - 1
        settled_through = last if failure is None else min(last, failure.day)
        executed = (
            SaleSettlement.from_notice_value(notice.value)
            for notice in context.journal.notices
            if notice.source == SALES and notice.subject == SALE_SETTLEMENT
        )
        return tuple(s for s in executed if s.settlement_day > settled_through)

    def reconciliation(self, context: StepContext) -> Sequence[ReconciliationItem]:
        """Each line's sale receivable and cost payable against the gross proceeds and
        cost of its sales awaiting settlement; its quantity sold awaiting delivery and its
        pooled quantity whose unwind has executed against those sales' quantities; and,
        while no failure is recorded, its coupon receivable against the coupons kept."""
        state = context.state
        outstanding = self._outstanding(context)
        items: list[ReconciliationItem] = []
        for line in state.portfolio.line_ids:
            mine = [s for s in outstanding if s.line == line]
            free = [s for s in mine if not s.unwind]
            pooled = [s for s in mine if s.unwind]
            ledger = state.ledger
            items.extend(
                (
                    ReconciliationItem(
                        f"sales.receivable.{line}",
                        ledger.balance(Account(AccountType.SALE_RECEIVABLE, line)),
                        math.fsum(s.gross for s in mine),
                        STATE_TOLERANCE,
                    ),
                    ReconciliationItem(
                        f"sales.cost_payable.{line}",
                        ledger.balance(Account(AccountType.SALE_COST_PAYABLE, line)),
                        math.fsum(s.cost for s in mine),
                        STATE_TOLERANCE,
                    ),
                    ReconciliationItem(
                        f"sales.awaiting_delivery.{line}",
                        state.inventory.at(line, SOLD_AWAITING_DELIVERY),
                        math.fsum(s.quantity for s in free),
                        STATE_TOLERANCE,
                    ),
                    ReconciliationItem(
                        f"sales.unwind_executed.{line}",
                        state.inventory.flagged(line, REPO_POOL, SaleStage.EXECUTED),
                        math.fsum(s.quantity for s in pooled),
                        STATE_TOLERANCE,
                    ),
                )
            )
            if state.liquidity_failure is None:
                items.append(
                    ReconciliationItem(
                        f"sales.coupon_receivable.{line}",
                        ledger.balance(Account(AccountType.COUPON_RECEIVABLE, line)),
                        math.fsum(r.carried_value for r in self._receivables if r.line == line),
                        STATE_TOLERANCE,
                    )
                )
        return tuple(items)

    def export(self) -> dict[str, PlainValue]:
        """Private state as plain data: coupon receivables outstanding and settled."""
        return {
            "coupon_receivables": [r.as_record() for r in self._receivables],
            "coupon_receivables_settled": [r.as_record() for r in self._settled_receivables],
        }


def _settlement_detail(settlement: SaleSettlement) -> dict[str, object]:
    return {
        "line": settlement.line,
        "source": settlement.source.label(),
        "quantity": settlement.quantity,
        "gross": settlement.gross,
        "cost": settlement.cost,
        "execution_day": settlement.execution_day,
        "settlement_day": settlement.settlement_day,
    }


# Handlers -------------------------------------------------------------------------------


class _SellHandler:
    """Validation and reservation of a sale of a free quantity."""

    def __init__(self, component: SalesComponent) -> None:
        self.component = component

    def validate(self, action: Action, context: StepContext) -> Validation:
        """Accept a sale of a free quantity of a portfolio line within the equity daily
        limit, summed over the day's sales, that can settle before the line matures."""
        if not isinstance(action, Sell):
            return Validation.reject(f"a sell handler takes Sell actions, not {action.kind}")
        component = self.component
        state = context.state
        line, quantity = action.line, action.quantity
        if line not in state.portfolio.line_ids:
            return Validation.reject(f"{line} is not a security line of the portfolio")
        free = state.inventory.free(line)
        if quantity > free + QUANTITY_TOLERANCE:
            return Validation.reject(f"sale of {quantity:.6f} of {line}: {free:.6f} is free")
        cost = component.cost_in_force(context)
        equity = is_equity(state, line)
        if equity:
            limit = component.equity_limit(context)
            sold = state.inventory.at(line, PENDING_SALE) + context.pending.total(
                SALES, EQUITY_SOLD
            )
            capacity = remaining_equity_capacity(limit, sold)
            if quantity > capacity + QUANTITY_TOLERANCE:
                return Validation.reject(
                    f"sale of {quantity:.6f} of {line} exceeds the daily sale limit: "
                    f"{capacity:.6f} remains today"
                )
        settlement = settlement_day(context.day, state.configuration.sales)
        try:
            quote_sale(state, line, quantity, settlement, cost)
        except RevaluationError as error:
            return Validation.reject(f"sale of {line} cannot settle on day {settlement}: {error}")
        if equity:
            context.pending.add(SALES, EQUITY_SOLD, quantity)
        return Validation.accept(resource_claim(action))

    def accept(self, action: Action, context: StepContext) -> None:
        """Reserve the quantity: free to pending sale."""
        if not isinstance(action, Sell):
            raise SaleTermsError(f"a sell handler takes Sell actions, not {action.kind}")
        context.state.inventory.reserve_for_sale(
            context.day, context.position, action.line, action.quantity, "accepted for sale"
        )
        context.record(SALES, "sale_accepted", {"line": action.line, "quantity": action.quantity})


class _UnwindHandler:
    """Validation and flagging of an unwind of a pooled repo quantity."""

    def __init__(self, component: SalesComponent) -> None:
        self.component = component

    def validate(self, action: Action, context: StepContext) -> Validation:
        """Accept an unwind of an unflagged pooled Treasury that passes the acceptance
        test, jointly with the unwinds and pool changes accepted before it."""
        if not isinstance(action, Unwind):
            return Validation.reject(f"an unwind handler takes Unwind actions, not {action.kind}")
        component = self.component
        state = context.state
        config = state.configuration
        line, quantity = action.line, action.quantity
        if not config.repo.dvp_unwind_allowed:
            return Validation.reject("the repo agreement does not permit unwinds")
        if line not in {treasury.line_id for treasury in config.treasuries}:
            return Validation.reject(f"{line} is not a Treasury of the repo pool")
        if pool_quantity_after(context, line, quantity) < -QUANTITY_TOLERANCE:
            held = state.inventory.unflagged(line, REPO_POOL)
            return Validation.reject(
                f"unwind of {quantity:.6f} of {line}: {held:.6f} is unflagged in the repo "
                "pool, less the releases still to complete and the changes accepted at this "
                "decision"
            )
        changes = context.pending.quantities(REPO_POOL)
        short = [
            name
            for name, change in changes.items()
            if name != line
            and state.inventory.unflagged(name, REPO_POOL) + change < -QUANTITY_TOLERANCE
        ]
        if short:
            return Validation.reject(
                f"the changes accepted at this decision exceed the repo pool in {sorted(short)}"
            )
        settlement = context.day + config.repo.unwind_settlement_lag_days
        try:
            assessment = assess_unwind(
                context,
                line,
                quantity,
                cost=component.cost_in_force(context),
                haircut=NotifiedFunding.from_notices(
                    context.journal.notices, config, context.day
                ).repo_haircut(settlement),
                deficit_haircut=component.conditions.repo_haircut_on(context.day),
                earlier_net=context.pending.total(SALES, UNWIND_NET),
            )
        except RevaluationError as error:
            return Validation.reject(f"unwind of {line} cannot settle on day {settlement}: {error}")
        if not assessment.accepted:
            pool = assessment.coverage
            return Validation.reject(
                f"unwind of {quantity:.6f} of {line} leaves the repo pool short by "
                f"{pool.deficit:.6f} on day {settlement} at a haircut of {assessment.haircut}: "
                f"collateral {pool.collateral:.6f} against {pool.requirement:.6f} secured"
            )
        for change in assessment.pending_changes():
            context.pending.record(change)
        context.pending.add(SALES, UNWIND_NET, assessment.quote.net)
        return Validation.accept(resource_claim(action))

    def accept(self, action: Action, context: StepContext) -> None:
        """Flag the pooled quantity as sold; it stays in the pool until settlement."""
        if not isinstance(action, Unwind):
            raise SaleTermsError(f"an unwind handler takes Unwind actions, not {action.kind}")
        context.state.inventory.flag_sold(
            context.day,
            context.position,
            action.line,
            action.quantity,
            REPO_POOL,
            "accepted for unwind",
        )
        context.record(SALES, "unwind_accepted", {"line": action.line, "quantity": action.quantity})
