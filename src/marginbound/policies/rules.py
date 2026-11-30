"""Rule-based decision policies: the waterfall and the policy that never sells, with the
steps of a decision every rule policy shares.

A rule policy is a pure function of the observation and of the fund configuration given at
construction. It sees the prior close, the ledger balances and inventory at the decision,
the obligations notified, the notices given and the terms in force, nothing later. Every
action it proposes is checked, as it is added, by the common validator against the
observation and the contract terms and jointly with the actions added before it, so the
proposal is consistent and uses no cash or inventory twice.

Steps of a decision, in order:

1. Coverage deficits called today are met in securities where free eligible inventory
   allows: free securities are pledged to the pool or custodian in the order T2, T5, T10,
   equities (Treasuries by residual maturity, shortest first; equities only where
   eligible and within the standby concentration limit). That pledge is the election of
   the coverage-deficit rule; only the remainder is a cash need.
2. Today's obligations, those overdue within a grace period and due for cure today among
   them, are funded from free cash, with the net proceeds of sales settling
   today and the remainder of unwinds settling today (after the amounts due to the lender
   that they pay), then from uncommitted borrowing (``kappa`` times the headroom under the
   lender cap, against free Treasuries at today's haircut, fully collateralised), then
   from the standby facility (within the amount available, against free Treasuries and
   equities at the facility haircuts).
3. Selling policies look one business day ahead. Tomorrow's known obligations are: the
   obligations already notified for tomorrow; overnight and incremental principal not
   rolled at today's fractions; interest accrued and accruing to tomorrow on every
   tranche, incremental borrowing and the standby draw; a term principal notified as not
   renewed; the standby draw when the commitment has ended; the commitment fee and the
   collateral interest on their payment days; and the cash part of the coverage calls
   implied at prior-close marks by a haircut or independent-amount multiplier change
   notified for tomorrow (the part free eligible securities can meet is set aside for
   that delivery); and a close-out amount the fund pays at tomorrow's cash deadline, less
   received margin held restricted that is applied to it: on a dealer default valued at
   today's close, the negative of the estate claim at the previous close; on a NAV-decline
   termination, the amount fixed or, before its valuation, the netting set's balances at
   the previous close. Tomorrow's projected free cash is today's free cash after today's
   payments, plus the variation margin called today from the dealers whose agreement is
   open (not in default, not terminated). Prices are those of
   the last close; funding terms not yet notified stay as they are today, tomorrow's
   rollover of the overnight tranche and of incremental borrowing among them (the declared
   sensitivity ``UncommittedForecast.NO_ROLLOVER`` assumes instead that no uncommitted
   funding, the overnight tranche and incremental borrowing including today's, is rolled
   beyond today). The shortfall is
   raised, in this order, by selling free Treasuries shortest first; unwinding pool
   collateral in the order T2, T10, T5 against the amounts due to the lender tomorrow, so
   that the unwind is decided on the business day before the amount is due; selling
   equities within the daily sale limit.
4. Release of excess above 2% of a location's requirement, with the excess computed at the
   more conservative of today's terms and any haircut or multiplier change notified for
   tomorrow; no release is requested from the custodian of a dealer whose agreement is
   closed. At the standby pool equity above the concentration limit goes first; then cash
   collateral held (net of cash released and not yet paid), the most liquid form; then
   securities in the pledge order.

Policies never repay principal the lender rolls. Coupons and cash released earlier are not
counted as inflows in the projections. Amounts are USD millions; quantities are line units.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar, Final

from marginbound.config.schema import FundConfig, ReceivedCashUse, RoundingDirection
from marginbound.config.timegrid import nth_business_day_of_month
from marginbound.funding.actions import (
    COMMITMENT_FEE_CONTRACT,
    REPO,
    Borrow,
    SecurityQuantity,
    Sell,
    Unwind,
    borrow,
    draw_standby,
    pledge,
    release,
    variation_margin_contract,
)
from marginbound.funding.collateral import (
    CollateralLine,
    Coverage,
    deliverable_value,
    independent_amount_haircuts,
    repo_haircuts,
    standby_haircuts,
    top_up_quantities,
    uncommitted_capacity,
)
from marginbound.funding.saleterms import LENDER_DUE_KINDS
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL, STANDBY_POOL, Location, custodian
from marginbound.margin.termination import fixed_close_outs, terminations
from marginbound.policies.validator import (
    ActionValidator,
    DecisionView,
    LenderDues,
)
from marginbound.simulation.obligations import ObligationForm, ObligationKind
from marginbound.simulation.policy import Action, Observation

UNWIND_ORDER: Final = ("T2", "T10", "T5")
"""Order in which pool collateral is unwound, by line identifier; pool lines not named
follow by residual maturity."""
RELEASE_CUSHION: Final = 0.02
"""Excess kept at a location, as a fraction of its requirement, when release is requested."""
AMOUNT_FLOOR: Final = 1e-9
"""Amounts at or below this are not acted on, USD millions."""
_QUANTITY_FLOOR: Final = 1e-12
"""Quantities at or below this are not proposed, line units."""

_DEFICIT_KINDS: Final = (
    ObligationKind.REPO_DEFICIT_CASH,
    ObligationKind.STANDBY_DEFICIT_CASH,
    ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH,
)


class UncommittedForecast(StrEnum):
    """Forecast of tomorrow's rollover of uncommitted funding, not notified at the decision."""

    AS_TODAY = "as_today"
    """The overnight rollover and uncommitted availability notified today hold tomorrow."""
    NO_ROLLOVER = "no_rollover"
    """Declared sensitivity: no uncommitted funding is rolled beyond today; the overnight
    tranche and every incremental borrowing outstanding tomorrow, today's included, are
    due tomorrow."""


class PolicyName(StrEnum):
    """Decision policy, named as in the approximate sizing model."""

    NO_SALES = "no_sales"
    WATERFALL = "waterfall"
    BUFFER = "buffer"
    BORROWED_BUFFER = "borrowed_buffer"

    @property
    def sells(self) -> bool:
        """Whether the policy sells and unwinds."""
        return self is not PolicyName.NO_SALES

    @property
    def restores_buffer(self) -> bool:
        """Whether the policy restores free cash to its opening level."""
        return self in (PolicyName.BUFFER, PolicyName.BORROWED_BUFFER)


def pledge_order(config: FundConfig) -> tuple[str, ...]:
    """Free securities in pledge and sale order: Treasuries by residual maturity, shortest
    first, then the equity line."""
    treasuries = sorted(config.treasuries, key=lambda line: (line.maturity, line.line_id))
    return (*(line.line_id for line in treasuries), config.equity.line_id)


def unwind_order(config: FundConfig) -> tuple[str, ...]:
    """Pool lines in unwind order: those named in ``UNWIND_ORDER``, then the other
    Treasuries by residual maturity."""
    treasuries = pledge_order(config)[:-1]
    named = [line for line in UNWIND_ORDER if line in treasuries]
    return (*named, *(line for line in treasuries if line not in named))


def _round(amount: float, increment: float, direction: RoundingDirection) -> float:
    steps = amount / increment
    if direction is RoundingDirection.UP:
        return math.ceil(steps - 1e-9) * increment
    return math.floor(steps + 1e-9) * increment


def margin_receipts(view: DecisionView) -> float:
    """Variation margin the dealers transfer to the fund at today's cash deadline, called on
    the previous close's values, that is free cash from the next business day.

    For each dealer whose agreement is open (not in default and not terminated), with no
    variation-margin obligation of the fund today, and none overdue (the dealer suspends
    its payments while the fund is overdue to it): the transfer
    ``V - C`` with ``C = R - Q`` (the required balance net of the threshold), made when at
    least the minimum transfer amount, split into the return of margin posted (rounded
    by the return rounding) and a new delivery (rounded by the delivery rounding); a new
    delivery held restricted is not free cash.
    """
    observation = view.observation
    owed = {
        o.counterparty
        for o in (*view.obligations_overdue, *view.obligations_today)
        if o.kind is ObligationKind.VARIATION_MARGIN
    }
    total = 0.0
    for agreement in view.config.agreements:
        dealer = agreement.dealer_id
        if dealer in owed or dealer in view.closed_dealers:
            continue
        terms = agreement.variation_margin
        value = observation.netting_set_values.get(dealer, 0.0)
        required = math.copysign(max(abs(value) - terms.threshold, 0.0), value)
        received = view.balance(Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer))
        posted = view.balance(Account(AccountType.VARIATION_MARGIN_POSTED, dealer))
        transfer = required - (received - posted)
        if transfer <= 0.0 or transfer < terms.minimum_transfer_amount - 1e-12:
            continue
        returned = _round(min(transfer, posted), terms.rounding, terms.return_rounding)
        returned = min(returned, posted)
        delivered = transfer - min(transfer, posted)
        new = _round(delivered, terms.rounding, terms.delivery_rounding) if delivered > 0 else 0.0
        if terms.received_cash_use is ReceivedCashUse.RESTRICTED:
            new = 0.0
        total += returned + new
    return total


def close_out_payments_next(view: DecisionView) -> float:
    """Close-out amounts the fund pays at tomorrow's cash deadline and not yet notified,
    less received margin held restricted that is applied to them.

    * Dealer default valued at today's close (payment on ``t_x + 1`` = tomorrow): the
      negative part of the estate claim, re-marked at the previous close.
    * NAV-decline termination settling tomorrow: the negative part of the amount fixed, or
      of ``V_k + U_k - R_k + Q_k`` at the previous close before the valuation; for a dealer
      that has since defaulted the amount is counted once, as a dealer default.
    """
    tomorrow = view.day + 1
    known = {o.counterparty for o in view.obligations_next if o.kind is ObligationKind.CLOSE_OUT}
    total = 0.0
    for dealer, dates in view.dealer_defaults.items():
        if dealer in known or dates.payment_day != tomorrow:
            continue
        claim = view.balance(Account(AccountType.CLAIM_ON_ESTATE, dealer))
        owed = max(-claim, 0.0) + view.balance(Account(AccountType.CLOSE_OUT_PAYABLE, dealer))
        total += max(owed - view.balance(Account(AccountType.RESTRICTED_CASH, dealer)), 0.0)
    fixed = fixed_close_outs(view.observation.notices)
    for schedule in terminations(view.observation.notices):
        dealer = schedule.dealer
        if dealer in known or dealer in view.dealer_defaults:
            continue
        if schedule.settlement_day != tomorrow:
            continue
        if dealer in fixed:
            amount = fixed[dealer]
        else:
            contract = variation_margin_contract(dealer)
            amount = math.fsum(
                (
                    view.balance(Account(AccountType.DERIVATIVE_RECEIVABLE, dealer)),
                    -view.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer)),
                    view.balance(Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, contract)),
                    -view.balance(Account(AccountType.COLLATERAL_INTEREST_PAYABLE, contract)),
                    -view.balance(Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer)),
                    view.balance(Account(AccountType.VARIATION_MARGIN_POSTED, dealer)),
                )
            )
        restricted = view.balance(Account(AccountType.RESTRICTED_CASH, dealer))
        total += max(max(-amount, 0.0) - restricted, 0.0)
    return total


@dataclass(frozen=True, slots=True)
class Forecast:
    """Tomorrow's known obligations and projected free cash, at today's decision.

    Attributes:
        obligations: Cash obligations known for tomorrow, USD millions.
        lender_dues: Of which principal and interest due to the lender in tomorrow's
            securities window, which unwind proceeds pay.
        coverage_calls: Of which the cash part of projected coverage calls.
        close_out_payments: Of which close-out amounts the fund pays tomorrow.
        projected_cash: Free cash projected for tomorrow before its payments.
        margin_receipts: Of which variation margin received at today's cash deadline.
    """

    obligations: float
    lender_dues: float
    coverage_calls: float
    projected_cash: float
    margin_receipts: float
    close_out_payments: float = 0.0

    @property
    def shortfall(self) -> float:
        """Tomorrow's obligations less its projected free cash, floored at zero."""
        return max(self.obligations - self.projected_cash, 0.0)


class DecisionDraft:
    """Working proposal of one decision: the actions drafted, each accepted by the common
    validator in turn, and the free securities set aside for projected deliveries.

    Args:
        validator: The common validator.
        observation: The observation of the decision.
    """

    def __init__(self, validator: ActionValidator, observation: Observation) -> None:
        self.validator = validator
        self.view = validator.view(observation)
        self.actions: list[Action] = []
        self.reserved: dict[str, float] = {}
        self.elected = 0.0

    @property
    def config(self) -> FundConfig:
        """The fund configuration."""
        return self.view.config

    def propose(self, action: Action) -> bool:
        """Add an action if the validator accepts it after those drafted, in the form the
        validator accepts: clipped to a contractual bound it exceeds by at most the clip
        tolerance."""
        checked = self.validator.check_action(action, self.view)
        if checked.accepted:
            self.actions.append(checked.executed)
        return checked.accepted

    def free(self, line: str) -> float:
        """Free quantity not claimed by a drafted action and not set aside."""
        return max(self.view.available(line, FREE) - self.reserved.get(line, 0.0), 0.0)

    def reserve(self, quantities: Sequence[SecurityQuantity]) -> None:
        """Set free quantities aside for a projected delivery."""
        for item in quantities:
            self.reserved[item.line] = self.reserved.get(item.line, 0.0) + item.quantity

    def candidates(
        self, haircuts: Mapping[str, float], order: Sequence[str], *, equity: bool = True
    ) -> tuple[CollateralLine, ...]:
        """Free eligible lines in order, valued at the previous close."""
        lines: list[CollateralLine] = []
        equity_line = self.view.equity_line
        for line in order:
            if line not in haircuts or (line == equity_line and not equity):
                continue
            quantity = self.free(line)
            if quantity <= _QUANTITY_FLOOR:
                continue
            lines.append(
                CollateralLine(
                    line, quantity, self.view.unit_value(line), haircuts[line], line == equity_line
                )
            )
        return tuple(lines)

    @property
    def cash_due_today(self) -> float:
        """Cash due today after the securities elected."""
        return max(self.view.cash_due_today - self.elected, 0.0)

    @property
    def end_cash(self) -> float:
        """Free cash after today's payments, with the draws drafted; negative when today's
        obligations are not covered."""
        view = self.view
        return (
            view.cash_resources_today
            + view.borrowed_today()
            + view.drawn_today()
            - self.cash_due_today
        )

    def finish(self) -> tuple[Action, ...]:
        """The actions drafted, with the borrowings of the day merged into one; the merged
        proposal is kept only if the validator accepts all of it."""
        borrows = [a for a in self.actions if isinstance(a, Borrow)]
        if len(borrows) < 2:
            return tuple(self.actions)
        collateral: dict[str, float] = {}
        for item in (c for b in borrows for c in b.collateral):
            collateral[item.line] = collateral.get(item.line, 0.0) + item.quantity
        merged = borrow(math.fsum(b.amount for b in borrows), tuple(collateral.items()))
        first = self.actions.index(borrows[0])
        rest = [a for a in self.actions if not isinstance(a, Borrow)]
        proposal = [*rest[:first], merged, *rest[first:]]
        check = self.validator.validate(self.view.observation, proposal)
        if len(check.accepted) == len(proposal):
            return tuple(proposal)
        return tuple(self.actions)


def _delivered(quantities: Sequence[SecurityQuantity], lines: Sequence[CollateralLine]) -> float:
    units = {line.line: line.unit_collateral_value for line in lines}
    return math.fsum(item.quantity * units[item.line] for item in quantities)


class WaterfallPolicy:
    """The waterfall: today's obligations from free cash, then uncommitted borrowing, then
    the standby facility; tomorrow's shortfall raised by selling free Treasuries, unwinding
    pool collateral, then selling equities.

    Args:
        config: The fund configuration.
        validator: The common validator; the contract rules of ``config`` when omitted.
        uncommitted_forecast: Forecast of tomorrow's rollover of uncommitted funding; the
            rollover notified today by default.
    """

    name: ClassVar[PolicyName] = PolicyName.WATERFALL

    def __init__(
        self,
        config: FundConfig,
        validator: ActionValidator | None = None,
        *,
        uncommitted_forecast: UncommittedForecast | str = UncommittedForecast.AS_TODAY,
    ) -> None:
        self.config = config
        self.validator = ActionValidator(config) if validator is None else validator
        self.uncommitted_forecast = UncommittedForecast(uncommitted_forecast)
        self.order = pledge_order(config)
        self.treasury_order = self.order[:-1]
        self.unwinds = unwind_order(config)

    def decide(self, observation: Observation) -> tuple[Action, ...]:
        """Actions proposed for today, in the order to be validated."""
        draft = DecisionDraft(self.validator, observation)
        self.elect(draft)
        self.fund_today(draft)
        if self.name.sells and observation.day < self.config.time.horizon_days:
            self.raise_cash(draft, self.forecast(draft))
        self.release_excess(draft)
        return draft.finish()

    # 1. Elections -----------------------------------------------------------------------

    def elect(self, draft: DecisionDraft) -> None:
        """Meet each coverage deficit called today in free eligible securities as far as
        they allow."""
        view, config = draft.view, draft.config
        for obligation in view.obligations_today:
            if obligation.kind not in _DEFICIT_KINDS:
                continue
            headroom: float | None = None
            location: Location
            if obligation.kind is ObligationKind.REPO_DEFICIT_CASH:
                location = REPO_POOL
                haircuts = repo_haircuts(config, view.repo_haircut)
            elif obligation.kind is ObligationKind.STANDBY_DEFICIT_CASH:
                location = STANDBY_POOL
                haircuts = standby_haircuts(config)
                headroom = _equity_headroom(view.standby_coverage())
            else:
                location = custodian(obligation.counterparty)
                haircuts = independent_amount_haircuts(config, obligation.counterparty)
            lines = draft.candidates(haircuts, self.order)
            value = min(obligation.amount, deliverable_value(lines, equity_headroom=headroom))
            if value <= AMOUNT_FLOOR:
                continue
            quantities = top_up_quantities(value, lines, equity_headroom=headroom)
            if quantities and draft.propose(pledge(location, quantities)):
                draft.elected += min(obligation.amount, _delivered(quantities, lines))

    # 2. Today's obligations -------------------------------------------------------------

    def fund_today(self, draft: DecisionDraft) -> None:
        """Fund today's cash obligations beyond today's cash: borrowing, then the standby."""
        need = -draft.end_cash
        if need > AMOUNT_FLOOR:
            need -= self.borrow(draft, need)
        if need > AMOUNT_FLOOR:
            self.draw(draft, need)

    def borrow(self, draft: DecisionDraft, amount: float) -> float:
        """Borrow up to ``amount`` within the uncommitted capacity, fully collateralised by
        free Treasuries at today's haircut; returns the amount borrowed."""
        view, config = draft.view, draft.config
        if view.availability is None or view.terms(REPO) is None:
            return 0.0
        capacity = uncommitted_capacity(view.availability, view.observation.balances, config)
        room = capacity - view.borrowed_today()
        lines = draft.candidates(repo_haircuts(config, view.repo_haircut), self.treasury_order)
        value = min(amount, room, deliverable_value(lines))
        if value <= AMOUNT_FLOOR:
            return 0.0
        collateral = top_up_quantities(value, lines)
        return value if draft.propose(borrow(value, collateral)) else 0.0

    def draw(self, draft: DecisionDraft, amount: float) -> float:
        """Draw up to ``amount`` on the standby facility within the amount available and
        the collateral free eligible inventory supports; returns the amount drawn.

        With ``T`` and ``E`` the Treasury and equity value after haircut in the pool and
        free, ``K`` the cash margin, ``R`` the amount secured, ``D`` the amount drawn and
        ``s`` the equity share, a draw ``d`` needs ``T + min(E, s (D + d)) + K >= R + d``:
        ``d <= min(T + E + K - R, (T + K - R + s D) / (1 - s))``.
        """
        view, config = draft.view, draft.config
        status = view.standby_status()
        if status is None or not status.in_force:
            return 0.0
        room = status.available - view.drawn_today()
        haircuts = standby_haircuts(config)
        treasuries = draft.candidates(haircuts, self.treasury_order)
        equities = draft.candidates(haircuts, (view.equity_line,))
        pool = view.standby_coverage()
        share = config.standby.equity_max_share_of_drawn
        drawn = view.standby_drawn()
        held_t = pool.treasury_value + deliverable_value(treasuries)
        held_e = pool.equity_value + deliverable_value(equities)
        base = held_t + pool.cash - pool.requirement
        bound = held_t + held_e + pool.cash - pool.requirement
        if share < 1.0:
            bound = min(bound, (base + share * drawn) / (1.0 - share))
        value = min(amount, room, max(bound, 0.0))
        if value <= AMOUNT_FLOOR:
            return 0.0
        cap = share * (drawn + value)
        counted = min(pool.equity_value, cap)
        need = pool.requirement + value - (pool.treasury_value + counted + pool.cash)
        collateral = list(top_up_quantities(max(need, 0.0), treasuries))
        rest = need - _delivered(collateral, treasuries)
        if rest > 0.0:
            collateral.extend(
                top_up_quantities(rest, equities, equity_headroom=max(cap - counted, 0.0))
            )
        return value if draft.propose(draw_standby(value, collateral)) else 0.0

    # 3. Tomorrow ------------------------------------------------------------------------

    def forecast(self, draft: DecisionDraft) -> Forecast:
        """Tomorrow's known obligations and projected free cash; sets aside free securities
        for the coverage calls a notified change implies."""
        view = draft.view
        status = view.standby_status()
        standby_due = status is not None and not status.in_force and view.standby_drawn() > 0.0
        dues = view.lender_dues_next(standby_principal_due=standby_due)
        known = {o.kind for o in view.obligations_next}
        rolled_short = 0.0
        overnight_account = view.overnight_account
        if ObligationKind.OVERNIGHT_REPO not in known and overnight_account is not None:
            rho = self.rollover_forecast(view)
            rolled_short += (1.0 - rho) * max(view.pro_forma_balance(overnight_account), 0.0)
        if ObligationKind.INCREMENTAL_BORROWING not in known:
            kappa = self.availability_forecast(view)
            incremental = view.pro_forma_balance(Account(AccountType.INCREMENTAL_BORROWING))
            rolled_short += (1.0 - kappa) * max(incremental + view.borrowed_today(), 0.0)
        lender = dues.total + rolled_short
        other = math.fsum(
            o.amount
            for o in view.obligations_next
            if o.form is ObligationForm.CASH
            and not (o.kind in LENDER_DUE_KINDS and o.counterparty == view.lender)
        )
        scheduled = self._scheduled_next(view, known)
        calls = self._projected_calls(draft, dues, rolled_short)
        close_outs = close_out_payments_next(view)
        receipts = margin_receipts(view)
        return Forecast(
            obligations=lender + other + scheduled + calls + close_outs,
            lender_dues=lender,
            coverage_calls=calls,
            projected_cash=draft.end_cash + receipts,
            margin_receipts=receipts,
            close_out_payments=close_outs,
        )

    def rollover_forecast(self, view: DecisionView) -> float:
        """Fraction of the overnight tranche assumed rolled tomorrow."""
        if self.uncommitted_forecast is UncommittedForecast.NO_ROLLOVER:
            return 0.0
        return 1.0 if view.rollover is None else view.rollover

    def availability_forecast(self, view: DecisionView) -> float:
        """Fraction of incremental borrowing assumed rolled tomorrow."""
        if self.uncommitted_forecast is UncommittedForecast.NO_ROLLOVER:
            return 0.0
        return 1.0 if view.availability is None else view.availability

    def _scheduled_next(self, view: DecisionView, known: set[ObligationKind]) -> float:
        """Commitment fee and collateral interest falling due tomorrow and not notified."""
        config, n = view.config, view.day + 1
        date = view.date_of(n)
        holidays = config.time.holidays
        total = 0.0
        standby = config.standby
        fee_day = nth_business_day_of_month(
            date.year, date.month, standby.fee_payment_business_day, holidays
        )
        if (
            ObligationKind.COMMITMENT_FEE not in known
            and date >= standby.fee_payment.date
            and date == fee_day
        ):
            accrued = view.pro_forma_balance(
                Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, COMMITMENT_FEE_CONTRACT)
            )
            status = view.standby_status()
            undrawn = 0.0
            if status is not None and status.in_force:
                undrawn = max(status.available - view.drawn_today(), 0.0)
            gap = view.calendar_days_to_next()
            total += accrued + undrawn * standby.commitment_fee_rate * gap / 360.0
        if ObligationKind.COLLATERAL_INTEREST not in known:
            for agreement in config.agreements:
                terms = agreement.variation_margin
                if date < terms.interest_payment.date or date != nth_business_day_of_month(
                    date.year, date.month, terms.interest_payment_business_day, holidays
                ):
                    continue
                dealer = agreement.dealer_id
                if dealer in view.closed_dealers:
                    continue
                payable = view.pro_forma_balance(
                    Account(
                        AccountType.COLLATERAL_INTEREST_PAYABLE, variation_margin_contract(dealer)
                    )
                )
                received = view.balance(Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer))
                total += payable + view.interest_to_next(received, terms.interest_spread)
        return total

    def _projected_calls(
        self, draft: DecisionDraft, dues: LenderDues, rolled_short: float
    ) -> float:
        """Cash part of the coverage calls implied for tomorrow at prior-close marks by a
        notified repo haircut or independent-amount multiplier change; the part free
        eligible securities meet is set aside."""
        view, config = draft.view, draft.config
        n = view.day + 1
        cash = 0.0
        if view.repo_haircut_next != view.repo_haircut:
            haircut = view.repo_haircut_next
            cov = view.repo_coverage(haircut, secured=dues.repo_accrual - dues.repo - rolled_short)
            cash += self._reserve_call(
                draft,
                cov,
                config.repo.call_threshold,
                repo_haircuts(config, haircut),
            )
        for dealer in view.open_dealers:
            if view.notified.ia_multiplier(dealer, n) == view.notified.ia_multiplier(
                dealer, view.day
            ):
                continue
            cov = view.ia_coverage(dealer, requirement=view.ia_requirement(dealer, n))
            cash += self._reserve_call(
                draft,
                cov,
                config.agreement(dealer).independent_amount.call_threshold,
                independent_amount_haircuts(config, dealer),
            )
        return cash

    def _reserve_call(
        self, draft: DecisionDraft, cov: Coverage, threshold: float, haircuts: Mapping[str, float]
    ) -> float:
        if not cov.called(threshold):
            return 0.0
        lines = draft.candidates(haircuts, self.treasury_order)
        quantities = top_up_quantities(cov.deficit, lines)
        draft.reserve(quantities)
        return max(cov.deficit - _delivered(quantities, lines), 0.0)

    def raise_cash(self, draft: DecisionDraft, forecast: Forecast) -> None:
        """Raise tomorrow's shortfall by sales and unwinds."""
        self.sell_in_order(draft, forecast.shortfall, forecast.lender_dues)

    def sell_in_order(self, draft: DecisionDraft, need: float, lender_dues: float) -> float:
        """Raise ``need`` of cash for tomorrow: free Treasuries shortest first, then unwinds
        in unwind order against at most ``lender_dues``, then equities within the daily
        limit; returns what is left unraised."""
        view = draft.view
        for line in self.treasury_order:
            if need <= AMOUNT_FLOOR:
                return 0.0
            unit = view.unit_value(line) * (1.0 - view.treasury_cost_rate)
            quantity = min(need / unit, draft.free(line)) if unit > 0.0 else 0.0
            if quantity > _QUANTITY_FLOOR and draft.propose(Sell(line, quantity)):
                need -= quantity * unit
        target = min(need, lender_dues)
        for line in self.unwinds:
            if target <= AMOUNT_FLOOR:
                break
            unit = view.unit_value(line) * (1.0 - view.treasury_cost_rate)
            if unit <= 0.0:
                continue
            quantity = min(
                target / unit, view.available(line, REPO_POOL), self.unwind_capacity(draft, line)
            )
            if quantity > _QUANTITY_FLOOR and draft.propose(Unwind(line, quantity)):
                target -= quantity * unit
                need -= quantity * unit
        if need > AMOUNT_FLOOR:
            equity = view.equity_line
            unit = view.unit_value(equity) * (1.0 - view.equity_cost_rate)
            room = math.inf
            if view.equity_daily_limit is not None:
                room = max(view.equity_daily_limit - view.equity_sold_today(), 0.0)
            quantity = min(need / unit, draft.free(equity), room) if unit > 0.0 else 0.0
            if quantity > _QUANTITY_FLOOR and draft.propose(Sell(equity, quantity)):
                need -= quantity * unit
        return max(need, 0.0)

    def unwind_capacity(self, draft: DecisionDraft, line: str) -> float:
        """Largest pooled quantity of a line whose unwind keeps the pool covered at the
        settlement day's haircut, after the unwinds drafted: the acceptance test of the
        validator, solved on its piecewise-linear coverage surplus."""
        view = draft.view
        held = view.available(line, REPO_POOL)
        net = view.unwind_net_per_unit(line)
        if held <= _QUANTITY_FLOOR:
            return 0.0
        status = view.standby_status()
        dues = view.lender_dues_next(
            standby_principal_due=status is not None and not status.in_force
        )
        overnight_account = view.overnight_account
        overnight = 0.0 if overnight_account is None else view.pro_forma_balance(overnight_account)
        before = view.unwind_proceeds_accepted()
        applied_before, _ = view.apply_unwind_proceeds(before, dues, overnight)
        haircut = view.repo_haircut_next

        def surplus(quantity: float) -> float:
            applied, _ = view.apply_unwind_proceeds(before + quantity * net, dues, overnight)
            cov = view.repo_coverage(
                haircut, {line: -quantity}, secured=dues.repo_accrual - (applied - applied_before)
            )
            return cov.surplus

        points = [0.0, held]
        if net > 0.0:
            for edge in view.unwind_edges(dues, overnight):
                quantity = (edge - before) / net
                if 0.0 < quantity < held:
                    points.append(quantity)
        points = sorted(set(points))
        values = [surplus(q) for q in points]
        for index in range(len(points) - 1, -1, -1):
            if values[index] >= 0.0:
                if index == len(points) - 1:
                    return points[index]
                right, right_value = points[index + 1], values[index + 1]
                left, left_value = points[index], values[index]
                return left + left_value / (left_value - right_value) * (right - left)
        return 0.0

    # 4. Releases ------------------------------------------------------------------------

    def release_excess(self, draft: DecisionDraft) -> None:
        """Request release of the excess above the cushion at each pool and custodian."""
        view, config = draft.view, draft.config
        n = view.day + 1
        haircut = max(view.repo_haircut, view.repo_haircut_next)
        self._release(draft, REPO_POOL, view.repo_coverage(haircut), repo_haircuts(config, haircut))
        self._release(draft, STANDBY_POOL, view.standby_coverage(), standby_haircuts(config))
        for dealer in view.open_dealers:
            requirement = max(view.ia_requirement(dealer), view.ia_requirement(dealer, n))
            self._release(
                draft,
                custodian(dealer),
                view.ia_coverage(dealer, requirement=requirement),
                independent_amount_haircuts(config, dealer),
            )

    def _release(
        self, draft: DecisionDraft, location: Location, cov: Coverage, haircuts: Mapping[str, float]
    ) -> None:
        view = draft.view
        value = cov.excess - RELEASE_CUSHION * cov.requirement
        if value <= AMOUNT_FLOOR:
            return
        released: dict[str, float] = {}
        equity = view.equity_line
        if cov.equity_cap is not None and cov.equity_value > cov.equity_cap and equity in haircuts:
            unit = view.unit_value(equity) * (1.0 - haircuts[equity])
            if unit > 0.0:
                above = (cov.equity_value - cov.equity_cap) / unit
                released[equity] = min(view.available(equity, location), above)
        cash = 0.0
        valuation = _cash_valuation(draft.config, location)
        if valuation > 0.0:
            cash = max(min(view.cash_held(location), value / valuation), 0.0)
            value -= cash * valuation
        for line in self.order:
            if value <= AMOUNT_FLOOR:
                break
            if line not in haircuts:
                continue
            unit = view.unit_value(line) * (1.0 - haircuts[line])
            held = view.available(line, location) - released.get(line, 0.0)
            if unit <= 0.0 or held <= _QUANTITY_FLOOR:
                continue
            quantity = min(held, value / unit)
            released[line] = released.get(line, 0.0) + quantity
            value -= quantity * unit
        items = tuple((line, q) for line, q in released.items() if q > _QUANTITY_FLOOR)
        if items or cash > AMOUNT_FLOOR:
            draft.propose(release(location, items, cash if cash > AMOUNT_FLOOR else 0.0))


def _cash_valuation(config: FundConfig, location: Location) -> float:
    """Valuation percentage of cash collateral at a pool or custodian."""
    if location == REPO_POOL:
        return config.repo.cash_margin.valuation
    if location == STANDBY_POOL:
        return config.standby.cash_margin.valuation
    assert location.dealer is not None
    return config.agreement(location.dealer).independent_amount.cash_collateral.valuation


def _equity_headroom(cov: Coverage) -> float | None:
    if cov.equity_cap is None:
        return None
    return max(cov.equity_cap - min(cov.equity_value, cov.equity_cap), 0.0)


class NoSalesPolicy(WaterfallPolicy):
    """The waterfall with no sale and no unwind: today's obligations from free cash,
    borrowing and the standby facility only."""

    name: ClassVar[PolicyName] = PolicyName.NO_SALES
