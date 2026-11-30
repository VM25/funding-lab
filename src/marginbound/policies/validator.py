"""Common validator of proposed actions, applied to every policy.

A policy sees only the observation of the decision position. The validator checks the
actions a policy proposes, in the order proposed:

1. against the contract terms, through the rule registered for the action's kind; a rule
   reads the observation and the changes that the actions accepted before it make to the
   collateral and the amounts secured at each pool or custodian;
2. jointly against free cash and the unflagged quantity at each location: the resources
   claimed by an accepted action (``funding.actions.resource_claim``, the claim every
   contract handler states) are added to those of the actions accepted before it, so that
   the same cash or inventory is never used twice.

Each action is accepted, or rejected with its reason. The changes a rule states for an
action are recorded only once the action passes the joint check, as the event engine rolls
back those of an action it rejects there, so that no later validation counts collateral
that will not be delivered, a reduction of the amount secured that will not be made or a
borrowing that will not settle.

``DecisionView`` derives from the observation the quantities the contract terms are
tested on. Pro forma balances are the ledger balances after every cash obligation judged
today is paid, an obligation overdue within its grace period and due for cure today among
them, and after the overnight prepayment of the unwinds settling today; the cash
part of a coverage deficit due today is therefore counted as delivered, and the securities
elected at the decision are counted through the changes recorded. Coverage is valued at the
dirty marks of the previous close (``funding.collateral.close_unit_value``).

An agreement whose dealer is in default (the dealer-default notice) or which has terminated
on NAV decline is closed from the open of that day: no independent amount is pledged to or
released by its dealer, and the view's ``open_dealers`` leave it out.

``contract_rules`` gives the rule of every action kind of the funding vocabulary. A rule
can be replaced, or added for another kind, with ``ActionValidator.with_rules``.

Amounts are USD millions; quantities are line units; rates and haircuts are decimals.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Protocol, runtime_checkable

from marginbound.config.schedule import independent_amount_requirements
from marginbound.config.schema import (
    Commitment,
    CostLevel,
    FundConfig,
    TreasuryLine,
    UnwindApplication,
)
from marginbound.config.timegrid import TimeGrid, grid_from_settings
from marginbound.funding.actions import (
    ACTION_TYPES,
    BORROW,
    DRAW_STANDBY,
    FUNDING_CONDITIONS,
    INCREMENTAL,
    INDEPENDENT_AMOUNT,
    PLEDGE_INDEPENDENT_AMOUNT,
    PLEDGE_REPO,
    PLEDGE_STANDBY,
    REPAY,
    REPAY_STANDBY,
    STANDBY,
    STANDBY_INTEREST_CONTRACT,
    UNWIND,
    Borrow,
    DrawStandby,
    PledgeIndependentAmount,
    PledgeRepo,
    PledgeStandby,
    ReleaseIndependentAmount,
    ReleaseRepo,
    ReleaseStandby,
    Repay,
    RepayStandby,
    SecurityQuantity,
    Sell,
    Substitute,
    Unwind,
    resource_claim,
)
from marginbound.funding.collateral import (
    Coverage,
    cash_collateral,
    close_unit_value,
    coverage,
    forthcoming_deficit_cash,
    held_lines,
    independent_amount_haircuts,
    released_cash,
    released_quantities,
    repo_haircuts,
    repo_secured_amount,
    standby_drawn,
    standby_equity_cap,
    standby_haircuts,
    standby_secured_amount,
    uncommitted_capacity,
    with_changes,
)
from marginbound.funding.regimes import NotifiedFunding, TermMaturity
from marginbound.funding.saleterms import (
    LENDER_DUE_KINDS,
    sale_cost_in_force,
    sale_settlements,
)
from marginbound.funding.unwind import (
    UNWIND_SETTLEMENT_LAG_DAYS,
    allocate_proceeds,
    due_kinds_in_scope,
)
from marginbound.institution.accounts import Account, AccountClass, AccountType
from marginbound.institution.inventory import (
    QUANTITY_TOLERANCE,
    REPO_POOL,
    STANDBY_POOL,
    Location,
    custodian,
)
from marginbound.institution.ledger import NEGATIVE_TOLERANCE
from marginbound.margin.termination import TerminationError, closed_dealers, dealer_defaults
from marginbound.simulation.components import PendingChange, PendingChanges
from marginbound.simulation.errors import ActionError
from marginbound.simulation.obligations import ObligationForm, ObligationKind
from marginbound.simulation.plain import PlainValue
from marginbound.simulation.policy import (
    Action,
    Observation,
    Policy,
    ResourceClaim,
    TermValue,
    Validation,
)

VALIDATION_TOLERANCE: Final = 1e-9
"""Tolerance of a contractual bound or a coverage test in the validator, USD millions."""
CLIP_TOLERANCE: Final = 1e-5
"""Largest excess over a contractual bound by which the validator clips an action to the
bound and accepts it, USD millions or line units; a larger excess is a rejection."""
_CLIP_ROUNDS: Final = 8
"""Rule checks of one action at most: the first and one after each clip."""

_REPO_DUE_KINDS: Final = (
    ObligationKind.OVERNIGHT_REPO,
    ObligationKind.INCREMENTAL_BORROWING,
    ObligationKind.TERM_REPO,
)
_STANDBY_DUE_KINDS: Final = (ObligationKind.STANDBY_INTEREST, ObligationKind.STANDBY_PRINCIPAL)
_REPO_KINDS: Final = frozenset(_REPO_DUE_KINDS)
_STANDBY_KINDS: Final = frozenset(_STANDBY_DUE_KINDS)
_PLEDGE_KINDS: Final = frozenset({PLEDGE_REPO, PLEDGE_STANDBY, PLEDGE_INDEPENDENT_AMOUNT})


# Rule protocol --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Bound:
    """A contractual bound an action exceeds, and the field the validator may clip to it.

    Attributes:
        name: The bound, for example the uncommitted capacity or free cash.
        field: The action's field: ``amount``, ``quantity``, ``cash`` or ``release_cash``,
            or a securities field (``collateral``, ``securities``, ``release``, ``deliver``)
            with ``line``.
        limit: Largest value of the field within the bound.
        line: Security line of a securities field; None otherwise.
    """

    name: str
    field: str
    limit: float
    line: str | None = None


@dataclass(frozen=True, slots=True)
class Clip:
    """An action reduced to a contractual bound by the validator.

    Attributes:
        bound: The bound.
        field: The field clipped.
        line: Security line of a securities field; None otherwise.
        proposed: Value proposed by the policy.
        executed: Value accepted.
    """

    bound: str
    field: str
    line: str | None
    proposed: float
    executed: float

    @property
    def amount(self) -> float:
        """Amount clipped: the proposed value less the value accepted."""
        return self.proposed - self.executed

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "bound": self.bound,
            "field": self.field,
            "line": self.line,
            "proposed": self.proposed,
            "executed": self.executed,
        }


@dataclass(frozen=True, slots=True)
class RuleResult:
    """Outcome of a contract rule for one action.

    Attributes:
        validation: Acceptance with the resources the action uses, or rejection with its
            reason.
        changes: Changes to the collateral or the amount secured at a pool or custodian
            that the accepted action makes, seen by the validations after it.
        bound: For a rejection because the action exceeds a contractual bound, that bound;
            the validator clips the action to it when the excess is within
            ``CLIP_TOLERANCE``.
    """

    validation: Validation
    changes: tuple[PendingChange, ...] = ()
    bound: Bound | None = None

    @classmethod
    def accept(
        cls, claim: ResourceClaim | None = None, changes: Iterable[PendingChange] = ()
    ) -> RuleResult:
        """Acceptance using ``claim`` and making ``changes``."""
        return cls(Validation.accept(claim), tuple(changes))

    @classmethod
    def reject(cls, reason: str) -> RuleResult:
        """Rejection for a stated reason."""
        return cls(Validation.reject(reason))

    @classmethod
    def exceeds(
        cls, reason: str, name: str, field: str, limit: float, line: str | None = None
    ) -> RuleResult:
        """Rejection because a field exceeds a contractual bound, which a clip can meet."""
        return cls(Validation.reject(reason), (), Bound(name, field, limit, line))


@runtime_checkable
class ActionRule(Protocol):
    """Contract-term check of the actions of one kind against the decision view."""

    def check(self, action: Action, view: DecisionView) -> RuleResult:
        """Accept the action with its resources and changes, or reject it with a reason."""
        ...


# Decision view --------------------------------------------------------------------------


def _number(value: TermValue, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ActionError(f"term {name} must be a number, got {value!r}")
    return float(value)


@dataclass(frozen=True, slots=True)
class StandbyStatus:
    """Standby facility terms in force at the decision, from the facility's terms.

    Attributes:
        in_force: Whether the commitment is in force.
        available: Limit less the amount drawn, USD millions.
    """

    in_force: bool
    available: float


@dataclass(frozen=True, slots=True)
class LenderDues:
    """Amounts due to the lender in the securities window of the next business day, as
    known at the decision, USD millions.

    Attributes:
        repo: Overnight, incremental and term principal and interest.
        standby: Standby interest and principal.
        repo_accrual: Interest accruing on repo debt to the next business day.
        standby_accrual: Interest accruing on the standby draw to the next business day.
        by_kind: The amounts by obligation class.
    """

    repo: float
    standby: float
    repo_accrual: float
    standby_accrual: float
    by_kind: Mapping[ObligationKind, float] = field(default_factory=dict)

    @property
    def total(self) -> float:
        """Every amount due to the lender."""
        return self.repo + self.standby

    def in_scope(self, kinds: frozenset[ObligationKind]) -> tuple[float, float]:
        """Repo and incremental dues, and standby dues, of the classes in ``kinds``; every
        due when the amounts by class are not stated."""
        if not self.by_kind:
            return self.repo, self.standby
        repo = math.fsum(a for k, a in self.by_kind.items() if k in kinds and k in _REPO_KINDS)
        standby = math.fsum(
            a for k, a in self.by_kind.items() if k in kinds and k in _STANDBY_KINDS
        )
        return repo, standby


_CONTRACT_ORDER: Final = (
    UnwindApplication.LENDER_DUE_TODAY,
    UnwindApplication.OVERNIGHT_PREPAYMENT,
    UnwindApplication.FREE_CASH,
)
_CONTRACT_SCOPE: Final = frozenset((*_REPO_DUE_KINDS, *_STANDBY_DUE_KINDS))


def apply_unwind_proceeds(
    proceeds: float,
    dues: LenderDues,
    overnight: float,
    *,
    order: Sequence[UnwindApplication] = _CONTRACT_ORDER,
    kinds: frozenset[ObligationKind] = _CONTRACT_SCOPE,
) -> tuple[float, float]:
    """Net unwind proceeds applied in the application order (by default the contract's:
    the dues in scope, repo and incremental before standby, then the overnight prepayment,
    then free cash): ``(repo part with the prepayment, standby part)``, USD millions."""
    repo_due, standby_due = dues.in_scope(kinds)
    allocation = allocate_proceeds(
        max(proceeds, 0.0),
        order,
        repo_dues=max(repo_due, 0.0),
        standby_dues=max(standby_due, 0.0),
        prepayment_room=max(overnight, 0.0),
    )
    return allocation.repo_reduction, allocation.standby_dues


def unwind_edges(
    dues: LenderDues,
    overnight: float,
    *,
    order: Sequence[UnwindApplication] = _CONTRACT_ORDER,
    kinds: frozenset[ObligationKind] = _CONTRACT_SCOPE,
) -> tuple[float, ...]:
    """Cumulative proceeds at which the application of ``apply_unwind_proceeds`` moves to
    its next destination, USD millions; the allocation is linear between them."""
    repo_due, standby_due = dues.in_scope(kinds)
    edges: list[float] = []
    total = 0.0
    for step in order:
        if step is UnwindApplication.LENDER_DUE_TODAY:
            total += max(repo_due, 0.0)
            edges.append(total)
            total += max(standby_due, 0.0)
            edges.append(total)
        elif step is UnwindApplication.OVERNIGHT_PREPAYMENT:
            total += max(overnight, 0.0)
            edges.append(total)
    return tuple(edges)


class DecisionView:
    """The observation of one decision, the quantities derived from it and the claims and
    changes of the actions accepted so far.

    Args:
        observation: The observation at the decision position.
        config: The fund configuration.
        grid: Time grid of the configuration; built from it when omitted.

    Raises:
        ActionError: If a term in force is malformed.
        FundingConditionsError: If a funding notice is malformed.
    """

    def __init__(
        self, observation: Observation, config: FundConfig, grid: TimeGrid | None = None
    ) -> None:
        if not isinstance(observation, Observation):
            raise ActionError(f"expected an Observation, got {observation!r}")
        self.observation = observation
        self.config = config
        self.grid = grid_from_settings(config.time) if grid is None else grid
        self.day = observation.day
        self.lender = config.repo.lender_id
        self.notified = NotifiedFunding.from_notices(observation.notices, config, self.day)
        funding = observation.terms.get(FUNDING_CONDITIONS, {})
        haircut = _number(funding.get("repo_haircut"), "repo_haircut")
        self.repo_haircut = self.notified.repo_haircut(self.day) if haircut is None else haircut
        haircut_next = _number(funding.get("repo_haircut_next_day"), "repo_haircut_next_day")
        self.repo_haircut_next = (
            self.notified.repo_haircut(self.day + 1) if haircut_next is None else haircut_next
        )
        self.availability = self.notified.uncommitted_availability()
        self.rollover = self.notified.overnight_rollover()
        normal = sale_cost_in_force(config.sales, CostLevel.NORMAL)
        treasury = _number(funding.get("treasury_cost_rate"), "treasury_cost_rate")
        equity = _number(funding.get("equity_cost_rate"), "equity_cost_rate")
        self.treasury_cost_rate = normal.treasury_rate if treasury is None else treasury
        self.equity_cost_rate = normal.equity_rate if equity is None else equity
        self.equity_daily_limit = _number(funding.get("equity_daily_limit"), "equity_daily_limit")
        self.equity_line = config.equity.line_id
        self.treasury_lines: Mapping[str, TreasuryLine] = MappingProxyType(
            {line.line_id: line for line in config.treasuries}
        )
        self.dealers = tuple(agreement.dealer_id for agreement in config.agreements)
        try:
            self.closed_dealers = closed_dealers(observation.notices, self.day)
            self.dealer_defaults = MappingProxyType(
                {
                    dealer: dates
                    for dealer, dates in dealer_defaults(observation.notices).items()
                    if dates.default_day <= self.day
                }
            )
        except TerminationError as error:
            raise ActionError(str(error)) from error
        self.open_dealers = tuple(d for d in self.dealers if d not in self.closed_dealers)
        self.unwind_order: tuple[UnwindApplication, ...] = tuple(
            config.repo.unwind_application_order
        )
        self.unwind_scope = due_kinds_in_scope(config)
        self.obligations_today = tuple(
            o for o in observation.obligations_outstanding if o.day == self.day
        )
        self.obligations_overdue = tuple(
            o for o in observation.obligations_outstanding if o.day < self.day
        )
        self.obligations_next = tuple(
            o for o in observation.obligations_outstanding if o.day == self.day + 1
        )
        self._released_at: dict[Location, tuple[Mapping[str, float], float]] = {}
        self._derive_today()
        self.pending = PendingChanges()
        self.accepted: list[Action] = []
        self.cash_claimed = 0.0
        self.quantity_claimed: dict[tuple[str, Location], float] = {}

    # Derived once -----------------------------------------------------------------------

    def _derive_today(self) -> None:
        observation = self.observation
        balances = dict(observation.balances)
        cash_due: list[float] = []
        for obligation in (*self.obligations_overdue, *self.obligations_today):
            if obligation.form is not ObligationForm.CASH:
                continue
            cash_due.append(obligation.amount)
            for leg in obligation.settlement:
                sign = 1.0 if leg.debit.account_class is AccountClass.ASSET else -1.0
                balances[leg.debit] = balances.get(leg.debit, 0.0) + sign * leg.amount
            for transfer in obligation.transfers:
                for account, side in ((transfer.debit, 1.0), (transfer.credit, -1.0)):
                    sign = side if account.account_class is AccountClass.ASSET else -side
                    balances[account] = balances.get(account, 0.0) + sign * transfer.amount
        settling = sale_settlements(observation.notices, self.day)
        self.sales_net_today = math.fsum(s.net for s in settling if not s.unwind)
        self.unwind_net_today = math.fsum(s.net for s in settling if s.unwind)
        self.lender_dues_today = math.fsum(
            o.amount
            for o in self.obligations_today
            if o.kind in LENDER_DUE_KINDS and o.counterparty == self.lender
        )
        repo_due = math.fsum(
            o.amount
            for o in self.obligations_today
            if o.kind in self.unwind_scope
            and o.kind in _REPO_KINDS
            and o.counterparty == self.lender
        )
        standby_due = math.fsum(
            o.amount
            for o in self.obligations_today
            if o.kind in self.unwind_scope
            and o.kind in _STANDBY_KINDS
            and o.counterparty == self.lender
        )
        overnight = self.overnight_account
        room = 0.0 if overnight is None else max(balances.get(overnight, 0.0), 0.0)
        allocation = allocate_proceeds(
            max(self.unwind_net_today, 0.0),
            self.unwind_order,
            repo_dues=repo_due,
            standby_dues=standby_due,
            prepayment_room=room,
        )
        covered = allocation.repo_dues + allocation.standby_dues
        prepay = allocation.prepayment
        if overnight is not None:
            balances[overnight] = balances.get(overnight, 0.0) - prepay
        self.unwind_covered_today = covered
        self.unwind_prepayment_today = prepay
        self.unwind_free_today = allocation.free_cash
        self.cash_due_today = max(math.fsum(cash_due) - covered, 0.0)
        self.cash_resources_today = (
            observation.free_cash + self.sales_net_today + self.unwind_free_today
        )
        self.pro_forma: Mapping[Account, float] = MappingProxyType(balances)

    @property
    def overnight_account(self) -> Account | None:
        """Principal account of the first uncommitted repo tranche, if any."""
        for tranche in self.config.repo.tranches:
            if tranche.commitment is Commitment.UNCOMMITTED:
                return Account(AccountType.REPO_PRINCIPAL, tranche.tranche_id)
        return None

    def date_of(self, day: int) -> dt.date:
        """Calendar date of a grid day."""
        return self.grid.date_of(day)

    def terms(self, component: str) -> Mapping[str, TermValue] | None:
        """Terms in force of a component; None when the component exposes none."""
        return self.observation.terms.get(component)

    def standby_status(self) -> StandbyStatus | None:
        """Standby terms in force; None when the facility exposes no terms.

        Raises:
            ActionError: If the terms are malformed.
        """
        terms = self.terms(STANDBY)
        if terms is None:
            return None
        in_force = terms.get("commitment_in_force")
        available = _number(terms.get("available"), "standby available")
        if not isinstance(in_force, bool) or available is None:
            raise ActionError("standby terms state commitment_in_force and available")
        return StandbyStatus(in_force, max(available, 0.0))

    # Balances ---------------------------------------------------------------------------

    def balance(self, account: Account) -> float:
        """Ledger balance at the decision, natural sign."""
        return self.observation.balances.get(account, 0.0)

    def pro_forma_balance(self, account: Account) -> float:
        """Balance after today's cash obligations and today's overnight prepayment."""
        return self.pro_forma.get(account, 0.0)

    def repo_secured(self) -> float:
        """Repo principal and accrued interest, pro forma, with the changes recorded."""
        return repo_secured_amount(self.pro_forma, self.config) + self.pending.secured(REPO_POOL)

    def standby_drawn(self) -> float:
        """Standby amount drawn, pro forma, with the draws and repayments recorded."""
        change = math.fsum(
            c.secured
            for c in self.pending.at(STANDBY_POOL)
            if c.kind in (DRAW_STANDBY, REPAY_STANDBY)
        )
        return max(standby_drawn(self.pro_forma) + change, 0.0)

    def standby_secured(self) -> float:
        """Standby drawn amount and accrued interest, pro forma, with the changes recorded."""
        return standby_secured_amount(self.pro_forma) + self.pending.secured(STANDBY_POOL)

    def borrowed_today(self) -> float:
        """Incremental borrowing accepted at this decision."""
        return math.fsum(c.secured for c in self.pending.at(REPO_POOL) if c.kind == BORROW)

    def drawn_today(self) -> float:
        """Standby draws accepted at this decision."""
        return math.fsum(c.secured for c in self.pending.at(STANDBY_POOL) if c.kind == DRAW_STANDBY)

    def _released(self, location: Location) -> tuple[Mapping[str, float], float]:
        if location not in self._released_at:
            notices = self.observation.notices
            self._released_at[location] = (
                MappingProxyType(released_quantities(notices, location, self.day)),
                released_cash(notices, location, self.day),
            )
        return self._released_at[location]

    def released_cash(self, location: Location) -> float:
        """Cash released at a location on an earlier day and not yet paid, which no longer
        counts as collateral there, USD millions."""
        return self._released(location)[1]

    def released_quantities(self, location: Location) -> Mapping[str, float]:
        """Quantities released at a location on an earlier day and still held there, which
        no longer count as collateral there, line units."""
        return self._released(location)[0]

    def cash_held(self, location: Location) -> float:
        """Cash collateral held at a location now, net of cash released and not yet paid,
        with the changes recorded."""
        return (
            cash_collateral(self.observation.balances, location)
            - self.released_cash(location)
            + self.pending.cash(location)
            + self.elected(location)
        )

    def deficit_cash_due(self, location: Location) -> float:
        """Cash obligation of the coverage deficit called today at a location, as notified
        before the decision, USD millions; zero when none is called."""
        due: list[float] = []
        for obligation in self.obligations_today:
            if obligation.kind is ObligationKind.REPO_DEFICIT_CASH:
                where = REPO_POOL
            elif obligation.kind is ObligationKind.STANDBY_DEFICIT_CASH:
                where = STANDBY_POOL
            elif obligation.kind is ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH:
                where = custodian(obligation.counterparty)
            else:
                continue
            if where == location:
                due.append(obligation.amount)
        return math.fsum(due)

    def elected(self, location: Location) -> float:
        """Value of the securities pledged at this decision as the election against today's
        deficit at a location, USD millions after haircut.

        The pro forma balances count the whole cash obligation of the deficit as cash
        collateral delivered; an election replaces that much of it, so each election is
        recorded as a reduction of the cash held pro forma.
        """
        return -math.fsum(
            change.quantity
            for change in self.pending.at(location)
            if change.line is None and change.kind in _PLEDGE_KINDS
        )

    # Inventory --------------------------------------------------------------------------

    def unflagged(self, line: str, location: Location) -> float:
        """Quantity at a location not flagged as sold and not released."""
        held = self.observation.inventory.get((line, location), 0.0)
        held -= self.released_quantities(location).get(line, 0.0)
        if location.is_pool:
            held -= math.fsum(
                quantity
                for (flag_line, pool, _), quantity in self.observation.sold_flags.items()
                if flag_line == line and pool == location
            )
        return max(held, 0.0)

    def available(self, line: str, location: Location) -> float:
        """Unflagged quantity at a location not claimed by an accepted action."""
        claimed = self.quantity_claimed.get((line, location), 0.0)
        return max(self.unflagged(line, location) - claimed, 0.0)

    @property
    def free_cash_available(self) -> float:
        """Free cash at the decision not claimed by an accepted action."""
        return self.observation.free_cash - self.cash_claimed

    def unit_value(self, line: str) -> float:
        """Dirty value of one unit at the previous close."""
        return close_unit_value(self.observation.line_marks[line])

    def equity_sold_today(self) -> float:
        """Equity quantity accepted for sale at this decision."""
        return math.fsum(
            a.quantity for a in self.accepted if isinstance(a, Sell) and a.line == self.equity_line
        )

    # Coverage ---------------------------------------------------------------------------

    def _quantities(
        self, location: Location, extra: Mapping[str, float] | None
    ) -> dict[str, float]:
        changes = dict(self.pending.quantities(location))
        for line, released in self.released_quantities(location).items():
            changes[line] = changes.get(line, 0.0) - released
        for line, change in (extra or {}).items():
            changes[line] = changes.get(line, 0.0) + change
        return changes

    def repo_coverage(
        self,
        haircut: float,
        changes: Mapping[str, float] | None = None,
        *,
        secured: float = 0.0,
        cash: float = 0.0,
    ) -> Coverage:
        """Repo pool coverage at a haircut: the pool held with the changes recorded and
        ``changes``, the pro forma cash margin, against the pro forma amount secured plus
        ``secured``."""
        haircuts = repo_haircuts(self.config, haircut)
        obs = self.observation
        lines = held_lines(obs.inventory, obs.sold_flags, obs.line_marks, REPO_POOL, haircuts)
        lines = with_changes(lines, self._quantities(REPO_POOL, changes), obs.line_marks, haircuts)
        held_cash = (
            cash_collateral(self.pro_forma, REPO_POOL)
            - self.released_cash(REPO_POOL)
            + self.pending.cash(REPO_POOL)
        )
        return coverage(
            lines,
            max(self.repo_secured() + secured, 0.0),
            cash=max(held_cash + cash, 0.0),
            cash_valuation=self.config.repo.cash_margin.valuation,
        )

    def standby_coverage(
        self,
        changes: Mapping[str, float] | None = None,
        *,
        secured: float = 0.0,
        drawn: float = 0.0,
        cash: float = 0.0,
    ) -> Coverage:
        """Standby pool coverage at the facility haircuts, equity capped at its share of the
        amount drawn (excluding interest), with the changes recorded and those given."""
        haircuts = standby_haircuts(self.config)
        obs = self.observation
        equity = self.equity_line
        lines = held_lines(
            obs.inventory,
            obs.sold_flags,
            obs.line_marks,
            STANDBY_POOL,
            haircuts,
            equity_line=equity,
        )
        lines = with_changes(
            lines,
            self._quantities(STANDBY_POOL, changes),
            obs.line_marks,
            haircuts,
            equity_line=equity,
        )
        held_cash = (
            cash_collateral(self.pro_forma, STANDBY_POOL)
            - self.released_cash(STANDBY_POOL)
            + self.pending.cash(STANDBY_POOL)
        )
        cap = standby_equity_cap(
            max(self.standby_drawn() + drawn, 0.0), self.config.standby.equity_max_share_of_drawn
        )
        return coverage(
            lines,
            max(self.standby_secured() + secured, 0.0),
            cash=max(held_cash + cash, 0.0),
            cash_valuation=self.config.standby.cash_margin.valuation,
            equity_cap=cap,
        )

    def ia_haircuts(self, dealer: str) -> Mapping[str, float]:
        """Haircuts of the Treasuries eligible as independent amount for a dealer.

        Raises:
            ActionError: If the dealer has no agreement.
        """
        try:
            return independent_amount_haircuts(self.config, dealer)
        except KeyError:
            raise ActionError(f"no agreement with {dealer!r}") from None

    def ia_requirement(self, dealer: str, day: int | None = None) -> float:
        """Independent amount required from a dealer on a day (today by default): the
        requirement in force when the margin terms state it, else the schedule times the
        multiplier notified for that day."""
        target = self.day if day is None else day
        if target == self.day:
            terms = self.terms(INDEPENDENT_AMOUNT) or {}
            stated = _number(terms.get(f"requirement.{dealer}"), f"requirement.{dealer}")
            if stated is not None:
                return stated
        multiplier = self.notified.ia_multiplier(dealer, target)
        for requirement in independent_amount_requirements(self.config, multiplier):
            if requirement.dealer_id == dealer:
                return requirement.requirement
        raise ActionError(f"no agreement with {dealer!r}")

    def ia_coverage(
        self,
        dealer: str,
        changes: Mapping[str, float] | None = None,
        *,
        requirement: float | None = None,
        cash: float = 0.0,
    ) -> Coverage:
        """Independent-amount coverage at a dealer's custodian: Treasuries at their
        valuation percentages and cash, with the changes recorded and those given."""
        location = custodian(dealer)
        haircuts = self.ia_haircuts(dealer)
        obs = self.observation
        lines = held_lines(obs.inventory, obs.sold_flags, obs.line_marks, location, haircuts)
        lines = with_changes(lines, self._quantities(location, changes), obs.line_marks, haircuts)
        held_cash = (
            cash_collateral(self.pro_forma, location)
            - self.released_cash(location)
            + self.pending.cash(location)
        )
        terms = self.config.agreement(dealer).independent_amount
        required = self.ia_requirement(dealer) if requirement is None else requirement
        return coverage(
            lines,
            max(required + self.pending.secured(location), 0.0),
            cash=max(held_cash + cash, 0.0),
            cash_valuation=terms.cash_valuation,
        )

    # Next business day ------------------------------------------------------------------

    def calendar_days_to_next(self) -> int:
        """Calendar days from today to the next grid day."""
        return (self.date_of(self.day + 1) - self.date_of(self.day)).days

    def term_maturity_on(self, tranche_id: str, day: int) -> TermMaturity | None:
        """The maturity of a term tranche falling on ``day``, as known at the decision.

        The first maturity is the configured one; a maturity notified as renewed is
        followed by its renewal maturity; a maturity not yet notified is assumed renewed
        for the contractual renewal term, and is returned as renewed with notice day zero.
        None when the tranche has no maturity on that day.
        """
        tranche = next(t for t in self.config.repo.tranches if t.tranche_id == tranche_id)
        if tranche.maturity is None:
            return None
        maturity = tranche.maturity.day
        while maturity <= day:
            notice = self.notified.renewal(tranche_id, maturity)
            if maturity == day:
                if notice is not None:
                    return notice
                return TermMaturity(
                    tranche_id, maturity, 0, True, maturity + self.config.repo.renewal_term_days
                )
            if notice is not None and not notice.renewed:
                return None
            if notice is not None and notice.renewal_maturity_day is not None:
                maturity = notice.renewal_maturity_day
            else:
                maturity += self.config.repo.renewal_term_days
        return None

    def tranche_spread(self, tranche_id: str, through_day: int) -> float:
        """Spread of a tranche on the interest accruing to ``through_day``: the renewal
        spread once its first maturity has passed (a tranche not renewed then has no
        principal left)."""
        tranche = next(t for t in self.config.repo.tranches if t.tranche_id == tranche_id)
        if tranche.maturity is None:
            return tranche.spread
        maturity = tranche.maturity.day
        if maturity < through_day:
            return self.config.repo.renewal_spread
        return tranche.spread

    def interest_to_next(self, balance: float, spread: float) -> float:
        """ACT/360 interest on a balance from today to the next grid day at the previous
        close's overnight rate plus the spread."""
        if balance <= 0.0:
            return 0.0
        rate = self.observation.prior_close.overnight_rate + spread
        return balance * rate * self.calendar_days_to_next() / 360.0

    def lender_dues_next(self, *, standby_principal_due: bool) -> LenderDues:
        """Principal and interest due to the lender in the next business day's securities
        window, as known at the decision.

        Obligations already notified for that day are taken at their amounts. Otherwise:
        interest accrued and accruing to that day on every tranche, incremental borrowing
        and the standby draw; term principal maturing that day when the renewal notice says
        it is not renewed; standby principal when ``standby_principal_due``. Principal not
        notified as not rolled is assumed to roll.
        """
        config, n = self.config, self.day + 1
        known: dict[ObligationKind, float] = {}
        for obligation in self.obligations_next:
            if obligation.kind in LENDER_DUE_KINDS and obligation.counterparty == self.lender:
                known[obligation.kind] = known.get(obligation.kind, 0.0) + obligation.amount
        accrued = AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE
        repo_accrual = 0.0
        overnight = term = 0.0
        for tranche in config.repo.tranches:
            principal = self.pro_forma_balance(
                Account(AccountType.REPO_PRINCIPAL, tranche.tranche_id)
            )
            interest_due = self.pro_forma_balance(Account(accrued, tranche.tranche_id))
            accrual = self.interest_to_next(principal, self.tranche_spread(tranche.tranche_id, n))
            repo_accrual += accrual
            if tranche.commitment is Commitment.UNCOMMITTED:
                overnight += interest_due + accrual
                continue
            maturity = self.term_maturity_on(tranche.tranche_id, n)
            if maturity is None:
                continue
            term += interest_due + accrual + (0.0 if maturity.renewed else principal)
        incremental = self.pro_forma_balance(Account(AccountType.INCREMENTAL_BORROWING))
        incremental += self.borrowed_today()
        incremental_accrual = self.interest_to_next(incremental, config.uncommitted.spread)
        repo_accrual += incremental_accrual
        incremental_due = (
            self.pro_forma_balance(Account(accrued, INCREMENTAL)) + incremental_accrual
        )
        drawn = self.standby_drawn()
        standby_accrual = self.interest_to_next(drawn, config.standby.drawn_spread)
        standby_interest = (
            self.pro_forma_balance(Account(accrued, STANDBY_INTEREST_CONTRACT)) + standby_accrual
        )
        estimates = {
            ObligationKind.OVERNIGHT_REPO: overnight,
            ObligationKind.INCREMENTAL_BORROWING: incremental_due,
            ObligationKind.TERM_REPO: term,
            ObligationKind.STANDBY_INTEREST: standby_interest,
            ObligationKind.STANDBY_PRINCIPAL: drawn if standby_principal_due else 0.0,
        }
        amounts = {kind: known.get(kind, estimate) for kind, estimate in estimates.items()}
        return LenderDues(
            repo=math.fsum(amounts[kind] for kind in _REPO_DUE_KINDS),
            standby=math.fsum(amounts[kind] for kind in _STANDBY_DUE_KINDS),
            repo_accrual=repo_accrual,
            standby_accrual=standby_accrual,
            by_kind=MappingProxyType(amounts),
        )

    def apply_unwind_proceeds(
        self, proceeds: float, dues: LenderDues, overnight: float
    ) -> tuple[float, float]:
        """``apply_unwind_proceeds`` in the configured application order and scope."""
        return apply_unwind_proceeds(
            proceeds, dues, overnight, order=self.unwind_order, kinds=self.unwind_scope
        )

    def unwind_edges(self, dues: LenderDues, overnight: float) -> tuple[float, ...]:
        """``unwind_edges`` in the configured application order and scope."""
        return unwind_edges(dues, overnight, order=self.unwind_order, kinds=self.unwind_scope)

    def coupon_per_unit(self, line: str) -> float:
        """Coupon of one unit of a note, estimated from the accrued interest of the previous
        close's mark over the elapsed share of its coupon period (actual/actual); zero for
        the equity line or when no interest has accrued."""
        config_line = self.treasury_lines.get(line)
        if config_line is None:
            return 0.0
        mark_date = self.observation.prior_close.date
        dates = _coupon_dates(config_line, mark_date)
        last = max((d for d in dates if d <= mark_date), default=None)
        following = min((d for d in dates if d > mark_date), default=None)
        if last is None or following is None:
            return 0.0
        elapsed = (mark_date - last).days
        if elapsed <= 0:
            return 0.0
        accrued = self.observation.line_marks[line].accrued_per_unit
        return max(accrued, 0.0) * (following - last).days / elapsed

    def retained_coupon_per_unit(self, line: str, settlement_day: int) -> float:
        """Coupons kept by the fund on one unit sold for settlement on a day: those whose
        unadjusted date is after the previous close and on or before the settlement date."""
        config_line = self.treasury_lines.get(line)
        if config_line is None:
            return 0.0
        mark_date = self.observation.prior_close.date
        settle = self.date_of(settlement_day)
        count = sum(1 for d in _coupon_dates(config_line, mark_date) if mark_date < d <= settle)
        return count * self.coupon_per_unit(line) if count else 0.0

    def unwind_net_per_unit(self, line: str) -> float:
        """Net sale proceeds of one pooled unit settling on the unwind settlement day, the
        next business day, at the previous close and the Treasury cost in force, excluding
        retained coupons."""
        settlement = self.day + self.config.repo.unwind_settlement_lag_days
        gross = self.unit_value(line) - self.retained_coupon_per_unit(line, settlement)
        return max(gross, 0.0) * (1.0 - self.treasury_cost_rate)

    def unwind_proceeds_accepted(self) -> float:
        """Net proceeds of the unwinds accepted at this decision."""
        return math.fsum(
            a.quantity * self.unwind_net_per_unit(a.line)
            for a in self.accepted
            if isinstance(a, Unwind)
        )

    # Recording --------------------------------------------------------------------------

    def record(self, action: Action, claim: ResourceClaim) -> None:
        """Record an accepted action and the resources it claims."""
        self.accepted.append(action)
        self.cash_claimed += claim.cash
        for line, location, quantity in claim.securities:
            key = (line, location)
            self.quantity_claimed[key] = self.quantity_claimed.get(key, 0.0) + quantity


def _coupon_dates(line: TreasuryLine, around: dt.date) -> list[dt.date]:
    """Unadjusted coupon dates of a note in the years around a date, up to maturity."""
    dates: list[dt.date] = []
    for year in range(around.year - 1, around.year + 2):
        for month, day in line.coupon_month_pairs:
            try:
                date = dt.date(year, month, day)
            except ValueError:
                continue
            if date <= line.maturity:
                dates.append(date)
    return sorted(dates)


# Contract rules -------------------------------------------------------------------------


def _quantity_map(items: Sequence[SecurityQuantity], sign: float = 1.0) -> dict[str, float]:
    return {item.line: sign * item.quantity for item in items}


def _merge(*maps: Mapping[str, float]) -> dict[str, float]:
    merged: dict[str, float] = {}
    for mapping in maps:
        for line, change in mapping.items():
            merged[line] = merged.get(line, 0.0) + change
    return merged


def _changes(
    kind: str,
    location: Location,
    quantities: Mapping[str, float],
    *,
    cash: float = 0.0,
    secured: float = 0.0,
    contract: str | None = None,
) -> list[PendingChange]:
    changes = [PendingChange(kind, location, line, q) for line, q in quantities.items() if q]
    if cash or secured:
        changes.append(PendingChange(kind, location, None, cash, secured, contract))
    return changes


def _election(
    kind: str, location: Location, view: DecisionView, before: Coverage, after: Coverage
) -> list[PendingChange]:
    """The election a pledge makes on a day a deficit is called at its location: the cash
    part still forthcoming is reduced by the value pledged, at most to zero."""
    due = view.deficit_cash_due(location)
    if due <= 0.0:
        return []
    remaining = forthcoming_deficit_cash(due, view.elected(location))
    credit = min(max(after.collateral - before.collateral, 0.0), remaining)
    return [PendingChange(kind, location, None, -credit)] if credit > 0.0 else []


def _ineligible(items: Sequence[SecurityQuantity], haircuts: Mapping[str, float]) -> str | None:
    for item in items:
        if item.line not in haircuts:
            return item.line
    return None


def _not_held(
    view: DecisionView, items: Sequence[SecurityQuantity], location: Location, field: str
) -> RuleResult | None:
    """Rejection when a quantity taken from a location exceeds its unflagged quantity not
    claimed by the actions accepted before, with the bound of ``field``; None when every
    quantity is held."""
    for item in items:
        held = view.available(item.line, location)
        if item.quantity > held + QUANTITY_TOLERANCE:
            return RuleResult.exceeds(
                f"{item.quantity!r} of {item.line} is taken from {location.label()}, where "
                f"{held!r} is held unflagged and unclaimed",
                f"{location.label()} holding",
                field,
                held,
                item.line,
            )
    return None


_SECURITIES_FIELDS: Final = frozenset({"collateral", "securities", "release", "deliver"})


def _claim_field(action: Action, location: Location) -> str | None:
    """Field of an action that holds the quantity it claims at a location."""
    match action:
        case Sell() | Unwind():
            return "quantity"
        case Borrow() | DrawStandby():
            return "collateral"
        case PledgeRepo() | PledgeStandby() | PledgeIndependentAmount():
            return "securities"
        case ReleaseRepo() | ReleaseStandby() | ReleaseIndependentAmount():
            return "securities"
        case Repay() | RepayStandby():
            return "release"
        case Substitute():
            return "release" if location == REPO_POOL else "deliver"
    return None


def _field_value(action: Action, bound: Bound) -> float | None:
    """Value of the field a bound names; None when the action has no such field."""
    if bound.field in _SECURITIES_FIELDS:
        items = getattr(action, bound.field, None)
        if not isinstance(items, tuple):
            return None
        return math.fsum(item.quantity for item in items if item.line == bound.line)
    value = getattr(action, bound.field, None)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _with_value(action: Action, bound: Bound, value: float) -> Action:
    """The action with the bound's field set to ``value``."""
    if bound.field not in _SECURITIES_FIELDS:
        return dataclasses.replace(action, **{bound.field: value})
    items: tuple[SecurityQuantity, ...] = getattr(action, bound.field)
    total = math.fsum(item.quantity for item in items if item.line == bound.line)
    cut = total - value
    revised: list[SecurityQuantity] = []
    for item in reversed(items):
        if item.line == bound.line and cut > 0.0:
            take = min(cut, item.quantity)
            cut -= take
            if item.quantity - take > 0.0:
                revised.append(SecurityQuantity(item.line, item.quantity - take))
            continue
        revised.append(item)
    return dataclasses.replace(action, **{bound.field: tuple(reversed(revised))})


def _clipped(proposed: Action, current: Action, bound: Bound) -> tuple[Action, Clip] | None:
    """The current form of an action clipped to a bound, with the clip; None when no clip is
    made: the field cannot be clipped, the bound leaves no positive value, or the total
    reduction of the field from the proposal would exceed ``CLIP_TOLERANCE``."""
    original = _field_value(proposed, bound)
    value = _field_value(current, bound)
    if original is None or value is None:
        return None
    limit = bound.limit
    if not (math.isfinite(limit) and 0.0 < limit < value) or original - limit > CLIP_TOLERANCE:
        return None
    try:
        clipped = _with_value(current, bound, limit)
    except (ActionError, TypeError, ValueError):
        return None
    return clipped, Clip(bound.name, bound.field, bound.line, original, limit)


def _closed_agreement(view: DecisionView, dealer: str) -> str | None:
    """Reason no independent amount moves with a dealer today, or None."""
    if dealer in view.dealer_defaults:
        return f"{dealer} is in default"
    if dealer in view.closed_dealers:
        return f"the agreement with {dealer} has terminated"
    return None


def _covered(cov: Coverage) -> bool:
    return cov.surplus >= -VALIDATION_TOLERANCE


def _short(cov: Coverage) -> str:
    return f"{cov.collateral!r} of collateral against {cov.requirement!r}"


class ContractRules:
    """Contract-term checks of every action kind of the funding vocabulary.

    * borrow: uncommitted availability notified today; amount within ``kappa`` times the
      headroom under the lender cap, less borrowing already accepted; Treasuries only; the
      repo pool, with the collateral delivered, covers the amount secured with the new
      borrowing at today's haircut;
    * repay: the uncommitted tranche or incremental borrowing, at most the principal
      outstanding after today's payments; any release keeps the pool covered;
    * draw_standby: commitment in force; within the amount available; eligible collateral;
      the standby pool covers the drawn amount with the draw, equity at most its share;
    * repay_standby: at most the amount drawn after today's payments; any release keeps the
      pool covered;
    * pledges: eligible securities at the location;
    * releases: the location stays covered at today's terms;
    * substitute: allowed by the repo terms; Treasuries in; the pool stays covered;
    * sell: a security line of the fund; equity within the daily sale limit in force;
    * unwind: allowed by the repo terms; a pooled Treasury settling on the next business
      day; the pool covers, at the haircut notified for the settlement day, the amount
      secured after removing the security and applying its net proceeds (ex-coupon, at the
      previous close and today's cost) in the configured application order: to the amounts
      known to be due to the lender on the settlement day under the obligations in scope,
      to the overnight prepayment, and to free cash.

    Every accepted action claims ``resource_claim(action)``.
    """

    def __init__(self, config: FundConfig) -> None:
        self.config = config
        self._checks: dict[str, Callable[[Action, DecisionView], RuleResult]] = {
            "borrow": self._borrow,
            "repay": self._repay,
            "draw_standby": self._draw_standby,
            "repay_standby": self._repay_standby,
            "pledge_repo": self._pledge_repo,
            "pledge_standby": self._pledge_standby,
            "pledge_independent_amount": self._pledge_independent_amount,
            "release_repo": self._release_repo,
            "release_standby": self._release_standby,
            "release_independent_amount": self._release_independent_amount,
            "substitute": self._substitute,
            "sell": self._sell,
            "unwind": self._unwind,
        }

    def rules(self) -> dict[str, ActionRule]:
        """The rule of every action kind of the vocabulary."""
        return {kind: _KindRule(kind, check) for kind, check in self._checks.items()}

    # Repo -------------------------------------------------------------------------------

    def _borrow(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, Borrow):
            return RuleResult.reject("not a borrow action")
        if view.availability is None:
            return RuleResult.reject("uncommitted availability has not been notified today")
        capacity = uncommitted_capacity(view.availability, view.observation.balances, self.config)
        room = capacity - view.borrowed_today()
        if action.amount > room + VALIDATION_TOLERANCE:
            return RuleResult.exceeds(
                f"borrowing {action.amount!r} exceeds the uncommitted capacity {room!r}",
                "uncommitted capacity",
                "amount",
                room,
            )
        haircuts = repo_haircuts(self.config, view.repo_haircut)
        line = _ineligible(action.collateral, haircuts)
        if line is not None:
            return RuleResult.reject(f"{line} is not eligible for the repo pool")
        delivered = _quantity_map(action.collateral)
        cov = view.repo_coverage(view.repo_haircut, delivered, secured=action.amount)
        if not _covered(cov):
            return RuleResult.exceeds(
                f"the repo pool would not cover the borrowing at {view.repo_haircut!r}: "
                + _short(cov),
                "borrowing the collateral covers",
                "amount",
                action.amount + cov.surplus,
            )
        return RuleResult.accept(
            resource_claim(action), _changes(BORROW, REPO_POOL, delivered, secured=action.amount)
        )

    def _repay(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, Repay):
            return RuleResult.reject("not a repay action")
        uncommitted = {
            t.tranche_id
            for t in self.config.repo.tranches
            if t.commitment is Commitment.UNCOMMITTED
        }
        if action.facility == INCREMENTAL:
            account = Account(AccountType.INCREMENTAL_BORROWING)
        elif action.facility in uncommitted:
            account = Account(AccountType.REPO_PRINCIPAL, action.facility)
        else:
            return RuleResult.reject(
                f"{action.facility} cannot be prepaid: only the uncommitted tranche and "
                "incremental borrowing are repayable"
            )
        repaid = math.fsum(
            a.amount
            for a in view.accepted
            if isinstance(a, Repay) and a.facility == action.facility
        )
        outstanding = view.pro_forma_balance(account) - repaid
        if action.facility == INCREMENTAL:
            outstanding += view.borrowed_today()
        if action.amount > outstanding + VALIDATION_TOLERANCE:
            return RuleResult.exceeds(
                f"repaying {action.amount!r} exceeds the {action.facility} principal "
                f"outstanding after today's payments, {outstanding!r}",
                "principal outstanding",
                "amount",
                outstanding,
            )
        released = _quantity_map(action.release, -1.0)
        if action.release or action.release_cash:
            missing = _not_held(view, action.release, REPO_POOL, "release")
            if missing is not None:
                return missing
            if not self.config.repo.release_on_repayment:
                return RuleResult.reject("the repo terms do not release collateral on repayment")
            held = view.cash_held(REPO_POOL)
            if action.release_cash > held + VALIDATION_TOLERANCE:
                return RuleResult.exceeds(
                    "the cash released exceeds the repo cash margin held",
                    "repo cash margin held",
                    "release_cash",
                    held,
                )
            cov = view.repo_coverage(
                view.repo_haircut, released, secured=-action.amount, cash=-action.release_cash
            )
            if not _covered(cov):
                return RuleResult.reject(
                    "the release on repayment would leave the repo pool short: " + _short(cov)
                )
        return RuleResult.accept(
            resource_claim(action),
            _changes(
                REPAY,
                REPO_POOL,
                released,
                cash=-action.release_cash,
                secured=-action.amount,
                contract=action.facility,
            ),
        )

    def _pledge_repo(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, PledgeRepo):
            return RuleResult.reject("not a repo pledge")
        line = _ineligible(action.securities, repo_haircuts(self.config, view.repo_haircut))
        if line is not None:
            return RuleResult.reject(f"{line} is not eligible for the repo pool")
        pledged = _quantity_map(action.securities)
        before = view.repo_coverage(view.repo_haircut)
        after = view.repo_coverage(view.repo_haircut, pledged)
        return RuleResult.accept(
            resource_claim(action),
            [
                *_changes(action.kind, REPO_POOL, pledged),
                *_election(action.kind, REPO_POOL, view, before, after),
            ],
        )

    def _release_repo(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, ReleaseRepo):
            return RuleResult.reject("not a repo release")
        held = view.cash_held(REPO_POOL)
        if action.cash > held + VALIDATION_TOLERANCE:
            return RuleResult.exceeds(
                "the cash released exceeds the repo cash margin held",
                "repo cash margin held",
                "cash",
                held,
            )
        missing = _not_held(view, action.securities, REPO_POOL, "securities")
        if missing is not None:
            return missing
        released = _quantity_map(action.securities, -1.0)
        cov = view.repo_coverage(view.repo_haircut, released, cash=-action.cash)
        if not _covered(cov):
            return RuleResult.reject("the release exceeds the repo pool's excess: " + _short(cov))
        return RuleResult.accept(
            resource_claim(action), _changes(action.kind, REPO_POOL, released, cash=-action.cash)
        )

    def _substitute(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, Substitute):
            return RuleResult.reject("not a substitution")
        if not self.config.repo.substitution_allowed:
            return RuleResult.reject("the repo terms do not allow substitution")
        line = _ineligible(action.deliver, repo_haircuts(self.config, view.repo_haircut))
        if line is not None:
            return RuleResult.reject(f"{line} is not eligible for the repo pool")
        missing = _not_held(view, action.release, REPO_POOL, "release")
        if missing is not None:
            return missing
        moved = _merge(_quantity_map(action.deliver), _quantity_map(action.release, -1.0))
        cov = view.repo_coverage(view.repo_haircut, moved)
        if not _covered(cov):
            return RuleResult.reject(
                "the substitution would leave the repo pool short: " + _short(cov)
            )
        return RuleResult.accept(resource_claim(action), _changes(action.kind, REPO_POOL, moved))

    # Standby ----------------------------------------------------------------------------

    def _standby_open(self, view: DecisionView) -> StandbyStatus | str:
        status = view.standby_status()
        if status is None:
            return "no standby facility terms are in force"
        if not status.in_force:
            return "the standby commitment is not in force"
        return status

    def _draw_standby(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, DrawStandby):
            return RuleResult.reject("not a standby draw")
        status = self._standby_open(view)
        if isinstance(status, str):
            return RuleResult.reject(status)
        room = status.available - view.drawn_today()
        if action.amount > room + VALIDATION_TOLERANCE:
            return RuleResult.exceeds(
                f"drawing {action.amount!r} exceeds the standby amount available {room!r}",
                "standby limit",
                "amount",
                room,
            )
        line = _ineligible(action.collateral, standby_haircuts(self.config))
        if line is not None:
            return RuleResult.reject(f"{line} is not eligible for the standby pool")
        delivered = _quantity_map(action.collateral)
        cov = view.standby_coverage(delivered, secured=action.amount, drawn=action.amount)
        if not _covered(cov):
            return RuleResult.exceeds(
                "the collateral delivered does not cover the standby draw: " + _short(cov),
                "draw the collateral covers, equity within its share",
                "amount",
                action.amount + cov.surplus,
            )
        return RuleResult.accept(
            resource_claim(action),
            _changes(DRAW_STANDBY, STANDBY_POOL, delivered, secured=action.amount),
        )

    def _repay_standby(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, RepayStandby):
            return RuleResult.reject("not a standby repayment")
        drawn = view.standby_drawn()
        if action.amount > drawn + VALIDATION_TOLERANCE:
            return RuleResult.exceeds(
                f"repaying {action.amount!r} exceeds the standby amount drawn {drawn!r}",
                "standby amount drawn",
                "amount",
                drawn,
            )
        released = _quantity_map(action.release, -1.0)
        if action.release or action.release_cash:
            missing = _not_held(view, action.release, STANDBY_POOL, "release")
            if missing is not None:
                return missing
            held = view.cash_held(STANDBY_POOL)
            if action.release_cash > held + VALIDATION_TOLERANCE:
                return RuleResult.exceeds(
                    "the cash released exceeds the standby cash margin held",
                    "standby cash margin held",
                    "release_cash",
                    held,
                )
            cov = view.standby_coverage(
                released, secured=-action.amount, drawn=-action.amount, cash=-action.release_cash
            )
            if not _covered(cov):
                return RuleResult.reject(
                    "the release on repayment would leave the standby pool short: " + _short(cov)
                )
        return RuleResult.accept(
            resource_claim(action),
            _changes(
                REPAY_STANDBY,
                STANDBY_POOL,
                released,
                cash=-action.release_cash,
                secured=-action.amount,
            ),
        )

    def _pledge_standby(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, PledgeStandby):
            return RuleResult.reject("not a standby pledge")
        line = _ineligible(action.securities, standby_haircuts(self.config))
        if line is not None:
            return RuleResult.reject(f"{line} is not eligible for the standby pool")
        pledged = _quantity_map(action.securities)
        before = view.standby_coverage()
        after = view.standby_coverage(pledged)
        return RuleResult.accept(
            resource_claim(action),
            [
                *_changes(action.kind, STANDBY_POOL, pledged),
                *_election(action.kind, STANDBY_POOL, view, before, after),
            ],
        )

    def _release_standby(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, ReleaseStandby):
            return RuleResult.reject("not a standby release")
        held = view.cash_held(STANDBY_POOL)
        if action.cash > held + VALIDATION_TOLERANCE:
            return RuleResult.exceeds(
                "the cash released exceeds the standby cash margin held",
                "standby cash margin held",
                "cash",
                held,
            )
        missing = _not_held(view, action.securities, STANDBY_POOL, "securities")
        if missing is not None:
            return missing
        released = _quantity_map(action.securities, -1.0)
        cov = view.standby_coverage(released, cash=-action.cash)
        if not _covered(cov):
            return RuleResult.reject(
                "the release exceeds the standby pool's excess: " + _short(cov)
            )
        return RuleResult.accept(
            resource_claim(action), _changes(action.kind, STANDBY_POOL, released, cash=-action.cash)
        )

    # Independent amount -----------------------------------------------------------------

    def _pledge_independent_amount(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, PledgeIndependentAmount):
            return RuleResult.reject("not an independent-amount pledge")
        try:
            haircuts = view.ia_haircuts(action.dealer)
        except ActionError as error:
            return RuleResult.reject(str(error))
        line = _ineligible(action.securities, haircuts)
        if line is not None:
            return RuleResult.reject(f"{line} is not eligible as independent amount")
        closed = _closed_agreement(view, action.dealer)
        if closed is not None:
            return RuleResult.reject(closed)
        location = custodian(action.dealer)
        pledged = _quantity_map(action.securities)
        before = view.ia_coverage(action.dealer)
        after = view.ia_coverage(action.dealer, pledged)
        return RuleResult.accept(
            resource_claim(action),
            [
                *_changes(action.kind, location, pledged),
                *_election(action.kind, location, view, before, after),
            ],
        )

    def _release_independent_amount(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, ReleaseIndependentAmount):
            return RuleResult.reject("not an independent-amount release")
        if action.dealer not in view.dealers:
            return RuleResult.reject(f"no agreement with {action.dealer!r}")
        closed = _closed_agreement(view, action.dealer)
        if closed is not None:
            return RuleResult.reject(closed)
        location = custodian(action.dealer)
        held = view.cash_held(location)
        if action.cash > held + VALIDATION_TOLERANCE:
            return RuleResult.exceeds(
                "the cash released exceeds the cash independent amount",
                "cash independent amount held",
                "cash",
                held,
            )
        missing = _not_held(view, action.securities, location, "securities")
        if missing is not None:
            return missing
        released = _quantity_map(action.securities, -1.0)
        cov = view.ia_coverage(action.dealer, released, cash=-action.cash)
        if not _covered(cov):
            return RuleResult.reject(
                f"the release exceeds the independent amount posted for {action.dealer} "
                "above its requirement: " + _short(cov)
            )
        return RuleResult.accept(
            resource_claim(action), _changes(action.kind, location, released, cash=-action.cash)
        )

    # Sales ------------------------------------------------------------------------------

    def _sell(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, Sell):
            return RuleResult.reject("not a sale")
        if action.line != view.equity_line and action.line not in view.treasury_lines:
            return RuleResult.reject(f"{action.line} is not a security line of the fund")
        if action.line == view.equity_line and view.equity_daily_limit is not None:
            room = view.equity_daily_limit - view.equity_sold_today()
            if action.quantity > room + QUANTITY_TOLERANCE:
                return RuleResult.exceeds(
                    f"selling {action.quantity!r} of {action.line} exceeds the equity daily "
                    f"sale limit remaining, {room!r}",
                    "equity daily sale limit",
                    "quantity",
                    room,
                )
        return RuleResult.accept(resource_claim(action))

    def _unwind(self, action: Action, view: DecisionView) -> RuleResult:
        if not isinstance(action, Unwind):
            return RuleResult.reject("not an unwind")
        if not self.config.repo.dvp_unwind_allowed:
            return RuleResult.reject("the repo terms do not allow an unwind of pledged collateral")
        if action.line not in view.treasury_lines:
            return RuleResult.reject(f"{action.line} is not a Treasury of the repo pool")
        lag = self.config.repo.unwind_settlement_lag_days
        if lag != UNWIND_SETTLEMENT_LAG_DAYS:
            return RuleResult.reject(
                f"an unwind settles on the next business day under the contract; a "
                f"settlement lag of {lag} business days is not valued"
            )
        missing = _not_held(
            view, (SecurityQuantity(action.line, action.quantity),), REPO_POOL, "quantity"
        )
        if missing is not None:
            return missing
        status = view.standby_status()
        dues = view.lender_dues_next(
            standby_principal_due=status is not None and not status.in_force
        )
        overnight_account = view.overnight_account
        overnight = 0.0 if overnight_account is None else view.pro_forma_balance(overnight_account)
        before = view.unwind_proceeds_accepted()
        proceeds = action.quantity * view.unwind_net_per_unit(action.line)
        repo_before, standby_before = view.apply_unwind_proceeds(before, dues, overnight)
        repo_after, standby_after = view.apply_unwind_proceeds(before + proceeds, dues, overnight)
        repo_applied = repo_after - repo_before
        standby_applied = standby_after - standby_before
        removed = {action.line: -action.quantity}
        cov = view.repo_coverage(
            view.repo_haircut_next, removed, secured=dues.repo_accrual - repo_applied
        )
        if not _covered(cov):
            return RuleResult.reject(
                f"the repo pool would not cover the secured amount after the unwind at the "
                f"settlement day's haircut {view.repo_haircut_next!r}: " + _short(cov)
            )
        changes = _changes(UNWIND, REPO_POOL, removed, secured=-repo_applied)
        if standby_applied:
            changes.append(PendingChange(UNWIND, STANDBY_POOL, None, 0.0, -standby_applied))
        return RuleResult.accept(resource_claim(action), changes)


@dataclass(frozen=True, slots=True)
class _KindRule:
    kind: str
    function: Callable[[Action, DecisionView], RuleResult] = field(repr=False, compare=False)

    def check(self, action: Action, view: DecisionView) -> RuleResult:
        return self.function(action, view)


def contract_rules(config: FundConfig) -> dict[str, ActionRule]:
    """The contract rule of every action kind of the funding vocabulary."""
    return ContractRules(config).rules()


# Validator ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CheckedAction:
    """Validation of one action with the form in which it is executed.

    Attributes:
        validation: Acceptance or rejection with its reason.
        executed: The action as accepted: the proposal clipped to its contractual bounds;
            the proposal itself when rejected or not clipped.
        clips: Every clip made, in order.
    """

    validation: Validation
    executed: Action
    clips: tuple[Clip, ...] = ()

    @property
    def accepted(self) -> bool:
        """True when the action may be executed, in its executed form."""
        return self.validation.accepted


@dataclass(frozen=True, slots=True)
class ValidatedAction:
    """One proposed action and its validation.

    Attributes:
        sequence: Position in the proposal, from zero.
        action: The action proposed.
        validation: Acceptance or rejection with its reason.
        executed: The action as accepted, clipped to its contractual bounds; the proposal
            when not clipped or when rejected.
        clips: Clips made to the proposal.
    """

    sequence: int
    action: Action
    validation: Validation
    executed: Action | None = None
    clips: tuple[Clip, ...] = ()

    @property
    def accepted_action(self) -> Action:
        """The action to execute when accepted."""
        return self.action if self.executed is None else self.executed

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "sequence": self.sequence,
            "action": self.action.as_record(),
            "accepted": self.validation.accepted,
            "reason": self.validation.reason,
            "executed": self.accepted_action.as_record(),
            "clips": [clip.as_record() for clip in self.clips],
        }


@dataclass(frozen=True, slots=True)
class DecisionValidation:
    """Validation of every action proposed at one decision.

    Attributes:
        day: Day of the decision.
        entries: Each action proposed with its validation, in the order proposed.
    """

    day: int
    entries: tuple[ValidatedAction, ...]

    @property
    def accepted(self) -> tuple[Action, ...]:
        """Accepted actions in their executed form, clipped where a clip was made, in the
        order proposed."""
        return tuple(entry.accepted_action for entry in self.entries if entry.validation.accepted)

    @property
    def clips(self) -> tuple[Clip, ...]:
        """Every clip made at the decision, in the order proposed."""
        return tuple(clip for entry in self.entries for clip in entry.clips)

    @property
    def rejected(self) -> tuple[ValidatedAction, ...]:
        """Rejected actions with their reasons, in the order proposed."""
        return tuple(entry for entry in self.entries if not entry.validation.accepted)

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {"day": self.day, "entries": [entry.as_record() for entry in self.entries]}


class ActionValidator:
    """The common validator: contract rules by action kind and the joint resource check.

    Args:
        config: The fund configuration.
        rules: Rule of each action kind; the contract rules of the funding vocabulary when
            omitted.

    Raises:
        ActionError: If a kind is empty or a rule does not provide ``check``.
    """

    def __init__(self, config: FundConfig, rules: Mapping[str, ActionRule] | None = None) -> None:
        self.config = config
        self.grid = grid_from_settings(config.time)
        chosen = contract_rules(config) if rules is None else dict(rules)
        for kind, rule in chosen.items():
            if not (isinstance(kind, str) and kind.strip()):
                raise ActionError(f"invalid action kind {kind!r}")
            if not isinstance(rule, ActionRule):
                raise ActionError(f"the rule of {kind} actions provides no check")
        self._rules: Mapping[str, ActionRule] = MappingProxyType(chosen)

    @property
    def rules(self) -> Mapping[str, ActionRule]:
        """Rule of each action kind."""
        return self._rules

    def with_rules(self, rules: Mapping[str, ActionRule]) -> ActionValidator:
        """A validator with ``rules`` added or replacing the rules of their kinds."""
        return ActionValidator(self.config, {**self._rules, **rules})

    def view(self, observation: Observation) -> DecisionView:
        """A fresh decision view of an observation."""
        return DecisionView(observation, self.config, self.grid)

    def check(self, action: Action, view: DecisionView) -> Validation:
        """Validate one action after those already accepted in ``view``; ``check_action``
        without the action executed and its clips."""
        return self.check_action(action, view).validation

    def check_action(self, action: Action, view: DecisionView) -> CheckedAction:
        """Validate one action after those already accepted in ``view``, clipping it to
        every contractual bound it exceeds by at most ``CLIP_TOLERANCE``.

        The contract rule is applied first, then the joint check of free cash and of the
        unflagged quantity at each location. An action that exceeds a bound the rule or
        the joint check states (cash, inventory, the lender cap, the standby limit, the
        draw or borrowing its collateral covers, the equity sale limit, the equity
        concentration limit) is reduced to the bound, and checked again, when the field's
        total reduction stays within ``CLIP_TOLERANCE``; each reduction is recorded as a
        clip. A larger excess is a rejection. An accepted action is recorded in the view
        with its claim and changes, in its executed form.

        Raises:
            ActionError: If ``action`` is not an Action or a rule returns no RuleResult.
        """
        if not isinstance(action, Action):
            raise ActionError(f"a proposal is an Action, got {action!r}")
        rule = self._rules.get(action.kind)
        if rule is None:
            return CheckedAction(
                Validation.reject(f"no contract rule covers {action.kind} actions"), action
            )
        current = action
        clips: list[Clip] = []
        for _ in range(_CLIP_ROUNDS):
            result = rule.check(current, view)
            if not isinstance(result, RuleResult):
                raise ActionError(f"the {action.kind} rule returned no RuleResult")
            claim = ResourceClaim()
            outcome: Validation | tuple[Bound, str]
            if not result.validation.accepted:
                if result.bound is None:
                    outcome = result.validation
                else:
                    outcome = (result.bound, result.validation.reason)
            else:
                claim = (
                    resource_claim(current)
                    if ACTION_TYPES.get(current.kind) is type(current)
                    else result.validation.claim
                )
                outcome = self._joint(current, claim, view)
            if isinstance(outcome, Validation):
                if not outcome.accepted:
                    return CheckedAction(outcome, action, tuple(clips))
                for change in result.changes:
                    view.pending.record(change)
                view.record(current, claim)
                return CheckedAction(Validation.accept(claim), current, tuple(clips))
            bound, reason = outcome
            clipped = _clipped(action, current, bound)
            if clipped is None:
                return CheckedAction(Validation.reject(reason), action, tuple(clips))
            current, clip = clipped
            clips.append(clip)
        return CheckedAction(
            Validation.reject("the action does not meet its contractual bounds when clipped"),
            action,
            tuple(clips),
        )

    @staticmethod
    def _joint(
        action: Action, claim: ResourceClaim, view: DecisionView
    ) -> Validation | tuple[Bound, str]:
        """Joint check of free cash and unflagged quantities: acceptance, a rejection, or
        the bound of the field a clip would meet with the reason for it."""
        free = view.observation.free_cash
        cash = view.cash_claimed + claim.cash
        if cash > free + NEGATIVE_TOLERANCE:
            reason = (
                f"the accepted actions jointly need {cash!r} of free cash, {free!r} is available"
            )
            if isinstance(action, Repay | RepayStandby):
                return Bound("free cash", "amount", action.amount - (cash - free)), reason
            return Validation.reject(reason)
        needed: dict[tuple[str, Location], float] = {}
        for line, location, quantity in claim.securities:
            needed[(line, location)] = needed.get((line, location), 0.0) + quantity
        short: list[str] = []
        for (line, location), quantity in needed.items():
            excess = (
                view.quantity_claimed.get((line, location), 0.0)
                + quantity
                - view.unflagged(line, location)
            )
            if excess > QUANTITY_TOLERANCE:
                field = _claim_field(action, location)
                reason = f"the accepted actions jointly need more of {line} at {location.label()}"
                if field is not None:
                    bound = Bound(f"{location.label()} holding", field, quantity - excess, line)
                    return bound, reason
                short.append(f"{line} at {location.label()}")
        if short:
            return Validation.reject(
                f"the accepted actions jointly need more of {', '.join(short)}"
            )
        return Validation.accept(claim)

    def validate(self, observation: Observation, actions: Sequence[Action]) -> DecisionValidation:
        """Validate every action proposed at a decision, in the order proposed.

        Raises:
            ActionError: If the proposals are not a sequence of actions.
        """
        if isinstance(actions, str | bytes) or not isinstance(actions, Sequence):
            raise ActionError("a policy proposes a sequence of actions")
        view = self.view(observation)
        entries: list[ValidatedAction] = []
        for sequence, action in enumerate(tuple(actions)):
            checked = self.check_action(action, view)
            entries.append(
                ValidatedAction(
                    sequence, action, checked.validation, checked.executed, checked.clips
                )
            )
        return DecisionValidation(observation.day, tuple(entries))


class ValidatedPolicy:
    """A policy whose proposals pass the common validator: only accepted actions are
    proposed, in the order proposed, and every decision's validation is kept.

    Args:
        policy: The policy wrapped; it sees only the observation.
        validator: The common validator.
    """

    def __init__(self, policy: Policy, validator: ActionValidator) -> None:
        if not isinstance(policy, Policy):
            raise ActionError("the wrapped policy must provide decide(observation)")
        self.policy = policy
        self.validator = validator
        self._validations: list[DecisionValidation] = []

    def decide(self, observation: Observation) -> Sequence[Action]:
        """Accepted actions of the wrapped policy's proposal."""
        proposals = self.policy.decide(observation)
        validation = self.validator.validate(observation, proposals)
        self._validations.append(validation)
        return validation.accepted

    @property
    def validations(self) -> tuple[DecisionValidation, ...]:
        """Validation of every decision taken, in order."""
        return tuple(self._validations)

    def export(self) -> list[dict[str, PlainValue]]:
        """Plain-data form of every decision's validation."""
        return [validation.as_record() for validation in self._validations]
