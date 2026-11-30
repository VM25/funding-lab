"""Forecasting rules common to every policy that looks ahead.

A policy that plans beyond today forecasts, from the observation of the decision alone, the
amounts it will owe and the terms it will meet on later business days. The rule policies
look one business day ahead; the rolling-horizon program looks up to five. Both take every
forecast from this module, so each quantity has one definition:

* Funding terms not yet notified stay as notified today. Tomorrow's and later overnight
  rollover and uncommitted availability are today's notified fractions (1 when none is
  notified); under the declared sensitivity ``UncommittedForecast.NO_ROLLOVER`` they are 0
  from tomorrow on, so the overnight tranche and every incremental borrowing outstanding
  after today are due the next business day.
* Amounts due to the lender in the securities window of a later day (``lender_dues_on``):
  obligations already notified for that day at their amounts; otherwise interest accrued
  and accruing to that day on every tranche, incremental borrowing and the standby draw;
  a term principal maturing that day when its renewal is notified as refused; the standby
  draw when the commitment has ended. Principal not notified as not rolled rolls, except
  the overnight and incremental principal not rolled at the forecast fractions
  (``rolled_principal``). ``project_lender`` carries the balances with the lender from one
  day to the next under these rules.
* Commitment fee and collateral interest on their payment days (``scheduled_payments``):
  the amount accrued at the decision plus the accrual to the payment day, on the undrawn
  standby limit and on margin received.
* Close-out amounts the fund pays at a later cash deadline and not yet notified
  (``close_out_payments_on``).
* Coverage calls implied for tomorrow at prior-close marks by a notified repo haircut or
  independent-amount multiplier change (``projected_coverages``).

Interest accrues at the previous close's overnight rate plus the contract spread, ACT/360,
over calendar days; the rate is held over the forecast. Amounts are USD millions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from marginbound.config.schema import Commitment
from marginbound.config.timegrid import nth_business_day_of_month
from marginbound.funding.actions import (
    COMMITMENT_FEE_CONTRACT,
    INCREMENTAL,
    STANDBY_INTEREST_CONTRACT,
    variation_margin_contract,
)
from marginbound.funding.collateral import Coverage, independent_amount_haircuts, repo_haircuts
from marginbound.funding.saleterms import LENDER_DUE_KINDS
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import REPO_POOL, Location, custodian
from marginbound.margin.termination import fixed_close_outs, terminations
from marginbound.simulation.obligations import ObligationKind

if TYPE_CHECKING:
    from marginbound.policies.validator import DecisionView

REPO_DUE_KINDS: Final = (
    ObligationKind.OVERNIGHT_REPO,
    ObligationKind.INCREMENTAL_BORROWING,
    ObligationKind.TERM_REPO,
)
"""Classes of the amounts due on repo tranches and incremental borrowing, settlement order."""
STANDBY_DUE_KINDS: Final = (ObligationKind.STANDBY_INTEREST, ObligationKind.STANDBY_PRINCIPAL)
"""Classes of the amounts due on the standby facility, settlement order."""
_REPO_KINDS: Final = frozenset(REPO_DUE_KINDS)
_STANDBY_KINDS: Final = frozenset(STANDBY_DUE_KINDS)
_ACCRUED: Final = AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE
_MONEY_MARKET_DAYS: Final = 360.0


class UncommittedForecast(StrEnum):
    """Forecast of the rollover of uncommitted funding on days not yet notified."""

    AS_TODAY = "as_today"
    """The overnight rollover and uncommitted availability notified today hold on every
    later day."""
    NO_ROLLOVER = "no_rollover"
    """Declared sensitivity: no uncommitted funding is rolled beyond today; the overnight
    tranche and every incremental borrowing outstanding tomorrow, today's included, are
    due tomorrow."""


def rollover_forecast(view: DecisionView, forecast: UncommittedForecast) -> float:
    """Fraction of the overnight tranche assumed rolled on every day after today."""
    if forecast is UncommittedForecast.NO_ROLLOVER:
        return 0.0
    return 1.0 if view.rollover is None else view.rollover


def availability_forecast(view: DecisionView, forecast: UncommittedForecast) -> float:
    """Fraction of incremental borrowing assumed rolled on every day after today."""
    if forecast is UncommittedForecast.NO_ROLLOVER:
        return 0.0
    return 1.0 if view.availability is None else view.availability


# Amounts due to the lender ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LenderDues:
    """Amounts due to the lender in the securities window of a later business day, as
    known at the decision, USD millions.

    Attributes:
        repo: Overnight, incremental and term principal and interest.
        standby: Standby interest and principal.
        repo_accrual: Interest accruing on repo debt to that day.
        standby_accrual: Interest accruing on the standby draw to that day.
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


@dataclass(frozen=True, slots=True)
class LenderPosition:
    """Balances with the lender after the secured-funding payments of a day, USD millions.

    Attributes:
        day: Grid day.
        principal: Principal outstanding of each repo tranche, in configuration order.
        accrued: Interest accrued and unpaid on each repo tranche, in configuration order.
        incremental: Incremental principal outstanding.
        incremental_accrued: Interest accrued and unpaid on incremental borrowing.
        standby: Standby principal drawn.
        standby_accrued: Interest accrued and unpaid on the standby draw.
    """

    day: int
    principal: tuple[tuple[str, float], ...]
    accrued: tuple[tuple[str, float], ...]
    incremental: float
    incremental_accrued: float
    standby: float
    standby_accrued: float

    def principal_of(self, tranche_id: str) -> float:
        """Principal outstanding of a tranche."""
        return dict(self.principal)[tranche_id]

    def accrued_of(self, tranche_id: str) -> float:
        """Interest accrued and unpaid on a tranche."""
        return dict(self.accrued)[tranche_id]

    @property
    def tranche_principal(self) -> float:
        """Principal of every repo tranche, incremental borrowing excluded."""
        return math.fsum(value for _, value in self.principal)


def decision_position(view: DecisionView) -> LenderPosition:
    """Balances with the lender at the decision, pro forma for today's payments and today's
    overnight prepayment, with the incremental borrowing and standby draws accepted at the
    decision."""
    tranches = view.config.repo.tranches
    return LenderPosition(
        day=view.day,
        principal=tuple(
            (
                t.tranche_id,
                view.pro_forma_balance(Account(AccountType.REPO_PRINCIPAL, t.tranche_id)),
            )
            for t in tranches
        ),
        accrued=tuple(
            (t.tranche_id, view.pro_forma_balance(Account(_ACCRUED, t.tranche_id)))
            for t in tranches
        ),
        incremental=view.pro_forma_balance(Account(AccountType.INCREMENTAL_BORROWING))
        + view.borrowed_today(),
        incremental_accrued=view.pro_forma_balance(Account(_ACCRUED, INCREMENTAL)),
        standby=view.standby_drawn(),
        standby_accrued=view.pro_forma_balance(Account(_ACCRUED, STANDBY_INTEREST_CONTRACT)),
    )


def calendar_days_between(view: DecisionView, start: int, end: int) -> int:
    """Calendar days from grid day ``start`` to grid day ``end``."""
    return (view.date_of(end) - view.date_of(start)).days


def interest_between(view: DecisionView, balance: float, spread: float, days: int) -> float:
    """ACT/360 interest on a balance over ``days`` calendar days at the previous close's
    overnight rate plus the spread; zero for a balance that is not positive."""
    if balance <= 0.0:
        return 0.0
    rate = view.observation.prior_close.overnight_rate + spread
    return balance * rate * days / _MONEY_MARKET_DAYS


def known_lender_dues(view: DecisionView, day: int) -> Mapping[ObligationKind, float]:
    """Amounts due to the lender already notified for a day, by class."""
    known: dict[ObligationKind, float] = {}
    for obligation in view.observation.obligations_outstanding:
        if obligation.day != day:
            continue
        if obligation.kind in LENDER_DUE_KINDS and obligation.counterparty == view.lender:
            known[obligation.kind] = known.get(obligation.kind, 0.0) + obligation.amount
    return known


def lender_dues_on(
    view: DecisionView, position: LenderPosition, day: int, *, standby_principal_due: bool
) -> LenderDues:
    """Principal and interest due to the lender in the securities window of ``day``, from
    the balances after the payments of ``position.day``.

    Obligations already notified for that day are taken at their amounts. Otherwise:
    interest accrued and accruing to that day on every tranche, incremental borrowing and
    the standby draw; term principal maturing that day when the renewal notice says it is
    not renewed; standby principal when ``standby_principal_due``. Principal not notified as
    not rolled is assumed to roll.
    """
    config = view.config
    known = known_lender_dues(view, day)
    days = calendar_days_between(view, position.day, day)
    repo_accrual = 0.0
    overnight = term = 0.0
    for tranche in config.repo.tranches:
        principal = position.principal_of(tranche.tranche_id)
        interest_due = position.accrued_of(tranche.tranche_id)
        accrual = interest_between(
            view, principal, view.tranche_spread(tranche.tranche_id, day), days
        )
        repo_accrual += accrual
        if tranche.commitment is Commitment.UNCOMMITTED:
            overnight += interest_due + accrual
            continue
        maturity = view.term_maturity_on(tranche.tranche_id, day)
        if maturity is None:
            continue
        term += interest_due + accrual + (0.0 if maturity.renewed else principal)
    incremental = position.incremental
    incremental_accrual = interest_between(view, incremental, config.uncommitted.spread, days)
    repo_accrual += incremental_accrual
    incremental_due = position.incremental_accrued + incremental_accrual
    drawn = position.standby
    standby_accrual = interest_between(view, drawn, config.standby.drawn_spread, days)
    standby_interest = position.standby_accrued + standby_accrual
    estimates = {
        ObligationKind.OVERNIGHT_REPO: overnight,
        ObligationKind.INCREMENTAL_BORROWING: incremental_due,
        ObligationKind.TERM_REPO: term,
        ObligationKind.STANDBY_INTEREST: standby_interest,
        ObligationKind.STANDBY_PRINCIPAL: drawn if standby_principal_due else 0.0,
    }
    amounts = {kind: known.get(kind, estimate) for kind, estimate in estimates.items()}
    return LenderDues(
        repo=math.fsum(amounts[kind] for kind in REPO_DUE_KINDS),
        standby=math.fsum(amounts[kind] for kind in STANDBY_DUE_KINDS),
        repo_accrual=repo_accrual,
        standby_accrual=standby_accrual,
        by_kind=MappingProxyType(amounts),
    )


def rolled_principal(
    overnight: float | None,
    incremental: float,
    rollover: float,
    availability: float,
    known: frozenset[ObligationKind] | set[ObligationKind],
) -> tuple[float, float]:
    """Overnight and incremental principal not rolled on a day at the forecast fractions,
    from the principal outstanding before the day's payments: ``(1 - rho) P`` unless an
    overnight obligation is already notified for the day (``overnight`` None when the
    configuration has no uncommitted tranche), and ``(1 - kappa) I`` unless an incremental
    obligation is."""
    on = 0.0
    if ObligationKind.OVERNIGHT_REPO not in known and overnight is not None:
        on = (1.0 - rollover) * max(overnight, 0.0)
    inc = 0.0
    if ObligationKind.INCREMENTAL_BORROWING not in known:
        inc = (1.0 - availability) * max(incremental, 0.0)
    return on, inc


def overnight_tranche(view: DecisionView) -> str | None:
    """The first uncommitted repo tranche, whose principal the rollover fraction applies
    to; None when there is none."""
    account = view.overnight_account
    return None if account is None else account.key


@dataclass(frozen=True, slots=True)
class LenderDay:
    """The amounts due to the lender on one later day and the balances after them.

    Attributes:
        day: Grid day.
        dues: Principal and interest due in the securities window, principal not rolled
            excluded.
        overnight_not_rolled: Overnight principal not rolled at the forecast fraction.
        incremental_not_rolled: Incremental principal not rolled at the forecast fraction.
        secured_change: Change of the amount secured by the repo pool from the previous
            day's: interest accruing less the repo dues less principal not rolled.
        standby_secured_change: Change of the amount secured by the standby pool:
            interest accruing less the standby dues.
        position: Balances with the lender after the day's payments.
        known: Classes of the amounts due to the lender already notified for the day.
    """

    day: int
    dues: LenderDues
    overnight_not_rolled: float
    incremental_not_rolled: float
    secured_change: float
    standby_secured_change: float
    position: LenderPosition
    known: frozenset[ObligationKind]

    @property
    def not_rolled(self) -> float:
        """Overnight and incremental principal not rolled."""
        return 0.0 + self.overnight_not_rolled + self.incremental_not_rolled

    @property
    def overnight_due(self) -> float:
        """Overnight obligation: interest and principal not rolled."""
        return self.dues.by_kind[ObligationKind.OVERNIGHT_REPO] + self.overnight_not_rolled

    @property
    def incremental_due(self) -> float:
        """Incremental obligation: interest and principal not rolled."""
        return self.dues.by_kind[ObligationKind.INCREMENTAL_BORROWING] + self.incremental_not_rolled


def _after_payments(
    view: DecisionView,
    position: LenderPosition,
    day: int,
    dues: LenderDues,
    overnight_not_rolled: float,
    incremental_not_rolled: float,
) -> LenderPosition:
    config = view.config
    days = calendar_days_between(view, position.day, day)
    first = overnight_tranche(view)
    principal = dict(position.principal)
    accrued = dict(position.accrued)
    paid_overnight = dues.by_kind[ObligationKind.OVERNIGHT_REPO] + overnight_not_rolled
    owed_overnight = 0.0
    maturing: list[str] = []
    estimate_term = 0.0
    for tranche in config.repo.tranches:
        key = tranche.tranche_id
        accrual = interest_between(view, principal[key], view.tranche_spread(key, day), days)
        if tranche.commitment is Commitment.UNCOMMITTED:
            owed_overnight += principal[key] + accrued[key] + accrual
            accrued[key] = 0.0
            continue
        maturity = view.term_maturity_on(key, day)
        if maturity is None:
            accrued[key] = accrued[key] + accrual
            continue
        estimate_term += accrued[key] + accrual + (0.0 if maturity.renewed else principal[key])
        maturing.append(key)
        accrued[key] = 0.0
        if not maturity.renewed:
            principal[key] = 0.0
    if first is not None:
        others = math.fsum(
            principal[t.tranche_id]
            for t in config.repo.tranches
            if t.commitment is Commitment.UNCOMMITTED and t.tranche_id != first
        )
        principal[first] = max(owed_overnight - paid_overnight - others, 0.0)
    left_term = estimate_term - dues.by_kind[ObligationKind.TERM_REPO]
    if maturing and left_term > 0.0:
        principal[maturing[0]] += left_term
    inc_accrual = interest_between(view, position.incremental, config.uncommitted.spread, days)
    incremental = max(
        position.incremental
        + position.incremental_accrued
        + inc_accrual
        - dues.by_kind[ObligationKind.INCREMENTAL_BORROWING]
        - incremental_not_rolled,
        0.0,
    )
    standby = max(
        position.standby
        + position.standby_accrued
        + dues.standby_accrual
        - dues.by_kind[ObligationKind.STANDBY_INTEREST]
        - dues.by_kind[ObligationKind.STANDBY_PRINCIPAL],
        0.0,
    )
    return LenderPosition(
        day=day,
        principal=tuple((t.tranche_id, principal[t.tranche_id]) for t in config.repo.tranches),
        accrued=tuple((t.tranche_id, accrued[t.tranche_id]) for t in config.repo.tranches),
        incremental=incremental,
        incremental_accrued=0.0,
        standby=standby,
        standby_accrued=0.0,
    )


def standby_principal_due_next(view: DecisionView) -> bool:
    """Whether the standby draw falls due tomorrow: the commitment has ended with an amount
    drawn."""
    status = view.standby_status()
    return status is not None and not status.in_force and view.standby_drawn() > 0.0


def project_lender(
    view: DecisionView,
    rollover: Sequence[float],
    availability: Sequence[float],
) -> tuple[LenderDay, ...]:
    """The amounts due to the lender on each day ``view.day + h`` for ``h = 1 ...
    len(rollover) - 1`` and the balances after them, carried day by day from the decision
    with no new borrowing, draw or repayment. ``rollover[h]`` and ``availability[h]`` are
    the fractions forecast for day ``h``; entry 0 is not read.

    The first day is the next business day: its dues are ``DecisionView.lender_dues_next``
    and its principal not rolled is the rule policies' forecast.
    """
    if len(rollover) != len(availability):
        raise ValueError("rollover and availability cover the same days")
    first = overnight_tranche(view)
    position = decision_position(view)
    days: list[LenderDay] = []
    for h in range(1, len(rollover)):
        day = view.day + h
        dues = lender_dues_on(
            view, position, day, standby_principal_due=h == 1 and standby_principal_due_next(view)
        )
        known = frozenset(known_lender_dues(view, day))
        overnight = None if first is None else position.principal_of(first)
        on, inc = rolled_principal(
            overnight, position.incremental, rollover[h], availability[h], known
        )
        rolled = 0.0 + on + inc
        after = _after_payments(view, position, day, dues, on, inc)
        days.append(
            LenderDay(
                day=day,
                dues=dues,
                overnight_not_rolled=on,
                incremental_not_rolled=inc,
                secured_change=dues.repo_accrual - dues.repo - rolled,
                standby_secured_change=dues.standby_accrual - dues.standby,
                position=after,
                known=known,
            )
        )
        position = after
    return tuple(days)


# Scheduled payments -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScheduledPayments:
    """Commitment fee and collateral interest falling due on a later day and not yet
    notified, USD millions.

    Attributes:
        day: Grid day.
        commitment_fee: Fee due that day; None when it is not a fee payment day or the fee
            is already notified.
        fee_rate: Annual fee rate on the undrawn limit while the commitment is in force; 0
            when it has ended.
        collateral_interest: Interest due to each dealer that day, in agreement order.
    """

    day: int
    commitment_fee: float | None
    fee_rate: float
    collateral_interest: tuple[tuple[str, float], ...]

    @property
    def total(self) -> float:
        """Every scheduled amount."""
        total = 0.0
        if self.commitment_fee is not None:
            total += self.commitment_fee
        for _, amount in self.collateral_interest:
            total += amount
        return total


def scheduled_payments(
    view: DecisionView, day: int, known: frozenset[ObligationKind] | set[ObligationKind]
) -> ScheduledPayments:
    """Commitment fee and collateral interest falling due on ``day`` and not notified.

    The fee is the amount accrued at the decision plus the accrual from today to ``day`` on
    the undrawn limit in force; collateral interest to a dealer whose agreement is open is
    the amount payable at the decision plus the accrual from today to ``day`` on margin
    received.
    """
    config = view.config
    date = view.date_of(day)
    holidays = config.time.holidays
    standby = config.standby
    days = calendar_days_between(view, view.day, day)
    fee_day = nth_business_day_of_month(
        date.year, date.month, standby.fee_payment_business_day, holidays
    )
    status = view.standby_status()
    in_force = status is not None and status.in_force
    fee: float | None = None
    if (
        ObligationKind.COMMITMENT_FEE not in known
        and date >= standby.fee_payment.date
        and date == fee_day
    ):
        accrued = view.pro_forma_balance(Account(_ACCRUED, COMMITMENT_FEE_CONTRACT))
        undrawn = 0.0
        if status is not None and status.in_force:
            undrawn = max(status.available - view.drawn_today(), 0.0)
        fee = accrued + undrawn * standby.commitment_fee_rate * days / _MONEY_MARKET_DAYS
    interest: list[tuple[str, float]] = []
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
                Account(AccountType.COLLATERAL_INTEREST_PAYABLE, variation_margin_contract(dealer))
            )
            received = view.balance(Account(AccountType.VARIATION_MARGIN_RECEIVED, dealer))
            interest.append(
                (dealer, payable + interest_between(view, received, terms.interest_spread, days))
            )
    return ScheduledPayments(
        day=day,
        commitment_fee=fee,
        fee_rate=standby.commitment_fee_rate if in_force else 0.0,
        collateral_interest=tuple(interest),
    )


# Close-out payments ---------------------------------------------------------------------------


def close_out_payments_on(view: DecisionView, day: int) -> tuple[tuple[str, float], ...]:
    """Close-out amounts the fund pays at the cash deadline of ``day`` and not yet
    notified, less received margin held restricted that is applied to them, by dealer.

    * Dealer default with its payment on ``day``: the negative part of the estate claim,
      re-marked at the previous close.
    * NAV-decline termination settling on ``day``: the negative part of the amount fixed,
      or of ``V_k + U_k - R_k + Q_k`` at the previous close before the valuation; for a
      dealer that has since defaulted the amount is counted once, as a dealer default.
    """
    known = {
        o.counterparty
        for o in view.observation.obligations_outstanding
        if o.day == day and o.kind is ObligationKind.CLOSE_OUT
    }
    payments: list[tuple[str, float]] = []
    for dealer, dates in view.dealer_defaults.items():
        if dealer in known or dates.payment_day != day:
            continue
        claim = view.balance(Account(AccountType.CLAIM_ON_ESTATE, dealer))
        owed = max(-claim, 0.0) + view.balance(Account(AccountType.CLOSE_OUT_PAYABLE, dealer))
        payments.append(
            (dealer, max(owed - view.balance(Account(AccountType.RESTRICTED_CASH, dealer)), 0.0))
        )
    fixed = fixed_close_outs(view.observation.notices)
    for schedule in terminations(view.observation.notices):
        dealer = schedule.dealer
        if dealer in known or dealer in view.dealer_defaults:
            continue
        if schedule.settlement_day != day:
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
        payments.append((dealer, max(max(-amount, 0.0) - restricted, 0.0)))
    return tuple(payments)


# Projected coverage calls ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProjectedCoverage:
    """Coverage at a location tomorrow, at prior-close marks, under a notified change of
    terms effective tomorrow.

    Attributes:
        location: The pool or custodian.
        coverage: Coverage tomorrow, pro forma for tomorrow's payments.
        threshold: Call threshold of the location.
        haircuts: Haircut of every line eligible there tomorrow.
    """

    location: Location
    coverage: Coverage
    threshold: float
    haircuts: Mapping[str, float]


def projected_coverages(
    view: DecisionView, dues: LenderDues, not_rolled: float
) -> tuple[ProjectedCoverage, ...]:
    """Coverage tomorrow at every location whose terms change tomorrow by a notified
    change: the repo pool under a notified haircut change, with the amount secured carried
    to tomorrow (interest accruing less ``dues.repo`` less ``not_rolled``); the custodian of
    every open dealer under a notified multiplier change, at tomorrow's requirement."""
    config = view.config
    n = view.day + 1
    projected: list[ProjectedCoverage] = []
    if view.repo_haircut_next != view.repo_haircut:
        haircut = view.repo_haircut_next
        cov = view.repo_coverage(haircut, secured=dues.repo_accrual - dues.repo - not_rolled)
        projected.append(
            ProjectedCoverage(
                REPO_POOL, cov, config.repo.call_threshold, repo_haircuts(config, haircut)
            )
        )
    for dealer in view.open_dealers:
        if view.notified.ia_multiplier(dealer, n) == view.notified.ia_multiplier(dealer, view.day):
            continue
        cov = view.ia_coverage(dealer, requirement=view.ia_requirement(dealer, n))
        projected.append(
            ProjectedCoverage(
                custodian(dealer),
                cov,
                config.agreement(dealer).independent_amount.call_threshold,
                independent_amount_haircuts(config, dealer),
            )
        )
    return tuple(projected)
