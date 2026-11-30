"""Dealer default and close-out in the event engine.

``DealerDefaultComponent`` acts on one path from its default schedule. Each dealer has one
netting set under one agreement; a default changes nothing in the other dealer's agreement.

Default and termination (step 2 of the default day ``tau``, 08:30). The default is
determined at the open of ``tau``; the close-out dates follow from the agreement's close-out
terms (``CloseOutTiming``): ``t_c = max(tau - 2, 0)``, ``t_x = max(t_c + M, tau - 1)``,
payment at the cash deadline of ``t_x + 1``, independent amount released on
``max(tau + 5, t_x + 1)`` and free the next business day. The netting set is terminated:
its derivative receivable or payable, ``R_k``, ``Q_k`` and the collateral interest accrued
and unpaid to the open of ``tau`` (``U_k``), after any rounding residue below zero is moved
within its pair, are reclassified into one signed account, the
claim on the estate ``V_k(tau - 1) - R_k + Q_k + U_k``, with a loss allowance of
``(1 - rho_R) max(claim, 0)`` against credit loss. The dealer-default notice is given, so
that from the decision of ``tau`` no margin, independent amount or collateral interest
moves with the dealer and the policies stop projecting its payments. Calls not yet
settled are void: every margin, independent-amount or collateral-interest obligation of the
fund to the dealer still outstanding or overdue within a grace period at ``tau`` is marked
void in the obligation book, nothing is paid on it, and the close-out rests on the last
settled ``R_k`` and ``Q_k``; with it end the dealer's suspension of its own payments and
the block on the standby facility that the overdue obligation caused. The voided
obligations and their amount are part of the close-out record.

Default after a NAV-decline termination of the same agreement, whose close-out amount
``N_k`` was fixed before ``tau``:

* settled before ``tau`` (both payments made, received margin held restricted released): the
  default has no effect and only its record is kept, with every amount zero;
* fixed and unsettled with ``N_k > 0``: the dealer will not pay, so the close-out
  receivable becomes the claim on the estate ``N_k`` with allowance ``(1 - rho_R) N_k``;
  received margin held restricted is kept by set-off and becomes free cash at the cash
  deadline of ``tau``;
* fixed and unsettled with ``N_k <= 0``: the fund still pays ``-N_k`` in full on the
  termination's settlement day.

In both unsettled cases the dealer-default notice carries the termination's valuation and
settlement days, and segregated independent amount is released on
``max(tau + 5, t_x + 1)`` with ``t_x`` the termination's valuation day, once nothing the
fund owes is unpaid. A default between a termination and the valuation that fixes its
amount, after a close-out amount owed to the dealer is left unpaid past its settlement day,
or with independent amount still held by the dealer, is not modelled and ends the path with
a computational status.

Independent amount held by the dealer (sensitivity). At ``tau`` the securities at the
dealer's custodian, its cash and the interest accrued on that cash are derecognised into
the claim at the marks of the previous close; the branch is then on
``N'_k = N_k + I_k(tau)`` and the claim is split independent amount first. Segregated
independent amount stays outside the estate and is released by the independent-amount
component.

Each close from ``tau`` to ``t_x`` (or the mark after a liquidity failure). The claim is
re-marked with the value of the terminated transactions at today's close, against
derivative value, and the allowance re-measured, against credit loss: favourable moves are
recognised net of the allowance, adverse moves in full.

Close-out valuation ``t_x`` (at the open of ``tau`` when ``t_x = tau - 1``). The settlement
amount ``N_k = V_k(t_x) + U_k - R_k + Q_k`` is fixed and must equal the claim. If
``N'_k > 0`` the claim stays, with the allowance ``(1 - rho_R) N'_k``: the asset carried is
the recovery claim ``rho_R N'_k`` and no further profit or loss arises. If ``N'_k <= 0`` the
claim moves to the close-out payable ``-N'_k``; when received margin is restricted it is
applied first to that amount and the part kept by set-off becomes free cash at the cash
deadline of the fixing day. The payable is an obligation of the fund at the cash deadline of
``t_x + 1``; non-payment is a liquidity failure. No recovery cash arrives inside the
horizon.

After a liquidity failure a close-out in progress is marked and fixed but not settled.

The component reports a ``CloseOutRecord`` for every default it determined. Amounts are
USD millions; the recovery rate is a decimal.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from marginbound.config.schema import Custody, FundConfig, ReceivedCashUse
from marginbound.counterparty.closeout import (
    CloseOutSettlement,
    check_recovery_rate,
    estate_claim,
    loss_allowance,
)
from marginbound.counterparty.types import (
    DEALER_DEFAULT_NOTICE,
    CloseOutDates,
    CloseOutRecord,
    CloseOutTiming,
    DefaultComponentFactory,
    DefaultSchedule,
    IndependentAmountOutcome,
    dealer_default_notice,
)
from marginbound.funding.actions import (
    independent_amount_contract,
    obligation_identifier,
    variation_margin_contract,
)
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import custodian
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.postings import (
    estate_claim_change,
    estate_claim_to_payable,
    loss_allowance_change,
)
from marginbound.institution.reconciliation import ReconciliationItem
from marginbound.institution.state import (
    STATE_TOLERANCE,
    NettingSetTermination,
    TerminationBalance,
)
from marginbound.margin.termination import TerminationSchedule, residue_entries, terminations
from marginbound.market.state import MarketState
from marginbound.simulation.components import Component, StepContext
from marginbound.simulation.errors import ComputationalError, InvalidInputError
from marginbound.simulation.obligations import (
    Obligation,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
    SettlementLeg,
)
from marginbound.simulation.plain import PlainValue
from marginbound.simulation.policy import TermValue

DEALER_DEFAULT: Final = "dealer_default"
"""Name of the dealer-default component and source of its notices and events."""
_ZERO: Final = 1e-12
"""Balances at or below this are treated as zero, USD millions."""
_VOIDABLE: Final = frozenset(
    {
        ObligationKind.VARIATION_MARGIN,
        ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH,
        ObligationKind.INDEPENDENT_AMOUNT_DELIVERY,
        ObligationKind.COLLATERAL_INTEREST,
    }
)
"""Obligations of the fund to a dealer that its default voids when not yet settled."""


def _balance(context: StepContext, kind: AccountType, key: str) -> float:
    return context.state.ledger.balance(Account(kind, key))


@dataclass(slots=True)
class _CloseOut:
    """A dealer default in progress on the path."""

    dealer: str
    dates: CloseOutDates
    recovery_rate: float
    termination: NettingSetTermination
    independent_amount: float
    """Value at the open of ``tau`` of the independent amount at the dealer's custodian,
    securities at the previous close's marks plus cash."""
    held_by_dealer: bool
    restricted: bool
    marked_value: float
    """Value of the terminated transactions at the last re-mark."""
    claim_independent_amount: float = 0.0
    """Independent amount held by the dealer and derecognised into the claim."""
    settlement: CloseOutSettlement | None = None
    restricted_applied: float = 0.0
    restricted_release: float = 0.0
    release_day: int | None = None
    payable_due: float = 0.0
    """Cash amount of the close-out payable left after restricted margin."""
    obligation: str | None = None
    payable_paid: bool = False
    claim: float = 0.0
    allowance: float = 0.0
    payable: float = 0.0
    ia_released_day: int | None = None
    last_day: int = 0
    voided: tuple[str, ...] = ()
    """Obligations to the dealer made void at the default."""
    voided_amount: float = 0.0
    by_termination: bool = False
    """The close-out amount was fixed by a NAV-decline termination before the default."""
    no_effect: bool = False
    """That termination had settled before the default: nothing remained with the dealer."""

    @property
    def fixed(self) -> bool:
        return self.settlement is not None

    def expected_claim(self) -> float:
        """The claim the ledger must carry."""
        if self.settlement is None:
            balances = self.termination.balances
            return estate_claim(
                self.marked_value,
                balances.unpaid,
                balances.received,
                balances.posted,
                self.claim_independent_amount,
            )
        return self.settlement.claim

    def as_record(self) -> dict[str, PlainValue]:
        return {
            "dealer": self.dealer,
            "dates": dict(self.dates.as_record()),
            "recovery_rate": self.recovery_rate,
            "balances": dict(self.termination.balances.as_record()),
            "independent_amount": self.independent_amount,
            "held_by_dealer": self.held_by_dealer,
            "claim_independent_amount": self.claim_independent_amount,
            "marked_value": self.marked_value,
            "settlement": None if self.settlement is None else dict(self.settlement.as_record()),
            "restricted_applied": self.restricted_applied,
            "restricted_release": self.restricted_release,
            "payable_due": self.payable_due,
            "obligation": self.obligation,
            "payable_paid": self.payable_paid,
            "claim": self.claim,
            "allowance": self.allowance,
            "payable": self.payable,
            "ia_released_day": self.ia_released_day,
            "last_day": self.last_day,
            "voided": list(self.voided),
            "voided_amount": self.voided_amount,
            "by_termination": self.by_termination,
            "no_effect": self.no_effect,
        }


class DealerDefaultComponent(Component):
    """Dealer default and close-out of one path.

    Args:
        schedule: Defaults of the path.
        margin_period: Close-out period ``M`` replacing each agreement's (a sensitivity);
            None keeps the agreements' terms.
        recovery_rate: Recovery rate replacing each agreement's (a sensitivity); None keeps
            the agreements' terms.
        name: Name of the component.

    Raises:
        CounterpartyError: If an override is invalid.
        InvalidInputError: If the schedule is not a DefaultSchedule.
    """

    def __init__(
        self,
        schedule: DefaultSchedule,
        *,
        margin_period: int | None = None,
        recovery_rate: float | None = None,
        name: str = DEALER_DEFAULT,
    ) -> None:
        super().__init__(name)
        if not isinstance(schedule, DefaultSchedule):
            raise InvalidInputError(f"expected a DefaultSchedule, got {schedule!r}")
        if margin_period is not None:
            CloseOutTiming(margin_period=margin_period)
        self.schedule = schedule
        self.margin_period = margin_period
        self.recovery_rate = None if recovery_rate is None else check_recovery_rate(recovery_rate)
        self._close_outs: dict[str, _CloseOut] = {}
        self._horizon = 0
        self._failure_day: int | None = None

    # Inputs -------------------------------------------------------------------------------

    def check_inputs(self, configuration: FundConfig, market_path: Sequence[MarketState]) -> None:
        """Refuse a schedule naming a dealer without an agreement or a default day beyond
        the horizon."""
        dealers = {agreement.dealer_id for agreement in configuration.agreements}
        horizon = configuration.time.horizon_days
        for item in self.schedule.defaults:
            if item.dealer not in dealers:
                raise InvalidInputError(f"no agreement with the defaulting dealer {item.dealer!r}")
            if item.day > horizon:
                raise InvalidInputError(
                    f"{item.dealer} defaults on day {item.day}, beyond the horizon of {horizon}"
                )
        self._horizon = horizon

    def timing(self, configuration: FundConfig, dealer: str) -> CloseOutTiming:
        """Close-out timing of a dealer's agreement with the component's close-out period."""
        terms = configuration.agreement(dealer).close_out
        return CloseOutTiming.from_terms(terms, self.margin_period)

    def recovery_of(self, configuration: FundConfig, dealer: str) -> float:
        """Recovery rate applied to a dealer's estate claim."""
        if self.recovery_rate is not None:
            return self.recovery_rate
        return configuration.agreement(dealer).close_out.recovery_rate

    # Hooks --------------------------------------------------------------------------------

    def open(self, context: StepContext) -> None:
        """On day 1, refuse a book with a trade cash flow inside the horizon or the
        close-out extension."""
        if context.day != 1:
            return
        state = context.state
        last = state.configuration.time.last_grid_date
        if state.portfolio.has_trade_cash_flow_between(context.date, last):
            raise InvalidInputError(
                f"a trade cash flow falls between {context.date.isoformat()} and "
                f"{last.isoformat()}, inside the horizon or the close-out extension"
            )

    def default_and_termination(self, context: StepContext) -> None:
        """Determine the defaults of the day and terminate their netting sets."""
        for dealer in self.schedule.defaults_on(context.day):
            self._default(context, dealer)

    def _default(self, context: StepContext, dealer: str) -> None:
        state = context.state
        config = state.configuration
        if dealer in self._close_outs:
            raise ComputationalError(f"{dealer} is already in default")
        unsettled = self._unsettled(context, dealer)
        if dealer in state.terminated_netting_sets():
            self._default_after_termination(context, dealer, unsettled)
            return
        if dealer not in state.netting_set_values():
            raise ComputationalError(f"{dealer} defaults without a netting set")
        if any(schedule.dealer == dealer for schedule in terminations(context.journal.notices)):
            raise ComputationalError(
                f"{dealer} defaults after its agreement terminated on NAV decline and before "
                "the close-out amount was fixed; the combination is not modelled"
            )
        voided, voided_amount = self._void(context, unsettled)
        agreement = config.agreement(dealer)
        dates = self.timing(config, dealer).dates(context.day)
        rate = self.recovery_of(config, dealer)
        independent_amount = _independent_amount_value(context, dealer)
        contract = variation_margin_contract(dealer)
        residue = residue_entries(
            state, dealer, contract, day=context.day, position=context.position
        )
        if residue:
            context.post(residue)
            context.record(self.name, "rounding_residue_moved", {"dealer": dealer})
        termination = state.terminate_netting_set(
            dealer,
            day=context.day,
            position=context.position,
            interest_contract=contract,
            into=TerminationBalance.ESTATE_CLAIM,
            recovery_rate=rate,
        )
        item = _CloseOut(
            dealer=dealer,
            dates=dates,
            recovery_rate=rate,
            termination=termination,
            independent_amount=independent_amount,
            held_by_dealer=agreement.independent_amount.custody is Custody.HELD_BY_DEALER,
            restricted=(agreement.variation_margin.received_cash_use is ReceivedCashUse.RESTRICTED),
            marked_value=termination.balances.value,
            last_day=context.day,
            voided=voided,
            voided_amount=voided_amount,
        )
        self._close_outs[dealer] = item
        if item.held_by_dealer:
            item.claim_independent_amount = _derecognise_independent_amount(context, dealer)
            self._remeasure(context, item)
        if independent_amount <= _ZERO and not item.held_by_dealer:
            item.ia_released_day = context.day - 1
        context.give_notice(self.name, DEALER_DEFAULT_NOTICE, dealer_default_notice(dealer, dates))
        context.record(
            self.name,
            "dealer_default",
            {
                "dealer": dealer,
                **dates.as_record(),
                "recovery_rate": rate,
                "claim": _balance(context, AccountType.CLAIM_ON_ESTATE, dealer),
                "allowance": _balance(context, AccountType.LOSS_ALLOWANCE, dealer),
                "independent_amount": independent_amount,
                "voided": list(voided),
            },
        )
        if dates.fixed_at_open:
            self._fix(context, item)

    @staticmethod
    def _unsettled(context: StepContext, dealer: str) -> tuple[Obligation, ...]:
        """Obligations of the fund to the dealer that its default voids: margin,
        independent-amount and collateral-interest obligations outstanding or overdue.

        Raises:
            ComputationalError: If another obligation to the dealer is overdue: a close-out
                amount owed to a dealer in default is not modelled as void.
        """
        found: list[Obligation] = []
        for obligation in context.book.known_outstanding():
            if obligation.counterparty != dealer:
                continue
            if obligation.kind in _VOIDABLE:
                found.append(obligation)
            elif context.book.status(obligation.identifier) is ObligationStatus.OVERDUE:
                raise ComputationalError(
                    f"{dealer} defaults with {obligation.identifier} overdue to it; an unpaid "
                    "close-out amount owed to a dealer in default is not modelled"
                )
        return tuple(found)

    def _void(
        self, context: StepContext, obligations: Sequence[Obligation]
    ) -> tuple[tuple[str, ...], float]:
        """Mark the obligations void; returns their identifiers and total amount."""
        for obligation in obligations:
            context.void_obligation(obligation.identifier)
        if obligations:
            context.record(
                self.name,
                "obligations_void",
                {"obligations": [o.identifier for o in obligations]},
            )
        identifiers = tuple(o.identifier for o in obligations)
        return identifiers, math.fsum(o.transferred for o in obligations)

    def _default_after_termination(
        self, context: StepContext, dealer: str, unsettled: Sequence[Obligation]
    ) -> None:
        """Default of a dealer whose agreement terminated on NAV decline and whose close-out
        amount was fixed before the default."""
        state = context.state
        config = state.configuration
        termination = state.terminated_netting_sets()[dealer]
        schedules = [s for s in terminations(context.journal.notices) if s.dealer == dealer]
        if termination.balance is not TerminationBalance.CLOSE_OUT or len(schedules) != 1:
            raise ComputationalError(f"{dealer}: its netting set ended without a close-out")
        schedule = schedules[0]
        agreement = config.agreement(dealer)
        held_by_dealer = agreement.independent_amount.custody is Custody.HELD_BY_DEALER
        independent_amount = _independent_amount_value(context, dealer)
        if held_by_dealer and independent_amount > _ZERO:
            raise ComputationalError(
                f"{dealer} defaults after a NAV-decline termination with independent amount "
                "still held by it; the combination is not modelled"
            )
        receivable = _balance(context, AccountType.CLOSE_OUT_RECEIVABLE, dealer)
        payable = _balance(context, AccountType.CLOSE_OUT_PAYABLE, dealer)
        restricted = _balance(context, AccountType.RESTRICTED_CASH, dealer)
        past_settlement = context.day > schedule.settlement_day
        settled = past_settlement and max(receivable, payable, restricted) <= _ZERO
        if past_settlement and not settled:
            raise ComputationalError(
                f"{dealer} defaults with its NAV-decline close-out unsettled after its "
                "settlement day; the combination is not modelled"
            )
        voided, voided_amount = self._void(context, unsettled)
        rate = self.recovery_of(config, dealer)
        dates = _termination_dates(self.timing(config, dealer), schedule, context.day)
        balances = termination.balances
        if settled:
            item = _CloseOut(
                dealer=dealer,
                dates=dates,
                recovery_rate=rate,
                termination=termination,
                independent_amount=independent_amount,
                held_by_dealer=held_by_dealer,
                restricted=False,
                marked_value=0.0,
                settlement=CloseOutSettlement(0.0, 0.0, 0.0, 0.0, rate),
                ia_released_day=context.day - 1,
                last_day=context.day,
                voided=voided,
                voided_amount=voided_amount,
                by_termination=True,
                no_effect=True,
            )
            self._close_outs[dealer] = item
            context.record(
                self.name,
                "dealer_default_after_settled_termination",
                {"dealer": dealer, "default_day": context.day, "voided": list(voided)},
            )
            return
        settlement = CloseOutSettlement(
            value=balances.value,
            unpaid=balances.unpaid,
            received=balances.received,
            posted=balances.posted,
            recovery_rate=rate,
        )
        amount = receivable - payable
        if abs(settlement.branch_amount - amount) > STATE_TOLERANCE:
            raise ComputationalError(
                f"{dealer}: the close-out balance {amount!r} differs from the termination's "
                f"settlement amount {settlement.branch_amount!r}"
            )
        item = _CloseOut(
            dealer=dealer,
            dates=dates,
            recovery_rate=rate,
            termination=termination,
            independent_amount=independent_amount,
            held_by_dealer=held_by_dealer,
            restricted=(agreement.variation_margin.received_cash_use is ReceivedCashUse.RESTRICTED),
            marked_value=balances.value,
            settlement=settlement,
            last_day=context.day,
            voided=voided,
            voided_amount=voided_amount,
            by_termination=True,
        )
        self._close_outs[dealer] = item
        if receivable > _ZERO:
            context.post(
                (
                    Entry(
                        day=context.day,
                        position=context.position,
                        category=EntryCategory.RECLASSIFICATION,
                        debit=Account(AccountType.CLAIM_ON_ESTATE, dealer),
                        credit=Account(AccountType.CLOSE_OUT_RECEIVABLE, dealer),
                        amount=receivable,
                        contract=dealer,
                        memo="close-out receivable of the dealer in default becomes a claim on "
                        "its estate",
                    ),
                )
            )
            self._remeasure(context, item)
            if restricted > _ZERO:
                item.restricted_release = restricted
                item.release_day = context.day
        item.payable_due = _balance(context, AccountType.CLOSE_OUT_PAYABLE, dealer)
        if independent_amount <= _ZERO:
            item.ia_released_day = context.day - 1
        context.give_notice(self.name, DEALER_DEFAULT_NOTICE, dealer_default_notice(dealer, dates))
        context.record(
            self.name,
            "dealer_default_after_termination",
            {
                "dealer": dealer,
                **dates.as_record(),
                "recovery_rate": rate,
                "settlement_amount": settlement.branch_amount,
                "claim": _balance(context, AccountType.CLAIM_ON_ESTATE, dealer),
                "allowance": _balance(context, AccountType.LOSS_ALLOWANCE, dealer),
                "independent_amount": independent_amount,
                "voided": list(voided),
            },
        )

    def notifications(self, context: StepContext) -> None:
        """Notify the close-out payable due at today's cash deadline."""
        for item in self._close_outs.values():
            if item.dates.payment_day != context.day or item.payable_due <= _ZERO:
                continue
            if item.obligation is not None or item.by_termination:
                continue
            identifier = obligation_identifier(
                self.name, ObligationKind.CLOSE_OUT, context.day, item.dealer
            )
            payable = Account(AccountType.CLOSE_OUT_PAYABLE, item.dealer)
            context.add_obligation(
                Obligation(
                    identifier=identifier,
                    day=context.day,
                    kind=ObligationKind.CLOSE_OUT,
                    counterparty=item.dealer,
                    amount=item.payable_due,
                    form=ObligationForm.CASH,
                    contract=item.dealer,
                    settlement=(
                        SettlementLeg(EntryCategory.CLOSE_OUT_PAID, payable, item.payable_due),
                    ),
                )
            )
            item.obligation = identifier

    def close(self, context: StepContext) -> None:
        """Re-mark the claims at today's close and fix the close-outs valued today."""
        self._mark_claims(context)

    def mark(self, context: StepContext) -> None:
        """After a liquidity failure: re-mark and fix the claims, without settlement."""
        self._mark_claims(context)

    def cash_receipts(self, context: StepContext) -> None:
        """Release restricted margin kept by set-off on a close-out fixed today."""
        entries: list[Entry] = []
        for item in self._close_outs.values():
            if item.release_day != context.day or item.restricted_release <= _ZERO:
                continue
            entries.append(
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.RESTRICTED_MARGIN_RELEASED,
                    debit=FREE_CASH,
                    credit=Account(AccountType.RESTRICTED_CASH, item.dealer),
                    amount=item.restricted_release,
                    contract=item.dealer,
                    memo="received margin kept by set-off at close-out becomes free",
                )
            )
        context.post(entries)

    def reconciliation(self, context: StepContext) -> Sequence[ReconciliationItem]:
        """Per dealer in default: the claim equals its definition, the allowance equals
        ``(1 - rho_R) max(claim, 0)`` and the close-out payable equals what is owed and
        unpaid."""
        if context.post_failure and self._failure_day is None:
            self._failure_day = context.day
        items: list[ReconciliationItem] = []
        for item in self._close_outs.values():
            self._snapshot(context, item)
            dealer = item.dealer
            items.append(
                ReconciliationItem(
                    f"dealer_default.claim.{dealer}",
                    item.claim,
                    item.expected_claim(),
                    STATE_TOLERANCE,
                )
            )
            items.append(
                ReconciliationItem(
                    f"dealer_default.allowance.{dealer}",
                    item.allowance,
                    loss_allowance(item.claim, item.recovery_rate),
                    STATE_TOLERANCE,
                )
            )
            owed = 0.0 if item.payable_paid else item.payable_due
            items.append(
                ReconciliationItem(
                    f"dealer_default.payable.{dealer}", item.payable, owed, STATE_TOLERANCE
                )
            )
        return items

    def terms_in_force(self, context: StepContext) -> Mapping[str, TermValue]:
        """Close-out terms of each dealer in default: dates, whether fixed, the settlement
        amount and the cash the fund pays."""
        terms: dict[str, TermValue] = {}
        for dealer, item in self._close_outs.items():
            settlement = item.settlement
            terms[f"in_default.{dealer}"] = True
            terms[f"default_day.{dealer}"] = item.dates.default_day
            terms[f"valuation_day.{dealer}"] = item.dates.valuation_day
            terms[f"payment_day.{dealer}"] = item.dates.payment_day
            terms[f"ia_release_day.{dealer}"] = item.dates.ia_release_day
            terms[f"ia_free_day.{dealer}"] = item.dates.ia_free_day
            terms[f"fixed.{dealer}"] = settlement is not None
            terms[f"settlement_amount.{dealer}"] = (
                None if settlement is None else settlement.branch_amount
            )
            terms[f"fund_payment.{dealer}"] = item.payable_due if settlement is not None else None
        return terms

    # Claims -------------------------------------------------------------------------------

    def _mark_claims(self, context: StepContext) -> None:
        state = context.state
        for item in self._close_outs.values():
            dates = item.dates
            if item.fixed or not dates.default_day <= context.day <= dates.valuation_day:
                continue
            value = state.terminated_value(item.dealer)
            change = value - item.marked_value
            context.post(estate_claim_change(context.day, context.position, item.dealer, change))
            item.marked_value = value
            self._remeasure(context, item)
            if context.day == dates.valuation_day:
                self._fix(context, item)

    @staticmethod
    def _remeasure(context: StepContext, item: _CloseOut) -> None:
        dealer = item.dealer
        claim = _balance(context, AccountType.CLAIM_ON_ESTATE, dealer)
        allowance = _balance(context, AccountType.LOSS_ALLOWANCE, dealer)
        target = loss_allowance(claim, item.recovery_rate)
        context.post(
            loss_allowance_change(context.day, context.position, dealer, target - allowance)
        )

    def _fix(self, context: StepContext, item: _CloseOut) -> None:
        """Fix the settlement amount at the close-out valuation."""
        dealer = item.dealer
        balances = item.termination.balances
        settlement = CloseOutSettlement(
            value=item.marked_value,
            unpaid=balances.unpaid,
            received=balances.received,
            posted=balances.posted,
            recovery_rate=item.recovery_rate,
            independent_amount=item.claim_independent_amount,
        )
        claim = _balance(context, AccountType.CLAIM_ON_ESTATE, dealer)
        if abs(claim - settlement.branch_amount) > STATE_TOLERANCE:
            raise ComputationalError(
                f"{dealer}: the estate claim {claim!r} differs from the settlement amount "
                f"{settlement.branch_amount!r}"
            )
        item.settlement = settlement
        entries: list[Entry] = []
        owed = 0.0
        if settlement.branch_amount <= 0.0:
            owed = -claim if claim < 0.0 else 0.0
            entries.extend(estate_claim_to_payable(context.day, context.position, dealer, owed))
        restricted = _balance(context, AccountType.RESTRICTED_CASH, dealer)
        if item.restricted and restricted > _ZERO and not context.post_failure:
            applied = min(restricted, owed)
            if applied > _ZERO:
                entries.append(
                    Entry(
                        day=context.day,
                        position=context.position,
                        category=EntryCategory.NON_CASH_SETTLEMENT,
                        debit=Account(AccountType.CLOSE_OUT_PAYABLE, dealer),
                        credit=Account(AccountType.RESTRICTED_CASH, dealer),
                        amount=applied,
                        contract=dealer,
                        memo="received margin held restricted applied to the close-out amount",
                    )
                )
            else:
                applied = 0.0
            item.restricted_applied = applied
            item.restricted_release = restricted - applied
            item.release_day = context.day
        context.post(entries)
        item.payable_due = _balance(context, AccountType.CLOSE_OUT_PAYABLE, dealer)
        item.payable_paid = settlement.fund_payment > _ZERO and item.payable_due <= _ZERO
        context.record(self.name, "close_out_fixed", {"dealer": dealer, **settlement.as_record()})

    def _snapshot(self, context: StepContext, item: _CloseOut) -> None:
        dealer = item.dealer
        item.claim = _balance(context, AccountType.CLAIM_ON_ESTATE, dealer)
        item.allowance = _balance(context, AccountType.LOSS_ALLOWANCE, dealer)
        item.payable = _balance(context, AccountType.CLOSE_OUT_PAYABLE, dealer)
        item.last_day = context.day
        if item.obligation is not None:
            item.payable_paid = context.book.status(item.obligation) is ObligationStatus.PAID
        elif item.by_termination and item.payable_due > _ZERO:
            # Paid by the termination's settlement: free cash and restricted margin applied.
            item.payable_paid = context.day >= item.dates.payment_day and item.payable <= _ZERO
        if (
            item.ia_released_day is None
            and not item.held_by_dealer
            and context.day >= item.dates.ia_release_day
            and not _independent_amount_held(context, dealer)
        ):
            item.ia_released_day = context.day

    # Records ------------------------------------------------------------------------------

    def close_out_records(self) -> tuple[CloseOutRecord, ...]:
        """Close-out record of every default determined on the path, by default day, then
        dealer, as of the last day reconciled."""
        records: list[CloseOutRecord] = []
        for item in sorted(
            self._close_outs.values(), key=lambda c: (c.dates.default_day, c.dealer)
        ):
            records.append(self._record(item))
        return tuple(records)

    def _record(self, item: _CloseOut) -> CloseOutRecord:
        balances = item.termination.balances
        settlement = item.settlement
        tau = item.dates.default_day
        outcome: IndependentAmountOutcome
        free_day: int | None
        if item.no_effect or item.independent_amount <= _ZERO:
            outcome, free_day, trapped = IndependentAmountOutcome.NOT_HELD, tau, 0
        elif item.held_by_dealer:
            outcome, free_day, trapped = IndependentAmountOutcome.APPLIED_TO_CLAIM, None, 0
        elif item.ia_released_day is not None:
            released = item.ia_released_day + 1
            outcome, free_day, trapped = (
                IndependentAmountOutcome.RELEASED,
                released,
                max(released - tau, 0),
            )
        else:
            outcome, free_day = IndependentAmountOutcome.TRAPPED, None
            trapped = item.last_day + 1 - tau
        horizon = self._horizon if self._horizon else item.last_day
        failure = self._failure_day
        settled = (
            settlement is not None
            and item.dates.settles_in_horizon(horizon)
            and (settlement.fund_payment <= _ZERO or item.payable_paid)
            and (failure is None or failure >= item.dates.payment_day)
        )
        kept = not item.no_effect
        return CloseOutRecord(
            dealer=item.dealer,
            dates=item.dates,
            value_at_default=balances.value if kept else 0.0,
            received=balances.received if kept else 0.0,
            posted=balances.posted if kept else 0.0,
            unpaid=balances.unpaid if kept else 0.0,
            independent_amount=item.independent_amount,
            fixed=settlement is not None,
            replacement_cost=None if settlement is None else settlement.replacement_cost,
            settlement_amount=None if settlement is None else settlement.branch_amount,
            fund_payable=0.0 if settlement is None else settlement.fund_payment,
            payable_paid=item.payable_paid,
            loss_replacement_cost=0.0 if settlement is None else settlement.loss_replacement_cost,
            loss_posted_collateral=(
                0.0 if settlement is None else settlement.loss_posted_collateral
            ),
            recovery_claim=0.0 if settlement is None else settlement.recovery_claim,
            credit_loss=item.allowance,
            claim_outstanding=None if settlement is not None else item.claim - item.allowance,
            ia_free_day=free_day,
            ia_trapped_days=trapped,
            settled_in_horizon=settled,
            loss_independent_amount=(
                0.0 if settlement is None else settlement.loss_independent_amount
            ),
            recovery_independent_amount=(
                0.0 if settlement is None else settlement.recovery_independent_amount
            ),
            ia_outcome=outcome,
            voided_obligations=item.voided,
            voided_amount=item.voided_amount,
            terminated_before_default=item.by_termination,
        )

    def settlements(self) -> Mapping[str, CloseOutSettlement]:
        """Settlement of every close-out fixed on the path, by dealer."""
        return {
            dealer: item.settlement
            for dealer, item in self._close_outs.items()
            if item.settlement is not None
        }

    @property
    def failure_day(self) -> int | None:
        """Day of the path's liquidity failure, as reconciled; None without one."""
        return self._failure_day

    def defaults_determined(self) -> tuple[str, ...]:
        """Dealers whose default was determined on the path, in order."""
        return tuple(self._close_outs)

    def defaults_not_determined(self) -> tuple[str, ...]:
        """Dealers of the schedule whose default day was not reached with the path
        settling: after a liquidity failure nothing is determined."""
        return tuple(
            item.dealer for item in self.schedule.defaults if item.dealer not in self._close_outs
        )

    def export_state(self) -> dict[str, PlainValue]:
        """Private state as plain data."""
        return {
            "schedule": [
                {"dealer": d.dealer, "day": d.day, "forced": d.forced}
                for d in self.schedule.defaults
            ],
            "margin_period": self.margin_period,
            "recovery_rate": self.recovery_rate,
            "close_outs": {dealer: item.as_record() for dealer, item in self._close_outs.items()},
        }

    @classmethod
    def factory(
        cls,
        *,
        margin_period: int | None = None,
        recovery_rate: float | None = None,
        name: str = DEALER_DEFAULT,
    ) -> DefaultComponentFactory:
        """A factory of fresh components for each path's schedule, with the given
        sensitivities.

        Raises:
            CounterpartyError: If an override is invalid.
        """
        if margin_period is not None:
            CloseOutTiming(margin_period=margin_period)
        rate = None if recovery_rate is None else check_recovery_rate(recovery_rate)

        def build(schedule: DefaultSchedule) -> Component:
            return cls(schedule, margin_period=margin_period, recovery_rate=rate, name=name)

        return build


def default_component_factory(
    *,
    margin_period: int | None = None,
    recovery_rate: float | None = None,
) -> DefaultComponentFactory:
    """Factory of dealer-default components with the agreements' close-out terms, or with
    the close-out period and recovery rate of a sensitivity.

    Raises:
        CounterpartyError: If an override is invalid.
    """
    return DealerDefaultComponent.factory(margin_period=margin_period, recovery_rate=recovery_rate)


# Helpers ----------------------------------------------------------------------------------


def _termination_dates(
    timing: CloseOutTiming, schedule: TerminationSchedule, default_day: int
) -> CloseOutDates:
    """Close-out dates of a default after a NAV-decline termination whose amount was fixed
    before it: the termination's valuation and settlement days, collateral last settled
    before the termination, and segregated independent amount released on
    ``max(tau + 5, t_x + 1)``."""
    valuation = schedule.valuation_day
    release = max(
        default_day + timing.ia_return_lag, valuation + timing.ia_return_after_valuation_lag
    )
    return CloseOutDates(
        default_day=default_day,
        collateral_day=max(
            schedule.termination_day - timing.collateral_lag, timing.collateral_floor_day
        ),
        valuation_day=valuation,
        payment_day=schedule.settlement_day,
        ia_release_day=release,
        ia_free_day=release + timing.ia_free_lag,
        margin_period=timing.margin_period,
    )


def _independent_amount_value(context: StepContext, dealer: str) -> float:
    """Value at the dealer's custodian, securities at the marks of the previous close plus
    cash, USD millions."""
    state = context.state
    location = custodian(dealer)
    values = [
        quantity * state.line_mark(line).dirty_per_unit
        for (line, held_at), quantity in state.inventory.holdings().items()
        if held_at == location and quantity > 0.0
    ]
    values.append(_balance(context, AccountType.CASH_INDEPENDENT_AMOUNT, dealer))
    return math.fsum(values)


def _independent_amount_held(context: StepContext, dealer: str) -> bool:
    """True while securities or cash remain at the dealer's custodian."""
    location = custodian(dealer)
    for (_, held_at), quantity in context.state.inventory.holdings().items():
        if held_at == location and quantity > _ZERO:
            return True
    return _balance(context, AccountType.CASH_INDEPENDENT_AMOUNT, dealer) > _ZERO


def _derecognise_independent_amount(context: StepContext, dealer: str) -> float:
    """Derecognise an independent amount held by the dealer into the claim on the estate:
    securities at the previous close's marks, cash, and interest accrued on the cash.
    Returns the value derecognised, USD millions."""
    state = context.state
    location = custodian(dealer)
    claim = Account(AccountType.CLAIM_ON_ESTATE, dealer)
    entries: list[Entry] = []
    deliveries: list[tuple[str, float]] = []

    def entry(credit: Account, amount: float, memo: str) -> None:
        if amount > 0.0:
            entries.append(
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.DERECOGNITION,
                    debit=claim,
                    credit=credit,
                    amount=amount,
                    contract=dealer,
                    memo=memo,
                )
            )

    for (line, held_at), quantity in state.inventory.holdings().items():
        if held_at != location or quantity <= 0.0:
            continue
        unit = state.line_mark(line).dirty_per_unit
        entry(
            Account(AccountType.SECURITIES, line),
            quantity * unit,
            "independent amount held by the dealer joins the estate claim",
        )
        deliveries.append((line, quantity))
    cash = _balance(context, AccountType.CASH_INDEPENDENT_AMOUNT, dealer)
    entry(
        Account(AccountType.CASH_INDEPENDENT_AMOUNT, dealer),
        cash,
        "cash independent amount held by the dealer joins the estate claim",
    )
    contract = independent_amount_contract(dealer)
    interest = _balance(context, AccountType.COLLATERAL_INTEREST_RECEIVABLE, contract)
    entry(
        Account(AccountType.COLLATERAL_INTEREST_RECEIVABLE, contract),
        interest,
        "interest on the cash independent amount joins the estate claim",
    )
    context.post(entries)
    for line, quantity in deliveries:
        state.inventory.deliver(
            context.day,
            context.position,
            line,
            quantity,
            location,
            "independent amount held by the defaulted dealer applied to its estate claim",
        )
    return math.fsum(e.amount for e in entries)


__all__ = [
    "DEALER_DEFAULT",
    "DealerDefaultComponent",
    "default_component_factory",
]
