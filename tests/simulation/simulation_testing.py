"""Settings, a test component and a recording policy for the event-engine tests.

Plain setting: the reference configuration with zero Treasury rates, SOFR spread and
overnight rate. Every note is priced at 100 with a zero coupon, the forwards' strike equals
the opening index and nothing drifts on the flat path, so free cash stays at 10.00 and NAV
at 100.00 unless a test moves them. The swaps' annuity-style fixed-leg duration is 3.02
years on the plain curve, inside their 2-to-5-year bucket, so the duration-bucket check
holds; the independent-amount requirements stay at 3.60 and 2.10.

Reference setting: the reference configuration at the calibrated as-of inputs.

``InjectingComponent`` notifies given obligations, posts given cash inflows (variation
margin received, NAV-neutral) and records every hook call. It delivers repo-pool top-ups
in free T2 at the prior-close mark and executes ``Pledge`` actions (free to repo pool).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import ClassVar

from marginbound.calibration.parameters import ParameterFile, read_parameters
from marginbound.config.schema import FundConfig, load_fund_config
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.opening import OpenedInstitution, open_institution
from marginbound.institution.positions import EventPosition
from marginbound.market.state import MarketState, flat_path
from marginbound.simulation import (
    Action,
    ActionHandler,
    Component,
    ComputationalError,
    Obligation,
    ObligationForm,
    ObligationKind,
    Observation,
    ResourceClaim,
    SecuritiesHandler,
    SettlementLeg,
    StepContext,
    Validation,
)

ROOT = Path(__file__).resolve().parents[2]
DEALER_A = "dealer_a"
DEALER_B = "dealer_b"
LENDER = "repo_lender"
TOLERANCE = 1e-9


@cache
def reference_config() -> FundConfig:
    """The reference fund configuration."""
    return load_fund_config(ROOT / "config" / "reference.json")


@cache
def reference_parameters() -> ParameterFile:
    """The calibrated parameter file."""
    return read_parameters(ROOT / "data" / "calibration" / "parameters.json")


@cache
def plain_parameters() -> ParameterFile:
    """The calibrated parameter file with zero rates, zero spread and zero overnight rate."""
    base = reference_parameters()
    overnight = base.as_of.overnight.model_copy(
        update={
            "fixings": tuple(0.0 for _ in base.as_of.overnight.fixings),
            "r_on": 0.0,
            "r_cc": 0.0,
            "sensitivity_fixing": 0.0,
            "sensitivity_r_cc": 0.0,
        }
    )
    as_of = base.as_of.model_copy(
        update={
            "node_values": tuple(0.0 for _ in base.as_of.node_values),
            "overnight": overnight,
            "short_spread": 0.0,
        }
    )
    spread = base.swap_spread.model_copy(update={"long_spread": 0.0})
    return base.model_copy(update={"as_of": as_of, "swap_spread": spread})


def open_reference() -> OpenedInstitution:
    """Opened reference institution at the calibrated as-of inputs."""
    return open_institution(reference_config(), reference_parameters())


def open_plain() -> OpenedInstitution:
    """Opened reference configuration in the plain setting."""
    return open_institution(reference_config(), plain_parameters())


def flat(opened: OpenedInstitution) -> tuple[MarketState, ...]:
    """Flat market path of an opened institution, every grid day."""
    return flat_path(opened.state.market_state, opened.state.grid)


def shifted(
    path: Sequence[MarketState],
    first_day: int,
    *,
    equity_factor: float = 1.0,
    node_shift: tuple[float, ...] | None = None,
) -> tuple[MarketState, ...]:
    """``path`` with the closes from ``first_day`` on moved: the index scaled and the node
    rates shifted; the dates and overnight rates are unchanged."""
    moved: list[MarketState] = []
    for state in path:
        if state.day < first_day:
            moved.append(state)
            continue
        rates = state.node_rates
        if node_shift is not None:
            rates = tuple(r + dr for r, dr in zip(rates, node_shift, strict=True))
        moved.append(
            dataclasses.replace(
                state, equity_index=state.equity_index * equity_factor, node_rates=rates
            )
        )
    return tuple(moved)


# Obligations ---------------------------------------------------------------------------


def _cash(
    identifier: str,
    day: int,
    kind: ObligationKind,
    counterparty: str,
    amount: float,
    category: EntryCategory,
    debit: Account,
) -> Obligation:
    return Obligation(
        identifier=identifier,
        day=day,
        kind=kind,
        counterparty=counterparty,
        amount=amount,
        form=ObligationForm.CASH,
        contract=f"test_{kind}",
        settlement=(SettlementLeg(category, debit, amount),),
    )


def variation_margin(identifier: str, day: int, dealer: str, amount: float) -> Obligation:
    """Variation margin delivered to a dealer: cash to the margin-posted asset."""
    return _cash(
        identifier,
        day,
        ObligationKind.VARIATION_MARGIN,
        dealer,
        amount,
        EntryCategory.VARIATION_MARGIN_POSTED,
        Account(AccountType.VARIATION_MARGIN_POSTED, dealer),
    )


def repo_deficit_cash(identifier: str, day: int, amount: float) -> Obligation:
    """Cash part of a repo coverage deficit: cash to margin held by the lender."""
    return _cash(
        identifier,
        day,
        ObligationKind.REPO_DEFICIT_CASH,
        LENDER,
        amount,
        EntryCategory.CASH_MARGIN_DELIVERED,
        Account(AccountType.CASH_MARGIN_REPO_LENDER),
    )


def standby_deficit_cash(identifier: str, day: int, amount: float) -> Obligation:
    """Cash part of a standby coverage deficit: cash to margin held by the standby lender."""
    return _cash(
        identifier,
        day,
        ObligationKind.STANDBY_DEFICIT_CASH,
        "standby_lender",
        amount,
        EntryCategory.CASH_MARGIN_DELIVERED,
        Account(AccountType.CASH_MARGIN_STANDBY_LENDER),
    )


def independent_amount_cash(identifier: str, day: int, dealer: str, amount: float) -> Obligation:
    """Cash part of an independent-amount deficit: cash to the dealer's custodian."""
    return _cash(
        identifier,
        day,
        ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH,
        dealer,
        amount,
        EntryCategory.CASH_INDEPENDENT_AMOUNT_DELIVERED,
        Account(AccountType.CASH_INDEPENDENT_AMOUNT, dealer),
    )


def principal_repaid(
    identifier: str, day: int, tranche: str, amount: float, kind: ObligationKind
) -> Obligation:
    """Repo principal repaid on a tranche at the secured-funding payments."""
    return _cash(
        identifier,
        day,
        kind,
        LENDER,
        amount,
        EntryCategory.REPO_PRINCIPAL_REPAID,
        Account(AccountType.REPO_PRINCIPAL, tranche),
    )


def repo_top_up(identifier: str, day: int, value: float) -> Obligation:
    """Securities delivered to the repo pool, value at the prior-close mark."""
    return Obligation(
        identifier=identifier,
        day=day,
        kind=ObligationKind.REPO_POOL_TOP_UP,
        counterparty=LENDER,
        amount=value,
        form=ObligationForm.SECURITIES,
        contract="test_repo_pool",
    )


# Actions and handlers -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Pledge(Action):
    """Move a free quantity of a line to the repo pool at the decision position."""

    kind: ClassVar[str] = "pledge"
    line: str
    quantity: float


class PledgeHandler:
    """Accepts a pledge of at most the free quantity; moves it at the decision position."""

    def validate(self, action: Action, context: StepContext) -> Validation:
        if not isinstance(action, Pledge):
            return Validation.reject("not a pledge")
        if not action.quantity > 0.0:
            return Validation.reject("a pledge has a positive quantity")
        if action.quantity > context.state.inventory.free(action.line):
            return Validation.reject("more than the free quantity")
        return Validation.accept(ResourceClaim(securities=((action.line, FREE, action.quantity),)))

    def accept(self, action: Action, context: StepContext) -> None:
        if not isinstance(action, Pledge):
            raise ComputationalError("not a pledge")
        context.state.inventory.move(
            context.day,
            context.position,
            action.line,
            action.quantity,
            FREE,
            REPO_POOL,
            "test pledge",
        )


class FreeLineDelivery:
    """Delivers a top-up in free units of one line, valued at the prior-close mark."""

    def __init__(self, line: str) -> None:
        self.line = line

    def deliverable(self, obligation: Obligation, context: StepContext) -> float:
        unit = context.state.line_mark(self.line).dirty_per_unit
        return context.state.inventory.free(self.line) * unit

    def deliver(self, obligation: Obligation, context: StepContext) -> None:
        unit = context.state.line_mark(self.line).dirty_per_unit
        quantity = min(obligation.amount / unit, context.state.inventory.free(self.line))
        context.state.inventory.move(
            context.day, context.position, self.line, quantity, FREE, REPO_POOL, "test top-up"
        )


# Component --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Inflow:
    """Cash received on a day at a position, USD millions."""

    day: int
    position: EventPosition
    amount: float
    dealer: str = DEALER_A


class InjectingComponent(Component):
    """Notifies obligations, posts inflows, requires decisions and records its calls."""

    def __init__(
        self,
        obligations: Sequence[tuple[int, Obligation]] = (),
        inflows: Sequence[Inflow] = (),
        *,
        name: str = "injector",
        raise_at: tuple[int, str] | None = None,
        required: Sequence[tuple[int, frozenset[str]]] = (),
    ) -> None:
        super().__init__(name)
        self.obligations = tuple(obligations)
        self.inflows = tuple(inflows)
        self.raise_at = raise_at
        self.required = tuple(required)
        self.calls: list[tuple[int, str, bool]] = []

    def _call(self, context: StepContext, hook: str) -> None:
        self.calls.append((context.day, hook, context.post_failure))
        if self.raise_at == (context.day, hook):
            raise ComputationalError(f"test component cannot compute {hook} on day {context.day}")

    def _receive(self, context: StepContext) -> None:
        entries = [
            Entry(
                day=context.day,
                position=context.position,
                category=EntryCategory.VARIATION_MARGIN_RECEIVED,
                debit=FREE_CASH,
                credit=Account(AccountType.VARIATION_MARGIN_RECEIVED, inflow.dealer),
                amount=inflow.amount,
                contract="test_inflow",
            )
            for inflow in self.inflows
            if inflow.day == context.day and inflow.position is context.position
        ]
        context.post(entries)

    def open(self, context: StepContext) -> None:
        self._call(context, "open")

    def default_and_termination(self, context: StepContext) -> None:
        self._call(context, "default_and_termination")

    def scheduled_flows(self, context: StepContext) -> None:
        self._call(context, "scheduled_flows")

    def notifications(self, context: StepContext) -> None:
        self._call(context, "notifications")
        for day, obligation in self.obligations:
            if day == context.day:
                context.add_obligation(obligation)
        for day, kinds in self.required:
            if day == context.day:
                context.require_decision(self.name, "test decision", kinds)

    def securities_inflows(self, context: StepContext) -> None:
        self._call(context, "securities_inflows")
        self._receive(context)

    def unwinds(self, context: StepContext) -> None:
        self._call(context, "unwinds")

    def draws(self, context: StepContext) -> None:
        self._call(context, "draws")

    def securities_deadline(self, context: StepContext) -> None:
        self._call(context, "securities_deadline")

    def close(self, context: StepContext) -> None:
        self._call(context, "close")

    def cash_receipts(self, context: StepContext) -> None:
        self._call(context, "cash_receipts")
        self._receive(context)

    def mark(self, context: StepContext) -> None:
        self._call(context, "mark")

    def action_handlers(self) -> dict[str, ActionHandler]:
        return {Pledge.kind: PledgeHandler()}

    def securities_handlers(self) -> dict[ObligationKind, SecuritiesHandler]:
        return {ObligationKind.REPO_POOL_TOP_UP: FreeLineDelivery("T2")}

    def hooks_on(self, day: int) -> list[str]:
        """Hooks called on a day, in order."""
        return [hook for d, hook, _ in self.calls if d == day]


class RecordingPolicy:
    """Records every observation; proposes the actions a rule returns for it."""

    def __init__(self, rule: Callable[[Observation], Sequence[Action]] | None = None) -> None:
        self.rule = rule
        self.observations: list[Observation] = []
        self.decisions: list[tuple[Action, ...]] = []

    def decide(self, observation: Observation) -> Sequence[Action]:
        self.observations.append(observation)
        actions: tuple[Action, ...] = ()
        if self.rule is not None:
            actions = tuple(self.rule(observation))
        self.decisions.append(actions)
        return actions
