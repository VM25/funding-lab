"""Shared helpers of the dealer-default tests.

In the plain setting the forwards' strike equals the opening index and rates are zero, so
an index at ``f`` times its opening level values dealer A's netting set at
``-20 (f - 1)`` and dealer B's at ``-10 (f - 1)`` (short forwards of 20 and 10 on an index
at 100); the swaps value to zero. Variation margin is called on the previous close and
rounded on a 0.01 grid; a new delivery is rounded up.

``run_default`` runs one path with the standard components of a funding scenario, the
dealer-default component of a schedule at index 1 (right after the funding conditions),
and any further components appended; the policy holds by default, so that nothing but the
contract terms moves cash.

Other test folders import this module after putting this folder on the import path.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "funding"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

from collections.abc import Sequence
from dataclasses import dataclass

from counterparty_testing import conditions, flat

from marginbound.counterparty.default import DealerDefaultComponent
from marginbound.counterparty.types import DefaultComponentFactory, DefaultSchedule
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.state import InstitutionState
from marginbound.market.state import MarketState
from marginbound.simulation import (
    Component,
    HoldPolicy,
    Obligation,
    ObligationForm,
    ObligationKind,
    PathRecord,
    Policy,
    RunOptions,
    SettlementLeg,
    StepContext,
    run_path,
    standard_components,
)

NOTIONAL_A = 20.0
NOTIONAL_B = 10.0
ROUNDING = 0.01
GRID_GUARD = 1e-9

__all__ = [
    "NOTIONAL_A",
    "NOTIONAL_B",
    "DefaultPathRun",
    "Drain",
    "account",
    "delivered",
    "run_default",
    "value_a",
    "value_b",
]


def value_a(factor: float) -> float:
    """Dealer A's netting-set value in the plain setting at an index of ``factor`` times
    its opening level."""
    return -NOTIONAL_A * (factor - 1.0)


def value_b(factor: float) -> float:
    """Dealer B's netting-set value in the plain setting."""
    return -NOTIONAL_B * (factor - 1.0)


def delivered(amount: float) -> float:
    """A new variation-margin delivery: ``amount`` rounded up to the 0.01 grid."""
    return max(math.ceil(amount / ROUNDING - GRID_GUARD), 0) * ROUNDING


def account(state: InstitutionState, kind: AccountType, key: str | None = None) -> float:
    """Ledger balance of an account."""
    return state.ledger.balance(Account(kind, key))


class Drain(Component):
    """Notifies one cash obligation to the repo lender due at the cash deadline of ``day``,
    settled as cash margin delivered to it. By default of the class of a repo coverage
    deficit, paid before every dealer payment of that deadline; with another class (for
    example the commitment fee) no policy elects securities against it."""

    def __init__(
        self,
        day: int,
        amount: float,
        lender: str = "lender",
        kind: ObligationKind = ObligationKind.REPO_DEFICIT_CASH,
    ) -> None:
        super().__init__("drain")
        self.day = day
        self.amount = amount
        self.lender = lender
        self.kind = kind

    def notifications(self, context: StepContext) -> None:
        if context.day != self.day:
            return
        context.add_obligation(
            Obligation(
                identifier=f"drain.d{self.day}",
                day=self.day,
                kind=self.kind,
                counterparty=self.lender,
                amount=self.amount,
                form=ObligationForm.CASH,
                contract="drain",
                settlement=(
                    SettlementLeg(
                        EntryCategory.CASH_MARGIN_DELIVERED,
                        Account(AccountType.CASH_MARGIN_REPO_LENDER),
                        self.amount,
                    ),
                ),
            )
        )


@dataclass
class DefaultPathRun:
    """A path run with a dealer-default component."""

    record: PathRecord
    opened: OpenedInstitution
    component: DealerDefaultComponent
    components: tuple[Component, ...]

    @property
    def state(self) -> InstitutionState:
        """The state the run advanced."""
        return self.opened.state


def run_default(
    opened: OpenedInstitution,
    schedule: DefaultSchedule,
    *,
    path: Sequence[MarketState] | None = None,
    policy: Policy | None = None,
    funding: FundingConditions | None = None,
    factory: DefaultComponentFactory | None = None,
    extra: Sequence[Component] = (),
) -> DefaultPathRun:
    """Run one path with the standard components, the dealer-default component of
    ``schedule`` at index 1 and ``extra`` after them."""
    config = opened.state.configuration
    scenario = conditions("normal", config) if funding is None else funding
    build = DealerDefaultComponent.factory() if factory is None else factory
    component = build(schedule)
    assert isinstance(component, DealerDefaultComponent)
    components = list(standard_components(config, scenario))
    components.insert(1, component)
    components.extend(extra)
    record = run_path(
        opened,
        flat(opened) if path is None else path,
        HoldPolicy() if policy is None else policy,
        components,
        RunOptions(event_log=True),
    )
    return DefaultPathRun(record, opened, component, tuple(components))
