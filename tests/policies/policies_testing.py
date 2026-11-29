"""Helpers of the validator and rule-policy tests.

Observations are taken from event-engine runs in the plain setting: the funding-conditions
component gives the notices of the day, ``TermsComponent`` stands in for the terms in
force of a contract component, ``InjectingComponent`` notifies given obligations and
``NoticeComponent`` gives given notices at the close. ``PermissiveHandlers`` stands in for
the contract handlers: it accepts every action of the vocabulary with its resource claim
and changes nothing.

Plain opening: free cash 10.00; free T2 24.00 and T5 15.00 face; repo pool T5 25.00 and
T10 20.00; T2 3.75 at the custodian of dealer A and 2.25 at that of dealer B; 0.40 index
units of equity at 100; every note priced at 100, so one unit of a note is worth 1.00. Repo
principal 40.00 (overnight 16.00, term_1 and term_2 12.00 each); nothing drawn on the
standby facility.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "funding"))

from funding_testing import (
    DEALER_A,
    DEALER_B,
    LENDER,
    InjectingComponent,
    RecordingPolicy,
    conditions,
    config_with,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
    run,
    shocked,
)

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import (
    ACTION_KINDS,
    INDEPENDENT_AMOUNT,
    REPO,
    STANDBY,
    resource_claim,
)
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import Location
from marginbound.institution.ledger import EntryCategory
from marginbound.simulation import (
    Action,
    ActionHandler,
    Component,
    Obligation,
    ObligationForm,
    ObligationKind,
    Observation,
    PathRecord,
    Policy,
    SettlementLeg,
    StepContext,
    TermValue,
    Validation,
)

__all__ = [
    "DEALER_A",
    "DEALER_B",
    "LENDER",
    "NoticeComponent",
    "PermissiveHandlers",
    "RecordingPolicy",
    "TermsComponent",
    "cash_obligation",
    "conditions",
    "config_with",
    "observe",
    "open_plain_funding",
    "open_reference_funding",
    "plain_config",
    "reference_config",
    "run",
    "run_policy",
    "shocked",
    "standby_terms",
    "with_state",
]


class TermsComponent(Component):
    """Exposes given terms in force at every decision, as a contract component would."""

    def __init__(self, name: str, terms: Mapping[str, TermValue]) -> None:
        super().__init__(name)
        self.terms = dict(terms)

    def terms_in_force(self, context: StepContext) -> Mapping[str, TermValue]:
        return dict(self.terms)


class NoticeComponent(Component):
    """Gives ``(day, source, subject, value)`` notices at the close of their day."""

    def __init__(self, notices: Sequence[tuple[int, str, str, TermValue]]) -> None:
        super().__init__("notices")
        self.notices = tuple(notices)

    def close(self, context: StepContext) -> None:
        for day, source, subject, value in self.notices:
            if day == context.day:
                context.give_notice(source, subject, value)


class _Accept:
    def validate(self, action: Action, context: StepContext) -> Validation:
        return Validation.accept(resource_claim(action))

    def accept(self, action: Action, context: StepContext) -> None:
        return None


class PermissiveHandlers(Component):
    """Accepts every action of the funding vocabulary with its resource claim."""

    def __init__(self) -> None:
        super().__init__("handlers")

    def action_handlers(self) -> dict[str, ActionHandler]:
        return {kind: _Accept() for kind in ACTION_KINDS}


def standby_terms(available: float = 5.0, *, in_force: bool = True) -> TermsComponent:
    """Stand-in terms of the standby facility."""
    return TermsComponent(
        STANDBY,
        {
            "commitment_in_force": in_force,
            "limit": 5.0,
            "drawn": 0.0,
            "available": available,
            "deficit_called": False,
        },
    )


def repo_terms() -> TermsComponent:
    """Stand-in terms of the repo contract."""
    return TermsComponent(REPO, {"cap": 60.0, "deficit_called": False})


def ia_terms() -> TermsComponent:
    """Stand-in independent-amount terms at the reference requirements."""
    return TermsComponent(
        INDEPENDENT_AMOUNT, {f"requirement.{DEALER_A}": 3.6, f"requirement.{DEALER_B}": 2.1}
    )


def cash_obligation(
    identifier: str,
    day: int,
    kind: ObligationKind,
    amount: float,
    *,
    counterparty: str = LENDER,
    legs: Sequence[tuple[EntryCategory, Account, float]] | None = None,
) -> Obligation:
    """A cash obligation; by default one leg of a category suited to its class."""
    if legs is None:
        defaults: dict[ObligationKind, tuple[EntryCategory, Account]] = {
            ObligationKind.OVERNIGHT_REPO: (
                EntryCategory.REPO_PRINCIPAL_REPAID,
                Account(AccountType.REPO_PRINCIPAL, "overnight"),
            ),
            ObligationKind.TERM_REPO: (
                EntryCategory.REPO_PRINCIPAL_REPAID,
                Account(AccountType.REPO_PRINCIPAL, "term_1"),
            ),
            ObligationKind.REPO_DEFICIT_CASH: (
                EntryCategory.CASH_MARGIN_DELIVERED,
                Account(AccountType.CASH_MARGIN_REPO_LENDER),
            ),
            ObligationKind.STANDBY_DEFICIT_CASH: (
                EntryCategory.CASH_MARGIN_DELIVERED,
                Account(AccountType.CASH_MARGIN_STANDBY_LENDER),
            ),
            ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH: (
                EntryCategory.CASH_INDEPENDENT_AMOUNT_DELIVERED,
                Account(AccountType.CASH_INDEPENDENT_AMOUNT, counterparty),
            ),
            ObligationKind.VARIATION_MARGIN: (
                EntryCategory.VARIATION_MARGIN_POSTED,
                Account(AccountType.VARIATION_MARGIN_POSTED, counterparty),
            ),
            ObligationKind.CLOSE_OUT: (
                EntryCategory.CLOSE_OUT_PAID,
                Account(AccountType.CLOSE_OUT_PAYABLE, counterparty),
            ),
        }
        category, debit = defaults[kind]
        legs = ((category, debit, amount),)
    return Obligation(
        identifier=identifier,
        day=day,
        kind=kind,
        counterparty=counterparty,
        amount=amount,
        form=ObligationForm.CASH,
        contract=f"test.{kind}",
        settlement=tuple(SettlementLeg(c, d, a) for c, d, a in legs),
    )


def run_policy(
    policy: Policy,
    *,
    regime: str = "normal",
    config: FundConfig | None = None,
    standby_limit: float | None = None,
    obligations: Sequence[tuple[int, Obligation]] = (),
    components: Sequence[Component] = (),
    path: Sequence[object] | None = None,
) -> PathRecord:
    """Run a path in the plain setting with the funding conditions of ``regime``."""
    base = plain_config() if config is None else config
    opened = open_plain_funding(base)
    funding: FundingConditions = conditions(regime, base, standby_limit=standby_limit)
    parts: list[Component] = []
    if obligations:
        parts.append(InjectingComponent(obligations))
    parts.extend(components)
    return run(opened, parts, policy, funding, path=path)  # type: ignore[arg-type]


def observe(
    day: int,
    *,
    regime: str = "normal",
    config: FundConfig | None = None,
    obligations: Sequence[tuple[int, Obligation]] = (),
    components: Sequence[Component] | None = None,
) -> Observation:
    """The observation at the decision of ``day`` of a plain path on which the policy holds;
    by default with stand-in repo, standby and independent-amount terms."""
    recorder = RecordingPolicy()
    parts = [repo_terms(), standby_terms(), ia_terms()] if components is None else list(components)
    run_policy(recorder, regime=regime, config=config, obligations=obligations, components=parts)
    observation = recorder.observations[day - 1]
    assert observation.day == day
    return observation


def with_state(
    observation: Observation,
    *,
    balances: Mapping[Account, float] | None = None,
    inventory: Mapping[tuple[str, Location], float] | None = None,
    values: Mapping[str, float] | None = None,
    terms: Mapping[str, Mapping[str, TermValue]] | None = None,
) -> Observation:
    """The observation with balances, quantities, netting-set values or terms replaced."""
    changes: dict[str, object] = {}
    if balances is not None:
        changes["balances"] = {**observation.balances, **balances}
    if inventory is not None:
        changes["inventory"] = {**observation.inventory, **inventory}
    if values is not None:
        changes["netting_set_values"] = {**observation.netting_set_values, **values}
    if terms is not None:
        merged = {source: dict(items) for source, items in observation.terms.items()}
        merged.update({source: dict(items) for source, items in terms.items()})
        changes["terms"] = merged
    return dataclasses.replace(observation, **changes)  # type: ignore[arg-type]


def decisions(
    policy: Callable[[Observation], Sequence[Action]], **kwargs: object
) -> list[tuple[Action, ...]]:
    """Decisions of a policy on every day of a plain path."""
    recorder = RecordingPolicy(policy)
    run_policy(recorder, **kwargs)  # type: ignore[arg-type]
    return recorder.decisions
