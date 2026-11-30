"""Helpers of the integrated tests: every contract component of the fund on one path.

``integrated`` runs the event engine with the standard components of a funding scenario
(funding conditions, variation margin, independent amount, standby facility, repo, sales)
and a policy: a standard policy by name, any policy, or a rule from observations to
actions. The policy is wrapped so that every observation and decision is kept.
``scaled_config`` multiplies every contractual amount and threshold of a configuration by
one factor, for the scaling property.

Settings are those of ``funding_testing``: the plain setting (zero rates, spreads, coupons,
carry, commitment fee and liquidation costs; independent-amount requirements 3.60 and 2.10)
and the reference setting at the calibrated as-of inputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "funding"))

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from funding_testing import (
    DEALER_A,
    DEALER_B,
    LENDER,
    TOLERANCE,
    conditions,
    config_with,
    flat,
    funding_lattice,
    funding_regimes,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    plain_parameters,
    reference_config,
    reference_parameters,
    shifted,
)

from marginbound.config.schema import FundConfig
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.positions import EventPosition
from marginbound.market.state import MarketState
from marginbound.simulation import (
    Action,
    ActionRecord,
    DailyRecord,
    EventRecord,
    ObligationKind,
    ObligationRecord,
    Observation,
    PathRecord,
    Policy,
    RunOptions,
    run_standard,
    standard_policy,
)

__all__ = [
    "DEALER_A",
    "DEALER_B",
    "LENDER",
    "TOLERANCE",
    "Integrated",
    "Recorder",
    "conditions",
    "config_with",
    "flat",
    "funding_lattice",
    "funding_regimes",
    "integrated",
    "lattice_point",
    "open_plain_funding",
    "open_reference_funding",
    "plain_config",
    "plain_parameters",
    "reference_config",
    "reference_parameters",
    "scaled_config",
    "scripted",
    "shifted",
]

type Rule = Callable[[Observation], Sequence[Action]]


class Recorder:
    """A policy that keeps every observation and decision of the policy it wraps."""

    def __init__(self, policy: Policy | None = None, rule: Rule | None = None) -> None:
        self.policy = policy
        self.rule = rule
        self.observations: dict[int, Observation] = {}
        self.decisions: dict[int, tuple[Action, ...]] = {}

    def decide(self, observation: Observation) -> Sequence[Action]:
        self.observations[observation.day] = observation
        actions: tuple[Action, ...] = ()
        if self.policy is not None:
            actions = tuple(self.policy.decide(observation))
        if self.rule is not None:
            actions = (*actions, *self.rule(observation))
        self.decisions[observation.day] = actions
        return actions


def scripted(actions: Mapping[int, Sequence[Action]]) -> Rule:
    """A rule proposing the given actions on their days and nothing otherwise."""

    def rule(observation: Observation) -> Sequence[Action]:
        return tuple(actions.get(observation.day, ()))

    return rule


def lattice_point(
    config: FundConfig,
    *,
    rollover: float = 1.0,
    haircut: float = 0.05,
    availability: float = 1.0,
    renewal: bool = True,
    multiplier: float = 1.0,
    standby: float = 5.0,
) -> FundingConditions:
    """A point of the shipped funding lattice, normal in every coordinate not given."""
    return FundingConditions.from_lattice(
        funding_lattice(),
        config,
        overnight_rollover=rollover,
        repo_haircut=haircut,
        uncommitted_availability=availability,
        term_renewal=renewal,
        ia_multiplier=multiplier,
        standby_limit=standby,
    )


@dataclass
class Integrated:
    """A path run with the standard components: its record, the opened state it advanced
    and the policy recorder."""

    record: PathRecord
    opened: OpenedInstitution
    recorder: Recorder

    def obligation(self, identifier: str) -> ObligationRecord:
        """Record of an obligation by identifier."""
        for item in self.record.obligations:
            if item.obligation.identifier == identifier:
                return item
        raise KeyError(identifier)

    def obligations(self, day: int, kind: ObligationKind | None = None) -> list[ObligationRecord]:
        """Records of the obligations due on a day, of a class when given, settlement
        order."""
        return [
            item
            for item in self.record.obligations
            if item.obligation.day == day and (kind is None or item.obligation.kind is kind)
        ]

    def day(self, day: int) -> DailyRecord:
        """Daily record of a day."""
        return self.record.daily[day - 1]

    def entries(
        self,
        day: int,
        position: EventPosition | None = None,
        category: EntryCategory | None = None,
    ) -> list[Entry]:
        """Ledger entries of a day, at a position and of a category when given."""
        return [
            entry
            for entry in self.opened.state.ledger.entries
            if entry.day == day
            and (position is None or entry.position is position)
            and (category is None or entry.category is category)
        ]

    def events(
        self, source: str | None = None, event: str | None = None, day: int | None = None
    ) -> Iterator[EventRecord]:
        """Events of the log matching the filters given."""
        assert self.record.events is not None
        for item in self.record.events:
            if (
                (source is None or item.source == source)
                and (event is None or item.event == event)
                and (day is None or item.day == day)
            ):
                yield item

    def actions(self, day: int) -> list[ActionRecord]:
        """Actions proposed on a day with their validation outcomes."""
        return [action for action in self.record.actions if action.day == day]

    def observation(self, day: int) -> Observation:
        """The observation of a day's decision."""
        return self.recorder.observations[day]


def integrated(
    opened: OpenedInstitution,
    funding: FundingConditions,
    policy: Policy | str | None = None,
    rule: Rule | None = None,
    *,
    path: Sequence[MarketState] | None = None,
    event_log: bool = True,
) -> Integrated:
    """Run one path with the standard components of ``funding``: the policy given (a
    standard policy by name, or any policy), followed by the actions of ``rule``; on
    ``path``, the flat path by default."""
    config = opened.state.configuration
    chosen = standard_policy(policy, config) if isinstance(policy, str) else policy
    recorder = Recorder(chosen, rule)
    record = run_standard(
        opened,
        flat(opened) if path is None else path,
        funding,
        recorder,
        RunOptions(event_log=event_log),
    )
    return Integrated(record, opened, recorder)


def scaled_config(base: FundConfig, factor: float) -> FundConfig:
    """Every contractual amount and threshold of a configuration times ``factor``."""
    data: dict[str, object] = {"opening_cash": base.opening_cash * factor}
    for i, line in enumerate(base.treasuries):
        data[f"treasuries.{i}.opening_market_value"] = line.opening_market_value * factor
    data["equity.opening_market_value"] = base.equity.opening_market_value * factor
    for i, trade in enumerate(base.trades):
        data[f"trades.{i}.notional"] = trade.notional * factor
    for i, agreement in enumerate(base.agreements):
        vm = agreement.variation_margin
        data[f"agreements.{i}.variation_margin.threshold"] = vm.threshold * factor
        data[f"agreements.{i}.variation_margin.minimum_transfer_amount"] = (
            vm.minimum_transfer_amount * factor
        )
        data[f"agreements.{i}.variation_margin.rounding"] = vm.rounding * factor
        data[f"agreements.{i}.independent_amount.call_threshold"] = (
            agreement.independent_amount.call_threshold * factor
        )
    for i, tranche in enumerate(base.repo.tranches):
        data[f"repo.tranches.{i}.principal"] = tranche.principal * factor
        data[f"repo.tranches.{i}.opening_accrued_interest"] = (
            tranche.opening_accrued_interest * factor
        )
    data["repo.call_threshold"] = base.repo.call_threshold * factor
    data["uncommitted.cap_headroom"] = base.uncommitted.cap_headroom * factor
    data["uncommitted.opening_drawn"] = base.uncommitted.opening_drawn * factor
    data["standby.limit"] = base.standby.limit * factor
    data["standby.limit_sensitivities"] = [x * factor for x in base.standby.limit_sensitivities]
    data["standby.opening_drawn"] = base.standby.opening_drawn * factor
    data["standby.call_threshold"] = base.standby.call_threshold * factor
    data["failure.insolvency_nav_threshold"] = base.failure.insolvency_nav_threshold * factor
    for i, holding in enumerate(base.inventory):
        data[f"inventory.{i}.market_value"] = holding.market_value * factor
    return config_with(base, data)
