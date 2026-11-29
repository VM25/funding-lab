"""Settings and runners shared by the repo, coverage and incremental-borrowing tests.

Plain setting unless stated: notes price at 100 with zero coupons, so one unit of a note is
worth 1.00 and the reference repo pool of 25 T5 and 20 T10 is worth 45.00 against 40.00 of
principal. ``pool_config`` moves T5 between the pool and free inventory to build a pool that
a higher haircut leaves short; ``lattice_conditions`` builds a funding-lattice point with
every coordinate normal unless given.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from funding_testing import (
    RecordingPolicy,
    config_with,
    funding_lattice,
    plain_config,
    run,
)

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import REPO, obligation_identifier
from marginbound.funding.regimes import FundingConditions
from marginbound.funding.repo import RepoComponent
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.positions import EventPosition
from marginbound.market.state import MarketState
from marginbound.simulation import (
    Action,
    ObligationKind,
    ObligationRecord,
    Observation,
    PathRecord,
    TermValue,
)

T5_IN_POOL = 25.0
"""Reference market value of T5 in the repo pool."""
T5_FREE = 15.0
"""Reference market value of free T5."""


def pool_config(pooled_t5: float, base: FundConfig | None = None) -> FundConfig:
    """A configuration whose repo pool holds ``pooled_t5`` of T5 (and the reference T10),
    the rest of the 40.00 of T5 free; the plain configuration by default."""
    total = T5_IN_POOL + T5_FREE
    return config_with(
        plain_config() if base is None else base,
        {"inventory.3.market_value": total - pooled_t5, "inventory.4.market_value": pooled_t5},
    )


def lattice_conditions(
    config: FundConfig,
    *,
    rollover: float = 1.0,
    haircut: float = 0.05,
    availability: float = 1.0,
    renewal: bool = True,
    multiplier: float = 1.0,
    standby: float = 5.0,
    renewal_notice_days: int | None = None,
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
        renewal_notice_days=renewal_notice_days,
    )


def scripted(actions: Mapping[int, Sequence[Action]]) -> Callable[[Observation], Sequence[Action]]:
    """A rule proposing the given actions on their days and nothing otherwise."""

    def rule(observation: Observation) -> Sequence[Action]:
        return tuple(actions.get(observation.day, ()))

    return rule


@dataclass
class RepoRun:
    """A path run with the repo component, its policy and the opened state it advanced."""

    record: PathRecord
    policy: RecordingPolicy
    repo: RepoComponent
    opened: OpenedInstitution

    def obligation(self, identifier: str) -> ObligationRecord:
        """Record of an obligation by identifier."""
        for item in self.record.obligations:
            if item.obligation.identifier == identifier:
                return item
        raise KeyError(identifier)

    def has_obligation(self, identifier: str) -> bool:
        """True when the path notified the obligation."""
        return any(item.obligation.identifier == identifier for item in self.record.obligations)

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

    def observation(self, day: int) -> Observation:
        """The observation of a day's decision."""
        for observation in self.policy.observations:
            if observation.day == day:
                return observation
        raise KeyError(day)

    def terms(self, day: int) -> Mapping[str, TermValue]:
        """The repo terms in force at a day's decision."""
        return self.observation(day).terms[REPO]

    def coverage_test(self, day: int) -> Mapping[str, object]:
        """Detail of the repo coverage test of a day."""
        assert self.record.events is not None
        for event in self.record.events:
            if event.day == day and event.source == REPO and event.event == "coverage_test":
                return event.detail
        raise KeyError(day)

    def accepted(self, day: int) -> list[bool]:
        """Acceptance of each action proposed on a day, in order."""
        return [action.accepted for action in self.record.actions if action.day == day]

    def reasons(self, day: int) -> list[str]:
        """Rejection reason of each action proposed on a day, empty when accepted."""
        return [action.reason for action in self.record.actions if action.day == day]


def run_repo(
    opened: OpenedInstitution,
    funding: FundingConditions,
    actions: Mapping[int, Sequence[Action]] | None = None,
    *,
    path: Sequence[MarketState] | None = None,
) -> RepoRun:
    """Run a path with the funding-conditions and repo components and a scripted policy."""
    policy = RecordingPolicy(scripted({} if actions is None else actions))
    repo = RepoComponent(funding)
    record = run(opened, [repo], policy, funding, path=path)
    return RepoRun(record, policy, repo, opened)


def repo_id(kind: ObligationKind, day: int, *parts: str) -> str:
    """Identifier of an obligation of the repo component."""
    return obligation_identifier(REPO, kind, day, *parts)
