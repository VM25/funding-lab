"""Policy interface: the observation at the decision position, actions and their validation.

A policy is a pure function of the observation built by the engine at the decision position
of each business day. The observation holds the state as it stands then: the prior close's
market state and marks, ledger balances, inventory by location, the obligations notified
today and every outstanding obligation known, the notices given so far, the terms in force
contributed by components and the NAV reconciled at the previous close. It holds nothing
from today's close or later.

An action is proposed by the policy and executed by the component that registers a handler
for its kind. Each proposed action is validated by that handler against contract terms; the
accepted actions are then validated jointly, in the order proposed, against free cash and the
unflagged quantity at each location. A rejected action is recorded and omitted. Amounts are
USD millions; quantities are line units.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar, Protocol, runtime_checkable

from marginbound.institution.accounts import FREE_CASH, Account
from marginbound.institution.inventory import Location, SaleStage
from marginbound.institution.positions import EventPosition
from marginbound.institution.state import InstitutionState, LineMark
from marginbound.market.state import MarketState
from marginbound.simulation.errors import ActionError, InvalidInputError
from marginbound.simulation.obligations import Obligation, ObligationBook
from marginbound.simulation.plain import PlainValue, to_plain

type TermValue = str | int | float | bool | tuple[TermValue, ...] | None
"""A term in force or the content of a notice: plain, immutable data."""


def check_term_value(value: object, name: str) -> TermValue:
    """Return ``value`` if it is plain, immutable data; floats must be finite.

    Raises:
        InvalidInputError: If it is not.
    """
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidInputError(f"{name} must be finite, got {value!r}")
        return value
    if isinstance(value, tuple):
        return tuple(check_term_value(item, name) for item in value)
    raise InvalidInputError(f"{name} must be plain immutable data, got {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class Notice:
    """A notice given to the fund by a counterparty or contract.

    Attributes:
        day: Day on which it is given.
        position: Position at which it is given.
        source: Component that gives it.
        subject: What the notice concerns, for example ``"rollover_fraction"``.
        value: Content of the notice, plain data.
    """

    day: int
    position: EventPosition
    source: str
    subject: str
    value: TermValue

    def __post_init__(self) -> None:
        if not (isinstance(self.source, str) and self.source.strip()):
            raise InvalidInputError("a notice names its source")
        if not (isinstance(self.subject, str) and self.subject.strip()):
            raise InvalidInputError("a notice names its subject")
        check_term_value(self.value, f"notice {self.subject}")


@dataclass(frozen=True, slots=True)
class DecisionRequirement:
    """A decision the policy must take on a day.

    The requirement is met when at least one accepted action has a kind in
    ``action_kinds``.

    Attributes:
        day: Day of the decision.
        source: Component that requires it.
        reason: Why the decision is required.
        action_kinds: Kinds of action that meet it.
    """

    day: int
    source: str
    reason: str
    action_kinds: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "action_kinds", frozenset(self.action_kinds))
        if not self.action_kinds or not all(
            isinstance(kind, str) and kind.strip() for kind in self.action_kinds
        ):
            raise InvalidInputError("a required decision names the action kinds that meet it")
        if not (isinstance(self.reason, str) and self.reason.strip()):
            raise InvalidInputError("a required decision states its reason")


@dataclass(frozen=True, slots=True)
class Action:
    """Base type of an action proposed by a policy.

    A concrete action is a frozen dataclass subclass that sets the class attribute ``kind``;
    it belongs to the component that registers a handler for that kind.

    Raises:
        ActionError: If the base type is instantiated, or a subclass sets no kind.
    """

    kind: ClassVar[str]

    def __init_subclass__(cls) -> None:
        kind = cls.__dict__.get("kind")
        if not (isinstance(kind, str) and kind.strip()):
            raise ActionError(f"{cls.__name__} must set a non-empty kind")

    def __post_init__(self) -> None:
        if type(self) is Action:
            raise ActionError("Action is a base type; propose a concrete action")

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form: the kind and every field."""
        record: dict[str, PlainValue] = {"kind": self.kind}
        for field in dataclasses.fields(self):
            record[field.name] = to_plain(getattr(self, field.name))
        return record


@dataclass(frozen=True, slots=True)
class ResourceClaim:
    """Free cash and free quantities an accepted action uses at the decision position.

    Attributes:
        cash: Free cash used, USD millions, non-negative.
        securities: ``(line, location, quantity)`` taken from the unflagged quantity at a
            location, line units, each quantity non-negative.

    Raises:
        ActionError: If an amount is not finite and non-negative or a location is invalid.
    """

    cash: float = 0.0
    securities: tuple[tuple[str, Location, float], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.cash, bool) or not isinstance(self.cash, int | float):
            raise ActionError(f"claimed cash must be a number, got {self.cash!r}")
        if not (math.isfinite(self.cash) and self.cash >= 0.0):
            raise ActionError(f"claimed cash must be finite and non-negative, got {self.cash}")
        object.__setattr__(self, "securities", tuple(self.securities))
        for item in self.securities:
            line, location, quantity = item
            if not (isinstance(line, str) and line.strip() and isinstance(location, Location)):
                raise ActionError(f"invalid claimed holding {item!r}")
            if not (math.isfinite(quantity) and quantity >= 0.0):
                raise ActionError(f"claimed quantity must be finite and non-negative: {item!r}")


@dataclass(frozen=True, slots=True)
class Validation:
    """Outcome of validating one action.

    Attributes:
        accepted: True when the action may be executed.
        reason: Why it was rejected; empty when accepted.
        claim: Resources an accepted action uses, checked jointly with the others.
    """

    accepted: bool
    reason: str = ""
    claim: ResourceClaim = ResourceClaim()

    def __post_init__(self) -> None:
        if not isinstance(self.claim, ResourceClaim):
            raise ActionError("a validation carries a ResourceClaim")
        if self.accepted and self.reason:
            raise ActionError("an accepted action carries no rejection reason")
        if not self.accepted and not (isinstance(self.reason, str) and self.reason.strip()):
            raise ActionError("a rejection states its reason")

    @classmethod
    def accept(cls, claim: ResourceClaim | None = None) -> Validation:
        """Acceptance using the given resources."""
        return cls(True, "", ResourceClaim() if claim is None else claim)

    @classmethod
    def reject(cls, reason: str) -> Validation:
        """Rejection for a stated reason."""
        return cls(False, reason)


def _frozen[K, V](mapping: Mapping[K, V]) -> Mapping[K, V]:
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True, slots=True)
class Observation:
    """What a policy may see at the decision position of a day.

    Attributes:
        day: Day index.
        date: Calendar date.
        prior_close: Market state of the previous business day's close.
        line_marks: Mark of each security line at that close, per unit.
        netting_set_values: Value of each netting set at that close, positive for a claim
            of the fund, USD millions.
        balances: Ledger balance of every account posted to, natural sign, USD millions.
        inventory: Quantity by (line, location), line units, sold-flagged quantity included.
        sold_flags: Pooled quantity flagged as sold, by (line, pool, stage), line units.
        obligations_notified: Obligations notified today, in settlement order.
        obligations_outstanding: Every outstanding obligation known, by due day in
            settlement order.
        notices: Notices given so far on the path, in the order given.
        terms: Terms in force contributed by each component, by component name.
        prior_close_nav: NAV reconciled at the previous close, USD millions; None when
            that close has not been reconciled.
    """

    day: int
    date: dt.date
    prior_close: MarketState
    line_marks: Mapping[str, LineMark]
    netting_set_values: Mapping[str, float]
    balances: Mapping[Account, float]
    inventory: Mapping[tuple[str, Location], float]
    sold_flags: Mapping[tuple[str, Location, SaleStage], float]
    obligations_notified: tuple[Obligation, ...]
    obligations_outstanding: tuple[Obligation, ...]
    notices: tuple[Notice, ...]
    terms: Mapping[str, Mapping[str, TermValue]]
    prior_close_nav: float | None = None

    def __post_init__(self) -> None:
        for name in ("line_marks", "netting_set_values", "balances", "inventory", "sold_flags"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        terms = {source: _frozen(values) for source, values in self.terms.items()}
        object.__setattr__(self, "terms", MappingProxyType(terms))
        for name in ("obligations_notified", "obligations_outstanding", "notices"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    @property
    def free_cash(self) -> float:
        """Free cash, USD millions."""
        return self.balances.get(FREE_CASH, 0.0)

    def balance(self, account: Account) -> float:
        """Ledger balance of an account, natural sign, USD millions; zero if never posted."""
        return self.balances.get(account, 0.0)

    def quantity(self, line: str, location: Location) -> float:
        """Quantity of a line at a location, line units."""
        return self.inventory.get((line, location), 0.0)

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form of the observation."""
        return {
            "day": self.day,
            "date": self.date.isoformat(),
            "prior_close": to_plain(self.prior_close),
            "line_marks": to_plain(self.line_marks),
            "netting_set_values": to_plain(self.netting_set_values),
            "balances": to_plain(self.balances),
            "inventory": to_plain(self.inventory),
            "sold_flags": to_plain(self.sold_flags),
            "obligations_notified": [o.as_record() for o in self.obligations_notified],
            "obligations_outstanding": [o.as_record() for o in self.obligations_outstanding],
            "notices": [to_plain(notice) for notice in self.notices],
            "terms": to_plain(self.terms),
            "prior_close_nav": self.prior_close_nav,
        }


def build_observation(
    state: InstitutionState,
    day: int,
    book: ObligationBook,
    notices: Sequence[Notice],
    terms: Mapping[str, Mapping[str, TermValue]],
) -> Observation:
    """Observation of the state as it stands at the decision position of a day.

    The state's market state and marks are those of the previous close: revaluation at the
    close of ``day`` follows the decision.

    Raises:
        InvalidInputError: If the state is not valued at the close of ``day - 1`` or a term
            is not plain, immutable data.
    """
    prior = state.market_state
    if prior.day != day - 1:
        raise InvalidInputError(
            f"the decision of day {day} observes the close of day {day - 1}, not day {prior.day}"
        )
    for source, values in terms.items():
        for key, value in values.items():
            check_term_value(value, f"term {source}.{key}")
    return Observation(
        day=day,
        date=state.grid.date_of(day),
        prior_close=prior,
        line_marks=state.line_marks(),
        netting_set_values=state.netting_set_values(),
        balances=state.ledger.balances(),
        inventory=state.inventory.holdings(),
        sold_flags=state.inventory.flags(),
        obligations_notified=book.notified_on(day),
        obligations_outstanding=book.known_outstanding(),
        notices=tuple(notices),
        terms=terms,
        prior_close_nav=state.nav_history().get(day - 1),
    )


@runtime_checkable
class Policy(Protocol):
    """A decision policy: a pure function of the observation."""

    def decide(self, observation: Observation) -> Sequence[Action]:
        """Actions proposed for today, in the order they are to be validated."""
        ...


class HoldPolicy:
    """A policy that proposes nothing."""

    def decide(self, observation: Observation) -> Sequence[Action]:
        """No action."""
        return ()
