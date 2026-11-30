"""Standard assembly of the event engine: the contract components of the fund for one
funding scenario, and the standard decision policies by name.

``standard_components`` builds, for a configuration and the funding conditions of one
scenario, every contract component of the funding and margin agreements in the order the
event order requires:

1. funding conditions: the lender's and the market's notices of the day are given first;
2. variation margin and 3. independent amount: the derivatives agreements, variation margin
   first, so that a close-out amount fixed among the cash receipts of its valuation day
   reads the margin balances after that day's variation margin received;
4. standby facility, before 5. repo: the standby interest and principal due today are in the
   obligation book when the repo coverage test, pro forma for the unwinds settling today,
   applies their proceeds to every amount due to the lender in the securities window;
6. sales: sales, reservations, settlement and unwinds.

The order of the components never changes the settlement order of the obligations, which
the event engine takes from the obligation classes. Every action kind of the funding
vocabulary has exactly one handler and every securities-form obligation class exactly one
delivery handler; the assembly refuses a set of components for which that does not hold.

The standard policies are the rule policies: no sales, waterfall, buffer and borrowed
buffer. ``standard_policy`` returns a fresh policy of a name for a configuration.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from marginbound.config.lattice import FundingLattice
from marginbound.config.schema import FundConfig, RegimeSet
from marginbound.funding.actions import (
    ACTION_COMPONENTS,
    ACTION_KINDS,
    COMPONENT_NAMES,
)
from marginbound.funding.regimes import (
    FundingConditions,
    FundingConditionsComponent,
    FundingConditionsError,
)
from marginbound.funding.repo import RepoComponent
from marginbound.funding.sales import SalesComponent
from marginbound.funding.standby import StandbyFacilityComponent
from marginbound.institution.opening import OpenedInstitution
from marginbound.margin.independent import IndependentAmountComponent
from marginbound.margin.variation import VariationMarginComponent
from marginbound.market.state import MarketState
from marginbound.policies.buffer import RULE_POLICIES, rule_policy
from marginbound.policies.rules import PolicyName, UncommittedForecast, WaterfallPolicy
from marginbound.simulation.components import Component
from marginbound.simulation.engine import RunOptions, run_path
from marginbound.simulation.errors import InvalidInputError
from marginbound.simulation.obligations import ObligationForm, ObligationKind
from marginbound.simulation.policy import Policy
from marginbound.simulation.records import PathRecord

STANDARD_POLICIES: Final[tuple[str, ...]] = tuple(str(name) for name in RULE_POLICIES)
"""Names of the standard decision policies, in the order of the sizing model."""

SECURITIES_CLASSES: Final = frozenset(
    kind for kind in ObligationKind if kind.form is ObligationForm.SECURITIES
)
"""Obligation classes settled in securities, each delivered by one component."""


def scenario_conditions(
    config: FundConfig,
    name: str,
    *,
    regimes: RegimeSet,
    lattice: FundingLattice,
    standby_limit: float | None = None,
    renewal_notice_days: int | None = None,
) -> FundingConditions:
    """Funding conditions of a named scenario: a funding regime of ``regimes`` (normal,
    tightened, severe), else a named point of ``lattice`` (for example the complete
    withdrawal of overnight funding).

    Args:
        config: The fund configuration.
        name: Regime or named lattice point.
        regimes: The funding regimes.
        lattice: The funding lattice.
        standby_limit: Standby facility limit, USD millions; the configured one when
            omitted.
        renewal_notice_days: Business days of term-renewal notice; the configured notice
            when omitted.

    Raises:
        FundingConditionsError: If neither the regimes nor the lattice name the scenario.
    """
    if name in {regime.name for regime in regimes.regimes}:
        return FundingConditions.from_regime(
            regimes,
            name,
            config,
            standby_limit=standby_limit,
            renewal_notice_days=renewal_notice_days,
        )
    return FundingConditions.from_named_point(
        lattice,
        name,
        config,
        standby_limit=standby_limit,
        renewal_notice_days=renewal_notice_days,
    )


def check_handlers(components: Sequence[Component]) -> None:
    """Refuse a set of components that leaves an action kind of the funding vocabulary or a
    securities-form obligation class without its handler, or gives one to the wrong
    component.

    Raises:
        InvalidInputError: If a handler is missing or registered by another component.
    """
    executors: dict[str, str] = {}
    deliverers: set[ObligationKind] = set()
    for component in components:
        for kind in component.action_handlers():
            executors[kind] = component.name
        deliverers.update(component.securities_handlers())
    missing = sorted(set(ACTION_KINDS) - set(executors))
    if missing:
        raise InvalidInputError(f"no component executes {', '.join(missing)} actions")
    misplaced = sorted(
        kind
        for kind, executor in executors.items()
        if ACTION_COMPONENTS.get(kind, executor) != executor
    )
    if misplaced:
        raise InvalidInputError(f"actions executed by another component: {', '.join(misplaced)}")
    undelivered = sorted(str(kind) for kind in SECURITIES_CLASSES - deliverers)
    if undelivered:
        raise InvalidInputError(f"no component delivers {', '.join(undelivered)} obligations")


def _components(conditions: FundingConditions) -> tuple[Component, ...]:
    components: tuple[Component, ...] = (
        FundingConditionsComponent(conditions),
        VariationMarginComponent(),
        IndependentAmountComponent(conditions),
        StandbyFacilityComponent(conditions),
        RepoComponent(conditions),
        SalesComponent(conditions),
    )
    if tuple(component.name for component in components) != COMPONENT_NAMES:
        raise InvalidInputError("the standard components differ from the shared names")
    check_handlers(components)
    return components


def standard_components(config: FundConfig, conditions: FundingConditions) -> tuple[Component, ...]:
    """Every contract component of the fund for one funding scenario, in the standard
    order; fresh components, to be used on one path.

    Raises:
        FundingConditionsError: If the conditions were built for another configuration.
        InvalidInputError: If a handler is missing.
    """
    if not isinstance(conditions, FundingConditions):
        raise FundingConditionsError("expected FundingConditions")
    conditions.check_configuration(config)
    return _components(conditions)


def standard_policy(
    name: PolicyName | str,
    config: FundConfig,
    *,
    uncommitted_forecast: UncommittedForecast | str = UncommittedForecast.AS_TODAY,
) -> WaterfallPolicy:
    """A fresh standard policy of a name: ``no_sales``, ``waterfall``, ``buffer`` or
    ``borrowed_buffer``, with the common validator of ``config``. ``uncommitted_forecast``
    selects the declared forecasting sensitivity of no uncommitted rollover beyond today.

    Raises:
        ActionError: If no standard policy has that name or the forecast is unknown.
    """
    return rule_policy(name, config, uncommitted_forecast=uncommitted_forecast)


def run_standard(
    opened: OpenedInstitution,
    market_path: Sequence[MarketState],
    conditions: FundingConditions,
    policy: Policy | PolicyName | str,
    options: RunOptions | None = None,
) -> PathRecord:
    """Run one path of the fund with the standard components of a funding scenario.

    Args:
        opened: The institution opened at day 0 and not yet advanced.
        market_path: Market state of every close from day 0 to the last day of the horizon.
        conditions: Funding conditions of the scenario, built for the opened configuration.
        policy: A policy, or the name of a standard policy.
        options: Run options.

    Returns:
        The path record. Conditions built for another configuration give status
        ``invalid_input``, from the first notifications.

    Raises:
        InvalidInputError: If ``opened`` is not an opened institution.
        FundingConditionsError: If ``conditions`` are not funding conditions.
        ActionError: If ``policy`` names no standard policy.
    """
    if not isinstance(opened, OpenedInstitution):
        raise InvalidInputError("run_standard needs an OpenedInstitution")
    if not isinstance(conditions, FundingConditions):
        raise FundingConditionsError("expected FundingConditions")
    config = opened.state.configuration
    chosen = standard_policy(policy, config) if isinstance(policy, str) else policy
    return run_path(opened, market_path, chosen, _components(conditions), options)
