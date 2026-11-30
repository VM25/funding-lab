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

The standard policies are the rule policies (no sales, waterfall, buffer and borrowed
buffer, ``STANDARD_POLICIES``) and the rolling-horizon linear program (``ROLLING_HORIZON``);
``POLICY_NAMES`` lists all five. ``standard_policy`` returns a fresh policy of a name for a
configuration; the rolling-horizon policy also needs the parameter file, from which its
margin forecast is built. ``compare_policies`` runs any set of them on the same market path,
funding scenario and default schedule, each from a freshly opened institution, and returns
their records side by side: every policy receives the observation the engine builds from
its own state, forecasts with the shared forecasting rules and the same declared choices,
and passes every proposal through the same common validator.

Dealer default. Given a default schedule, the assembly also contains the dealer-default and
close-out component, placed right after the funding conditions so that the defaults of a
day are determined, and the netting sets terminated, at the default-and-termination
position before the margin components act. ``run_with_defaults`` runs a path with a
schedule and returns the close-out records beside the path record; ``run_with_thresholds``
is the engine boundary that takes each dealer's unit-exponential default threshold and its
cumulative default intensity on the path (``Lambda_k(t)``, known for day ``t`` at the close
of ``t - 1``), determines the default day as the first day on which the cumulative
intensity reaches the threshold, and runs the path. A default-contingent equity move
``J`` multiplies the index of the closes of each default day and after by ``1 + J`` per
dealer in default; the schedule is always determined from the path without the move.
Without a schedule the assembly and every run are exactly those of the funding and margin
components alone.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.lattice import FundingLattice
from marginbound.config.schema import FundConfig, RegimeSet
from marginbound.counterparty.closeout import CloseOutSettlement
from marginbound.counterparty.default import DealerDefaultComponent
from marginbound.counterparty.jump import DefaultContingentMove, shifted_market_states
from marginbound.counterparty.sampling import NO_DEFAULT, first_passage_days
from marginbound.counterparty.types import (
    CloseOutRecord,
    CounterpartyError,
    DealerDefault,
    DefaultSchedule,
)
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
from marginbound.institution.opening import OpenedInstitution, open_institution
from marginbound.margin.independent import IndependentAmountComponent
from marginbound.margin.variation import VariationMarginComponent
from marginbound.market.state import MarketState
from marginbound.policies.buffer import RULE_POLICIES, rule_policy
from marginbound.policies.optimised import (
    ROLLING_HORIZON,
    RollingHorizonPolicy,
    RollingHorizonSettings,
)
from marginbound.policies.rules import PolicyName, UncommittedForecast, WaterfallPolicy
from marginbound.simulation.components import Component
from marginbound.simulation.engine import RunOptions, run_path
from marginbound.simulation.errors import ActionError, InvalidInputError
from marginbound.simulation.obligations import ObligationForm, ObligationKind
from marginbound.simulation.policy import Policy
from marginbound.simulation.records import PathRecord

STANDARD_POLICIES: Final[tuple[str, ...]] = tuple(str(name) for name in RULE_POLICIES)
"""Names of the standard rule policies, in the order of the sizing model."""
POLICY_NAMES: Final[tuple[str, ...]] = (*STANDARD_POLICIES, ROLLING_HORIZON)
"""Names of every standard decision policy: the rule policies, then the rolling-horizon
linear program."""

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


DEFAULT_COMPONENT_INDEX: Final = 1
"""Index of the dealer-default component: right after the funding conditions."""


def _default_component(
    schedule: DefaultSchedule, margin_period: int | None, recovery_rate: float | None
) -> DealerDefaultComponent:
    if not isinstance(schedule, DefaultSchedule):
        raise InvalidInputError(f"expected a DefaultSchedule, got {schedule!r}")
    try:
        return DealerDefaultComponent(
            schedule, margin_period=margin_period, recovery_rate=recovery_rate
        )
    except CounterpartyError as exc:
        raise InvalidInputError(str(exc)) from exc


def _with_default(
    components: tuple[Component, ...], default: DealerDefaultComponent | None
) -> tuple[Component, ...]:
    if default is None:
        return components
    return (
        *components[:DEFAULT_COMPONENT_INDEX],
        default,
        *components[DEFAULT_COMPONENT_INDEX:],
    )


def standard_components(
    config: FundConfig,
    conditions: FundingConditions,
    defaults: DefaultSchedule | None = None,
    *,
    margin_period: int | None = None,
    recovery_rate: float | None = None,
) -> tuple[Component, ...]:
    """Every contract component of the fund for one funding scenario, in the standard
    order; fresh components, to be used on one path.

    Args:
        config: The fund configuration.
        conditions: Funding conditions of the scenario.
        defaults: Default schedule of the path; when given, the dealer-default component
            is placed right after the funding conditions. None leaves the assembly without
            it, exactly as before any default is modelled.
        margin_period: Close-out period ``M`` replacing the agreements' (a sensitivity);
            only with ``defaults``.
        recovery_rate: Recovery rate replacing the agreements' (a sensitivity); only with
            ``defaults``.

    Raises:
        FundingConditionsError: If the conditions were built for another configuration.
        InvalidInputError: If a handler is missing, a close-out override is given without a
            schedule or is invalid.
    """
    if not isinstance(conditions, FundingConditions):
        raise FundingConditionsError("expected FundingConditions")
    conditions.check_configuration(config)
    if defaults is None:
        if margin_period is not None or recovery_rate is not None:
            raise InvalidInputError("close-out terms are given only with a default schedule")
        return _components(conditions)
    return _with_default(
        _components(conditions), _default_component(defaults, margin_period, recovery_rate)
    )


def standard_policy(
    name: PolicyName | str,
    config: FundConfig,
    *,
    uncommitted_forecast: UncommittedForecast | str = UncommittedForecast.AS_TODAY,
    parameters: ParameterFile | None = None,
    planning: RollingHorizonSettings | None = None,
) -> WaterfallPolicy | RollingHorizonPolicy:
    """A fresh standard policy of a name: ``no_sales``, ``waterfall``, ``buffer``,
    ``borrowed_buffer`` or ``rolling_horizon``, with the common validator of ``config``.

    Args:
        name: Name of the policy.
        config: The fund configuration.
        uncommitted_forecast: Forecast of uncommitted funding after today, for every
            policy: as notified today, or the declared sensitivity of no uncommitted
            rollover beyond today.
        parameters: Parameter file of the rolling-horizon policy's margin forecast;
            unused by the rule policies.
        planning: Declared choices of the rolling-horizon policy (planning length, margin
            quantile, covariance regime, solver options); its forecast of uncommitted
            funding is replaced by ``uncommitted_forecast``. Unused by the rule policies.

    Raises:
        ActionError: If no standard policy has that name, the forecast is unknown, or the
            rolling-horizon policy is asked for without a parameter file.
        PlanningInputError: If the rolling-horizon policy's choices are invalid.
    """
    if str(name) != ROLLING_HORIZON:
        return rule_policy(name, config, uncommitted_forecast=uncommitted_forecast)
    if parameters is None:
        raise ActionError("the rolling-horizon policy needs the parameter file of its forecast")
    try:
        forecast = UncommittedForecast(uncommitted_forecast)
    except ValueError:
        raise ActionError(f"no uncommitted forecast {uncommitted_forecast!r}") from None
    chosen = RollingHorizonSettings() if planning is None else planning
    settings = dataclasses.replace(chosen, uncommitted_forecast=forecast)
    return RollingHorizonPolicy.from_parameters(config, parameters, settings)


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


@dataclass(frozen=True, slots=True)
class DefaultPathRun:
    """A path of the integrated institution run with a default schedule.

    Attributes:
        record: Path record.
        schedule: Default schedule of the path, determined without the move.
        move: Default-contingent equity move ``J`` applied to the market path.
        close_outs: Close-out record of every default determined on the path, by default
            day, then dealer.
        settlements: Settlement of every close-out fixed on the path, by dealer.
        not_determined: Dealers of the schedule whose default day was not reached with the
            path settling (after a liquidity failure nothing is determined).
    """

    record: PathRecord
    schedule: DefaultSchedule
    move: float
    close_outs: tuple[CloseOutRecord, ...]
    settlements: Mapping[str, CloseOutSettlement]
    not_determined: tuple[str, ...]


def _move(default_move: float | DefaultContingentMove) -> DefaultContingentMove:
    if isinstance(default_move, DefaultContingentMove):
        return default_move
    try:
        return DefaultContingentMove(default_move)
    except CounterpartyError as exc:
        raise InvalidInputError(str(exc)) from exc


def run_with_defaults(
    opened: OpenedInstitution,
    market_path: Sequence[MarketState],
    conditions: FundingConditions,
    policy: Policy | PolicyName | str,
    schedule: DefaultSchedule,
    *,
    margin_period: int | None = None,
    recovery_rate: float | None = None,
    default_move: float | DefaultContingentMove = 0.0,
    options: RunOptions | None = None,
) -> DefaultPathRun:
    """Run one path of the fund with the standard components of a funding scenario and
    the dealer-default component of a default schedule.

    Args:
        opened: The institution opened at day 0 and not yet advanced.
        market_path: Market state of every close from day 0, without any
            default-contingent move.
        conditions: Funding conditions of the scenario, built for the opened configuration.
        policy: A policy, or the name of a standard policy.
        schedule: Defaults of the path.
        margin_period: Close-out period ``M`` replacing the agreements' (a sensitivity).
        recovery_rate: Recovery rate replacing the agreements' (a sensitivity).
        default_move: Default-contingent equity move ``J``, applied to the closes of each
            default day and after; 0 in the reference.
        options: Run options.

    Raises:
        InvalidInputError: If ``opened`` is not an opened institution, the schedule, a
            close-out override or the move is invalid, or the market path is not a run of
            consecutive days from day 0.
        FundingConditionsError: If ``conditions`` are not funding conditions.
        ActionError: If ``policy`` names no standard policy.
    """
    if not isinstance(opened, OpenedInstitution):
        raise InvalidInputError("run_with_defaults needs an OpenedInstitution")
    if not isinstance(conditions, FundingConditions):
        raise FundingConditionsError("expected FundingConditions")
    level = _move(default_move)
    default = _default_component(schedule, margin_period, recovery_rate)
    try:
        path = shifted_market_states(market_path, schedule, level)
    except CounterpartyError as exc:
        raise InvalidInputError(str(exc)) from exc
    config = opened.state.configuration
    chosen = standard_policy(policy, config) if isinstance(policy, str) else policy
    components = _with_default(_components(conditions), default)
    record = run_path(opened, path, chosen, components, options)
    return DefaultPathRun(
        record=record,
        schedule=schedule,
        move=level.move,
        close_outs=default.close_out_records(),
        settlements=dict(default.settlements()),
        not_determined=default.defaults_not_determined(),
    )


def default_schedule(
    thresholds: Mapping[str, float],
    cumulative_intensity: Mapping[str, npt.ArrayLike],
    *,
    horizon: int,
    path_id: int | None = None,
) -> DefaultSchedule:
    """Default schedule of one path from each dealer's unit-exponential threshold ``E_k``
    and cumulative intensity ``Lambda_k(t)`` (days 0 to at least ``horizon``): the default
    day is the first day ``t`` in 1..horizon with ``Lambda_k(t) >= E_k``; none when no day
    reaches it.

    Raises:
        InvalidInputError: If the dealers differ, a threshold is not finite and positive,
            or a cumulative intensity is shorter than the horizon, not finite, negative or
            falling.
    """
    if set(thresholds) != set(cumulative_intensity) or not thresholds:
        raise InvalidInputError("thresholds and cumulative intensities name the same dealers")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise InvalidInputError(f"the horizon is a positive integer, got {horizon!r}")
    defaults: list[DealerDefault] = []
    for dealer in sorted(thresholds):
        level = float(thresholds[dealer])
        if not (math.isfinite(level) and level > 0.0):
            raise InvalidInputError(f"the threshold of {dealer} is finite and positive")
        cumulative = np.asarray(cumulative_intensity[dealer], dtype=np.float64)
        if cumulative.ndim != 1 or cumulative.shape[0] < horizon + 1:
            raise InvalidInputError(
                f"the cumulative intensity of {dealer} covers days 0 to {horizon}"
            )
        cumulative = cumulative[: horizon + 1]
        if (
            not np.all(np.isfinite(cumulative))
            or cumulative[0] != 0.0
            or np.any(np.diff(cumulative) < 0.0)
        ):
            raise InvalidInputError(
                f"the cumulative intensity of {dealer} is finite, 0 at day 0 and never falls"
            )
        day = int(first_passage_days(cumulative[None, :], np.array([level]))[0])
        if day != NO_DEFAULT:
            defaults.append(DealerDefault(dealer, day, level))
    try:
        return DefaultSchedule(tuple(defaults), path_id)
    except CounterpartyError as exc:
        raise InvalidInputError(str(exc)) from exc


def run_with_thresholds(
    opened: OpenedInstitution,
    market_path: Sequence[MarketState],
    conditions: FundingConditions,
    policy: Policy | PolicyName | str,
    thresholds: Mapping[str, float],
    cumulative_intensity: Mapping[str, npt.ArrayLike],
    *,
    path_id: int | None = None,
    margin_period: int | None = None,
    recovery_rate: float | None = None,
    default_move: float | DefaultContingentMove = 0.0,
    options: RunOptions | None = None,
) -> DefaultPathRun:
    """Run one path of the fund from its market path and its default thresholds: each
    dealer defaults at the open of the first day on which its cumulative intensity reaches
    its threshold. The intensity for day ``t`` is fixed at the close of ``t - 1`` from the
    path without any default-contingent move, so the schedule depends on nothing the fund
    or another dealer's default changes.

    Args:
        opened: The institution opened at day 0 and not yet advanced.
        market_path: Market state of every close from day 0, without any move.
        conditions: Funding conditions of the scenario.
        policy: A policy, or the name of a standard policy.
        thresholds: Unit-exponential threshold of each dealer on the path.
        cumulative_intensity: ``Lambda_k(t)`` of each dealer on the path, days 0 to the
            horizon.
        path_id: Global path identifier, recorded in the schedule.
        margin_period: Close-out period ``M`` replacing the agreements' (a sensitivity).
        recovery_rate: Recovery rate replacing the agreements' (a sensitivity).
        default_move: Default-contingent equity move ``J``.
        options: Run options.

    Raises:
        InvalidInputError: If an input is invalid.
        FundingConditionsError: If ``conditions`` are not funding conditions.
        ActionError: If ``policy`` names no standard policy.
    """
    if not isinstance(opened, OpenedInstitution):
        raise InvalidInputError("run_with_thresholds needs an OpenedInstitution")
    horizon = opened.state.configuration.time.horizon_days
    schedule = default_schedule(thresholds, cumulative_intensity, horizon=horizon, path_id=path_id)
    return run_with_defaults(
        opened,
        market_path,
        conditions,
        policy,
        schedule,
        margin_period=margin_period,
        recovery_rate=recovery_rate,
        default_move=default_move,
        options=options,
    )


# Policy comparison -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PolicyRun:
    """One policy's run in a comparison.

    Attributes:
        name: Name of the policy.
        policy: The policy instance used, with any record it keeps of its decisions.
        record: Path record.
        close_outs: Close-out record of every default determined on the path; empty
            without a default schedule.
    """

    name: str
    policy: WaterfallPolicy | RollingHorizonPolicy
    record: PathRecord
    close_outs: tuple[CloseOutRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class PolicyComparison:
    """Standard policies run on the same market path, funding scenario and defaults.

    Attributes:
        market_path: Market state of every close, without any default-contingent move.
        conditions: Funding conditions of the scenario.
        schedule: Default schedule of the path; None when no dealer default is modelled.
        runs: Run of each policy, in the order requested.
    """

    market_path: tuple[MarketState, ...]
    conditions: FundingConditions
    schedule: DefaultSchedule | None
    runs: Mapping[str, PolicyRun]

    @property
    def records(self) -> Mapping[str, PathRecord]:
        """Path record of each policy, in the order requested."""
        return MappingProxyType({name: run.record for name, run in self.runs.items()})


def compare_policies(
    config: FundConfig,
    parameters: ParameterFile,
    market_path: Sequence[MarketState],
    conditions: FundingConditions,
    policies: Sequence[str] = POLICY_NAMES,
    *,
    schedule: DefaultSchedule | None = None,
    uncommitted_forecast: UncommittedForecast | str = UncommittedForecast.AS_TODAY,
    planning: RollingHorizonSettings | None = None,
    margin_period: int | None = None,
    recovery_rate: float | None = None,
    default_move: float | DefaultContingentMove = 0.0,
    require_duration_buckets: bool = True,
    options: RunOptions | None = None,
) -> PolicyComparison:
    """Run standard policies side by side on one market path, one funding scenario and one
    default schedule.

    Each policy is built fresh by ``standard_policy`` with the same forecasting choices and
    run from a freshly opened institution with fresh standard components, so the policies
    differ only in their decisions.

    Args:
        config: The fund configuration.
        parameters: The parameter file the fund is opened at.
        market_path: Market state of every close from day 0, without any move.
        conditions: Funding conditions of the scenario, built for ``config``.
        policies: Names of the standard policies to run, distinct.
        schedule: Dealer defaults of the path; none when omitted.
        uncommitted_forecast: Forecast of uncommitted funding after today, for every policy.
        planning: Declared choices of the rolling-horizon policy.
        margin_period: Close-out period replacing the agreements' (with ``schedule``).
        recovery_rate: Recovery rate replacing the agreements' (with ``schedule``).
        default_move: Default-contingent equity move (with ``schedule``).
        require_duration_buckets: Whether the opening applies the duration-bucket check.
        options: Run options.

    Raises:
        InvalidInputError: If a name repeats, the schedule or a close-out override is
            invalid, or the market path is not a run of consecutive days from day 0.
        ActionError: If a name is not a standard policy.
    """
    names = tuple(str(name) for name in policies)
    if not names or len(set(names)) != len(names):
        raise InvalidInputError("compare distinct policies, at least one")
    path = tuple(market_path)
    runs: dict[str, PolicyRun] = {}
    for name in names:
        opened = open_institution(
            config, parameters, require_duration_buckets=require_duration_buckets
        )
        policy = standard_policy(
            name,
            config,
            uncommitted_forecast=uncommitted_forecast,
            parameters=parameters,
            planning=planning,
        )
        if schedule is None:
            if margin_period is not None or recovery_rate is not None or _move(default_move).move:
                raise InvalidInputError("close-out terms are given only with a default schedule")
            record = run_standard(opened, path, conditions, policy, options)
            runs[name] = PolicyRun(name, policy, record)
            continue
        result = run_with_defaults(
            opened,
            path,
            conditions,
            policy,
            schedule,
            margin_period=margin_period,
            recovery_rate=recovery_rate,
            default_move=default_move,
            options=options,
        )
        runs[name] = PolicyRun(name, policy, result.record, result.close_outs)
    return PolicyComparison(path, conditions, schedule, MappingProxyType(runs))
