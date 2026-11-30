"""Shared helpers of the counterparty tests.

Settings are those of ``funding_testing``: the plain setting (zero rates, spreads, coupons,
carry, commitment fee and liquidation costs; independent-amount requirements 3.60 and 2.10)
and the reference setting at the calibrated as-of inputs.

* ``model`` and ``sample`` give the market model and a small cached block of stochastic
  paths of a setting, regime and law, on the configuration's grid (horizon and close-out
  extension), whose day 0 is the opened institution's market state.
* ``engine_path`` is the sequence of market states of one sampled path for the engine.
* ``run_with_defaults`` runs the event engine with the standard components of a funding
  scenario and a dealer-default component built from a default schedule by a factory,
  placed right after the funding-conditions component by default.

Other test folders import this module after putting this folder on the import path:

    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))

    from counterparty_testing import run_with_defaults, sample
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "funding"))

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Literal

from funding_testing import (
    DEALER_A,
    DEALER_B,
    LENDER,
    TOLERANCE,
    conditions,
    config_with,
    flat,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    plain_parameters,
    reference_config,
    reference_parameters,
    shifted,
)

from marginbound.calibration.parameters import DistributionName, ParameterFile
from marginbound.config.schema import FundConfig
from marginbound.counterparty.types import DefaultComponentFactory, DefaultSchedule
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.opening import OpenedInstitution
from marginbound.market.paths import (
    MarketModel,
    MarketPaths,
    configured_market_model,
    market_states,
    simulate,
)
from marginbound.market.state import MarketState
from marginbound.market.streams import PRODUCTION, PathBlock, Purpose
from marginbound.simulation import (
    Component,
    PathRecord,
    Policy,
    RunOptions,
    StepContext,
    run_path,
    standard_components,
    standard_policy,
)

Setting = Literal["plain", "reference"]
SAMPLE_PATHS = 64
"""Paths of the default cached sample."""

__all__ = [
    "DEALER_A",
    "DEALER_B",
    "LENDER",
    "SAMPLE_PATHS",
    "TOLERANCE",
    "DefaultRun",
    "ScheduleProbe",
    "conditions",
    "config_with",
    "configuration",
    "engine_path",
    "flat",
    "model",
    "open_plain_funding",
    "open_reference_funding",
    "opened",
    "parameters",
    "plain_config",
    "plain_parameters",
    "reference_config",
    "reference_parameters",
    "run_with_defaults",
    "sample",
    "shifted",
]


def configuration(setting: Setting) -> FundConfig:
    """Fund configuration of a setting."""
    return plain_config() if setting == "plain" else reference_config()


def parameters(setting: Setting) -> ParameterFile:
    """Parameter file of a setting."""
    return plain_parameters() if setting == "plain" else reference_parameters()


def opened(setting: Setting, config: FundConfig | None = None) -> OpenedInstitution:
    """A freshly opened institution of a setting, or of a variant of its configuration."""
    if setting == "plain":
        return open_plain_funding(config)
    return open_reference_funding(config)


@cache
def model(
    setting: Setting = "reference",
    regime: str = "full",
    law: DistributionName | None = None,
) -> MarketModel:
    """Market model of a setting on the configuration's grid."""
    return configured_market_model(configuration(setting), parameters(setting), regime, law)


@cache
def sample(
    setting: Setting = "reference",
    regime: str = "full",
    law: DistributionName | None = None,
    n_paths: int = SAMPLE_PATHS,
    purpose: Purpose = PRODUCTION,
    start: int = 0,
) -> MarketPaths:
    """A small block of stochastic paths of a setting, regime and law."""
    return simulate(model(setting, regime, law), PathBlock(purpose, start, n_paths))


def engine_path(
    paths: MarketPaths,
    row: int,
    setting: Setting = "reference",
    regime: str = "full",
    law: DistributionName | None = None,
) -> tuple[MarketState, ...]:
    """Market states of one sampled path, day 0 to the last grid day."""
    return market_states(model(setting, regime, law), paths, row)


class ScheduleProbe(Component):
    """A component that records, at the default-and-termination position of each day, the
    dealers whose default the schedule determines that day; it changes nothing."""

    def __init__(self, schedule: DefaultSchedule, name: str = "schedule_probe") -> None:
        super().__init__(name)
        self.schedule = schedule
        self.seen: list[tuple[int, int, tuple[str, ...]]] = []

    def default_and_termination(self, context: StepContext) -> None:
        self.seen.append(
            (context.day, int(context.position), self.schedule.defaults_on(context.day))
        )


@dataclass
class DefaultRun:
    """A path run with a dealer-default component.

    Attributes:
        record: Path record.
        opened: The institution the run advanced.
        components: Components of the run, in engine order.
        default_component: The component the factory built.
    """

    record: PathRecord
    opened: OpenedInstitution
    components: tuple[Component, ...]
    default_component: Component
    schedule: DefaultSchedule = field(default_factory=DefaultSchedule.none)


def run_with_defaults(
    opened: OpenedInstitution,
    funding: FundingConditions,
    schedule: DefaultSchedule,
    factory: DefaultComponentFactory,
    policy: Policy | str = "waterfall",
    *,
    path: Sequence[MarketState] | None = None,
    position: int = 1,
    event_log: bool = True,
) -> DefaultRun:
    """Run one path with the standard components of ``funding`` and the dealer-default
    component ``factory(schedule)`` inserted at index ``position`` of the component list
    (1: right after the funding-conditions component), on ``path`` (the flat path by
    default)."""
    config = opened.state.configuration
    chosen = standard_policy(policy, config) if isinstance(policy, str) else policy
    components = list(standard_components(config, funding))
    default_component = factory(schedule)
    components.insert(position, default_component)
    record = run_path(
        opened,
        flat(opened) if path is None else path,
        chosen,
        components,
        RunOptions(event_log=event_log),
    )
    return DefaultRun(record, opened, tuple(components), default_component, schedule)
