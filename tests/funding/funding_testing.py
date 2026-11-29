"""Shared helpers of the funding, margin and policy tests.

Settings. The plain setting is the reference configuration with zero Treasury rates, SOFR
spread and overnight rate (the parameters of the event-engine tests), and in addition zero
funding spreads, zero commitment fee and zero liquidation costs, so that expected values
are round: notes price at 100 with a zero coupon, no interest or fee accrues and a sale's
net proceeds equal its value. The independent-amount requirements stay at 3.60 and 2.10.
The reference setting is the reference configuration at the calibrated as-of inputs.

Funding conditions are built from the shipped regime and lattice files. ``run`` runs the
event engine with the funding-conditions component first, then the components given.

Other test folders import this module after putting this folder on the import path:

    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "funding"))

    from funding_testing import open_plain_funding, run
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

import json
from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any

from simulation_testing import (
    DEALER_A,
    DEALER_B,
    LENDER,
    InjectingComponent,
    RecordingPolicy,
    flat,
    plain_parameters,
    reference_config,
    reference_parameters,
    shifted,
)

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.lattice import FundingLattice, load_funding_lattice
from marginbound.config.schema import FundConfig, RegimeSet, load_regime_set
from marginbound.funding.regimes import FundingConditions, FundingConditionsComponent
from marginbound.institution.opening import OpenedInstitution, open_institution
from marginbound.market.state import MarketState
from marginbound.simulation import (
    Component,
    HoldPolicy,
    PathRecord,
    Policy,
    RunOptions,
    run_path,
)

ROOT = Path(__file__).resolve().parents[2]
TOLERANCE = 1e-9
HORIZON = 30
ONSET = 5

__all__ = [
    "DEALER_A",
    "DEALER_B",
    "HORIZON",
    "LENDER",
    "ONSET",
    "ROOT",
    "TOLERANCE",
    "InjectingComponent",
    "RecordingPolicy",
    "conditions",
    "config_with",
    "flat",
    "funding_lattice",
    "funding_regimes",
    "open_funding",
    "open_plain_funding",
    "open_reference_funding",
    "plain_config",
    "plain_parameters",
    "reference_config",
    "reference_parameters",
    "run",
    "shifted",
    "shocked",
]


@cache
def funding_regimes() -> RegimeSet:
    """The shipped funding regimes."""
    return load_regime_set(ROOT / "config" / "regimes.json")


@cache
def funding_lattice() -> FundingLattice:
    """The shipped funding lattice."""
    return load_funding_lattice(ROOT / "config" / "lattice.json")


def _set(data: dict[str, Any], path: str, value: object) -> None:
    keys = path.split(".")
    node: Any = data
    for key in keys[:-1]:
        node = node[int(key)] if isinstance(node, list) else node[key]
    last = keys[-1]
    if isinstance(node, list):
        node[int(last)] = value
    elif last not in node:
        raise KeyError(f"{path}: no field {last!r}")
    else:
        node[last] = value


def config_with(base: FundConfig, updates: Mapping[str, object]) -> FundConfig:
    """Copy of a configuration with fields replaced by dotted path and revalidated.

    A path names nested fields and list positions, for example
    ``"standby.commitment_fee_rate"`` or ``"repo.tranches.0.spread"``.
    """
    data = json.loads(json.dumps(base.model_dump(mode="json")))
    for path, value in updates.items():
        _set(data, path, value)
    return FundConfig.model_validate(data)


@cache
def plain_config() -> FundConfig:
    """The reference configuration with zero funding spreads, commitment fee and
    liquidation costs."""
    base = reference_config()
    updates: dict[str, object] = {
        "uncommitted.spread": 0.0,
        "standby.drawn_spread": 0.0,
        "standby.commitment_fee_rate": 0.0,
        "repo.renewal_spread": 0.0,
    }
    for index, _ in enumerate(base.repo.tranches):
        updates[f"repo.tranches.{index}.spread"] = 0.0
    for level in ("normal", "stressed", "severe"):
        updates[f"sales.costs.{level}.treasury_rate"] = 0.0
        updates[f"sales.costs.{level}.equity_rate"] = 0.0
    return config_with(base, updates)


def open_funding(config: FundConfig, parameters: ParameterFile) -> OpenedInstitution:
    """Opened institution of any configuration and parameter file."""
    return open_institution(config, parameters)


def open_plain_funding(config: FundConfig | None = None) -> OpenedInstitution:
    """Opened plain setting, or a variant of it."""
    return open_institution(plain_config() if config is None else config, plain_parameters())


def open_reference_funding(config: FundConfig | None = None) -> OpenedInstitution:
    """Opened reference setting, or a variant of it."""
    return open_institution(
        reference_config() if config is None else config, reference_parameters()
    )


def conditions(
    name: str = "normal",
    config: FundConfig | None = None,
    *,
    standby_limit: float | None = None,
    renewal_notice_days: int | None = None,
) -> FundingConditions:
    """Funding conditions of a named regime (normal, tightened, severe) or of a named
    lattice point (complete_withdrawal), for a configuration (the plain one by default)."""
    base = plain_config() if config is None else config
    regimes = funding_regimes()
    if name in {regime.name for regime in regimes.regimes}:
        return FundingConditions.from_regime(
            regimes,
            name,
            base,
            standby_limit=standby_limit,
            renewal_notice_days=renewal_notice_days,
        )
    return FundingConditions.from_named_point(
        funding_lattice(),
        name,
        base,
        standby_limit=standby_limit,
        renewal_notice_days=renewal_notice_days,
    )


def shocked(
    opened: OpenedInstitution,
    first_day: int,
    *,
    equity_factor: float = 1.0,
    node_shift: tuple[float, ...] | None = None,
) -> tuple[MarketState, ...]:
    """Flat path of an opened institution with the closes from ``first_day`` on moved:
    the index scaled by ``equity_factor`` and the node rates shifted by ``node_shift``
    (decimals, one per node)."""
    return shifted(flat(opened), first_day, equity_factor=equity_factor, node_shift=node_shift)


def run(
    opened: OpenedInstitution,
    components: Sequence[Component] = (),
    policy: Policy | None = None,
    funding: FundingConditions | None = None,
    *,
    path: Sequence[MarketState] | None = None,
    event_log: bool = True,
) -> PathRecord:
    """Run one path: the funding-conditions component of ``funding`` (when given) first,
    then ``components``, on ``path`` (the flat path by default)."""
    parts: list[Component] = []
    if funding is not None:
        parts.append(FundingConditionsComponent(funding))
    parts.extend(components)
    return run_path(
        opened,
        flat(opened) if path is None else path,
        HoldPolicy() if policy is None else policy,
        parts,
        RunOptions(event_log=event_log),
    )
