"""Settings of the institutional-state tests.

Plain setting: the reference configuration with a parameter set whose Treasury zero rates,
SOFR spread and overnight rate are all zero. Discount factors are then one, par coupons and
par swap rates are zero, Treasury dirty prices are 100 and the forward strike equals the
opening index, so expected values are round. The independent-amount requirements are those
of the configuration (3.60 and 2.10) and are not recomputed from the plain curve.

Reference setting: the reference configuration at the calibrated as-of inputs.
"""

from __future__ import annotations

import dataclasses
from functools import cache
from pathlib import Path
from typing import Any

from marginbound.calibration.parameters import ParameterFile, read_parameters
from marginbound.config.schema import FundConfig, load_fund_config
from marginbound.institution.opening import OpenedInstitution, open_institution
from marginbound.institution.state import InstitutionState
from marginbound.market.state import MarketState

ROOT = Path(__file__).resolve().parents[2]
DEALER_A = "dealer_a"
DEALER_B = "dealer_b"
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


def with_inventory(config: FundConfig, inventory: list[dict[str, Any]]) -> FundConfig:
    """Copy of a configuration with its opening encumbrance replaced and revalidated."""
    data = config.model_dump(mode="json")
    data["inventory"] = inventory
    return FundConfig.model_validate(data)


def superseded_pledge_config() -> FundConfig:
    """Reference configuration with only 5.00 of T2 posted as independent amount.

    3.10 at the custodian of dealer A and 1.90 at that of dealer B; the 1.00 no longer
    posted is free (T2 free 25.00).
    """
    inventory = [
        entry.model_dump(mode="json")
        for entry in reference_config().inventory
        if entry.line_id != "T2"
    ]
    inventory[:0] = [
        {"line_id": "T2", "location": "free", "dealer_id": None, "market_value": 25.0},
        {"line_id": "T2", "location": "custodian", "dealer_id": DEALER_A, "market_value": 3.10},
        {"line_id": "T2", "location": "custodian", "dealer_id": DEALER_B, "market_value": 1.90},
    ]
    return with_inventory(reference_config(), inventory)


def open_reference() -> OpenedInstitution:
    """Opened reference state at the calibrated as-of inputs."""
    return open_institution(reference_config(), reference_parameters())


def open_plain() -> OpenedInstitution:
    """Opened reference configuration in the plain setting.

    The swaps' annuity-style fixed-leg duration is 3.02 years on the plain curve, inside
    their 2-to-5-year bucket, so the duration-bucket check holds; the requirements stay at
    the configured values.
    """
    return open_institution(reference_config(), plain_parameters())


def market_state_on(
    state: InstitutionState,
    base: MarketState,
    day: int,
    *,
    equity_index: float | None = None,
    node_changes: tuple[float, ...] | None = None,
) -> MarketState:
    """``base`` moved to grid day ``day`` with the index and curve changed.

    Node rates are those of ``base`` plus ``node_changes``; the index is ``equity_index``
    when given; the overnight rate is that of ``base``.
    """
    rates = base.node_rates
    if node_changes is not None:
        rates = tuple(r + dr for r, dr in zip(rates, node_changes, strict=True))
    return dataclasses.replace(
        base,
        date=state.grid.date_of(day),
        day=day,
        node_rates=rates,
        equity_index=base.equity_index if equity_index is None else equity_index,
    )
