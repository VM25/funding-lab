"""Configuration family of the study and the optional grid points.

The family is fixed by design, not by simulated outcomes: the four leverage levels (1.4x,
2.4x, 4.4x, 6.4x) at the reference free cash of 10, then free cash 5 and 20 at the
reference leverage. The other five constructible points of the leverage and cash grid can
be run at any time and are optional; 6.4x with cash 20 is not constructible.

Each configuration is the grid file ``config/grid/<id>.json``, whose stem is the grid
identifier (``lev14-cash10`` is the reference fund). ``family_report`` states, for every
point of the grid, whether it belongs to the family, whether it is constructible (with the
grid's reason when it is not), whether it opens feasibly at the parameter file's as-of
state, and whether it agrees with the funding lattice and regimes; nothing is adjusted to
make a point feasible. Amounts are USD millions.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.grid import build_point
from marginbound.config.lattice import FundingLattice, all_passed, funding_consistency
from marginbound.config.schema import ConfigError, FundConfig, RegimeSet, load_fund_config
from marginbound.institution.opening import OpeningInfeasibleError, open_institution
from marginbound.stress.cells import (
    CASH_LABELS,
    CONFIGURATION_FAMILY,
    CONSTRUCTIBLE_CONFIGURATIONS,
    LEVERAGE_LABELS,
    OPTIONAL_CONFIGURATIONS,
    REFERENCE_CONFIGURATION,
)

GRID_DIRECTORY: Final = Path("config") / "grid"
"""Folder of the grid configuration files, relative to the repository root."""
GRID_POINTS: Final = tuple(f"{lev}-{cash}" for lev in LEVERAGE_LABELS for cash in CASH_LABELS)
"""Every point of the leverage and cash grid, constructible or not."""
FAMILY: Final = CONFIGURATION_FAMILY
OPTIONAL: Final = OPTIONAL_CONFIGURATIONS


class FamilyError(ValueError):
    """Raised for an unknown configuration identifier or an unreadable grid file."""


def leverage_and_cash(identifier: str) -> tuple[float, float]:
    """Leverage (total assets over NAV) and opening free cash (USD millions) of a grid
    identifier such as ``lev24-cash10``.

    Raises:
        FamilyError: If the identifier is not a grid point.
    """
    match = re.fullmatch(r"lev(\d+)-cash(\d+)", identifier)
    if match is None or identifier not in GRID_POINTS:
        raise FamilyError(f"{identifier!r} is not a point of the configuration grid")
    return int(match[1]) / 10.0, float(match[2])


def configuration_path(root: Path, identifier: str) -> Path:
    """Path of a constructible configuration's grid file under the repository root.

    Raises:
        FamilyError: If the identifier is not constructible.
    """
    if identifier not in CONSTRUCTIBLE_CONFIGURATIONS:
        raise FamilyError(f"{identifier!r} is not a constructible configuration")
    return root / GRID_DIRECTORY / f"{identifier}.json"


def load_configuration(root: Path, identifier: str) -> FundConfig:
    """The fund configuration of a constructible grid point.

    Raises:
        FamilyError: If the identifier is not constructible, or the file is missing, does
            not satisfy the schema or is named for another point.
    """
    path = configuration_path(root, identifier)
    try:
        config = load_fund_config(path)
    except ConfigError as exc:
        raise FamilyError(str(exc)) from exc
    if config.name not in (identifier, "reference") or (
        config.name == "reference" and identifier != REFERENCE_CONFIGURATION
    ):
        raise FamilyError(f"{path.name} holds configuration {config.name!r}")
    return config


def load_configurations(root: Path, identifiers: Sequence[str] = FAMILY) -> dict[str, FundConfig]:
    """Configurations by grid identifier, in the order given."""
    return {identifier: load_configuration(root, identifier) for identifier in identifiers}


@dataclass(frozen=True, slots=True)
class FamilyMember:
    """One point of the configuration grid as the study uses it.

    Attributes:
        identifier: Grid identifier.
        leverage: Total assets over NAV.
        cash: Opening free cash, USD millions.
        in_family: Whether the point belongs to the fixed family of six.
        constructible: Whether the grid rules build the point.
        feasible: Whether the configuration opens feasibly at the as-of state and agrees
            with the funding lattice and regimes.
        reason: Why the point is not constructible or not feasible; empty otherwise.
        lattice_consistent: Whether every lattice and regime cross-check passes.
    """

    identifier: str
    leverage: float
    cash: float
    in_family: bool
    constructible: bool
    feasible: bool
    reason: str
    lattice_consistent: bool

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "identifier": self.identifier,
            "leverage": self.leverage,
            "cash": self.cash,
            "in_family": self.in_family,
            "constructible": self.constructible,
            "feasible": self.feasible,
            "reason": self.reason,
            "lattice_consistent": self.lattice_consistent,
        }


def _member(
    root: Path,
    identifier: str,
    parameters: ParameterFile,
    lattice: FundingLattice,
    regimes: RegimeSet,
    reference: FundConfig,
) -> FamilyMember:
    leverage, cash = leverage_and_cash(identifier)
    in_family = identifier in FAMILY
    if identifier not in CONSTRUCTIBLE_CONFIGURATIONS:
        point = build_point(reference, leverage, cash)
        reason = point.reason or "not constructible under the grid rules"
        return FamilyMember(identifier, leverage, cash, in_family, False, False, reason, False)
    try:
        config = load_configuration(root, identifier)
    except FamilyError as exc:
        return FamilyMember(identifier, leverage, cash, in_family, True, False, str(exc), False)
    checks = funding_consistency(lattice, regimes, config)
    consistent = all_passed(checks)
    reason = (
        ""
        if consistent
        else ("lattice cross-checks fail: " + ", ".join(c.name for c in checks if not c.passed))
    )
    try:
        open_institution(config, parameters)
    except OpeningInfeasibleError as exc:
        reason = "; ".join(filter(None, (reason, f"opening infeasible: {', '.join(exc.failures)}")))
    except ValueError as exc:
        reason = "; ".join(filter(None, (reason, f"opening fails: {exc}")))
    return FamilyMember(identifier, leverage, cash, in_family, True, not reason, reason, consistent)


def family_report(
    root: Path,
    parameters: ParameterFile,
    lattice: FundingLattice,
    regimes: RegimeSet,
    identifiers: Sequence[str] = GRID_POINTS,
) -> tuple[FamilyMember, ...]:
    """Every requested grid point (the whole grid by default) with its family membership,
    constructibility, opening feasibility and lattice consistency."""
    reference = load_configuration(root, REFERENCE_CONFIGURATION)
    return tuple(
        _member(root, identifier, parameters, lattice, regimes, reference)
        for identifier in identifiers
    )


def family_configurations(
    root: Path, *, include_optional: bool = False
) -> Mapping[str, FundConfig]:
    """The family's configurations, followed by the optional points when asked for."""
    identifiers = (*FAMILY, *OPTIONAL) if include_optional else FAMILY
    return load_configurations(root, identifiers)


__all__ = [
    "FAMILY",
    "GRID_DIRECTORY",
    "GRID_POINTS",
    "OPTIONAL",
    "FamilyError",
    "FamilyMember",
    "configuration_path",
    "family_configurations",
    "family_report",
    "leverage_and_cash",
    "load_configuration",
    "load_configurations",
]
