"""Fixed family of configurations used for the resilience runs.

The family is fixed by design, not by simulated outcomes: the four leverage levels at the
reference free cash of 10, and free cash of 5 and 20 at the reference leverage of 1.4x.
Every member is built from the reference configuration by the grid construction rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from marginbound.config.grid import build_grid, point_label
from marginbound.config.schema import FundConfig

REFERENCE_LEVERAGE: Final = 1.4
REFERENCE_CASH: Final = 10.0
LEVERAGE_AXIS: Final = (1.4, 2.4, 4.4, 6.4)
CASH_AXIS: Final = (5.0, 20.0)
FAMILY: Final = (
    *(point_label(leverage, REFERENCE_CASH) for leverage in LEVERAGE_AXIS),
    *(point_label(REFERENCE_LEVERAGE, cash) for cash in CASH_AXIS),
)
"""Labels of the six configurations: lev14-cash10, lev24-cash10, lev44-cash10,
lev64-cash10, lev14-cash5, lev14-cash20."""
REFERENCE_LABEL: Final = point_label(REFERENCE_LEVERAGE, REFERENCE_CASH)


class FamilyError(ValueError):
    """Raised when a member of the family cannot be built."""


@dataclass(frozen=True, slots=True)
class FamilyMember:
    """One configuration of the family."""

    label: str
    leverage: float
    cash: float
    config: FundConfig


def configuration_family(reference: FundConfig) -> tuple[FamilyMember, ...]:
    """The six configurations, in the order of ``FAMILY``.

    Raises:
        FamilyError: If a member is not constructible from the reference.
    """
    grid = {point.label: point for point in build_grid(reference)}
    members: list[FamilyMember] = []
    for label in FAMILY:
        point = grid.get(label)
        if point is None or not point.constructible or point.config is None:
            reason = "not on the grid" if point is None else point.reason
            raise FamilyError(f"family member {label} is not constructible: {reason}")
        members.append(FamilyMember(label, point.leverage, point.cash, point.config))
    return tuple(members)
