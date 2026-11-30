"""Funding lattice of the stress study and its exact mapping onto funding conditions.

A point of the lattice fixes five lender and market coordinates (overnight rollover on the
onset day, repo haircut from the day after onset, uncommitted availability from the onset
day, renewal of term tranches noticed on or after onset, and the independent-amount
multiplier notified on onset and effective the next day) and the standby facility limit
from the as-of date. With the declared levels (rollover 1, 0.5, 0.25, 0; haircut 5%, 7%,
10%; availability 1, 0; renewal yes, no; multiplier 1, 1.5; standby 0, 5) the lattice has
4 x 3 x 2 x 2 x 2 x 2 = 192 points. Liquidation cost and the equity daily sale limit are
not coordinates: they follow the haircut coordinate (normal at 5%, stressed at 7%, severe
at 10%) and change on the onset day itself, so a sale executed at the close of day t uses
the level in force on day t.

The named points (normal, tightened, severe, complete withdrawal) are evaluated at each
standby level; the first three equal the funding regimes of the stochastic runs.

``funding_conditions`` builds the ``FundingConditions`` of a study funding scenario (a
funding regime or a lattice point) with a standby limit and a renewal notice;
``point_of_conditions`` reads the lattice point back from conditions and refuses
conditions that are not exactly those of a lattice point, so the mapping is checked in
both directions. Rates and haircuts are decimals; the standby limit is in USD millions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from marginbound.config.lattice import COMPARISON_TOLERANCE, FundingLattice
from marginbound.config.schema import CostLevel, FundConfig, RegimeSet
from marginbound.funding.regimes import FundingConditions, FundingConditionsError
from marginbound.stress.cells import (
    NAMED_LATTICE_POINTS,
    Funding,
    FundingRegimeRef,
    LatticePoint,
    lattice_points,
)

LATTICE_POINTS: Final = 192
"""Points of the declared funding lattice, standby levels included."""
NAMED_FUNDING_POINTS: Final = 8
"""Named points of the declared lattice at each standby level: the subset searched with
the rolling-horizon policy."""


class LatticeError(ValueError):
    """Raised for a funding scenario that cannot be mapped onto the lattice or onto funding
    conditions."""


@dataclass(frozen=True, slots=True)
class FundingPoint:
    """One point of the funding lattice, standby limit included.

    Attributes:
        point: The five lender and market coordinates.
        standby_limit: Standby facility limit from the as-of date, USD millions.
    """

    point: LatticePoint
    standby_limit: float

    def __post_init__(self) -> None:
        if not isinstance(self.point, LatticePoint):
            raise LatticeError("a funding point carries a LatticePoint")
        limit = float(self.standby_limit)
        if not (math.isfinite(limit) and limit >= 0.0):
            raise LatticeError(f"the standby limit is finite and non-negative, got {limit}")
        object.__setattr__(self, "standby_limit", 0.0 if limit == 0.0 else limit)

    @property
    def key(self) -> str:
        """Canonical text: the point's key with the standby limit."""
        return f"{self.point.key}:s={self.standby_limit!r}"


def funding_points(lattice: FundingLattice) -> tuple[FundingPoint, ...]:
    """Every point of the lattice, standby levels included, in the order of
    ``FundingLattice.points``: overnight rollover slowest, standby limit fastest."""
    limits = tuple(float(v) for v in lattice.levels.standby_limit)
    return tuple(
        FundingPoint(point, limit) for point in lattice_points(lattice) for limit in limits
    )


def named_funding_points(lattice: FundingLattice) -> tuple[FundingPoint, ...]:
    """The named points at every standby level, named points in ``NAMED_LATTICE_POINTS``
    order and standby levels in lattice order."""
    limits = tuple(float(v) for v in lattice.levels.standby_limit)
    return tuple(
        FundingPoint(LatticePoint.named(lattice, name), limit)
        for name in NAMED_LATTICE_POINTS
        for limit in limits
    )


def _close(first: float, second: float) -> bool:
    return math.isclose(first, second, abs_tol=COMPARISON_TOLERANCE)


def same_point(first: LatticePoint, second: LatticePoint) -> bool:
    """True when two points have the same coordinates, decimals compared to the lattice's
    comparison tolerance."""
    return (
        _close(first.overnight_rollover, second.overnight_rollover)
        and _close(first.repo_haircut, second.repo_haircut)
        and _close(first.uncommitted_availability, second.uncommitted_availability)
        and first.term_renewal is second.term_renewal
        and _close(first.ia_multiplier, second.ia_multiplier)
    )


def point_name(lattice: FundingLattice, point: LatticePoint) -> str | None:
    """Name of a named point of the lattice, or None for an unnamed point."""
    for named in lattice.named_points:
        if same_point(point, LatticePoint.named(lattice, named.name)):
            return named.name
    return None


def is_lattice_point(lattice: FundingLattice, point: LatticePoint) -> bool:
    """True when every coordinate of the point is a level of the lattice."""
    return any(same_point(point, other) for other in lattice_points(lattice))


def liquidation_level(lattice: FundingLattice, point: LatticePoint) -> CostLevel:
    """Liquidation-cost level, which also sets the equity daily sale limit, of a point from
    the onset day.

    Raises:
        LatticeError: If the haircut is not a lattice level.
    """
    try:
        return lattice.liquidation_cost(point.repo_haircut)
    except KeyError:
        raise LatticeError(f"haircut {point.repo_haircut} is not a lattice level") from None


def regime_point(lattice: FundingLattice, regimes: RegimeSet, name: str) -> LatticePoint:
    """The lattice point equal to a funding regime: the named point of the same name,
    checked against the regime's coordinates and time profile.

    Raises:
        LatticeError: If the regime or the named point is missing or they differ.
    """
    try:
        regime = regimes.regime(name)
        point = LatticePoint.named(lattice, name)
    except (KeyError, ValueError):
        raise LatticeError(f"no funding regime and named point {name!r}") from None
    profile = lattice.time_profile
    agrees = (
        regimes.onset_day == lattice.onset_day
        and _close(regime.overnight_rollover_onset, point.overnight_rollover)
        and _close(regime.overnight_rollover_after, profile.overnight_rollover_after)
        and _close(regime.uncommitted_availability, point.uncommitted_availability)
        and regime.term_renewal is point.term_renewal
        and regime.term_renewal_scope == profile.term_renewal_scope
        and _close(regime.repo_haircut, point.repo_haircut)
        and regime.haircut_effective_lag_days == profile.repo_haircut_lag_days
        and regime.liquidation_cost is liquidation_level(lattice, point)
        and regime.liquidation_lag_days == profile.liquidation_lag_days
        and regime.liquidation_level_day == profile.liquidation_level_day
        and _close(regime.ia_multiplier, point.ia_multiplier)
        and regime.ia_multiplier_notice_offset_days == profile.ia_multiplier_notice_offset_days
    )
    if not agrees:
        raise LatticeError(f"funding regime {name!r} differs from the lattice point of its name")
    return point


def funding_conditions(
    funding: Funding,
    config: FundConfig,
    *,
    lattice: FundingLattice,
    regimes: RegimeSet,
    standby_limit: float,
    renewal_notice_days: int | None = None,
) -> FundingConditions:
    """Funding conditions of a study funding scenario.

    A funding regime is built from the regime file, as for stochastic runs. A lattice point
    is built under the lattice's time profile and cost mapping; a named point carries its
    name. The standby limit applies from the as-of date; the renewal notice is the
    configuration's unless given.

    Raises:
        LatticeError: If the point is not a point of the lattice, or the conditions cannot
            be built for the configuration.
    """
    notice = (
        config.repo.term_renewal_notice_days
        if renewal_notice_days is None
        else (renewal_notice_days)
    )
    try:
        if isinstance(funding, FundingRegimeRef):
            return FundingConditions.from_regime(
                regimes,
                funding.name,
                config,
                standby_limit=standby_limit,
                renewal_notice_days=notice,
            )
        if not isinstance(funding, LatticePoint):
            raise LatticeError(f"funding must be a regime or a lattice point, got {funding!r}")
        if not is_lattice_point(lattice, funding):
            raise LatticeError(f"{funding.key} is not a point of the lattice")
        return FundingConditions.from_lattice(
            lattice,
            config,
            overnight_rollover=funding.overnight_rollover,
            repo_haircut=funding.repo_haircut,
            uncommitted_availability=funding.uncommitted_availability,
            term_renewal=funding.term_renewal,
            ia_multiplier=funding.ia_multiplier,
            standby_limit=standby_limit,
            name=point_name(lattice, funding),
            renewal_notice_days=notice,
        )
    except FundingConditionsError as exc:
        raise LatticeError(str(exc)) from exc


def point_of_conditions(conditions: FundingConditions, lattice: FundingLattice) -> FundingPoint:
    """The lattice point of funding conditions: the inverse of ``funding_conditions`` on
    the lattice.

    Raises:
        LatticeError: If the onset day, a lag, the rollover after onset, the cost level or
            a coordinate is not exactly that of a lattice point.
    """
    profile = lattice.time_profile
    mismatches = [
        name
        for name, matches in (
            ("onset_day", conditions.onset_day == lattice.onset_day),
            (
                "overnight_rollover_after",
                _close(conditions.overnight_rollover_after, profile.overnight_rollover_after),
            ),
            (
                "availability_lag_days",
                conditions.availability_lag_days == profile.uncommitted_availability_lag_days,
            ),
            ("haircut_lag_days", conditions.haircut_lag_days == profile.repo_haircut_lag_days),
            (
                "liquidation_lag_days",
                conditions.liquidation_lag_days == profile.liquidation_lag_days,
            ),
            (
                "ia_notice_offset_days",
                conditions.ia_notice_offset_days == profile.ia_multiplier_notice_offset_days,
            ),
            ("ia_multiplier", conditions.ia_multiplier is not None),
        )
        if not matches
    ]
    if mismatches:
        raise LatticeError(
            f"conditions {conditions.name!r} differ from the lattice in {mismatches}"
        )
    assert conditions.ia_multiplier is not None
    try:
        point = LatticePoint(
            conditions.overnight_rollover_onset,
            conditions.repo_haircut,
            conditions.uncommitted_availability,
            conditions.term_renewal,
            conditions.ia_multiplier,
        )
    except ValueError as exc:
        raise LatticeError(str(exc)) from exc
    if not is_lattice_point(lattice, point):
        raise LatticeError(f"conditions {conditions.name!r} are at no lattice point")
    if conditions.liquidation_cost is not liquidation_level(lattice, point):
        raise LatticeError(f"conditions {conditions.name!r} carry another liquidation level")
    if not any(_close(conditions.standby_limit, v) for v in lattice.levels.standby_limit):
        raise LatticeError(f"standby limit {conditions.standby_limit} is not a lattice level")
    return FundingPoint(point, conditions.standby_limit)


__all__ = [
    "LATTICE_POINTS",
    "NAMED_FUNDING_POINTS",
    "FundingPoint",
    "LatticeError",
    "funding_conditions",
    "funding_points",
    "is_lattice_point",
    "liquidation_level",
    "named_funding_points",
    "point_name",
    "point_of_conditions",
    "regime_point",
    "same_point",
]
