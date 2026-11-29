"""Funding terms by day from a point of the funding lattice.

A lattice point fixes the overnight rollover fraction on the onset day, the uncommitted
availability, the repo haircut, term renewal, the independent-amount multiplier and the
standby limit. Before the onset day every term is that of the normal point. The time
profile of the lattice file sets when each coordinate applies:

- overnight rollover: the point's fraction on the onset day, the profile's
  ``overnight_rollover_after`` on later days;
- uncommitted availability: from ``uncommitted_availability_lag_days`` after onset;
- repo haircut: from ``repo_haircut_lag_days`` after onset;
- term renewal: maturities whose renewal notice falls on or after the onset day;
- independent-amount multiplier: notified ``ia_multiplier_notice_offset_days`` after onset
  and effective ``ia_multiplier_effective_lag_days`` after the notice;
- standby limit: from the as-of date.

Liquidation cost and the equity sale limit follow the haircut coordinate through the
lattice's ``liquidation_by_haircut`` mapping and apply from the onset day.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from marginbound.config.lattice import FundingLattice
from marginbound.config.schema import CostLevel
from marginbound.sizing.sensitivities import SizingError


@dataclass(frozen=True, slots=True)
class FundingScenario:
    """Lender and market behaviour by day.

    Attributes:
        name: Scenario name.
        onset_day: First day of the stressed terms.
        overnight_rollover_onset: Overnight rollover fraction on the onset day.
        overnight_rollover_after: Overnight rollover fraction after the onset day.
        uncommitted_availability: Availability fraction from the availability lag.
        availability_lag_days: Business days from onset to the availability change.
        term_renewal: Whether maturities noticed on or after onset are renewed.
        repo_haircut: Repo haircut from the haircut lag.
        haircut_lag_days: Business days from onset to the haircut change.
        liquidation_cost: Sale-cost level from the onset day.
        ia_multiplier: Independent-amount multiplier once effective.
        ia_notice_offset_days: Business days from onset to the multiplier notice.
        ia_effective_lag_days: Business days from the notice to the multiplier change.
    """

    name: str
    onset_day: int
    overnight_rollover_onset: float
    overnight_rollover_after: float
    uncommitted_availability: float
    availability_lag_days: int
    term_renewal: bool
    repo_haircut: float
    haircut_lag_days: int
    liquidation_cost: CostLevel
    ia_multiplier: float
    ia_notice_offset_days: int
    ia_effective_lag_days: int

    @property
    def ia_notice_day(self) -> int:
        """Day on which the multiplier is notified."""
        return self.onset_day + self.ia_notice_offset_days

    @property
    def ia_effective_day(self) -> int:
        """First day on which the multiplier applies."""
        return self.ia_notice_day + self.ia_effective_lag_days


@dataclass(frozen=True, slots=True)
class LatticePoint:
    """One point of the funding lattice; ``name`` is that of a named point, if any."""

    overnight_rollover: float
    repo_haircut: float
    uncommitted_availability: float
    term_renewal: bool
    ia_multiplier: float
    standby_limit: float
    name: str = field(default="", compare=False)

    @property
    def label(self) -> str:
        """Compact identifier, for example rho0.5-h7-k0-renew-m1-s5."""
        return (
            f"rho{self.overnight_rollover:g}-h{round(self.repo_haircut * 100):d}"
            f"-k{self.uncommitted_availability:g}-{'renew' if self.term_renewal else 'norenew'}"
            f"-m{self.ia_multiplier:g}-s{self.standby_limit:g}"
        )

    def scenario(self, lattice: FundingLattice) -> FundingScenario:
        """Funding scenario of the point under the lattice's time profile.

        Raises:
            SizingError: If the haircut has no liquidation-cost level in the lattice.
        """
        profile = lattice.time_profile
        try:
            cost = lattice.liquidation_cost(self.repo_haircut)
        except KeyError:
            raise SizingError(
                f"no liquidation-cost level for a haircut of {self.repo_haircut}"
            ) from None
        return FundingScenario(
            name=self.name or self.label,
            onset_day=lattice.onset_day,
            overnight_rollover_onset=self.overnight_rollover,
            overnight_rollover_after=profile.overnight_rollover_after,
            uncommitted_availability=self.uncommitted_availability,
            availability_lag_days=profile.uncommitted_availability_lag_days,
            term_renewal=self.term_renewal,
            repo_haircut=self.repo_haircut,
            haircut_lag_days=profile.repo_haircut_lag_days,
            liquidation_cost=cost,
            ia_multiplier=self.ia_multiplier,
            ia_notice_offset_days=profile.ia_multiplier_notice_offset_days,
            ia_effective_lag_days=profile.ia_multiplier_effective_lag_days,
        )


def _named(lattice: FundingLattice, point: LatticePoint) -> str:
    for named in lattice.named_points:
        if (
            named.overnight_rollover == point.overnight_rollover
            and named.repo_haircut == point.repo_haircut
            and named.uncommitted_availability == point.uncommitted_availability
            and named.term_renewal is point.term_renewal
            and named.ia_multiplier == point.ia_multiplier
        ):
            return named.name
    return ""


def lattice_points(lattice: FundingLattice) -> tuple[LatticePoint, ...]:
    """Every lattice point, overnight rollover varying slowest; named points carry names."""
    points = []
    for values in lattice.points():
        point = LatticePoint(*values)
        points.append(LatticePoint(*values, name=_named(lattice, point)))
    return tuple(points)


def named_point(lattice: FundingLattice, name: str, standby_limit: float) -> LatticePoint:
    """A named point at a standby-limit level.

    Raises:
        SizingError: If the name is unknown or the standby limit is not a lattice level.
    """
    try:
        named = lattice.named_point(name)
    except KeyError:
        known = ", ".join(point.name for point in lattice.named_points)
        raise SizingError(f"unknown named point {name!r}; expected one of {known}") from None
    if standby_limit not in lattice.levels.standby_limit:
        raise SizingError(f"standby limit {standby_limit} is not a lattice level")
    return LatticePoint(
        overnight_rollover=named.overnight_rollover,
        repo_haircut=named.repo_haircut,
        uncommitted_availability=named.uncommitted_availability,
        term_renewal=named.term_renewal,
        ia_multiplier=named.ia_multiplier,
        standby_limit=standby_limit,
        name=named.name,
    )


def point_by_label(lattice: FundingLattice, label: str) -> LatticePoint:
    """Lattice point with the given label.

    Raises:
        SizingError: If no lattice point has the label.
    """
    for point in lattice_points(lattice):
        if point.label == label:
            return point
    raise SizingError(f"no lattice point is labelled {label!r}")
