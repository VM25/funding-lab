"""Funding terms by day from the funding lattice and the named funding regimes.

A lattice point fixes the overnight rollover fraction on the onset day, the uncommitted
availability, the repo haircut, term renewal, the independent-amount multiplier and the
standby limit. Before the onset day every term is that of the lattice's normal point. The
time profile of the lattice file sets when each coordinate applies:

- overnight rollover: the point's fraction on the onset day, the profile's
  ``overnight_rollover_after`` on later days;
- uncommitted availability: from ``uncommitted_availability_lag_days`` after onset;
- repo haircut: from ``repo_haircut_lag_days`` after onset;
- term renewal: maturities whose renewal notice falls on or after the onset day;
- independent-amount multiplier: notified ``ia_multiplier_notice_offset_days`` after onset
  and effective ``ia_multiplier_effective_lag_days`` after the notice;
- liquidation cost and the equity daily sale limit: the level that the lattice's
  ``liquidation_by_haircut`` assigns to the point's haircut, from ``liquidation_lag_days``
  after onset (zero: the onset day itself), so a sale executed at the close of day ``t``
  uses the level in force on day ``t``;
- standby limit: from the as-of date.

A named funding regime of the regime file gives the same terms for the stochastic runs.
Its onset day, coordinates, lags and cost level are read from the regime file; the
availability lag, the multiplier's effective lag and the normal terms before onset come
from the lattice. ``funding_checks`` cross-checks the two files and a configuration;
a scenario is built from them only when every check passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from marginbound.config.lattice import FundingLattice, all_passed, funding_consistency
from marginbound.config.schema import CostLevel, FundConfig, FundingRegime, RegimeSet
from marginbound.sizing.sensitivities import SizingError

NORMAL_POINT: Final = "normal"
"""Name of the lattice point and funding regime whose terms apply before onset."""


@dataclass(frozen=True, slots=True)
class NormalTerms:
    """Terms in force before the onset day.

    Attributes:
        overnight_rollover: Overnight rollover fraction.
        uncommitted_availability: Uncommitted availability fraction.
        repo_haircut: Repo haircut.
        term_renewal: Whether term maturities are renewed.
        ia_multiplier: Independent-amount multiplier.
        liquidation_cost: Sale-cost level, which also sets the equity daily sale limit.
    """

    overnight_rollover: float
    uncommitted_availability: float
    repo_haircut: float
    term_renewal: bool
    ia_multiplier: float
    liquidation_cost: CostLevel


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
        liquidation_cost: Sale-cost level from the liquidation lag.
        liquidation_lag_days: Business days from onset to the change in sale cost and
            equity sale limit.
        ia_multiplier: Independent-amount multiplier once effective.
        ia_notice_offset_days: Business days from onset to the multiplier notice.
        ia_effective_lag_days: Business days from the notice to the multiplier change.
        normal: Terms in force before each coordinate changes.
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
    liquidation_lag_days: int
    ia_multiplier: float
    ia_notice_offset_days: int
    ia_effective_lag_days: int
    normal: NormalTerms

    @property
    def ia_notice_day(self) -> int:
        """Day on which the multiplier is notified."""
        return self.onset_day + self.ia_notice_offset_days

    @property
    def ia_effective_day(self) -> int:
        """First day on which the multiplier applies."""
        return self.ia_notice_day + self.ia_effective_lag_days

    @property
    def liquidation_day(self) -> int:
        """First day on which the scenario's sale cost and sale limit apply."""
        return self.onset_day + self.liquidation_lag_days

    def same_terms(self, other: FundingScenario) -> bool:
        """Whether two scenarios have the same terms on every day, whatever their names."""
        return _terms(self) == _terms(other)


def _terms(scenario: FundingScenario) -> tuple[object, ...]:
    return (
        scenario.onset_day,
        scenario.overnight_rollover_onset,
        scenario.overnight_rollover_after,
        scenario.uncommitted_availability,
        scenario.availability_lag_days,
        scenario.term_renewal,
        scenario.repo_haircut,
        scenario.haircut_lag_days,
        scenario.liquidation_cost,
        scenario.liquidation_lag_days,
        scenario.ia_multiplier,
        scenario.ia_notice_offset_days,
        scenario.ia_effective_lag_days,
        scenario.normal,
    )


def _liquidation_cost(lattice: FundingLattice, repo_haircut: float) -> CostLevel:
    try:
        return lattice.liquidation_cost(repo_haircut)
    except KeyError:
        raise SizingError(f"no liquidation-cost level for a haircut of {repo_haircut}") from None


def normal_terms(lattice: FundingLattice) -> NormalTerms:
    """Terms of the lattice's normal point, in force before onset.

    Raises:
        SizingError: If the lattice has no normal point or its haircut no cost level.
    """
    try:
        point = lattice.named_point(NORMAL_POINT)
    except KeyError:
        raise SizingError(f"the lattice has no {NORMAL_POINT!r} point") from None
    return NormalTerms(
        overnight_rollover=point.overnight_rollover,
        uncommitted_availability=point.uncommitted_availability,
        repo_haircut=point.repo_haircut,
        term_renewal=point.term_renewal,
        ia_multiplier=point.ia_multiplier,
        liquidation_cost=_liquidation_cost(lattice, point.repo_haircut),
    )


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
        """Funding scenario of the point under the lattice's time profile and cost mapping.

        Raises:
            SizingError: If the haircut has no liquidation-cost level in the lattice, or the
                lattice has no normal point.
        """
        profile = lattice.time_profile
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
            liquidation_cost=_liquidation_cost(lattice, self.repo_haircut),
            liquidation_lag_days=profile.liquidation_lag_days,
            ia_multiplier=self.ia_multiplier,
            ia_notice_offset_days=profile.ia_multiplier_notice_offset_days,
            ia_effective_lag_days=profile.ia_multiplier_effective_lag_days,
            normal=normal_terms(lattice),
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


def funding_checks(lattice: FundingLattice, regimes: RegimeSet, config: FundConfig) -> None:
    """Require the lattice, the regime file and a configuration to agree.

    Raises:
        SizingError: Naming every failed check of
            ``marginbound.config.lattice.funding_consistency``.
    """
    checks = funding_consistency(lattice, regimes, config, normal_point=NORMAL_POINT)
    if not all_passed(checks):
        failed = "; ".join(
            f"{check.name}: expected {check.expected}, found {check.actual}"
            for check in checks
            if not check.passed
        )
        raise SizingError(f"funding files and configuration disagree: {failed}")


def _regime(regimes: RegimeSet, name: str) -> FundingRegime:
    try:
        return regimes.regime(name)
    except KeyError:
        known = ", ".join(regime.name for regime in regimes.regimes)
        raise SizingError(f"unknown funding regime {name!r}; expected one of {known}") from None


def regime_scenario(regimes: RegimeSet, lattice: FundingLattice, name: str) -> FundingScenario:
    """Funding scenario of a named regime of the regime file.

    Args:
        regimes: Named funding regimes.
        lattice: Funding lattice supplying the availability lag, the multiplier's effective
            lag and the normal terms.
        name: Regime name.

    Raises:
        SizingError: If the regime is unknown or the lattice has no normal point.
    """
    regime = _regime(regimes, name)
    profile = lattice.time_profile
    return FundingScenario(
        name=regime.name,
        onset_day=regimes.onset_day,
        overnight_rollover_onset=regime.overnight_rollover_onset,
        overnight_rollover_after=regime.overnight_rollover_after,
        uncommitted_availability=regime.uncommitted_availability,
        availability_lag_days=profile.uncommitted_availability_lag_days,
        term_renewal=regime.term_renewal,
        repo_haircut=regime.repo_haircut,
        haircut_lag_days=regime.haircut_effective_lag_days,
        liquidation_cost=regime.liquidation_cost,
        liquidation_lag_days=regime.liquidation_lag_days,
        ia_multiplier=regime.ia_multiplier,
        ia_notice_offset_days=regime.ia_multiplier_notice_offset_days,
        ia_effective_lag_days=profile.ia_multiplier_effective_lag_days,
        normal=normal_terms(lattice),
    )


def regime_point(
    regimes: RegimeSet, lattice: FundingLattice, name: str, standby_limit: float
) -> tuple[LatticePoint, FundingScenario]:
    """Lattice point and scenario of a named regime at a standby-limit level.

    The regime's scenario must have the terms of the lattice point of the same name.

    Raises:
        SizingError: If the regime or point is unknown, or the two disagree.
    """
    point = named_point(lattice, name, standby_limit)
    scenario = regime_scenario(regimes, lattice, name)
    if not scenario.same_terms(point.scenario(lattice)):
        raise SizingError(f"regime {name!r} differs from the lattice point of the same name")
    return point, scenario
