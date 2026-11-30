"""Funding conditions in force on each day of a path, and the notices that reveal them.

A funding scenario is a named funding regime of the regime file, used for stochastic
runs, or a point of the funding lattice, used for deterministic stress (the complete
withdrawal of overnight funding is a named lattice point and not a regime). Before the
onset day every term is that of the normal point. From the onset day:

* overnight rollover: the scenario's fraction on the onset day, ``overnight_rollover_after``
  on later days;
* uncommitted availability: the scenario's fraction from ``availability_lag_days`` after
  onset;
* repo haircut: the scenario's haircut applies to the coverage test from
  ``haircut_lag_days`` after onset; the change is notified ``haircut_change_lag_days`` of
  the repo terms before it applies;
* term renewal: a term tranche whose renewal notice falls on or after the onset day is
  renewed only if the scenario renews; one noticed earlier is renewed. The notice day is
  ``term_renewal_notice_days`` before the maturity; a notice that would fall before day 1
  is due at or before the as-of date, so it counts as given before onset whatever the
  onset day, and is given on day 1. A renewed tranche runs ``renewal_term_days`` more
  business days and is noticed again before its new maturity;
* liquidation cost and the equity daily sale limit: the scenario's level from
  ``liquidation_lag_days`` (zero) after onset, so on the onset day itself; no notice;
* independent-amount multiplier: a scenario whose multiplier differs from the normal
  point's stresses it. The stressed multiplier, the larger of the scenario's and the
  agreement's, is notified ``ia_notice_offset_days`` after onset and effective after the
  agreement's notice period. A scenario at the normal point's multiplier, the normal and
  tightened regimes among them, leaves every contractual multiplier unchanged, so a
  contractual multiplier above 1 keeps its stress after onset; no scenario lowers it;
* standby limit: from the as-of date.

``FundingConditions`` is the lender's and the market's side: any component may query it by
day. ``FundingConditionsComponent`` gives its notices at the notifications position of each
day, and is the only giver of the notice subjects of this module. ``NotifiedFunding`` reads
those notices back from an observation, so a policy sees only what has been notified.

Notice subjects and contents (plain data):

==============================  ==========================================================
Subject                         Content
==============================  ==========================================================
``overnight_rollover``          Fraction of the overnight tranche rolled today, decimal.
``uncommitted_availability``    Availability fraction ``kappa`` of today, decimal.
``repo_haircut``                ``(effective_day, haircut)``: the haircut of the coverage
                                test from that day.
``term_renewal``                ``(tranche_id, maturity_day, renewed,
                                renewal_maturity_day)``; the last is None when not renewed.
``independent_amount_multiplier`` ``(dealer, effective_day, multiplier)``.
==============================  ==========================================================

Day arguments are grid day indices; rates and haircuts are decimals; the standby limit is
in USD millions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from marginbound.config.lattice import FundingLattice
from marginbound.config.schema import CostLevel, FundConfig, RegimeSet
from marginbound.funding.actions import FUNDING_CONDITIONS, check_contract_keys
from marginbound.funding.saleterms import sale_cost_in_force
from marginbound.institution.positions import EventPosition
from marginbound.simulation.components import Component, StepContext
from marginbound.simulation.errors import ActionError, InvalidInputError
from marginbound.simulation.plain import PlainValue, to_plain
from marginbound.simulation.policy import Notice, TermValue

NORMAL: Final = "normal"
"""Name of the normal regime and lattice point."""
COMPLETE_WITHDRAWAL: Final = "complete_withdrawal"
"""Name of the lattice point with no overnight rollover and no uncommitted availability."""

OVERNIGHT_ROLLOVER: Final = "overnight_rollover"
UNCOMMITTED_AVAILABILITY: Final = "uncommitted_availability"
REPO_HAIRCUT: Final = "repo_haircut"
TERM_RENEWAL: Final = "term_renewal"
IA_MULTIPLIER: Final = "independent_amount_multiplier"
FUNDING_SUBJECTS: Final = (
    OVERNIGHT_ROLLOVER,
    UNCOMMITTED_AVAILABILITY,
    REPO_HAIRCUT,
    TERM_RENEWAL,
    IA_MULTIPLIER,
)
"""Notice subjects given by ``FundingConditionsComponent``, in the order given on a day."""


class FundingConditionsError(InvalidInputError):
    """Raised for funding conditions that cannot be built or queried."""


def _day(day: object) -> int:
    if isinstance(day, bool) or not isinstance(day, int) or day < 1:
        raise FundingConditionsError(f"a business day of the path is at least 1, not {day!r}")
    return day


def _fraction(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0.0 <= value <= 1.0:
        raise FundingConditionsError(f"{name} must be in [0, 1], got {value!r}")
    return float(value)


@dataclass(frozen=True, slots=True)
class NormalTerms:
    """Terms of the normal point, in force before each coordinate changes.

    Attributes:
        overnight_rollover: Overnight rollover fraction.
        uncommitted_availability: Uncommitted availability fraction.
        term_renewal: Whether term tranches are renewed.
        liquidation_cost: Liquidation-cost level.
        ia_multiplier: Independent-amount multiplier of the normal point; a scenario at
            this level does not change any agreement's multiplier.
    """

    overnight_rollover: float = 1.0
    uncommitted_availability: float = 1.0
    term_renewal: bool = True
    liquidation_cost: CostLevel = CostLevel.NORMAL
    ia_multiplier: float = 1.0


@dataclass(frozen=True, slots=True)
class TermMaturity:
    """A maturity of a term tranche and its renewal notice.

    Attributes:
        tranche_id: Repo tranche.
        maturity_day: Day on which principal and interest fall due.
        notice_day: Day of the binding renewal notice.
        renewed: Whether the tranche is renewed at maturity; a renewed maturity settles
            interest only.
        renewal_maturity_day: Maturity of the renewed tranche; None when not renewed.
    """

    tranche_id: str
    maturity_day: int
    notice_day: int
    renewed: bool
    renewal_maturity_day: int | None

    def notice_value(self) -> TermValue:
        """Content of the renewal notice."""
        return (self.tranche_id, self.maturity_day, self.renewed, self.renewal_maturity_day)


@dataclass(frozen=True, slots=True)
class MultiplierChange:
    """A change of a dealer's independent-amount multiplier.

    Attributes:
        dealer: Dealer.
        notice_day: Day of the notice.
        effective_day: First day on which the multiplier applies.
        multiplier: New multiplier.
    """

    dealer: str
    notice_day: int
    effective_day: int
    multiplier: float


@dataclass(frozen=True, slots=True)
class HaircutChange:
    """A change of the repo haircut.

    Attributes:
        notice_day: Day of the notice.
        effective_day: First day whose coverage test uses the haircut.
        haircut: New haircut.
    """

    notice_day: int
    effective_day: int
    haircut: float


@dataclass(frozen=True, slots=True)
class FundingNotice:
    """A notice of the funding conditions, given at the notifications position of its day.

    Attributes:
        day: Day on which it is given.
        subject: One of ``FUNDING_SUBJECTS``.
        value: Content, plain data.
    """

    day: int
    subject: str
    value: TermValue


@dataclass(frozen=True, slots=True)
class FundingConditions:
    """Lender and market behaviour by day for one funding scenario.

    Build with ``normal``, ``from_regime``, ``from_lattice`` or ``from_named_point``.

    Attributes:
        name: Scenario name.
        onset_day: First day of the scenario's terms.
        overnight_rollover_onset: Rollover fraction on the onset day.
        overnight_rollover_after: Rollover fraction after the onset day.
        uncommitted_availability: Availability fraction from its lag.
        availability_lag_days: Business days from onset to the availability change.
        term_renewal: Whether tranches noticed on or after onset are renewed.
        repo_haircut: Repo haircut from its lag.
        haircut_lag_days: Business days from onset to the first test at the haircut.
        liquidation_cost: Liquidation-cost level from its lag.
        liquidation_lag_days: Business days from onset to the cost and limit change.
        ia_multiplier: Independent-amount multiplier once effective; None when every
            dealer keeps its contractual multiplier.
        ia_notice_offset_days: Business days from onset to the multiplier notice.
        standby_limit: Standby facility limit, USD millions.
        normal: Terms before each coordinate changes.
        normal_repo_haircut: Contractual repo haircut, in force before the change.
        haircut_change: The notified haircut change, or None.
        maturities: Term maturities within the horizon, with their notices, by day.
        multiplier_changes: Notified multiplier changes, by dealer order.
        base_multipliers: Contractual multiplier of each dealer.
        horizon_days: Last day of the horizon.
        renewal_notice_days: Business days of renewal notice before a maturity.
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
    ia_multiplier: float | None
    ia_notice_offset_days: int
    standby_limit: float
    normal: NormalTerms
    normal_repo_haircut: float
    haircut_change: HaircutChange | None
    maturities: tuple[TermMaturity, ...]
    multiplier_changes: tuple[MultiplierChange, ...]
    base_multipliers: tuple[tuple[str, float], ...]
    horizon_days: int
    renewal_notice_days: int

    # Builders -------------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        config: FundConfig,
        *,
        name: str,
        onset_day: int,
        overnight_rollover_onset: float,
        overnight_rollover_after: float,
        uncommitted_availability: float,
        availability_lag_days: int,
        term_renewal: bool,
        repo_haircut: float,
        haircut_lag_days: int,
        liquidation_cost: CostLevel,
        liquidation_lag_days: int,
        ia_multiplier: float | None,
        ia_notice_offset_days: int,
        standby_limit: float | None = None,
        normal: NormalTerms | None = None,
        renewal_notice_days: int | None = None,
    ) -> FundingConditions:
        """Conditions from explicit coordinates and the contract terms of ``config``.

        ``ia_multiplier`` None keeps every dealer at its contractual multiplier.

        Raises:
            FundingConditionsError: If a coordinate is out of range, a lag is negative, a
                change would be notified before day 1, or a tranche identifier collides
                with a shared contract key.
        """
        onset = _day(onset_day)
        for lag_name, lag in (
            ("availability_lag_days", availability_lag_days),
            ("haircut_lag_days", haircut_lag_days),
            ("liquidation_lag_days", liquidation_lag_days),
            ("ia_notice_offset_days", ia_notice_offset_days),
        ):
            if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
                raise FundingConditionsError(f"{lag_name} must be a non-negative integer")
        if not 0.0 <= repo_haircut < 1.0:
            raise FundingConditionsError(f"repo haircut must be in [0, 1), got {repo_haircut}")
        if ia_multiplier is not None and not ia_multiplier >= 1.0:
            raise FundingConditionsError(f"the multiplier is at least 1, got {ia_multiplier}")
        limit = config.standby.limit if standby_limit is None else float(standby_limit)
        if not limit >= 0.0:
            raise FundingConditionsError(f"standby limit must be non-negative, got {limit}")
        try:
            check_contract_keys(tranche.tranche_id for tranche in config.repo.tranches)
        except ActionError as error:
            raise FundingConditionsError(str(error)) from error
        terms = NormalTerms() if normal is None else normal
        notice_days = (
            config.repo.term_renewal_notice_days
            if renewal_notice_days is None
            else renewal_notice_days
        )
        if isinstance(notice_days, bool) or not isinstance(notice_days, int) or notice_days < 0:
            raise FundingConditionsError("renewal notice days must be a non-negative integer")
        horizon = config.time.horizon_days
        haircut_change = None
        if repo_haircut != config.repo.haircut:
            effective = onset + haircut_lag_days
            notice = effective - config.repo.haircut_change_lag_days
            if notice < 1:
                raise FundingConditionsError(
                    f"a haircut applying from day {effective} would be notified on day {notice}"
                )
            haircut_change = HaircutChange(notice, effective, float(repo_haircut))
        renew_after_onset = bool(term_renewal)
        maturities: list[TermMaturity] = []
        for tranche in config.repo.tranches:
            if tranche.maturity is None:
                continue
            maturity = tranche.maturity.day
            while maturity <= horizon:
                due = maturity - notice_days
                notice = max(1, due)
                renewed = terms.term_renewal if due < onset else renew_after_onset
                renewal = maturity + config.repo.renewal_term_days if renewed else None
                maturities.append(
                    TermMaturity(tranche.tranche_id, maturity, notice, renewed, renewal)
                )
                if renewal is None:
                    break
                maturity = renewal
        maturities.sort(key=lambda item: (item.maturity_day, item.tranche_id))
        bases = tuple(
            (agreement.dealer_id, agreement.independent_amount.multiplier)
            for agreement in config.agreements
        )
        changes: list[MultiplierChange] = []
        stresses = ia_multiplier is not None and float(ia_multiplier) != terms.ia_multiplier
        for agreement in config.agreements:
            ia = agreement.independent_amount
            if ia_multiplier is None or not stresses:
                continue
            stressed = max(float(ia_multiplier), ia.multiplier)
            if stressed == ia.multiplier:
                continue
            notice = onset + ia_notice_offset_days
            changes.append(
                MultiplierChange(
                    agreement.dealer_id,
                    notice,
                    notice + ia.multiplier_notice_days,
                    stressed,
                )
            )
        return cls(
            name=name,
            onset_day=onset,
            overnight_rollover_onset=_fraction(overnight_rollover_onset, "rollover"),
            overnight_rollover_after=_fraction(overnight_rollover_after, "rollover after"),
            uncommitted_availability=_fraction(uncommitted_availability, "availability"),
            availability_lag_days=availability_lag_days,
            term_renewal=renew_after_onset,
            repo_haircut=float(repo_haircut),
            haircut_lag_days=haircut_lag_days,
            liquidation_cost=liquidation_cost,
            liquidation_lag_days=liquidation_lag_days,
            ia_multiplier=None if ia_multiplier is None else float(ia_multiplier),
            ia_notice_offset_days=ia_notice_offset_days,
            standby_limit=limit,
            normal=terms,
            normal_repo_haircut=config.repo.haircut,
            haircut_change=haircut_change,
            maturities=tuple(maturities),
            multiplier_changes=tuple(changes),
            base_multipliers=bases,
            horizon_days=horizon,
            renewal_notice_days=notice_days,
        )

    @classmethod
    def normal_conditions(
        cls,
        config: FundConfig,
        *,
        standby_limit: float | None = None,
        renewal_notice_days: int | None = None,
    ) -> FundingConditions:
        """Normal funding on every day: every term as contracted."""
        terms = NormalTerms()
        return cls.build(
            config,
            name=NORMAL,
            onset_day=1,
            overnight_rollover_onset=terms.overnight_rollover,
            overnight_rollover_after=terms.overnight_rollover,
            uncommitted_availability=terms.uncommitted_availability,
            availability_lag_days=0,
            term_renewal=terms.term_renewal,
            repo_haircut=config.repo.haircut,
            haircut_lag_days=0,
            liquidation_cost=terms.liquidation_cost,
            liquidation_lag_days=0,
            ia_multiplier=None,
            ia_notice_offset_days=0,
            standby_limit=standby_limit,
            normal=terms,
            renewal_notice_days=renewal_notice_days,
        )

    @classmethod
    def from_regime(
        cls,
        regimes: RegimeSet,
        name: str,
        config: FundConfig,
        *,
        availability_lag_days: int = 0,
        standby_limit: float | None = None,
        renewal_notice_days: int | None = None,
    ) -> FundingConditions:
        """Conditions of a named funding regime, for stochastic runs.

        The normal terms are those of the set's normal regime when it has one. The
        availability lag is not a regime field; it defaults to the lattice's zero.

        Raises:
            FundingConditionsError: If the set has no regime of that name.
        """
        try:
            regime = regimes.regime(name)
        except KeyError:
            raise FundingConditionsError(f"no funding regime {name!r}") from None
        try:
            base = regimes.regime(NORMAL)
            normal = NormalTerms(
                base.overnight_rollover_onset,
                base.uncommitted_availability,
                base.term_renewal,
                base.liquidation_cost,
                base.ia_multiplier,
            )
        except KeyError:
            normal = NormalTerms()
        return cls.build(
            config,
            name=regime.name,
            onset_day=regimes.onset_day,
            overnight_rollover_onset=regime.overnight_rollover_onset,
            overnight_rollover_after=regime.overnight_rollover_after,
            uncommitted_availability=regime.uncommitted_availability,
            availability_lag_days=availability_lag_days,
            term_renewal=regime.term_renewal,
            repo_haircut=regime.repo_haircut,
            haircut_lag_days=regime.haircut_effective_lag_days,
            liquidation_cost=regime.liquidation_cost,
            liquidation_lag_days=regime.liquidation_lag_days,
            ia_multiplier=regime.ia_multiplier,
            ia_notice_offset_days=regime.ia_multiplier_notice_offset_days,
            standby_limit=standby_limit,
            normal=normal,
            renewal_notice_days=renewal_notice_days,
        )

    @classmethod
    def from_lattice(
        cls,
        lattice: FundingLattice,
        config: FundConfig,
        *,
        overnight_rollover: float,
        repo_haircut: float,
        uncommitted_availability: float,
        term_renewal: bool,
        ia_multiplier: float,
        standby_limit: float,
        name: str | None = None,
        renewal_notice_days: int | None = None,
    ) -> FundingConditions:
        """Conditions of a funding-lattice point under the lattice's time profile and
        cost mapping.

        Raises:
            FundingConditionsError: If the haircut has no cost level, the lattice has no
                normal point, or the multiplier's effective lag differs from an
                agreement's notice period.
        """
        profile = lattice.time_profile
        for agreement in config.agreements:
            if agreement.independent_amount.multiplier_notice_days != (
                profile.ia_multiplier_effective_lag_days
            ):
                raise FundingConditionsError(
                    f"{agreement.dealer_id}: multiplier notice period differs from the lattice"
                )
        try:
            level = lattice.liquidation_cost(repo_haircut)
            point = lattice.named_point(NORMAL)
            normal = NormalTerms(
                point.overnight_rollover,
                point.uncommitted_availability,
                point.term_renewal,
                lattice.liquidation_cost(point.repo_haircut),
                point.ia_multiplier,
            )
        except KeyError as error:
            raise FundingConditionsError(f"the lattice has no level for {error}") from None
        label = name or (
            f"rho{overnight_rollover:g}-h{round(repo_haircut * 100):d}"
            f"-k{uncommitted_availability:g}-{'renew' if term_renewal else 'norenew'}"
            f"-m{ia_multiplier:g}-s{standby_limit:g}"
        )
        return cls.build(
            config,
            name=label,
            onset_day=lattice.onset_day,
            overnight_rollover_onset=overnight_rollover,
            overnight_rollover_after=profile.overnight_rollover_after,
            uncommitted_availability=uncommitted_availability,
            availability_lag_days=profile.uncommitted_availability_lag_days,
            term_renewal=term_renewal,
            repo_haircut=repo_haircut,
            haircut_lag_days=profile.repo_haircut_lag_days,
            liquidation_cost=level,
            liquidation_lag_days=profile.liquidation_lag_days,
            ia_multiplier=ia_multiplier,
            ia_notice_offset_days=profile.ia_multiplier_notice_offset_days,
            standby_limit=standby_limit,
            normal=normal,
            renewal_notice_days=renewal_notice_days,
        )

    @classmethod
    def from_named_point(
        cls,
        lattice: FundingLattice,
        name: str,
        config: FundConfig,
        *,
        standby_limit: float | None = None,
        renewal_notice_days: int | None = None,
    ) -> FundingConditions:
        """Conditions of a named lattice point, for example the complete withdrawal of
        overnight funding; the standby limit defaults to the configured one.

        Raises:
            FundingConditionsError: If the lattice has no point of that name.
        """
        try:
            point = lattice.named_point(name)
        except KeyError:
            raise FundingConditionsError(f"no named lattice point {name!r}") from None
        return cls.from_lattice(
            lattice,
            config,
            overnight_rollover=point.overnight_rollover,
            repo_haircut=point.repo_haircut,
            uncommitted_availability=point.uncommitted_availability,
            term_renewal=point.term_renewal,
            ia_multiplier=point.ia_multiplier,
            standby_limit=config.standby.limit if standby_limit is None else standby_limit,
            name=name,
            renewal_notice_days=renewal_notice_days,
        )

    # Queries by day -------------------------------------------------------------------

    def overnight_rollover_on(self, day: int) -> float:
        """Fraction of the overnight tranche rolled on a day, notified that day."""
        d = _day(day)
        if d < self.onset_day:
            return self.normal.overnight_rollover
        if d == self.onset_day:
            return self.overnight_rollover_onset
        return self.overnight_rollover_after

    def uncommitted_availability_on(self, day: int) -> float:
        """Availability fraction ``kappa`` of a day, notified that day."""
        d = _day(day)
        if d < self.onset_day + self.availability_lag_days:
            return self.normal.uncommitted_availability
        return self.uncommitted_availability

    def repo_haircut_on(self, day: int) -> float:
        """Haircut of the repo coverage test of a day."""
        d = _day(day)
        change = self.haircut_change
        if change is not None and d >= change.effective_day:
            return change.haircut
        return self.normal_repo_haircut

    def term_renewed(self, notice_day: int) -> bool:
        """Whether a term tranche whose renewal notice falls on a day is renewed."""
        d = _day(notice_day)
        return self.normal.term_renewal if d < self.onset_day else self.term_renewal

    def maturities_on(self, day: int) -> tuple[TermMaturity, ...]:
        """Term maturities falling due on a day, in tranche order."""
        d = _day(day)
        return tuple(item for item in self.maturities if item.maturity_day == d)

    def maturity(self, tranche_id: str, maturity_day: int) -> TermMaturity | None:
        """The maturity of a tranche on a day, or None."""
        for item in self.maturities:
            if item.tranche_id == tranche_id and item.maturity_day == maturity_day:
                return item
        return None

    def liquidation_cost_on(self, day: int) -> CostLevel:
        """Liquidation-cost level, which also sets the equity daily sale limit, in force
        on a day: a sale executed at the close of the day uses it."""
        d = _day(day)
        if d < self.onset_day + self.liquidation_lag_days:
            return self.normal.liquidation_cost
        return self.liquidation_cost

    def base_multiplier(self, dealer: str) -> float:
        """Contractual multiplier of a dealer.

        Raises:
            FundingConditionsError: If the dealer has no agreement.
        """
        for name, multiplier in self.base_multipliers:
            if name == dealer:
                return multiplier
        raise FundingConditionsError(f"no agreement with {dealer!r}")

    def ia_multiplier_on(self, dealer: str, day: int) -> float:
        """Independent-amount multiplier of a dealer applying on a day."""
        d = _day(day)
        multiplier = self.base_multiplier(dealer)
        for change in self.multiplier_changes:
            if change.dealer == dealer and d >= change.effective_day:
                multiplier = change.multiplier
        return multiplier

    # Notices --------------------------------------------------------------------------

    def notices(self, day: int) -> tuple[FundingNotice, ...]:
        """Notices given at the notifications position of a day, in ``FUNDING_SUBJECTS``
        order."""
        d = _day(day)
        given = [
            FundingNotice(d, OVERNIGHT_ROLLOVER, self.overnight_rollover_on(d)),
            FundingNotice(d, UNCOMMITTED_AVAILABILITY, self.uncommitted_availability_on(d)),
        ]
        change = self.haircut_change
        if change is not None and change.notice_day == d:
            given.append(FundingNotice(d, REPO_HAIRCUT, (change.effective_day, change.haircut)))
        given.extend(
            FundingNotice(d, TERM_RENEWAL, item.notice_value())
            for item in self.maturities
            if item.notice_day == d
        )
        given.extend(
            FundingNotice(d, IA_MULTIPLIER, (item.dealer, item.effective_day, item.multiplier))
            for item in self.multiplier_changes
            if item.notice_day == d
        )
        return tuple(given)

    def notified_by(self, day: int, position: EventPosition) -> tuple[FundingNotice, ...]:
        """Every notice given by a position of a day, in the order given."""
        d = _day(day)
        if not isinstance(position, EventPosition):
            raise FundingConditionsError(f"position must be an EventPosition, got {position!r}")
        last = d if position >= EventPosition.NOTIFICATIONS else d - 1
        return tuple(notice for t in range(1, last + 1) for notice in self.notices(t))

    def check_configuration(self, config: FundConfig) -> None:
        """Refuse a configuration other than the one the conditions were built for.

        Raises:
            FundingConditionsError: If the contractual haircut, the term tranches, the
                dealers or the horizon differ.
        """
        tranches = {
            tranche.tranche_id
            for tranche in config.repo.tranches
            if tranche.maturity is not None and tranche.maturity.day <= config.time.horizon_days
        }
        dealers = tuple(
            (agreement.dealer_id, agreement.independent_amount.multiplier)
            for agreement in config.agreements
        )
        if (
            config.repo.haircut != self.normal_repo_haircut
            or tranches != {item.tranche_id for item in self.maturities}
            or dealers != self.base_multipliers
            or config.time.horizon_days != self.horizon_days
        ):
            raise FundingConditionsError(
                f"funding conditions {self.name!r} were built for another configuration"
            )

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form of the conditions."""
        record = to_plain(self)
        assert isinstance(record, dict)
        return record


# Reading the notices back ---------------------------------------------------------------


def _number(value: TermValue, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FundingConditionsError(f"malformed {name} notice content {value!r}")
    return float(value)


def _integer(value: TermValue, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FundingConditionsError(f"malformed {name} notice content {value!r}")
    return value


def _tuple(value: TermValue, length: int, name: str) -> tuple[TermValue, ...]:
    if not isinstance(value, tuple) or len(value) != length:
        raise FundingConditionsError(f"malformed {name} notice content {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class NotifiedFunding:
    """Funding conditions as notified up to the decision of a day.

    Built from the notices of an observation; contains nothing notified later. Terms not
    yet notified are not known: queries return the contractual terms or the last notice.

    Attributes:
        day: Day of the decision.
        rollovers: Rollover fraction by day notified.
        availabilities: Availability fraction by day notified.
        haircut_changes: Notified haircut changes, in order.
        renewals: Notified term renewals, in order.
        multiplier_changes: Notified multiplier changes, in order.
        base_haircut: Contractual repo haircut.
        base_multipliers: Contractual multiplier of each dealer.
    """

    day: int
    rollovers: Mapping[int, float]
    availabilities: Mapping[int, float]
    haircut_changes: tuple[HaircutChange, ...]
    renewals: tuple[TermMaturity, ...]
    multiplier_changes: tuple[MultiplierChange, ...]
    base_haircut: float
    base_multipliers: Mapping[str, float]

    @classmethod
    def from_notices(
        cls, notices: Sequence[Notice], config: FundConfig, day: int
    ) -> NotifiedFunding:
        """Funding notices given by the funding-conditions component up to the decision
        of ``day``; every other notice is ignored.

        Raises:
            FundingConditionsError: If a funding notice is malformed.
        """
        d = _day(day)
        rollovers: dict[int, float] = {}
        availabilities: dict[int, float] = {}
        haircuts: list[HaircutChange] = []
        renewals: list[TermMaturity] = []
        multipliers: list[MultiplierChange] = []
        for notice in notices:
            if notice.source != FUNDING_CONDITIONS or notice.subject not in FUNDING_SUBJECTS:
                continue
            if notice.day > d or (notice.day == d and notice.position > EventPosition.DECISION):
                continue
            value, subject = notice.value, notice.subject
            if subject == OVERNIGHT_ROLLOVER:
                rollovers[notice.day] = _number(value, subject)
            elif subject == UNCOMMITTED_AVAILABILITY:
                availabilities[notice.day] = _number(value, subject)
            elif subject == REPO_HAIRCUT:
                effective, haircut = _tuple(value, 2, subject)
                haircuts.append(
                    HaircutChange(
                        notice.day, _integer(effective, subject), _number(haircut, subject)
                    )
                )
            elif subject == TERM_RENEWAL:
                tranche, maturity, renewed, renewal = _tuple(value, 4, subject)
                if not isinstance(tranche, str) or not isinstance(renewed, bool):
                    raise FundingConditionsError(f"malformed renewal notice {value!r}")
                renewals.append(
                    TermMaturity(
                        tranche,
                        _integer(maturity, subject),
                        notice.day,
                        renewed,
                        None if renewal is None else _integer(renewal, subject),
                    )
                )
            else:
                dealer, effective, multiplier = _tuple(value, 3, subject)
                if not isinstance(dealer, str):
                    raise FundingConditionsError(f"malformed multiplier notice {value!r}")
                multipliers.append(
                    MultiplierChange(
                        dealer,
                        notice.day,
                        _integer(effective, subject),
                        _number(multiplier, subject),
                    )
                )
        return cls(
            day=d,
            rollovers=MappingProxyType(rollovers),
            availabilities=MappingProxyType(availabilities),
            haircut_changes=tuple(haircuts),
            renewals=tuple(renewals),
            multiplier_changes=tuple(multipliers),
            base_haircut=config.repo.haircut,
            base_multipliers=MappingProxyType(
                {a.dealer_id: a.independent_amount.multiplier for a in config.agreements}
            ),
        )

    def overnight_rollover(self) -> float | None:
        """Rollover fraction notified today; None if not notified."""
        return self.rollovers.get(self.day)

    def uncommitted_availability(self) -> float | None:
        """Availability fraction notified today; None if not notified."""
        return self.availabilities.get(self.day)

    def repo_haircut(self, day: int) -> float:
        """Haircut known to apply to the coverage test of a day: the last notified change
        effective by then, else the contractual haircut."""
        d = _day(day)
        haircut = self.base_haircut
        for change in self.haircut_changes:
            if change.effective_day <= d:
                haircut = change.haircut
        return haircut

    def renewal(self, tranche_id: str, maturity_day: int) -> TermMaturity | None:
        """The notified renewal decision of a maturity; None if not yet notified."""
        for item in self.renewals:
            if item.tranche_id == tranche_id and item.maturity_day == maturity_day:
                return item
        return None

    def ia_multiplier(self, dealer: str, day: int) -> float:
        """Multiplier known to apply to a dealer on a day."""
        d = _day(day)
        multiplier = self.base_multipliers.get(dealer)
        if multiplier is None:
            raise FundingConditionsError(f"no agreement with {dealer!r}")
        for change in self.multiplier_changes:
            if change.dealer == dealer and change.effective_day <= d:
                multiplier = change.multiplier
        return multiplier


# Component ------------------------------------------------------------------------------


class FundingConditionsComponent(Component):
    """Gives the notices of the funding conditions and exposes their terms in force.

    At the notifications position of each day it gives ``conditions.notices(day)``. At the
    decision position its terms in force, from the notices given and the terms in force
    today, are:

    ``overnight_rollover``, ``uncommitted_availability``, ``repo_haircut`` (the
    haircut of today's test), ``repo_haircut_next_day`` (as notified by today),
    ``liquidation_cost``, ``treasury_cost_rate``, ``equity_cost_rate``,
    ``equity_daily_limit_fraction``, ``equity_daily_limit`` (index units, or None) and
    ``standby_limit``. The scenario's name is not exposed: a policy learns the conditions
    only from what has been notified and from the terms in force today.

    Raises:
        FundingConditionsError: At the first notifications if the conditions were built
            for another configuration.
    """

    def __init__(self, conditions: FundingConditions, *, name: str = FUNDING_CONDITIONS) -> None:
        super().__init__(name)
        if not isinstance(conditions, FundingConditions):
            raise FundingConditionsError("expected FundingConditions")
        self.conditions = conditions

    def notifications(self, context: StepContext) -> None:
        """Give the day's funding notices."""
        if context.day == 1:
            self.conditions.check_configuration(context.state.configuration)
        for notice in self.conditions.notices(context.day):
            context.give_notice(FUNDING_CONDITIONS, notice.subject, notice.value)

    def terms_in_force(self, context: StepContext) -> Mapping[str, TermValue]:
        """Terms in force at the decision of the day."""
        config = context.state.configuration
        day = context.day
        notified = NotifiedFunding.from_notices(context.journal.notices, config, day)
        cost = sale_cost_in_force(config.sales, self.conditions.liquidation_cost_on(day))
        opening_equity = context.state.portfolio.opening_quantity(config.equity.line_id)
        terms: dict[str, TermValue] = {
            "overnight_rollover": notified.overnight_rollover(),
            "uncommitted_availability": notified.uncommitted_availability(),
            "repo_haircut": notified.repo_haircut(day),
            "repo_haircut_next_day": notified.repo_haircut(day + 1),
            "standby_limit": self.conditions.standby_limit,
        }
        terms.update(cost.as_terms(opening_equity))
        return terms
