"""Funding lattice: the grid of lender and market behaviour used for stress testing.

A lattice point fixes six coordinates. Before the onset day every point behaves as the
normal point. With the onset day equal to the market-shock onset:

- overnight rollover: the fraction of the overnight tranche rolled on the onset day; the
  fraction is ``overnight_rollover_after`` on later days;
- uncommitted availability: the availability fraction from the onset day onwards;
- repo haircut: applies from ``repo_haircut_lag_days`` after the onset day;
- term renewal: whether term tranches whose renewal notice falls on or after the onset day
  are renewed;
- independent-amount multiplier: notified ``ia_multiplier_notice_offset_days`` after the
  onset day and effective ``ia_multiplier_effective_lag_days`` after the notice;
- standby limit: applies from the as-of date.

Liquidation cost and the equity daily sale limit are not coordinates: they follow the
repo-haircut coordinate through ``liquidation_by_haircut`` and apply from
``liquidation_lag_days`` (zero) after onset, so they change on the onset day itself. A sale
executed at the close of day t uses the level in force on day t. Named points carry the
first five coordinates; each is evaluated at every standby-limit level. Rates and haircuts
are decimals; the standby limit is in USD millions.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from marginbound.config.schema import (
    BusinessDays,
    ConfigError,
    CostLevel,
    FundConfig,
    FundingRegime,
    Haircut,
    Identifier,
    Multiplier,
    PositiveBusinessDays,
    RegimeSet,
    UnitRate,
    UsdMillions,
    read_json_file,
)

LATTICE_SCHEMA_VERSION: Literal[1] = 1

COMPARISON_TOLERANCE = 1e-12
"""Absolute tolerance for comparing decimal coordinates read from different files."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


def _strictly_unique[T](values: tuple[T, ...], name: str) -> tuple[T, ...]:
    if len(values) != len(set(values)):
        raise ValueError(f"{name} levels must be unique")
    return values


class LatticeLevels(_Model):
    """Levels of each lattice coordinate, in reporting order."""

    overnight_rollover: tuple[UnitRate, ...] = Field(min_length=1)
    repo_haircut: tuple[Haircut, ...] = Field(min_length=1)
    uncommitted_availability: tuple[UnitRate, ...] = Field(min_length=1)
    term_renewal: tuple[bool, ...] = Field(min_length=1)
    ia_multiplier: tuple[Multiplier, ...] = Field(min_length=1)
    standby_limit: tuple[UsdMillions, ...] = Field(min_length=1)
    """Standby facility limit (USD millions)."""

    @field_validator(
        "overnight_rollover",
        "repo_haircut",
        "uncommitted_availability",
        "ia_multiplier",
        "standby_limit",
    )
    @classmethod
    def _unique_numbers(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        return _strictly_unique(value, "lattice")

    @field_validator("term_renewal")
    @classmethod
    def _unique_flags(cls, value: tuple[bool, ...]) -> tuple[bool, ...]:
        return _strictly_unique(value, "term_renewal")

    @property
    def point_count(self) -> int:
        """Number of lattice points."""
        return math.prod(
            len(levels)
            for levels in (
                self.overnight_rollover,
                self.repo_haircut,
                self.uncommitted_availability,
                self.term_renewal,
                self.ia_multiplier,
                self.standby_limit,
            )
        )


class LatticeTimeProfile(_Model):
    """When each coordinate takes effect relative to the onset day (business days)."""

    before_onset: Literal["normal_point"]
    overnight_rollover_applies: Literal["onset_day_only"]
    overnight_rollover_after: UnitRate
    """Rollover fraction on every business day after the onset day."""
    uncommitted_availability_lag_days: BusinessDays
    """Availability applies from this many business days after onset, then persists."""
    repo_haircut_lag_days: PositiveBusinessDays
    """The haircut applies from this many business days after onset, then persists."""
    term_renewal_scope: Literal["renewal_notice_on_or_after_onset"]
    """Term renewal governs the tranches whose renewal notice falls on or after onset."""
    liquidation_lag_days: Literal[0]
    """Liquidation cost and the equity daily sale limit apply from this many business days
    after onset, then persist."""
    liquidation_level_day: Literal["execution_day"]
    """A sale uses the cost level and sale limit in force on its execution day."""
    ia_multiplier_notice_offset_days: BusinessDays
    """The multiplier is notified this many business days after onset."""
    ia_multiplier_effective_lag_days: PositiveBusinessDays
    """The multiplier takes effect this many business days after its notice."""
    standby_limit_from: Literal["as_of"]


class LiquidationLevel(_Model):
    """Liquidation-cost level, which also selects the sale limits, at one haircut level."""

    repo_haircut: Haircut
    liquidation_cost: CostLevel


class NamedPoint(_Model):
    """A named lattice point; it is evaluated at every standby-limit level."""

    name: Identifier
    overnight_rollover: UnitRate
    repo_haircut: Haircut
    uncommitted_availability: UnitRate
    term_renewal: bool
    ia_multiplier: Multiplier


class FundingLattice(_Model):
    """Funding lattice: coordinate levels, time profile, cost mapping and named points."""

    schema_version: Literal[1]
    onset_day: Annotated[int, Field(ge=1)]
    levels: LatticeLevels
    time_profile: LatticeTimeProfile
    liquidation_by_haircut: tuple[LiquidationLevel, ...] = Field(min_length=1)
    named_points: tuple[NamedPoint, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        haircuts = [level.repo_haircut for level in self.liquidation_by_haircut]
        if sorted(haircuts) != sorted(self.levels.repo_haircut) or len(haircuts) != len(
            set(haircuts)
        ):
            raise ValueError("liquidation_by_haircut must map each haircut level exactly once")
        names = [point.name for point in self.named_points]
        if len(names) != len(set(names)):
            raise ValueError("named point names must be unique")
        levels = self.levels
        for point in self.named_points:
            for coordinate, value, allowed in (
                ("overnight_rollover", point.overnight_rollover, levels.overnight_rollover),
                ("repo_haircut", point.repo_haircut, levels.repo_haircut),
                (
                    "uncommitted_availability",
                    point.uncommitted_availability,
                    levels.uncommitted_availability,
                ),
                ("term_renewal", point.term_renewal, levels.term_renewal),
                ("ia_multiplier", point.ia_multiplier, levels.ia_multiplier),
            ):
                if value not in allowed:
                    raise ValueError(
                        f"named point {point.name}: {coordinate} {value} is not a lattice level"
                    )
        return self

    def liquidation_cost(self, repo_haircut: float) -> CostLevel:
        """Liquidation-cost level of a haircut level.

        Raises:
            KeyError: If the haircut is not a lattice level.
        """
        for level in self.liquidation_by_haircut:
            if math.isclose(level.repo_haircut, repo_haircut, abs_tol=COMPARISON_TOLERANCE):
                return level.liquidation_cost
        raise KeyError(repo_haircut)

    def named_point(self, name: str) -> NamedPoint:
        """Named point by name.

        Raises:
            KeyError: If no point has the name.
        """
        for point in self.named_points:
            if point.name == name:
                return point
        raise KeyError(name)

    def points(self) -> tuple[tuple[float, float, float, bool, float, float], ...]:
        """Every lattice point as (rollover, haircut, availability, renewal, multiplier,
        standby limit), overnight rollover varying slowest."""
        levels = self.levels
        return tuple(
            itertools.product(
                levels.overnight_rollover,
                levels.repo_haircut,
                levels.uncommitted_availability,
                levels.term_renewal,
                levels.ia_multiplier,
                levels.standby_limit,
            )
        )


class ConsistencyCheck(_Model):
    """One cross-file consistency check."""

    name: str
    expected: str
    actual: str
    passed: bool


def _check(name: str, expected: object, actual: object, passed: bool) -> ConsistencyCheck:
    return ConsistencyCheck(name=name, expected=str(expected), actual=str(actual), passed=passed)


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=COMPARISON_TOLERANCE)


def _regime_checks(lattice: FundingLattice, regime: FundingRegime) -> list[ConsistencyCheck]:
    prefix = f"regime.{regime.name}"
    try:
        point = lattice.named_point(regime.name)
    except KeyError:
        return [_check(f"{prefix}.named_point", "present", "absent", passed=False)]
    profile = lattice.time_profile
    pairs: list[tuple[str, object, object, bool]] = [
        (
            "overnight_rollover_onset",
            point.overnight_rollover,
            regime.overnight_rollover_onset,
            _close(point.overnight_rollover, regime.overnight_rollover_onset),
        ),
        (
            "overnight_rollover_after",
            profile.overnight_rollover_after,
            regime.overnight_rollover_after,
            _close(profile.overnight_rollover_after, regime.overnight_rollover_after),
        ),
        (
            "term_renewal",
            point.term_renewal,
            regime.term_renewal,
            (point.term_renewal is regime.term_renewal),
        ),
        (
            "term_renewal_scope",
            profile.term_renewal_scope,
            regime.term_renewal_scope,
            profile.term_renewal_scope == regime.term_renewal_scope,
        ),
        (
            "uncommitted_availability",
            point.uncommitted_availability,
            regime.uncommitted_availability,
            _close(point.uncommitted_availability, regime.uncommitted_availability),
        ),
        (
            "repo_haircut",
            point.repo_haircut,
            regime.repo_haircut,
            _close(point.repo_haircut, regime.repo_haircut),
        ),
        (
            "haircut_effective_lag_days",
            profile.repo_haircut_lag_days,
            regime.haircut_effective_lag_days,
            profile.repo_haircut_lag_days == regime.haircut_effective_lag_days,
        ),
        (
            "liquidation_cost",
            lattice.liquidation_cost(point.repo_haircut).value,
            regime.liquidation_cost.value,
            lattice.liquidation_cost(point.repo_haircut) is regime.liquidation_cost,
        ),
        (
            "liquidation_lag_days",
            profile.liquidation_lag_days,
            regime.liquidation_lag_days,
            profile.liquidation_lag_days == regime.liquidation_lag_days,
        ),
        (
            "liquidation_level_day",
            profile.liquidation_level_day,
            regime.liquidation_level_day,
            profile.liquidation_level_day == regime.liquidation_level_day,
        ),
        (
            "ia_multiplier",
            point.ia_multiplier,
            regime.ia_multiplier,
            _close(point.ia_multiplier, regime.ia_multiplier),
        ),
        (
            "ia_multiplier_notice_offset_days",
            profile.ia_multiplier_notice_offset_days,
            regime.ia_multiplier_notice_offset_days,
            profile.ia_multiplier_notice_offset_days == regime.ia_multiplier_notice_offset_days,
        ),
    ]
    return [
        _check(f"{prefix}.{name}", expected, actual, passed)
        for name, expected, actual, passed in pairs
    ]


def _standby_limits_match(lattice_levels: Sequence[float], config_levels: Sequence[float]) -> bool:
    def covered(values: Sequence[float], by: Sequence[float]) -> bool:
        return all(any(_close(value, other) for other in by) for value in values)

    return covered(lattice_levels, config_levels) and covered(config_levels, lattice_levels)


def _configuration_checks(lattice: FundingLattice, config: FundConfig) -> list[ConsistencyCheck]:
    profile = lattice.time_profile
    checks = [
        _check(
            f"agreement.{agreement.dealer_id}.ia_multiplier_effective_lag_days",
            profile.ia_multiplier_effective_lag_days,
            agreement.independent_amount.multiplier_notice_days,
            profile.ia_multiplier_effective_lag_days
            == agreement.independent_amount.multiplier_notice_days,
        )
        for agreement in config.agreements
    ]
    lattice_limits = tuple(sorted(lattice.levels.standby_limit))
    config_limits = tuple(sorted({config.standby.limit, *config.standby.limit_sensitivities}))
    checks.append(
        _check(
            "standby_limit_levels_equal_configuration",
            lattice_limits,
            config_limits,
            _standby_limits_match(lattice_limits, config_limits),
        )
    )
    return checks


def funding_consistency(
    lattice: FundingLattice,
    regimes: RegimeSet,
    config: FundConfig,
    normal_point: str = "normal",
) -> tuple[ConsistencyCheck, ...]:
    """Cross-checks of the lattice against the named regimes and a fund configuration.

    Every named regime must equal the lattice point of the same name under the lattice
    time profile and cost mapping, including the term-renewal scope and the liquidation
    lag, and the onset days must agree. Against the configuration: the haircut of the
    normal point must equal the repo haircut; the multiplier's effective lag after its
    notice must equal each agreement's multiplier notice period; and the standby-limit
    levels must be exactly the configured limit and its declared sensitivities. Expected
    values are the lattice's.
    """
    checks = [
        _check(
            "onset_day",
            lattice.onset_day,
            regimes.onset_day,
            lattice.onset_day == regimes.onset_day,
        )
    ]
    for regime in regimes.regimes:
        checks.extend(_regime_checks(lattice, regime))
    try:
        normal = lattice.named_point(normal_point)
    except KeyError:
        checks.append(_check(f"{normal_point}.named_point", "present", "absent", passed=False))
    else:
        checks.append(
            _check(
                f"{normal_point}.repo_haircut_equals_configuration",
                normal.repo_haircut,
                config.repo.haircut,
                _close(normal.repo_haircut, config.repo.haircut),
            )
        )
    checks.extend(_configuration_checks(lattice, config))
    return tuple(checks)


def all_passed(checks: Sequence[ConsistencyCheck]) -> bool:
    """True when every check passed."""
    return all(check.passed for check in checks)


def lattice_json(lattice: FundingLattice) -> str:
    """Canonical JSON text of a funding lattice, as written to preset files."""
    return json.dumps(lattice.model_dump(mode="json"), indent=2) + "\n"


def load_funding_lattice(path: Path) -> FundingLattice:
    """Read and validate a funding-lattice file.

    Raises:
        ConfigError: If the file cannot be read or does not satisfy the schema.
    """
    data = read_json_file(path)
    try:
        return FundingLattice.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"{path} does not satisfy the lattice schema:\n{exc}") from exc
