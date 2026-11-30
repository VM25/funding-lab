"""Study cells: the typed definition of one computed cell, its stable key and hash, the
designs of the study as named groups of cells, and the reservation of path identifiers by
role.

A **cell** fixes everything that determines the outcome of a path except the path itself:

* the fund configuration (a constructible point of the leverage and cash-buffer grid);
* the funding scenario: a funding regime for stochastic runs, or a funding-lattice point;
* the standby facility limit, USD millions (a lattice coordinate and a contract term);
* the decision policy;
* for a stochastic cell, the covariance regime and the innovation law; for a deterministic
  cell, the market shock (a total move in the three rate factors and equity, applied as a
  linear ramp from the onset day, then held; the zero shock is the flat market);
* the contract-term variant (one term away from the reference, or the reference);
* the dealer-default design (none, unconditional defaults, or one arm of the paired
  conditional-on-default design), with its intensity preset, dependence parameter,
  default-contingent move, close-out terms and calibration set;
* an optional declared sensitivity of the market model or of the policies' forecasts.

The **key** of a cell is a canonical text in which every field appears once, in a fixed
order, with every number in its shortest round-trip form; ``Cell.from_key`` parses it back.
The **hash** is the SHA-256 digest of the key; its first sixteen hexadecimal digits name
the cell's files. Two cells are the same cell exactly when their keys are equal.

**Path identifiers by role.** Every random number comes from the keyed streams of
``marginbound.market.streams``. On top of their purposes, a study path has a role:

========================  =====================  =========================================
Role                      Stream purpose         Local identifiers
========================  =====================  =========================================
pilot (reserved)          pilot                  ``[0, 2**36)``
final                     production             ``[0, 2**36)``; every cell uses ``[0, N)``
convergence (reserved)    production             ``[2**36, 2**37)``
reverse-stress draws      production             ``[2**37, 2**38)``: one block per round
========================  =====================  =========================================

Final paths are shared by every final estimate (engine cells and the exposure-only study),
so every comparison between cells is paired on identical market paths and default
thresholds. The pilot and convergence ranges are reserved and unused: the design runs no
pilot, and its convergence check compares the independent seed blocks of a cell's final
paths. A deterministic scenario draws nothing; its path identifier in a summary is
``DETERMINISTIC_PATH_ID``. The intensity calibration, verification and distress-table sets
keep their own purposes.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final, Protocol

import numpy as np
import numpy.typing as npt

from marginbound.config.lattice import FundingLattice
from marginbound.market.streams import (
    PILOT,
    PRODUCTION,
    ROOT_SEED,
    WORDS_PER_COUNTER,
    PathBlock,
    Purpose,
    StreamError,
    purpose_of,
    stream_key,
)

if TYPE_CHECKING:
    from marginbound.calibration.parameters import ParameterFile
    from marginbound.config.schema import FundConfig
    from marginbound.funding.regimes import FundingConditions
    from marginbound.market.paths import MarketModel
    from marginbound.market.state import MarketState
    from marginbound.simulation.policy import Policy

IntArray = npt.NDArray[np.int64]


class CellError(ValueError):
    """Raised for an invalid cell, design, key or path reservation."""


# Dimensions ------------------------------------------------------------------------------

CELL_KEY_VERSION: Final = 1
"""Version of the cell key format; part of every key."""

LEVERAGE_LABELS: Final = ("lev14", "lev24", "lev44", "lev64")
"""Leverage levels 1.4x, 2.4x, 4.4x and 6.4x."""
CASH_LABELS: Final = ("cash5", "cash10", "cash20")
"""Opening free cash 5, 10 and 20, USD millions."""
REFERENCE_CONFIGURATION: Final = "lev14-cash10"
"""The reference fund: leverage 1.4x, free cash 10."""
CONFIGURATION_FAMILY: Final = (
    "lev14-cash10",
    "lev24-cash10",
    "lev44-cash10",
    "lev64-cash10",
    "lev14-cash5",
    "lev14-cash20",
)
"""The six configurations of the study: the leverage axis at the reference cash buffer, then
cash 5 and cash 20 at the reference leverage."""
CONSTRUCTIBLE_CONFIGURATIONS: Final = tuple(
    f"{lev}-{cash}"
    for lev in LEVERAGE_LABELS
    for cash in CASH_LABELS
    if (lev, cash) != ("lev64", "cash20")
)
"""The eleven constructible grid points; 6.4x with cash 20 is not constructible."""
OPTIONAL_CONFIGURATIONS: Final = tuple(
    c for c in CONSTRUCTIBLE_CONFIGURATIONS if c not in CONFIGURATION_FAMILY
)
"""The five constructible grid points outside the family, run optionally."""

FUNDING_REGIMES: Final = ("normal", "tightened", "severe")
"""Funding regimes of the stochastic runs."""
NAMED_LATTICE_POINTS: Final = ("normal", "tightened", "severe", "complete_withdrawal")
"""Named points of the funding lattice."""
COVARIANCE_REGIMES: Final = ("full", "equity_stressed", "rate_stressed")
"""Covariance regimes of every stochastic design."""
OPTIONAL_COVARIANCE_REGIMES: Final = ("calm",)
"""Covariance regime run optionally."""
INNOVATION_LAWS: Final = ("student_t", "gaussian")
"""Innovation laws: the adopted law first, then the declared tail-law sensitivity."""
PRIMARY_LAW: Final = "student_t"
POLICY_NAMES: Final = ("no_sales", "waterfall", "buffer", "borrowed_buffer", "rolling_horizon")
"""Every standard policy, in the order of the engine's policy names."""
OPTIMISED_POLICY: Final = "rolling_horizon"
DECISION_POLICIES: Final = ("waterfall", "buffer", "borrowed_buffer", "rolling_horizon")
"""Policies compared in the decision design."""
RULE_DECISION_POLICIES: Final = ("waterfall", "buffer", "borrowed_buffer")
"""Rule policies of the decision design."""
STOCHASTIC_POLICIES: Final = ("no_sales", *DECISION_POLICIES)
"""Policies of the stochastic designs: the decision policies and the policy that never
sells, whose figures restate the first-order sizing table from the full engine."""

STANDBY_REFERENCE: Final = 5.0
"""Standby facility limit of the reference contract, USD millions."""
STANDBY_TERM_LEVELS: Final = (0.0, 10.0)
"""Standby limits of the contract-term design other than the reference."""
STANDBY_HEADLINE_LEVELS: Final = (STANDBY_REFERENCE, 0.0)
"""Standby limits of every stochastic design cell: the reference and the limit 0 run
beside it."""

RAMP_LENGTHS: Final = (1, 5)
"""Business days over which a deterministic market shock is ramped in."""
ONSET_DAY: Final = 5
"""Onset day of market shocks and funding-lattice coordinates."""
SHOCK_COORDINATES: Final = ("rate_factor_1", "rate_factor_2", "rate_factor_3", "equity")
"""Coordinates of a market shock: the total moves of the three rate factors, in the units
of the calibrated factor loadings, and the total equity log return."""

DEALERS: Final = ("dealer_a", "dealer_b")
BETA_GRID: Final = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
INTENSITY_PRESETS: Final = ("low", "medium", "high")
DEFAULT_MOVES: Final = (0.0, -0.05, -0.10)
CLOSE_OUT_PERIOD_SENSITIVITIES: Final = (5, 1)
"""Close-out periods other than the reference 10 business days."""
RECOVERY_SENSITIVITIES: Final = (0.15, 0.55)
"""Recovery rates other than the reference 0.40."""
CALIBRATION_SETS: Final = 10
"""Intensity calibration sets; set 0 gives the production scales."""


# Path roles ------------------------------------------------------------------------------

ROLE_CAPACITY: Final = 1 << 36
"""Local identifiers reserved for each role."""
DETERMINISTIC_PATH_ID: Final = -1
"""Path identifier recorded for a deterministic scenario, which draws no random number."""
REPLICATE_SEEDS: Final = (ROOT_SEED, ROOT_SEED + 1, ROOT_SEED + 2)
"""Root seeds a stored chunk may name by index. The study runs at the principal root seed
(index 0) only; its independent seed blocks are disjoint ranges of final paths."""
REVERSE_FIRST_LOCAL: Final = 1 << 37
"""First local production identifier of the reverse-stress draws."""
REVERSE_BLOCK_COUNTERS: Final = 1 << 32
"""Philox counters reserved for one reverse-stress draw block."""
REVERSE_DIRECTIONS: Final = "directions"
"""Reverse-stress draw stream of the scrambled search directions, shared by every search."""
REVERSE_VERIFICATION: Final = "verification"
"""Reverse-stress draw stream of the verification cone points of one search."""


class PathRole(StrEnum):
    """Role of a study path."""

    PILOT = "pilot"
    """Reserved pilot paths; the study design runs no pilot."""
    FINAL = "final"
    """Paths of every reported estimate: the identifiers reserved for principal runs."""
    CONVERGENCE = "convergence"
    """Reserved; the study's convergence check uses the seed blocks of the final paths."""


@dataclass(frozen=True, slots=True)
class RoleRange:
    """Identifiers reserved for a role.

    Attributes:
        role: The role.
        purpose: Stream purpose of the paths.
        first_local: Local identifier, within the purpose, of the role's path 0.
        capacity: Paths reserved.
    """

    role: PathRole
    purpose: Purpose
    first_local: int
    capacity: int


ROLE_RANGES: Final[dict[PathRole, RoleRange]] = {
    PathRole.PILOT: RoleRange(PathRole.PILOT, PILOT, 0, ROLE_CAPACITY),
    PathRole.FINAL: RoleRange(PathRole.FINAL, PRODUCTION, 0, ROLE_CAPACITY),
    PathRole.CONVERGENCE: RoleRange(PathRole.CONVERGENCE, PRODUCTION, ROLE_CAPACITY, ROLE_CAPACITY),
}


def _count(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise CellError(f"{name} must be an integer, got {value!r}")
    if int(value) < minimum:
        raise CellError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


def role_block(role: PathRole | str, start: int, count: int) -> PathBlock:
    """Paths ``start .. start + count - 1`` of a role, as a block of stream paths.

    Raises:
        CellError: If the role is unknown or the paths leave the role's range.
    """
    reserved = ROLE_RANGES[_role(role)]
    first = _count(start, "start", 0)
    n = _count(count, "count", 1)
    if first + n > reserved.capacity:
        raise CellError(f"paths {first}..{first + n - 1} leave the {reserved.role} range")
    return PathBlock(reserved.purpose, reserved.first_local + first, n)


def role_path_ids(role: PathRole | str, start: int, count: int) -> IntArray:
    """Global identifiers of paths ``start .. start + count - 1`` of a role."""
    return role_block(role, start, count).path_ids


def role_of(path_id: int) -> tuple[PathRole, int]:
    """Role of a global path identifier and its index within the role.

    Raises:
        CellError: If the identifier belongs to no role.
    """
    try:
        purpose, local = purpose_of(int(path_id))
    except StreamError as exc:
        raise CellError(str(exc)) from exc
    for reserved in ROLE_RANGES.values():
        if purpose == reserved.purpose and 0 <= local - reserved.first_local < reserved.capacity:
            return reserved.role, local - reserved.first_local
    raise CellError(f"path identifier {path_id} belongs to no study role")


def _role(role: PathRole | str) -> PathRole:
    try:
        return PathRole(role)
    except ValueError:
        raise CellError(f"unknown path role {role!r}") from None


def reverse_generator(
    stream: str, label: str, index: int, *, root_seed: int = ROOT_SEED
) -> np.random.Generator:
    """Generator of reverse-stress draws on its reserved block of the keyed streams.

    The stream source is ``reverse.<stream>.<label>``; the generator starts at counter
    block ``REVERSE_FIRST_LOCAL + index`` of the production purpose, and each block holds
    ``REVERSE_BLOCK_COUNTERS`` counters. Use ``REVERSE_DIRECTIONS`` with label ``"all"``
    and index 0 for the shared search directions, and ``REVERSE_VERIFICATION`` with the
    search's ``ReverseTarget.short_hash`` and the verification round for its cone points.

    Raises:
        CellError: If the stream or label is empty or the index is out of range.
    """
    if stream not in (REVERSE_DIRECTIONS, REVERSE_VERIFICATION):
        raise CellError(f"unknown reverse-stress stream {stream!r}")
    if not re.fullmatch(r"[a-z0-9_]+", label or ""):
        raise CellError(f"a reverse-stress label is lower-case text, got {label!r}")
    block = _count(index, "index", 0)
    if block >= ROLE_CAPACITY:
        raise CellError(f"reverse-stress block {block} is out of range")
    bit_generator = np.random.Philox(
        key=stream_key(root_seed, f"reverse.{stream}.{label}", PRODUCTION)
    )
    bit_generator.advance((REVERSE_FIRST_LOCAL + block) * REVERSE_BLOCK_COUNTERS)
    return np.random.Generator(bit_generator)


def words_per_reverse_block() -> int:
    """Random 64-bit words available in one reverse-stress draw block."""
    return REVERSE_BLOCK_COUNTERS * WORDS_PER_COUNTER


# Canonical text --------------------------------------------------------------------------


def _number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating | np.integer):
        raise CellError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise CellError(f"{name} must be finite, got {value!r}")
    return 0.0 if number == 0.0 else number


def _text(value: float) -> str:
    """Shortest round-trip text of a finite float, with negative zero as zero."""
    return repr(0.0 if value == 0.0 else float(value))


def _parse_float(text: str, name: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise CellError(f"{name}: not a number: {text!r}") from None
    if _text(value) != text:
        raise CellError(f"{name}: {text!r} is not in canonical form")
    return value


def _choice(value: str, allowed: Sequence[str], name: str) -> str:
    if value not in allowed:
        raise CellError(f"{name} must be one of {tuple(allowed)}, got {value!r}")
    return value


# Funding ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FundingRegimeRef:
    """A funding regime of the regime file, used for stochastic runs.

    Attributes:
        name: ``normal``, ``tightened`` or ``severe``.
    """

    name: str

    def __post_init__(self) -> None:
        _choice(self.name, FUNDING_REGIMES, "funding regime")

    @property
    def key(self) -> str:
        """Canonical text."""
        return f"regime:{self.name}"


@dataclass(frozen=True, slots=True)
class LatticePoint:
    """A point of the funding lattice without its standby coordinate (a cell field).

    Attributes:
        overnight_rollover: Fraction of the overnight tranche rolled on the onset day.
        repo_haircut: Repo haircut from the day after onset, decimal.
        uncommitted_availability: Availability fraction from the onset day.
        term_renewal: Whether tranches noticed on or after onset are renewed.
        ia_multiplier: Independent-amount multiplier notified on onset.
    """

    overnight_rollover: float
    repo_haircut: float
    uncommitted_availability: float
    term_renewal: bool
    ia_multiplier: float

    def __post_init__(self) -> None:
        for name in ("overnight_rollover", "repo_haircut", "uncommitted_availability"):
            value = _number(getattr(self, name), name)
            if not 0.0 <= value <= 1.0:
                raise CellError(f"{name} must lie in [0, 1], got {value}")
            object.__setattr__(self, name, value)
        if not isinstance(self.term_renewal, bool):
            raise CellError("term_renewal must be a bool")
        multiplier = _number(self.ia_multiplier, "ia_multiplier")
        if multiplier < 1.0:
            raise CellError(f"ia_multiplier must be at least 1, got {multiplier}")
        object.__setattr__(self, "ia_multiplier", multiplier)

    @classmethod
    def named(cls, lattice: FundingLattice, name: str) -> LatticePoint:
        """The named point ``name`` of a lattice.

        Raises:
            CellError: If the lattice has no point of that name.
        """
        try:
            point = lattice.named_point(name)
        except KeyError:
            raise CellError(f"the lattice has no named point {name!r}") from None
        return cls(
            point.overnight_rollover,
            point.repo_haircut,
            point.uncommitted_availability,
            point.term_renewal,
            point.ia_multiplier,
        )

    @property
    def key(self) -> str:
        """Canonical text."""
        return (
            f"lattice:rho={_text(self.overnight_rollover)}:h={_text(self.repo_haircut)}"
            f":k={_text(self.uncommitted_availability)}:renew={int(self.term_renewal)}"
            f":m={_text(self.ia_multiplier)}"
        )


type Funding = FundingRegimeRef | LatticePoint


def lattice_points(lattice: FundingLattice) -> tuple[LatticePoint, ...]:
    """Every lattice point without its standby coordinate, overnight rollover varying
    slowest, in the lattice's level order (96 points for the declared lattice)."""
    levels = lattice.levels
    return tuple(
        LatticePoint(rho, haircut, kappa, renew, multiplier)
        for rho, haircut, kappa, renew, multiplier in itertools.product(
            levels.overnight_rollover,
            levels.repo_haircut,
            levels.uncommitted_availability,
            levels.term_renewal,
            levels.ia_multiplier,
        )
    )


def named_lattice_points(lattice: FundingLattice) -> tuple[LatticePoint, ...]:
    """The named points ``NAMED_LATTICE_POINTS`` of a lattice, in that order."""
    return tuple(LatticePoint.named(lattice, name) for name in NAMED_LATTICE_POINTS)


def _parse_funding(text: str) -> Funding:
    if text.startswith("regime:"):
        return FundingRegimeRef(text.removeprefix("regime:"))
    match = re.fullmatch(r"lattice:rho=([^:]+):h=([^:]+):k=([^:]+):renew=([01]):m=([^:]+)", text)
    if match is None:
        raise CellError(f"unreadable funding {text!r}")
    return LatticePoint(
        _parse_float(match[1], "rollover"),
        _parse_float(match[2], "haircut"),
        _parse_float(match[3], "availability"),
        match[4] == "1",
        _parse_float(match[5], "multiplier"),
    )


# Market shock ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MarketShock:
    """A deterministic market path: a total move applied as a linear ramp over
    ``ramp_days`` business days from the onset day, then held.

    Attributes:
        moves: Total move in the coordinates of ``SHOCK_COORDINATES``: three rate-factor
            moves in the units of the calibrated loadings, then the equity log return.
        ramp_days: 1 or 5.
        onset_day: First day of the ramp.
    """

    moves: tuple[float, float, float, float]
    ramp_days: int
    onset_day: int = ONSET_DAY

    def __post_init__(self) -> None:
        if len(self.moves) != len(SHOCK_COORDINATES):
            raise CellError(f"a shock has {len(SHOCK_COORDINATES)} coordinates")
        moves = tuple(_number(v, "shock move") for v in self.moves)
        object.__setattr__(self, "moves", moves)
        if self.ramp_days not in RAMP_LENGTHS or isinstance(self.ramp_days, bool):
            raise CellError(f"ramp must be one of {RAMP_LENGTHS}, got {self.ramp_days!r}")
        _count(self.onset_day, "onset day", 1)
        if self.is_flat and self.ramp_days != RAMP_LENGTHS[0]:
            raise CellError("the flat market is written with a one-day ramp")

    @classmethod
    def flat(cls) -> MarketShock:
        """The flat market: no move."""
        return cls((0.0, 0.0, 0.0, 0.0), RAMP_LENGTHS[0])

    @property
    def is_flat(self) -> bool:
        """True for the zero shock."""
        return all(v == 0.0 for v in self.moves)

    @property
    def key(self) -> str:
        """Canonical text."""
        moves = ",".join(_text(v) for v in self.moves)
        return f"{moves}/r{self.ramp_days}/o{self.onset_day}"


def _parse_shock(text: str) -> MarketShock | None:
    if text == "none":
        return None
    match = re.fullmatch(r"([^/]+)/r(\d+)/o(\d+)", text)
    if match is None:
        raise CellError(f"unreadable shock {text!r}")
    parts = match[1].split(",")
    if len(parts) != len(SHOCK_COORDINATES):
        raise CellError(f"unreadable shock {text!r}")
    a, b, c, d = (_parse_float(p, "shock move") for p in parts)
    return MarketShock((a, b, c, d), int(match[2]), int(match[3]))


# Contract terms --------------------------------------------------------------------------


class ContractTerm(StrEnum):
    """Contract terms varied one at a time from the reference. The standby limit, also a
    term of the design, is the cell's ``standby_limit``."""

    RENEWAL_NOTICE = "renewal_notice_days"
    RECEIVED_MARGIN_USE = "received_margin_use"
    SAME_CUTOFF_NETTING = "same_cutoff_netting"
    INDEPENDENT_AMOUNT_CUSTODY = "independent_amount_custody"
    GRACE_PERIOD = "grace_period_days"
    PLEDGED_UNWIND = "pledged_unwind"
    REPO_TENOR = "repo_tenor"
    NAV_DECLINE_TERMINATION = "nav_decline_termination"


TERM_LEVELS: Final[dict[ContractTerm, tuple[str, ...]]] = {
    ContractTerm.RENEWAL_NOTICE: ("2", "0", "1"),
    ContractTerm.RECEIVED_MARGIN_USE: ("usable", "restricted"),
    ContractTerm.SAME_CUTOFF_NETTING: ("off", "on"),
    ContractTerm.INDEPENDENT_AMOUNT_CUSTODY: ("segregated", "held_by_dealer"),
    ContractTerm.GRACE_PERIOD: ("0", "1"),
    ContractTerm.PLEDGED_UNWIND: ("allowed", "not_allowed"),
    ContractTerm.REPO_TENOR: ("ladder", "all_overnight", "all_term"),
    ContractTerm.NAV_DECLINE_TERMINATION: ("off", "on"),
}
"""Levels of each term, the reference level first."""


@dataclass(frozen=True, slots=True)
class TermVariant:
    """The reference contract terms (``term`` None), or one term at a level other than the
    reference.

    Attributes:
        term: The term changed; None for the reference terms.
        level: Its level; ``"reference"`` for the reference terms.
    """

    term: ContractTerm | None = None
    level: str = "reference"

    def __post_init__(self) -> None:
        if self.term is None:
            if self.level != "reference":
                raise CellError("the reference terms have level 'reference'")
            return
        try:
            term = ContractTerm(self.term)
        except ValueError:
            raise CellError(f"unknown contract term {self.term!r}") from None
        object.__setattr__(self, "term", term)
        levels = TERM_LEVELS[term]
        _choice(self.level, levels[1:], f"level of {term}")

    @property
    def is_reference(self) -> bool:
        """True for the reference terms."""
        return self.term is None

    @property
    def key(self) -> str:
        """Canonical text."""
        return "reference" if self.term is None else f"{self.term}:{self.level}"


REFERENCE_TERMS: Final = TermVariant()


def term_variants() -> tuple[TermVariant, ...]:
    """Every non-reference level of every term, in declaration order."""
    return tuple(
        TermVariant(term, level) for term, levels in TERM_LEVELS.items() for level in levels[1:]
    )


def _parse_terms(text: str) -> TermVariant:
    if text == "reference":
        return REFERENCE_TERMS
    term, _, level = text.partition(":")
    try:
        return TermVariant(ContractTerm(term), level)
    except ValueError:
        raise CellError(f"unreadable terms {text!r}") from None


# Sensitivities ---------------------------------------------------------------------------


class SensitivityName(StrEnum):
    """Declared sensitivities of the market model and of the policies' forecasts. Those of
    the close-out (period, recovery, default-contingent move) are fields of the default
    design."""

    SWAP_SPREAD = "swap_spread_long_end"
    EQUITY_PREMIUM = "equity_premium"
    OVERNIGHT_RATE = "overnight_rate"
    FORECAST_QUANTILE = "forecast_quantile"
    FORECAST_COVARIANCE = "forecast_covariance"
    FUNDING_FORECAST = "funding_forecast"


SENSITIVITY_LEVELS: Final[dict[SensitivityName, tuple[str, ...]]] = {
    SensitivityName.SWAP_SPREAD: ("-0.0025", "0.0", "-0.005"),
    SensitivityName.EQUITY_PREMIUM: ("0.0", "0.05"),
    SensitivityName.OVERNIGHT_RATE: ("median_fixing", "t0_fixing"),
    SensitivityName.FORECAST_QUANTILE: ("0.95", "0.5", "0.99"),
    SensitivityName.FORECAST_COVARIANCE: ("full", "scenario"),
    SensitivityName.FUNDING_FORECAST: ("as_notified", "no_rollover"),
}
"""Levels of each sensitivity, the reference level first. Swap spread: the SOFR spread at
maturities of a year and more, decimal. Equity premium: continuously compounded, decimal a
year. Overnight rate: the median of the ten fixings, or the ``t0`` fixing. Forecast
quantile of the rolling-horizon margin forecast. Forecast covariance of every policy: the
full sample, or the scenario's own. Funding forecast of every policy: terms as notified, or
no uncommitted rollover beyond today."""


@dataclass(frozen=True, slots=True)
class Sensitivity:
    """The reference model (``name`` None), or one declared sensitivity at a non-reference
    level.

    Attributes:
        name: The sensitivity; None for the reference.
        level: Its level; ``"reference"`` for the reference.
    """

    name: SensitivityName | None = None
    level: str = "reference"

    def __post_init__(self) -> None:
        if self.name is None:
            if self.level != "reference":
                raise CellError("the reference sensitivity has level 'reference'")
            return
        try:
            name = SensitivityName(self.name)
        except ValueError:
            raise CellError(f"unknown sensitivity {self.name!r}") from None
        object.__setattr__(self, "name", name)
        _choice(self.level, SENSITIVITY_LEVELS[name][1:], f"level of {name}")

    @property
    def is_reference(self) -> bool:
        """True for the reference model."""
        return self.name is None

    @property
    def key(self) -> str:
        """Canonical text."""
        return "reference" if self.name is None else f"{self.name}:{self.level}"


REFERENCE_SENSITIVITY: Final = Sensitivity()


def sensitivities() -> tuple[Sensitivity, ...]:
    """Every non-reference level of every declared sensitivity."""
    return tuple(
        Sensitivity(name, level)
        for name, levels in SENSITIVITY_LEVELS.items()
        for level in levels[1:]
    )


def _parse_sensitivity(text: str) -> Sensitivity:
    if text == "reference":
        return REFERENCE_SENSITIVITY
    name, _, level = text.partition(":")
    try:
        return Sensitivity(SensitivityName(name), level)
    except ValueError:
        raise CellError(f"unreadable sensitivity {text!r}") from None


# Default design --------------------------------------------------------------------------


class DefaultMode(StrEnum):
    """How dealer defaults enter a cell."""

    NONE = "none"
    """No dealer-default component: both dealers perform."""
    UNCONDITIONAL = "unconditional"
    """Every dealer defaults on the first day its cumulative intensity reaches its
    threshold."""
    FORCED = "forced"
    """Paired design, default arm: ``dealer`` defaults on its forced day given a default
    within the horizon; paths carry the weights ``F_n``."""
    SUPPRESSED = "suppressed"
    """Paired design, no-default arm: the same paths and weights with ``dealer``'s intensity
    set to zero."""


@dataclass(frozen=True, slots=True)
class DefaultDesign:
    """Dealer-default design of a cell.

    Attributes:
        mode: How defaults enter.
        dealer: Dealer of the paired design; None otherwise.
        preset: Intensity preset of every dealer with an intensity (``low``, ``medium``,
            ``high``); None without defaults.
        beta: Dependence parameter of every dealer, on the declared grid; None without
            defaults.
        move: Default-contingent equity move ``J``.
        margin_period: Close-out period replacing the agreements' 10 business days; None
            for the reference.
        recovery_rate: Recovery rate replacing the agreements' 0.40; None for the
            reference.
        keep_other_defaults: In the paired design, whether the other dealers keep their
            unconditional defaults in both arms.
        calibration_set: Intensity calibration set of the frozen scales; 0 for production,
            1 to 9 for the calibration-uncertainty spread.
    """

    mode: DefaultMode = DefaultMode.NONE
    dealer: str | None = None
    preset: str | None = None
    beta: float | None = None
    move: float = 0.0
    margin_period: int | None = None
    recovery_rate: float | None = None
    keep_other_defaults: bool = True
    calibration_set: int = 0

    def __post_init__(self) -> None:
        try:
            mode = DefaultMode(self.mode)
        except ValueError:
            raise CellError(f"unknown default mode {self.mode!r}") from None
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "move", _number(self.move, "move"))
        if mode is DefaultMode.NONE:
            if (
                self.dealer is not None
                or self.preset is not None
                or self.beta is not None
                or self.move != 0.0
                or self.margin_period is not None
                or self.recovery_rate is not None
                or not self.keep_other_defaults
                or self.calibration_set != 0
            ):
                raise CellError("a cell without defaults sets no default field")
            return
        _choice(self.preset or "", INTENSITY_PRESETS, "intensity preset")
        beta = _number(self.beta if self.beta is not None else math.nan, "beta")
        if beta not in BETA_GRID:
            raise CellError(f"beta must be on the grid {BETA_GRID}, got {beta}")
        object.__setattr__(self, "beta", beta)
        if self.move not in DEFAULT_MOVES:
            raise CellError(f"the move must be one of {DEFAULT_MOVES}, got {self.move}")
        if self.margin_period is not None and (
            isinstance(self.margin_period, bool)
            or self.margin_period not in CLOSE_OUT_PERIOD_SENSITIVITIES
        ):
            raise CellError(
                f"a close-out period sensitivity is one of {CLOSE_OUT_PERIOD_SENSITIVITIES}"
            )
        if self.recovery_rate is not None:
            rate = _number(self.recovery_rate, "recovery rate")
            if rate not in RECOVERY_SENSITIVITIES:
                raise CellError(f"a recovery sensitivity is one of {RECOVERY_SENSITIVITIES}")
            object.__setattr__(self, "recovery_rate", rate)
        if not isinstance(self.keep_other_defaults, bool):
            raise CellError("keep_other_defaults must be a bool")
        set_index = _count(self.calibration_set, "calibration set", 0)
        if set_index >= CALIBRATION_SETS:
            raise CellError(f"calibration set must be below {CALIBRATION_SETS}")
        if mode is DefaultMode.UNCONDITIONAL:
            if self.dealer is not None or not self.keep_other_defaults:
                raise CellError("unconditional defaults name no dealer")
        else:
            _choice(self.dealer or "", DEALERS, "dealer of the paired design")

    @property
    def key(self) -> str:
        """Canonical text."""
        if self.mode is DefaultMode.NONE:
            return "none"
        beta = self.beta if self.beta is not None else math.nan
        period = "ref" if self.margin_period is None else str(self.margin_period)
        recovery = "ref" if self.recovery_rate is None else _text(self.recovery_rate)
        others = "keep" if self.keep_other_defaults else "drop"
        return (
            f"{self.mode}/{self.dealer or 'all'}/{self.preset}/beta={_text(beta)}"
            f"/move={_text(self.move)}/period={period}/recovery={recovery}/others={others}"
            f"/set={self.calibration_set}"
        )

    def paired(self) -> DefaultDesign:
        """The other arm of a paired design.

        Raises:
            CellError: If the design is not paired.
        """
        if self.mode is DefaultMode.FORCED:
            return replace(self, mode=DefaultMode.SUPPRESSED)
        if self.mode is DefaultMode.SUPPRESSED:
            return replace(self, mode=DefaultMode.FORCED)
        raise CellError("only a paired default design has another arm")


NO_DEFAULT: Final = DefaultDesign()


def _parse_default(text: str) -> DefaultDesign:
    if text == "none":
        return NO_DEFAULT
    match = re.fullmatch(
        r"([a-z]+)/([a-z_]+)/([a-z]+)/beta=([^/]+)/move=([^/]+)/period=([^/]+)"
        r"/recovery=([^/]+)/others=(keep|drop)/set=(\d+)",
        text,
    )
    if match is None:
        raise CellError(f"unreadable default design {text!r}")
    try:
        mode = DefaultMode(match[1])
    except ValueError:
        raise CellError(f"unreadable default design {text!r}") from None
    return DefaultDesign(
        mode=mode,
        dealer=None if match[2] == "all" else match[2],
        preset=match[3],
        beta=_parse_float(match[4], "beta"),
        move=_parse_float(match[5], "move"),
        margin_period=None if match[6] == "ref" else int(match[6]),
        recovery_rate=None if match[7] == "ref" else _parse_float(match[7], "recovery"),
        keep_other_defaults=match[8] == "keep",
        calibration_set=int(match[9]),
    )


# Cell ------------------------------------------------------------------------------------


def _configuration(name: str) -> str:
    return _choice(name, CONSTRUCTIBLE_CONFIGURATIONS, "configuration")


@dataclass(frozen=True, slots=True)
class Cell:
    """One computed cell of the study.

    Attributes:
        configuration: Grid identifier, for example ``lev14-cash10`` (the reference).
        funding: Funding regime (stochastic or deterministic cells) or lattice point
            (deterministic cells only).
        standby_limit: Standby facility limit, USD millions.
        policy: Standard policy name.
        covariance: Covariance regime of a stochastic cell; None for a deterministic one.
        law: Innovation law of a stochastic cell; None for a deterministic one.
        shock: Market shock of a deterministic cell; None for a stochastic one.
        terms: Contract-term variant.
        default: Dealer-default design; stochastic cells only.
        sensitivity: Declared sensitivity of the market model or the forecasts.

    Raises:
        CellError: If a field is invalid or the fields are inconsistent.
    """

    configuration: str
    funding: Funding
    standby_limit: float
    policy: str
    covariance: str | None = None
    law: str | None = None
    shock: MarketShock | None = None
    terms: TermVariant = REFERENCE_TERMS
    default: DefaultDesign = NO_DEFAULT
    sensitivity: Sensitivity = REFERENCE_SENSITIVITY
    _key: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _configuration(self.configuration)
        if not isinstance(self.funding, FundingRegimeRef | LatticePoint):
            raise CellError(f"funding must be a regime or a lattice point, got {self.funding!r}")
        limit = _number(self.standby_limit, "standby limit")
        if limit < 0.0:
            raise CellError("the standby limit is non-negative")
        object.__setattr__(self, "standby_limit", limit)
        _choice(self.policy, POLICY_NAMES, "policy")
        for name, kind in (
            ("terms", TermVariant),
            ("default", DefaultDesign),
            ("sensitivity", Sensitivity),
        ):
            if not isinstance(getattr(self, name), kind):
                raise CellError(f"{name} must be a {kind.__name__}")
        if self.shock is None:
            _choice(
                self.covariance or "",
                COVARIANCE_REGIMES + OPTIONAL_COVARIANCE_REGIMES,
                "covariance regime",
            )
            _choice(self.law or "", INNOVATION_LAWS, "innovation law")
            if not isinstance(self.funding, FundingRegimeRef):
                raise CellError("a stochastic cell runs under a funding regime")
        else:
            if not isinstance(self.shock, MarketShock):
                raise CellError("shock must be a MarketShock")
            if self.covariance is not None or self.law is not None:
                raise CellError("a deterministic cell has no covariance regime or law")
            if self.default.mode is not DefaultMode.NONE:
                raise CellError("a deterministic cell models no dealer default")
            if self.sensitivity.name is SensitivityName.FORECAST_COVARIANCE:
                raise CellError("a deterministic cell has no scenario covariance to forecast")
        if (
            self.default.mode is not DefaultMode.NONE
            and self.sensitivity.name is SensitivityName.EQUITY_PREMIUM
        ):
            raise CellError(
                "a cell with dealer defaults runs without an equity premium: the counterparty "
                "model and its stored distress tables carry none"
            )
        if self.sensitivity.name is SensitivityName.FORECAST_QUANTILE and (
            self.policy != OPTIMISED_POLICY
        ):
            raise CellError("the forecast quantile is a sensitivity of the rolling-horizon policy")
        object.__setattr__(self, "_key", self._build_key())

    def _build_key(self) -> str:
        shock = "none" if self.shock is None else self.shock.key
        return (
            f"cell/{CELL_KEY_VERSION}|cfg={self.configuration}|fund={self.funding.key}"
            f"|standby={_text(self.standby_limit)}|policy={self.policy}"
            f"|cov={self.covariance or 'none'}|law={self.law or 'none'}|shock={shock}"
            f"|terms={self.terms.key}|default={self.default.key}|sens={self.sensitivity.key}"
        )

    @property
    def key(self) -> str:
        """Canonical text of the cell."""
        return self._key

    @property
    def hash(self) -> str:
        """SHA-256 digest of the key, 64 hexadecimal digits."""
        return hashlib.sha256(self._key.encode("utf-8")).hexdigest()

    @property
    def short_hash(self) -> str:
        """First sixteen digits of the hash; names the cell's files."""
        return self.hash[:16]

    @property
    def stochastic(self) -> bool:
        """True for a cell of simulated paths; False for a deterministic scenario."""
        return self.shock is None

    @classmethod
    def from_key(cls, key: str) -> Cell:
        """The cell of a key.

        Raises:
            CellError: If the key is not the canonical key of a cell.
        """
        parts = key.split("|")
        expected = (
            "cfg",
            "fund",
            "standby",
            "policy",
            "cov",
            "law",
            "shock",
            "terms",
            "default",
            "sens",
        )
        if len(parts) != len(expected) + 1 or parts[0] != f"cell/{CELL_KEY_VERSION}":
            raise CellError(f"unreadable cell key {key!r}")
        values: dict[str, str] = {}
        for name, part in zip(expected, parts[1:], strict=True):
            label, sep, value = part.partition("=")
            if label != name or not sep:
                raise CellError(f"unreadable cell key {key!r}")
            values[name] = value
        cell = cls(
            configuration=values["cfg"],
            funding=_parse_funding(values["fund"]),
            standby_limit=_parse_float(values["standby"], "standby limit"),
            policy=values["policy"],
            covariance=None if values["cov"] == "none" else values["cov"],
            law=None if values["law"] == "none" else values["law"],
            shock=_parse_shock(values["shock"]),
            terms=_parse_terms(values["terms"]),
            default=_parse_default(values["default"]),
            sensitivity=_parse_sensitivity(values["sens"]),
        )
        if cell.key != key:
            raise CellError(f"{key!r} is not in canonical form")
        return cell

    def but(self, **changes: Any) -> Cell:
        """The same cell with fields replaced and validated again."""
        return replace(self, **changes)


CELL_FIELDS: Final = tuple(f.name for f in fields(Cell) if f.init)
"""Fields of a cell, in key order."""


def differing_fields(first: Cell, second: Cell) -> frozenset[str]:
    """Fields in which two cells differ."""
    return frozenset(name for name in CELL_FIELDS if getattr(first, name) != getattr(second, name))


def unique_cells(cells: Iterable[Cell]) -> tuple[Cell, ...]:
    """Cells without repetition, in first-seen order."""
    seen: dict[str, Cell] = {}
    for cell in cells:
        seen.setdefault(cell.key, cell)
    return tuple(seen.values())


class CellResolver(Protocol):
    """What a cell means for the engine: the inputs of a path run of the cell.

    Every method is a pure function of its arguments; the same cell always gives equal
    inputs, whichever process asks.
    """

    def configuration(self, cell: Cell) -> FundConfig:
        """The fund configuration of the cell's grid point with its contract-term
        variant applied (the standby limit, renewal notice and funding scenario are not
        part of it)."""
        ...

    def parameters(self, cell: Cell) -> ParameterFile:
        """The parameter file with the cell's market-model sensitivity applied (swap
        spread, overnight rate); the calibrated file otherwise."""
        ...

    def conditions(self, cell: Cell, configuration: FundConfig) -> FundingConditions:
        """Funding conditions of the cell's funding regime or lattice point, its standby
        limit and its renewal notice."""
        ...

    def market_model(
        self, cell: Cell, configuration: FundConfig, parameters: ParameterFile
    ) -> MarketModel:
        """Market model of a stochastic cell: its covariance regime and law on the
        configuration's grid, with the equity premium of its sensitivity."""
        ...

    def scenario_path(
        self, cell: Cell, configuration: FundConfig, parameters: ParameterFile
    ) -> tuple[MarketState, ...]:
        """Market states of a deterministic cell, day 0 to the last grid day: its shock
        ramped from the onset day, then held."""
        ...

    def policy(self, cell: Cell, configuration: FundConfig, parameters: ParameterFile) -> Policy:
        """A fresh policy of the cell's name with the forecasting choices of its
        sensitivity; one instance per path."""
        ...


# Reverse-stress targets ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReverseTarget:
    """One reverse-stress search: the least-severe market shock that produces a liquidity
    failure for a configuration, policy, lattice point and ramp length.

    Attributes:
        configuration: Grid identifier.
        funding: Lattice point.
        standby_limit: Standby facility limit, USD millions.
        policy: Standard policy name.
        ramp_days: 1 or 5.
        terms: Contract-term variant.
        sensitivity: Declared sensitivity, if any.
    """

    configuration: str
    funding: LatticePoint
    standby_limit: float
    policy: str
    ramp_days: int
    terms: TermVariant = REFERENCE_TERMS
    sensitivity: Sensitivity = REFERENCE_SENSITIVITY

    def __post_init__(self) -> None:
        if not isinstance(self.funding, LatticePoint):
            raise CellError("a reverse-stress search runs at a lattice point")
        if self.ramp_days not in RAMP_LENGTHS or isinstance(self.ramp_days, bool):
            raise CellError(f"ramp must be one of {RAMP_LENGTHS}")
        self.cell(MarketShock.flat())

    def cell(self, moves: Sequence[float] | MarketShock) -> Cell:
        """The deterministic cell of a shock of this search: the moves applied with the
        search's ramp, or a given shock (the flat market among them)."""
        shock = (
            moves
            if isinstance(moves, MarketShock)
            else _shock(tuple(_number(v, "shock move") for v in moves), self.ramp_days)
        )
        return Cell(
            configuration=self.configuration,
            funding=self.funding,
            standby_limit=self.standby_limit,
            policy=self.policy,
            shock=shock,
            terms=self.terms,
            sensitivity=self.sensitivity,
        )

    @property
    def key(self) -> str:
        """Canonical text."""
        return (
            f"reverse/{CELL_KEY_VERSION}|cfg={self.configuration}|fund={self.funding.key}"
            f"|standby={_text(float(self.standby_limit))}|policy={self.policy}"
            f"|ramp={self.ramp_days}|terms={self.terms.key}|sens={self.sensitivity.key}"
        )

    @property
    def hash(self) -> str:
        """SHA-256 digest of the key."""
        return hashlib.sha256(self.key.encode("utf-8")).hexdigest()

    @property
    def short_hash(self) -> str:
        """First sixteen digits of the hash."""
        return self.hash[:16]


def _shock(moves: tuple[float, ...], ramp: int) -> MarketShock:
    if len(moves) != len(SHOCK_COORDINATES):
        raise CellError(f"a shock has {len(SHOCK_COORDINATES)} coordinates")
    a, b, c, d = moves
    if a == b == c == d == 0.0:
        return MarketShock.flat()
    return MarketShock((a, b, c, d), ramp)


# Contrasts and designs ---------------------------------------------------------------------


class Factor(StrEnum):
    """What a paired contrast changes."""

    POLICY = "policy"
    STANDBY_LIMIT = "standby_limit"
    CONTRACT_TERM = "contract_term"
    DEFAULT = "default"
    LAW = "law"
    SENSITIVITY = "sensitivity"
    CALIBRATION_SET = "calibration_set"


_FACTOR_FIELDS: Final[dict[Factor, frozenset[str]]] = {
    Factor.POLICY: frozenset({"policy"}),
    Factor.STANDBY_LIMIT: frozenset({"standby_limit"}),
    Factor.CONTRACT_TERM: frozenset({"terms", "standby_limit"}),
    Factor.DEFAULT: frozenset({"default"}),
    Factor.LAW: frozenset({"law"}),
    Factor.SENSITIVITY: frozenset({"sensitivity", "default"}),
    Factor.CALIBRATION_SET: frozenset({"default"}),
}


@dataclass(frozen=True, slots=True)
class Contrast:
    """A paired comparison of two cells that differ in one factor only; both are run on
    identical market paths and default thresholds, and differences are taken path by path.

    Attributes:
        factor: What changes.
        base: The reference arm.
        other: The changed arm.
    """

    factor: Factor
    base: Cell
    other: Cell

    def __post_init__(self) -> None:
        factor = Factor(self.factor)
        object.__setattr__(self, "factor", factor)
        changed = differing_fields(self.base, self.other)
        if not changed or not changed <= _FACTOR_FIELDS[factor]:
            raise CellError(f"a {factor} contrast differs in {sorted(changed)}")
        if not (self.base.stochastic and self.other.stochastic) and factor not in (
            Factor.POLICY,
            Factor.STANDBY_LIMIT,
            Factor.CONTRACT_TERM,
            Factor.SENSITIVITY,
        ):
            raise CellError(f"a {factor} contrast compares stochastic cells")

    @property
    def key(self) -> str:
        """Canonical text."""
        return (
            f"contrast/{CELL_KEY_VERSION}|factor={self.factor}"
            f"|base={self.base.hash}|other={self.other.hash}"
        )


@dataclass(frozen=True, slots=True)
class DesignGroup:
    """A design of the study as a named group of work.

    Attributes:
        id: Short identifier, lower-case.
        title: Plain English title of the group of work.
        cells: Cells, without repetition.
        targets: Reverse-stress searches.
        contrasts: Paired comparisons among the group's cells.
    """

    id: str
    title: str
    cells: tuple[Cell, ...] = ()
    targets: tuple[ReverseTarget, ...] = ()
    contrasts: tuple[Contrast, ...] = ()

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.id):
            raise CellError(f"a group identifier is lower-case text, got {self.id!r}")
        if not self.title.strip():
            raise CellError("a group has a title")
        cells = unique_cells(self.cells)
        object.__setattr__(self, "cells", cells)
        targets = tuple({t.key: t for t in self.targets}.values())
        object.__setattr__(self, "targets", targets)
        keys = {c.key for c in cells}
        for contrast in self.contrasts:
            if contrast.base.key not in keys or contrast.other.key not in keys:
                raise CellError(f"{self.id}: a contrast names a cell outside the group")

    @property
    def stochastic_cells(self) -> tuple[Cell, ...]:
        """Cells of simulated paths."""
        return tuple(c for c in self.cells if c.stochastic)

    @property
    def deterministic_cells(self) -> tuple[Cell, ...]:
        """Deterministic scenario cells."""
        return tuple(c for c in self.cells if not c.stochastic)


def policy_contrasts(
    cells: Sequence[Cell], policies: Sequence[str] = DECISION_POLICIES
) -> tuple[Contrast, ...]:
    """Every pair of the given policies within each set of cells that differ only in
    policy; the earlier policy of ``policies`` is the base."""
    by_rest: dict[str, dict[str, Cell]] = {}
    for cell in cells:
        if cell.policy in policies:
            by_rest.setdefault(cell.but(policy=policies[0]).key, {})[cell.policy] = cell
    out: list[Contrast] = []
    for group in by_rest.values():
        present = [p for p in policies if p in group]
        for i, first in enumerate(present):
            for second in present[i + 1 :]:
                out.append(Contrast(Factor.POLICY, group[first], group[second]))
    return tuple(out)


def standby_contrasts(cells: Sequence[Cell]) -> tuple[Contrast, ...]:
    """The reference standby limit against every other limit present, cell by cell."""
    keys = {c.key: c for c in cells}
    out: list[Contrast] = []
    for cell in cells:
        if cell.standby_limit == STANDBY_REFERENCE:
            continue
        base = keys.get(cell.but(standby_limit=STANDBY_REFERENCE).key)
        if base is not None:
            out.append(Contrast(Factor.STANDBY_LIMIT, base, cell))
    return tuple(out)


__all__ = [
    "BETA_GRID",
    "CALIBRATION_SETS",
    "CELL_FIELDS",
    "CELL_KEY_VERSION",
    "CLOSE_OUT_PERIOD_SENSITIVITIES",
    "CONFIGURATION_FAMILY",
    "CONSTRUCTIBLE_CONFIGURATIONS",
    "COVARIANCE_REGIMES",
    "DEALERS",
    "DECISION_POLICIES",
    "DEFAULT_MOVES",
    "DETERMINISTIC_PATH_ID",
    "FUNDING_REGIMES",
    "INNOVATION_LAWS",
    "INTENSITY_PRESETS",
    "NAMED_LATTICE_POINTS",
    "NO_DEFAULT",
    "ONSET_DAY",
    "OPTIMISED_POLICY",
    "OPTIONAL_CONFIGURATIONS",
    "OPTIONAL_COVARIANCE_REGIMES",
    "POLICY_NAMES",
    "PRIMARY_LAW",
    "RAMP_LENGTHS",
    "RECOVERY_SENSITIVITIES",
    "REFERENCE_CONFIGURATION",
    "REFERENCE_SENSITIVITY",
    "REFERENCE_TERMS",
    "REPLICATE_SEEDS",
    "REVERSE_BLOCK_COUNTERS",
    "REVERSE_DIRECTIONS",
    "REVERSE_FIRST_LOCAL",
    "REVERSE_VERIFICATION",
    "ROLE_CAPACITY",
    "ROLE_RANGES",
    "RULE_DECISION_POLICIES",
    "SENSITIVITY_LEVELS",
    "SHOCK_COORDINATES",
    "STANDBY_HEADLINE_LEVELS",
    "STANDBY_REFERENCE",
    "STANDBY_TERM_LEVELS",
    "STOCHASTIC_POLICIES",
    "TERM_LEVELS",
    "Cell",
    "CellError",
    "CellResolver",
    "ContractTerm",
    "Contrast",
    "DefaultDesign",
    "DefaultMode",
    "DesignGroup",
    "Factor",
    "Funding",
    "FundingRegimeRef",
    "LatticePoint",
    "MarketShock",
    "PathRole",
    "ReverseTarget",
    "RoleRange",
    "Sensitivity",
    "SensitivityName",
    "TermVariant",
    "differing_fields",
    "lattice_points",
    "named_lattice_points",
    "policy_contrasts",
    "reverse_generator",
    "role_block",
    "role_of",
    "role_path_ids",
    "standby_contrasts",
    "term_variants",
    "unique_cells",
    "words_per_reverse_block",
]
