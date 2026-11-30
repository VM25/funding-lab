"""Shared definitions of counterparty credit risk: identifiers, declared model values, day
conventions, close-out timing, the default schedule of a path and the typed containers in
which exposure, the distress index, default intensities and close-out outcomes are
exchanged.

Conventions.

* Units: amounts in USD millions; intensities per year on ACT/365; rates and recovery as
  decimals. A netting-set value is positive when it is a claim of the fund on the dealer.
* A dealer has exactly one netting set, identified by the dealer identifier.
* Day indexing: every day-indexed array has the grid day as its column, column 0 being
  the as-of close (day 0). Arrays of quantities defined from day 1 hold 0 in column 0.
  Path arrays have one row per path, in the order of their ``path_ids``.
* Close-out exposure, intensity, step default probability and the default weight are
  indexed by the default day ``tau``: column ``tau`` concerns a default determined at the
  open of day ``tau``, for ``tau`` = 1 to the horizon (30).
* The intensity for day ``t`` is known at the close of ``t - 1``:
  ``lambda_k(t) = a_k(t) exp(beta_k Z_{t-1})`` with ``Z_0 = 0``; step default probability
  ``p_k(t) = 1 - exp(-lambda_k(t) delta_t)``, ``delta_t`` the calendar days since the
  previous business day / 365; cumulative intensity ``Lambda_k(t) = sum_{s <= t}
  lambda_k(s) delta_s``; survival ``S_k(t) = exp(-Lambda_k(t))``.
* The distress index is computed from the market path without any default-contingent
  shift, so one dealer's default never changes the other's intensity, matched survival
  curve or threshold.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from marginbound.calibration.parameters import DistributionName
from marginbound.config.schema import CloseOutTerms
from marginbound.config.timegrid import TimeGrid
from marginbound.market.daycount import CALENDAR_YEAR_DAYS
from marginbound.market.streams import CALIBRATION_SET_COUNT

if TYPE_CHECKING:
    from marginbound.simulation.components import Component

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class CounterpartyError(ValueError):
    """Raised for an invalid counterparty input or container."""


# Identifiers --------------------------------------------------------------------------------

DEALER_A: Final = "dealer_a"
DEALER_B: Final = "dealer_b"
DEALERS: Final = (DEALER_A, DEALER_B)
"""Dealers of the reference book; each has one netting set keyed by its identifier."""

# Horizon ----------------------------------------------------------------------------------

HORIZON_DAYS: Final = 30
"""Business days of the integrated institution and of the default horizon."""
EXTENSION_DAYS: Final = 10
"""Business days of market factors beyond the horizon in exposure-only runs."""
MARKET_DAYS: Final = HORIZON_DAYS + EXTENSION_DAYS
"""Last day of the market paths."""
DISTRESS_HORIZON_DAYS: Final = 30
"""``H`` of the distress index ``Z_t = sqrt(t / H) Phi^{-1}(F_t(G_t))``."""

# Declared model values ----------------------------------------------------------------------

BETA_GRID: Final = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
"""Dependence parameter grid; synthetic inputs cannot identify it."""
MARGIN_PERIOD_DAYS: Final = 10
"""Close-out period ``M`` of the reference, business days."""
MARGIN_PERIOD_SENSITIVITIES: Final = (5, 1)
CLOSE_OUT_PERIODS: Final = (1, 5, 10)
"""Close-out periods for which dependence is reported."""
RECOVERY_RATE: Final = 0.40
RECOVERY_SENSITIVITIES: Final = (0.15, 0.55)
DEFAULT_MOVES: Final = (0.0, -0.05, -0.10)
"""Default-contingent equity move ``J``: 0 in the reference, then the declared levels; the
equity log level is shifted by ``ln(1 + J)`` in the closes of the default day and after."""
INNOVATION_LAWS: Final[tuple[DistributionName, ...]] = ("student_t", "gaussian")
COVARIANCE_REGIMES: Final = ("full", "equity_stressed", "rate_stressed")
OPTIONAL_COVARIANCE_REGIMES: Final = ("calm",)
BOOKS: Final = ("reference", "right_way_control")
"""The reference book and the control book with both forwards long and both swaps
receiving fixed."""


@dataclass(frozen=True, slots=True)
class IntensityPreset:
    """A declared default-intensity level; synthetic.

    Attributes:
        name: Key of the preset.
        annual_intensity: Target intensity ``lambda*``, per year on ACT/365.
        comparison: What the level is comparable to.
        synthetic: Always True: the level is an assumption, not an estimate.
    """

    name: str
    annual_intensity: float
    comparison: str
    synthetic: bool = True


INTENSITY_PRESETS: Final = (
    IntensityPreset("low", 0.001, "long-run default rates of A-rated issuers"),
    IntensityPreset("medium", 0.02, "a credit spread near 120 bp at 40% recovery"),
    IntensityPreset("high", 0.10, "a distressed dealer"),
)


def intensity_preset(name: str) -> IntensityPreset:
    """Preset by name.

    Raises:
        CounterpartyError: If no preset has the name.
    """
    for preset in INTENSITY_PRESETS:
        if preset.name == name:
            return preset
    raise CounterpartyError(f"no intensity preset {name!r}")


class ExposureBasis(StrEnum):
    """Collateralisation of an exposure measure."""

    COLLATERALISED = "collateralised"
    UNCOLLATERALISED = "uncollateralised"


@dataclass(frozen=True, slots=True)
class MatchingCase:
    """One curve-matching combination: innovation law, intensity preset and ``beta``."""

    law: DistributionName
    preset: IntensityPreset
    beta: float


@dataclass(frozen=True, slots=True)
class SensitivityGrid:
    """The declared grid of the counterparty analysis.

    Every value of ``beta``, recovery, close-out period and default-contingent move is run
    on the same market paths and the same default thresholds.
    """

    betas: tuple[float, ...] = BETA_GRID
    presets: tuple[IntensityPreset, ...] = INTENSITY_PRESETS
    laws: tuple[DistributionName, ...] = INNOVATION_LAWS
    regimes: tuple[str, ...] = COVARIANCE_REGIMES
    optional_regimes: tuple[str, ...] = OPTIONAL_COVARIANCE_REGIMES
    books: tuple[str, ...] = BOOKS
    margin_periods: tuple[int, ...] = (MARGIN_PERIOD_DAYS, *MARGIN_PERIOD_SENSITIVITIES)
    dependence_periods: tuple[int, ...] = CLOSE_OUT_PERIODS
    recoveries: tuple[float, ...] = (RECOVERY_RATE, *RECOVERY_SENSITIVITIES)
    moves: tuple[float, ...] = DEFAULT_MOVES
    exposure_bases: tuple[ExposureBasis, ...] = tuple(ExposureBasis)

    def matching_cases(self) -> Iterator[MatchingCase]:
        """Every (law, preset, beta) for which a survival curve is matched, law-major."""
        for law in self.laws:
            for preset in self.presets:
                for beta in self.betas:
                    yield MatchingCase(law, preset, beta)


SENSITIVITY_GRID: Final = SensitivityGrid()

# Numerical standards ------------------------------------------------------------------------

CALIBRATION_PATHS: Final = 4_000_000
"""Minimum paths of each intensity calibration set."""
VERIFICATION_PATHS: Final = 4_000_000
"""Minimum paths of the verification set."""
CALIBRATION_SETS: Final = CALIBRATION_SET_COUNT
"""Independent calibration sets over which the uncertainty of the scale is propagated."""
DISTRESS_TABLE_PATHS: Final = 10_000_000
"""Minimum paths of the tabulated distribution of the cumulative sell-off."""
DISTRESS_INDEX_CLIP: Final = 5.612
"""``Z_t`` is clipped to ``+-DISTRESS_INDEX_CLIP sqrt(t / H)``."""
ROOT_RESIDUAL_TOLERANCE: Final = 1e-13
"""Absolute residual of the day-by-day matching root."""
VERIFICATION_RELATIVE_TOLERANCE: Final = 0.005
VERIFICATION_STANDARD_ERRORS: Final = 3.0
"""Out-of-sample criterion: ``|F_hat(t) - F*(t)| <= 0.005 F*(t) + 3 se_t`` at every day."""
DEFAULT_TIMING_PATHS: Final = 4_000_000
DEFAULT_TIMING_LEVEL: Final = 0.01
POOLING_MIN_EXPECTED: Final = 5.0
"""Cells of the default-day histogram with a smaller expected count are pooled."""
EXPOSURE_TOLERANCE: Final = 1e-12
"""Exposure statistics against a brute-force recomputation on the same paths."""
DEPENDENCE_TOLERANCE: Final = 1e-12
"""``|W(0) - 1|`` and the dependence measure against a brute-force recomputation."""
PFE_LEVELS: Final = (0.95, 0.99)
CONVERGENCE_MIN_EVENTS: Final = 100
CONVERGENCE_LEVEL: Final = 0.01

# Day conventions ----------------------------------------------------------------------------


def _int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise CounterpartyError(f"{name} must be an integer, got {value!r}")
    return int(value)


@dataclass(frozen=True, slots=True)
class CounterpartyTimeline:
    """Business days of the counterparty analysis and their year fractions.

    Attributes:
        dates: Grid dates, day 0 (the as-of date) to the last market day.
        horizon: Last day on which a default can occur (30).
    """

    dates: tuple[dt.date, ...]
    horizon: int = HORIZON_DAYS

    def __post_init__(self) -> None:
        horizon = _int(self.horizon, "horizon")
        if len(self.dates) < 2 or any(
            b <= a for a, b in zip(self.dates, self.dates[1:], strict=False)
        ):
            raise CounterpartyError("timeline dates must be strictly increasing, at least two")
        if not 1 <= horizon < len(self.dates) - 1:
            raise CounterpartyError(
                f"the horizon must leave at least one later grid day, got {horizon}"
            )

    @classmethod
    def from_grid(cls, grid: TimeGrid, horizon: int = HORIZON_DAYS) -> CounterpartyTimeline:
        """Timeline of a business-day grid."""
        return cls(grid.dates, horizon)

    @property
    def last_day(self) -> int:
        """Last market day."""
        return len(self.dates) - 1

    def intensity_year_fractions(self) -> FloatArray:
        """``delta_t`` = calendar days since the previous business day / 365, shape
        (last_day + 1,); 0 at day 0."""
        delta = np.zeros(self.last_day + 1)
        for day in range(1, self.last_day + 1):
            delta[day] = (self.dates[day] - self.dates[day - 1]).days / CALENDAR_YEAR_DAYS
        return delta

    def epe_weights(self) -> FloatArray:
        """``w_t`` = calendar days from day ``t`` to the next business day, for days 1 to
        the horizon, shape (horizon + 1,); 0 at day 0."""
        weights = np.zeros(self.horizon + 1)
        for day in range(1, self.horizon + 1):
            weights[day] = float((self.dates[day + 1] - self.dates[day]).days)
        return weights

    def target_cumulative_probability(self, annual_intensity: float) -> FloatArray:
        """``F*(t) = 1 - exp(-lambda* sum_{s <= t} delta_s)`` for days 0 to the horizon,
        shape (horizon + 1,); 0 at day 0.

        Raises:
            CounterpartyError: If the intensity is not finite and non-negative.
        """
        if not (math.isfinite(annual_intensity) and annual_intensity >= 0.0):
            raise CounterpartyError("an intensity is finite and non-negative")
        elapsed = np.cumsum(self.intensity_year_fractions()[: self.horizon + 1])
        target: FloatArray = -np.expm1(-annual_intensity * elapsed)
        return target


# Close-out timing ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CloseOutDates:
    """Close-out dates of a default determined at the open of ``default_day``, as day
    indices of the business-day grid.

    Attributes:
        default_day: ``tau``.
        collateral_day: ``t_c``, valuation day of the last settled collateral.
        valuation_day: ``t_x``, close-out valuation day.
        payment_day: Day at whose cash deadline an amount owed by the fund is paid.
        ia_release_day: Day on which segregated independent amount is released.
        ia_free_day: First day on which the released independent amount is free.
        margin_period: ``M``.
    """

    default_day: int
    collateral_day: int
    valuation_day: int
    payment_day: int
    ia_release_day: int
    ia_free_day: int
    margin_period: int

    @property
    def fixed_at_open(self) -> bool:
        """True when the valuation day precedes the default day, so the amount is fixed at
        the open of the default day (``t_x = tau - 1``)."""
        return self.valuation_day < self.default_day

    @property
    def shift_applies(self) -> bool:
        """True when the close-out valuation is at or after the default day, so a
        default-contingent move enters the close-out value."""
        return self.valuation_day >= self.default_day

    def settles_in_horizon(self, horizon: int = HORIZON_DAYS) -> bool:
        """True when the close-out payment falls inside the horizon."""
        return self.payment_day <= horizon

    def as_record(self) -> dict[str, int]:
        """Plain-data form."""
        return {
            "default_day": self.default_day,
            "collateral_day": self.collateral_day,
            "valuation_day": self.valuation_day,
            "payment_day": self.payment_day,
            "ia_release_day": self.ia_release_day,
            "ia_free_day": self.ia_free_day,
            "margin_period": self.margin_period,
        }


@dataclass(frozen=True, slots=True)
class CloseOutTiming:
    """Close-out timing of a derivatives agreement, in business days.

    ``t_c = max(tau - collateral_lag, collateral_floor_day)``;
    ``t_x = max(t_c + margin_period, tau - valuation_floor_lag)``;
    payment on ``t_x + settlement_lag``; independent amount released on
    ``max(tau + ia_return_lag, t_x + ia_return_after_valuation_lag)`` and free
    ``ia_free_lag`` days later. The reference values are those of the contract terms.
    """

    margin_period: int = MARGIN_PERIOD_DAYS
    collateral_lag: int = 2
    collateral_floor_day: int = 0
    valuation_floor_lag: int = 1
    settlement_lag: int = 1
    ia_return_lag: int = 5
    ia_return_after_valuation_lag: int = 1
    ia_free_lag: int = 1

    def __post_init__(self) -> None:
        for name in (
            "margin_period",
            "collateral_lag",
            "collateral_floor_day",
            "valuation_floor_lag",
            "settlement_lag",
            "ia_return_lag",
            "ia_return_after_valuation_lag",
            "ia_free_lag",
        ):
            if _int(getattr(self, name), name) < 0:
                raise CounterpartyError(f"{name} must be non-negative")
        if self.margin_period < 1:
            raise CounterpartyError("the close-out period is at least one business day")

    @classmethod
    def from_terms(cls, terms: CloseOutTerms, margin_period: int | None = None) -> CloseOutTiming:
        """Timing of an agreement's close-out terms; ``margin_period`` replaces ``M`` for a
        sensitivity."""
        return cls(
            margin_period=terms.margin_period_days if margin_period is None else margin_period,
            collateral_lag=terms.last_settled_valuation_lag_days,
            collateral_floor_day=terms.last_settled_floor_day,
            valuation_floor_lag=terms.valuation_floor_lag_days,
            settlement_lag=terms.settlement_lag_days,
            ia_return_lag=terms.ia_return_lag_days,
            ia_return_after_valuation_lag=terms.ia_return_after_valuation_lag_days,
            ia_free_lag=terms.ia_free_lag_days,
        )

    def dates(self, default_day: int) -> CloseOutDates:
        """Close-out dates of a default at the open of ``default_day`` (at least 1).

        Raises:
            CounterpartyError: If the default day is not a positive integer.
        """
        tau = _int(default_day, "default day")
        if tau < 1:
            raise CounterpartyError(f"a default is determined on day 1 or later, got {tau}")
        collateral = max(tau - self.collateral_lag, self.collateral_floor_day)
        valuation = max(collateral + self.margin_period, tau - self.valuation_floor_lag)
        release = max(tau + self.ia_return_lag, valuation + self.ia_return_after_valuation_lag)
        return CloseOutDates(
            default_day=tau,
            collateral_day=collateral,
            valuation_day=valuation,
            payment_day=valuation + self.settlement_lag,
            ia_release_day=release,
            ia_free_day=release + self.ia_free_lag,
            margin_period=self.margin_period,
        )

    def valuation_days(self, default_days: IntArray) -> IntArray:
        """``t_x`` for an array of default days (each at least 1), same shape."""
        tau = np.asarray(default_days, dtype=np.int64)
        if np.any(tau < 1):
            raise CounterpartyError("a default is determined on day 1 or later")
        collateral = np.maximum(tau - self.collateral_lag, self.collateral_floor_day)
        valuation: IntArray = np.maximum(
            collateral + self.margin_period, tau - self.valuation_floor_lag
        )
        return valuation


DEALER_DEFAULT_NOTICE: Final = "dealer_default"
"""Notice subject given at the default-and-termination position of the default day; value
``dealer_default_notice(dealer, dates)``."""


def dealer_default_notice(dealer: str, dates: CloseOutDates) -> tuple[str | int, ...]:
    """Content of a dealer-default notice: ``(dealer, default_day, collateral_day,
    valuation_day, payment_day, ia_release_day, ia_free_day, margin_period)``."""
    return (
        dealer,
        dates.default_day,
        dates.collateral_day,
        dates.valuation_day,
        dates.payment_day,
        dates.ia_release_day,
        dates.ia_free_day,
        dates.margin_period,
    )


def parse_dealer_default_notice(value: object) -> tuple[str, CloseOutDates]:
    """Dealer and close-out dates carried by a dealer-default notice.

    Raises:
        CounterpartyError: If the value is not a well-formed dealer-default notice.
    """
    if not isinstance(value, tuple) or len(value) != 8 or not isinstance(value[0], str):
        raise CounterpartyError(f"malformed dealer-default notice {value!r}")
    days = value[1:]
    if not all(isinstance(d, int) and not isinstance(d, bool) for d in days):
        raise CounterpartyError(f"malformed dealer-default notice {value!r}")
    tau, collateral, valuation, payment, release, free, period = (int(d) for d in days)
    return value[0], CloseOutDates(tau, collateral, valuation, payment, release, free, period)


# Default schedule ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DealerDefault:
    """Default of one dealer on a path.

    Attributes:
        dealer: Dealer identifier.
        day: ``tau``, determined at the open of this day, 1 to the horizon.
        threshold: Unit-exponential threshold that produced it; None when not sampled.
        forced: True for a default forced in a conditional-on-default run.
    """

    dealer: str
    day: int
    threshold: float | None = None
    forced: bool = False

    def __post_init__(self) -> None:
        if not (isinstance(self.dealer, str) and self.dealer.strip()):
            raise CounterpartyError("a default names its dealer")
        if not 1 <= _int(self.day, "default day") <= HORIZON_DAYS:
            raise CounterpartyError(f"a default day is in 1..{HORIZON_DAYS}, got {self.day}")
        if self.threshold is not None and not (
            math.isfinite(self.threshold) and self.threshold > 0.0
        ):
            raise CounterpartyError("a threshold is finite and positive")


@dataclass(frozen=True, slots=True)
class DefaultSchedule:
    """Which dealer defaults on which day of one path; at most one default per dealer.

    Attributes:
        defaults: Defaults of the path, ordered by day, then dealer.
        path_id: Global path identifier, or None for a constructed path.
    """

    defaults: tuple[DealerDefault, ...] = ()
    path_id: int | None = None

    def __post_init__(self) -> None:
        dealers = [item.dealer for item in self.defaults]
        if len(set(dealers)) != len(dealers):
            raise CounterpartyError("a dealer defaults at most once on a path")
        ordered = tuple(sorted(self.defaults, key=lambda item: (item.day, item.dealer)))
        object.__setattr__(self, "defaults", ordered)
        if self.path_id is not None and _int(self.path_id, "path identifier") < 0:
            raise CounterpartyError("a path identifier is non-negative")

    @classmethod
    def none(cls, path_id: int | None = None) -> DefaultSchedule:
        """No default on the path."""
        return cls((), path_id)

    @classmethod
    def from_days(
        cls,
        days: Mapping[str, int],
        path_id: int | None = None,
        *,
        thresholds: Mapping[str, float] | None = None,
        forced: bool = False,
    ) -> DefaultSchedule:
        """Schedule from a default day by dealer; a day of 0 means no default."""
        given = {} if thresholds is None else thresholds
        return cls(
            tuple(
                DealerDefault(dealer, day, given.get(dealer), forced)
                for dealer, day in days.items()
                if _int(day, "default day") != 0
            ),
            path_id,
        )

    def default_day(self, dealer: str) -> int | None:
        """Default day of a dealer, or None."""
        for item in self.defaults:
            if item.dealer == dealer:
                return item.day
        return None

    def defaults_on(self, day: int) -> tuple[str, ...]:
        """Dealers whose default is determined at the open of ``day``."""
        return tuple(item.dealer for item in self.defaults if item.day == day)

    def defaulted_by(self, day: int) -> frozenset[str]:
        """Dealers in default at the open of ``day`` (default day at or before it)."""
        return frozenset(item.dealer for item in self.defaults if item.day <= day)

    @property
    def any_default(self) -> bool:
        """True when a dealer defaults on the path."""
        return bool(self.defaults)


# Containers ---------------------------------------------------------------------------------


def _ids(path_ids: IntArray) -> IntArray:
    ids = np.asarray(path_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise CounterpartyError("path identifiers are a one-dimensional integer array")
    return ids


def _matrix(values: FloatArray, name: str, rows: int, columns: int | None = None) -> None:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[0] != rows:
        raise CounterpartyError(f"{name} must have shape (paths, days + 1) with {rows} rows")
    if columns is not None and array.shape[1] != columns:
        raise CounterpartyError(f"{name} must have {columns} day columns")


@dataclass(frozen=True, slots=True)
class DistressIndex:
    """Market-distress index ``Z_t`` of a block of paths, computed without any
    default-contingent shift.

    Attributes:
        law: Innovation law of the paths.
        regime: Covariance regime of the paths.
        path_ids: Global path identifiers, shape (paths,).
        values: ``Z_t``, shape (paths, days + 1), days 0 to 40; ``Z_0 = 0``.
        table_ks_distance: Kolmogorov distance of the tabulated distribution under the
            Student-t; None under the Gaussian.
        clipped_share: Share of values clipped; None under the Gaussian.
    """

    law: DistributionName
    regime: str
    path_ids: IntArray
    values: FloatArray
    table_ks_distance: float | None = None
    clipped_share: float | None = None

    def __post_init__(self) -> None:
        ids = _ids(self.path_ids)
        _matrix(self.values, "distress index", ids.shape[0])
        if np.any(np.asarray(self.values)[:, 0] != 0.0):
            raise CounterpartyError("the distress index is zero at day 0")


@dataclass(frozen=True, slots=True)
class ScaleCurve:
    """Day-by-day scale ``a(t)`` of an intensity, matched to a target survival curve and
    then frozen.

    Attributes:
        law: Innovation law of the calibration paths.
        regime: Covariance regime of the calibration paths.
        annual_intensity: Target ``lambda*``, per year.
        beta: Dependence parameter.
        scale: ``a(t)`` per year for days 0 to the horizon, shape (horizon + 1,); 0 at
            day 0.
        calibration_set: Index of the calibration set it was solved on.
        n_paths: Paths of the calibration set.
        max_residual: Largest absolute root residual across days.
    """

    law: DistributionName
    regime: str
    annual_intensity: float
    beta: float
    scale: FloatArray
    calibration_set: int
    n_paths: int
    max_residual: float

    def __post_init__(self) -> None:
        scale = np.asarray(self.scale, dtype=np.float64)
        if scale.ndim != 1 or scale.shape[0] < 2 or scale[0] != 0.0:
            raise CounterpartyError("a scale curve has shape (horizon + 1,) with 0 at day 0")
        if not np.all(np.isfinite(scale)) or np.any(scale < 0.0):
            raise CounterpartyError("a scale is finite and non-negative")
        if not 0 <= _int(self.calibration_set, "calibration set") < CALIBRATION_SETS:
            raise CounterpartyError("calibration set index out of range")

    @property
    def horizon(self) -> int:
        """Last day of the curve."""
        return int(np.asarray(self.scale).shape[0]) - 1


@dataclass(frozen=True, slots=True)
class IntensityPaths:
    """Default intensity of one dealer on a block of paths.

    Attributes:
        dealer: Dealer.
        annual_intensity: Target ``lambda*`` of the matched curve, per year.
        beta: Dependence parameter.
        path_ids: Global path identifiers, shape (paths,).
        intensity: ``lambda(t)`` per year, shape (paths, horizon + 1); 0 at day 0.
        step_probability: ``p(t) = 1 - exp(-lambda(t) delta_t)``, same shape.
        cumulative: ``Lambda(t)``, same shape; 0 at day 0.
    """

    dealer: str
    annual_intensity: float
    beta: float
    path_ids: IntArray
    intensity: FloatArray
    step_probability: FloatArray
    cumulative: FloatArray

    def __post_init__(self) -> None:
        ids = _ids(self.path_ids)
        columns = int(np.asarray(self.intensity).shape[1]) if np.ndim(self.intensity) == 2 else 0
        for name in ("intensity", "step_probability", "cumulative"):
            _matrix(getattr(self, name), name, ids.shape[0], columns)
        cumulative = np.asarray(self.cumulative)
        if np.any(cumulative[:, 0] != 0.0) or np.any(np.diff(cumulative, axis=1) < 0.0):
            raise CounterpartyError("cumulative intensity starts at 0 and never falls")

    @property
    def horizon(self) -> int:
        """Last day of the arrays."""
        return int(np.asarray(self.intensity).shape[1]) - 1

    def survival(self) -> FloatArray:
        """``S(t) = exp(-Lambda(t))``, shape (paths, horizon + 1)."""
        survival: FloatArray = np.exp(-np.asarray(self.cumulative))
        return survival

    def default_weights(self) -> FloatArray:
        """``w_t = S(t - 1) p(t)``, the probability given the path of a default at the
        open of ``t``, shape (paths, horizon + 1); 0 at day 0."""
        weights = np.zeros(np.asarray(self.cumulative).shape)
        survival = self.survival()
        weights[:, 1:] = survival[:, :-1] * np.asarray(self.step_probability)[:, 1:]
        return weights

    def horizon_probability(self) -> FloatArray:
        """``F_n = 1 - exp(-Lambda(horizon))``, shape (paths,)."""
        probability: FloatArray = -np.expm1(-np.asarray(self.cumulative)[:, -1])
        return probability


def intensity_paths(
    dealer: str, curve: ScaleCurve, distress: DistressIndex, timeline: CounterpartyTimeline
) -> IntensityPaths:
    """Intensity of a dealer from a frozen scale curve and the distress index:
    ``lambda(t) = a(t) exp(beta Z_{t-1})`` for days 1 to the curve's horizon.

    Raises:
        CounterpartyError: If the law, regime or days of the inputs disagree.
    """
    if (curve.law, curve.regime) != (distress.law, distress.regime):
        raise CounterpartyError("the scale curve and the distress index differ in law or regime")
    horizon = curve.horizon
    z = np.asarray(distress.values)
    if z.shape[1] < horizon or horizon > timeline.horizon:
        raise CounterpartyError("the distress index or the timeline is shorter than the curve")
    delta = timeline.intensity_year_fractions()[: horizon + 1]
    scale = np.asarray(curve.scale)
    intensity = np.zeros((z.shape[0], horizon + 1))
    intensity[:, 1:] = scale[1:] * np.exp(curve.beta * z[:, :horizon])
    step = np.zeros(intensity.shape)
    step[:, 1:] = -np.expm1(-intensity[:, 1:] * delta[1:])
    cumulative = np.cumsum(intensity * delta, axis=1)
    return IntensityPaths(
        dealer=dealer,
        annual_intensity=curve.annual_intensity,
        beta=curve.beta,
        path_ids=np.asarray(distress.path_ids, dtype=np.int64),
        intensity=intensity,
        step_probability=step,
        cumulative=cumulative,
    )


@dataclass(frozen=True, slots=True)
class NettingSetPaths:
    """One netting set in an exposure-only run, where both parties perform and no party
    defaults.

    Attributes:
        dealer: Dealer of the netting set.
        path_ids: Global path identifiers, shape (paths,).
        value: ``V_k(t)`` at the close of each day, shape (paths, days + 1).
        collateral: ``C_k(t) = R_k - Q_k`` after the settlements of day ``t``, same shape;
            0 at day 0.
        posted: ``Q_k(t)`` after the settlements of day ``t``, same shape.
        unpaid_at_open: ``U_k`` at the open of day ``t``: collateral interest accrued and
            unpaid, owed to the fund less owed by it, same shape; 0 at day 0.
        equity_exposure: Change of ``V_k(t)`` per unit relative change of the equity index
            at the same close, ``sum over forwards of (+-) units S_t`` (positive for a long
            forward), same shape.
    """

    dealer: str
    path_ids: IntArray
    value: FloatArray
    collateral: FloatArray
    posted: FloatArray
    unpaid_at_open: FloatArray
    equity_exposure: FloatArray

    def __post_init__(self) -> None:
        ids = _ids(self.path_ids)
        columns = int(np.asarray(self.value).shape[1]) if np.ndim(self.value) == 2 else 0
        for name in ("value", "collateral", "posted", "unpaid_at_open", "equity_exposure"):
            _matrix(getattr(self, name), name, ids.shape[0], columns)
        if np.any(np.asarray(self.posted) < 0.0):
            raise CounterpartyError("margin posted is non-negative")

    @property
    def n_days(self) -> int:
        """Last day of the arrays."""
        return int(np.asarray(self.value).shape[1]) - 1

    def current_exposure(self) -> FloatArray:
        """``CE_k(t) = max(V_k(t) - C_k(t), 0)``, shape (paths, days + 1)."""
        exposure: FloatArray = np.maximum(np.asarray(self.value) - np.asarray(self.collateral), 0.0)
        return exposure

    def uncollateralised_exposure(self) -> FloatArray:
        """``max(V_k(t), 0)``, shape (paths, days + 1)."""
        exposure: FloatArray = np.maximum(np.asarray(self.value), 0.0)
        return exposure


@dataclass(frozen=True, slots=True)
class CloseOutExposure:
    """Close-out exposure of one netting set for a default at the open of each day.

    Attributes:
        dealer: Dealer of the netting set.
        margin_period: ``M``.
        jump: Default-contingent move ``J`` applied.
        path_ids: Global path identifiers, shape (paths,).
        collateralised: ``XE_k(tau)``, shape (paths, horizon + 1); 0 at day 0.
        posted_part: ``XE_Q = min(Q_k(tau - 1), XE_k(tau))``, same shape.
        replacement_part: ``XE_RC = XE_k - XE_Q``, same shape.
        uncollateralised: ``max(V_k(t_x), 0)``, same shape.
    """

    dealer: str
    margin_period: int
    jump: float
    path_ids: IntArray
    collateralised: FloatArray
    posted_part: FloatArray
    replacement_part: FloatArray
    uncollateralised: FloatArray

    def __post_init__(self) -> None:
        ids = _ids(self.path_ids)
        columns = (
            int(np.asarray(self.collateralised).shape[1])
            if np.ndim(self.collateralised) == 2
            else 0
        )
        for name in ("collateralised", "posted_part", "replacement_part", "uncollateralised"):
            _matrix(getattr(self, name), name, ids.shape[0], columns)
            if np.any(np.asarray(getattr(self, name)) < 0.0):
                raise CounterpartyError(f"{name} is non-negative")

    @property
    def horizon(self) -> int:
        """Last default day of the arrays."""
        return int(np.asarray(self.collateralised).shape[1]) - 1

    def exposure(self, basis: ExposureBasis) -> FloatArray:
        """Close-out exposure on a basis."""
        if basis is ExposureBasis.COLLATERALISED:
            return self.collateralised
        return self.uncollateralised


def close_out_exposure(
    paths: NettingSetPaths,
    timing: CloseOutTiming,
    horizon: int = HORIZON_DAYS,
    jump: float = 0.0,
) -> CloseOutExposure:
    """Close-out exposure of a netting set for a default at the open of each day
    ``tau`` = 1 to ``horizon``.

    ``XE_k(tau) = max(V^J_k(t_x) + U_k(tau) - C_k(tau - 1), 0)`` with ``U_k(tau)`` the
    unpaid interest at the open of ``tau``; ``V^J_k(t_x) = V_k(t_x) + J E_k(t_x)`` when
    ``t_x >= tau`` (the move is in the closes from ``tau`` on, with the collateral balance
    unchanged) and ``V_k(t_x)`` otherwise, ``E_k`` the equity exposure. Posted-collateral
    part ``min(Q_k(tau - 1), XE_k)``; replacement-cost part the rest. Uncollateralised:
    ``max(V^J_k(t_x), 0)``.

    Raises:
        CounterpartyError: If the paths end before the last valuation day, the horizon is
            not positive or the move is not above -1.
    """
    horizon = _int(horizon, "horizon")
    if horizon < 1:
        raise CounterpartyError("the horizon is at least one day")
    if not (math.isfinite(jump) and jump > -1.0):
        raise CounterpartyError("a default-contingent move is finite and above -100%")
    tau = np.arange(1, horizon + 1, dtype=np.int64)
    valuation = timing.valuation_days(tau)
    if int(valuation.max()) > paths.n_days:
        raise CounterpartyError(
            f"close-out valuation on day {int(valuation.max())} is beyond the paths' last "
            f"day {paths.n_days}"
        )
    value = np.asarray(paths.value)[:, valuation]
    shifted = np.where(valuation >= tau, 1.0, 0.0) * jump
    value = value + shifted * np.asarray(paths.equity_exposure)[:, valuation]
    unpaid = np.asarray(paths.unpaid_at_open)[:, tau]
    collateral = np.asarray(paths.collateral)[:, tau - 1]
    posted = np.asarray(paths.posted)[:, tau - 1]
    rows = paths.path_ids.shape[0]

    def day_indexed(daily: FloatArray) -> FloatArray:
        full = np.zeros((rows, horizon + 1))
        full[:, 1:] = daily
        return full

    exposure = np.maximum(value + unpaid - collateral, 0.0)
    posted_part = np.minimum(posted, exposure)
    return CloseOutExposure(
        dealer=paths.dealer,
        margin_period=timing.margin_period,
        jump=float(jump),
        path_ids=np.asarray(paths.path_ids, dtype=np.int64),
        collateralised=day_indexed(exposure),
        posted_part=day_indexed(posted_part),
        replacement_part=day_indexed(exposure - posted_part),
        uncollateralised=day_indexed(np.maximum(value, 0.0)),
    )


class IndependentAmountOutcome(StrEnum):
    """What a dealer default does to the independent amount the fund posted to the
    dealer."""

    TRAPPED = "trapped"
    """Segregated at the custodian and still held there at the last day of the path."""
    RELEASED = "released"
    """Segregated, held at the custodian from the default and released; free from the
    record's ``ia_free_day``."""
    APPLIED_TO_CLAIM = "applied_to_claim"
    """Held by the dealer: derecognised at the default and applied in the close-out, as
    the first part of the estate claim or against the amount the fund pays; never trapped
    and never free."""
    NOT_HELD = "not_held"
    """The default holds none of it: nothing was at the dealer's custodian, or the
    agreement had terminated and settled before the default."""


@dataclass(frozen=True, slots=True)
class CloseOutRecord:
    """Liquidity and credit consequences of one dealer default on one path, as recorded
    by the event engine. Amounts in USD millions.

    Attributes:
        dealer: Defaulted dealer.
        dates: Close-out dates.
        value_at_default: ``V_k(tau - 1)``, the last value before the termination.
        received: ``R_k`` at the termination.
        posted: ``Q_k`` at the termination.
        unpaid: ``U_k`` at the termination.
        independent_amount: Value of the independent amount at the dealer's custodian at
            the open of ``tau``, at prior-close marks.
        fixed: True when the settlement amount was fixed on the path.
        replacement_cost: ``RC_k = V_k(t_x) + U_k`` when fixed; None otherwise.
        settlement_amount: ``N_k`` when fixed; None otherwise.
        fund_payable: ``-N_k`` when fixed with ``N_k <= 0``; 0 otherwise.
        payable_paid: True when the fund paid the close-out payable.
        loss_replacement_cost: Credit loss on the replacement-cost part when fixed with
            ``N_k > 0``; 0 otherwise.
        loss_posted_collateral: Credit loss on the posted-collateral part, likewise.
        recovery_claim: ``rho_R N_k`` when fixed with ``N_k > 0``; 0 otherwise.
        credit_loss: Credit loss recognised on the path to its last day, through the
            allowance.
        claim_outstanding: Claim net of allowance carried at the last day when not fixed;
            None when fixed.
        ia_free_day: First day the independent amount is free; ``tau`` when the default
            holds none of it; None when it is still trapped at the last day or was applied
            to the claim.
        ia_trapped_days: Business days from ``tau`` to the day it is free, or to the day
            after the last day when still trapped; 0 when the default holds none of it or
            it was applied to the claim.
        settled_in_horizon: True when the close-out settled inside the horizon.
        loss_independent_amount: Credit loss on the independent-amount part when the
            dealer holds the independent amount and the close-out is fixed with
            ``N'_k > 0``; 0 otherwise.
        recovery_independent_amount: Recovery claim on that part, likewise.
        ia_outcome: What the default did to the independent amount.
        voided_obligations: Obligations of the fund to the dealer not settled at the open
            of ``tau`` (calls overdue within a grace period) and void from then.
        voided_amount: Amount of those obligations, cash and securities value, USD
            millions.
        terminated_before_default: True when the agreement had terminated on NAV decline
            and its close-out amount was fixed before the default; the settlement amount is
            then that close-out amount.
    """

    dealer: str
    dates: CloseOutDates
    value_at_default: float
    received: float
    posted: float
    unpaid: float
    independent_amount: float
    fixed: bool
    replacement_cost: float | None
    settlement_amount: float | None
    fund_payable: float
    payable_paid: bool
    loss_replacement_cost: float
    loss_posted_collateral: float
    recovery_claim: float
    credit_loss: float
    claim_outstanding: float | None
    ia_free_day: int | None
    ia_trapped_days: int
    settled_in_horizon: bool
    loss_independent_amount: float = 0.0
    recovery_independent_amount: float = 0.0
    ia_outcome: IndependentAmountOutcome = IndependentAmountOutcome.TRAPPED
    voided_obligations: tuple[str, ...] = ()
    voided_amount: float = 0.0
    terminated_before_default: bool = False

    def __post_init__(self) -> None:
        if self.fixed != (self.settlement_amount is not None):
            raise CounterpartyError("a fixed close-out carries its settlement amount")
        if not isinstance(self.ia_outcome, IndependentAmountOutcome):
            raise CounterpartyError(f"unknown independent-amount outcome {self.ia_outcome!r}")
        free, days = self.ia_free_day, self.ia_trapped_days
        consistent = {
            IndependentAmountOutcome.TRAPPED: free is None and days > 0,
            IndependentAmountOutcome.RELEASED: free is not None,
            IndependentAmountOutcome.APPLIED_TO_CLAIM: free is None and days == 0,
            IndependentAmountOutcome.NOT_HELD: free is not None and days == 0,
        }[self.ia_outcome]
        if not consistent:
            raise CounterpartyError(
                f"independent amount {self.ia_outcome}: free day {free!r} and {days} days "
                "trapped disagree"
            )
        if (self.voided_amount > 0.0) != bool(self.voided_obligations):
            raise CounterpartyError("a voided amount belongs to voided obligations")


@runtime_checkable
class CloseOutReporter(Protocol):
    """A component that reports the close-out records of the defaults on its path."""

    def close_out_records(self) -> tuple[CloseOutRecord, ...]:
        """Close-out records of the path, by default day, then dealer."""
        ...


type DefaultComponentFactory = Callable[[DefaultSchedule], Component]
"""Builds the fresh dealer-default component of one path from its default schedule."""
