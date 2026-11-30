"""Matching the marginal survival curve of a default intensity day by day, and its
out-of-sample verification.

Target cumulative default probability ``F*(t) = 1 - exp(-lambda* sum_{s <= t} delta_s)``.
On a calibration set of ``N`` paths the scale of day ``t`` solves

``g_t(a) = (1/N) sum_n [1 - exp(-Lambda_n(t - 1) - a exp(beta Z_n(t - 1)) delta_t)]
- F*(t) = 0``,

with ``Lambda_n(t - 1)`` built from the scales already solved. ``g_t`` is continuous,
strictly increasing (its derivative is the mean of
``exp(-Lambda_n(t - 1) - a x_n) x_n > 0``, ``x_n = exp(beta Z_n(t - 1)) delta_t``),
concave, equal to ``F*(t - 1) - F*(t) < 0`` at zero once day ``t - 1`` is matched and
tends to ``1 - F*(t) > 0``: the root exists and is unique. It is found by Newton's method
from zero, which on a concave increasing function approaches the root from below without
overshooting, safeguarded by bisection, in default-probability space (``-expm1``) to avoid
cancellation at small intensities. Every day records ``g_t(0)``, a point where ``g_t`` is
positive and the slope at the root. At ``beta = 0`` every path has ``x_n = delta_t`` and
the root is ``lambda*``.

The scale is then frozen in a ``ScaleCurve`` and never re-solved on other paths.

Verification on an independent set: at every day ``t``,
``|F_hat(t) - F*(t)| <= 0.005 F*(t) + 3 se_t``, with ``F_hat(t)`` the mean of
``1 - exp(-Lambda_n(t))`` over the verification paths and ``se_t`` its sample standard
deviation over ``sqrt(N)``; default indicators are not used. Moments are accumulated in
fixed batches of ``VERIFICATION_BATCH_PATHS`` consecutive paths.

Terminal-only matching, one constant scale solved to hit ``F*(horizon)``, is provided as a
comparison only.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.counterparty.intensity import (
    MomentAccumulator,
    cumulative_default_probability,
)
from marginbound.counterparty.types import (
    HORIZON_DAYS,
    ROOT_RESIDUAL_TOLERANCE,
    VERIFICATION_RELATIVE_TOLERANCE,
    VERIFICATION_STANDARD_ERRORS,
    CounterpartyError,
    CounterpartyTimeline,
    DistressIndex,
    ScaleCurve,
    intensity_paths,
)

FloatArray = npt.NDArray[np.float64]

VERIFICATION_BATCH_PATHS: Final = 100_000
"""Consecutive verification paths per batch of the moment accumulation."""
MAX_ITERATIONS: Final = 200
"""Newton or bisection steps allowed per day."""
MAX_DOUBLINGS: Final = 200
"""Doublings allowed while locating a point where ``g_t`` is positive."""
_STEP_ULPS: Final = 4.0
_RESIDUAL_MARGIN: Final = 1e-3
"""The search runs until the residual is this fraction of the tolerance, then polishes."""
_POLISH_STEPS: Final = 2
"""Newton steps taken after the residual is within its margin, unless a step no longer
changes the scale beyond rounding."""
_ACCOUNTING_DEALER: Final = "matching"


class MatchingError(CounterpartyError):
    """Raised when a day's root cannot be solved to the required residual."""


@dataclass(frozen=True, slots=True)
class DaySolve:
    """Root of one day of the matching.

    Attributes:
        day: Grid day ``t``.
        scale: ``a(t)``, per year.
        residual: ``g_t(a(t))``.
        floor_value: ``g_t(0)``, non-positive.
        upper_scale: A scale at which ``g_t`` is positive.
        upper_value: ``g_t(upper_scale)``, positive.
        slope: ``g_t'(a(t))``, positive.
        iterations: Evaluations of ``g_t`` used by the root search.
    """

    day: int
    scale: float
    residual: float
    floor_value: float
    upper_scale: float
    upper_value: float
    slope: float
    iterations: int

    @property
    def bracketed(self) -> bool:
        """True when ``g_t(0) <= 0 < g_t(upper)`` and the slope is positive: with the
        strict monotonicity of ``g_t`` the root exists and is unique."""
        return self.floor_value <= 0.0 < self.upper_value and self.slope > 0.0

    def as_record(self) -> dict[str, float | int]:
        """Plain-data form."""
        return {
            "day": self.day,
            "scale": self.scale,
            "residual": self.residual,
            "floor_value": self.floor_value,
            "upper_scale": self.upper_scale,
            "upper_value": self.upper_value,
            "slope": self.slope,
            "iterations": self.iterations,
        }


@dataclass(frozen=True, slots=True)
class MatchingResult:
    """A matched scale curve and the record of its solution on the calibration set.

    Attributes:
        curve: The frozen scale.
        target: ``F*(t)``, shape (horizon + 1,).
        achieved: Mean of ``1 - exp(-Lambda_n(t))`` on the calibration set as solved,
            same shape.
        days: Root records of days 1 to the horizon; one record at the horizon for a
            terminal-only scale.
        terminal_only: True for a constant scale matched at the horizon only.
    """

    curve: ScaleCurve
    target: FloatArray
    achieved: FloatArray
    days: tuple[DaySolve, ...]
    terminal_only: bool = False

    @property
    def max_residual(self) -> float:
        """Largest absolute root residual."""
        return max(abs(day.residual) for day in self.days)

    @property
    def unique(self) -> bool:
        """True when every day's root is bracketed with a positive slope."""
        return all(day.bracketed for day in self.days)

    @property
    def in_sample_gap(self) -> float:
        """Largest ``|achieved - target|`` over the days matched."""
        if self.terminal_only:
            return abs(float(self.achieved[-1] - self.target[-1]))
        return float(np.max(np.abs(self.achieved - self.target)))


def _check_inputs(
    annual_intensity: float,
    beta: float,
    distress: DistressIndex,
    timeline: CounterpartyTimeline,
    horizon: int,
    tolerance: float,
) -> None:
    if not (math.isfinite(tolerance) and tolerance > 0.0):
        raise CounterpartyError("the root tolerance is finite and positive")
    if not (math.isfinite(annual_intensity) and annual_intensity >= 0.0):
        raise CounterpartyError("a target intensity is finite and non-negative")
    if not math.isfinite(beta):
        raise CounterpartyError("beta is finite")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise CounterpartyError("the matching horizon is a positive integer")
    if horizon > timeline.horizon:
        raise CounterpartyError("the matching horizon exceeds the timeline's horizon")
    values = np.asarray(distress.values)
    if values.shape[1] < horizon:
        raise CounterpartyError(
            f"the distress index needs days 0..{horizon - 1}, has 0..{values.shape[1] - 1}"
        )
    if values.shape[0] < 1:
        raise CounterpartyError("the calibration set has no path")


def _drivers(
    beta: float, distress: DistressIndex, timeline: CounterpartyTimeline, horizon: int
) -> Iterator[tuple[int, FloatArray]]:
    """``x_n(t) = exp(beta Z_n(t - 1)) delta_t`` for ``t`` = 1 to the horizon."""
    delta = timeline.intensity_year_fractions()
    values = np.asarray(distress.values)
    for day in range(1, horizon + 1):
        z = np.ascontiguousarray(values[:, day - 1], dtype=np.float64)
        yield day, np.exp(beta * z) * delta[day]


def _evaluate(previous: FloatArray, x: FloatArray, a: float, target: float) -> tuple[float, float]:
    """``g(a)`` and ``g'(a)``."""
    change = np.expm1(-(previous + a * x))
    value = float(-np.mean(change)) - target
    slope = float(np.mean((1.0 + change) * x))
    return value, slope


def _solve_day(
    day: int,
    previous: FloatArray,
    x: FloatArray,
    target: float,
    guess_upper: float,
    tolerance: float,
) -> DaySolve:
    floor_value, slope = _evaluate(previous, x, 0.0, target)
    evaluations = 1
    if floor_value > 0.0:
        raise MatchingError(
            f"day {day}: the achieved probability before the day already exceeds the target "
            f"by {floor_value:.3e}"
        )
    a = 0.0
    value = floor_value
    lower = 0.0
    upper: float | None = None
    target_residual = tolerance * _RESIDUAL_MARGIN
    polished = 0
    while value != 0.0 and evaluations < MAX_ITERATIONS:
        if abs(value) <= target_residual:
            # Within the tolerance: polish with Newton steps until a step no longer
            # changes the scale beyond rounding, at most _POLISH_STEPS times.
            if polished >= _POLISH_STEPS:
                break
            polished += 1
        if value < 0.0:
            lower = a
        else:
            upper = a
        step = -value / slope if slope > 0.0 else math.inf
        proposal = a + step
        if (
            not math.isfinite(proposal)
            or proposal < lower
            or (upper is not None and proposal > upper)
        ):
            proposal = max(2.0 * a, guess_upper) if upper is None else 0.5 * (lower + upper)
        if abs(proposal - a) <= _STEP_ULPS * np.finfo(np.float64).eps * max(abs(a), 1e-300):
            break
        a = proposal
        value, slope = _evaluate(previous, x, a, target)
        evaluations += 1
    if abs(value) > tolerance:
        raise MatchingError(
            f"day {day}: residual {value:.3e} exceeds the tolerance {tolerance:.1e} after "
            f"{evaluations} evaluations"
        )
    upper_scale = max(2.0 * a, guess_upper)
    upper_value, _ = _evaluate(previous, x, upper_scale, target)
    doublings = 0
    while upper_value <= 0.0:
        doublings += 1
        if doublings > MAX_DOUBLINGS:
            raise MatchingError(f"day {day}: no scale makes the achieved probability exceed it")
        upper_scale *= 2.0
        upper_value, _ = _evaluate(previous, x, upper_scale, target)
    return DaySolve(
        day=day,
        scale=a,
        residual=value,
        floor_value=floor_value,
        upper_scale=upper_scale,
        upper_value=upper_value,
        slope=slope,
        iterations=evaluations,
    )


def match_survival_curve(
    annual_intensity: float,
    beta: float,
    distress: DistressIndex,
    timeline: CounterpartyTimeline,
    *,
    calibration_set: int = 0,
    horizon: int = HORIZON_DAYS,
    tolerance: float = ROOT_RESIDUAL_TOLERANCE,
) -> MatchingResult:
    """Solve the scale day by day so that the mean cumulative default probability on the
    calibration paths equals ``F*(t)`` at every day.

    Args:
        annual_intensity: ``lambda*``, per year.
        beta: Dependence on the distress index.
        distress: Distress index of the calibration set; days 0 to ``horizon - 1`` are
            used.
        timeline: Business days and year fractions.
        calibration_set: Index of the calibration set, recorded on the curve.
        horizon: Last day matched.
        tolerance: Absolute residual required of every root.

    Raises:
        CounterpartyError: If an input is invalid.
        MatchingError: If a root cannot be solved to the tolerance.
    """
    _check_inputs(annual_intensity, beta, distress, timeline, horizon, tolerance)
    target = timeline.target_cumulative_probability(annual_intensity)[: horizon + 1]
    n_paths = int(np.asarray(distress.values).shape[0])
    cumulative = np.zeros(n_paths)
    scale = np.zeros(horizon + 1)
    achieved = np.zeros(horizon + 1)
    records: list[DaySolve] = []
    for day, x in _drivers(beta, distress, timeline, horizon):
        guess = max(annual_intensity, 1e-300)
        record = _solve_day(day, cumulative, x, float(target[day]), guess, tolerance)
        scale[day] = record.scale
        cumulative = cumulative + record.scale * x
        achieved[day] = float(-np.mean(np.expm1(-cumulative)))
        records.append(record)
    curve = ScaleCurve(
        law=distress.law,
        regime=distress.regime,
        annual_intensity=float(annual_intensity),
        beta=float(beta),
        scale=scale,
        calibration_set=calibration_set,
        n_paths=n_paths,
        max_residual=max(abs(r.residual) for r in records),
    )
    return MatchingResult(curve, target, achieved, tuple(records))


def match_terminal_only(
    annual_intensity: float,
    beta: float,
    distress: DistressIndex,
    timeline: CounterpartyTimeline,
    *,
    calibration_set: int = 0,
    horizon: int = HORIZON_DAYS,
    tolerance: float = ROOT_RESIDUAL_TOLERANCE,
) -> MatchingResult:
    """One constant scale solved so that the mean cumulative default probability at the
    horizon equals ``F*(horizon)``; a comparison only, never a frozen production curve.

    Raises:
        CounterpartyError: If an input is invalid.
        MatchingError: If the root cannot be solved to the tolerance.
    """
    _check_inputs(annual_intensity, beta, distress, timeline, horizon, tolerance)
    target = timeline.target_cumulative_probability(annual_intensity)[: horizon + 1]
    n_paths = int(np.asarray(distress.values).shape[0])
    drivers = [x for _, x in _drivers(beta, distress, timeline, horizon)]
    total = np.zeros(n_paths)
    for x in drivers:
        total = total + x
    record = _solve_day(
        horizon,
        np.zeros(n_paths),
        total,
        float(target[horizon]),
        max(annual_intensity, 1e-300),
        tolerance,
    )
    scale = np.zeros(horizon + 1)
    scale[1:] = record.scale
    achieved = np.zeros(horizon + 1)
    cumulative = np.zeros(n_paths)
    for day, x in enumerate(drivers, start=1):
        cumulative = cumulative + record.scale * x
        achieved[day] = float(-np.mean(np.expm1(-cumulative)))
    curve = ScaleCurve(
        law=distress.law,
        regime=distress.regime,
        annual_intensity=float(annual_intensity),
        beta=float(beta),
        scale=scale,
        calibration_set=calibration_set,
        n_paths=n_paths,
        max_residual=abs(record.residual),
    )
    return MatchingResult(curve, target, achieved, (record,), terminal_only=True)


# Verification -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Out-of-sample check of a frozen scale curve.

    Attributes:
        curve: The curve verified.
        n_paths: Verification paths.
        target: ``F*(t)``, shape (horizon + 1,).
        estimate: ``F_hat(t)``, the mean of ``1 - exp(-Lambda_n(t))``, same shape.
        standard_error: ``se_t``, same shape.
        mean_weights: Mean default weight ``E[S(t - 1) p(t)]``, same shape.
        relative_tolerance: 0.005.
        standard_errors: 3.
    """

    curve: ScaleCurve
    n_paths: int
    target: FloatArray
    estimate: FloatArray
    standard_error: FloatArray
    mean_weights: FloatArray
    relative_tolerance: float = VERIFICATION_RELATIVE_TOLERANCE
    standard_errors: float = VERIFICATION_STANDARD_ERRORS

    @property
    def gap(self) -> FloatArray:
        """``F_hat(t) - F*(t)``."""
        gap: FloatArray = np.asarray(self.estimate) - np.asarray(self.target)
        return gap

    @property
    def bound(self) -> FloatArray:
        """``0.005 F*(t) + 3 se_t``."""
        bound: FloatArray = self.relative_tolerance * np.asarray(
            self.target
        ) + self.standard_errors * np.asarray(self.standard_error)
        return bound

    @property
    def passed(self) -> bool:
        """True when the gap is within the bound at every day from 1 to the horizon."""
        return bool(np.all(np.abs(self.gap[1:]) <= self.bound[1:]))

    @property
    def max_relative_gap(self) -> float:
        """Largest ``|gap| / F*`` over the days with a positive target; 0 if none."""
        target = np.asarray(self.target)[1:]
        positive = target > 0.0
        if not np.any(positive):
            return 0.0
        return float(np.max(np.abs(self.gap[1:][positive]) / target[positive]))

    @property
    def max_bound_ratio(self) -> float:
        """Largest ``|gap| / bound`` over days with a positive bound; at most 1 when
        passed."""
        bound = self.bound[1:]
        positive = bound > 0.0
        if not np.any(positive):
            return 0.0
        return float(np.max(np.abs(self.gap[1:][positive]) / bound[positive]))

    @property
    def horizon_mean(self) -> float:
        """Mean horizon default probability ``E[F_n]``."""
        return float(np.asarray(self.estimate)[-1])

    @property
    def horizon_standard_deviation(self) -> float:
        """Cross-path standard deviation of the horizon default probability."""
        return float(np.asarray(self.standard_error)[-1]) * math.sqrt(self.n_paths)


class CurveAccumulator:
    """Accumulates, batch by batch, the verification moments of one frozen curve."""

    def __init__(self, curve: ScaleCurve, timeline: CounterpartyTimeline) -> None:
        self.curve = curve
        self.timeline = timeline
        width = curve.horizon + 1
        self._probability = MomentAccumulator(width)
        self._weights = MomentAccumulator(width)

    def extend(self, other: CurveAccumulator) -> None:
        """Append the batches of another accumulator of the same curve after this one's.

        Raises:
            CounterpartyError: If the curves differ.
        """
        same = (
            other.curve.law == self.curve.law
            and other.curve.regime == self.curve.regime
            and other.curve.annual_intensity == self.curve.annual_intensity
            and other.curve.beta == self.curve.beta
            and other.curve.calibration_set == self.curve.calibration_set
            and np.array_equal(np.asarray(other.curve.scale), np.asarray(self.curve.scale))
        )
        if not same:
            raise CounterpartyError("accumulators of different curves")
        self._probability.extend(other._probability)
        self._weights.extend(other._weights)

    def add(self, distress: DistressIndex) -> FloatArray:
        """Add a batch of verification paths; returns their horizon default
        probabilities ``F_n``, shape (paths,).

        Raises:
            CounterpartyError: If the distress index does not match the curve.
        """
        paths = intensity_paths(_ACCOUNTING_DEALER, self.curve, distress, self.timeline)
        probability = cumulative_default_probability(paths)
        self._probability.add(probability)
        self._weights.add(paths.default_weights())
        horizon: FloatArray = probability[:, -1]
        return horizon

    def result(self) -> VerificationResult:
        """Verification of the curve on every path added.

        Raises:
            CounterpartyError: If nothing was added.
        """
        n = self._probability.count
        target = self.timeline.target_cumulative_probability(self.curve.annual_intensity)
        return VerificationResult(
            curve=self.curve,
            n_paths=n,
            target=target[: self.curve.horizon + 1],
            estimate=self._probability.mean(),
            standard_error=self._probability.standard_error(),
            mean_weights=self._weights.mean(),
        )


def batches(distress: DistressIndex, batch_paths: int) -> Iterator[DistressIndex]:
    """The rows of a distress index in consecutive batches of ``batch_paths`` paths."""
    if isinstance(batch_paths, bool) or not isinstance(batch_paths, int) or batch_paths < 1:
        raise CounterpartyError("a batch holds a positive number of paths")
    values = np.asarray(distress.values)
    ids = np.asarray(distress.path_ids)
    for start in range(0, ids.shape[0], batch_paths):
        stop = min(start + batch_paths, ids.shape[0])
        yield DistressIndex(
            law=distress.law,
            regime=distress.regime,
            path_ids=ids[start:stop],
            values=values[start:stop],
            table_ks_distance=distress.table_ks_distance,
            clipped_share=distress.clipped_share,
        )


def verify_scale_curve(
    curve: ScaleCurve,
    distress: DistressIndex,
    timeline: CounterpartyTimeline,
    *,
    batch_paths: int = VERIFICATION_BATCH_PATHS,
) -> VerificationResult:
    """Out-of-sample verification of a frozen curve on the distress index of an
    independent set of paths.

    Raises:
        CounterpartyError: If the distress index does not match the curve.
    """
    accumulator = CurveAccumulator(curve, timeline)
    for batch in batches(distress, batch_paths):
        accumulator.add(batch)
    return accumulator.result()
