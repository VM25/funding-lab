"""Geometry of the reverse-stress search: whitened shock coordinates, search directions,
their angular resolution and the cones sampled for verification.

**Shock coordinates and severity.** A market shock is a total move ``delta`` in the three
rate factors and equity (the coordinates of ``SHOCK_COORDINATES``). Under a ramp of ``r``
business days its severity is the Mahalanobis distance

    d = sqrt(delta' (r Sigma)^{-1} delta),

with ``Sigma`` the full-sample daily covariance of the three factors and the equity
innovation. The search works in whitened coordinates ``u = S^{-1} delta``, where ``S`` is
the symmetric square root of ``r Sigma``; there the severity of a shock is ``|u|`` and the
domain is the ball ``|u| <= radius``.

**Directions.** The searched directions are unit vectors of the whitened space: the points
of a scrambled Sobol sequence of dimension four mapped to the sphere through the standard
normal quantile, then the eight coordinate axes (both signs) and the sixteen main diagonals
of the unit cube, ``(+-1, +-1, +-1, +-1) / 2``. The Sobol scrambling draws from the keyed
reverse-stress direction stream, so every search uses the same directions. Two sets are
used: 256 and 1,024 Sobol directions, each with the axes and diagonals; the scramble does not
depend on the number of points, so the 256 Sobol directions are the first 256 of the 1,024.

**Angular resolution.** For a direction set, the angle from a uniformly random direction to
the nearest searched one is measured on independent random directions; its upper quantile
(the 99th percentile) is the angular resolution ``theta``. If a failure region is the
half-space beyond a supporting hyperplane at distance ``d``, a searched direction within
``theta`` of the closest point meets it at most at ``d / cos(theta)``, so a least severity
can be overstated by up to ``d (1 / cos(theta) - 1)``; the bound holds for the stated share of
directions and assumes a locally flat boundary.

**Measured sets.** ``measured_direction_set`` returns a set together with its measured
angular resolution and the implied relative overstatement ``1 / cos(theta) - 1``; it is
computed once per set and process and shared by every search that uses the set.

**Verification cones.** Points are drawn uniformly on the cap of the unit sphere within a
half-angle of an axis: the polar angle has density proportional to ``sin(phi)^2`` on the
three-sphere and is drawn by inverting its distribution function; the azimuth is uniform on
the two-sphere orthogonal to the axis.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.special import ndtri
from scipy.stats import qmc

from marginbound.market.streams import ROOT_SEED
from marginbound.stress.cells import (
    REVERSE_DIRECTIONS,
    SHOCK_COORDINATES,
    reverse_generator,
)

FloatArray = npt.NDArray[np.float64]

DIMENSION: Final = len(SHOCK_COORDINATES)
"""Dimension of the shock space: three rate factors and equity."""
SOBOL_LOG2_COUNT: Final = 10
SOBOL_DIRECTIONS: Final = 1 << SOBOL_LOG2_COUNT
"""Scrambled Sobol directions of the larger search set: 1,024."""
SOBOL_SET_SIZES: Final = (256, 1024)
"""Scrambled Sobol directions of the two search sets."""
MAX_SOBOL_LOG2_COUNT: Final = 16
"""Largest base-2 logarithm of a Sobol direction count accepted for a search set."""
SOBOL_BITS: Final = 32
"""Binary digits of each scrambled Sobol coordinate."""
AXIS_DIRECTIONS: Final = 2 * DIMENSION
"""Coordinate axes, both signs: 8."""
DIAGONAL_DIRECTIONS: Final = 1 << DIMENSION
"""Main diagonals of the unit cube, both signs: 16."""
ANGULAR_QUANTILE: Final = 0.99
"""Quantile of the nearest-direction angle that defines the angular resolution."""
ANGULAR_SAMPLES: Final = 200_000
"""Random directions on which the angular resolution is measured."""
RESOLUTION_LABEL: Final = "resolution"
"""Label of the direction stream from which the random directions of the angular
resolution are drawn; the search directions use the label ``all``."""
DIRECTIONS_LABEL: Final = "all"
"""Label of the direction stream shared by every search."""
_ANGLE_CHUNK: Final = 8_192
_CAP_BISECTIONS: Final = 64


class DirectionError(ValueError):
    """Raised for an invalid covariance, direction set, angle or sample size."""


class DirectionKind(StrEnum):
    """Origin of a searched direction."""

    SOBOL = "sobol"
    AXIS = "axis"
    DIAGONAL = "diagonal"


def _unit_rows(array: FloatArray) -> FloatArray:
    norms = np.linalg.norm(array, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise DirectionError("a direction has a finite non-zero length")
    unit: FloatArray = array / norms[:, None]
    return unit


def scrambled_sobol(
    generator: np.random.Generator, log2_count: int = SOBOL_LOG2_COUNT
) -> FloatArray:
    """The first ``2**log2_count`` points of the Sobol sequence of dimension four in
    ``SOBOL_BITS``-digit binary arithmetic, scrambled by a random linear matrix scramble and
    a random digital shift, as centred points ``(x + 1/2) / 2**SOBOL_BITS`` in (0, 1).

    For each coordinate in turn, ``generator`` draws a ``SOBOL_BITS`` x ``SOBOL_BITS``
    matrix of random bits, of which the strict lower triangle with a unit diagonal is the
    scrambling matrix ``L`` (applied to the digit vector, most significant digit first),
    then ``SOBOL_BITS`` random bits of the shift. A scrambled net remains a net.

    Raises:
        DirectionError: If ``log2_count`` is negative or exceeds ``SOBOL_BITS``.
    """
    if isinstance(log2_count, bool) or not isinstance(log2_count, int):
        raise DirectionError(f"log2_count is an integer, got {log2_count!r}")
    if not 0 <= log2_count <= SOBOL_BITS:
        raise DirectionError(f"log2_count lies in [0, {SOBOL_BITS}], got {log2_count}")
    sampler = qmc.Sobol(d=DIMENSION, scramble=False, bits=SOBOL_BITS)
    plain = np.asarray(sampler.random_base2(m=log2_count), dtype=np.float64)
    digits = np.rint(plain * float(1 << SOBOL_BITS)).astype(np.uint64)
    weights = np.array([1 << (SOBOL_BITS - 1 - row) for row in range(SOBOL_BITS)], dtype=np.uint64)
    scrambled = np.zeros_like(digits)
    for column in range(DIMENSION):
        bits = generator.integers(0, 2, size=(SOBOL_BITS, SOBOL_BITS), dtype=np.uint64)
        matrix = np.tril(bits, k=-1) + np.eye(SOBOL_BITS, dtype=np.uint64)
        shift = generator.integers(0, 2, size=SOBOL_BITS, dtype=np.uint64)
        masks = matrix @ weights
        value = np.zeros(digits.shape[0], dtype=np.uint64)
        for row in range(SOBOL_BITS):
            parity = np.bitwise_count(digits[:, column] & masks[row]).astype(np.uint64) & np.uint64(
                1
            )
            value |= (parity ^ shift[row]) << np.uint64(SOBOL_BITS - 1 - row)
        scrambled[:, column] = value
    points: FloatArray = (scrambled.astype(np.float64) + 0.5) / float(1 << SOBOL_BITS)
    return points


def sobol_directions(
    generator: np.random.Generator, log2_count: int = SOBOL_LOG2_COUNT
) -> FloatArray:
    """``2**log2_count`` unit directions from a scrambled Sobol sequence of dimension four
    (``scrambled_sobol``): each point mapped coordinate-wise through the standard normal
    quantile, then scaled to unit length.

    Raises:
        DirectionError: If ``log2_count`` is invalid.
    """
    points = scrambled_sobol(generator, log2_count)
    normal: FloatArray = np.asarray(ndtri(points), dtype=np.float64)
    return _unit_rows(normal)


def axis_directions() -> FloatArray:
    """The coordinate axes with both signs: ``+e_1, -e_1, ..., +e_4, -e_4``."""
    rows = []
    for index in range(DIMENSION):
        for sign in (1.0, -1.0):
            row = np.zeros(DIMENSION)
            row[index] = sign
            rows.append(row)
    return np.array(rows, dtype=np.float64)


def diagonal_directions() -> FloatArray:
    """The main diagonals of the unit cube with both signs, ``(+-1, +-1, +-1, +-1) / 2``, in
    lexicographic order of the signs (plus before minus)."""
    rows = [
        np.array(signs, dtype=np.float64)
        for signs in itertools.product((1.0, -1.0), repeat=DIMENSION)
    ]
    return np.array(rows, dtype=np.float64) / math.sqrt(DIMENSION)


@dataclass(frozen=True, slots=True)
class DirectionSet:
    """The directions of a search, unit vectors of the whitened shock space.

    Attributes:
        vectors: Unit directions, shape (count, 4), read-only.
        kinds: Origin of each direction.
    """

    vectors: FloatArray
    kinds: tuple[DirectionKind, ...]
    _digest: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        vectors = np.array(self.vectors, dtype=np.float64, copy=True)
        if vectors.ndim != 2 or vectors.shape[1] != DIMENSION or vectors.shape[0] == 0:
            raise DirectionError(f"directions have shape (count, {DIMENSION})")
        if len(self.kinds) != vectors.shape[0]:
            raise DirectionError("one kind per direction")
        if not np.all(np.isfinite(vectors)) or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1.0, rtol=0.0, atol=1e-12
        ):
            raise DirectionError("directions are finite unit vectors")
        vectors.setflags(write=False)
        object.__setattr__(self, "vectors", vectors)
        object.__setattr__(self, "kinds", tuple(DirectionKind(kind) for kind in self.kinds))
        digest = hashlib.sha256(np.ascontiguousarray(vectors, dtype="<f8").tobytes()).hexdigest()
        object.__setattr__(self, "_digest", digest)

    @property
    def count(self) -> int:
        """Number of directions."""
        return int(self.vectors.shape[0])

    @property
    def digest(self) -> str:
        """SHA-256 digest of the little-endian bytes of the vectors."""
        return self._digest

    def count_of(self, kind: DirectionKind) -> int:
        """Number of directions of one kind."""
        return sum(1 for item in self.kinds if item is kind)


def _sobol_log2(sobol_count: int) -> int:
    if isinstance(sobol_count, bool) or not isinstance(sobol_count, int) or sobol_count < 1:
        raise DirectionError(f"a Sobol direction count is a positive integer, got {sobol_count!r}")
    log2 = sobol_count.bit_length() - 1
    if sobol_count != 1 << log2 or log2 > MAX_SOBOL_LOG2_COUNT:
        raise DirectionError(
            f"a Sobol direction count is a power of two up to 2**{MAX_SOBOL_LOG2_COUNT}, "
            f"got {sobol_count}"
        )
    return log2


def direction_set_name(sobol_count: int) -> str:
    """Name of the search set with ``sobol_count`` Sobol directions, axes and diagonals."""
    _sobol_log2(sobol_count)
    return f"sobol{sobol_count}_axes_diagonals"


def search_directions(
    sobol_count: int = SOBOL_DIRECTIONS, *, root_seed: int = ROOT_SEED
) -> DirectionSet:
    """The directions of a reverse-stress search: ``sobol_count`` scrambled Sobol directions
    drawn on the shared direction stream (a power of two; 256 or 1,024 in the study), then
    the 8 axes and the 16 main diagonals.

    Raises:
        DirectionError: If ``sobol_count`` is not a power of two in range.
    """
    log2 = _sobol_log2(sobol_count)
    generator = reverse_generator(REVERSE_DIRECTIONS, DIRECTIONS_LABEL, 0, root_seed=root_seed)
    sobol = sobol_directions(generator, log2)
    axes = axis_directions()
    diagonals = diagonal_directions()
    kinds = (
        (DirectionKind.SOBOL,) * sobol.shape[0]
        + (DirectionKind.AXIS,) * axes.shape[0]
        + (DirectionKind.DIAGONAL,) * diagonals.shape[0]
    )
    return DirectionSet(np.vstack([sobol, axes, diagonals]), kinds)


def random_directions(generator: np.random.Generator, count: int) -> FloatArray:
    """``count`` directions uniform on the unit three-sphere: normalised standard normal
    vectors drawn row by row.

    Raises:
        DirectionError: If ``count`` is not positive.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise DirectionError(f"count is a positive integer, got {count!r}")
    return _unit_rows(generator.standard_normal((count, DIMENSION)))


def nearest_angles(directions: DirectionSet, points: FloatArray) -> FloatArray:
    """Angle in radians from each unit row of ``points`` to the nearest direction of the
    set.

    Raises:
        DirectionError: If ``points`` are not unit vectors of dimension four.
    """
    rows = np.asarray(points, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != DIMENSION:
        raise DirectionError(f"points have shape (count, {DIMENSION})")
    angles = np.empty(rows.shape[0], dtype=np.float64)
    vectors = directions.vectors
    for start in range(0, rows.shape[0], _ANGLE_CHUNK):
        block = rows[start : start + _ANGLE_CHUNK]
        cosine = np.clip(np.max(block @ vectors.T, axis=1), -1.0, 1.0)
        angles[start : start + block.shape[0]] = np.arccos(cosine)
    return angles


@dataclass(frozen=True, slots=True)
class AngularResolution:
    """Measured angular resolution of a direction set.

    Attributes:
        angle: Quantile of the nearest-direction angle, radians.
        quantile: Quantile level (0.99).
        samples: Random directions measured.
        mean_angle: Mean nearest-direction angle, radians.
        max_angle: Largest nearest-direction angle among the samples, radians.
    """

    angle: float
    quantile: float
    samples: int
    mean_angle: float
    max_angle: float

    def __post_init__(self) -> None:
        if not (0.0 < self.angle < math.pi / 2.0):
            raise DirectionError(f"the angular resolution lies in (0, pi/2), got {self.angle}")
        if not (0.0 < self.quantile < 1.0):
            raise DirectionError("the quantile level lies in (0, 1)")

    def overstatement_bound(self, severity: float) -> float:
        """How much a least severity ``severity`` can be overstated when the failure
        boundary is locally flat: ``d (1 / cos(theta) - 1)``."""
        return overstatement_bound(severity, self.angle)


def overstatement_bound(severity: float, angle: float) -> float:
    """``d (1 / cos(theta) - 1)``: the largest overstatement of a least severity ``d`` by a
    searched direction at angle ``theta`` from the closest point of a half-space.

    Raises:
        DirectionError: If the severity is negative or the angle is outside [0, pi/2).
    """
    if not (math.isfinite(severity) and severity >= 0.0):
        raise DirectionError(f"a severity is finite and non-negative, got {severity!r}")
    if not (0.0 <= angle < math.pi / 2.0):
        raise DirectionError(f"the angle lies in [0, pi/2), got {angle!r}")
    return severity * (1.0 / math.cos(angle) - 1.0)


def angular_resolution(
    directions: DirectionSet,
    *,
    samples: int = ANGULAR_SAMPLES,
    quantile: float = ANGULAR_QUANTILE,
    root_seed: int = ROOT_SEED,
) -> AngularResolution:
    """The angular resolution of a direction set: the ``quantile`` of the angle from a
    uniformly random direction to the nearest direction of the set, measured on ``samples``
    random directions of the reverse-stress direction stream (label ``resolution``).

    Raises:
        DirectionError: If ``samples`` is not positive or ``quantile`` is outside (0, 1).
    """
    if not (0.0 < quantile < 1.0):
        raise DirectionError(f"the quantile level lies in (0, 1), got {quantile!r}")
    generator = reverse_generator(REVERSE_DIRECTIONS, RESOLUTION_LABEL, 0, root_seed=root_seed)
    angles = nearest_angles(directions, random_directions(generator, samples))
    return AngularResolution(
        angle=float(np.quantile(angles, quantile)),
        quantile=float(quantile),
        samples=int(samples),
        mean_angle=float(np.mean(angles)),
        max_angle=float(np.max(angles)),
    )


@dataclass(frozen=True, slots=True)
class MeasuredDirectionSet:
    """A search set with its measured angular resolution.

    Attributes:
        sobol_count: Scrambled Sobol directions of the set.
        directions: The searched directions: Sobol, then axes, then diagonals.
        resolution: Measured angular resolution of the set.
    """

    sobol_count: int
    directions: DirectionSet
    resolution: AngularResolution

    def __post_init__(self) -> None:
        _sobol_log2(self.sobol_count)
        if self.directions.count_of(DirectionKind.SOBOL) != self.sobol_count:
            raise DirectionError("the set holds the stated number of Sobol directions")

    @property
    def name(self) -> str:
        """Name of the set, for example ``sobol256_axes_diagonals``."""
        return direction_set_name(self.sobol_count)

    @property
    def overstatement_fraction(self) -> float:
        """Relative overstatement implied by the angular resolution, ``1 / cos(theta) - 1``:
        the bound on overstatement as a share of the severity."""
        return overstatement_bound(1.0, self.resolution.angle)

    def overstatement_bound(self, severity: float) -> float:
        """Bound on the overstatement of a severity at the angular resolution."""
        return self.resolution.overstatement_bound(severity)


@functools.cache
def _measured(sobol_count: int, root_seed: int, samples: int) -> MeasuredDirectionSet:
    directions = search_directions(sobol_count, root_seed=root_seed)
    resolution = angular_resolution(directions, samples=samples, root_seed=root_seed)
    return MeasuredDirectionSet(sobol_count, directions, resolution)


def measured_direction_set(
    sobol_count: int = SOBOL_DIRECTIONS,
    *,
    root_seed: int = ROOT_SEED,
    samples: int = ANGULAR_SAMPLES,
) -> MeasuredDirectionSet:
    """The search set with ``sobol_count`` Sobol directions and its angular resolution,
    measured on ``samples`` random directions; computed once per process and argument set.

    Raises:
        DirectionError: If an argument is invalid.
    """
    _sobol_log2(sobol_count)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise DirectionError(f"samples is a positive integer, got {samples!r}")
    return _measured(sobol_count, int(root_seed), samples)


def tangent_basis(axis: FloatArray) -> FloatArray:
    """Three orthonormal vectors orthogonal to a unit vector, shape (3, 4): the last three
    columns of the Householder reflection that maps the first coordinate axis to ``axis``
    (or to ``-axis``).

    Raises:
        DirectionError: If ``axis`` is not a unit vector of dimension four.
    """
    v = np.asarray(axis, dtype=np.float64)
    if v.shape != (DIMENSION,) or not math.isclose(float(np.linalg.norm(v)), 1.0, abs_tol=1e-12):
        raise DirectionError("the axis is a unit vector of dimension four")
    first = np.zeros(DIMENSION)
    first[0] = 1.0
    w = first - v if v[0] <= 0.0 else first + v
    reflection = np.eye(DIMENSION) - 2.0 * np.outer(w, w) / float(w @ w)
    basis: FloatArray = np.ascontiguousarray(reflection[:, 1:].T)
    return basis


def _cap_cdf(phi: FloatArray, half_angle: float) -> FloatArray:
    norm = half_angle - math.sin(half_angle) * math.cos(half_angle)
    value: FloatArray = (phi - np.sin(phi) * np.cos(phi)) / norm
    return value


def cap_polar_angles(uniforms: FloatArray, half_angle: float) -> FloatArray:
    """Polar angles of points uniform on a cap of the three-sphere of half-angle
    ``half_angle``: the inverse of ``F(phi) = (phi - sin phi cos phi) / (theta - sin theta
    cos theta)`` at each uniform, by bisection to the floating-point limit.

    Raises:
        DirectionError: If the half-angle is outside (0, pi/2) or a uniform outside [0, 1].
    """
    if not (0.0 < half_angle < math.pi / 2.0):
        raise DirectionError(f"the half-angle lies in (0, pi/2), got {half_angle!r}")
    u = np.asarray(uniforms, dtype=np.float64)
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise DirectionError("uniforms lie in [0, 1]")
    low = np.zeros_like(u)
    high = np.full_like(u, half_angle)
    for _ in range(_CAP_BISECTIONS):
        middle = 0.5 * (low + high)
        below = _cap_cdf(middle, half_angle) < u
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    angles: FloatArray = 0.5 * (low + high)
    return angles


def cap_directions(
    axis: FloatArray, half_angle: float, count: int, generator: np.random.Generator
) -> FloatArray:
    """``count`` unit directions uniform on the cap of half-angle ``half_angle`` around a
    unit ``axis``. Point ``i`` draws one uniform for its polar angle, then three standard
    normals for its azimuth, in that order, before point ``i + 1``.

    Raises:
        DirectionError: If an input is invalid.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise DirectionError(f"count is a positive integer, got {count!r}")
    v = np.asarray(axis, dtype=np.float64)
    basis = tangent_basis(v)
    rows = np.empty((count, DIMENSION), dtype=np.float64)
    for index in range(count):
        uniform = np.array([generator.random()])
        phi = float(cap_polar_angles(uniform, half_angle)[0])
        normal = generator.standard_normal(DIMENSION - 1)
        length = float(np.linalg.norm(normal))
        if length == 0.0:
            raise DirectionError("a zero azimuth draw")
        tangent = (normal / length) @ basis
        rows[index] = math.cos(phi) * v + math.sin(phi) * tangent
    return _unit_rows(rows)


def angle_between(first: FloatArray, second: FloatArray) -> float:
    """Angle in radians between two non-zero vectors.

    Raises:
        DirectionError: If either vector is zero.
    """
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    norms = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    if norms == 0.0:
        raise DirectionError("an angle needs two non-zero vectors")
    return math.acos(max(-1.0, min(1.0, float(a @ b) / norms)))


@dataclass(frozen=True, slots=True)
class Whitening:
    """The whitened coordinates of a ramp length: ``delta = S u`` with ``S`` the symmetric
    square root of ``ramp_days * covariance``.

    Attributes:
        covariance: Full-sample daily covariance of the three rate factors and the equity
            innovation, 4 x 4, read-only.
        ramp_days: Ramp length ``r``, business days.
        root: ``S``, read-only.
        inverse_root: ``S^{-1}``, read-only.
    """

    covariance: FloatArray
    ramp_days: int
    root: FloatArray = field(init=False)
    inverse_root: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        sigma = np.array(self.covariance, dtype=np.float64, copy=True)
        if sigma.shape != (DIMENSION, DIMENSION) or not np.all(np.isfinite(sigma)):
            raise DirectionError(f"the covariance is a finite {DIMENSION} x {DIMENSION} matrix")
        if not np.array_equal(sigma, sigma.T):
            sigma = 0.5 * (sigma + sigma.T)
        if (
            isinstance(self.ramp_days, bool)
            or not isinstance(self.ramp_days, int)
            or self.ramp_days < 1
        ):
            raise DirectionError(f"the ramp is a positive number of days, got {self.ramp_days!r}")
        values, vectors = np.linalg.eigh(self.ramp_days * sigma)
        if not np.all(values > 0.0):
            raise DirectionError("the covariance is positive definite")
        root = (vectors * np.sqrt(values)) @ vectors.T
        inverse = (vectors / np.sqrt(values)) @ vectors.T
        for array in (sigma, root, inverse):
            array.setflags(write=False)
        object.__setattr__(self, "covariance", sigma)
        object.__setattr__(self, "root", root)
        object.__setattr__(self, "inverse_root", inverse)

    def moves(self, whitened: FloatArray) -> FloatArray:
        """Total moves ``S u`` of whitened points, shape (..., 4)."""
        points = np.asarray(whitened, dtype=np.float64)
        result: FloatArray = points @ self.root.T
        return result

    def whitened(self, moves: FloatArray) -> FloatArray:
        """Whitened points ``S^{-1} delta`` of total moves, shape (..., 4)."""
        points = np.asarray(moves, dtype=np.float64)
        result: FloatArray = points @ self.inverse_root.T
        return result

    def severity(self, moves: FloatArray) -> float:
        """Severity ``sqrt(delta' (r Sigma)^{-1} delta)`` of one total move."""
        return float(np.linalg.norm(self.whitened(np.asarray(moves, dtype=np.float64))))


__all__ = [
    "ANGULAR_QUANTILE",
    "ANGULAR_SAMPLES",
    "AXIS_DIRECTIONS",
    "DIAGONAL_DIRECTIONS",
    "DIMENSION",
    "DIRECTIONS_LABEL",
    "MAX_SOBOL_LOG2_COUNT",
    "RESOLUTION_LABEL",
    "SOBOL_BITS",
    "SOBOL_DIRECTIONS",
    "SOBOL_LOG2_COUNT",
    "SOBOL_SET_SIZES",
    "AngularResolution",
    "DirectionError",
    "DirectionKind",
    "DirectionSet",
    "MeasuredDirectionSet",
    "Whitening",
    "angle_between",
    "angular_resolution",
    "axis_directions",
    "cap_directions",
    "cap_polar_angles",
    "diagonal_directions",
    "direction_set_name",
    "measured_direction_set",
    "nearest_angles",
    "overstatement_bound",
    "random_directions",
    "scrambled_sobol",
    "search_directions",
    "sobol_directions",
    "tangent_basis",
]
