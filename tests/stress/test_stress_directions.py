"""Geometry of the reverse-stress search: directions, angular resolution, cones and the
whitened coordinates."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import qmc

from marginbound.stress.cells import REVERSE_DIRECTIONS, reverse_generator
from marginbound.stress.directions import (
    AXIS_DIRECTIONS,
    DIAGONAL_DIRECTIONS,
    SOBOL_DIRECTIONS,
    DirectionError,
    DirectionKind,
    MeasuredDirectionSet,
    Whitening,
    angle_between,
    angular_resolution,
    axis_directions,
    cap_directions,
    cap_polar_angles,
    diagonal_directions,
    direction_set_name,
    measured_direction_set,
    nearest_angles,
    overstatement_bound,
    scrambled_sobol,
    search_directions,
    tangent_basis,
)

SPECIFIED_ANGULAR_RESOLUTION = 0.25
"""Angular resolution stated for the 1,024-direction set, radians; measured to within
0.01."""
STATED_SMALL_SET_RESOLUTION = 0.39
"""Angular resolution stated, approximately, for the 256-direction set, radians."""


def test_search_directions_are_sobol_axes_and_diagonals() -> None:
    directions = search_directions()
    assert directions.count == SOBOL_DIRECTIONS + AXIS_DIRECTIONS + DIAGONAL_DIRECTIONS == 1048
    assert directions.count_of(DirectionKind.SOBOL) == 1024
    assert directions.count_of(DirectionKind.AXIS) == 8
    assert directions.count_of(DirectionKind.DIAGONAL) == 16
    np.testing.assert_allclose(np.linalg.norm(directions.vectors, axis=1), 1.0, atol=1e-15)
    np.testing.assert_array_equal(directions.vectors[1024:1032], axis_directions())
    np.testing.assert_array_equal(directions.vectors[1032:], diagonal_directions())
    assert len({tuple(row) for row in directions.vectors.round(12)}) == 1048
    again = search_directions()
    assert again.digest == directions.digest
    assert not directions.vectors.flags.writeable


def _boxes(points: np.ndarray, columns: list[int], cells: int) -> int:
    return len({tuple(row) for row in (points[:, columns] * cells).astype(int)})


def test_scrambled_sobol_is_a_net_and_depends_on_the_stream() -> None:
    points = scrambled_sobol(reverse_generator(REVERSE_DIRECTIONS, "all", 0))
    assert points.shape == (1024, 4)
    assert np.all((points > 0.0) & (points < 1.0))
    plain = qmc.Sobol(d=4, scramble=False).random_base2(m=10) + 0.5 / 2**32
    # Each coordinate: one point per interval of 1/1024.
    for column in range(4):
        assert _boxes(points, [column], 1024) == 1024
    # The first two coordinates are a (0, 2)-sequence: one point per 32 x 32 box.
    assert _boxes(points, [0, 1], 32) == 1024
    # The scramble preserves the equidistribution of every two-dimensional projection.
    for first in range(4):
        for second in range(first + 1, 4):
            for cells in (4, 8, 16, 32):
                assert _boxes(points, [first, second], cells) == _boxes(
                    plain, [first, second], cells
                )
    other = scrambled_sobol(reverse_generator(REVERSE_DIRECTIONS, "all", 1))
    assert not np.array_equal(points, other)


def test_axes_and_diagonals() -> None:
    axes = axis_directions()
    assert axes.shape == (8, 4)
    np.testing.assert_array_equal(axes[0], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(axes[1], [-1.0, 0.0, 0.0, 0.0])
    diagonals = diagonal_directions()
    assert diagonals.shape == (16, 4)
    np.testing.assert_array_equal(np.abs(diagonals), 0.5)
    np.testing.assert_array_equal(diagonals[0], [0.5, 0.5, 0.5, 0.5])


def test_angular_resolution_of_the_search_directions() -> None:
    directions = search_directions()
    measured = angular_resolution(directions)
    assert measured.quantile == 0.99
    assert measured.samples == 200_000
    assert abs(measured.angle - SPECIFIED_ANGULAR_RESOLUTION) <= 0.01
    assert measured.mean_angle < measured.angle < measured.max_angle
    assert angular_resolution(directions) == measured
    # A smaller sample measures the same resolution to within its sampling error.
    assert angular_resolution(directions, samples=20_000).angle == pytest.approx(
        measured.angle, abs=0.01
    )


def test_nearest_angles_are_exact_on_searched_directions() -> None:
    directions = search_directions()
    angles = nearest_angles(directions, directions.vectors[:50])
    # arccos near 1 resolves angles only to about sqrt(2 * 2**-53), 2e-8.
    np.testing.assert_allclose(angles, 0.0, atol=1e-7)
    halfway = directions.vectors[1024] + directions.vectors[1026]
    halfway /= np.linalg.norm(halfway)
    assert nearest_angles(directions, halfway[None, :])[0] <= math.pi / 4.0 + 1e-12


def test_overstatement_bound() -> None:
    assert overstatement_bound(4.0, 0.25) == pytest.approx(4.0 * (1.0 / math.cos(0.25) - 1.0))
    assert overstatement_bound(0.0, 0.25) == 0.0
    with pytest.raises(DirectionError):
        overstatement_bound(-1.0, 0.25)
    with pytest.raises(DirectionError):
        overstatement_bound(1.0, math.pi / 2.0)


def test_tangent_basis_is_orthonormal_and_orthogonal() -> None:
    generator = np.random.default_rng(7)
    for _ in range(20):
        axis = generator.standard_normal(4)
        axis /= np.linalg.norm(axis)
        basis = tangent_basis(axis)
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(basis @ axis, 0.0, atol=1e-14)
    for axis in axis_directions():
        basis = tangent_basis(axis)
        np.testing.assert_allclose(basis @ axis, 0.0, atol=1e-15)


def test_cap_directions_are_uniform_on_the_cap() -> None:
    axis = search_directions().vectors[3]
    half_angle = 0.25
    points = cap_directions(axis, half_angle, 4000, np.random.default_rng(11))
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1.0, atol=1e-14)
    polar = np.arccos(np.clip(points @ axis, -1.0, 1.0))
    assert polar.max() <= half_angle + 1e-12
    # Distribution of the polar angle against F(phi) = (phi - sin phi cos phi) / norm:
    # Kolmogorov distance at 1% for 4000 draws is about 0.026.
    ordered = np.sort(polar)
    norm = half_angle - math.sin(half_angle) * math.cos(half_angle)
    expected = (ordered - np.sin(ordered) * np.cos(ordered)) / norm
    empirical = np.arange(1, ordered.size + 1) / ordered.size
    assert np.max(np.abs(empirical - expected)) < 0.026
    # The azimuth has no preferred direction: the mean tangent component vanishes.
    tangent = points - np.outer(points @ axis, axis)
    assert np.linalg.norm(tangent.mean(axis=0)) < 0.01
    # The draws are a function of the generator alone.
    again = cap_directions(axis, half_angle, 4000, np.random.default_rng(11))
    np.testing.assert_array_equal(points, again)


def test_cap_polar_angles_invert_the_distribution() -> None:
    uniforms = np.linspace(0.0, 1.0, 11)
    angles = cap_polar_angles(uniforms, 0.3)
    norm = 0.3 - math.sin(0.3) * math.cos(0.3)
    recovered = (angles - np.sin(angles) * np.cos(angles)) / norm
    np.testing.assert_allclose(recovered, uniforms, atol=1e-14)
    with pytest.raises(DirectionError):
        cap_polar_angles(uniforms, 2.0)


def test_whitening_gives_mahalanobis_severity() -> None:
    covariance = np.array(
        [
            [1.0, 0.0, 0.0, 1.3e-3],
            [0.0, 1.0, 0.0, -1.0e-4],
            [0.0, 0.0, 1.0, -4.8e-4],
            [1.3e-3, -1.0e-4, -4.8e-4, 1.6e-4],
        ]
    )
    for ramp in (1, 5):
        whitening = Whitening(covariance, ramp)
        np.testing.assert_allclose(whitening.root, whitening.root.T, atol=0.0)
        np.testing.assert_allclose(
            whitening.root @ whitening.root, ramp * covariance, rtol=1e-12, atol=1e-12
        )
        generator = np.random.default_rng(ramp)
        for _ in range(10):
            moves = generator.standard_normal(4) * np.sqrt(np.diag(covariance))
            direct = math.sqrt(moves @ np.linalg.solve(ramp * covariance, moves))
            assert whitening.severity(moves) == pytest.approx(direct, rel=1e-12)
            u = whitening.whitened(moves)
            np.testing.assert_allclose(whitening.moves(u), moves, rtol=1e-12, atol=1e-16)
    with pytest.raises(DirectionError):
        Whitening(np.diag([1.0, 1.0, 1.0, 0.0]), 1)
    with pytest.raises(DirectionError):
        Whitening(np.eye(4), 0)


def test_angle_between() -> None:
    assert angle_between(np.array([1.0, 0, 0, 0]), np.array([0.0, 2, 0, 0])) == pytest.approx(
        math.pi / 2.0
    )
    with pytest.raises(DirectionError):
        angle_between(np.zeros(4), np.ones(4))


def test_small_set_is_the_first_256_sobol_directions_with_axes_and_diagonals() -> None:
    small = search_directions(256)
    large = search_directions(1024)
    assert small.count == 280
    assert small.count_of(DirectionKind.SOBOL) == 256
    np.testing.assert_array_equal(small.vectors[:256], large.vectors[:256])
    np.testing.assert_array_equal(small.vectors[256:264], axis_directions())
    np.testing.assert_array_equal(small.vectors[264:], diagonal_directions())
    assert small.digest != large.digest
    for bad in (0, 300, 2**17, True):
        with pytest.raises(DirectionError):
            search_directions(bad)


def test_measured_sets_carry_their_resolution_and_overstatement() -> None:
    small = measured_direction_set(256)
    large = measured_direction_set(1024)
    assert isinstance(small, MeasuredDirectionSet)
    # Computed once per process and shared.
    assert measured_direction_set(256) is small
    assert small.name == direction_set_name(256) == "sobol256_axes_diagonals"
    assert large.name == "sobol1024_axes_diagonals"
    assert abs(large.resolution.angle - SPECIFIED_ANGULAR_RESOLUTION) <= 0.01
    assert abs(small.resolution.angle - STATED_SMALL_SET_RESOLUTION) <= 0.02
    assert small.resolution.angle > large.resolution.angle
    for measured in (small, large):
        angle = measured.resolution.angle
        assert measured.overstatement_fraction == pytest.approx(1.0 / math.cos(angle) - 1.0)
        assert measured.overstatement_bound(5.0) == pytest.approx(
            5.0 * measured.overstatement_fraction
        )
        assert measured.resolution == angular_resolution(measured.directions)
    with pytest.raises(DirectionError):
        MeasuredDirectionSet(256, large.directions, large.resolution)
