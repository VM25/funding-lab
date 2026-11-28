"""Positive-definiteness guard, regime windows and the as-of sensitivity."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from marginbound.calibration.asof import (
    AsOfError,
    as_of_state,
    interpolate_zero,
    sofr_spread,
    swap_dv01_per_bp,
)
from marginbound.calibration.covariance import (
    CovarianceError,
    Regime,
    check_positive_definite,
    innovation_covariance,
    regime_windows,
    rolling_variance,
)
from marginbound.data.sample import NODE_COLUMNS


def test_positive_definite_accepted() -> None:
    m = np.array([[2.0, 0.5], [0.5, 1.0]])
    assert check_positive_definite(m) == pytest.approx(np.linalg.eigvalsh(m)[0])


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[1.0, 1.0], [1.0, 1.0]]),
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.array([[1.0, 0.1], [0.0, 1.0]]),
        np.array([[1.0, np.nan], [np.nan, 1.0]]),
        np.zeros((2, 2)),
        np.ones((2, 3)),
    ],
)
def test_positive_definite_guard_rejects(matrix: np.ndarray) -> None:
    with pytest.raises(CovarianceError):
        check_positive_definite(matrix)


def test_collinear_innovations_rejected() -> None:
    rng = np.random.default_rng(1)
    a = rng.standard_normal((500, 2))
    x = np.column_stack([a, a[:, 0] + a[:, 1]])
    with pytest.raises(CovarianceError):
        innovation_covariance(x)


def test_regime_windows_find_planted_segments() -> None:
    rng = np.random.default_rng(3)
    values = rng.standard_normal(1000)
    values[600:850] *= 4.0
    values[100:350] *= 0.25
    dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(1000)]
    full, stressed, calm = regime_windows(values, dates, window=250)
    assert full.regime is Regime.FULL and full.stop_index == 1000
    assert stressed.start_index == 600 and stressed.end == dates[849]
    assert calm.start_index == 100 and calm.start == dates[100]
    assert stressed.series_variance == pytest.approx(np.var(values[600:850], ddof=1))


def test_rolling_variance() -> None:
    v = np.arange(10.0)
    out = rolling_variance(v, 4)
    assert out.shape == (7,)
    assert out[0] == pytest.approx(np.var(v[:4], ddof=1))


NODES = np.array([0.036, 0.0355, 0.035, 0.0347, 0.0352, 0.0371, 0.0394, 0.0426])


def test_swap_dv01_hand_computed() -> None:
    """DV01 = 60 * sum_i exp(-(z(i) - 0.0025) i) * 1e-4 with z(4) = (z(3) + z(5)) / 2."""
    z = {1: 0.035, 2: 0.0347, 3: 0.0352, 4: (0.0352 + 0.0371) / 2, 5: 0.0371}
    expected = 60 * sum(np.exp(-(z[i] - 0.0025) * i) for i in z) * 1e-4
    dv01, factors = swap_dv01_per_bp(NODES)
    assert dv01 == pytest.approx(expected, rel=1e-14)
    assert factors.shape == (5,)


def test_spread_and_interpolation() -> None:
    assert interpolate_zero(NODES, 4.0) == pytest.approx((0.0352 + 0.0371) / 2)
    assert interpolate_zero(NODES, 20.0) == pytest.approx(0.0426)
    assert sofr_spread(2.0, -0.0025, 0.001) == -0.0025
    assert sofr_spread(0.1, -0.0025, 0.001) == 0.001
    assert sofr_spread(0.625, -0.0025, 0.001) == pytest.approx(0.5 * (0.001 - 0.0025))


def test_as_of_state() -> None:
    as_of = date(2025, 12, 31)
    changes = pl.DataFrame(
        {"date": [as_of], **{c: [float(v)] for c, v in zip(NODE_COLUMNS, NODES, strict=True)}}
    )
    sofr = pl.DataFrame({"date": [as_of], "rate": [0.0387]})
    state = as_of_state(changes, sofr, as_of)
    assert state.sofr_fixing == 0.0387
    assert state.swap_spread_short == pytest.approx(0.0387 - 0.036)
    assert state.dv01_per_bp == pytest.approx(swap_dv01_per_bp(NODES)[0])
    with pytest.raises(AsOfError):
        as_of_state(changes, sofr.with_columns(pl.lit(date(2025, 12, 30)).alias("date")), as_of)
