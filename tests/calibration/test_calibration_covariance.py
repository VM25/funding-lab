"""Positive-definiteness guard, regime windows, captured shares, extremes and the as-of
state."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from marginbound.calibration.asof import (
    AsOfError,
    as_of_state,
    continuous_rate,
    interpolate_zero,
    sofr_spread,
    swap_dv01_per_bp,
)
from marginbound.calibration.covariance import (
    CovarianceError,
    Regime,
    WindowRule,
    captured_share,
    check_positive_definite,
    full_window,
    innovation_covariance,
    innovation_matrix,
    rolling_variance,
    sample_extremes,
    select_window,
)
from marginbound.calibration.factors import fit_factors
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
    full = full_window(dates)
    stressed = select_window(
        Regime.RATE_STRESSED, WindowRule.LARGEST_VARIANCE, "s", values, dates, window=250
    )
    calm = select_window(Regime.CALM, WindowRule.SMALLEST_VARIANCE, "s", values, dates, 250)
    assert full.regime is Regime.FULL and full.stop_index == 1000 and full.n_obs == 1000
    assert full.series_variance is None
    assert stressed.start_index == 600 and stressed.end == dates[849]
    assert calm.start_index == 100 and calm.start == dates[100]
    assert stressed.series_variance == pytest.approx(np.var(values[600:850], ddof=1))
    assert stressed.selecting_series == "s" and stressed.n_obs == 250
    with pytest.raises(CovarianceError):
        select_window(Regime.CALM, WindowRule.FULL_SAMPLE, "s", values, dates, 250)
    with pytest.raises(CovarianceError):
        select_window(Regime.CALM, WindowRule.SMALLEST_VARIANCE, "s", values, dates[:-1], 250)


def test_captured_share_hand_computed() -> None:
    """Two nodes, one factor with loadings (1, 2): the projection is ``f = (dz1 + 2 dz2)
    / 5``. With dz1 = dz2 = +-1 alternating, f = +-0.6, so the factor parts of the node
    variances are 0.36 s and 1.44 s with s the sample variance of the columns."""
    changes = np.tile([[1.0, 1.0], [-1.0, -1.0]], (50, 1))
    share = captured_share(changes, np.array([[1.0], [2.0]]))
    assert share == pytest.approx([0.36, 1.44])
    with pytest.raises(CovarianceError):
        captured_share(changes, np.ones((3, 1)))
    with pytest.raises(CovarianceError):
        captured_share(np.column_stack([changes[:, 0], np.zeros(100)]), np.ones((2, 1)))


def test_captured_share_full_sample_equals_loadings() -> None:
    """On the estimation sample the factors are uncorrelated with unit variance, so the
    share is ``diag(L L') / diag(S)``."""
    rng = np.random.default_rng(11)
    dz = rng.standard_normal((800, 8)) @ rng.standard_normal((8, 8)) * 1e-4
    model = fit_factors(dz)
    share = captured_share(dz, model.loadings)
    assert share == pytest.approx(1.0 - model.residual_share, rel=1e-10)
    assert np.all(share <= 1.0 + 1e-12)


def test_innovation_matrix_and_extremes() -> None:
    nodes = np.array([[0.1, -0.2], [0.3, 0.0], [-0.4, 0.5]])
    equity = np.array([0.01, -0.03, 0.02])
    x = innovation_matrix(nodes, equity)
    assert x.shape == (3, 3) and np.array_equal(x[:, 2], equity)
    assert np.array_equal(innovation_matrix(nodes, None), nodes)
    with pytest.raises(CovarianceError):
        innovation_matrix(nodes, equity[:2])
    ext = sample_extremes(x)
    assert ext.largest.tolist() == [0.3, 0.5, 0.02]
    assert ext.smallest.tolist() == [-0.4, -0.2, -0.03]
    with pytest.raises(CovarianceError):
        sample_extremes(np.array([[np.nan]]))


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
    """Fixings 3.60%..3.69% on the ten business days 2025-12-16..2025-12-30 (Christmas
    closed; 2025-12-31 excluded as the last business day of the year) and 3.87% at the
    as-of date. Median of the ten: (3.64% + 3.65%) / 2 = 3.645%."""
    as_of = date(2025, 12, 31)
    levels = pl.DataFrame(
        {"date": [as_of], **{c: [float(v)] for c, v in zip(NODE_COLUMNS, NODES, strict=True)}}
    )
    window = [date(2025, 12, d) for d in (16, 17, 18, 19, 22, 23, 24, 26, 29, 30)]
    rates = [0.0360 + 0.0001 * i for i in range(10)]
    sofr = pl.DataFrame(
        {"date": [date(2025, 12, 15), *window, as_of], "rate": [0.05, *rates, 0.0387]}
    )
    state = as_of_state(levels, sofr, as_of)
    assert state.overnight.fixing_dates == tuple(window)
    assert state.overnight.r_on == pytest.approx(0.03645, abs=1e-15)
    r_cc = 365.0 * np.log(1.0 + 0.03645 / 360.0)
    assert state.overnight.r_cc == pytest.approx(r_cc, rel=1e-14)
    assert state.sofr_fixing == 0.0387
    assert state.sofr_fixing_cc == pytest.approx(continuous_rate(0.0387))
    assert state.swap_spread_short == pytest.approx(r_cc - 0.036, rel=1e-12)
    expected = swap_dv01_per_bp(NODES, -0.0025, state.swap_spread_short)[0]
    assert state.dv01_per_bp == pytest.approx(expected, rel=1e-14)
    with pytest.raises(AsOfError):
        as_of_state(levels, sofr.filter(pl.col("date") != as_of), as_of)
    with pytest.raises(AsOfError, match="missing"):
        as_of_state(levels, sofr.filter(pl.col("date") != date(2025, 12, 22)), as_of)
