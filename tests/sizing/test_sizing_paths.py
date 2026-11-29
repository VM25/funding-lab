"""Market paths: keyed counter-based streams and the nine-dimensional daily dynamics."""

import numpy as np
import pytest
from scipy import stats
from sizing_testing import named_scenario, reference_config, synthetic_parameters

from marginbound.sizing.model import Policy, prepare_book, simulate
from marginbound.sizing.paths import (
    EQUITY_COLUMN,
    PathError,
    SampleExtremes,
    beyond_extremes,
    deterministic_paths,
    flat_paths,
    innovations,
    path_model,
    simulate_paths,
    truncated_chi2_inverse,
    words_per_path,
)

SEED = 7


def test_sizing_words_per_path_is_a_whole_number_of_blocks() -> None:
    """Ten words per day (nine normals, one uniform) over 30 days is 300, four-word aligned;
    over 31 days 310 rounds up to 312."""
    assert words_per_path(30) == 300
    assert words_per_path(31) == 312


@pytest.mark.parametrize("law", ["gaussian", "student_t"])
def test_sizing_path_identity_across_counts_and_chunks(law: str) -> None:
    """Path n is identical whatever the path count, starting path or block boundaries."""
    model = path_model(synthetic_parameters(), "full", law)  # type: ignore[arg-type]
    full = simulate_paths(model, root_seed=SEED, path_start=0, n_paths=25, n_days=30)
    head = simulate_paths(model, root_seed=SEED, path_start=0, n_paths=10, n_days=30)
    middle = simulate_paths(model, root_seed=SEED, path_start=5, n_paths=3, n_days=30)
    tail = simulate_paths(model, root_seed=SEED, path_start=7, n_paths=18, n_days=30)
    np.testing.assert_array_equal(head.equity_ratio, full.equity_ratio[:10])
    np.testing.assert_array_equal(head.node_change, full.node_change[:10])
    np.testing.assert_array_equal(middle.equity_ratio, full.equity_ratio[5:8])
    np.testing.assert_array_equal(middle.node_beyond, full.node_beyond[5:8])
    np.testing.assert_array_equal(middle.path_ids, np.array([5, 6, 7]))
    joined = np.concatenate([full.equity_ratio[:7], tail.equity_ratio])
    np.testing.assert_array_equal(joined, full.equity_ratio)
    other = simulate_paths(model, root_seed=SEED + 1, path_start=0, n_paths=10, n_days=30)
    assert not np.array_equal(other.equity_ratio, head.equity_ratio)


def test_sizing_outcomes_do_not_depend_on_chunking() -> None:
    """The same 40 paths run in blocks of 40, 7 and 1 give identical outcomes."""
    params = synthetic_parameters()
    model = path_model(params, "equity_stressed")
    book = prepare_book(reference_config(), params)
    runs = [
        simulate(
            book,
            model,
            named_scenario("tightened"),
            Policy.BUFFER,
            n_paths=40,
            root_seed=SEED,
            chunk=chunk,
        )
        for chunk in (40, 7, 1)
    ]
    for run in runs[1:]:
        np.testing.assert_array_equal(run.failed, runs[0].failed)
        np.testing.assert_array_equal(run.min_headroom, runs[0].min_headroom)
        np.testing.assert_array_equal(run.peak_obligation, runs[0].peak_obligation)
        np.testing.assert_array_equal(run.node_beyond, runs[0].node_beyond)


def test_sizing_gaussian_reproduces_the_regime_covariance() -> None:
    """Gaussian, fixture full regime: the nine-dimensional sample covariance of 40,000
    one-day draws matches omega; the equity variance 1e-4 and the 5-year node variance
    3.701e-7 lie within 5% (about seven standard errors)."""
    params = synthetic_parameters()
    model = path_model(params, "full", "gaussian")
    x = innovations(model, root_seed=SEED, path_start=0, n_paths=40_000, n_days=1)[:, 0, :]
    omega = np.array(params.regimes.full.omega)
    sample = np.cov(x, rowvar=False)
    assert sample[EQUITY_COLUMN, EQUITY_COLUMN] == pytest.approx(1e-4, rel=0.05)
    assert sample[5, 5] == pytest.approx(omega[5, 5], rel=0.05)
    assert omega[5, 5] == pytest.approx(3.701e-7, rel=1e-9)
    np.testing.assert_allclose(sample, omega, atol=0.05 * float(np.max(np.diag(omega))))


def test_sizing_student_t_has_the_regime_covariance() -> None:
    """Student-t on the fixture calm regime (nu = 6, scale adjustment 1.49995): with
    A A' = omega / k the equity variance is omega_ee = 2.5e-5 within 5% over 200,000 draws."""
    params = synthetic_parameters()
    model = path_model(params, "calm", "student_t")
    assert model.nu == 6.0
    x = innovations(model, root_seed=SEED, path_start=0, n_paths=200_000, n_days=1)[:, 0, :]
    assert np.var(x[:, EQUITY_COLUMN]) == pytest.approx(2.5e-5, rel=0.05)


def test_sizing_student_t_uses_the_regime_tail_parameter() -> None:
    """Each regime carries its own nu, truncation point and scale adjustment."""
    params = synthetic_parameters()
    for name in ("full", "equity_stressed", "rate_stressed", "calm"):
        regime = params.regimes.by_name()[name]
        model = path_model(params, name, "student_t")
        assert model.nu == regime.nu
        assert model.truncation_point == regime.mixing.truncation_point
        np.testing.assert_allclose(
            model.matrix @ model.matrix.T * regime.mixing.scale_adjustment,
            np.array(regime.omega),
            rtol=1e-12,
            atol=1e-20,
        )


def test_sizing_student_t_scales_the_gaussian_draw() -> None:
    """The Student-t innovation is the Gaussian innovation of the same normals divided by
    sqrt(k W / nu): the ratio is the same for all nine components."""
    params = synthetic_parameters()
    gaussian = path_model(params, "rate_stressed", "gaussian")
    student = path_model(params, "rate_stressed", "student_t")
    xg = innovations(gaussian, root_seed=SEED, path_start=0, n_paths=50, n_days=3)
    xt = innovations(student, root_seed=SEED, path_start=0, n_paths=50, n_days=3)
    ratio = xt / xg
    np.testing.assert_allclose(ratio, ratio[:, :, :1] * np.ones((1, 1, 9)), rtol=1e-9)


def test_sizing_truncated_inverse_transform() -> None:
    """W = F^{-1}(q + (1 - q) U): U -> 0 gives the truncation point; the median of the
    truncated law is the (q + (1 - q) / 2) quantile; E[nu / W | W >= w_q] on a fine
    midpoint grid of U equals the scale adjustment of the calm regime (nu = 6)."""
    regime = synthetic_parameters().regimes.calm
    q, w_q, nu = regime.mixing.truncation_quantile, regime.mixing.truncation_point, regime.nu
    w0 = truncated_chi2_inverse(np.array([1e-300]), nu, q, w_q)
    assert w0[0] == pytest.approx(w_q, rel=1e-6)
    median = truncated_chi2_inverse(np.array([0.5]), nu, q, w_q)
    assert median[0] == pytest.approx(stats.chi2.ppf(q + (1 - q) / 2, nu), rel=1e-10)
    grid = (np.arange(1_000_000) + 0.5) / 1_000_000
    w = truncated_chi2_inverse(grid, nu, q, w_q)
    assert np.all(w >= w_q)
    assert float(np.mean(nu / w)) == pytest.approx(regime.mixing.scale_adjustment, rel=1e-3)


def test_sizing_tail_flags_against_the_sample_extremes() -> None:
    """Node flags compare every one-day node change with the stored extremes (fixture:
    +-0.003 at every node); without stated equity extremes equity is not compared."""
    params = synthetic_parameters()
    model = path_model(params, "rate_stressed")
    assert not model.extremes.equity_available
    x = innovations(model, root_seed=SEED, path_start=0, n_paths=2_000, n_days=30)
    paths = simulate_paths(model, root_seed=SEED, path_start=0, n_paths=2_000, n_days=30)
    expected = np.any(np.abs(x[:, :, :8]) > 0.003, axis=(1, 2))
    np.testing.assert_array_equal(paths.node_beyond, expected)
    assert not np.any(paths.equity_beyond)
    assert 0 < int(np.sum(expected)) < 2_000


def test_sizing_tail_flags_with_equity_extremes() -> None:
    """Constructed case: two paths, one day; path 0 has an equity log return of 0.10 above
    the largest 0.09, path 1 a 2-year change of -0.004 below the smallest -0.003."""
    extremes = SampleExtremes(
        node_smallest=np.full(8, -0.003),
        node_largest=np.full(8, 0.003),
        equity_smallest=-0.12,
        equity_largest=0.09,
    )
    x = np.zeros((2, 1, 9))
    x[0, 0, EQUITY_COLUMN] = 0.10
    x[1, 0, 3] = -0.004
    equity, nodes = beyond_extremes(x, extremes)
    np.testing.assert_array_equal(equity, [True, False])
    np.testing.assert_array_equal(nodes, [False, True])


def test_sizing_flat_and_deterministic_paths() -> None:
    flat = flat_paths(30, 2)
    assert flat.n_paths == 2 and flat.n_days == 30
    assert np.all(flat.equity_ratio == 1.0) and np.all(flat.node_change == 0.0)
    assert not np.any(flat.equity_beyond) and not np.any(flat.node_beyond)
    with pytest.raises(PathError):
        deterministic_paths(np.full((1, 3), 1.1), np.zeros((1, 3, 3)))


def test_sizing_unknown_regime_and_node_are_rejected() -> None:
    with pytest.raises(PathError):
        path_model(synthetic_parameters(), "unknown")
    with pytest.raises(PathError):
        path_model(synthetic_parameters(), "full", nodes=(4.0,))
