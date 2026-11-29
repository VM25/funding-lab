"""Market paths: keyed counter-based streams and the nine-dimensional daily dynamics."""

import numpy as np
import pytest
from scipy import stats
from sizing_testing import named_scenario, reference_config, synthetic_parameters

from marginbound.sizing.model import Policy, prepare_book, simulate
from marginbound.sizing.paths import (
    EQUITY_COLUMN,
    PathError,
    WindowBounds,
    beyond_window,
    deterministic_paths,
    first_beyond_days,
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
    np.testing.assert_array_equal(middle.first_beyond_day, full.first_beyond_day[5:8])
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
    """Student-t on the fixture calm regime (nu = 4, scale adjustment 1.99911): with
    A A' = omega / k the equity variance is omega_ee = 2.5e-5 within 5% over 200,000 draws."""
    params = synthetic_parameters()
    model = path_model(params, "calm", "student_t")
    assert model.nu == 4.0
    assert np.array(params.regimes.calm.omega)[EQUITY_COLUMN, EQUITY_COLUMN] == 2.5e-5
    x = innovations(model, root_seed=SEED, path_start=0, n_paths=200_000, n_days=1)[:, 0, :]
    assert np.var(x[:, EQUITY_COLUMN]) == pytest.approx(2.5e-5, rel=0.05)


def test_sizing_student_t_uses_one_tail_parameter_and_the_regime_covariance() -> None:
    """Every regime uses the tail parameter of the file (nu, truncation and scale
    adjustment) with its own omega: A A' k = omega."""
    params = synthetic_parameters()
    tail = params.distribution.tail
    for name, regime in params.regimes.by_name().items():
        model = path_model(params, name, "student_t")
        assert model.nu == tail.nu
        assert model.truncation_quantile == tail.mixing.truncation_quantile
        assert model.truncation_point == tail.mixing.truncation_point
        assert model.scale_adjustment == tail.mixing.scale_adjustment
        np.testing.assert_allclose(
            model.matrix @ model.matrix.T * tail.mixing.scale_adjustment,
            np.array(regime.omega),
            rtol=1e-12,
            atol=1e-20,
        )


def test_sizing_gaussian_is_an_explicit_option() -> None:
    """The fixture selects the Student-t; the Gaussian is requested explicitly and uses
    C C' = omega with no mixing variable. An unknown law is rejected."""
    params = synthetic_parameters()
    assert params.distribution.selected == "student_t"
    assert path_model(params, "full").distribution == "student_t"
    model = path_model(params, "full", "gaussian")
    assert model.distribution == "gaussian"
    np.testing.assert_allclose(
        model.matrix @ model.matrix.T, np.array(params.regimes.full.omega), rtol=1e-12, atol=1e-20
    )
    with pytest.raises(PathError):
        path_model(params, "full", "laplace")  # type: ignore[arg-type]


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
    midpoint grid of U equals the scale adjustment of the fixture (nu = 4)."""
    tail = synthetic_parameters().distribution.tail
    q, w_q, nu = tail.mixing.truncation_quantile, tail.mixing.truncation_point, tail.nu
    w0 = truncated_chi2_inverse(np.array([1e-300]), nu, q, w_q)
    assert w0[0] == pytest.approx(w_q, rel=1e-6)
    median = truncated_chi2_inverse(np.array([0.5]), nu, q, w_q)
    assert median[0] == pytest.approx(stats.chi2.ppf(q + (1 - q) / 2, nu), rel=1e-10)
    grid = (np.arange(1_000_000) + 0.5) / 1_000_000
    w = truncated_chi2_inverse(grid, nu, q, w_q)
    assert np.all(w >= w_q)
    assert float(np.mean(nu / w)) == pytest.approx(tail.mixing.scale_adjustment, rel=1e-3)


def test_sizing_tail_days_against_the_regime_window_range() -> None:
    """The first day beyond the window range compares the 5-year node change of each day
    with the regime's range (fixture rate-stressed regime: +-0.0045); other nodes are not
    compared, and without a stated equity range equity is not compared."""
    params = synthetic_parameters()
    model = path_model(params, "rate_stressed")
    assert (model.window.node_smallest, model.window.node_largest) == (-0.0045, 0.0045)
    assert not model.window.equity_compared
    x = innovations(model, root_seed=SEED, path_start=0, n_paths=2_000, n_days=30)
    paths = simulate_paths(model, root_seed=SEED, path_start=0, n_paths=2_000, n_days=30)
    out = np.abs(x[:, :, 5]) > 0.0045
    expected = np.where(out.any(axis=1), out.argmax(axis=1) + 1, 0)
    np.testing.assert_array_equal(paths.first_node_beyond_day, expected)
    np.testing.assert_array_equal(paths.first_beyond_day, expected)
    assert not np.any(paths.first_equity_beyond_day)
    assert 0 < int(np.sum(expected > 0)) < 2_000
    other_nodes = np.abs(np.delete(x[:, :, :8], 5, axis=2)) > 0.0045
    assert np.any(other_nodes.any(axis=(1, 2)) & (expected == 0))


def test_sizing_tail_days_use_the_range_of_the_regime_simulated() -> None:
    """The same normals under the full regime (range +-0.003) and the rate-stressed regime
    (+-0.0045): a day flagged under the wider range is flagged under the narrower one only
    if its move also exceeds 0.003; the flags are those of each regime's own range."""
    params = synthetic_parameters()
    full = path_model(params, "full")
    stressed = path_model(params, "rate_stressed")
    assert (full.window.node_smallest, full.window.node_largest) == (-0.003, 0.003)
    x_full = innovations(full, root_seed=SEED, path_start=0, n_paths=500, n_days=30)
    paths = simulate_paths(full, root_seed=SEED, path_start=0, n_paths=500, n_days=30)
    out = np.abs(x_full[:, :, 5]) > 0.003
    np.testing.assert_array_equal(
        paths.first_node_beyond_day, np.where(out.any(axis=1), out.argmax(axis=1) + 1, 0)
    )
    assert stressed.window != full.window


def test_sizing_tail_days_with_an_equity_range() -> None:
    """Constructed case, three paths over three days, range: 5-year node [-0.003, 0.003],
    equity [-0.12, 0.09]. Path 0: equity 0.10 on day 2 (beyond). Path 1: 2-year change
    -0.004 on day 1 (not compared) and 5-year change -0.004 on day 3. Path 2: equity -0.12
    on day 1 (at the bound, inside). First days: any (2, 3, 0), equity (2, 0, 0), node
    (0, 3, 0)."""
    window = WindowBounds(
        node_smallest=-0.003, node_largest=0.003, equity_smallest=-0.12, equity_largest=0.09
    )
    x = np.zeros((3, 3, 9))
    x[0, 1, EQUITY_COLUMN] = 0.10
    x[1, 0, 3] = -0.004
    x[1, 2, 5] = -0.004
    x[2, 0, EQUITY_COLUMN] = -0.12
    first_any, first_equity, first_node = first_beyond_days(x, window)
    np.testing.assert_array_equal(first_any, [2, 3, 0])
    np.testing.assert_array_equal(first_equity, [2, 0, 0])
    np.testing.assert_array_equal(first_node, [0, 3, 0])
    equity, node = beyond_window(x, window)
    assert equity.shape == node.shape == (3, 3)


def test_sizing_flat_and_deterministic_paths() -> None:
    flat = flat_paths(30, 2)
    assert flat.n_paths == 2 and flat.n_days == 30
    assert np.all(flat.equity_ratio == 1.0) and np.all(flat.node_change == 0.0)
    assert not np.any(flat.first_beyond_day)
    assert not np.any(flat.first_equity_beyond_day) and not np.any(flat.first_node_beyond_day)
    with pytest.raises(PathError):
        deterministic_paths(np.full((1, 3), 1.1), np.zeros((1, 3, 3)))


def test_sizing_unknown_regime_and_node_are_rejected() -> None:
    with pytest.raises(PathError):
        path_model(synthetic_parameters(), "unknown")
    with pytest.raises(PathError):
        path_model(synthetic_parameters(), "full", nodes=(4.0,))
