"""Market paths: keyed counter-based streams and the daily dynamics."""

import numpy as np
import pytest
from sizing_testing import named_scenario, reference_config, synthetic_parameters

from marginbound.sizing.model import Policy, prepare_book, simulate
from marginbound.sizing.paths import (
    PathError,
    deterministic_paths,
    flat_paths,
    path_model,
    simulate_paths,
    words_per_path,
)

SEED = 7


def test_sizing_words_per_path_is_a_whole_number_of_blocks() -> None:
    """13 words per day over 30 days is 390, rounded up to 392 (four words per block)."""
    assert words_per_path(30) == 392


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


def test_sizing_gaussian_moments_match_the_regime() -> None:
    """Fixture, full regime: daily equity log-return variance 1e-4; the 5-year node change
    is 0.0006 f1 + 0.0001 f2 + eta with unit factor variances and residual variance 1e-10,
    so its variance is 3.6e-7 + 1e-8 + 1e-10 = 3.701e-7. With 20,000 paths the sample
    variances lie within 5% (about five standard errors)."""
    model = path_model(synthetic_parameters(), "full", "gaussian")
    paths = simulate_paths(model, root_seed=SEED, path_start=0, n_paths=20_000, n_days=2)
    equity = np.log(paths.equity_ratio[:, 1])
    dz5 = paths.node_change[:, 1, 1]
    assert np.var(equity) == pytest.approx(1e-4, rel=0.05)
    assert np.var(dz5) == pytest.approx(3.701e-7, rel=0.05)


def test_sizing_student_t_has_the_regime_covariance() -> None:
    """Student-t with nu = 5 scaled by (nu - 2) / nu keeps the equity variance at 1e-4."""
    model = path_model(synthetic_parameters(), "full", "student_t")
    paths = simulate_paths(model, root_seed=SEED, path_start=0, n_paths=100_000, n_days=1)
    assert np.var(np.log(paths.equity_ratio[:, 1])) == pytest.approx(1e-4, rel=0.05)


def test_sizing_flat_and_deterministic_paths() -> None:
    flat = flat_paths(30, 2)
    assert flat.n_paths == 2 and flat.n_days == 30
    assert np.all(flat.equity_ratio == 1.0) and np.all(flat.node_change == 0.0)
    with pytest.raises(PathError):
        deterministic_paths(np.full((1, 3), 1.1), np.zeros((1, 3, 3)))


def test_sizing_unknown_regime_and_node_are_rejected() -> None:
    with pytest.raises(PathError):
        path_model(synthetic_parameters(), "unknown")
    with pytest.raises(PathError):
        path_model(synthetic_parameters(), "full", nodes=(4.0,))
