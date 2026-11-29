"""Incidence intervals against SciPy and the zero-failure wording."""

import numpy as np
import pytest
from scipy import stats

from marginbound.sizing.model import Deadline, ObligationClass, ObligationKey, PathOutcomes
from marginbound.sizing.summary import (
    CLOPPER_PEARSON_LABEL,
    WILSON_LABEL,
    SummaryError,
    as_record,
    clopper_pearson_upper,
    incidence,
    summarise,
    tail_attribution,
    wilson_interval,
)


@pytest.mark.parametrize(("failures", "paths"), [(7, 1000), (1, 20), (199, 200), (0, 50)])
def test_sizing_wilson_matches_scipy(failures: int, paths: int) -> None:
    interval = wilson_interval(failures, paths)
    reference = stats.binomtest(failures, paths).proportion_ci(0.95, method="wilson")
    assert interval.label == WILSON_LABEL
    assert interval.lower == pytest.approx(reference.low, abs=1e-12)
    assert interval.upper == pytest.approx(reference.high, abs=1e-12)


@pytest.mark.parametrize(("failures", "paths"), [(7, 1000), (0, 200_000), (3, 10), (10, 10)])
def test_sizing_clopper_pearson_upper_matches_scipy(failures: int, paths: int) -> None:
    reference = stats.binomtest(failures, paths, alternative="less").proportion_ci(
        0.95, method="exact"
    )
    assert clopper_pearson_upper(failures, paths) == pytest.approx(reference.high, rel=1e-10)


def test_sizing_zero_failures_report_only_the_upper_bound() -> None:
    """Zero in 200,000: no share and no two-sided interval; the one-sided bound is
    1 - 0.05^(1/200000) = 1.4979e-5."""
    result = incidence(0, 200_000)
    assert result.statement == "no failure observed in 200000 paths"
    assert result.share is None and result.wilson is None
    assert result.upper_bound.label == CLOPPER_PEARSON_LABEL
    assert result.upper_bound.upper == pytest.approx(1.0 - 0.05 ** (1.0 / 200_000), rel=1e-9)
    assert result.upper_bound.upper > 0.0


def test_sizing_invalid_counts_are_rejected() -> None:
    with pytest.raises(SummaryError):
        incidence(3, 2)
    with pytest.raises(SummaryError):
        wilson_interval(0, 0)


def _outcomes(
    failed: list[bool], equity_beyond: list[bool], node_beyond: list[bool]
) -> PathOutcomes:
    n = len(failed)
    keys = (
        ObligationKey(ObligationClass.TERM_REPO, "lender", Deadline.SECURITIES, "term_1"),
        ObligationKey(ObligationClass.VARIATION_MARGIN, "dealer_b", Deadline.CASH),
    )
    mask = np.array(failed)
    return PathOutcomes(
        path_ids=np.arange(n),
        failed=mask,
        failure_day=np.where(mask, 2, 0),
        deadline=np.where(mask, 2, 0),
        obligation=np.where(mask, 1, -1),
        unmet=np.where(mask, 1.0, 0.0),
        free_cash_at_failure=np.zeros(n),
        nav_at_failure=np.full(n, 90.0),
        min_headroom=np.where(mask, -1.0, 5.0),
        peak_obligation=np.ones(n),
        standby_peak=np.zeros(n),
        sold_value=np.zeros(n),
        unwound_value=np.zeros(n),
        borrowed_peak=np.zeros(n),
        equity_beyond=np.array(equity_beyond),
        node_beyond=np.array(node_beyond),
        obligations=keys,
    )


def test_sizing_tail_attribution_constructed_case() -> None:
    """Eight paths, four failing. Beyond the window range: path 0 (equity, failing), path 1
    (nodes, failing), path 2 (both, failing), path 5 (nodes, surviving). Failing paths
    beyond: 3 of 4 = 0.75; all paths beyond: 4 of 8 = 0.5; by component among failures:
    equity 2 (paths 0 and 2), nodes 2 (paths 1 and 2)."""
    outcomes = _outcomes(
        failed=[True, True, True, True, False, False, False, False],
        equity_beyond=[True, False, True, False, False, False, False, False],
        node_beyond=[False, True, True, False, False, True, False, False],
    )
    tail = tail_attribution(outcomes, equity_compared=True)
    assert (tail.failures_beyond, tail.share_of_failures) == (3, 0.75)
    assert (tail.paths_beyond, tail.share_of_paths) == (4, 0.5)
    assert (tail.failures_beyond_equity, tail.failures_beyond_nodes) == (2, 2)
    assert (tail.paths_beyond_equity, tail.paths_beyond_nodes) == (2, 3)
    assert tail.equity_compared
    assert summarise(outcomes, equity_compared=True).tail == tail


def test_sizing_tail_attribution_without_failures() -> None:
    """No failure: the share of failures is not defined; the share of all paths is."""
    outcomes = _outcomes([False, False], [False, False], [True, False])
    tail = tail_attribution(outcomes, equity_compared=False)
    assert tail.share_of_failures is None
    assert tail.share_of_paths == 0.5
    assert not tail.equity_compared


def test_sizing_summary_counts_and_quantiles() -> None:
    """Four paths, two failing: one on day 2 at the cash deadline, one on day 10."""
    keys = (
        ObligationKey(ObligationClass.TERM_REPO, "lender", Deadline.SECURITIES, "term_1"),
        ObligationKey(ObligationClass.VARIATION_MARGIN, "dealer_b", Deadline.CASH),
    )
    outcomes = PathOutcomes(
        path_ids=np.arange(4),
        failed=np.array([True, False, True, False]),
        failure_day=np.array([2, 0, 10, 0]),
        deadline=np.array([2, 0, 1, 0]),
        obligation=np.array([1, -1, 0, -1]),
        unmet=np.array([2.0, 0.0, 9.0, 0.0]),
        free_cash_at_failure=np.array([2.0, 0.0, 3.0, 0.0]),
        nav_at_failure=np.array([104.0, 0.0, -1.0, 0.0]),
        min_headroom=np.array([-2.0, 4.0, -9.0, 10.0]),
        peak_obligation=np.array([12.0, 1.0, 12.0, 0.0]),
        standby_peak=np.zeros(4),
        sold_value=np.zeros(4),
        unwound_value=np.zeros(4),
        borrowed_peak=np.zeros(4),
        equity_beyond=np.zeros(4, dtype=np.bool_),
        node_beyond=np.array([True, False, False, False]),
        obligations=keys,
    )
    summary = summarise(outcomes, equity_compared=False)
    assert summary.incidence.failures == 2 and summary.incidence.share == 0.5
    assert summary.by_obligation == {
        "term_repo:lender:term_1": 1,
        "variation_margin:dealer_b": 1,
    }
    assert summary.by_day == {2: 1, 10: 1}
    assert summary.by_deadline == {"cash": 1, "securities": 1}
    assert summary.positive_nav_share_of_failures == 0.5
    assert summary.mean_unmet == 5.5
    assert summary.min_headroom_quantiles["q0.5"] == -2.0
    assert summary.tail.share_of_failures == 0.5
    record = as_record(summary)
    assert isinstance(record, dict) and record["simplifications"]
    assert record["tail"]["failures_beyond"] == 1
