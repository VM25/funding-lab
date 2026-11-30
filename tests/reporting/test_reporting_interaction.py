"""Interaction decomposition against a hand-built 2 x 2 x 2 table."""

from __future__ import annotations

import math

import numpy as np
import pytest

from marginbound.reporting.interaction import (
    CELL_LEVELS,
    EFFECT_SETS,
    FACTORIAL,
    NOT_ESTIMABLE,
    REFERENCE_CELL,
    Decomposition,
    InteractionError,
    cell_levels,
    factorial_coefficients,
    interaction,
    reference_coefficients,
)
from marginbound.stress.cells import REFERENCE_CONFIGURATION, Cell
from marginbound.stress.design import ResiliencePoint
from marginbound.stress.study import forced_default
from marginbound.stress.summary import SummaryArray, empty_summary

NAN = math.nan
N = 100
COUNTS: dict[tuple[int, int, int], int] = {
    (0, 0, 0): 1,
    (0, 0, 1): 2,
    (0, 1, 0): 5,
    (0, 1, 1): 9,
    (1, 0, 0): 3,
    (1, 0, 1): 6,
    (1, 1, 0): 10,
    (1, 1, 1): 20,
}


def design_cells() -> list[Cell]:
    cells: list[Cell] = []
    for cov in ("full", "rate_stressed"):
        for regime in ("normal", "tightened"):
            base = ResiliencePoint(REFERENCE_CONFIGURATION, regime, cov).cell("waterfall")
            cells += [base, base.but(default=forced_default(0.0))]
    return cells


def arm(failures: int, weight: float = 0.5, headroom: float = 10.0) -> SummaryArray:
    a = empty_summary(N)
    a["path_id"] = np.arange(N)
    a["survival_days"] = 30
    a["censored"] = 1
    a["unmet_amount"] = NAN
    a["default_weight"] = weight
    a["min_headroom"] = headroom
    a["status"][:failures] = 1
    a["unmet_amount"][:failures] = 1.0
    a["min_headroom"][:failures] = -1.0
    return a


def table(counts: dict[tuple[int, int, int], int]) -> dict[Cell, SummaryArray]:
    return {cell: arm(counts[cell_levels(cell)]) for cell in design_cells()}


def effect(decomposition: Decomposition, name: str) -> float:
    return next(e.estimate for e in decomposition.effects if e.name == name)


def by_form(decompositions: tuple[Decomposition, ...], form: str) -> Decomposition:
    return next(d for d in decompositions if d.parameterisation == form)


def test_coefficients_reconstruct_every_cell() -> None:
    p = np.array([COUNTS[k] / N for k in CELL_LEVELS])
    reference = reference_coefficients() @ p
    first = p[0]
    for index, levels in enumerate(CELL_LEVELS):
        raised = {f for f in range(3) if levels[f]}
        total = first + sum(reference[j] for j, s in enumerate(EFFECT_SETS) if set(s) <= raised)
        assert total == pytest.approx(p[index], abs=1e-15)
    factorial = factorial_coefficients()
    gram = factorial @ factorial.T
    assert np.allclose(gram, np.eye(7) * 0.5)


def test_hand_built_table_risk_difference() -> None:
    result = interaction(table(COUNTS))
    assert result.events == tuple(COUNTS[k] for k in CELL_LEVELS)
    ref = by_form(result.risk_difference, REFERENCE_CELL)
    fac = by_form(result.risk_difference, FACTORIAL)
    assert ref.cell_values == pytest.approx(tuple(COUNTS[k] / N for k in CELL_LEVELS))
    assert effect(ref, "market") == pytest.approx(0.02)
    assert effect(ref, "funding") == pytest.approx(0.04)
    assert effect(ref, "default") == pytest.approx(0.01)
    assert effect(ref, "market x funding") == pytest.approx(0.03)
    assert effect(ref, "market x funding x default") == pytest.approx(0.04)
    assert effect(fac, "market") == pytest.approx(0.055)
    assert effect(fac, "market x funding") == pytest.approx(0.025)
    assert effect(fac, "market x funding x default") == pytest.approx(0.01)
    assert result.excluded == 0 and result.log_odds_reason is None
    logit = by_form(result.log_odds, REFERENCE_CELL)
    p000, p100 = 0.01, 0.03
    expected = math.log(p100 / (1 - p100)) - math.log(p000 / (1 - p000))
    assert effect(logit, "market") == pytest.approx(expected)
    assert ref.cell_events == result.events and ref.included == N
    # the headroom decomposition is always reported: mean headroom 10 - 0.11 k per cell
    headroom = by_form(result.headroom, REFERENCE_CELL)
    assert headroom.cell_events is None
    assert headroom.cell_values == pytest.approx(
        tuple(10.0 - 0.11 * COUNTS[k] for k in CELL_LEVELS)
    )
    expected_market = (10.0 - 0.11 * COUNTS[(1, 0, 0)]) - (10.0 - 0.11 * COUNTS[(0, 0, 0)])
    assert effect(headroom, "market") == pytest.approx(expected_market)


def test_jackknife_error_equals_the_standard_error_of_the_mean_at_equal_weights() -> None:
    cells = table(COUNTS)
    result = interaction(cells)
    ordered = sorted(cells.items(), key=lambda item: CELL_LEVELS.index(cell_levels(item[0])))
    y = np.stack([(a["status"] == 1).astype(float) for _, a in ordered], axis=1)
    row = reference_coefficients()[0]
    z = y @ row
    se = float(np.std(z, ddof=1)) / math.sqrt(N)
    market = by_form(result.risk_difference, REFERENCE_CELL).effects[0]
    assert market.name == "market"
    assert market.standard_error == pytest.approx(se, rel=1e-10)


def test_log_odds_not_estimable_and_headroom_with_no_event() -> None:
    counts = dict(COUNTS)
    counts[(0, 0, 0)] = 0
    result = interaction(table(counts))
    assert result.log_odds == () and result.log_odds_reason == NOT_ESTIMABLE
    quiet = interaction(table(dict.fromkeys(COUNTS, 0)))
    assert quiet.log_odds_reason == NOT_ESTIMABLE
    assert len(quiet.headroom) == 2
    assert by_form(quiet.headroom, REFERENCE_CELL).cell_values == pytest.approx((10.0,) * 8)


def test_market_selection_and_bounds() -> None:
    cells = table(COUNTS)
    for c, a in cells.items():
        a["default_weight"] = np.linspace(0.1, 1.0, N)
        if cell_levels(c) == (1, 1, 1):
            a["status"][99] = 4
    result = interaction(cells)
    assert result.excluded == 1 and result.included == 99
    w = np.linspace(0.1, 1.0, N)[:99]
    y = np.zeros(99)
    y[:1] = 1.0
    stratum = result.market_selection[0]
    assert (stratum.market, stratum.funding) == (0, 0)
    assert stratum.estimate == pytest.approx(float((w * y).sum() / w.sum()) - float(y.mean()))
    for item in by_form(result.risk_difference, REFERENCE_CELL).effects:
        assert item.bound_low is not None and item.bound_high is not None
        assert item.bound_low <= item.bound_high


def test_the_design_is_checked() -> None:
    cells = table(COUNTS)
    first = next(iter(cells))
    with pytest.raises(InteractionError):
        interaction({k: v for k, v in cells.items() if k != first})
    different = dict(cells)
    different[first] = arm(COUNTS[cell_levels(first)], weight=0.4)
    with pytest.raises(InteractionError):
        interaction(different)
    with pytest.raises(InteractionError):
        cell_levels(first.but(covariance="equity_stressed"))
