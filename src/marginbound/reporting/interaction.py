"""Decomposition of the joint effect of market stress, funding stress and a dealer default.

The interaction design has two levels of each factor:

* market stress: the full-sample covariance (level 0) or the rate-stressed covariance (1);
* funding stress: the normal regime (0) or the tightened regime (1);
* dealer default: no default (0; a cell without a default component, or the dealer's
  intensity set to zero) or the dealer's forced default (1),

for one policy, intensity preset and ``beta``. All eight cells run on the same final paths;
both default levels carry the same conditional weights ``F_n`` on identical paths, and
because the distress index is the same in every covariance regime of a law, the weights
are the same in all eight cells. Each cell's incidence is the self-normalised weighted
mean ``p_k = sum_n F_n y_nk / sum_n F_n`` over the paths with a financial status in every
cell, so every effect below is itself a weighted mean of a per-path contrast
``z_n = sum_k c_k y_nk`` and is paired across all eight cells.

Two parameterisations of the full decomposition are reported, on the risk-difference
scale:

* **factorial** effects, with the factors coded -1 and +1: an effect over the factor set
  ``S`` is ``(1/4) sum_k prod_{f in S} s_f(k) p_k``, so a main effect is the difference of
  the mean incidence at the two levels, a two-way effect half the difference of a simple
  effect between the levels of the second factor (averaged over the third), and
  ``p_k = mean + (1/2) sum_S prod s_f(k) effect_S``;
* **reference-cell** contrasts from the unstressed, no-default cell: the effect of ``S`` is
  ``sum_{T subset S} (-1)^{|S| - |T|} p(T)``, so a main effect is the simple effect from the
  reference cell, a two-way effect the interaction contrast
  ``p_11 - p_10 - p_01 + p_00`` and ``p_k = sum_{S subset k} effect_S``.

Each decomposition of a failure incidence carries the unweighted event count of every
cell. The same contrasts of ``logit(p_k)`` give the log-odds version, reported only when
every cell has at least one event; otherwise it is stated as not estimable. The
decomposition of the mean daily minimum headroom is always reported beside them. Intervals
are two-sided normal intervals from the delete-one-batch jackknife over paths in
identifier order. Paths with a non-financial status in any cell are excluded and bound each
risk-difference effect. The market-selection component (weighted less unweighted
no-default incidence) is reported separately for each stratum of market and funding
stress.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import stats

from marginbound.counterparty.estimators import batch_sums, jackknife
from marginbound.reporting.estimate import (
    LEVEL,
    Precision,
    default_weights,
    plain_record,
    precision_of,
)
from marginbound.reporting.paired import FORECAST_DISCLOSURE, binary_outcome
from marginbound.stress.cells import (
    OPTIMISED_POLICY,
    Cell,
    DefaultMode,
    FundingRegimeRef,
)
from marginbound.stress.summary import SummaryArray, check_summary, financial_mask

FloatArray = npt.NDArray[np.float64]

FACTORS: Final = ("market", "funding", "default")
"""The three factors, in level-tuple order."""
COVARIANCE_LEVELS: Final = ("full", "rate_stressed")
"""Covariance regime at levels 0 and 1 of market stress."""
FUNDING_LEVELS: Final = ("normal", "tightened")
"""Funding regime at levels 0 and 1 of funding stress."""
NO_DEFAULT_LEVELS: Final = (DefaultMode.NONE, DefaultMode.SUPPRESSED)
"""Default modes of the no-default level: no default component (a cell of the resilience
design, carrying the weights of its forced arm), or the dealer's intensity set to zero."""
FORCED_LEVEL: Final = DefaultMode.FORCED
"""Default mode of the default level."""
"""Default arm at levels 0 and 1."""
CELL_LEVELS: Final[tuple[tuple[int, int, int], ...]] = tuple(
    (a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)
)
"""The eight level tuples ``(market, funding, default)`` in order."""
EFFECT_SETS: Final = tuple(s for size in (1, 2, 3) for s in itertools.combinations(range(3), size))
"""Factor sets of the seven effects: three main, three two-way, one three-way."""
INTERACTION_BATCHES: Final = 100
"""Batches of the jackknife standard errors."""
WEIGHT_RELATIVE_TOLERANCE: Final = 1e-12
"""Largest relative difference between the weights of two cells of the design. The weights
are a function of the distress index, which is the same in every covariance regime of a
law; computed separately in each regime they agree to rounding (about 1e-18 absolute at
weights of order 1e-3), and the first cell's weights are used for all eight."""
FACTORIAL: Final = "factorial"
REFERENCE_CELL: Final = "reference_cell"
NOT_ESTIMABLE: Final = "not estimable: a cell has no event"


class InteractionError(ValueError):
    """Raised when the cells do not form the interaction design."""


def effect_name(factors: Sequence[int]) -> str:
    """Name of an effect, factors joined by ``x``."""
    return " x ".join(FACTORS[f] for f in factors)


def factorial_coefficients() -> FloatArray:
    """Coefficients of the seven factorial effects on the eight cells, shape (7, 8)."""
    rows = []
    for subset in EFFECT_SETS:
        rows.append([0.25 * math.prod(1.0 if k[f] else -1.0 for f in subset) for k in CELL_LEVELS])
    coefficients: FloatArray = np.asarray(rows, dtype=np.float64)
    return coefficients


def reference_coefficients() -> FloatArray:
    """Coefficients of the seven reference-cell contrasts on the eight cells, shape (7, 8)."""
    rows = []
    for subset in EFFECT_SETS:
        row = []
        for k in CELL_LEVELS:
            raised = {f for f in range(3) if k[f]}
            if raised <= set(subset):
                row.append(float((-1) ** (len(subset) - len(raised))))
            else:
                row.append(0.0)
        rows.append(row)
    coefficients: FloatArray = np.asarray(rows, dtype=np.float64)
    return coefficients


_COEFFICIENTS: Final[dict[str, FloatArray]] = {
    FACTORIAL: factorial_coefficients(),
    REFERENCE_CELL: reference_coefficients(),
}


@dataclass(frozen=True, slots=True)
class Effect:
    """One effect of the decomposition.

    Attributes:
        name: Factors of the effect, joined by ``x``.
        order: 1 for a main effect, 2 for a two-way and 3 for the three-way effect.
        estimate: The effect.
        standard_error: Jackknife standard error; NaN when a leave-one-batch-out estimate
            is not finite.
        lower: Two-sided normal lower limit.
        upper: Upper limit.
        bound_low: Effect over all paths with unknown outcomes set to lower it; None on a
            scale with no bounds.
        bound_high: The same, set to raise it.
        precision: Half-width achieved (no target applies).
    """

    name: str
    order: int
    estimate: float
    standard_error: float
    lower: float
    upper: float
    bound_low: float | None
    bound_high: float | None
    precision: Precision


@dataclass(frozen=True, slots=True)
class Decomposition:
    """The seven effects of one outcome, scale and parameterisation.

    Attributes:
        outcome: ``failure``, ``economic_failure`` or ``min_headroom``.
        scale: ``risk_difference``, ``log_odds`` or ``difference`` (for a mean).
        parameterisation: ``factorial`` or ``reference_cell``.
        cell_values: Value of each cell on the scale, in ``CELL_LEVELS`` order.
        effects: Main, two-way and three-way effects.
        cell_events: Unweighted events of each cell over the included paths, for a
            failure outcome; None for a continuous outcome.
        included: Paths with a financial status in every cell.
    """

    outcome: str
    scale: str
    parameterisation: str
    cell_values: tuple[float, ...]
    effects: tuple[Effect, ...]
    cell_events: tuple[int, ...] | None
    included: int


@dataclass(frozen=True, slots=True)
class MarketSelection:
    """Market-selection component of one stratum: the weighted less the unweighted
    no-default incidence.

    Attributes:
        market: Market-stress level.
        funding: Funding-stress level.
        estimate: The component.
        standard_error: Jackknife standard error.
        lower: Two-sided normal lower limit.
        upper: Upper limit.
        precision: Half-width achieved (no target applies).
    """

    market: int
    funding: int
    estimate: float
    standard_error: float
    lower: float
    upper: float
    precision: Precision


@dataclass(frozen=True, slots=True)
class InteractionResult:
    """Decomposition over market stress, funding stress and a dealer default.

    Attributes:
        policy: Decision policy.
        beta: Dependence parameter of the intensities.
        cells: Key of each cell, in ``CELL_LEVELS`` order.
        n_paths: Paths of the common prefix.
        included: Paths with a financial status in every cell.
        excluded: The other paths.
        effective_sample_size: ``(sum F)^2 / sum F^2`` over the included paths.
        events: Unweighted failures of each cell over the included paths.
        numerical_events: Of which numerical-scale.
        economic_events: Of which economically significant.
        risk_difference: Contractual failure, both parameterisations.
        economic: Economically significant failure, both parameterisations.
        log_odds: Log-odds decomposition; empty when not estimable.
        log_odds_reason: Why the log-odds version is not given; None when it is.
        headroom: Decomposition of the mean daily minimum headroom, always reported.
        market_selection: Component of each stratum of market and funding stress.
        disclosure: ``FORECAST_DISCLOSURE`` for the optimised policy.
    """

    policy: str
    beta: float | None
    cells: tuple[str, ...]
    n_paths: int
    included: int
    excluded: int
    effective_sample_size: float
    events: tuple[int, ...]
    numerical_events: tuple[int, ...]
    economic_events: tuple[int, ...]
    risk_difference: tuple[Decomposition, ...]
    economic: tuple[Decomposition, ...]
    log_odds: tuple[Decomposition, ...]
    log_odds_reason: str | None
    headroom: tuple[Decomposition, ...]
    market_selection: tuple[MarketSelection, ...]
    disclosure: str | None

    def as_record(self) -> dict[str, object]:
        """Plain-data record."""
        return plain_record(self)


# Design --------------------------------------------------------------------------------------


def cell_levels(cell: Cell) -> tuple[int, int, int]:
    """Levels ``(market, funding, default)`` of a cell of the interaction design.

    Raises:
        InteractionError: If the cell is not on the design.
    """
    if not cell.stochastic or not isinstance(cell.funding, FundingRegimeRef):
        raise InteractionError("interaction cells are stochastic cells of a funding regime")
    if cell.covariance not in COVARIANCE_LEVELS:
        raise InteractionError(f"covariance {cell.covariance!r} is not a level of the design")
    if cell.funding.name not in FUNDING_LEVELS:
        raise InteractionError(f"funding {cell.funding.name!r} is not a level of the design")
    mode = cell.default.mode
    if mode not in (*NO_DEFAULT_LEVELS, FORCED_LEVEL):
        raise InteractionError("interaction cells are arms of the paired default design")
    return (
        COVARIANCE_LEVELS.index(cell.covariance),
        FUNDING_LEVELS.index(cell.funding.name),
        int(mode is FORCED_LEVEL),
    )


def _common(cells: Sequence[Cell]) -> tuple[object, ...]:
    keys = set()
    designs = set()
    for cell in cells:
        design = cell.default
        keys.add(
            (
                cell.configuration,
                cell.standby_limit,
                cell.policy,
                cell.law,
                cell.terms.key,
                cell.sensitivity.key,
            )
        )
        if design.mode is not DefaultMode.NONE:
            designs.add(
                (
                    design.dealer,
                    design.preset,
                    design.beta,
                    design.move,
                    design.margin_period,
                    design.recovery_rate,
                    design.keep_other_defaults,
                    design.calibration_set,
                )
            )
    if len(keys) != 1 or len(designs) != 1:
        raise InteractionError("the eight cells differ in more than the three factors")
    return (*keys.pop(), *designs.pop())


def _ordered(cells: Mapping[Cell, SummaryArray]) -> tuple[list[Cell], list[SummaryArray]]:
    by_level: dict[tuple[int, int, int], tuple[Cell, SummaryArray]] = {}
    for cell, summary in cells.items():
        levels = cell_levels(cell)
        if levels in by_level:
            raise InteractionError(f"two cells at levels {levels}")
        by_level[levels] = (cell, check_summary(summary))
    if set(by_level) != set(CELL_LEVELS):
        raise InteractionError("the design needs one cell at each of the eight level tuples")
    ordered_cells = [by_level[k][0] for k in CELL_LEVELS]
    _common(ordered_cells)
    return ordered_cells, [by_level[k][1] for k in CELL_LEVELS]


# Estimation ----------------------------------------------------------------------------------


def _normal(estimate: float, error: float) -> tuple[float, float]:
    if not math.isfinite(error):
        return math.nan, math.nan
    half = float(stats.norm.ppf(0.5 + LEVEL / 2.0)) * error
    return estimate - half, estimate + half


def _logit(p: FloatArray) -> FloatArray:
    with np.errstate(divide="ignore", invalid="ignore"):
        value: FloatArray = np.log(p) - np.log1p(-p)
    return value


def _decompose(
    sums: FloatArray,
    transform: Callable[[FloatArray], FloatArray],
    outcome: str,
    scale: str,
    bounds: dict[str, list[tuple[float, float]]] | None,
    events: tuple[int, ...] | None,
    included: int,
) -> tuple[Decomposition, ...]:
    """Decompositions of both parameterisations from batch sums of ``(F, F y_1..F y_8)``."""
    total = sums.sum(axis=0)
    values = transform((total[1:] / total[0])[None, :])[0]
    out = []
    for name, coefficients in _COEFFICIENTS.items():
        effects = []
        for index, subset in enumerate(EFFECT_SETS):
            row = coefficients[index]

            def statistic(totals: FloatArray, row: FloatArray = row) -> FloatArray:
                means = totals[:, 1:] / totals[:, :1]
                result: FloatArray = transform(means) @ row
                return result

            estimate, error = jackknife(sums, statistic)
            low, high = _normal(estimate, error)
            bound = None if bounds is None else bounds[name][index]
            effects.append(
                Effect(
                    name=effect_name(subset),
                    order=len(subset),
                    estimate=estimate,
                    standard_error=error,
                    lower=low,
                    upper=high,
                    bound_low=None if bound is None else bound[0],
                    bound_high=None if bound is None else bound[1],
                    precision=precision_of(estimate, low, high),
                )
            )
        out.append(
            Decomposition(
                outcome=outcome,
                scale=scale,
                parameterisation=name,
                cell_values=tuple(float(v) for v in values),
                effects=tuple(effects),
                cell_events=events,
                included=included,
            )
        )
    return tuple(out)


def _effect_bounds(
    outcomes: FloatArray, weights: FloatArray
) -> dict[str, list[tuple[float, float]]]:
    """Bounds of each linear effect over all paths, unknown outcomes in [0, 1] set to the
    extreme that lowers or raises the effect."""
    total = float(weights.sum())
    known = np.isfinite(outcomes)
    filled = np.where(known, outcomes, 0.0)
    out: dict[str, list[tuple[float, float]]] = {}
    for name, coefficients in _COEFFICIENTS.items():
        pairs = []
        for row in coefficients:
            base = filled @ row
            low_extra = np.where(known, 0.0, np.minimum(row, 0.0)[None, :]).sum(axis=1)
            high_extra = np.where(known, 0.0, np.maximum(row, 0.0)[None, :]).sum(axis=1)
            pairs.append(
                (
                    float(np.sum(weights * (base + low_extra))) / total,
                    float(np.sum(weights * (base + high_extra))) / total,
                )
            )
        out[name] = pairs
    return out


def _identity(p: FloatArray) -> FloatArray:
    return p


def interaction(cells: Mapping[Cell, SummaryArray]) -> InteractionResult:
    """The full decomposition of one policy and ``beta`` from the final paths of the eight
    cells of the design, on their common prefix of paths.

    Raises:
        InteractionError: If the cells do not form the design, are not on identical paths,
            carry different weights, or fewer than two paths are included.
    """
    ordered_cells, arrays = _ordered(cells)
    n = min(int(a.shape[0]) for a in arrays)
    if n == 0:
        raise InteractionError("every cell holds paths")
    arrays = [a[:n] for a in arrays]
    ids = arrays[0]["path_id"]
    if any(not np.array_equal(a["path_id"], ids) for a in arrays[1:]):
        raise InteractionError("the cells are not on identical paths")
    weight_sets: list[FloatArray] = []
    for array in arrays:
        found = default_weights(array)
        if found is None:
            raise InteractionError("every cell carries the design weights")
        weight_sets.append(found)
    weights = weight_sets[0]
    if any(
        not np.allclose(weights, w, rtol=WEIGHT_RELATIVE_TOLERANCE, atol=0.0)
        for w in weight_sets[1:]
    ):
        raise InteractionError("the eight cells carry different weights")
    failure = np.stack([binary_outcome(a, "failure") for a in arrays], axis=1)
    economic = np.stack([binary_outcome(a, "economic_failure") for a in arrays], axis=1)
    numerical = np.stack([binary_outcome(a, "numerical_failure") for a in arrays], axis=1)
    keep = np.all(np.isfinite(failure), axis=1)
    included = int(np.count_nonzero(keep))
    if included < 2:
        raise InteractionError("at least two paths with a financial status in every cell")
    order = np.argsort(ids[keep], kind="stable")
    w = weights[keep][order]
    batches = min(INTERACTION_BATCHES, included)

    def sums_of(values: FloatArray) -> FloatArray:
        y = values[keep][order]
        return batch_sums(np.concatenate((w[:, None], w[:, None] * y), axis=1), batches)

    failure_sums = sums_of(failure)
    events = tuple(int(v) for v in np.count_nonzero(failure[keep] == 1.0, axis=0))
    economic_events = tuple(int(v) for v in np.count_nonzero(economic[keep] == 1.0, axis=0))
    risk = _decompose(
        failure_sums,
        _identity,
        "failure",
        "risk_difference",
        _effect_bounds(failure, weights),
        events,
        included,
    )
    econ = _decompose(
        sums_of(economic),
        _identity,
        "economic_failure",
        "risk_difference",
        _effect_bounds(economic, weights),
        economic_events,
        included,
    )
    if all(e > 0 for e in events):
        log_odds = _decompose(failure_sums, _logit, "failure", "log_odds", None, events, included)
        reason = None
    else:
        log_odds, reason = (), NOT_ESTIMABLE
    values = np.stack(
        [np.where(financial_mask(a), a["min_headroom"], np.nan) for a in arrays], axis=1
    )
    headroom = _decompose(
        sums_of(values), _identity, "min_headroom", "difference", None, None, included
    )
    selection = []
    for market, funding in itertools.product((0, 1), repeat=2):
        column = CELL_LEVELS.index((market, funding, 0))
        y0 = failure[keep][order][:, column]
        sums = batch_sums(np.stack((w, w * y0, y0, np.ones(included)), axis=1), batches)

        def component(totals: FloatArray) -> FloatArray:
            result: FloatArray = totals[:, 1] / totals[:, 0] - totals[:, 2] / totals[:, 3]
            return result

        estimate, error = jackknife(sums, component)
        low, high = _normal(estimate, error)
        selection.append(
            MarketSelection(
                market, funding, estimate, error, low, high, precision_of(estimate, low, high)
            )
        )
    design = ordered_cells[0].default
    return InteractionResult(
        policy=ordered_cells[0].policy,
        beta=design.beta,
        cells=tuple(c.key for c in ordered_cells),
        n_paths=n,
        included=included,
        excluded=n - included,
        effective_sample_size=float(w.sum()) ** 2 / float(np.sum(w * w)),
        events=events,
        numerical_events=tuple(int(v) for v in np.count_nonzero(numerical[keep] == 1.0, axis=0)),
        economic_events=economic_events,
        risk_difference=risk,
        economic=econ,
        log_odds=log_odds,
        log_odds_reason=reason,
        headroom=headroom,
        market_selection=tuple(selection),
        disclosure=FORECAST_DISCLOSURE if ordered_cells[0].policy == OPTIMISED_POLICY else None,
    )


__all__ = [
    "CELL_LEVELS",
    "COVARIANCE_LEVELS",
    "EFFECT_SETS",
    "FACTORIAL",
    "FACTORS",
    "FORCED_LEVEL",
    "FUNDING_LEVELS",
    "NOT_ESTIMABLE",
    "NO_DEFAULT_LEVELS",
    "REFERENCE_CELL",
    "WEIGHT_RELATIVE_TOLERANCE",
    "Decomposition",
    "Effect",
    "InteractionError",
    "InteractionResult",
    "MarketSelection",
    "cell_levels",
    "effect_name",
    "factorial_coefficients",
    "interaction",
    "reference_coefficients",
]
