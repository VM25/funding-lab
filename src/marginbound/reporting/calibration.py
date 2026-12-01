"""Calibration-uncertainty spread of the default-effect quantities by reweighting.

The forced-default arm of the conditional-on-default design runs each path with the
dealer's default on day ``d_n``, drawn from the threshold stream conditional on a default
within the horizon under the production scales (calibration set 0), and weights the path
by ``F_n = 1 - exp(-Lambda_n^0(H))``. Under calibration set ``k`` the same estimand is the
self-normalised mean with the weight

``w_n^k = F_n q_n^k(d_n) / q_n^0(d_n)``, where
``q_n^k(d) = exp(-Lambda_n^k(d - 1)) - exp(-Lambda_n^k(d))`` is

the probability under set ``k`` of a default on the forced day, divided by its conditional
probability under set 0: an exact importance weight, since every path keeps its market path,
its threshold and its outcome, and every day of the horizon has a positive default
probability under every set. ``w^0 = F``. The no-default arm, whose outcome does not depend
on the day, carries the same weights, as in the stored comparison. The weights are computed
from the market paths and the frozen scale curves only: no event-engine run is involved.

For each contrast of a forced default the spread holds, under each set, the paired
difference in contractual and economically significant failure, the incidence with and
without the default, the difference in mean minimum headroom, and the trapped collateral
and cash payable at close-out of the forced arm, with the minimum, maximum and standard
deviation across the sets. Each quantity carries the Kish effective sample size
``(sum w)^2 / sum w^2`` of each set's weights over the paths it is taken over: the paths
with a financial status in both arms for the failure quantities, the financial paths of the
forced arm on which the dealer's default was determined for the trapped collateral, those
of them whose close-out amount was fixed within the run for the cash payable, and the
smaller of the two arms' sizes for the difference in mean headroom.

Before any reweighting the production weights computed again are checked against the stored
weights bit for bit, and the forced days computed again against the stored default days of
the dealer. A path on which no default was determined, because its liquidity failure came
before its forced day or it ended with a non-financial status, has a stored day of 0 and
is counted apart; any other difference in days is an error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.counterparty.estimators import calibration_spread
from marginbound.counterparty.sampling import NO_DEFAULT, block_of
from marginbound.counterparty.study import CounterpartyModel
from marginbound.market.streams import CALIBRATION_SET_COUNT
from marginbound.reporting.estimate import close_out_effect, weighted_mean
from marginbound.reporting.paired import paired_binary
from marginbound.stress.summary import (
    SummaryArray,
    check_summary,
    failure_mask,
    financial_mask,
    trapped_collateral,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

SPREAD_QUANTITIES: Final = (
    "failure_difference",
    "economic_failure_difference",
    "failure_with_default",
    "failure_without_default",
    "min_headroom_mean_difference",
    "trapped_collateral_mean",
    "payable_mean",
)
"""Default-effect quantities whose calibration spread is computed."""
METHOD: Final = (
    "reweighting: the stored outcomes of both arms on the same paths, each path weighted "
    "by the probability under the calibration set of a default on its forced day divided "
    "by that day's conditional probability under the production set; no engine run; "
    "before reweighting the stored weights and default days are compared with those "
    "computed again, and days_not_determined counts paths with a stored day of 0 on which "
    "no default was determined, the path having failed before its forced day or ended with "
    "a non-financial status; an effective sample size is (sum w)^2 / sum w^2 of a set's "
    "weights over the paths its quantity is taken over: the paths with a financial status "
    "in both arms for the failure quantities, the paths with a determined default for the "
    "trapped collateral, those of them with a fixed close-out amount for the payable, and, "
    "for min_headroom_mean_difference, whose two means are each over its own arm's paths, "
    "the smaller of the two arms' sizes"
)


class CalibrationError(ValueError):
    """Raised when the reweighting cannot be formed or the stored rows disagree with the
    recomputed production weights or forced days."""


@dataclass(frozen=True, slots=True)
class ReweightingCheck:
    """Agreement of the recomputed production design with the stored forced arm.

    Attributes:
        paths: Paths of the forced arm.
        weights_identical: Paths whose stored weight equals the recomputed ``F_n`` bit
            for bit.
        days_identical: Paths whose stored default day of the dealer equals the
            recomputed forced day.
        days_not_determined: Paths with a forced day whose stored day is 0 because no
            default was determined on them: the liquidity failure came on an earlier day,
            or the path ended with a non-financial status. Every path is counted here or
            in ``days_identical``.
        zero_weight_paths: Paths with ``F_n = 0``, on which no default could be forced.
    """

    paths: int
    weights_identical: int
    days_identical: int
    days_not_determined: int
    zero_weight_paths: int


@dataclass(frozen=True, slots=True)
class SpreadQuantity:
    """One quantity under each calibration set.

    Attributes:
        quantity: Name, one of ``SPREAD_QUANTITIES``.
        sets: Calibration sets, increasing; set 0 is production.
        values: The quantity under each set's weights; None where it cannot be formed.
        effective_sample_sizes: Kish effective sample size of each set's weights over the
            paths the quantity is taken over, those with a finite outcome; the smaller of
            the two arms' sizes for a difference of arm means.
        production: The value under set 0.
        minimum: Smallest value.
        maximum: Largest value.
        standard_deviation: Sample standard deviation across the sets.
    """

    quantity: str
    sets: tuple[int, ...]
    values: tuple[float | None, ...]
    effective_sample_sizes: tuple[float, ...]
    production: float | None
    minimum: float | None
    maximum: float | None
    standard_deviation: float | None


def forced_day_probability(cumulative: FloatArray, days: npt.NDArray[np.int64]) -> FloatArray:
    """``exp(-Lambda(d - 1)) - exp(-Lambda(d))`` at each path's day ``d >= 1``."""
    rows = np.arange(cumulative.shape[0])
    before = cumulative[rows, days - 1]
    at = cumulative[rows, days]
    result: FloatArray = np.exp(-before) * -np.expm1(-(at - before))
    return result


def calibration_weights(
    model: CounterpartyModel,
    dealer: str,
    rows: SummaryArray,
    *,
    sets: Sequence[int] = tuple(range(CALIBRATION_SET_COUNT)),
) -> tuple[dict[int, FloatArray], ReweightingCheck]:
    """Weights of each calibration set for the paths of a forced-default arm.

    Args:
        model: Counterparty model of the arm, at calibration set 0.
        dealer: The dealer whose default is forced.
        rows: Stored summary rows of the forced arm, in identifier order.
        sets: Calibration sets; must include 0.

    Raises:
        CalibrationError: If set 0 is missing, the model is not at the production set, a
            stored weight differs from the recomputed one, a stored default day differs
            from the recomputed forced day on a path whose run did not end before the
            default was determined, or a set gives a positive default probability on a
            path whose production weight is zero.
    """
    array = check_summary(rows)
    chosen = tuple(sorted(set(sets)))
    if 0 not in chosen:
        raise CalibrationError("the spread includes calibration set 0")
    ids = np.asarray(array["path_id"], dtype=np.int64)
    paths = model.simulate(block_of(ids), exposures=False)
    sample = paths.conditional(dealer)
    produced = np.asarray(sample.weights, dtype=np.float64)
    stored = np.asarray(array["default_weight"], dtype=np.float64)
    days = np.asarray(sample.days, dtype=np.int64)
    column = "default_day_a" if dealer == "dealer_a" else "default_day_b"
    stored_days = np.asarray(array[column], dtype=np.int64)
    same_day = days == stored_days
    ended = np.where(failure_mask(array), array["failure_day"] < days, ~financial_mask(array))
    not_determined = ~same_day & (stored_days == 0) & ended
    check = ReweightingCheck(
        paths=int(ids.shape[0]),
        weights_identical=int(np.count_nonzero(produced == stored)),
        days_identical=int(np.count_nonzero(same_day)),
        days_not_determined=int(np.count_nonzero(not_determined)),
        zero_weight_paths=int(np.count_nonzero(days == NO_DEFAULT)),
    )
    if check.weights_identical != check.paths:
        raise CalibrationError(
            f"{check.paths - check.weights_identical} stored weights differ from the "
            "recomputed production weights"
        )
    different = check.paths - check.days_identical - check.days_not_determined
    if different:
        raise CalibrationError(
            f"{different} stored default days differ from the recomputed forced days on "
            "paths whose default was determined"
        )
    forced = days != NO_DEFAULT
    base = np.asarray(paths.intensities[dealer].cumulative, dtype=np.float64)
    safe_days = np.where(forced, days, 1)
    base_probability = forced_day_probability(base, safe_days)
    weights: dict[int, FloatArray] = {}
    for k in chosen:
        if k == 0:
            weights[0] = produced.copy()
            continue
        other = paths.with_model(model.with_calibration_set(k))
        cumulative = np.asarray(other.intensities[dealer].cumulative, dtype=np.float64)
        if np.any(~forced & (cumulative[:, -1] > 0.0)):
            raise CalibrationError(
                f"calibration set {k} gives a default probability to a path with no forced default"
            )
        ratio = np.where(
            forced, forced_day_probability(cumulative, safe_days) / base_probability, 0.0
        )
        weights[k] = produced * ratio
    return weights, check


def _with_weights(rows: SummaryArray, weights: FloatArray) -> SummaryArray:
    copy = check_summary(rows).copy()
    copy["default_weight"] = weights
    return copy


def _kish(weights: FloatArray) -> float:
    square = float(np.sum(weights * weights))
    return 0.0 if square == 0.0 else float(np.sum(weights)) ** 2 / square


def _mean_or_none(rows: SummaryArray, values: FloatArray) -> float | None:
    found = weighted_mean(rows, values, bounds=None)
    return None if found is None else float(found.estimate)


def _quantities(base: SummaryArray, forced: SummaryArray, dealer: str) -> dict[str, float | None]:
    failure = paired_binary(base, forced, "failure")
    economic = paired_binary(base, forced, "economic_failure")
    headroom_base = np.where(financial_mask(base), base["min_headroom"], np.nan)
    headroom_forced = np.where(financial_mask(forced), forced["min_headroom"], np.nan)
    mean_base = _mean_or_none(base, headroom_base)
    mean_forced = _mean_or_none(forced, headroom_forced)
    effect = close_out_effect(forced, dealer)
    return {
        "failure_difference": failure.difference,
        "economic_failure_difference": economic.difference,
        "failure_with_default": failure.other_rate,
        "failure_without_default": failure.base_rate,
        "min_headroom_mean_difference": (
            None if mean_base is None or mean_forced is None else mean_forced - mean_base
        ),
        "trapped_collateral_mean": (
            None if effect.trapped_collateral is None else float(effect.trapped_collateral.estimate)
        ),
        "payable_mean": None if effect.payable is None else float(effect.payable.estimate),
    }


def _taken_over(
    base: SummaryArray, forced: SummaryArray, dealer: str
) -> dict[str, tuple[BoolArray, ...]]:
    """Paths each quantity is taken over, those with a finite outcome: one mask for each
    arm mean the quantity is formed from."""
    in_base, in_forced = financial_mask(base), financial_mask(forced)
    both = in_base & in_forced
    suffix = "_a" if dealer == "dealer_a" else "_b"
    defaulted = in_forced & (forced["default_day" + suffix] > 0)
    trapped = defaulted & np.isfinite(trapped_collateral(forced, dealer))
    payable = defaulted & np.isfinite(forced["closeout_payable" + suffix])
    headroom = (
        in_forced & np.isfinite(forced["min_headroom"]),
        in_base & np.isfinite(base["min_headroom"]),
    )
    return {
        "failure_difference": (both,),
        "economic_failure_difference": (both,),
        "failure_with_default": (both,),
        "failure_without_default": (both,),
        "min_headroom_mean_difference": headroom,
        "trapped_collateral_mean": (trapped,),
        "payable_mean": (payable,),
    }


def default_effect_spread(
    base: SummaryArray,
    forced: SummaryArray,
    dealer: str,
    weights: Mapping[int, FloatArray],
) -> tuple[SpreadQuantity, ...]:
    """Spread of the default-effect quantities across calibration sets: the stored
    outcomes of both arms on the same paths under each set's weights, each quantity with
    the effective sample size of each set over the paths it is taken over.

    Raises:
        CalibrationError: If the arms are not on the same paths or a weight vector does
            not match them.
    """
    first = check_summary(base)
    second = check_summary(forced)
    if first.shape != second.shape or not np.array_equal(first["path_id"], second["path_id"]):
        raise CalibrationError("the arms of a default contrast are on identical paths")
    sets = tuple(sorted(weights))
    by_set: dict[int, dict[str, float | None]] = {}
    vectors: dict[int, FloatArray] = {}
    for k in sets:
        w = np.asarray(weights[k], dtype=np.float64)
        if w.shape != (first.shape[0],):
            raise CalibrationError(f"calibration set {k}: one weight per path")
        by_set[k] = _quantities(_with_weights(first, w), _with_weights(second, w), dealer)
        vectors[k] = w
    taken = _taken_over(first, second, dealer)
    out = []
    for name in SPREAD_QUANTITIES:
        values = tuple(by_set[k][name] for k in sets)
        finite = {k: v for k, v in zip(sets, values, strict=True) if v is not None}
        if len(finite) == len(sets):
            spread = calibration_spread(finite)
            production: float | None = spread.production
            minimum: float | None = spread.minimum
            maximum: float | None = spread.maximum
            deviation: float | None = spread.standard_deviation
        else:
            production = finite.get(0)
            minimum = maximum = deviation = None
        out.append(
            SpreadQuantity(
                quantity=name,
                sets=sets,
                values=values,
                effective_sample_sizes=tuple(
                    min(_kish(vectors[k][mask]) for mask in taken[name]) for k in sets
                ),
                production=production,
                minimum=minimum,
                maximum=maximum,
                standard_deviation=deviation,
            )
        )
    return tuple(out)


__all__ = [
    "METHOD",
    "SPREAD_QUANTITIES",
    "CalibrationError",
    "ReweightingCheck",
    "SpreadQuantity",
    "calibration_weights",
    "default_effect_spread",
]
