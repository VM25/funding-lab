"""Choice of configurations from the grid by the first-order sizing results.

Rule, applied in order:

1. A grid point that is not feasible at opening is not constructible and is discarded.
2. The flat-path outcome of every constructible point is recorded; a point whose
   selection cell fails on the flat path is a deterministic boundary and is set aside
   from step 3.
3. The reference is kept. Along the leverage axis at the selection cash level, with the
   failure share of the selection cell (tightened funding, rate-stressed covariance,
   buffer policy): keep the highest leverage whose share is below 1% and, if one exists,
   the lowest leverage whose share is between 1% and 50% inclusive. If every leveraged
   point has a share above 50%, keep the lowest leveraged point; this branch is tested on
   the leveraged points alone and applies whether or not the reference lies in the
   [1%, 50%] band. Ties go to the lower leverage.
4. Along the cash axis keep cash 5 and cash 20 at the reference leverage and at the
   highest leverage kept in step 3, where constructible.
5. At most six configurations are kept. The rule sets no priority for this limit; the
   order used here is the order in which steps 3 and 4 retain them (the reference, the
   leverage picks by increasing leverage, then the cash axis at the reference leverage,
   then at the highest leverage kept). Points dropped by the limit are listed in
   ``SelectionResult.dropped_by_limit`` so the effect of this ordering is visible.

Every grid point receives a reason. When no selection cell has a share between 1% and
50%, the result says so.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

REFERENCE_LEVERAGE: Final = 1.4
REFERENCE_CASH: Final = 10.0
SELECTION_CASH: Final = 10.0
CASH_AXIS: Final = (5.0, 20.0)
LOW_SHARE: Final = 0.01
HIGH_SHARE: Final = 0.50
MAX_RETAINED: Final = 6
SELECTION_CELL: Final = ("tightened", "rate_stressed", "buffer")
"""Funding regime, covariance regime and policy of the selection cell."""


class SelectionError(ValueError):
    """Raised when the grid does not support the rule."""


@dataclass(frozen=True, slots=True)
class GridCandidate:
    """Inputs of the rule for one grid point.

    Attributes:
        label: Grid point identifier.
        leverage: Balance-sheet leverage.
        cash: Opening free cash (USD millions).
        constructible: Feasible at opening.
        reason_not_constructible: Why the point is not constructible.
        flat_failure: Description of the flat-path failure of the selection cell, or
            ``None`` when the flat path survives.
        failure_share: First-order failure share of the selection cell, or ``None`` when
            not computed.
    """

    label: str
    leverage: float
    cash: float
    constructible: bool
    reason_not_constructible: str = ""
    flat_failure: str | None = None
    failure_share: float | None = None


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Retained configurations, in retention order, and a reason for every grid point."""

    retained: tuple[str, ...]
    reasons: dict[str, str]
    band_observed: bool
    statement: str
    dropped_by_limit: tuple[str, ...] = ()
    """Points the rule would retain but the limit of six drops, in retention order."""


def _share_text(share: float) -> str:
    return f"selection-cell failure share {share:.4%}"


def select_configurations(candidates: Sequence[GridCandidate]) -> SelectionResult:
    """Apply the selection rule.

    Raises:
        SelectionError: If labels repeat or the reference point is missing or not
            constructible.
    """
    labels = [candidate.label for candidate in candidates]
    if len(labels) != len(set(labels)):
        raise SelectionError("grid labels must be unique")
    by_position = {(c.leverage, c.cash): c for c in candidates}
    reference = by_position.get((REFERENCE_LEVERAGE, REFERENCE_CASH))
    if reference is None or not reference.constructible:
        raise SelectionError("the reference grid point must be present and constructible")

    reasons: dict[str, str] = {}
    for candidate in candidates:
        if not candidate.constructible:
            reasons[candidate.label] = (
                "not constructible: " + candidate.reason_not_constructible
            ).rstrip(": ")

    axis = sorted(
        (
            c
            for c in candidates
            if c.constructible and c.cash == SELECTION_CASH and c.leverage >= REFERENCE_LEVERAGE
        ),
        key=lambda c: c.leverage,
    )
    eligible = []
    for candidate in axis:
        if candidate.flat_failure is not None:
            reasons[candidate.label] = (
                f"deterministic boundary: fails on the flat path ({candidate.flat_failure})"
            )
        elif candidate.failure_share is None:
            reasons[candidate.label] = "selection cell not computed"
        else:
            eligible.append(candidate)

    def share(candidate: GridCandidate) -> float:
        if candidate.failure_share is None:
            raise SelectionError(f"no failure share for {candidate.label}")
        return candidate.failure_share

    scored = [c for c in eligible if c.failure_share is not None]
    leveraged = [c for c in scored if c.leverage > REFERENCE_LEVERAGE]
    picks: list[tuple[GridCandidate, str]] = []
    below = [c for c in scored if share(c) < LOW_SHARE]
    if below:
        best = max(below, key=lambda c: c.leverage)
        if best is not reference:
            picks.append(
                (best, f"highest leverage with share below 1% ({_share_text(share(best))})")
            )
    band = [c for c in scored if LOW_SHARE <= share(c) <= HIGH_SHARE]
    if band:
        lowest = min(band, key=lambda c: c.leverage)
        picks.append(
            (lowest, f"lowest leverage with share in [1%, 50%] ({_share_text(share(lowest))})")
        )
    # Tested on the leveraged points alone, whatever the share of the reference.
    if leveraged and all(share(c) > HIGH_SHARE for c in leveraged):
        lowest = min(leveraged, key=lambda c: c.leverage)
        picks.append(
            (
                lowest,
                "every leveraged share above 50%; lowest leverage kept "
                f"({_share_text(share(lowest))})",
            )
        )
    picks.sort(key=lambda item: item[0].leverage)

    ordered: list[tuple[GridCandidate, str]] = [(reference, "reference configuration")]
    ordered += [item for item in picks if item[0] is not reference]
    highest = max((item[0] for item in ordered), key=lambda c: c.leverage)
    leverage_levels = [REFERENCE_LEVERAGE]
    if highest.leverage != REFERENCE_LEVERAGE:
        leverage_levels.append(highest.leverage)
    for leverage in leverage_levels:
        for cash in CASH_AXIS:
            on_axis = by_position.get((leverage, cash))
            if on_axis is None or not on_axis.constructible:
                continue
            ordered.append((on_axis, f"cash axis at leverage {leverage:.1f}x (cash {cash:g})"))

    retained: list[str] = []
    dropped: list[str] = []
    for candidate, reason in ordered:
        if candidate.label in retained or candidate.label in dropped:
            continue
        if len(retained) < MAX_RETAINED:
            retained.append(candidate.label)
            reasons[candidate.label] = "retained: " + reason
        else:
            dropped.append(candidate.label)
            reasons[candidate.label] = (
                f"not retained: limit of {MAX_RETAINED} reached in retention order ({reason})"
            )

    for candidate in candidates:
        if candidate.label in reasons:
            continue
        if candidate.cash == SELECTION_CASH and candidate.failure_share is not None:
            reasons[candidate.label] = "not retained by the leverage rule: " + _share_text(
                candidate.failure_share
            )
        else:
            reasons[candidate.label] = "not retained: off the leverage axis and the cash axis kept"

    band_observed = any(
        c.failure_share is not None and LOW_SHARE <= c.failure_share <= HIGH_SHARE for c in scored
    )
    statement = (
        "a selection cell has a failure share between 1% and 50%"
        if band_observed
        else "no selection cell has a failure share between 1% and 50%; failure analysis rests "
        "on deterministic boundaries and reverse stress"
    )
    if dropped:
        statement += (
            f"; the limit of {MAX_RETAINED} dropped {', '.join(dropped)} by retention order, "
            "a priority the rule does not set"
        )
    return SelectionResult(tuple(retained), reasons, band_observed, statement, tuple(dropped))
