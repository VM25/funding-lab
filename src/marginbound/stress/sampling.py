"""Path plans of the study and the precision each figure achieves.

**Fixed path counts.** Every stochastic cell is given its path count in advance; nothing is
decided from simulated outcomes. A cell's paths are local identifiers of the final role
(the identifiers reserved for principal runs, disjoint from pilot, calibration and
verification paths), described by a ``PathPlan``:

* a **block plan** runs paths ``[0, N)`` arranged as consecutive seed blocks. A headline
  cell has the three independent seed blocks ``[0, 4000)``, ``[4000, 6000)`` and
  ``[6000, 8000)``; every other cell has one block. Blocks are independent because every
  path draws from its own keyed stream; the first ``n`` paths of a block plan are the
  first ``n`` paths of every cell run on it, so a cell run on ``[0, n)`` is paired with
  it path by path;
* a **selection plan** runs an explicit, increasing list of local identifiers, such as the
  paths drawn by a targeted or random paired sample;
* an **empty plan** runs nothing; it records that a conditional extension was not needed.

A plan has a name, unique within its cell, and a digest of its canonical text, so a
resumed run can verify that it continues the plan it started.

**Precision achieved.** Nothing is sized to a target. For every figure the precision that
the fixed count achieves is recorded:

* failure incidence: the exact two-sided 95% Clopper-Pearson interval, its half-width and
  the ratio of the half-width to the estimate; with no failure, the one-sided 95% upper
  bound ``1 - 0.05**(1/n)``, worded "no failure observed";
* paired difference in incidence on identical paths: the Newcombe hybrid score interval
  and its half-width against the target, the larger of 0.5 percentage points and 10% of
  the absolute difference; a target not met is stated with the half-width achieved.

Counts are numbers of paths; estimates are decimals.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.counterparty.estimators import clopper_pearson
from marginbound.reporting.paired import newcombe_interval
from marginbound.stress.cells import ROLE_CAPACITY, PathRole, role_block, role_path_ids
from marginbound.stress.summary import (
    SummaryArray,
    check_summary,
    computational_mask,
    economic_failure_mask,
    failure_mask,
    financial_mask,
    numerical_failure_mask,
)

IntArray = npt.NDArray[np.int64]

CONFIDENCE: Final = 0.95
"""Confidence of every interval: two-sided, or one-sided at zero events."""
HEADLINE_BLOCK_PATHS: Final = (4_000, 2_000, 2_000)
"""Seed blocks of a headline cell, in path order."""
HEADLINE_PATHS: Final = sum(HEADLINE_BLOCK_PATHS)
"""Paths of a headline cell."""
CELL_PATHS: Final = 2_000
"""Paths of a stochastic cell that is not a headline cell, unless its design says
otherwise."""
PAIRED_HALF_WIDTH_FLOOR: Final = 0.005
"""Smallest target half-width of a paired difference in incidence (0.5 percentage
points)."""
PAIRED_RELATIVE_HALF_WIDTH: Final = 0.10
"""Target half-width of a paired difference as a share of its absolute value, where that
is larger than the floor."""
NO_FAILURE_OBSERVED: Final = "no failure observed"
PRINCIPAL_PLAN: Final = "principal"
"""Name of a cell's block plan."""
PLAN_SCHEMA: Final = 1
"""Version of the canonical text of a plan."""

_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]*")


class SamplingError(ValueError):
    """Raised for an invalid plan, sample or precision input."""


def _count(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise SamplingError(f"{name} is an integer, got {value!r}")
    if int(value) < minimum:
        raise SamplingError(f"{name} is at least {minimum}, got {value}")
    return int(value)


def check_name(name: str, what: str = "plan name") -> str:
    """A lower-case name without separators other than ``_``, ``.`` and ``-``.

    Raises:
        SamplingError: If the name is invalid.
    """
    if not (isinstance(name, str) and _NAME.fullmatch(name)):
        raise SamplingError(f"a {what} is lower-case text, got {name!r}")
    return name


# Plans -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SeedBlock:
    """Local final-role identifiers ``[start, start + count)`` of one seed block.

    Raises:
        SamplingError: If the start is negative or the count is not positive.
    """

    start: int
    count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _count(self.start, "a block start", 0))
        object.__setattr__(self, "count", _count(self.count, "a block count", 1))
        if self.stop > ROLE_CAPACITY:
            raise SamplingError("a seed block leaves the final role's range")

    @property
    def stop(self) -> int:
        """First identifier after the block."""
        return self.start + self.count


@dataclass(frozen=True, slots=True)
class PathPlan:
    """Paths of one plan of a cell.

    Attributes:
        name: Name of the plan, unique within its cell.
        blocks: Seed blocks of a block plan, tiling ``[0, N)`` in order; empty otherwise.
        selection: Increasing local identifiers of a selection plan; empty otherwise.
        origin: Where a selection or empty plan comes from (the stored sample and its
            digest); empty for a block plan.

    A plan with neither blocks nor a selection is empty.

    Raises:
        SamplingError: If the name is invalid, both blocks and a selection are given, the
            blocks do not tile ``[0, N)`` or the selection is not increasing within the
            final role.
    """

    name: str
    blocks: tuple[SeedBlock, ...] = ()
    selection: tuple[int, ...] = ()
    origin: str = ""

    def __post_init__(self) -> None:
        check_name(self.name)
        blocks = tuple(self.blocks)
        selection = tuple(_count(v, "a local identifier", 0) for v in self.selection)
        if blocks and selection:
            raise SamplingError("a plan holds seed blocks or a selection, not both")
        position = 0
        for block in blocks:
            if not isinstance(block, SeedBlock) or block.start != position:
                raise SamplingError("seed blocks tile [0, N) in order")
            position = block.stop
        if any(b <= a for a, b in itertools.pairwise(selection)):
            raise SamplingError("a selection is strictly increasing")
        if selection and selection[-1] >= ROLE_CAPACITY:
            raise SamplingError("a selection leaves the final role's range")
        if not isinstance(self.origin, str):
            raise SamplingError("the origin of a plan is text")
        object.__setattr__(self, "blocks", blocks)
        object.__setattr__(self, "selection", selection)

    @property
    def kind(self) -> str:
        """``blocks``, ``selection`` or ``empty``."""
        if self.blocks:
            return "blocks"
        return "selection" if self.selection else "empty"

    @property
    def contiguous(self) -> bool:
        """True for a block plan: paths ``[0, N)``."""
        return bool(self.blocks)

    @property
    def path_count(self) -> int:
        """Paths of the plan."""
        if self.blocks:
            return self.blocks[-1].stop
        return len(self.selection)

    @property
    def local_ids(self) -> IntArray:
        """Local final-role identifiers, increasing."""
        if self.blocks:
            return np.arange(self.path_count, dtype=np.int64)
        return np.asarray(self.selection, dtype=np.int64)

    @property
    def path_ids(self) -> IntArray:
        """Global path identifiers, increasing."""
        return global_ids(self.local_ids)

    def block_positions(self) -> tuple[tuple[int, int], ...]:
        """Positions ``[start, stop)`` of each seed block within the plan; a selection is
        one block."""
        if self.blocks:
            return tuple((b.start, b.stop) for b in self.blocks)
        return ((0, len(self.selection)),) if self.selection else ()

    def canonical(self) -> str:
        """Canonical text of the plan."""
        return json.dumps(
            {
                "schema": PLAN_SCHEMA,
                "name": self.name,
                "kind": self.kind,
                "blocks": [[b.start, b.count] for b in self.blocks],
                "selection": list(self.selection),
                "origin": self.origin,
            },
            separators=(",", ":"),
            sort_keys=True,
        )

    @property
    def digest(self) -> str:
        """SHA-256 digest of the canonical text."""
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()

    @property
    def short_digest(self) -> str:
        """First sixteen digits of the digest; names the plan's files."""
        return self.digest[:16]

    def as_state(self) -> dict[str, object]:
        """Plain-data form, stored with the cell."""
        return {
            "schema": PLAN_SCHEMA,
            "name": self.name,
            "kind": self.kind,
            "blocks": [[b.start, b.count] for b in self.blocks],
            "selection": list(self.selection),
            "origin": self.origin,
            "path_count": self.path_count,
            "digest": self.digest,
        }

    @classmethod
    def from_state(cls, payload: Mapping[str, object]) -> PathPlan:
        """A plan from its stored form.

        Raises:
            SamplingError: If the form is invalid or its digest does not match.
        """
        try:
            if payload["schema"] != PLAN_SCHEMA:
                raise SamplingError(f"a stored plan has schema {PLAN_SCHEMA}")
            raw_blocks = payload["blocks"]
            raw_selection = payload["selection"]
            if not isinstance(raw_blocks, list) or not isinstance(raw_selection, list):
                raise SamplingError("stored blocks and selection are lists")
            plan = cls(
                name=str(payload["name"]),
                blocks=tuple(SeedBlock(int(b[0]), int(b[1])) for b in raw_blocks),
                selection=tuple(int(v) for v in raw_selection),
                origin=str(payload["origin"]),
            )
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            if isinstance(exc, SamplingError):
                raise
            raise SamplingError(f"unreadable stored plan: {exc}") from None
        if payload.get("digest") != plan.digest:
            raise SamplingError(f"stored plan {plan.name} does not match its digest")
        return plan


def global_ids(local_ids: npt.ArrayLike) -> IntArray:
    """Global path identifiers of local final-role identifiers.

    Raises:
        SamplingError: If an identifier is outside the final role.
    """
    local = np.asarray(local_ids, dtype=np.int64)
    if local.ndim != 1:
        raise SamplingError("local identifiers are one-dimensional")
    if local.shape[0] and (int(local.min()) < 0 or int(local.max()) >= ROLE_CAPACITY):
        raise SamplingError("a local identifier is outside the final role")
    first = int(role_path_ids(PathRole.FINAL, 0, 1)[0])
    result: IntArray = local + np.int64(first)
    return result


def local_ids(path_ids: npt.ArrayLike) -> IntArray:
    """Local final-role identifiers of global path identifiers.

    Raises:
        SamplingError: If an identifier is not a final-role path.
    """
    ids = np.asarray(path_ids, dtype=np.int64)
    first = int(role_path_ids(PathRole.FINAL, 0, 1)[0])
    local: IntArray = ids - np.int64(first)
    if ids.ndim != 1 or (
        local.shape[0] and (int(local.min()) < 0 or int(local.max()) >= ROLE_CAPACITY)
    ):
        raise SamplingError("a path identifier is not a final-role path")
    return local


def block_plan(sizes: Sequence[int], name: str = PRINCIPAL_PLAN) -> PathPlan:
    """Block plan of consecutive seed blocks of the given sizes from path 0.

    Raises:
        SamplingError: If a size is not positive or there is no block.
    """
    if not sizes:
        raise SamplingError("a block plan has at least one block")
    blocks: list[SeedBlock] = []
    start = 0
    for size in sizes:
        block = SeedBlock(start, _count(size, "a block size", 1))
        blocks.append(block)
        start = block.stop
    role_block(PathRole.FINAL, 0, start)
    return PathPlan(name, tuple(blocks))


def fixed_plan(count: int, name: str = PRINCIPAL_PLAN) -> PathPlan:
    """Block plan of one seed block, paths ``[0, count)``."""
    return block_plan((count,), name)


def headline_plan(name: str = PRINCIPAL_PLAN) -> PathPlan:
    """Block plan of a headline cell: three independent seed blocks of 4,000, 2,000 and
    2,000 paths."""
    return block_plan(HEADLINE_BLOCK_PATHS, name)


def selection_plan(name: str, local: npt.ArrayLike, origin: str = "") -> PathPlan:
    """Selection plan of explicit local final-role identifiers, sorted here.

    Raises:
        SamplingError: If the list is empty or repeats an identifier.
    """
    values = np.asarray(local, dtype=np.int64)
    if values.ndim != 1 or values.shape[0] < 1:
        raise SamplingError("a selection holds at least one path")
    ordered = np.sort(values)
    if np.any(np.diff(ordered) == 0):
        raise SamplingError("a selection repeats a path")
    return PathPlan(name, selection=tuple(int(v) for v in ordered), origin=origin)


def empty_plan(name: str, origin: str) -> PathPlan:
    """A plan that runs nothing, with the reason in its origin."""
    if not origin.strip():
        raise SamplingError("an empty plan states its origin")
    return PathPlan(name, origin=origin)


# Precision achieved ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IncidencePrecision:
    """Failure incidence of a set of paths with the precision it achieves.

    Attributes:
        paths: Paths.
        financial: Paths with a financial status, the denominator.
        computational: Paths with a non-financial status.
        events: Liquidity failures under the contractual definition.
        numerical_events: Of those, failures with an unmet amount below 1e-6.
        economic_events: Of those, failures with an unmet amount of at least 1e-6.
        estimate: ``events / financial``; NaN without a financial path.
        lower: Clopper-Pearson lower limit; 0 for the one-sided bound.
        upper: Clopper-Pearson upper limit, or the one-sided upper bound at zero events.
        one_sided: True at zero events.
        half_width: Half the two-sided interval's width; NaN for the one-sided bound.
        relative_half_width: ``half_width / estimate``; NaN at zero events.
        level: Confidence level.
        wording: "no failure observed" at zero events; None otherwise.
    """

    paths: int
    financial: int
    computational: int
    events: int
    numerical_events: int
    economic_events: int
    estimate: float
    lower: float
    upper: float
    one_sided: bool
    half_width: float
    relative_half_width: float
    level: float
    wording: str | None

    def as_record(self) -> dict[str, object]:
        """Plain-data form; NaN written as None."""
        return {
            "paths": self.paths,
            "financial": self.financial,
            "computational": self.computational,
            "events": self.events,
            "numerical_events": self.numerical_events,
            "economic_events": self.economic_events,
            "estimate": _finite(self.estimate),
            "lower": _finite(self.lower),
            "upper": _finite(self.upper),
            "one_sided": self.one_sided,
            "half_width": _finite(self.half_width),
            "relative_half_width": _finite(self.relative_half_width),
            "level": self.level,
            "wording": self.wording,
        }


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def incidence_precision(rows: SummaryArray, level: float = CONFIDENCE) -> IncidencePrecision:
    """Failure incidence of summary rows with its exact interval.

    Raises:
        SamplingError: If the rows are not a summary array.
    """
    array = check_summary(rows)
    financial = financial_mask(array)
    n = int(np.count_nonzero(financial))
    events = int(np.count_nonzero(failure_mask(array)))
    numerical = int(np.count_nonzero(numerical_failure_mask(array)))
    economic = int(np.count_nonzero(economic_failure_mask(array)))
    computational = int(np.count_nonzero(computational_mask(array)))
    nan = math.nan
    if n == 0:
        return IncidencePrecision(
            int(array.shape[0]),
            0,
            computational,
            0,
            0,
            0,
            nan,
            nan,
            nan,
            False,
            nan,
            nan,
            level,
            None,
        )
    exact = clopper_pearson(events, n, level)
    half = nan if exact.one_sided else (exact.upper - exact.lower) / 2.0
    relative = half / exact.estimate if events > 0 else nan
    return IncidencePrecision(
        paths=int(array.shape[0]),
        financial=n,
        computational=computational,
        events=events,
        numerical_events=numerical,
        economic_events=economic,
        estimate=exact.estimate,
        lower=exact.lower,
        upper=exact.upper,
        one_sided=exact.one_sided,
        half_width=half,
        relative_half_width=relative,
        level=level,
        wording=NO_FAILURE_OBSERVED if events == 0 else None,
    )


def paired_target(difference: float) -> float:
    """Target half-width of a paired difference in incidence: the larger of 0.5
    percentage points and 10% of the absolute difference."""
    if not math.isfinite(difference):
        return PAIRED_HALF_WIDTH_FLOOR
    return max(PAIRED_HALF_WIDTH_FLOOR, PAIRED_RELATIVE_HALF_WIDTH * abs(difference))


@dataclass(frozen=True, slots=True)
class PairedPrecision:
    """Paired difference in incidence ``other - base`` on identical paths with the
    precision it achieves.

    Attributes:
        pairs: Paths with a financial status in both arms.
        excluded: Paths with a non-financial status in either arm.
        both: Pairs failing in both arms.
        other_only: Pairs failing in the other arm only.
        base_only: Pairs failing in the base arm only.
        neither: Pairs failing in neither arm.
        difference: ``(other_only - base_only) / pairs``.
        lower: Lower limit of the Newcombe hybrid score interval.
        upper: Upper limit.
        half_width: Half the interval's width.
        target: Target half-width.
        target_met: Whether the half-width is at most the target.
        level: Confidence level.
        wording: "no failure observed" when neither arm fails on any pair.
    """

    pairs: int
    excluded: int
    both: int
    other_only: int
    base_only: int
    neither: int
    difference: float
    lower: float
    upper: float
    half_width: float
    target: float
    target_met: bool
    level: float
    wording: str | None

    def as_record(self) -> dict[str, object]:
        """Plain-data form; NaN written as None."""
        return {
            "pairs": self.pairs,
            "excluded": self.excluded,
            "both": self.both,
            "other_only": self.other_only,
            "base_only": self.base_only,
            "neither": self.neither,
            "difference": _finite(self.difference),
            "lower": _finite(self.lower),
            "upper": _finite(self.upper),
            "half_width": _finite(self.half_width),
            "target": self.target,
            "target_met": self.target_met,
            "level": self.level,
            "wording": self.wording,
        }


def paired_precision(
    base: SummaryArray, other: SummaryArray, level: float = CONFIDENCE
) -> PairedPrecision:
    """Paired difference in incidence between two arms on identical paths.

    Raises:
        SamplingError: If the arms hold different paths or no pair is financial in both.
    """
    first = check_summary(base)
    second = check_summary(other)
    if first.shape != second.shape or not np.array_equal(first["path_id"], second["path_id"]):
        raise SamplingError("a paired difference compares the arms on identical paths")
    keep = financial_mask(first) & financial_mask(second)
    n = int(np.count_nonzero(keep))
    if n == 0:
        raise SamplingError("no path has a financial status in both arms")
    yb = failure_mask(first)[keep]
    yo = failure_mask(second)[keep]
    both = int(np.count_nonzero(yb & yo))
    other_only = int(np.count_nonzero(yo & ~yb))
    base_only = int(np.count_nonzero(yb & ~yo))
    neither = n - both - other_only - base_only
    lower, upper = newcombe_interval(both, other_only, base_only, neither, level)
    difference = (other_only - base_only) / n
    half = (upper - lower) / 2.0
    target = paired_target(difference)
    return PairedPrecision(
        pairs=n,
        excluded=int(first.shape[0]) - n,
        both=both,
        other_only=other_only,
        base_only=base_only,
        neither=neither,
        difference=difference,
        lower=lower,
        upper=upper,
        half_width=half,
        target=target,
        target_met=bool(half <= target),
        level=level,
        wording=NO_FAILURE_OBSERVED if both + other_only + base_only == 0 else None,
    )


def plan_precision(plan: PathPlan, rows: SummaryArray) -> dict[str, object]:
    """Precision of a plan's incidence over all its paths and in each seed block.

    Raises:
        SamplingError: If the rows are not the plan's paths in order.
    """
    array = check_summary(rows)
    if not np.array_equal(array["path_id"], plan.path_ids):
        raise SamplingError(f"the rows are not the paths of plan {plan.name}")
    record: dict[str, object] = {
        "plan": plan.name,
        "kind": plan.kind,
        "digest": plan.digest,
        "path_count": plan.path_count,
        "all": incidence_precision(array).as_record() if plan.path_count else None,
    }
    if plan.contiguous:
        record["blocks"] = [
            {"start": start, "stop": stop, **incidence_precision(array[start:stop]).as_record()}
            for start, stop in plan.block_positions()
        ]
    return record


__all__ = [
    "CELL_PATHS",
    "CONFIDENCE",
    "HEADLINE_BLOCK_PATHS",
    "HEADLINE_PATHS",
    "NO_FAILURE_OBSERVED",
    "PAIRED_HALF_WIDTH_FLOOR",
    "PAIRED_RELATIVE_HALF_WIDTH",
    "PLAN_SCHEMA",
    "PRINCIPAL_PLAN",
    "IncidencePrecision",
    "PairedPrecision",
    "PathPlan",
    "SamplingError",
    "SeedBlock",
    "block_plan",
    "check_name",
    "empty_plan",
    "fixed_plan",
    "global_ids",
    "headline_plan",
    "incidence_precision",
    "local_ids",
    "paired_precision",
    "paired_target",
    "plan_precision",
    "selection_plan",
]
