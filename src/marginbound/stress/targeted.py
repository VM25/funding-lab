"""Targeted and random paired samples of a cell's paths, drawn from stored summaries.

A contract-term variant or the optimised policy is compared with a reference cell on
identical paths. Where running the comparison arm on every path of the reference cell is
not needed, it runs on a sample of them, and every estimate weights the sampled paths by
the inverse of their inclusion probabilities.

**Targeted paired sample.** From the stored per-path summaries of the reference cell under
the reference policies (the *population*, ``N`` paths):

* the **certainty stratum** holds every path on which the reference fails under any of the
  design's failure policies, together with the ``lowest_headroom`` paths with the lowest
  daily minimum headroom under the headroom policy (ties broken by path identifier; paths
  with a non-financial status have no headroom and are not ranked). It is taken whole,
  inclusion probability 1, unless the design caps it: a stratum larger than the cap is
  sampled with equal probability without replacement, ``cap / M``;
* the **random stratum** holds ``random_paths`` paths drawn with equal probability without
  replacement from the rest of the population, ``N_r`` paths: inclusion probability
  ``n_r / N_r``.

**Random paired sample.** ``paths`` paths drawn with equal probability without replacement
from the whole population, ``n / N``, or from one stratum of another sample, in which case
the inclusion probability is that stratum's times ``n / M``.

Every draw comes from a keyed Philox stream reserved for it, named after the holding cell,
the sample and the stratum, and is made in the coordinating process from paths sorted by
identifier: the sample is reproducible and does not depend on the number of workers or
the order of work. A sample is stored with its holding cell (the reference cell under the
headroom policy, or the population cell) with every selected path's stratum and inclusion
probability and every stratum's size; a resumed run reuses it unchanged.

**Escalation.** Fixed in advance for the designs that declare it: if any path of the random
stratum (the whole sample of a random design) changes its failure outcome under a variant
(against the reference under the same policy), the variant is run on every path of the
cell. ``EscalationPlan`` resolves to the paths of the population outside the sample, or to
an empty plan.

**Unsampled remainder.** When no sampled path of the random stratum changes its outcome,
the possible contribution of the unsampled remainder to a change in incidence is bounded,
one-sided at 95%, by ``(N_r / N) (1 - 0.05**(1 / n_r))``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.market.streams import PRODUCTION, ROOT_SEED, stream_key
from marginbound.stress.cells import Cell, differing_fields
from marginbound.stress.runner import PlanSpec, read_cell_rows, stored_plan
from marginbound.stress.sampling import (
    CONFIDENCE,
    PRINCIPAL_PLAN,
    PathPlan,
    SamplingError,
    check_name,
    empty_plan,
    local_ids,
    selection_plan,
)
from marginbound.stress.storage import StudyStore
from marginbound.stress.summary import SummaryArray, check_summary, failure_mask, financial_mask

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]

TARGETED_SOURCE: Final = "targeted"
"""Prefix of the stream source of every sample draw."""
SAMPLE_STATE_PREFIX: Final = "sample."
"""Prefix of the state that stores a sample with its holding cell."""
ESCALATION_STATE_PREFIX: Final = "escalation."
"""Prefix of the state that stores an escalation decision with each variant cell."""
SAMPLE_SCHEMA: Final = 1


class TargetedError(ValueError):
    """Raised for an invalid design, population, stored sample or escalation input."""


class Stratum(StrEnum):
    """Strata of a sample."""

    CERTAINTY = "certainty"
    RANDOM = "random"


def _positive(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TargetedError(f"{name} is a positive integer, got {value!r}")
    return value


def _integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TargetedError(f"a stored count is an integer, got {value!r}")
    return value


# Designs -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TargetedDesign:
    """A targeted paired sample.

    Attributes:
        name: Name of the design, lower-case.
        failure_policies: Reference policies whose failures enter the certainty stratum.
        headroom_policy: Reference policy whose minimum headroom ranks the paths.
        lowest_headroom: Paths of lowest minimum headroom in the certainty stratum.
        random_paths: Paths of the random stratum.
        certainty_cap: Largest certainty stratum; a larger one is sampled with equal
            probability. None for no cap.
        escalate: Whether a changed failure outcome in the random stratum extends the
            variant to every path of the cell.

    Raises:
        TargetedError: If a field is invalid.
    """

    name: str
    failure_policies: tuple[str, ...]
    headroom_policy: str
    lowest_headroom: int
    random_paths: int
    certainty_cap: int | None = None
    escalate: bool = False

    def __post_init__(self) -> None:
        try:
            check_name(self.name, "design name")
        except SamplingError as exc:
            raise TargetedError(str(exc)) from None
        policies = tuple(self.failure_policies)
        if not policies or len(set(policies)) != len(policies):
            raise TargetedError("a targeted design names distinct failure policies")
        object.__setattr__(self, "failure_policies", policies)
        _positive(self.lowest_headroom, "lowest_headroom")
        _positive(self.random_paths, "random_paths")
        if self.certainty_cap is not None:
            _positive(self.certainty_cap, "certainty_cap")
        if not isinstance(self.escalate, bool):
            raise TargetedError("escalate is a bool")

    @property
    def policies(self) -> tuple[str, ...]:
        """Every reference policy the design reads."""
        extra = () if self.headroom_policy in self.failure_policies else (self.headroom_policy,)
        return (*self.failure_policies, *extra)

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "kind": "targeted",
            "name": self.name,
            "failure_policies": list(self.failure_policies),
            "headroom_policy": self.headroom_policy,
            "lowest_headroom": self.lowest_headroom,
            "random_paths": self.random_paths,
            "certainty_cap": self.certainty_cap,
            "escalate": self.escalate,
        }


@dataclass(frozen=True, slots=True)
class RandomDesign:
    """A random paired sample.

    Attributes:
        name: Name of the design, lower-case.
        paths: Paths drawn.
        within: Stratum of a parent sample to draw from; None to draw from the whole
            population.
        escalate: Whether a changed failure outcome on a drawn path extends the variant to
            every path of the cell.

    Raises:
        TargetedError: If a field is invalid.
    """

    name: str
    paths: int
    within: Stratum | None = None
    escalate: bool = False

    def __post_init__(self) -> None:
        try:
            check_name(self.name, "design name")
        except SamplingError as exc:
            raise TargetedError(str(exc)) from None
        _positive(self.paths, "paths")
        if self.within is not None:
            object.__setattr__(self, "within", Stratum(self.within))
        if not isinstance(self.escalate, bool):
            raise TargetedError("escalate is a bool")
        if self.escalate and self.within is not None:
            raise TargetedError("the escalation rule applies to a sample of the whole cell")

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "kind": "random",
            "name": self.name,
            "paths": self.paths,
            "within": None if self.within is None else str(self.within),
            "escalate": self.escalate,
        }


CONTRACT_TERM_SAMPLE: Final = TargetedDesign(
    name="terms",
    failure_policies=("waterfall", "buffer"),
    headroom_policy="waterfall",
    lowest_headroom=500,
    random_paths=1_000,
    certainty_cap=None,
    escalate=True,
)
"""Contract-term variants under tightened funding, and the standby limit 0 beside the
full-sample headline cell: failures under the waterfall or buffer policy and the 500
lowest-headroom paths under waterfall, whole; 1,000 random paths from the rest; extended
to every path when a random path changes its outcome."""
OPTIMISED_SAMPLE: Final = TargetedDesign(
    name="optimised",
    failure_policies=("waterfall", "buffer", "borrowed_buffer"),
    headroom_policy="waterfall",
    lowest_headroom=500,
    random_paths=600,
    certainty_cap=500,
    escalate=False,
)
"""The optimised policy against the rule policies: failures under the waterfall, buffer or
borrowed-buffer policy and the 500 lowest-headroom paths under waterfall, at most 500 of
them drawn with equal probability; 600 random paths from the rest."""
SEVERE_TERM_SAMPLE: Final = RandomDesign("terms", 2_000, escalate=True)
"""Contract-term variants under severe funding: 2,000 random paths, extended to every path
when a drawn path changes its outcome."""
STANDBY_SAMPLE: Final = RandomDesign("standby", 2_000, escalate=True)
"""Standby limit 0 beside the 6.4x headline cell: 2,000 random paths, extended to every
path when a drawn path changes its outcome."""
OPTIMISED_COST_SAMPLE: Final = RandomDesign("optimised_cost", 300)
"""The optimised policy under normal funding with the full-sample covariance: 300 random
paths for cost and terminal liquidity."""
FORECAST_SAMPLE: Final = RandomDesign("forecast", 200, Stratum.CERTAINTY)
"""Forecast sensitivities of the optimised policy: 200 paths of the certainty stratum of
the optimised sample."""


# Samples -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SampledStratum:
    """One stratum of a sample.

    Attributes:
        name: Stratum name.
        population: Paths of the population in the stratum, ``N_h``.
        sampled: Paths drawn from it, ``n_h``.
        inclusion_probability: Probability that a path of the stratum is drawn: the
            product of the stages for a sample drawn within another.
        taken_whole: True when every path of the stratum is drawn.
    """

    name: str
    population: int
    sampled: int
    inclusion_probability: float
    taken_whole: bool

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "name": self.name,
            "population": self.population,
            "sampled": self.sampled,
            "inclusion_probability": self.inclusion_probability,
            "taken_whole": self.taken_whole,
        }


def population_digest(path_ids: npt.ArrayLike) -> str:
    """SHA-256 digest of a population's path identifiers in order."""
    ids = np.ascontiguousarray(np.asarray(path_ids, dtype="<i8"))
    return hashlib.sha256(ids.tobytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class PathSample:
    """A sample of a cell's paths with its design weights.

    Attributes:
        name: Name of the sample, the plan name of the arms run on it.
        holder: Key of the cell it is stored with.
        design: The design's plain-data form.
        population_count: Paths of the population, ``N``.
        population_digest: Digest of the population's identifiers.
        strata: Every stratum, in the order of ``Stratum``.
        path_ids: Selected global path identifiers, increasing.
        path_strata: Stratum of each selected path.
        inclusion: Inclusion probability of each selected path.
        criteria: How the certainty stratum was formed (counts by policy, the headroom
            threshold), or the parent sample of a sample drawn within another.
        root_seed: Root seed of the draw streams.
    """

    name: str
    holder: str
    design: Mapping[str, object]
    population_count: int
    population_digest: str
    strata: tuple[SampledStratum, ...]
    path_ids: tuple[int, ...]
    path_strata: tuple[str, ...]
    inclusion: tuple[float, ...]
    criteria: Mapping[str, object] = field(default_factory=dict)
    root_seed: int = ROOT_SEED

    def __post_init__(self) -> None:
        n = len(self.path_ids)
        if len(self.path_strata) != n or len(self.inclusion) != n:
            raise TargetedError("every selected path has a stratum and a probability")
        if any(b <= a for a, b in itertools.pairwise(self.path_ids)):
            raise TargetedError("selected paths are increasing")
        if any(not (0.0 < p <= 1.0) for p in self.inclusion):
            raise TargetedError("inclusion probabilities lie in (0, 1]")

    @property
    def weights(self) -> FloatArray:
        """Inverse-probability weight of each selected path."""
        return 1.0 / np.asarray(self.inclusion, dtype=np.float64)

    def ids(self) -> IntArray:
        """Selected global path identifiers."""
        return np.asarray(self.path_ids, dtype=np.int64)

    def stratum(self, name: Stratum | str) -> SampledStratum:
        """A stratum by name.

        Raises:
            TargetedError: If the sample has no such stratum.
        """
        for item in self.strata:
            if item.name == str(name):
                return item
        raise TargetedError(f"sample {self.name} has no {name} stratum")

    def stratum_ids(self, name: Stratum | str) -> IntArray:
        """Selected identifiers of one stratum."""
        mask = np.asarray([s == str(name) for s in self.path_strata], dtype=np.bool_)
        return self.ids()[mask]

    def stratum_inclusion(self, name: Stratum | str) -> FloatArray:
        """Inclusion probabilities of the selected paths of one stratum."""
        mask = np.asarray([s == str(name) for s in self.path_strata], dtype=np.bool_)
        return np.asarray(self.inclusion, dtype=np.float64)[mask]

    def canonical(self) -> str:
        """Canonical text of the sample."""
        return json.dumps(self._record(), separators=(",", ":"), sort_keys=True)

    @property
    def digest(self) -> str:
        """SHA-256 digest of the canonical text."""
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()

    def _record(self) -> dict[str, object]:
        return {
            "schema": SAMPLE_SCHEMA,
            "name": self.name,
            "holder": self.holder,
            "design": dict(self.design),
            "population_count": self.population_count,
            "population_digest": self.population_digest,
            "strata": [s.as_record() for s in self.strata],
            "path_ids": list(self.path_ids),
            "path_strata": list(self.path_strata),
            "inclusion": list(self.inclusion),
            "criteria": dict(self.criteria),
            "root_seed": self.root_seed,
        }

    def as_state(self) -> dict[str, object]:
        """Plain-data form with its digest, stored with the holding cell."""
        return {**self._record(), "digest": self.digest}

    @classmethod
    def from_state(cls, payload: Mapping[str, object]) -> PathSample:
        """A sample from its stored form.

        Raises:
            TargetedError: If the form is invalid or its digest does not match.
        """
        try:
            if payload["schema"] != SAMPLE_SCHEMA:
                raise TargetedError(f"a stored sample has schema {SAMPLE_SCHEMA}")
            strata_raw = payload["strata"]
            ids_raw = payload["path_ids"]
            strata_names = payload["path_strata"]
            inclusion_raw = payload["inclusion"]
            design = payload["design"]
            criteria = payload["criteria"]
            if not (
                isinstance(strata_raw, list)
                and isinstance(ids_raw, list)
                and isinstance(strata_names, list)
                and isinstance(inclusion_raw, list)
                and isinstance(design, Mapping)
                and isinstance(criteria, Mapping)
            ):
                raise TargetedError("a stored sample has lists and records in place")
            strata = tuple(
                SampledStratum(
                    str(s["name"]),
                    int(s["population"]),
                    int(s["sampled"]),
                    float(s["inclusion_probability"]),
                    bool(s["taken_whole"]),
                )
                for s in strata_raw
            )
            sample = cls(
                name=str(payload["name"]),
                holder=str(payload["holder"]),
                design=dict(design),
                population_count=_integer(payload["population_count"]),
                population_digest=str(payload["population_digest"]),
                strata=strata,
                path_ids=tuple(int(v) for v in ids_raw),
                path_strata=tuple(str(v) for v in strata_names),
                inclusion=tuple(float(v) for v in inclusion_raw),
                criteria=dict(criteria),
                root_seed=_integer(payload["root_seed"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, TargetedError):
                raise
            raise TargetedError(f"unreadable stored sample: {exc}") from None
        if payload.get("digest") != sample.digest:
            raise TargetedError(f"stored sample {sample.name} does not match its digest")
        return sample

    def plan(self) -> PathPlan:
        """Selection plan of the sample's paths, named after the sample, with the sample's
        holder and digest as its origin."""
        holder = Cell.from_key(self.holder).short_hash
        origin = f"{SAMPLE_STATE_PREFIX}{self.name}@{holder}:{self.digest[:16]}"
        return selection_plan(self.name, local_ids(self.ids()), origin)


def sample_generator(
    holder: Cell, name: str, stratum: Stratum | str, *, root_seed: int = ROOT_SEED
) -> np.random.Generator:
    """Generator of a sample's draw in one stratum: Philox keyed by the stream key of
    ``targeted.<holder hash>.<sample>.<stratum>`` under the production purpose."""
    source = f"{TARGETED_SOURCE}.{holder.short_hash}.{name}.{stratum}"
    return np.random.Generator(np.random.Philox(key=stream_key(root_seed, source, PRODUCTION)))


def _draw(candidates: IntArray, count: int, generator: np.random.Generator) -> IntArray:
    """Equal-probability draw without replacement of ``count`` of the candidates (sorted);
    every candidate when there are not more."""
    if count >= candidates.shape[0]:
        return candidates.copy()
    chosen = generator.choice(candidates.shape[0], size=count, replace=False)
    result: IntArray = np.sort(candidates[np.asarray(chosen, dtype=np.int64)])
    return result


def _population(references: Mapping[str, SummaryArray]) -> IntArray:
    arrays = [check_summary(rows) for rows in references.values()]
    if not arrays or arrays[0].shape[0] < 1:
        raise TargetedError("a population holds at least one path")
    ids = np.asarray(arrays[0]["path_id"], dtype=np.int64)
    for array in arrays[1:]:
        if not np.array_equal(array["path_id"], ids):
            raise TargetedError("the reference arms hold different paths")
    if np.any(np.diff(ids) <= 0):
        raise TargetedError("population paths are increasing")
    return ids


def draw_targeted(
    design: TargetedDesign,
    references: Mapping[str, SummaryArray],
    *,
    holder: Cell,
    name: str | None = None,
    root_seed: int = ROOT_SEED,
) -> PathSample:
    """Draw a targeted paired sample from the reference arms' summaries.

    Args:
        design: The design.
        references: Summary rows of the reference cell under each policy the design
            reads, on identical paths.
        holder: Cell the sample is stored with.
        name: Name of the sample; ``targeted.<design name>`` when None.
        root_seed: Root seed of the draw streams.

    Raises:
        TargetedError: If a policy is missing or the arms hold different paths.
    """
    missing = [p for p in design.policies if p not in references]
    if missing:
        raise TargetedError(f"the reference arms lack the policies {missing}")
    chosen = {p: check_summary(references[p]) for p in design.policies}
    ids = _population(chosen)
    total = int(ids.shape[0])
    label = name or f"targeted.{design.name}"
    failing = np.zeros(total, dtype=np.bool_)
    failing_by_policy: dict[str, int] = {}
    non_financial: dict[str, int] = {}
    for policy in design.policies:
        rows = chosen[policy]
        non_financial[policy] = int(np.count_nonzero(~financial_mask(rows)))
        if policy in design.failure_policies:
            mask = failure_mask(rows)
            failing_by_policy[policy] = int(np.count_nonzero(mask))
            failing |= mask
    headroom = np.asarray(chosen[design.headroom_policy]["min_headroom"], dtype=np.float64)
    ranked = np.flatnonzero(np.isfinite(headroom))
    order = ranked[np.lexsort((ids[ranked], headroom[ranked]))]
    lowest = order[: design.lowest_headroom]
    low_mask = np.zeros(total, dtype=np.bool_)
    low_mask[lowest] = True
    candidates_mask = failing | low_mask
    candidates = ids[candidates_mask]
    remainder = ids[~candidates_mask]
    m = int(candidates.shape[0])
    n_rem = int(remainder.shape[0])
    cap = design.certainty_cap
    if cap is not None and m > cap:
        certain = _draw(
            candidates,
            cap,
            sample_generator(holder, label, Stratum.CERTAINTY, root_seed=root_seed),
        )
        p_certain = cap / m
    else:
        certain = candidates
        p_certain = 1.0
    drawn = _draw(
        remainder,
        min(design.random_paths, n_rem),
        sample_generator(holder, label, Stratum.RANDOM, root_seed=root_seed),
    )
    p_random = drawn.shape[0] / n_rem if n_rem else 1.0
    strata = (
        SampledStratum(
            str(Stratum.CERTAINTY), m, int(certain.shape[0]), p_certain, p_certain == 1.0
        ),
        SampledStratum(
            str(Stratum.RANDOM), n_rem, int(drawn.shape[0]), p_random, int(drawn.shape[0]) == n_rem
        ),
    )
    selected = np.concatenate([certain, drawn])
    labels = np.asarray(
        [str(Stratum.CERTAINTY)] * certain.shape[0] + [str(Stratum.RANDOM)] * drawn.shape[0]
    )
    probabilities = np.concatenate(
        [np.full(certain.shape[0], p_certain), np.full(drawn.shape[0], p_random)]
    )
    order_selected = np.argsort(selected, kind="stable")
    threshold = float(headroom[lowest[-1]]) if lowest.shape[0] else math.nan
    criteria: dict[str, object] = {
        "failing_by_policy": failing_by_policy,
        "failing_any": int(np.count_nonzero(failing)),
        "lowest_headroom": int(lowest.shape[0]),
        "headroom_threshold": threshold if math.isfinite(threshold) else None,
        "non_financial_by_policy": non_financial,
    }
    return PathSample(
        name=label,
        holder=holder.key,
        design=design.as_record(),
        population_count=total,
        population_digest=population_digest(ids),
        strata=strata,
        path_ids=tuple(int(v) for v in selected[order_selected]),
        path_strata=tuple(str(v) for v in labels[order_selected]),
        inclusion=tuple(float(v) for v in probabilities[order_selected]),
        criteria=criteria,
        root_seed=root_seed,
    )


def draw_random(
    design: RandomDesign,
    population: npt.ArrayLike,
    *,
    holder: Cell,
    parent: PathSample | None = None,
    name: str | None = None,
    root_seed: int = ROOT_SEED,
) -> PathSample:
    """Draw a random paired sample of a population, or of one stratum of a parent sample.

    Args:
        design: The design.
        population: Global path identifiers of the population, increasing.
        holder: Cell the sample is stored with.
        parent: Sample whose stratum ``design.within`` is drawn from.
        name: Name of the sample; ``random.<design name>`` when None.
        root_seed: Root seed of the draw streams.

    Raises:
        TargetedError: If the population is invalid or the parent does not fit.
    """
    ids = np.asarray(population, dtype=np.int64)
    if ids.ndim != 1 or ids.shape[0] < 1 or np.any(np.diff(ids) <= 0):
        raise TargetedError("a population holds increasing path identifiers")
    label = name or f"random.{design.name}"
    if design.within is None:
        if parent is not None:
            raise TargetedError("a sample of the whole population has no parent")
        frame = ids
        base = 1.0
        criteria: dict[str, object] = {}
    else:
        if parent is None:
            raise TargetedError(f"a sample within the {design.within} stratum names its parent")
        if parent.population_digest != population_digest(ids):
            raise TargetedError("the parent sample is of another population")
        frame = parent.stratum_ids(design.within)
        inclusion = np.unique(parent.stratum_inclusion(design.within))
        if frame.shape[0] < 1 or inclusion.shape[0] != 1:
            raise TargetedError("the parent stratum is non-empty and of one probability")
        base = float(inclusion[0])
        criteria = {
            "parent": parent.name,
            "parent_digest": parent.digest,
            "within": str(design.within),
        }
    count = min(design.paths, int(frame.shape[0]))
    drawn = _draw(
        frame, count, sample_generator(holder, label, Stratum.RANDOM, root_seed=root_seed)
    )
    probability = base * count / int(frame.shape[0])
    stratum = SampledStratum(
        str(Stratum.RANDOM),
        int(frame.shape[0]),
        count,
        probability,
        count == int(frame.shape[0]) and base == 1.0,
    )
    return PathSample(
        name=label,
        holder=holder.key,
        design=design.as_record(),
        population_count=int(ids.shape[0]),
        population_digest=population_digest(ids),
        strata=(stratum,),
        path_ids=tuple(int(v) for v in drawn),
        path_strata=(str(Stratum.RANDOM),) * count,
        inclusion=(probability,) * count,
        criteria=criteria,
        root_seed=root_seed,
    )


def remainder_bound(
    remainder: int, population: int, sampled: int, level: float = CONFIDENCE
) -> float:
    """One-sided bound on the contribution of an unsampled remainder to a change in
    incidence when no sampled path of it changes: ``(N_r / N) (1 - (1 - level)**(1/n_r))``.

    Args:
        remainder: Paths of the remainder, ``N_r``.
        population: Paths of the population, ``N``.
        sampled: Paths sampled from the remainder, ``n_r``.
        level: One-sided confidence.

    Raises:
        TargetedError: If the counts or the level are invalid.
    """
    if not (0 <= remainder <= population and population >= 1 and 0 <= sampled <= remainder):
        raise TargetedError("counts satisfy 0 <= n_r <= N_r <= N and N >= 1")
    if not 0.0 < level < 1.0:
        raise TargetedError("a confidence level is in (0, 1)")
    if remainder == 0:
        return 0.0
    if sampled == 0:
        return remainder / population
    miss = math.pow(1.0 - level, 1.0 / sampled)
    return (remainder / population) * (1.0 - miss)


# Escalation ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Escalation:
    """The escalation rule applied to a variant's random stratum.

    Attributes:
        sample: Name of the sample.
        sample_digest: Digest of the sample.
        compared: Random-stratum comparisons made (paths times arm pairs).
        changed: Random-stratum paths on which some arm changes its failure outcome.
        unknown: Comparisons with a non-financial status in either arm.
        rule: Whether the design declares the escalation rule.
    """

    sample: str
    sample_digest: str
    compared: int
    changed: tuple[int, ...]
    unknown: int
    rule: bool

    @property
    def escalate(self) -> bool:
        """True when the rule applies and some random path changed its outcome."""
        return self.rule and bool(self.changed)

    def as_state(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "sample": self.sample,
            "sample_digest": self.sample_digest,
            "compared": self.compared,
            "changed": list(self.changed),
            "unknown": self.unknown,
            "rule": self.rule,
            "escalate": self.escalate,
        }


def escalation_decision(
    sample: PathSample, pairs: Sequence[tuple[SummaryArray, SummaryArray]], *, rule: bool
) -> Escalation:
    """Compare a variant with the reference on the random stratum of a sample.

    Args:
        sample: The sample.
        pairs: For each policy, the reference rows and the variant rows; each covers at
            least the random stratum.
        rule: Whether the escalation rule is declared.

    Raises:
        TargetedError: If an arm lacks a random-stratum path.
    """
    if not pairs:
        raise TargetedError("an escalation compares at least one pair of arms")
    stratum = sample.stratum_ids(Stratum.RANDOM)
    changed: set[int] = set()
    unknown = 0
    for reference, variant in pairs:
        rows = []
        for arm in (check_summary(reference), check_summary(variant)):
            position = np.searchsorted(arm["path_id"], stratum)
            inside = position < arm.shape[0]
            if not (np.all(inside) and np.array_equal(arm["path_id"][position[inside]], stratum)):
                raise TargetedError("an arm lacks a path of the random stratum")
            rows.append(arm[position])
        base, other = rows
        known = financial_mask(base) & financial_mask(other)
        unknown += int(np.count_nonzero(~known))
        moved = known & (failure_mask(base) != failure_mask(other))
        changed.update(int(v) for v in stratum[moved])
    return Escalation(
        sample=sample.name,
        sample_digest=sample.digest,
        compared=int(stratum.shape[0]) * len(pairs),
        changed=tuple(sorted(changed)),
        unknown=unknown,
        rule=rule,
    )


# Deferred plans ------------------------------------------------------------------------------


def sample_state_name(name: str) -> str:
    """State name of a stored sample."""
    return f"{SAMPLE_STATE_PREFIX}{name}"


def stored_sample(store: StudyStore, holder: Cell, name: str) -> PathSample | None:
    """A sample stored with its holding cell; None when absent."""
    payload = store.read_state(holder, sample_state_name(name))
    return None if payload is None else PathSample.from_state(payload)


def _population_plan(store: StudyStore, cell: Cell, name: str) -> PathPlan:
    plan = stored_plan(store, cell, name)
    if plan is None:
        raise TargetedError(f"plan {name} of {cell.short_hash} is not stored")
    return plan


def _keep_or_store(store: StudyStore, holder: Cell, sample: PathSample) -> PathSample:
    """The stored sample if there is one (it must equal the new draw's design and
    population), otherwise the new draw, stored."""
    existing = stored_sample(store, holder, sample.name)
    if existing is None:
        store.write_state(holder, sample_state_name(sample.name), sample.as_state())
        return sample
    if (
        existing.design != sample.design
        or existing.population_digest != sample.population_digest
        or existing.root_seed != sample.root_seed
    ):
        raise TargetedError(f"stored sample {sample.name} was drawn from another design")
    return existing


@dataclass(frozen=True, slots=True)
class TargetedPlan:
    """Deferred plan of an arm run on a targeted paired sample of a reference cell.

    Attributes:
        design: The design.
        references: The reference cell under each policy the design reads.
        population: Plan of the reference cells that forms the population.
        root_seed: Root seed of the draw streams.

    Raises:
        TargetedError: If the references do not match the design.
    """

    design: TargetedDesign
    references: tuple[Cell, ...]
    population: str = PRINCIPAL_PLAN
    root_seed: int = ROOT_SEED

    def __post_init__(self) -> None:
        references = tuple(self.references)
        policies = [cell.policy for cell in references]
        if sorted(policies) != sorted(self.design.policies):
            raise TargetedError(
                f"the reference cells run the policies {sorted(self.design.policies)}"
            )
        for cell in references[1:]:
            if not differing_fields(references[0], cell) <= {"policy"}:
                raise TargetedError("the reference cells differ in their policy only")
        object.__setattr__(self, "references", references)

    @property
    def name(self) -> str:
        """Plan and sample name."""
        return f"targeted.{self.design.name}"

    @property
    def holder(self) -> Cell:
        """The reference cell under the headroom policy, which stores the sample."""
        return next(c for c in self.references if c.policy == self.design.headroom_policy)

    @property
    def requires(self) -> tuple[tuple[Cell, str], ...]:
        """The population plan of every reference cell."""
        return tuple((cell, self.population) for cell in self.references)

    @property
    def expected_paths(self) -> int:
        """Paths expected before the draw: the lowest-headroom paths (or the cap) and the
        random stratum."""
        certain = self.design.certainty_cap or self.design.lowest_headroom
        return certain + self.design.random_paths

    def sample(self, store: StudyStore) -> PathSample:
        """The stored sample, or a new draw from the stored reference summaries."""
        existing = stored_sample(store, self.holder, self.name)
        if existing is not None:
            return existing
        references = {
            cell.policy: read_cell_rows(store, cell, self.population) for cell in self.references
        }
        drawn = draw_targeted(
            self.design, references, holder=self.holder, name=self.name, root_seed=self.root_seed
        )
        plan = _population_plan(store, self.holder, self.population)
        if population_digest(plan.path_ids) != drawn.population_digest:
            raise TargetedError("the reference summaries are not the population plan's paths")
        return _keep_or_store(store, self.holder, drawn)

    def resolve(self, store: StudyStore) -> PathPlan:
        """Selection plan of the sample."""
        return self.sample(store).plan()


@dataclass(frozen=True, slots=True)
class RandomPlan:
    """Deferred plan of an arm run on a random paired sample of a cell.

    Attributes:
        design: The design.
        population_cell: Cell whose plan forms the population and which stores the sample.
        population: Plan of the population cell that forms the population.
        parent: Targeted sample whose stratum is drawn from, for a design drawn within
            one; its holder is the population cell.
        root_seed: Root seed of the draw streams.

    Raises:
        TargetedError: If the parent does not match the design or the population cell.
    """

    design: RandomDesign
    population_cell: Cell
    population: str = PRINCIPAL_PLAN
    parent: TargetedPlan | None = None
    root_seed: int = ROOT_SEED

    def __post_init__(self) -> None:
        if (self.design.within is None) != (self.parent is None):
            raise TargetedError("a sample within a stratum has a parent, and only then")
        if self.parent is not None and (
            self.parent.holder.key != self.population_cell.key
            or self.parent.population != self.population
        ):
            raise TargetedError("the parent sample is stored with the population cell")

    @property
    def name(self) -> str:
        """Plan and sample name."""
        return f"random.{self.design.name}"

    @property
    def holder(self) -> Cell:
        """The population cell, which stores the sample."""
        return self.population_cell

    @property
    def requires(self) -> tuple[tuple[Cell, str], ...]:
        """The population plan, and the parent's requirements."""
        own = ((self.population_cell, self.population),)
        if self.parent is None:
            return own
        return tuple(dict.fromkeys(own + self.parent.requires))

    @property
    def expected_paths(self) -> int:
        """Paths to draw."""
        return self.design.paths

    def sample(self, store: StudyStore) -> PathSample:
        """The stored sample, or a new draw."""
        existing = stored_sample(store, self.population_cell, self.name)
        if existing is not None:
            return existing
        plan = _population_plan(store, self.population_cell, self.population)
        parent = None if self.parent is None else self.parent.sample(store)
        drawn = draw_random(
            self.design,
            plan.path_ids,
            holder=self.population_cell,
            parent=parent,
            name=self.name,
            root_seed=self.root_seed,
        )
        return _keep_or_store(store, self.population_cell, drawn)

    def resolve(self, store: StudyStore) -> PathPlan:
        """Selection plan of the sample."""
        return self.sample(store).plan()


@dataclass(frozen=True, slots=True)
class EscalationPlan:
    """Deferred plan that extends a variant to every path of the cell when the escalation
    rule applies: the population's paths outside the sample, or an empty plan.

    Attributes:
        source: The targeted or random sample plan the variant runs on.
        pairs: For each policy, the reference cell and the variant cell; the decision is
            the same for every variant cell of the pairs.

    Raises:
        TargetedError: If a reference cell is not one of the sample's references, or
            differs from the population cell in more than its policy.
    """

    source: TargetedPlan | RandomPlan
    pairs: tuple[tuple[Cell, Cell], ...]

    def __post_init__(self) -> None:
        pairs = tuple((reference, variant) for reference, variant in self.pairs)
        if not pairs:
            raise TargetedError("an escalation compares at least one pair of arms")
        if isinstance(self.source, RandomPlan) and self.source.parent is not None:
            raise TargetedError("the escalation rule applies to a sample of the whole cell")
        for reference, variant in pairs:
            if isinstance(self.source, TargetedPlan):
                if reference.key not in {cell.key for cell in self.source.references}:
                    raise TargetedError("each reference cell is a reference of the sample")
            elif not differing_fields(reference, self.source.holder) <= {"policy"}:
                raise TargetedError("each reference cell runs on the population's paths")
            if reference.policy != variant.policy:
                raise TargetedError("a variant is compared with the reference under its policy")
        object.__setattr__(self, "pairs", pairs)

    @property
    def name(self) -> str:
        """Plan name."""
        return f"escalation.{self.source.design.name}"

    @property
    def requires(self) -> tuple[tuple[Cell, str], ...]:
        """The sample's requirements, the population plan of every reference cell and the
        sample plan of every variant cell."""
        references = tuple((reference, self.source.population) for reference, _ in self.pairs)
        variants = tuple((variant, self.source.name) for _, variant in self.pairs)
        return tuple(dict.fromkeys(self.source.requires + references + variants))

    @property
    def expected_paths(self) -> int:
        """Paths counted before the decision: none, the extension being conditional."""
        return 0

    def decide(self, store: StudyStore) -> Escalation:
        """The escalation decision from the stored summaries; stored with every variant
        cell of the pairs."""
        sample = self.source.sample(store)
        rows = [
            (
                read_cell_rows(store, reference, self.source.population),
                read_cell_rows(store, variant, self.source.name),
            )
            for reference, variant in self.pairs
        ]
        decision = escalation_decision(sample, rows, rule=self.source.design.escalate)
        for _, variant in self.pairs:
            store.write_state(
                variant, f"{ESCALATION_STATE_PREFIX}{self.source.design.name}", decision.as_state()
            )
        return decision

    def resolve(self, store: StudyStore) -> PathPlan:
        """The population's paths outside the sample when the rule applies; an empty plan
        otherwise."""
        decision = self.decide(store)
        sample = self.source.sample(store)
        tag = f"{SAMPLE_STATE_PREFIX}{sample.name}:{sample.digest[:16]}"
        if not decision.escalate:
            return empty_plan(self.name, f"{tag}:not_escalated")
        population = _population_plan(store, self.source.holder, self.source.population)
        rest = np.setdiff1d(population.path_ids, sample.ids(), assume_unique=True)
        if rest.shape[0] == 0:
            return empty_plan(self.name, f"{tag}:sample_is_population")
        return selection_plan(self.name, local_ids(rest), f"{tag}:escalated")


def sampled_arm_plans(
    source: TargetedPlan | RandomPlan,
    pairs: Sequence[tuple[Cell, Cell]],
    *,
    escalation: bool | None = None,
) -> dict[str, tuple[PlanSpec, ...]]:
    """Plans of variant cells run on a sample: the sample plan, and for a design that
    declares it the escalation plan.

    Args:
        source: The sample plan.
        pairs: For each policy, the reference cell and the variant cell.
        escalation: Whether to add the escalation plan; the design's rule when None.

    Returns:
        Plans by variant cell key.

    Raises:
        TargetedError: If an escalation is asked of a sample drawn within another.
    """
    escalate = source.design.escalate if escalation is None else escalation
    if escalate and isinstance(source, RandomPlan) and source.parent is not None:
        raise TargetedError("the escalation rule applies to a sample of the whole cell")
    plans: dict[str, tuple[PlanSpec, ...]] = {}
    extra: tuple[PlanSpec, ...] = ()
    if escalate:
        extra = (EscalationPlan(source, tuple(pairs)),)
    for _, variant in pairs:
        plans[variant.key] = (source, *extra)
    return plans


__all__ = [
    "CONTRACT_TERM_SAMPLE",
    "ESCALATION_STATE_PREFIX",
    "FORECAST_SAMPLE",
    "OPTIMISED_COST_SAMPLE",
    "OPTIMISED_SAMPLE",
    "SAMPLE_SCHEMA",
    "SAMPLE_STATE_PREFIX",
    "SEVERE_TERM_SAMPLE",
    "STANDBY_SAMPLE",
    "TARGETED_SOURCE",
    "Escalation",
    "EscalationPlan",
    "PathSample",
    "RandomDesign",
    "RandomPlan",
    "SampledStratum",
    "Stratum",
    "TargetedDesign",
    "TargetedError",
    "TargetedPlan",
    "draw_random",
    "draw_targeted",
    "escalation_decision",
    "population_digest",
    "remainder_bound",
    "sample_generator",
    "sample_state_name",
    "sampled_arm_plans",
    "stored_sample",
]
