"""The plan of the study: the complete list of work of the declared design, as named groups
in their order of execution.

``build_plan`` generates, from the declarations of ``marginbound.stress.design`` and
nothing else, ten groups:

* **A, flat-path anatomy** (``flat``): the flat-market outcome of every configuration at
  every funding-lattice point (each standby level) under the never-sells, waterfall,
  buffer, borrowed-buffer and rolling-horizon policies; of every contract-term variant of
  the reference at every lattice point under the waterfall and buffer policies (a standby
  variant replaces the point's standby level, so the limit 0 is the lattice's own level and
  the limit 10 adds one cell per point); and of every funding regime cell of the
  stochastic designs, for the flat-path labels of their stochastic cells.
* **C, resilience** (``resilience``): the 22 cells under four policies on identical paths,
  headline cells first, with every paired policy contrast.
* **B, reverse stress** (``reverse``): the searches of the design in order: the named
  points, the lattice-wide frontiers of the waterfall and buffer policies on the
  reference, the 1-day ramp, the contract-term variants and the rolling-horizon policy. A
  point whose flat path fails (from A) is not searched. Each search names the earlier
  searches over the same direction set whose failing directions order its probe: the same
  search at a lattice point one level away in one coordinate and one level nearer the
  normal point, the same point under a policy searched before, the same point with the
  other ramp, and for a term variant the reference terms.
* **D, contract terms** (``terms``): every variant under the waterfall and buffer
  policies by targeted paired sampling of H1 and random paired sampling of H2; the standby
  limit 0 beside H3 (random) and H4 (targeted); escalation to every path of the cell when
  a drawn path of a random stratum changes its outcome.
* **E, tail law** (``tail_law``): Gaussian innovations on the paths of the headline cells.
* **F, interaction and default** (``interaction``): the forced default of dealer A on the
  first 2,000 paths of the four reference cells of the two-by-two design, under the
  waterfall and buffer policies, at dependence parameters 0 and 1.
* **G, optimised policy** (``optimised``): the rolling-horizon policy by targeted paired
  sampling in H1, H2 and H3, a random sample for cost and terminal liquidity, and the
  forecast sensitivities on paths of the H1 certainty stratum.
* **H, catalogue and sensitivities** (``catalogue``): the scenario catalogue at the named
  points, the optional sensitivities run as paired 500-path runs in H1 or entered as not
  computed with the reason, and the calibration-uncertainty spread (from stored results).
* **I, counterparty quantities** (``counterparty``): the stored counterparty study record,
  taken into the register without any run.
* **J, sizing comparison** (``sizing``): the first-order sizing model on the paths of
  every cell of C, from stored results.

A ``StudyScale`` other than ``DESIGN_SCALE`` reduces path counts, sample sizes, lattice
points, scenario shocks and search directions by the same generator, for trials;
``DESIGN_SCALE`` gives exactly the declared design's counts. ``StudyPlan.digest``
identifies a plan.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.lattice import FundingLattice
from marginbound.stress.cells import (
    CONFIGURATION_FAMILY,
    NAMED_LATTICE_POINTS,
    OPTIMISED_POLICY,
    POLICY_NAMES,
    REFERENCE_CONFIGURATION,
    RULE_DECISION_POLICIES,
    STANDBY_REFERENCE,
    STANDBY_TERM_LEVELS,
    Cell,
    Contrast,
    DefaultDesign,
    DefaultMode,
    DesignGroup,
    Factor,
    FundingRegimeRef,
    LatticePoint,
    MarketShock,
    ReverseTarget,
    Sensitivity,
    SensitivityName,
    lattice_points,
    policy_contrasts,
    term_variants,
    unique_cells,
)
from marginbound.stress.design import (
    FIVE_DAY_RAMP,
    FRONTIER_POLICIES,
    HEADLINE,
    HEADLINE_CELLS,
    INTERACTION_BETAS,
    INTERACTION_COVARIANCES,
    INTERACTION_DEALER,
    INTERACTION_FUNDING,
    INTERACTION_PATHS,
    INTERACTION_POLICIES,
    INTERACTION_PRESET,
    NAMED_SEARCH_POLICIES,
    ONE_DAY_CONFIGURATIONS,
    ONE_DAY_RAMP,
    OPTIMISED_COST_POINT,
    OPTIMISED_HEADLINES,
    RESILIENCE_POINTS,
    RESILIENCE_POLICIES,
    SENSITIVITY_PATHS,
    SENSITIVITY_POLICIES,
    TAIL_LAW_PATHS,
    TAIL_LAW_POLICIES,
    TERM_POLICIES,
    TERM_SEARCH_POINTS,
    ResiliencePoint,
    headline_label,
    resilience_blocks,
)
from marginbound.stress.reverse import LARGE_SET_SOBOL, SMALL_SET_SOBOL, study_sobol_count
from marginbound.stress.runner import PlanSpec, cost_class
from marginbound.stress.sampling import PRINCIPAL_PLAN, PathPlan, block_plan, fixed_plan
from marginbound.stress.scenarios import library_shocks, scenario_library
from marginbound.stress.targeted import (
    CONTRACT_TERM_SAMPLE,
    FORECAST_SAMPLE,
    OPTIMISED_COST_SAMPLE,
    OPTIMISED_SAMPLE,
    SEVERE_TERM_SAMPLE,
    STANDBY_SAMPLE,
    EscalationPlan,
    RandomDesign,
    RandomPlan,
    TargetedDesign,
    TargetedPlan,
    sampled_arm_plans,
)

PLAN_SCHEMA: Final = 1
"""Version of the canonical text of a study plan."""
SEARCH_OVERHEAD_EVALUATIONS: Final = 420
"""Evaluations of a search beyond one probe of every direction, for estimates before any
search is measured: about 232 for the audit, at most 100 for the refinement, 64 for the
verification and about 24 for the origin, bisections and replay."""
GROUP_ORDER: Final = ("A", "C", "B", "D", "E", "F", "G", "H", "I", "J")
CATALOGUE_GROUP: Final = "H"
"""Group whose deterministic cells (the scenario catalogue) are computed twice."""
"""Order of execution of the groups."""
COUNTERPARTY_RECORD: Final = ("dependence", "dependence-eef8544a0bf7623f")
"""Kind and name of the stored counterparty study record taken into the register."""


class StudyError(ValueError):
    """Raised for an invalid scale or plan."""


# Scale ---------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StudyScale:
    """Reduction of the design for a trial; the default is the declared design.

    Attributes:
        path_fraction: Share of every path count kept, in (0, 1].
        path_floor: Least path count of a reduced plan or seed block.
        sample_floor: Least size of a reduced sample stratum.
        lattice_points: Lattice points kept (each with both standby levels): the named
            points first, then points spread evenly over the rest; every point when None.
        scenario_shocks: Distinct scenario-catalogue shocks kept, in library order; every
            shock when None.
        sobol: Scrambled Sobol directions of every search; the design's set sizes (256,
            and 1,024 at the reference named points) when None.
    """

    path_fraction: float = 1.0
    path_floor: int = 1
    sample_floor: int = 1
    lattice_points: int | None = None
    scenario_shocks: int | None = None
    sobol: int | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.path_fraction) and 0.0 < self.path_fraction <= 1.0):
            raise StudyError("the path fraction lies in (0, 1]")
        for name in ("path_floor", "sample_floor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise StudyError(f"{name} is a positive integer")
        for name in ("lattice_points", "scenario_shocks", "sobol"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise StudyError(f"{name} is a positive integer or None")
        if self.lattice_points is not None and self.lattice_points < len(NAMED_LATTICE_POINTS):
            raise StudyError("a reduced lattice keeps at least the named points")

    @property
    def principal(self) -> bool:
        """True for the declared design."""
        return self == StudyScale()

    def paths(self, count: int) -> int:
        """A path count of the design under the scale."""
        if self.path_fraction == 1.0:
            return count
        return min(count, max(self.path_floor, math.ceil(self.path_fraction * count)))

    def sample(self, count: int) -> int:
        """A sample-stratum size of the design under the scale."""
        if self.path_fraction == 1.0:
            return count
        return min(count, max(self.sample_floor, math.ceil(self.path_fraction * count)))

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "path_fraction": self.path_fraction,
            "path_floor": self.path_floor,
            "sample_floor": self.sample_floor,
            "lattice_points": self.lattice_points,
            "scenario_shocks": self.scenario_shocks,
            "sobol": self.sobol,
            "principal": self.principal,
        }


DESIGN_SCALE: Final = StudyScale()
"""The design as declared."""


def trial_scale(
    fraction: float = 0.01,
    *,
    path_floor: int = 20,
    sample_floor: int = 2,
    lattice_points: int = 6,
    scenario_shocks: int = 4,
    sobol: int = 16,
) -> StudyScale:
    """A reduced scale for a trial of every group: one percent of each path count with a
    floor, a few lattice points and scenario shocks, and a small direction set."""
    return StudyScale(fraction, path_floor, sample_floor, lattice_points, scenario_shocks, sobol)


# Work ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SearchWork:
    """One reverse-stress search of the plan.

    Attributes:
        target: The search.
        sobol: Scrambled Sobol directions of its set.
        part: Part of design B: ``named``, ``frontier``, ``one_day``, ``terms`` or
            ``optimised``.
        after: Keys of earlier searches over the same set whose failing directions order
            its probe, in plan order.
        flat_cell: The flat-market cell of design A at the search's point.
    """

    target: ReverseTarget
    sobol: int
    part: str
    after: tuple[str, ...]
    flat_cell: Cell

    @property
    def key(self) -> str:
        """Key of the target."""
        return self.target.key

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "target": self.target.key,
            "sobol": self.sobol,
            "part": self.part,
            "after": list(self.after),
            "flat_cell": self.flat_cell.key,
        }


@dataclass(frozen=True, slots=True)
class NotComputed:
    """A declared subject the design enters as not computed.

    Attributes:
        quantity: Declared quantity (a ``claims.Quantity`` value).
        subject: What is not computed.
        reason: Why.
    """

    quantity: str
    subject: str
    reason: str


@dataclass(frozen=True, slots=True)
class StudyGroup:
    """One named group of the plan.

    Attributes:
        letter: Letter of the design (A to J).
        id: Identifier of the runner group and of the progress entry.
        title: Plain English title.
        design: Cells, contrasts and searches of the group.
        plans: Plans of the group's stochastic cells by cell key.
        searches: Searches of the group, in order of execution.
        not_computed: Declared subjects entered as not computed.
        runs: Whether the group has work for the runner.
    """

    letter: str
    id: str
    title: str
    design: DesignGroup
    plans: Mapping[str, tuple[PlanSpec, ...]] = field(default_factory=dict)
    searches: tuple[SearchWork, ...] = ()
    not_computed: tuple[NotComputed, ...] = ()

    @property
    def runs(self) -> bool:
        """True when the runner computes cells of the group."""
        return bool(self.design.cells)


def spec_record(spec: PlanSpec) -> dict[str, object]:
    """Canonical plain-data description of a given or deferred plan."""
    if isinstance(spec, PathPlan):
        return {"plan": spec.name, "kind": spec.kind, "digest": spec.digest}
    if isinstance(spec, TargetedPlan):
        return {
            "plan": spec.name,
            "kind": "targeted",
            "design": spec.design.as_record(),
            "references": [c.hash for c in spec.references],
            "population": spec.population,
        }
    if isinstance(spec, RandomPlan):
        return {
            "plan": spec.name,
            "kind": "random",
            "design": spec.design.as_record(),
            "population_cell": spec.population_cell.hash,
            "population": spec.population,
            "parent": None if spec.parent is None else spec_record(spec.parent),
        }
    if isinstance(spec, EscalationPlan):
        return {
            "plan": spec.name,
            "kind": "escalation",
            "source": spec_record(spec.source),
            "pairs": [[r.hash, v.hash] for r, v in spec.pairs],
        }
    raise StudyError(f"unknown plan {spec!r}")


def expected_paths(spec: PlanSpec) -> int:
    """Path runs of a plan before it runs: a given plan's paths, a sample's expected size;
    an escalation counts none (it is conditional)."""
    if isinstance(spec, PathPlan):
        return spec.path_count
    return int(spec.expected_paths)


def escalation_paths(spec: PlanSpec, population: int) -> int:
    """Largest path runs of a conditional escalation: the population outside the sample."""
    if not isinstance(spec, EscalationPlan):
        return 0
    return max(0, population - int(spec.source.expected_paths))


def expected_evaluations(sobol: int) -> int:
    """Evaluations of a search before any is measured: one probe of every direction of the
    set (the Sobol directions, 8 axes and 16 diagonals) and ``SEARCH_OVERHEAD_EVALUATIONS``."""
    return sobol + 24 + SEARCH_OVERHEAD_EVALUATIONS


@dataclass(frozen=True, slots=True)
class GroupCount:
    """Work of one group.

    Attributes:
        letter: Letter of the design.
        id: Group identifier.
        title: Title.
        cells: Cells charged to the group (computed once, in the first group holding them).
        stochastic_cells: Of those, stochastic cells.
        deterministic_cells: Of those, deterministic cells.
        path_runs: Path runs by policy class (deterministic cells under ``scenario``
            classes), deferred samples at their expected size; the scenario catalogue
            counted twice, as it is computed twice.
        escalation_path_runs: Largest further path runs of conditional escalations.
        searches: Searches of the group by direction set size.
        contrasts: Contrasts of the group.
        not_computed: Declared subjects entered as not computed.
    """

    letter: str
    id: str
    title: str
    cells: int
    stochastic_cells: int
    deterministic_cells: int
    path_runs: Mapping[str, int]
    escalation_path_runs: Mapping[str, int]
    searches: Mapping[int, int]
    contrasts: int
    not_computed: int

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "letter": self.letter,
            "id": self.id,
            "title": self.title,
            "cells": self.cells,
            "stochastic_cells": self.stochastic_cells,
            "deterministic_cells": self.deterministic_cells,
            "path_runs": dict(self.path_runs),
            "escalation_path_runs": dict(self.escalation_path_runs),
            "searches": {str(k): v for k, v in sorted(self.searches.items())},
            "contrasts": self.contrasts,
            "not_computed": self.not_computed,
        }


@dataclass(frozen=True, slots=True)
class StudyPlan:
    """The plan: groups in order of execution, the scale and the declarations.

    Attributes:
        groups: Groups A to J in order of execution.
        scale: The scale.
    """

    groups: tuple[StudyGroup, ...]
    scale: StudyScale

    def group(self, letter: str) -> StudyGroup:
        """A group by letter.

        Raises:
            StudyError: If the plan has no such group.
        """
        for group in self.groups:
            if group.letter == letter:
                return group
        raise StudyError(f"the plan has no group {letter!r}")

    def find(self, letter: str) -> StudyGroup | None:
        """A group by letter; None when the plan has none."""
        return next((g for g in self.groups if g.letter == letter), None)

    def design_groups(self, letters: Sequence[str] | None = None) -> tuple[DesignGroup, ...]:
        """Design groups with runner work, in order, of the given letters (every one when
        None)."""
        return tuple(
            g.design for g in self.groups if g.runs and (letters is None or g.letter in letters)
        )

    def plans(self) -> dict[str, tuple[PlanSpec, ...]]:
        """Plans of every stochastic cell of the plan by key."""
        out: dict[str, tuple[PlanSpec, ...]] = {}
        for group in self.groups:
            for key, specs in group.plans.items():
                existing = out.get(key)
                if existing is not None and [spec_record(s) for s in existing] != [
                    spec_record(s) for s in specs
                ]:
                    raise StudyError(f"two groups give {key} different plans")
                out[key] = specs
        return out

    def plans_for(self, groups: Sequence[DesignGroup]) -> dict[str, tuple[PlanSpec, ...]]:
        """Plans of the stochastic cells of some design groups."""
        every = self.plans()
        keys = {c.key for g in groups for c in g.cells if c.stochastic}
        return {k: every[k] for k in sorted(keys, key=list(every).index)}

    def searches(self) -> tuple[SearchWork, ...]:
        """Every search, in order of execution."""
        return tuple(s for g in self.groups for s in g.searches)

    def cells(self) -> tuple[Cell, ...]:
        """Every cell, once, in order of execution."""
        return unique_cells(c for g in self.groups for c in g.design.cells)

    def counts(self) -> tuple[GroupCount, ...]:
        """Work of every group, each cell charged to the first group holding it."""
        plans = self.plans()
        seen: set[str] = set()
        out: list[GroupCount] = []
        for group in self.groups:
            own = [c for c in group.design.cells if c.key not in seen]
            seen.update(c.key for c in own)
            runs: dict[str, int] = {}
            extra: dict[str, int] = {}
            for cell in own:
                kind = cost_class(cell)
                if not cell.stochastic:
                    times = 2 if group.letter == CATALOGUE_GROUP else 1
                    runs[kind] = runs.get(kind, 0) + times
                    continue
                specs = plans[cell.key]
                runs[kind] = runs.get(kind, 0) + sum(expected_paths(s) for s in specs)
                population = _population_of(specs, plans)
                more = sum(escalation_paths(s, population) for s in specs)
                if more:
                    extra[kind] = extra.get(kind, 0) + more
            searches: dict[int, int] = {}
            for work in group.searches:
                searches[work.sobol] = searches.get(work.sobol, 0) + 1
            out.append(
                GroupCount(
                    letter=group.letter,
                    id=group.id,
                    title=group.title,
                    cells=len(own),
                    stochastic_cells=sum(1 for c in own if c.stochastic),
                    deterministic_cells=sum(1 for c in own if not c.stochastic),
                    path_runs=dict(sorted(runs.items())),
                    escalation_path_runs=dict(sorted(extra.items())),
                    searches=dict(sorted(searches.items())),
                    contrasts=len(group.design.contrasts),
                    not_computed=len(group.not_computed),
                )
            )
        return tuple(out)

    def as_record(self) -> dict[str, object]:
        """Canonical plain-data form: the scale, every group's cells with their plans,
        contrasts, searches and entries not computed."""
        plans = self.plans()
        groups = []
        for group in self.groups:
            groups.append(
                {
                    "letter": group.letter,
                    "id": group.id,
                    "title": group.title,
                    "cells": [
                        {
                            "key": c.key,
                            "plans": [spec_record(s) for s in plans.get(c.key, ())],
                        }
                        for c in group.design.cells
                    ],
                    "contrasts": [c.key for c in group.design.contrasts],
                    "searches": [s.as_record() for s in group.searches],
                    "not_computed": [dataclasses.asdict(n) for n in group.not_computed],
                }
            )
        return {
            "schema": PLAN_SCHEMA,
            "scale": self.scale.as_record(),
            "headline": {label: list(point.key) for label, point in HEADLINE_CELLS},
            "groups": groups,
        }

    @property
    def digest(self) -> str:
        """SHA-256 digest of the canonical text of the plan."""
        text = json.dumps(self.as_record(), separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _population_of(specs: Sequence[PlanSpec], plans: Mapping[str, tuple[PlanSpec, ...]]) -> int:
    """Paths of the population of an escalation among a cell's plans: those of the
    population plan of its sample's holder."""
    for spec in specs:
        if isinstance(spec, EscalationPlan):
            holder = spec.source.holder
            for item in plans.get(holder.key, ()):
                if isinstance(item, PathPlan) and item.name == spec.source.population:
                    return item.path_count
    return 0


# Generator -----------------------------------------------------------------------------------


def _kept_points(lattice: FundingLattice, scale: StudyScale) -> tuple[LatticePoint, ...]:
    """Lattice points of the plan (without the standby coordinate): every point, or the
    named points then points spread evenly over the rest, in lattice order."""
    every = lattice_points(lattice)
    if scale.lattice_points is None or scale.lattice_points >= len(every):
        return every
    named = [LatticePoint.named(lattice, name) for name in NAMED_LATTICE_POINTS]
    rest = [p for p in every if p not in named]
    extra = scale.lattice_points - len(named)
    step = len(rest) / extra if extra else 0.0
    chosen = {*named, *(rest[int(i * step)] for i in range(extra))}
    return tuple(p for p in every if p in chosen)


def _scaled_targeted(design: TargetedDesign, scale: StudyScale) -> TargetedDesign:
    return dataclasses.replace(
        design,
        lowest_headroom=scale.sample(design.lowest_headroom),
        random_paths=scale.sample(design.random_paths),
        certainty_cap=None if design.certainty_cap is None else scale.sample(design.certainty_cap),
    )


def _scaled_random(design: RandomDesign, scale: StudyScale) -> RandomDesign:
    return dataclasses.replace(design, paths=scale.sample(design.paths))


def _headline_cell(label: str, policy: str) -> Cell:
    return HEADLINE[label].cell(policy)


def _term_variant_cells(base: Cell) -> tuple[tuple[str, Cell], ...]:
    """The contract-term variants of a base cell with their names: every non-reference
    level of every term, then the standby limits 0 and 10."""
    out: list[tuple[str, Cell]] = [(v.key, base.but(terms=v)) for v in term_variants()]
    out += [(f"standby:{limit!r}", base.but(standby_limit=limit)) for limit in STANDBY_TERM_LEVELS]
    return tuple(out)


def _flat_group(
    lattice: FundingLattice,
    points: Sequence[LatticePoint],
    stochastic: Sequence[Cell],
) -> StudyGroup:
    flat = MarketShock.flat()
    standby = tuple(float(v) for v in lattice.levels.standby_limit)
    cells: list[Cell] = [
        Cell(cfg, point, limit, policy, shock=flat)
        for cfg in CONFIGURATION_FAMILY
        for point in points
        for limit in standby
        for policy in POLICY_NAMES
    ]
    for variant in term_variants():
        cells += [
            Cell(REFERENCE_CONFIGURATION, point, limit, policy, shock=flat, terms=variant)
            for point in points
            for limit in standby
            for policy in TERM_POLICIES
        ]
    for limit in STANDBY_TERM_LEVELS:
        cells += [
            Cell(REFERENCE_CONFIGURATION, point, limit, policy, shock=flat)
            for point in points
            for policy in TERM_POLICIES
        ]
    for cell in stochastic:
        if cell.default.mode is not DefaultMode.NONE or not cell.sensitivity.is_reference:
            continue
        cells.append(
            Cell(
                cell.configuration,
                cell.funding,
                cell.standby_limit,
                cell.policy,
                shock=flat,
                terms=cell.terms,
            )
        )
    return StudyGroup(
        "A",
        "flat",
        "Outcome on a flat market for every fund, funding condition, term and decision rule",
        DesignGroup(
            "flat",
            "Outcome on a flat market for every fund, funding condition, term and decision rule",
            tuple(cells),
        ),
    )


def _resilience_group(scale: StudyScale) -> StudyGroup:
    ordered = sorted(
        RESILIENCE_POINTS,
        key=lambda p: (headline_label(p) is None, headline_label(p) or "", 0),
    )
    cells: list[Cell] = []
    plans: dict[str, tuple[PlanSpec, ...]] = {}
    for point in ordered:
        blocks = tuple(scale.paths(n) for n in resilience_blocks(point))
        plan = block_plan(blocks, PRINCIPAL_PLAN)
        for policy in RESILIENCE_POLICIES:
            cell = point.cell(policy)
            cells.append(cell)
            plans[cell.key] = (plan,)
    contrasts = policy_contrasts(cells, RESILIENCE_POLICIES)
    title = "Simulated funding stress across funds, market conditions and decision rules"
    return StudyGroup(
        "C",
        "resilience",
        title,
        DesignGroup("resilience", title, tuple(cells), contrasts=contrasts),
        plans,
    )


def _terms_group(scale: StudyScale) -> StudyGroup:
    cells: list[Cell] = []
    contrasts: list[Contrast] = []
    plans: dict[str, tuple[PlanSpec, ...]] = {}

    def add(
        source: TargetedPlan | RandomPlan, label: str, names: Sequence[str] | None = None
    ) -> None:
        bases = {policy: _headline_cell(label, policy) for policy in TERM_POLICIES}
        variants = {policy: dict(_term_variant_cells(bases[policy])) for policy in TERM_POLICIES}
        chosen = list(variants[TERM_POLICIES[0]]) if names is None else list(names)
        for name in chosen:
            pairs = [(bases[policy], variants[policy][name]) for policy in TERM_POLICIES]
            for base, other in pairs:
                cells.extend((base, other))
                contrasts.append(Contrast(Factor.CONTRACT_TERM, base, other))
            plans.update(sampled_arm_plans(source, pairs))

    targeted = _scaled_targeted(CONTRACT_TERM_SAMPLE, scale)
    zero = (f"standby:{0.0!r}",)
    add(TargetedPlan(targeted, tuple(_headline_cell("H1", p) for p in TERM_POLICIES)), "H1")
    add(
        RandomPlan(_scaled_random(SEVERE_TERM_SAMPLE, scale), _headline_cell("H2", "waterfall")),
        "H2",
    )
    add(
        RandomPlan(_scaled_random(STANDBY_SAMPLE, scale), _headline_cell("H3", "waterfall")),
        "H3",
        zero,
    )
    add(TargetedPlan(targeted, tuple(_headline_cell("H4", p) for p in TERM_POLICIES)), "H4", zero)
    title = "Contract terms changed one at a time on paired samples"
    return StudyGroup(
        "D",
        "terms",
        title,
        DesignGroup("terms", title, tuple(cells), contrasts=tuple(contrasts)),
        plans,
    )


def _tail_law_group(scale: StudyScale) -> StudyGroup:
    cells: list[Cell] = []
    contrasts: list[Contrast] = []
    plans: dict[str, tuple[PlanSpec, ...]] = {}
    for label, point in HEADLINE_CELLS:
        plan = fixed_plan(scale.paths(TAIL_LAW_PATHS[label]))
        for policy in TAIL_LAW_POLICIES:
            student = point.cell(policy)
            gaussian = student.but(law="gaussian")
            cells += [student, gaussian]
            plans[gaussian.key] = (plan,)
            contrasts.append(Contrast(Factor.LAW, student, gaussian))
    title = "Headline results under thin-tailed market moves"
    return StudyGroup(
        "E",
        "tail_law",
        title,
        DesignGroup("tail_law", title, tuple(cells), contrasts=tuple(contrasts)),
        plans,
    )


def forced_default(beta: float) -> DefaultDesign:
    """The forced default of dealer A at a dependence parameter. The other dealer models no
    default, as in the no-default arm (the resilience cell, where neither dealer
    defaults)."""
    return DefaultDesign(
        DefaultMode.FORCED,
        INTERACTION_DEALER,
        INTERACTION_PRESET,
        beta,
        keep_other_defaults=False,
    )


def _interaction_group(scale: StudyScale) -> StudyGroup:
    cells: list[Cell] = []
    contrasts: list[Contrast] = []
    plans: dict[str, tuple[PlanSpec, ...]] = {}
    plan = fixed_plan(scale.paths(INTERACTION_PATHS))
    for beta in INTERACTION_BETAS:
        for policy in INTERACTION_POLICIES:
            for cov in INTERACTION_COVARIANCES:
                for regime in INTERACTION_FUNDING:
                    base = ResiliencePoint(REFERENCE_CONFIGURATION, regime, cov).cell(policy)
                    forced = base.but(default=forced_default(beta))
                    cells += [base, forced]
                    plans[forced.key] = (plan,)
                    contrasts.append(Contrast(Factor.DEFAULT, base, forced))
    title = "How market stress, funding stress and a dealer default combine"
    return StudyGroup(
        "F",
        "interaction",
        title,
        DesignGroup("interaction", title, tuple(cells), contrasts=tuple(contrasts)),
        plans,
    )


FORECAST_SENSITIVITIES: Final = (
    Sensitivity(SensitivityName.FUNDING_FORECAST, "no_rollover"),
    Sensitivity(SensitivityName.FORECAST_QUANTILE, "0.5"),
    Sensitivity(SensitivityName.FORECAST_QUANTILE, "0.99"),
    Sensitivity(SensitivityName.FORECAST_COVARIANCE, "scenario"),
)
"""Forecast sensitivities of the rolling-horizon policy."""


def _optimised_group(scale: StudyScale) -> StudyGroup:
    cells: list[Cell] = []
    contrasts: list[Contrast] = []
    plans: dict[str, tuple[PlanSpec, ...]] = {}
    design = _scaled_targeted(OPTIMISED_SAMPLE, scale)
    sources: dict[str, TargetedPlan] = {}
    for label in OPTIMISED_HEADLINES:
        references = tuple(_headline_cell(label, p) for p in RULE_DECISION_POLICIES)
        source = TargetedPlan(design, references)
        sources[label] = source
        optimised = _headline_cell(label, OPTIMISED_POLICY)
        cells += [*references, optimised]
        plans[optimised.key] = (source,)
        contrasts += [Contrast(Factor.POLICY, r, optimised) for r in references]
    cost_references = tuple(OPTIMISED_COST_POINT.cell(p) for p in RULE_DECISION_POLICIES)
    cost = OPTIMISED_COST_POINT.cell(OPTIMISED_POLICY)
    cells += [*cost_references, cost]
    plans[cost.key] = (
        RandomPlan(_scaled_random(OPTIMISED_COST_SAMPLE, scale), cost_references[0]),
    )
    contrasts += [Contrast(Factor.POLICY, r, cost) for r in cost_references]
    forecast = RandomPlan(
        _scaled_random(FORECAST_SAMPLE, scale),
        _headline_cell("H1", RULE_DECISION_POLICIES[0]),
        parent=sources["H1"],
    )
    optimised_h1 = _headline_cell("H1", OPTIMISED_POLICY)
    for sensitivity in FORECAST_SENSITIVITIES:
        other = optimised_h1.but(sensitivity=sensitivity)
        cells.append(other)
        plans[other.key] = (forecast,)
        contrasts.append(Contrast(Factor.SENSITIVITY, optimised_h1, other))
    title = "The optimising policy against the rules on paired samples"
    return StudyGroup(
        "G",
        "optimised",
        title,
        DesignGroup("optimised", title, tuple(cells), contrasts=tuple(contrasts)),
        plans,
    )


OPTIONAL_SENSITIVITIES: Final = (
    Sensitivity(SensitivityName.SWAP_SPREAD, "0.0"),
    Sensitivity(SensitivityName.SWAP_SPREAD, "-0.005"),
    Sensitivity(SensitivityName.EQUITY_PREMIUM, "0.05"),
    Sensitivity(SensitivityName.OVERNIGHT_RATE, "t0_fixing"),
)
"""Optional sensitivities of the market model run as paired runs in H1."""
CLOSE_OUT_NOT_RUN: Final = (
    "the close-out period changes only a dealer's close-out, and H1 models no dealer "
    "default; the exposure-only measure at close-out periods of 1, 5 and 10 days is the "
    "dependence measure of the stored counterparty study record"
)
RECOVERY_NOT_RUN: Final = (
    "the recovery rate changes only the credit loss of a defaulted dealer, and H1 models no "
    "dealer default; the stored counterparty study record holds expected credit losses at "
    "the reference recovery of 40% only, and no exposure-only run is made in this study"
)
CALIBRATION_SPREAD_NOTE: Final = (
    "computed from stored results by reweighting the paths of the headline cells under "
    "each calibration set"
)


def _catalogue_group(
    lattice: FundingLattice, parameters: ParameterFile, scale: StudyScale
) -> StudyGroup:
    shocks = library_shocks(scenario_library(parameters))
    if scale.scenario_shocks is not None:
        shocks = shocks[: scale.scenario_shocks]
    standby = tuple(float(v) for v in lattice.levels.standby_limit)
    named = [LatticePoint.named(lattice, name) for name in NAMED_LATTICE_POINTS]
    cells: list[Cell] = [
        Cell(cfg, point, limit, policy, shock=shock)
        for cfg in CONFIGURATION_FAMILY
        for shock in shocks
        for point in named
        for limit in standby
        for policy in POLICY_NAMES
    ]
    contrasts: list[Contrast] = []
    plans: dict[str, tuple[PlanSpec, ...]] = {}
    plan = fixed_plan(scale.paths(SENSITIVITY_PATHS))
    for policy in SENSITIVITY_POLICIES:
        base = _headline_cell("H1", policy)
        cells.append(base)
        for sensitivity in OPTIONAL_SENSITIVITIES:
            other = base.but(sensitivity=sensitivity)
            cells.append(other)
            plans[other.key] = (plan,)
            contrasts.append(Contrast(Factor.SENSITIVITY, base, other))
    not_computed = (
        *(
            NotComputed(
                "declared_sensitivity",
                f"sensitivity|close_out_period={period}|cell=H1",
                CLOSE_OUT_NOT_RUN,
            )
            for period in (5, 1)
        ),
        *(
            NotComputed(
                "declared_sensitivity",
                f"sensitivity|recovery_rate={rate!r}|cell=H1",
                RECOVERY_NOT_RUN,
            )
            for rate in (0.15, 0.55)
        ),
    )
    title = "Named market scenarios, optional sensitivities and calibration spread"
    return StudyGroup(
        "H",
        "catalogue",
        title,
        DesignGroup("catalogue", title, tuple(cells), contrasts=tuple(contrasts)),
        plans,
        not_computed=not_computed,
    )


# Reverse stress ------------------------------------------------------------------------------


def _levels(lattice: FundingLattice, point: LatticePoint, limit: float) -> tuple[int, ...]:
    """Level index of each coordinate of a funding point; 0 is the normal level."""
    levels = lattice.levels
    return (
        tuple(levels.overnight_rollover).index(point.overnight_rollover),
        tuple(levels.repo_haircut).index(point.repo_haircut),
        tuple(levels.uncommitted_availability).index(point.uncommitted_availability),
        tuple(levels.term_renewal).index(point.term_renewal),
        tuple(levels.ia_multiplier).index(point.ia_multiplier),
        len(levels.standby_limit) - 1 - tuple(levels.standby_limit).index(limit),
    )


def _neighbour_before(lattice: FundingLattice, first: ReverseTarget, second: ReverseTarget) -> bool:
    """True when ``first`` lies one level nearer the normal point than ``second`` in exactly
    one coordinate (the standby limit counted as a coordinate, the larger limit nearer)."""
    limits = tuple(float(v) for v in lattice.levels.standby_limit)
    if float(first.standby_limit) not in limits or float(second.standby_limit) not in limits:
        return False
    a = _levels(lattice, first.funding, float(first.standby_limit))
    b = _levels(lattice, second.funding, float(second.standby_limit))
    differences = [y - x for x, y in zip(a, b, strict=True)]
    return sorted(differences) == [0] * (len(differences) - 1) + [1]


def _same_except(first: ReverseTarget, second: ReverseTarget, fields: set[str]) -> bool:
    names = ("configuration", "funding", "standby_limit", "policy", "ramp_days", "terms")
    return all(getattr(first, n) == getattr(second, n) for n in names if n not in fields)


def _orders_probe(lattice: FundingLattice, earlier: ReverseTarget, later: ReverseTarget) -> bool:
    """Whether an earlier search orders the probe of a later one: a neighbouring lattice
    point one level nearer the normal point, another policy at the same point, the other
    ramp at the same point, or the reference terms of a term variant."""
    if earlier.sensitivity != later.sensitivity or earlier.configuration != later.configuration:
        return False
    if _same_except(earlier, later, {"funding", "standby_limit"}):
        return _neighbour_before(lattice, earlier, later)
    if _same_except(earlier, later, {"policy"}):
        return True
    if _same_except(earlier, later, {"ramp_days"}):
        return True
    return (
        _same_except(earlier, later, {"terms", "standby_limit"})
        and earlier.terms.is_reference
        and earlier.standby_limit == STANDBY_REFERENCE
        and not (later.terms.is_reference and later.standby_limit == STANDBY_REFERENCE)
    )


def _sobol(target: ReverseTarget, named: Sequence[LatticePoint], scale: StudyScale) -> int:
    if scale.sobol is not None:
        return scale.sobol
    count = study_sobol_count(target, named)
    if count not in (SMALL_SET_SOBOL, LARGE_SET_SOBOL):
        raise StudyError(f"unexpected direction set of {count}")
    return count


def _reverse_group(
    lattice: FundingLattice, points: Sequence[LatticePoint], scale: StudyScale
) -> StudyGroup:
    standby = tuple(float(v) for v in lattice.levels.standby_limit)
    named = [LatticePoint.named(lattice, name) for name in NAMED_LATTICE_POINTS]
    parts: list[tuple[str, ReverseTarget]] = []
    for cfg in CONFIGURATION_FAMILY:
        for policy in NAMED_SEARCH_POLICIES:
            for point in named:
                for limit in standby:
                    parts.append(("named", ReverseTarget(cfg, point, limit, policy, FIVE_DAY_RAMP)))
    for policy in FRONTIER_POLICIES:
        for point in points:
            for limit in standby:
                parts.append(
                    (
                        "frontier",
                        ReverseTarget(REFERENCE_CONFIGURATION, point, limit, policy, FIVE_DAY_RAMP),
                    )
                )
    for cfg in ONE_DAY_CONFIGURATIONS:
        for policy in RULE_DECISION_POLICIES:
            for point in named:
                for limit in standby:
                    parts.append(
                        ("one_day", ReverseTarget(cfg, point, limit, policy, ONE_DAY_RAMP))
                    )
    term_policy = TERM_POLICIES[0]
    for name in TERM_SEARCH_POINTS:
        point = LatticePoint.named(lattice, name)
        base = ReverseTarget(
            REFERENCE_CONFIGURATION, point, STANDBY_REFERENCE, term_policy, FIVE_DAY_RAMP
        )
        parts += [("terms", dataclasses.replace(base, terms=v)) for v in term_variants()]
        parts += [
            ("terms", dataclasses.replace(base, standby_limit=limit))
            for limit in STANDBY_TERM_LEVELS
        ]
    for cfg in ONE_DAY_CONFIGURATIONS:
        for point in named:
            parts.append(
                (
                    "optimised",
                    ReverseTarget(cfg, point, STANDBY_REFERENCE, OPTIMISED_POLICY, FIVE_DAY_RAMP),
                )
            )
    seen: dict[str, tuple[str, ReverseTarget]] = {}
    for part, target in parts:
        seen.setdefault(target.key, (part, target))
    searches: list[SearchWork] = []
    for part, target in seen.values():
        sobol = _sobol(target, named, scale)
        after = tuple(
            s.key for s in searches if s.sobol == sobol and _orders_probe(lattice, s.target, target)
        )
        searches.append(SearchWork(target, sobol, part, after, target.cell(MarketShock.flat())))
    title = "Search for the least severe market move that causes a payment failure"
    return StudyGroup(
        "B",
        "reverse",
        title,
        DesignGroup("reverse", title, targets=tuple(s.target for s in searches)),
        searches=tuple(searches),
    )


def _counterparty_group() -> StudyGroup:
    title = "Counterparty exposure, credit loss and dependence from the stored study record"
    return StudyGroup("I", "counterparty", title, DesignGroup("counterparty", title))


def _sizing_group() -> StudyGroup:
    title = "The first-order sizing model beside the engine on every resilience cell"
    return StudyGroup("J", "sizing", title, DesignGroup("sizing", title))


def build_plan(
    lattice: FundingLattice,
    parameters: ParameterFile,
    scale: StudyScale = DESIGN_SCALE,
) -> StudyPlan:
    """The plan of the study at a scale (the declared design by default).

    Raises:
        StudyError: If the design cannot be built.
        CellError: If a cell of the design is invalid.
    """
    points = _kept_points(lattice, scale)
    resilience = _resilience_group(scale)
    terms = _terms_group(scale)
    tail = _tail_law_group(scale)
    interaction = _interaction_group(scale)
    optimised = _optimised_group(scale)
    catalogue = _catalogue_group(lattice, parameters, scale)
    stochastic = [
        c
        for g in (resilience, terms, optimised)
        for c in g.design.cells
        if c.stochastic and isinstance(c.funding, FundingRegimeRef)
    ]
    flat = _flat_group(lattice, points, stochastic)
    reverse = _reverse_group(lattice, points, scale)
    flat_keys = {c.key for c in flat.design.cells}
    missing = [s for s in reverse.searches if s.flat_cell.key not in flat_keys]
    if missing:
        raise StudyError(f"{len(missing)} searches have no flat-market cell in design A")
    groups = {
        "A": flat,
        "B": reverse,
        "C": resilience,
        "D": terms,
        "E": tail,
        "F": interaction,
        "G": optimised,
        "H": catalogue,
        "I": _counterparty_group(),
        "J": _sizing_group(),
    }
    return StudyPlan(tuple(groups[letter] for letter in GROUP_ORDER), scale)


__all__ = [
    "CALIBRATION_SPREAD_NOTE",
    "CATALOGUE_GROUP",
    "CLOSE_OUT_NOT_RUN",
    "COUNTERPARTY_RECORD",
    "DESIGN_SCALE",
    "FORECAST_SENSITIVITIES",
    "GROUP_ORDER",
    "OPTIONAL_SENSITIVITIES",
    "PLAN_SCHEMA",
    "RECOVERY_NOT_RUN",
    "SEARCH_OVERHEAD_EVALUATIONS",
    "GroupCount",
    "NotComputed",
    "SearchWork",
    "StudyError",
    "StudyGroup",
    "StudyPlan",
    "StudyScale",
    "build_plan",
    "cost_class",
    "escalation_paths",
    "expected_evaluations",
    "expected_paths",
    "forced_default",
    "spec_record",
    "trial_scale",
]
