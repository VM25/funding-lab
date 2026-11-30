"""Aggregates, comparisons, study records and the claim register, built from the stored
per-path results of the study plan.

``ResultsBuilder`` reads only what the study stored (per-path summary rows, cell states,
stored samples and escalation decisions, search records) and writes:

* the aggregate of every cell (``data/study/cells``): every per-cell estimate of a cell run
  on a block of paths; for an arm run on a targeted or random paired sample, the
  design-weighted incidence of the arm with the sample design (its other quantities are
  reported as design-weighted changes from the reference in its comparison records); for
  a deterministic cell its outcome, and for a flat-market cell its flat-path label (with
  the incidence of the matching stochastic cells for a funding regime);
* every paired comparison: on the common paths of two arms run on blocks of paths (the
  no-default arm of the default design weighted alike with its forced arm), by the
  difference estimator of a targeted or random paired sample, or on the paths of a sample
  drawn within another; a variant escalated to every path is compared on every path;
* the interaction decompositions, the convergence check of the headline quantities, the
  sizing model beside the engine on every resilience cell, the pooled audit of the
  reverse-stress searches, the group summaries and the restatement of the resilience
  figures;
* the claim register: every declared quantity with its value or the documented reason it
  was not computed.

Everything is a deterministic function of the stored results, so building twice gives
byte-identical files. A cell or search the study has not finished is refused unless
``allow_incomplete``, in which case it is entered as not computed with that reason; nothing
is interpolated or filled.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import numpy as np

from marginbound.institution.opening import open_institution
from marginbound.market.paths import simulate
from marginbound.reporting.claims import (
    CellSource,
    ConvergenceItem,
    Quantity,
    RecordClaim,
    SearchSource,
    build_register,
    calibration_claims,
    check_design,
    contrast_envelope,
    convergence,
    convergence_claims,
    credit_loss_claims,
    dependence_claims,
    design_claims,
    group_summary,
    interaction_claims,
    items_for,
    paired_items_for,
    resilience_restatement,
    short_name,
    sizing_claims,
    sizing_figure_grid,
)
from marginbound.reporting.claims import (
    contrast_sources as claim_contrast_sources,
)
from marginbound.reporting.estimate import (
    NOT_VERIFIED,
    REPORTED,
    CellContext,
    cell_aggregate,
    failure_incidence,
    flat_path_label,
    path_counts,
    plain_record,
    scenario_outcome,
)
from marginbound.reporting.interaction import interaction
from marginbound.reporting.manifest import Envelope
from marginbound.reporting.paired import (
    BOOTSTRAP_RESAMPLES,
    SeverityChange,
    binary_outcome,
    compare,
    search_outcome,
    severity_change,
    sizing_comparison,
    sizing_outcomes,
)
from marginbound.reporting.weighted import (
    TargetedSample,
    computational_share,
    sampled_rows,
    targeted_compare,
    targeted_sample,
    weighted_incidence,
)
from marginbound.sizing.funding import regime_scenario
from marginbound.sizing.model import Policy as SizingPolicy
from marginbound.sizing.model import SizingOptions, prepare_book
from marginbound.stress.cells import (
    REFERENCE_TERMS,
    STANDBY_REFERENCE,
    Cell,
    Contrast,
    DefaultMode,
    Factor,
    FundingRegimeRef,
    PathRole,
    named_lattice_points,
    role_block,
)
from marginbound.stress.design import HEADLINE_CELLS, PAIRED_HEADLINE_POLICIES, RESILIENCE_POLICIES
from marginbound.stress.reverse import AuditCounts, pool_audits
from marginbound.stress.runner import (
    RunnerError,
    plan_complete,
    read_cell_rows,
    stored_plan,
    with_design_weights,
)
from marginbound.stress.sampling import PRINCIPAL_PLAN
from marginbound.stress.scenarios import StudyResolver, first_market_inflow
from marginbound.stress.searching import SearchError, stored_search
from marginbound.stress.storage import StudyStore
from marginbound.stress.study import COUNTERPARTY_RECORD, StudyPlan
from marginbound.stress.summary import SummaryArray
from marginbound.stress.targeted import (
    ESCALATION_STATE_PREFIX,
    EscalationPlan,
    PathSample,
    RandomPlan,
    Stratum,
    TargetedPlan,
    stored_sample,
)

RESULTS_KIND: Final = "study_results"
"""Kind of the record summarising a build."""
RECORD_SCHEMA: Final = 1
NOT_FINISHED: Final = "not finished: the study stopped before this was computed"
SAMPLED_REASON: Final = (
    "the arm runs on a paired sample of the cell; this quantity is reported as the "
    "design-weighted change from the reference arm in its comparison records"
)
EXPOSURE_REASON: Final = (
    "the stored counterparty study record holds the dependence measure and the expected "
    "credit losses on 1,000,000 paths but no exposure profiles; the counterparty "
    "quantities are taken from stored results without any run"
)
FORECAST_NOTE: Final = (
    "paired on the paths drawn from the certainty stratum of the targeted sample of the "
    "headline cell: the change is that of those paths, not of the whole cell"
)


QUANTITY_GROUPS: Final[Mapping[Quantity, tuple[str, ...]]] = {
    Quantity.FLAT_PATH_OUTCOME: ("A",),
    Quantity.POLICY_DIFFERENCE: ("C", "G"),
    Quantity.CONTRACT_TERM_EFFECT: ("D",),
    Quantity.TAIL_LAW_SENSITIVITY: ("E",),
    Quantity.DEFAULT_LIQUIDITY_EFFECT: ("F",),
    Quantity.INTERACTION: ("F",),
    Quantity.SCENARIO_OUTCOME: ("H",),
    Quantity.DECLARED_SENSITIVITY: ("G", "H"),
}
"""Groups of the plan whose results carry each quantity, for a plan that holds only some
groups (a trial of part of the design)."""


class ResultsError(RuntimeError):
    """Raised when the results cannot be built from what is stored."""


@dataclass(frozen=True, slots=True)
class BuildSummary:
    """What a build wrote.

    Attributes:
        aggregates: Cell aggregates written.
        contrasts: Comparison records written.
        not_finished: Cells and searches entered as not finished.
        register: Path of the claim register.
        coverage: Claims of each quantity by status.
    """

    aggregates: int
    contrasts: int
    not_finished: int
    register: Path
    coverage: Mapping[str, Mapping[str, int]]


def _sample_of(store: StudyStore, spec: TargetedPlan | RandomPlan) -> PathSample:
    sample = stored_sample(store, spec.holder, spec.name)
    if sample is None:
        raise ResultsError(f"sample {spec.name} of {spec.holder.short_hash} is not stored")
    return sample


def weighted_design(store: StudyStore, spec: TargetedPlan | RandomPlan) -> TargetedSample:
    """The design of a stored sample for the weighted estimators: its strata with their
    populations and inclusion probabilities; the stratum drawn from the rest of the cell is
    the remainder. A sample drawn within a stratum of another sample is a sample of that
    stratum's population."""
    sample = _sample_of(store, spec)
    if isinstance(spec, RandomPlan) and spec.parent is not None:
        parent = _sample_of(store, spec.parent)
        within = str(spec.design.within)
        population = parent.stratum(within).population
        return targeted_sample(
            sample.path_ids,
            [within] * len(sample.path_ids),
            sample.inclusion,
            {within: population},
        )
    sizes = {s.name: s.population for s in sample.strata}
    return targeted_sample(
        sample.path_ids,
        sample.path_strata,
        sample.inclusion,
        sizes,
        remainder=str(Stratum.RANDOM),
    )


class ResultsBuilder:
    """Builds every result of a plan from a store.

    Args:
        plan: The plan.
        store: Storage of the study's per-path results.
        root: Repository root (inputs, the stored counterparty record).
        out: Storage written; ``store`` when None.
        run_id: Run identifier of the records.
        resamples: Paired-bootstrap resamples.
        allow_incomplete: Enter cells and searches not finished as not computed instead of
            refusing.
        log: Receives one line per stage.
    """

    def __init__(
        self,
        plan: StudyPlan,
        store: StudyStore,
        root: Path,
        *,
        out: StudyStore | None = None,
        run_id: str = "",
        resamples: int = BOOTSTRAP_RESAMPLES,
        allow_incomplete: bool = False,
        log: Callable[[str], None] = lambda line: None,
    ) -> None:
        self.plan = plan
        self.store = store
        self.root = Path(root)
        self.out = store if out is None else out
        self.run_id = run_id
        self.resamples = resamples
        self.allow_incomplete = allow_incomplete
        self.log = log
        self.resolver = StudyResolver.from_root(self.root)
        self.specs = plan.plans()
        self._rows: dict[str, SummaryArray | None] = {}
        self._navs: dict[tuple[str, str, str], float] = {}
        self.not_finished: dict[str, str] = {}
        self.aggregates: dict[str, Mapping[str, object]] = {}
        self.contrasts_written = 0

    # Reading -------------------------------------------------------------------------

    def _cells(self, letter: str) -> tuple[Cell, ...]:
        group = self.plan.find(letter)
        return () if group is None else group.design.cells

    def opening_nav(self, cell: Cell) -> float:
        """Opening NAV of a cell's configuration, USD millions."""
        key = (cell.configuration, cell.terms.key, cell.sensitivity.key)
        if key not in self._navs:
            configuration = self.resolver.configuration(cell)
            parameters = self.resolver.parameters(cell)
            self._navs[key] = open_institution(configuration, parameters).state.nav()
        return self._navs[key]

    def status_reason(self, cell: Cell) -> str | None:
        """Stored reason a cell was not computed; None otherwise."""
        state = self.store.read_state(cell, "status")
        if state is not None and state.get("state") == "not_computed":
            return str(state.get("reason") or "not computed within the declared budget")
        return None

    def plan_names(self, cell: Cell) -> tuple[str, ...]:
        """Names of a stochastic cell's plans."""
        return tuple(spec.name for spec in self.specs.get(cell.key, ()))

    def rows(self, cell: Cell) -> SummaryArray | None:
        """Stored rows of a cell (every plan); None when not complete."""
        if cell.key in self._rows:
            return self._rows[cell.key]
        found: SummaryArray | None
        try:
            if cell.stochastic:
                for name in self.plan_names(cell):
                    stored = stored_plan(self.store, cell, name)
                    if stored is None or not plan_complete(self.store, cell, stored):
                        raise RunnerError(f"plan {name} is not complete")
                found = read_cell_rows(self.store, cell, self.plan_names(cell))
            else:
                found = read_cell_rows(self.store, cell)
        except RunnerError:
            found = None
        self._rows[cell.key] = found
        return found

    def sample_spec(self, cell: Cell) -> TargetedPlan | RandomPlan | None:
        """The sample plan of a sampled arm; None for a cell on a block of paths."""
        for spec in self.specs.get(cell.key, ()):
            if isinstance(spec, TargetedPlan | RandomPlan):
                return spec
        return None

    def escalated(self, cell: Cell) -> bool:
        """Whether a sampled arm was extended to every path of its cell."""
        for spec in self.specs.get(cell.key, ()):
            if isinstance(spec, EscalationPlan):
                state = self.store.read_state(
                    cell, f"{ESCALATION_STATE_PREFIX}{spec.source.design.name}"
                )
                return bool(state and state.get("escalate"))
        return False

    def sampled(self, cell: Cell) -> bool:
        """True for an arm whose estimates carry design weights."""
        return self.sample_spec(cell) is not None and not self.escalated(cell)

    def missing(self, subject: str) -> str:
        """Record a subject not finished, or refuse.

        Raises:
            ResultsError: Unless incomplete results are allowed.
        """
        if not self.allow_incomplete:
            raise ResultsError(f"{subject} is not finished; resume the study first")
        self.not_finished[subject] = NOT_FINISHED
        return NOT_FINISHED

    # Aggregates ----------------------------------------------------------------------

    def _sampled_aggregate(self, cell: Cell, rows: SummaryArray) -> dict[str, object]:
        spec = self.sample_spec(cell)
        if spec is None:
            raise ResultsError(f"{cell.short_hash} is not a sampled arm")
        design = weighted_design(self.store, spec)
        own = sampled_rows(rows, design)
        share = computational_share(design, own)
        incidence = weighted_incidence(design, binary_outcome(own, "failure"))
        economic = weighted_incidence(design, binary_outcome(own, "economic_failure"))
        return {
            "context": plain_record(CellContext.of(cell)),
            "counts": path_counts(rows).as_record(),
            "status": share.status,
            "sampled": {
                "plan": spec.name,
                "holder": spec.holder.key,
                "design": design.as_record(),
                "computational": plain_record(share),
            },
            "weighted_incidence": {
                "contractual": plain_record(incidence),
                "economic": plain_record(economic),
            },
            "statement": SAMPLED_REASON,
        }

    def aggregate(self, cell: Cell) -> Mapping[str, object] | None:
        """Aggregate of a cell, written; None when the cell has no result."""
        rows = self.rows(cell)
        if rows is None:
            return None
        if cell.stochastic and self.sampled(cell):
            record: dict[str, object] = self._sampled_aggregate(cell, rows)
        else:
            record = cell_aggregate(cell, rows, opening_nav=self.opening_nav(cell))
        if cell.shock is not None and cell.shock.is_flat:
            label = flat_path_label(
                cell,
                rows,
                first_market_inflow=first_market_inflow(self.resolver.configuration(cell)),
            )
            record["flat_path_label"] = label.as_record()
        return record

    def regime_labels(self, cells: Sequence[Cell]) -> None:
        """Add to every funding-regime flat cell the labels with each matching stochastic
        cell on a block of paths, and to each such stochastic cell its flat-path label."""
        stochastic = [c for c in cells if c.stochastic and not self.sampled(c)]
        for flat in cells:
            if (
                flat.shock is None
                or not flat.shock.is_flat
                or not isinstance(flat.funding, FundingRegimeRef)
                or flat.key not in self.aggregates
            ):
                continue
            flat_rows = self.rows(flat)
            if flat_rows is None:
                continue
            inflow = first_market_inflow(self.resolver.configuration(flat))
            labels = []
            for cell in stochastic:
                if not (
                    cell.configuration == flat.configuration
                    and cell.funding == flat.funding
                    and cell.standby_limit == flat.standby_limit
                    and cell.policy == flat.policy
                    and cell.terms == flat.terms
                    and cell.sensitivity == flat.sensitivity
                    and cell.default.mode is DefaultMode.NONE
                    and cell.key in self.aggregates
                ):
                    continue
                rows = self.rows(cell)
                if rows is None:
                    continue
                label = flat_path_label(flat, flat_rows, cell, rows, first_market_inflow=inflow)
                labels.append(label.as_record())
                updated = dict(self.aggregates[cell.key])
                updated["flat_path_label"] = label.as_record()
                self.aggregates[cell.key] = updated
            updated_flat = dict(self.aggregates[flat.key])
            updated_flat["stochastic_labels"] = labels
            self.aggregates[flat.key] = updated_flat

    def write_aggregates(self) -> list[CellSource]:
        """Aggregates of every cell of the plan; the sources of the register."""
        cells = self.plan.cells()
        for index, cell in enumerate(cells):
            if self.status_reason(cell) is not None:
                continue
            found = self.aggregate(cell)
            if found is not None:
                self.aggregates[cell.key] = found
            if index % 5000 == 4999:
                self.log(f"aggregates: {index + 1} of {len(cells)} cells")
        self.regime_labels(cells)
        sources: list[CellSource] = []
        for cell in cells:
            aggregate = self.aggregates.get(cell.key)
            if aggregate is not None:
                self.out.write_aggregate(cell, aggregate, run_id=self.run_id)
                sources.append(CellSource(cell, aggregate))
                continue
            reason = self.status_reason(cell) or self.missing(f"cell {cell.key}")
            sources.append(CellSource(cell, None, reason))
        self.log(f"aggregates: {len(self.aggregates)} written")
        return sources

    # Contrasts -----------------------------------------------------------------------

    def compare(self, contrast: Contrast) -> dict[str, object] | None:
        """The comparison record of a contrast; None when an arm has no result."""
        base_cell, other_cell = contrast.base, contrast.other
        base = self.rows(base_cell)
        other = self.rows(other_cell)
        if base is None or other is None:
            return None
        nav = self.opening_nav(base_cell)
        if contrast.factor is Factor.DEFAULT:
            n = int(other.shape[0])
            weighted = with_design_weights(base[:n], other)
            return compare(
                contrast, weighted, other, opening_nav=nav, resamples=self.resamples
            ).as_record()
        spec = self.sample_spec(other_cell)
        if spec is None or self.escalated(other_cell):
            return compare(
                contrast, base, other, opening_nav=nav, resamples=self.resamples
            ).as_record()
        if isinstance(spec, RandomPlan) and spec.parent is not None:
            design = weighted_design(self.store, spec)
            record = compare(
                contrast,
                sampled_rows(base, design),
                sampled_rows(other, design),
                opening_nav=nav,
                resamples=self.resamples,
            ).as_record()
            record["sample"] = {"plan": spec.name, "design": design.as_record()}
            record["note"] = FORECAST_NOTE
            return record
        design = weighted_design(self.store, spec)
        result = targeted_compare(
            base_cell, other_cell, design, base, other, opening_nav=nav, resamples=self.resamples
        )
        return result.as_record()

    def write_contrasts(self) -> None:
        """Every comparison record of the plan."""
        seen: set[str] = set()
        for group in self.plan.groups:
            for contrast in group.design.contrasts:
                if contrast.key in seen:
                    continue
                seen.add(contrast.key)
                record = self.compare(contrast)
                if record is None:
                    continue
                self.out.write_record(
                    contrast_envelope(record, self.run_id), short_name(contrast.key)
                )
                self.contrasts_written += 1
        self.log(f"comparisons: {self.contrasts_written} written")

    # Study records -------------------------------------------------------------------

    def write(self, kind: str, name: str, payload: Mapping[str, object]) -> str:
        """Write a study record; returns its artefact name."""
        self.out.write_record(Envelope(kind, RECORD_SCHEMA, self.run_id, dict(payload)), name)
        return f"{kind}/{name}"

    def interaction_records(self) -> list[RecordClaim]:
        """The interaction decomposition of each policy and dependence parameter."""
        group = self.plan.find("F")
        claims: list[RecordClaim] = []
        if group is None:
            return claims
        by_key: dict[tuple[str, float], dict[Cell, SummaryArray]] = {}
        for contrast in group.design.contrasts:
            base, forced = contrast.base, contrast.other
            beta = float(forced.default.beta or 0.0)
            base_rows, forced_rows = self.rows(base), self.rows(forced)
            if base_rows is None or forced_rows is None:
                continue
            n = int(forced_rows.shape[0])
            cells = by_key.setdefault((forced.policy, beta), {})
            cells[base] = with_design_weights(base_rows[:n], forced_rows)
            cells[forced] = forced_rows
        for (policy, beta), cells in sorted(by_key.items()):
            if len(cells) != 8:
                continue
            record = interaction(cells).as_record()
            record["policy"] = policy
            record["beta"] = beta
            artefact = self.write("interaction", f"{policy}-beta-{beta!r}", record)
            claims += interaction_claims(record, artefact)
        if not claims:
            reason = self.missing("the interaction design")
            claims.append(RecordClaim("interaction", "interaction", None, "not_computed", reason))
        return claims

    def convergence_records(self) -> list[RecordClaim]:
        """The convergence check of the headline quantities."""
        items: list[ConvergenceItem] = []
        for _, point in HEADLINE_CELLS:
            blocks: dict[str, list[SummaryArray]] = {}
            for policy in RESILIENCE_POLICIES:
                cell = point.cell(policy)
                rows = self.rows(cell)
                stored = stored_plan(self.store, cell, PRINCIPAL_PLAN)
                if rows is None or stored is None:
                    continue
                blocks[policy] = [rows[a:b] for a, b in stored.block_positions()]
                items += items_for(cell, blocks[policy])
            base, other = PAIRED_HEADLINE_POLICIES
            if base in blocks and other in blocks:
                items.append(
                    paired_items_for(
                        point.cell(base), point.cell(other), blocks[base], blocks[other]
                    )
                )
        if not items:
            if self.plan.find("C") is None:
                return []
            reason = self.missing("the convergence check of the headline cells")
            return [
                RecordClaim(
                    "convergence|headline", "convergence/headline", None, "not_computed", reason
                )
            ]
        records = convergence(items)
        artefact = self.write(
            "convergence", "headline", {"records": [plain_record(r) for r in records]}
        )
        return convergence_claims(records, artefact)

    def calibration_records(self) -> list[RecordClaim]:
        """The calibration-uncertainty spread of the headline quantities."""
        claims: list[RecordClaim] = []
        for _, point in HEADLINE_CELLS:
            for policy in RESILIENCE_POLICIES:
                claims += calibration_claims(point.cell(policy), None, "design/calibration")
        return claims

    def sizing_records(self) -> list[RecordClaim]:
        """The first-order sizing model beside the engine on every resilience cell."""
        comparisons = []
        for cell in self._cells("C"):
            rows = self.rows(cell)
            if rows is None:
                continue
            configuration = self.resolver.configuration(cell)
            parameters = self.resolver.parameters(cell)
            model = self.resolver.market_model(cell, configuration, parameters)
            paths = simulate(model, role_block(PathRole.FINAL, 0, int(rows.shape[0])))
            if not np.array_equal(paths.path_ids, rows["path_id"]):
                raise ResultsError(f"{cell.short_hash}: the paths are not the cell's paths")
            book = prepare_book(
                configuration, parameters, SizingOptions(standby_limit=cell.standby_limit)
            )
            funding = cell.funding
            if not isinstance(funding, FundingRegimeRef):
                continue
            scenario = regime_scenario(self.resolver.regimes, self.resolver.lattice, funding.name)
            outcomes = sizing_outcomes(book, scenario, SizingPolicy(cell.policy), paths)
            comparisons.append((cell, sizing_comparison(rows, outcomes)))
        engine = {}
        for cell in self._cells("E"):
            rows = self.rows(cell)
            if cell.law == "gaussian" and rows is not None:
                engine[cell.key] = failure_incidence(rows)
        artefact = "sizing/comparison"
        claims = sizing_claims(comparisons, sizing_figure_grid(), artefact, engine=engine)
        self.write(
            "sizing",
            "comparison",
            {"cells": [{"cell": c.key, "comparison": plain_record(r)} for c, r in comparisons]},
        )
        return claims

    def search_sources(self) -> tuple[list[SearchSource], list[SeverityChange], RecordClaim]:
        """Every search with its stored record, the changes of the least severity of the
        term variants, and the pooled audit."""
        sources: list[SearchSource] = []
        payloads: dict[str, Mapping[str, object]] = {}
        for work in self.plan.searches():
            try:
                payload = stored_search(self.store, work.target)
            except SearchError as exc:
                raise ResultsError(str(exc)) from None
            if payload is None:
                reason = self.missing(f"search {work.target.key}")
                sources.append(SearchSource(work.target, None, work.target.short_hash, reason))
                continue
            payloads[work.key] = payload
            sources.append(SearchSource(work.target, None, work.target.short_hash, record=payload))
        changes: list[SeverityChange] = []
        for work in self.plan.searches():
            if work.part != "terms" or work.key not in payloads:
                continue
            base = replace(work.target, terms=REFERENCE_TERMS, standby_limit=STANDBY_REFERENCE)
            if base.key not in payloads:
                continue
            changes.append(
                severity_change(
                    search_outcome(payloads[base.key]), search_outcome(payloads[work.key])
                )
            )
        searched = [p for p in payloads.values() if _searched(p)]
        pooled = pool_audits(AuditCounts.from_payload(p) for p in searched)
        audit = {
            "searches": len(payloads),
            "searched": len(searched),
            "flat_path_failures_not_searched": len(payloads) - len(searched),
            "audit": pooled.record(),
            "fell_back": sum(1 for p in searched if _fell_back(p)),
        }
        artefact = self.write("reverse_audit", "pooled", audit)
        return sources, changes, RecordClaim("reverse_audit|pooled", artefact, audit)

    def counterparty_records(self) -> tuple[list[RecordClaim], list[RecordClaim]]:
        """Dependence and credit-loss claims of the stored counterparty study record."""
        kind, name = COUNTERPARTY_RECORD
        path = self.root / "data" / "study" / kind / f"{name}.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ResultsError(f"the stored counterparty record cannot be read: {exc}") from exc
        artefact = f"{kind}/{name}"
        return dependence_claims(record, artefact), credit_loss_claims(record, artefact)

    def not_computed_records(self) -> dict[Quantity, list[RecordClaim]]:
        """Declared subjects the plan enters as not computed."""
        out: dict[Quantity, list[RecordClaim]] = {}
        for group in self.plan.groups:
            for item in group.not_computed:
                out.setdefault(Quantity(item.quantity), []).append(
                    RecordClaim(
                        item.subject, f"design/{group.id}", None, "not_computed", item.reason
                    )
                )
        return out

    def catalogue_record(self) -> list[RecordClaim]:
        """The comparison of the two computations of the scenario catalogue."""
        group = self.plan.find("H")
        if group is None or not group.design.deterministic_cells:
            return []
        stored = self.store.read_record("catalogue_replicate", "replicate")
        if stored is None:
            reason = self.missing("the second computation of the scenario catalogue")
            return [
                RecordClaim(
                    "catalogue_replicate",
                    "catalogue_replicate/replicate",
                    None,
                    "not_computed",
                    reason,
                )
            ]
        if self.out is not self.store:
            self.out.write_record(stored, "replicate")
        payload = dict(stored.payload)
        status = REPORTED if not payload.get("differing") else NOT_VERIFIED
        found = None if status == REPORTED else "the two computations differ"
        return [
            RecordClaim(
                "catalogue_replicate", "catalogue_replicate/replicate", payload, status, found
            )
        ]

    # Register ------------------------------------------------------------------------

    def build(self) -> BuildSummary:
        """Build every result and the register."""
        groups = [g.design for g in self.plan.groups if g.design.cells or g.design.targets]
        check_design(
            self.plan.cells(),
            [s.target for s in self.plan.searches()],
            named_lattice_points(self.resolver.lattice),
        )
        cells = self.write_aggregates()
        self.write_contrasts()
        contrast_sources = list(claim_contrast_sources(self.out, groups))
        for source in contrast_sources:
            if source.record is None and not any(
                c.cell.key in (source.contrast.base.key, source.contrast.other.key)
                and c.aggregate is None
                for c in cells
            ):
                self.missing(f"contrast {source.contrast.key}")
        searches, changes, audit = self.search_sources()
        dependence, credit = self.counterparty_records()
        records: dict[Quantity, list[RecordClaim]] = {
            Quantity.INTERACTION: self.interaction_records(),
            Quantity.CONVERGENCE: self.convergence_records(),
            Quantity.CALIBRATION_SPREAD: self.calibration_records(),
            Quantity.SIZING_COMPARISON: self.sizing_records(),
            Quantity.DEPENDENCE: dependence,
            Quantity.EXPECTED_CREDIT_LOSS: credit,
            Quantity.LEAST_SEVERE_SHOCK: [audit],
            Quantity.SCENARIO_OUTCOME: self.catalogue_record(),
        }
        for quantity, entries in self.not_computed_records().items():
            records.setdefault(quantity, []).extend(entries)
        resilience = [
            (
                c,
                self.rows(c),
                self.status_reason(c) or (None if self.rows(c) is not None else NOT_FINISHED),
            )
            for c in self._cells("C")
        ]
        flat = [
            (c, scenario_outcome(rows))
            for c in self._cells("A")
            if (rows := self.rows(c)) is not None
        ]
        self.write("resilience", "restatement", resilience_restatement(resilience, flat))
        for group in self.plan.groups:
            design = group.design
            if not (design.cells or design.targets):
                continue
            keys = {c.key for c in design.cells}
            ckeys = {c.key for c in design.contrasts}
            envelope = group_summary(
                design,
                [s for s in cells if s.cell.key in keys],
                [s for s in contrast_sources if s.contrast.key in ckeys],
                self.run_id,
            )
            self.out.write_record(envelope, design.id)
        reasons = {Quantity.EXPOSURE: EXPOSURE_REASON}
        for quantity, letters in QUANTITY_GROUPS.items():
            if not any(self.plan.find(letter) for letter in letters):
                reasons[quantity] = f"the plan holds no group {' or '.join(letters)}"
        register = build_register(
            cells=cells,
            contrasts=contrast_sources,
            searches=searches,
            severity_changes=changes,
            records=records,
            reasons=reasons,
            by_design=design_claims(),
        )
        path = self.out.write_record(register.envelope(self.run_id), "register")
        coverage = register.coverage()
        self.write(
            RESULTS_KIND,
            "summary",
            {
                "plan": self.plan.digest,
                "aggregates": len(self.aggregates),
                "contrasts": self.contrasts_written,
                "not_finished": sorted(self.not_finished),
                "coverage": coverage,
            },
        )
        self.log(f"register: {len(register.claims)} claims")
        return BuildSummary(
            aggregates=len(self.aggregates),
            contrasts=self.contrasts_written,
            not_finished=len(self.not_finished),
            register=path,
            coverage=coverage,
        )


def _searched(payload: Mapping[str, object]) -> bool:
    method = payload.get("method")
    return not (isinstance(method, Mapping) and method.get("searched") is False)


def _fell_back(payload: Mapping[str, object]) -> bool:
    method = payload.get("method")
    return isinstance(method, Mapping) and bool(method.get("fell_back"))


__all__ = [
    "EXPOSURE_REASON",
    "FORECAST_NOTE",
    "NOT_FINISHED",
    "QUANTITY_GROUPS",
    "RESULTS_KIND",
    "SAMPLED_REASON",
    "BuildSummary",
    "ResultsBuilder",
    "ResultsError",
    "weighted_design",
]
