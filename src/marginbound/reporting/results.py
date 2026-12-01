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
  reverse-stress searches with the searches repeated with the full scan beside it, the
  group summaries and the restatement of the resilience figures;
* the claim register: every declared quantity with its value or the documented reason it
  was not computed.

A search repeated with the full scan is reported by its current record (the one that
supersedes the earlier), with the statement that it was repeated, why, and both
severities; the pooled audit keeps the counts of the searches as audited at the time. A
search whose final verification is unconverged carries the unconverged statement in every
derived record, whatever its stored record says; a cell computed again after the study ran
is disclosed in its aggregate, its comparisons, its register entries, the contract-term
section of the headline and the study results summary
(``marginbound.reporting.disclosure``).
Every p-value that underflows to zero is stated as below the smallest representable value.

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
from marginbound.market.streams import CALIBRATION_SET_COUNT
from marginbound.reporting.calibration import METHOD as CALIBRATION_METHOD
from marginbound.reporting.calibration import (
    CalibrationError,
    calibration_weights,
    default_effect_spread,
)
from marginbound.reporting.claims import (
    CellSource,
    ClaimRegister,
    ContrastSource,
    ConvergenceItem,
    FamilyTest,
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
    default_effect_calibration_claims,
    dependence_claims,
    design_claims,
    exposure_claims,
    family_tests,
    group_summary,
    interaction_claims,
    items_for,
    paired_items_for,
    resilience_restatement,
    short_name,
    sizing_claims,
    sizing_figure_grid,
    stated_record,
    stored_calibration_claims,
    with_family_tests,
)
from marginbound.reporting.claims import (
    contrast_sources as claim_contrast_sources,
)
from marginbound.reporting.disclosure import recomputation_disclosure, stated_search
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
from marginbound.reporting.headline import (
    HEADLINE_KIND,
    HEADLINE_SCHEMA_VERSION,
    HeadlineSources,
    headline_record,
)
from marginbound.reporting.interaction import interaction
from marginbound.reporting.manifest import Envelope
from marginbound.reporting.paired import (
    BOOTSTRAP_RESAMPLES,
    FORECAST_DISCLOSURE,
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
from marginbound.stress.cells import NAMED_LATTICE_POINTS as NAMED_POINT_NAMES
from marginbound.stress.cells import (
    OPTIMISED_POLICY,
    REFERENCE_TERMS,
    STANDBY_REFERENCE,
    STANDBY_TERM_LEVELS,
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
from marginbound.stress.exposure import ExposureStudyError, stored_exposure
from marginbound.stress.publish import MAX_FILE_BYTES
from marginbound.stress.recompute import recomputation_record
from marginbound.stress.reverse import SUPERSEDES, AuditCounts, pool_audits
from marginbound.stress.runner import (
    RunnerError,
    counterparty_model,
    plan_complete,
    read_cell_rows,
    resolve_cell,
    stored_plan,
    with_design_weights,
)
from marginbound.stress.sampling import PRINCIPAL_PLAN
from marginbound.stress.scenarios import StudyResolver, first_market_inflow
from marginbound.stress.searching import (
    SearchError,
    current_search,
    earlier_summary,
    stored_search,
)
from marginbound.stress.storage import PUBLIC_STUDY_DIR, StudyStore
from marginbound.stress.study import COUNTERPARTY_RECORD, RECOVERY_NOT_RUN, SearchWork, StudyPlan
from marginbound.stress.summary import (
    NUMERICAL_UNMET_AMOUNT,
    STATUS_CODES,
    SummaryArray,
    computational_mask,
    failure_mask,
    status_of,
)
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
    "not computed: no exposure record of the exposure-only engine is stored, and the "
    "stored counterparty study record holds the dependence measure and the expected "
    "credit losses on 1,000,000 paths but no exposure profiles"
)
CALIBRATION_KIND: Final = "calibration"
"""Kind of the calibration-spread record of the default effects."""
CALIBRATION_RECORD: Final = "default_effect"
RECORD_SCHEMAS: Final[Mapping[str, int]] = {
    HEADLINE_KIND: HEADLINE_SCHEMA_VERSION,
    CALIBRATION_KIND: 2,
}
"""Schema versions of the record kinds whose fields have changed since version 1; every
other kind is written at ``RECORD_SCHEMA``."""
FORECAST_NOTE: Final = (
    "paired on the paths drawn from the certainty stratum of the targeted sample of the "
    "headline cell: the change is that of those paths, not of the whole cell"
)
NOT_VERIFIED_NOTE: Final = (
    "a cell of the contrast is not verified (paths with a computational status exceed 0.1% "
    "of the cell): the figure is not reported as a finding; bound_low and bound_high give "
    "the difference with every path of unknown outcome set to lower and to raise it"
)
RECOVERY_REASON: Final = (
    "the recovery rate changes only the credit loss of a defaulted dealer, and H1 models no "
    "dealer default; the stored counterparty study record holds expected credit losses at "
    "the reference recovery of 40% only, and the exposure-only run of this study computes "
    "exposure profiles, not credit losses (this reason replaces the one in the study_plan "
    "record, which states that no exposure-only run is made)"
)
"""Corrected reason of the recovery sensitivities, replacing the stored study plan's text."""
REASON_CORRECTIONS: Final[Mapping[str, str]] = {RECOVERY_NOT_RUN: RECOVERY_REASON}
"""Reasons of the stored study plan that no longer hold, with the text that replaces them."""
TAIL_LAW_POLICY_NOTE: Final = (
    "the paired difference in incidence between the waterfall and buffer policies under "
    "Gaussian innovations, on the same paths as the tail-law cells; no engine run beyond "
    "those cells"
)
UNMET_OPTIMISER_THRESHOLD: Final = 1e-5
"""Unmet amount below which a failure of the rolling-horizon policy is counted apart."""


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
        published: Path | None = None,
        log: Callable[[str], None] = lambda line: None,
    ) -> None:
        self.plan = plan
        self.store = store
        self.root = Path(root)
        self.out = store if out is None else out
        self.run_id = run_id
        self.resamples = resamples
        self.allow_incomplete = allow_incomplete
        self.published = self.root / PUBLIC_STUDY_DIR if published is None else Path(published)
        self.log = log
        self.resolver = StudyResolver.from_root(self.root)
        self.specs = plan.plans()
        self._rows: dict[str, SummaryArray | None] = {}
        self._navs: dict[tuple[str, str, str], float] = {}
        self._counterparty: Mapping[str, object] | None = None
        self.not_finished: dict[str, str] = {}
        self.aggregates: dict[str, Mapping[str, object]] = {}
        self.contrasts_written = 0
        self.contrast_records: dict[str, Mapping[str, object]] = {}
        self.search_payloads: dict[str, Mapping[str, object]] = {}
        self.superseded_payloads: dict[str, Mapping[str, object]] = {}
        self.audit_record: Mapping[str, object] = {}
        self.change_records: list[Mapping[str, object]] = []
        self.interaction_payloads: list[Mapping[str, object]] = []
        self.convergence_payloads: list[Mapping[str, object]] = []
        self.restatement: Mapping[str, object] = {}
        self.calibration_record: Mapping[str, object] = {}
        self.optimiser_record: Mapping[str, object] = {}
        self.tail_law_sources: list[ContrastSource] = []
        self._again: dict[str, dict[str, object] | None] = {}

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

    def computed_again(self, cell: Cell) -> dict[str, object] | None:
        """The disclosure of a cell computed again after the study ran, from its stored
        recomputation state; None for a cell never computed again."""
        if cell.key not in self._again:
            found = None
            if cell.stochastic:
                found = recomputation_disclosure(recomputation_record(self.store, cell))
            self._again[cell.key] = found
        return self._again[cell.key]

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
        again = self.computed_again(cell)
        if again is not None:
            record["computed_again"] = again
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

    def _with_status(
        self, contrast: Contrast, record: dict[str, object], base: SummaryArray, other: SummaryArray
    ) -> dict[str, object]:
        """A comparison record of paired arms with its status and the paths with a
        computational status in each arm over the paths compared: not verified when a cell
        of the contrast is not verified."""
        n = min(int(base.shape[0]), int(other.shape[0]))
        statuses = [
            _mapping_or_empty(self.aggregates.get(c.key)).get("status")
            for c in (contrast.base, contrast.other)
        ]
        verified = NOT_VERIFIED not in statuses
        record["status"] = REPORTED if verified else NOT_VERIFIED
        record["computational"] = {
            "base": int(np.count_nonzero(computational_mask(base[:n]))),
            "other": int(np.count_nonzero(computational_mask(other[:n]))),
            "paths": n,
        }
        if not verified:
            record["status_note"] = NOT_VERIFIED_NOTE
        return record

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
            found = compare(contrast, weighted, other, opening_nav=nav, resamples=self.resamples)
            record = found.as_record()
            # The comparison pairs the first paths of the base cell with the forced arm; the
            # record states the base cell's own path count, as for every other contrast.
            record["base_paths"] = int(base.shape[0])
            return self._with_status(contrast, record, weighted, other)
        spec = self.sample_spec(other_cell)
        if spec is None or self.escalated(other_cell):
            found = compare(contrast, base, other, opening_nav=nav, resamples=self.resamples)
            return self._with_status(contrast, found.as_record(), base, other)
        if isinstance(spec, RandomPlan) and spec.parent is not None:
            design = weighted_design(self.store, spec)
            first, second = sampled_rows(base, design), sampled_rows(other, design)
            record = compare(
                contrast, first, second, opening_nav=nav, resamples=self.resamples
            ).as_record()
            record["sample"] = {"plan": spec.name, "design": design.as_record()}
            record["note"] = FORECAST_NOTE
            return self._with_status(contrast, record, first, second)
        design = weighted_design(self.store, spec)
        result = targeted_compare(
            base_cell,
            other_cell,
            design,
            base,
            other,
            opening_nav=nav,
            resamples=self.resamples,
            escalate=spec.design.escalate,
        )
        return result.as_record()

    def tail_law_policy_contrasts(self) -> tuple[Contrast, ...]:
        """The paired difference in incidence between the waterfall and buffer policies
        under Gaussian innovations in each headline cell: both arms are cells of the
        tail-law design on identical paths, so no engine run is needed."""
        cells = {c.key for c in self._cells("E")}
        base_policy, other_policy = PAIRED_HEADLINE_POLICIES
        out = []
        for _, point in HEADLINE_CELLS:
            base = point.cell(base_policy).but(law="gaussian")
            other = point.cell(other_policy).but(law="gaussian")
            if base.key in cells and other.key in cells:
                out.append(Contrast(Factor.POLICY, base, other))
        return tuple(out)

    def write_contrasts(self) -> None:
        """Every comparison record of the plan, and the paired policy difference under
        Gaussian innovations of each headline cell."""
        seen: set[str] = set()
        contrasts = [c for group in self.plan.groups for c in group.design.contrasts]
        for contrast in (*contrasts, *self.tail_law_policy_contrasts()):
            if contrast.key in seen:
                continue
            seen.add(contrast.key)
            record = self.compare(contrast)
            if record is None:
                continue
            again = [
                {"arm": arm, "cell": cell.key, **found}
                for arm, cell in (("base", contrast.base), ("other", contrast.other))
                if (found := self.computed_again(cell)) is not None
            ]
            if again:
                record = {**record, "computed_again": again}
            self.contrast_records[contrast.key] = record
            self.out.write_record(contrast_envelope(record, self.run_id), short_name(contrast.key))
            self.contrasts_written += 1
        self.log(f"comparisons: {self.contrasts_written} written")

    def tail_law_policy_sources(self) -> list[ContrastSource]:
        """Register sources of the paired policy differences under Gaussian innovations,
        entered under the tail-law sensitivity with their exact tests Holm-adjusted across
        them."""
        extra = self.tail_law_policy_contrasts()
        sources = []
        for contrast in extra:
            record = self.contrast_records.get(contrast.key)
            reason = None if record is not None else self.missing(f"contrast {contrast.key}")
            sources.append(
                ContrastSource(contrast, record, reason, len(extra), Quantity.TAIL_LAW_SENSITIVITY)
            )
        return with_family_tests(sources, family_tests(sources))

    # Study records -------------------------------------------------------------------

    def write(self, kind: str, name: str, payload: Mapping[str, object]) -> str:
        """Write a study record, its underflowing p-values stated; returns its artefact
        name."""
        self.out.write_record(
            Envelope(
                kind,
                RECORD_SCHEMAS.get(kind, RECORD_SCHEMA),
                self.run_id,
                stated_record(payload),
            ),
            name,
        )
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
            self.interaction_payloads.append(record)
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
        self.convergence_payloads = [plain_record(r) for r in records]
        artefact = self.write("convergence", "headline", {"records": self.convergence_payloads})
        return convergence_claims(records, artefact)

    def calibration_records(self) -> list[RecordClaim]:
        """The calibration-uncertainty spread: not applicable to the headline cells, which
        model no dealer default; by reweighting for the default effects of the interaction
        design; from the stored dependence record for the expected credit loss and the
        dependence measure."""
        claims: list[RecordClaim] = []
        for _, point in HEADLINE_CELLS:
            for policy in RESILIENCE_POLICIES:
                claims += calibration_claims(point.cell(policy), None, "design/calibration")
        claims += self.default_effect_calibration()
        kind, name = COUNTERPARTY_RECORD
        claims += stored_calibration_claims(self.counterparty_record(), f"{kind}/{name}")
        return claims

    def default_effect_calibration(self) -> list[RecordClaim]:
        """Calibration spread of the default-effect quantities of every forced-default
        contrast by reweighting the stored outcomes; written as a study record."""
        group = self.plan.find("F")
        if group is None:
            return []
        artefact = f"{CALIBRATION_KIND}/{CALIBRATION_RECORD}"
        claims: list[RecordClaim] = []
        entries: list[dict[str, object]] = []
        for contrast in group.design.contrasts:
            if contrast.factor is not Factor.DEFAULT:
                continue
            forced = contrast.other
            design = forced.default
            base_rows, forced_rows = self.rows(contrast.base), self.rows(forced)
            if base_rows is None or forced_rows is None or design.dealer is None:
                reason = self.missing(f"contrast {contrast.key}")
                claims.append(
                    RecordClaim(
                        f"calibration_spread|{contrast.key}", artefact, None, "not_computed", reason
                    )
                )
                continue
            if design.calibration_set != 0:
                raise ResultsError(f"{forced.short_hash} is not at the production calibration")
            model = counterparty_model(resolve_cell(self.resolver, forced))
            try:
                weights, check = calibration_weights(model, design.dealer, forced_rows)
                n = int(forced_rows.shape[0])
                spread = default_effect_spread(base_rows[:n], forced_rows, design.dealer, weights)
            except CalibrationError as exc:
                raise ResultsError(f"{forced.short_hash}: {exc}") from None
            items = [plain_record(q) for q in spread]
            entries.append(
                {
                    "contrast": contrast.key,
                    "policy": forced.policy,
                    "beta": design.beta,
                    "dealer": design.dealer,
                    "check": plain_record(check),
                    "quantities": items,
                }
            )
            claims += default_effect_calibration_claims(contrast, items, artefact)
        self.calibration_record = {
            "method": CALIBRATION_METHOD,
            "sets": list(range(CALIBRATION_SET_COUNT)),
            "contrasts": entries,
        }
        self.write(CALIBRATION_KIND, CALIBRATION_RECORD, self.calibration_record)
        self.log(f"calibration spread: {len(entries)} default contrasts reweighted")
        return claims

    def optimiser_records(self) -> list[RecordClaim]:
        """Properties of the rolling-horizon policy over every stored path it ran: actions
        the engine rejected (every executed action passed the common validator when
        none), proposals the common validator rejected or clipped inside the policy before
        execution, failures with an unmet amount below 1e-5 and below 1e-6, statuses and
        reconciliation, per cell and in total; written as a study record."""
        cells = []
        total: dict[str, int] = {}
        for cell in self.plan.cells():
            if cell.policy != OPTIMISED_POLICY:
                continue
            rows = self.rows(cell)
            if rows is None:
                continue
            item = optimiser_counts(rows)
            for name, value in item.items():
                if isinstance(value, int):
                    total[name] = total.get(name, 0) + value
                elif isinstance(value, Mapping):
                    for status, count in value.items():
                        key = f"status:{status}"
                        total[key] = total.get(key, 0) + int(count)
            cells.append({"cell": cell.key, **item})
        if not cells:
            return []
        totals: dict[str, object] = {k: v for k, v in total.items() if not k.startswith("status:")}
        totals["statuses"] = {
            k.removeprefix("status:"): v for k, v in total.items() if k.startswith("status:")
        }
        record = {
            "policy": OPTIMISED_POLICY,
            "cells": cells,
            "total": totals,
            "unmet_threshold": UNMET_OPTIMISER_THRESHOLD,
            "statement": OPTIMISER_STATEMENT,
        }
        self.optimiser_record = record
        artefact = self.write("optimiser", "properties", record)
        return [RecordClaim(f"optimiser_properties|{OPTIMISED_POLICY}", artefact, record)]

    def exposure_records(self) -> list[RecordClaim]:
        """Claims of the stored exposure record; none when it is not stored."""
        try:
            found = stored_exposure(self.published)
        except ExposureStudyError as exc:
            raise ResultsError(str(exc)) from None
        if found is None:
            return []
        artefact, payload = found
        return exposure_claims(_mapping_of(payload.get("exposure")), artefact)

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
        """Every search with its current record (the one superseding the earlier for a
        search repeated with the full scan, with the statement of its repetition), the
        changes of the least severity of the term variants from the current records, and
        the pooled audit of the searches as audited at the time with the repetitions
        beside it."""
        sources: list[SearchSource] = []
        payloads: dict[str, Mapping[str, object]] = {}
        audited: dict[str, Mapping[str, object]] = {}
        superseded: dict[str, Mapping[str, object]] = {}
        for work in self.plan.searches():
            try:
                original = stored_search(self.store, work.target)
                found = current_search(self.store, work.target)
            except SearchError as exc:
                raise ResultsError(str(exc)) from None
            if original is None or found is None:
                reason = self.missing(f"search {work.target.key}")
                sources.append(SearchSource(work.target, None, work.target.short_hash, reason))
                continue
            stored, name = found
            repeated = name != work.target.short_hash
            payload = stated_search(stored, original if repeated else None)
            original = stated_search(original)
            audited[work.key] = original
            payloads[work.key] = payload
            repetition = None
            if repeated:
                superseded[work.key] = original
                repetition = repetition_of(original, payload)
            sources.append(
                SearchSource(work.target, None, name, record=payload, repetition=repetition)
            )
        changes = term_changes(self.plan.searches(), payloads)
        searched = [p for p in audited.values() if _searched(p)]
        pooled = pool_audits(AuditCounts.from_payload(p) for p in searched)
        audit = {
            "searches": len(audited),
            "searched": len(searched),
            "flat_path_failures_not_searched": len(audited) - len(searched),
            "audit": pooled.record(),
            "fell_back": sum(1 for p in searched if _fell_back(p)),
            "concentration": audit_concentration(searched),
            "audited_at": AUDITED_AT_NOTE,
            "repetition": repetition_summary([(superseded[k], payloads[k]) for k in superseded]),
        }
        self.search_payloads = payloads
        self.superseded_payloads = superseded
        self.audit_record = audit
        self.change_records = [plain_record(c) for c in changes]
        artefact = self.write("reverse_audit", "pooled", audit)
        return sources, changes, RecordClaim("reverse_audit|pooled", artefact, audit)

    def counterparty_record(self) -> Mapping[str, object]:
        """The stored dependence record of the counterparty study.

        Raises:
            ResultsError: If it cannot be read.
        """
        if self._counterparty is None:
            kind, name = COUNTERPARTY_RECORD
            path = self.published / kind / f"{name}.json"
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ResultsError(f"the stored counterparty record cannot be read: {exc}") from exc
            self._counterparty = _mapping_of(record)
        return self._counterparty

    def counterparty_records(self) -> tuple[list[RecordClaim], list[RecordClaim]]:
        """Dependence and credit-loss claims of the stored counterparty study record."""
        kind, name = COUNTERPARTY_RECORD
        record = self.counterparty_record()
        artefact = f"{kind}/{name}"
        return dependence_claims(record, artefact), credit_loss_claims(record, artefact)

    def not_computed_records(self) -> dict[Quantity, list[RecordClaim]]:
        """Declared subjects the plan enters as not computed, each with its reason (a
        reason of the stored study plan that no longer holds is replaced by its correction)."""
        out: dict[Quantity, list[RecordClaim]] = {}
        for group in self.plan.groups:
            for item in group.not_computed:
                reason = REASON_CORRECTIONS.get(item.reason, item.reason)
                out.setdefault(Quantity(item.quantity), []).append(
                    RecordClaim(item.subject, f"design/{group.id}", None, "not_computed", reason)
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

    def check_sizes(self) -> None:
        """Refuse a build that leaves any published record above the size limit.

        Raises:
            ResultsError: If a published file exceeds ``MAX_FILE_BYTES``.
        """
        oversized = sorted(
            path.relative_to(self.out.public).as_posix()
            for path in self.out.public.rglob("*")
            if path.is_file() and path.stat().st_size > MAX_FILE_BYTES
        )
        if oversized:
            raise ResultsError(
                f"published files above {MAX_FILE_BYTES} bytes: {', '.join(oversized)}"
            )

    def cells_computed_again(self) -> list[dict[str, object]]:
        """The disclosure of every cell with a result that was computed again after the
        study ran, in the order of the plan."""
        out = []
        for cell in self.plan.cells():
            found = self.aggregates.get(cell.key, {}).get("computed_again")
            if isinstance(found, Mapping):
                out.append({"cell": cell.key, "aggregate": f"cells/{cell.short_hash}", **found})
        return out

    def headline_sources(
        self, register: ClaimRegister, contrast_sources: Sequence[ContrastSource] = ()
    ) -> HeadlineSources:
        """Everything the headline record is assembled from, as built."""
        escalated = {
            cell.key: self.escalated(cell)
            for letter in ("D", "G")
            for cell in self._cells(letter)
            if self.sample_spec(cell) is not None
        }
        named = dict(
            zip(NAMED_POINT_NAMES, named_lattice_points(self.resolver.lattice), strict=True)
        )
        return HeadlineSources(
            plan=self.plan,
            aggregates=self.aggregates,
            contrasts=self.contrast_records,
            searches=self.search_payloads,
            superseded=self.superseded_payloads,
            escalated=escalated,
            audit=self.audit_record,
            severity_changes=self.change_records,
            interactions=self.interaction_payloads,
            restatement=self.restatement,
            convergence=self.convergence_payloads,
            register=register.as_record(),
            calibration=self.calibration_record,
            named_points=named,
            adjusted_p_values={
                s.contrast.key: s.adjusted_p_value
                for s in (*contrast_sources, *self.tail_law_sources)
            },
            gaussian_policy=self.tail_law_policy_contrasts(),
            optimiser=self.optimiser_record,
        )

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
        stored_sources = list(claim_contrast_sources(self.out, groups))
        tests: dict[str, tuple[FamilyTest, ...]] = {}
        for design in groups:
            keys = {c.key for c in design.contrasts}
            tests[design.id] = family_tests([s for s in stored_sources if s.contrast.key in keys])
        contrast_sources = with_family_tests(
            stored_sources, [t for found in tests.values() for t in found]
        )
        for source in contrast_sources:
            if source.record is None and not any(
                c.cell.key in (source.contrast.base.key, source.contrast.other.key)
                and c.aggregate is None
                for c in cells
            ):
                self.missing(f"contrast {source.contrast.key}")
        tail_law_sources = self.tail_law_policy_sources()
        searches, changes, audit = self.search_sources()
        dependence, credit = self.counterparty_records()
        exposure = self.exposure_records()
        records: dict[Quantity, list[RecordClaim]] = {
            Quantity.POLICY_DIFFERENCE: self.optimiser_records(),
            Quantity.INTERACTION: self.interaction_records(),
            Quantity.CONVERGENCE: self.convergence_records(),
            Quantity.CALIBRATION_SPREAD: self.calibration_records(),
            Quantity.SIZING_COMPARISON: self.sizing_records(),
            Quantity.EXPOSURE: exposure,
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
        self.restatement = resilience_restatement(resilience, flat)
        self.write("resilience", "restatement", self.restatement)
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
                tests.get(design.id, ()),
            )
            self.out.write_record(envelope, design.id)
        reasons = {} if exposure else {Quantity.EXPOSURE: EXPOSURE_REASON}
        for quantity, letters in QUANTITY_GROUPS.items():
            if not any(self.plan.find(letter) for letter in letters):
                reasons[quantity] = f"the plan holds no group {' or '.join(letters)}"
        register = build_register(
            cells=cells,
            contrasts=[*contrast_sources, *tail_law_sources],
            searches=searches,
            severity_changes=changes,
            records=records,
            reasons=reasons,
            by_design=design_claims(),
        )
        for name, part in register.part_envelopes(self.run_id).items():
            self.out.write_record(part, name)
        path = self.out.write_record(register.envelope(self.run_id), "register")
        coverage = register.coverage()
        self.tail_law_sources = tail_law_sources
        self.write(
            HEADLINE_KIND,
            HEADLINE_KIND,
            headline_record(self.headline_sources(register, contrast_sources)),
        )
        self.log("headline record written")
        self.write(
            RESULTS_KIND,
            "summary",
            {
                "plan": self.plan.digest,
                "aggregates": len(self.aggregates),
                "contrasts": self.contrasts_written,
                "not_finished": sorted(self.not_finished),
                "coverage": coverage,
                "cells_computed_again": self.cells_computed_again(),
            },
        )
        self.log(f"register: {len(register.claims)} claims")
        self.check_sizes()
        return BuildSummary(
            aggregates=len(self.aggregates),
            contrasts=self.contrasts_written,
            not_finished=len(self.not_finished),
            register=path,
            coverage=coverage,
        )


def term_changes(
    searches: Sequence[SearchWork], payloads: Mapping[str, Mapping[str, object]]
) -> list[SeverityChange]:
    """Changes of the least-severe shock of every contract-term variant from its reference
    search: each search of a term variant against the search at reference terms and the
    reference standby limit, then each standby limit of the term design against that
    reference wherever the plan searches it under another part (the standby limit 0 is
    searched at the named points)."""
    changes: list[SeverityChange] = []
    bases: list[str] = []
    compared: set[str] = set()
    targets = {w.key: w.target for w in searches}
    for work in searches:
        if work.part != "terms" or work.key not in payloads:
            continue
        base = replace(work.target, terms=REFERENCE_TERMS, standby_limit=STANDBY_REFERENCE)
        if base.key not in payloads:
            continue
        if base.key not in bases:
            bases.append(base.key)
        compared.add(work.key)
        changes.append(
            severity_change(search_outcome(payloads[base.key]), search_outcome(payloads[work.key]))
        )
    for key in bases:
        target = targets.get(key)
        if target is None:
            continue
        for level in STANDBY_TERM_LEVELS:
            variant = replace(target, standby_limit=level)
            if variant.key in compared or variant.key not in payloads:
                continue
            compared.add(variant.key)
            changes.append(
                severity_change(
                    search_outcome(payloads[key]), search_outcome(payloads[variant.key])
                )
            )
    return changes


CONCENTRATION_NOTE: Final = (
    "the pooled bound treats every audited direction of the study alike; the violations "
    "found are tabulated here by search family and, within a family with a violation, by "
    "the overnight rollover, uncommitted availability, term renewal and standby limit of "
    "the lattice point, so that their concentration can be read beside the pooled bound; "
    "a search without a violation in its own audit did not scan the directions found "
    "violating in other searches"
)


def _mapping_or_empty(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _funding_coordinates(text: str) -> dict[str, object]:
    """Overnight rollover, uncommitted availability and term renewal of a lattice point's
    canonical text; empty for a funding regime."""
    if not text.startswith("lattice:"):
        return {}
    fields = dict(part.split("=", 1) for part in text.removeprefix("lattice:").split(":"))
    return {
        "overnight_rollover": float(fields["rho"]),
        "uncommitted_availability": float(fields["k"]),
        "term_renewal": fields["renew"] == "1",
    }


def _family(payload: Mapping[str, object]) -> tuple[str, str, int, str]:
    directions = _mapping_or_empty(payload.get("directions"))
    ramp = payload.get("ramp_days")
    return (
        str(payload.get("configuration")),
        str(payload.get("policy")),
        ramp if isinstance(ramp, int) else 0,
        str(directions.get("set")),
    )


def audit_concentration(payloads: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """The audit of the searched results by family (configuration, policy, ramp and
    direction set), the audit within each family with a violation by lattice-point class
    (overnight rollover, uncommitted availability, term renewal and standby limit), every
    search with a violation, and the directions found violating in each direction set."""
    families: dict[tuple[str, str, int, str], AuditCounts] = {}
    classes: dict[tuple[str, str, int, str, str], AuditCounts] = {}
    violating: dict[str, set[int]] = {}
    found: list[dict[str, object]] = []
    for payload in payloads:
        family = _family(payload)
        counts = AuditCounts.from_payload(payload)
        families[family] = families.get(family, AuditCounts()) + counts
        coordinates = _funding_coordinates(str(payload.get("funding")))
        point = {**coordinates, "standby_limit": payload.get("standby_limit")}
        key = (*family, json.dumps(point, sort_keys=True))
        classes[key] = classes.get(key, AuditCounts()) + counts
        bad = [
            int(v)
            for v in _list_of(_mapping_or_empty(payload.get("audit")).get("violating"))
            if isinstance(v, int)
        ]
        if not bad:
            continue
        violating.setdefault(family[3], set()).update(bad)
        candidate = _mapping_or_empty(payload.get("candidate"))
        found.append(
            {
                "target": payload.get("target"),
                "configuration": family[0],
                "policy": family[1],
                "ramp_days": family[2],
                "direction_set": family[3],
                "funding": payload.get("funding"),
                "standby_limit": payload.get("standby_limit"),
                "violating_directions": sorted(bad),
                "fell_back": _fell_back(payload),
                "outcome": payload.get("outcome"),
                "severity": candidate.get("severity"),
                "numerical_scale": candidate.get("numerical_scale"),
                **_disclosure(family[1]),
            }
        )
    with_violation = {f for f, c in families.items() if c.violations}
    return {
        "by_family": [
            {
                "configuration": f[0],
                "policy": f[1],
                "ramp_days": f[2],
                "direction_set": f[3],
                **c.record(),
                **_disclosure(f[1]),
            }
            for f, c in sorted(families.items())
        ],
        "by_point_class": [
            {
                "configuration": k[0],
                "policy": k[1],
                "ramp_days": k[2],
                "direction_set": k[3],
                **json.loads(k[4]),
                **c.record(),
                **_disclosure(k[1]),
            }
            for k, c in sorted(classes.items())
            if k[:4] in with_violation
        ],
        "searches_with_violation": sorted(found, key=lambda r: str(r["target"])),
        "violating_directions": [
            {"direction_set": name, "directions": sorted(found_set)}
            for name, found_set in sorted(violating.items())
        ],
        "note": CONCENTRATION_NOTE,
    }


def _disclosure(policy: str) -> dict[str, object]:
    """The forecast disclosure of a row of the rolling-horizon policy; empty otherwise."""
    return {"disclosure": FORECAST_DISCLOSURE} if policy == OPTIMISED_POLICY else {}


AUDITED_AT_NOTE: Final = (
    "the audit counts are those of the searches as audited at the time, including searches "
    "since repeated with the full scan; the repetitions are counted beside them under "
    "repetition"
)
REPETITION_NOTE: Final = (
    "each search listed was repeated with the full scan on the same direction set, shock "
    "definition and evaluator, and its earlier probe-and-bisect result is kept and marked "
    "superseded; the full scan finding a smaller least-severe failure than probe and "
    "bisect measures failure that is not monotone in the size of the shock along some "
    "directions; economically significant failures are compared by each search's "
    "least-severe economically significant failure over every repeated search, and "
    "failures of numerical scale (unmet amount below 1e-6) by the least-severe failure "
    "over the searches whose current least-severe failure is of numerical scale; a "
    "difference is earlier minus current severity, formed where both searches found a "
    "failure, and summarised over the searches where the full scan found a smaller one"
)


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def compared_severities(earlier: object, current: object) -> dict[str, object]:
    """Earlier and current least severities of a repeated search, how they compare, and
    their difference (earlier minus current) where both found a failure."""
    first, second = _number(earlier), _number(current)
    if first is None and second is None:
        comparison = "no failure found by either"
    elif first is None:
        comparison = "found only by the full scan"
    elif second is None:
        comparison = "found only by probe and bisect"
    elif second < first:
        comparison = "smaller"
    elif second > first:
        comparison = "larger"
    else:
        comparison = "equal"
    return {
        "earlier": first,
        "current": second,
        "comparison": comparison,
        "difference": None if first is None or second is None else first - second,
    }


def repetition_of(
    earlier: Mapping[str, object], current: Mapping[str, object]
) -> dict[str, object]:
    """The statement of a search repeated with the full scan: that it was repeated, why,
    the record it supersedes, and its earlier and current results with both severities
    (least-severe failure and least-severe economically significant failure)."""
    block = _mapping_or_empty(current.get(SUPERSEDES))
    before = earlier_summary(earlier)
    after = earlier_summary(current)
    return {
        "repeated": True,
        "reason": block.get("reason"),
        "basis": block.get("basis"),
        "lattice_point_class": block.get("lattice_point_class"),
        "listed_as_contradicted": block.get("listed_as_contradicted"),
        "supersedes": block.get("record"),
        "earlier": before,
        "current": after,
        "least_severe": compared_severities(before["severity"], after["severity"]),
        "least_severe_economic": compared_severities(
            before["least_severe_economic"], after["least_severe_economic"]
        ),
    }


def _median(values: Sequence[float]) -> float | None:
    found = sorted(values)
    if not found:
        return None
    half = len(found) // 2
    return found[half] if len(found) % 2 else (found[half - 1] + found[half]) / 2.0


def _comparison_counts(items: Sequence[Mapping[str, object]]) -> dict[str, object]:
    comparisons = [str(i.get("comparison")) for i in items]
    smaller = [
        float(str(i["difference"]))
        for i in items
        if i.get("comparison") == "smaller" and i.get("difference") is not None
    ]
    return {
        "searches": len(items),
        "smaller_found_by_full_scan": comparisons.count("smaller")
        + comparisons.count("found only by the full scan"),
        "smaller": comparisons.count("smaller"),
        "found_only_by_full_scan": comparisons.count("found only by the full scan"),
        "equal": comparisons.count("equal"),
        "larger": comparisons.count("larger"),
        "found_only_by_probe_and_bisect": comparisons.count("found only by probe and bisect"),
        "no_failure_found_by_either": comparisons.count("no failure found by either"),
        "difference_where_smaller": {
            "count": len(smaller),
            "largest": max(smaller) if smaller else None,
            "median": _median(smaller),
        },
    }


def _class_text(value: object) -> str:
    if not isinstance(value, Mapping) or not value:
        return ""
    return ",".join(f"{k}={value[k]!r}" for k in value)


def repetition_summary(
    pairs: Sequence[tuple[Mapping[str, object], Mapping[str, object]]],
) -> dict[str, object]:
    """The searches repeated with the full scan, as a measured finding on the monotonicity
    of failure along a direction: by family, policy and lattice-point class (searches
    listed as contradicted outside any class apart), how many were repeated, in how many
    the full scan found a smaller least-severe failure than probe and bisect, and the
    largest and median difference, economically significant failures and failures of
    numerical scale kept apart; with every repeated search's two results."""
    groups: dict[tuple[str, str, int, str, str], list[dict[str, object]]] = {}
    rows: list[dict[str, object]] = []
    by_reason: dict[str, int] = {}
    for earlier, current in pairs:
        repetition = repetition_of(earlier, current)
        family = _family(current)
        block = _mapping_or_empty(current.get(SUPERSEDES))
        key = (*family, _class_text(block.get("lattice_point_class")))
        groups.setdefault(key, []).append(repetition)
        reason = str(repetition.get("reason"))
        by_reason[reason] = by_reason.get(reason, 0) + 1
        rows.append(
            {
                "target": current.get("target"),
                "configuration": family[0],
                "policy": family[1],
                "ramp_days": family[2],
                "direction_set": family[3],
                "funding": current.get("funding"),
                "standby_limit": current.get("standby_limit"),
                **{k: repetition[k] for k in ("reason", "basis", "supersedes")},
                "lattice_point_class": repetition["lattice_point_class"],
                "listed_as_contradicted": repetition["listed_as_contradicted"],
                "earlier_statement": _mapping_or_empty(repetition["earlier"]).get("statement"),
                "current_statement": _mapping_or_empty(repetition["current"]).get("statement"),
                "least_severe": repetition["least_severe"],
                "least_severe_economic": repetition["least_severe_economic"],
                "current_numerical_scale": _mapping_or_empty(repetition["current"]).get(
                    "numerical_scale"
                ),
                **_disclosure(family[1]),
            }
        )
    table = []
    for key, items in sorted(groups.items()):
        numerical = [
            _mapping_or_empty(i["least_severe"])
            for i in items
            if _mapping_or_empty(i["current"]).get("numerical_scale") is True
        ]
        first = items[0]
        table.append(
            {
                "configuration": key[0],
                "policy": key[1],
                "ramp_days": key[2],
                "direction_set": key[3],
                "lattice_point_class": first.get("lattice_point_class") if key[4] else None,
                "selection": (
                    "lattice-point class" if key[4] else "listed as contradicted by an evaluation"
                ),
                "repeated": len(items),
                "economic": _comparison_counts(
                    [_mapping_or_empty(i["least_severe_economic"]) for i in items]
                ),
                "numerical_scale": _comparison_counts(numerical),
                **_disclosure(key[1]),
            }
        )
    return {
        "searches_repeated": len(rows),
        "by_reason": dict(sorted(by_reason.items())),
        "non_monotonicity": table,
        "searches": sorted(rows, key=lambda r: str(r["target"])),
        "numerical_unmet_below": NUMERICAL_UNMET_AMOUNT,
        "note": REPETITION_NOTE,
    }


OPTIMISER_STATEMENT: Final = (
    "engine_rejections counts actions the engine rejected at execution, so zero means every "
    "executed action passed the common validator; policy_rejections and policy_clips count "
    "proposals the common validator rejected or clipped inside the rolling-horizon policy "
    "before execution; failures with an unmet amount below 1e-5 are counted apart"
)


def optimiser_counts(rows: SummaryArray) -> dict[str, object]:
    """Counts of the rolling-horizon policy over the stored paths of one cell."""
    failed = failure_mask(rows)
    unmet = rows["unmet_amount"]
    recorded = rows["policy_rejections"] >= 0
    statuses = {
        str(status_of(code)): int(np.count_nonzero(rows["status"] == code))
        for code in STATUS_CODES.values()
    }
    return {
        "path_runs": int(rows.shape[0]),
        "engine_rejections": int(rows["engine_rejections"][rows["engine_rejections"] > 0].sum()),
        "paths_with_engine_rejection": int(np.count_nonzero(rows["engine_rejections"] > 0)),
        "validator_rejections": int(rows["policy_rejections"][recorded].sum()),
        "paths_with_validator_rejection": int(np.count_nonzero(rows["policy_rejections"] > 0)),
        "validator_clips": int(rows["policy_clips"][rows["policy_clips"] > 0].sum()),
        "paths_with_validation_record": int(np.count_nonzero(recorded)),
        "failures": int(np.count_nonzero(failed)),
        "failures_unmet_below_1e-5": int(
            np.count_nonzero(failed & (unmet < UNMET_OPTIMISER_THRESHOLD))
        ),
        "failures_unmet_below_1e-6": int(np.count_nonzero(failed & (unmet < 1e-6))),
        "reconciliation_violations": int(
            rows["reconciliation_violations"][rows["reconciliation_violations"] > 0].sum()
        ),
        "statuses": statuses,
    }


def _list_of(value: object) -> list[object]:
    return list(value) if isinstance(value, list | tuple) else []


def _mapping_of(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ResultsError("a stored record is not a mapping")
    return value


def _searched(payload: Mapping[str, object]) -> bool:
    method = payload.get("method")
    return not (isinstance(method, Mapping) and method.get("searched") is False)


def _fell_back(payload: Mapping[str, object]) -> bool:
    method = payload.get("method")
    return isinstance(method, Mapping) and bool(method.get("fell_back"))


__all__ = [
    "AUDITED_AT_NOTE",
    "CONCENTRATION_NOTE",
    "EXPOSURE_REASON",
    "FORECAST_NOTE",
    "NOT_FINISHED",
    "QUANTITY_GROUPS",
    "REPETITION_NOTE",
    "RESULTS_KIND",
    "SAMPLED_REASON",
    "BuildSummary",
    "ResultsBuilder",
    "ResultsError",
    "audit_concentration",
    "compared_severities",
    "optimiser_counts",
    "repetition_of",
    "repetition_summary",
    "term_changes",
    "weighted_design",
]
