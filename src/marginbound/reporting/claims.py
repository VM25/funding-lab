"""The claim register and the study-level records built from stored results.

The **claim register** lists every quantity the study declares, with its reported value and
interval for each cell, contrast, search or study record, or the documented reason it was
not computed. It is generated from stored results only: cell aggregates, cell status
states, contrast records (full-cell and targeted), reverse-stress records and study
records. A declared subject with neither a stored result nor a documented reason is
refused, so nothing is omitted silently, interpolated or filled. Computed results and
subjects not computed are always told apart, and subjects outside the study design (the
resilience cells and reverse-stress searches it does not compute) are entered as not
computed by design. A cell whose share of computational paths exceeds 0.1% is listed as
not verified; an unconverged reverse-stress search carries no least-severe statement, and
a reverse-stress record is passed through unchanged with its wording and resolution. The
entry of a paired contrast states which paths it is on: every path of both cells, the
first paths of each cell where one holds more, a subsample, or a targeted sample.

Also here, each from stored per-path summaries or records:

* the **convergence check** of the headline quantities of each headline cell (failure
  incidence under each policy, the restricted mean survival time, the 5% quantile of the
  daily minimum headroom, and the paired difference in incidence between the waterfall
  and buffer policies): the two halves of the first seed block against each other and the
  three seed blocks against one another, each by one two-sided test at 1%,
  Holm-corrected across the list; no claim is made for a quantity with fewer than 100
  events;
* the **calibration spread** of each headline quantity across the ten calibration sets of
  the default intensities, by reweighting the same paths, with the effective sample size;
* the **group summary** of a design: its cells by status, its contrasts and the number of
  contrasts reported together;
* the **restatement of the resilience figures** from the full engine: incidence of every
  resilience cell with its counts and interval, and the flat-market outcome counts over
  the funding lattice; and the first-order sizing figures, each replaced by the engine
  result of its cell where that cell is computed and withdrawn otherwise.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import stats

from marginbound.counterparty.estimators import (
    ConvergenceInput,
    calibration_spread,
    convergence_checks,
)
from marginbound.counterparty.types import CONVERGENCE_MIN_EVENTS, MARGIN_PERIOD_DAYS
from marginbound.reporting.disclosure import (
    UNCONVERGED_SEARCH_STATEMENT,
    search_unconverged,
    stated_search,
)
from marginbound.reporting.estimate import (
    HORIZON_DAYS,
    LEVEL,
    NOT_VERIFIED,
    REPORTED,
    EstimateError,
    IncidenceEstimate,
    ScenarioOutcome,
    default_weights,
    failure_incidence,
    plain_record,
    quantiles,
    weighted_mean,
)
from marginbound.reporting.manifest import Envelope
from marginbound.reporting.paired import (
    FORECAST_DISCLOSURE,
    MULTIPLICITY_NOTE,
    SearchOutcome,
    SeverityChange,
    SizingComparison,
    binary_outcome,
    holm_adjusted,
)
from marginbound.reporting.weighted import (
    Reweighted,
    WeightedError,
    reweighted_mean,
    reweighted_quantile,
)
from marginbound.stress.cells import (
    COVARIANCE_REGIMES,
    FUNDING_REGIMES,
    INNOVATION_LAWS,
    OPTIMISED_POLICY,
    PRIMARY_LAW,
    REFERENCE_CONFIGURATION,
    STANDBY_REFERENCE,
    Cell,
    Contrast,
    DefaultMode,
    DesignGroup,
    Factor,
    FundingRegimeRef,
    LatticePoint,
    ReverseTarget,
)
from marginbound.stress.design import (
    CELL_HEADLINE_QUANTITIES,
    HEADLINE_QUANTITIES,
    HEADROOM_QUANTILE,
    PAIRED_HEADLINE_POLICIES,
    PAIRED_HEADLINE_QUANTITY,
    RESILIENCE_COMPUTED,
    RESILIENCE_GRID,
    RESILIENCE_POLICIES,
    SEARCH_FAMILIES,
    SEARCH_SCOPES,
    search_family_computed,
)
from marginbound.stress.storage import StudyStore
from marginbound.stress.summary import SummaryArray, check_summary, financial_mask

FloatArray = npt.NDArray[np.float64]

REGISTER_KIND: Final = "claim_register"
REGISTER_SCHEMA_VERSION: Final = 4
GROUP_SUMMARY_KIND: Final = "group_summary"
GROUP_SUMMARY_SCHEMA_VERSION: Final = 1
CONTRAST_KIND: Final = "contrast"
CONTRAST_SCHEMA_VERSION: Final = 1
EVERY_PATH: Final = "every path"
"""Sampling of a paired comparison on every path that both of its cells hold."""
FIRST_PATHS: Final = "first paths of each cell"
"""Sampling of a paired comparison on fewer paths than one of its cells holds."""
FIRST_PATHS_NOTE: Final = (
    "paired on the first n_paths paths of each cell: the later paths of a cell that holds "
    "more are not compared"
)
NOT_COMPUTED: Final = "not_computed"
UNCONVERGED: Final = "unconverged"
NOT_APPLICABLE: Final = "not_applicable"
"""Status of a subject to which a declared quantity does not apply."""
CLAIM_STATUSES: Final = (REPORTED, NOT_VERIFIED, NOT_COMPUTED, UNCONVERGED, NOT_APPLICABLE)
BY_DESIGN: Final = "not_computed_by_design"
"""Coverage count of subjects not computed by design (a subset of ``not_computed``)."""
SMALLEST_DOUBLE: Final = math.ulp(0.0)
"""The smallest positive double-precision value, 2**-1074."""
P_VALUE_UNDERFLOW: Final = (
    f"below {SMALLEST_DOUBLE!r} (2**-1074), the smallest positive value representable in "
    "double precision: the exact p-value underflows to zero in floating point"
)
"""Statement of a p-value that underflows, stored in place of zero."""
ADJUSTED_P_VALUE_UNDERFLOW: Final = (
    "the exact p-values it adjusts underflow to zero in double precision: below the number "
    f"of tests times {SMALLEST_DOUBLE!r} (2**-1074), the smallest positive value "
    "representable in double precision"
)
"""Statement of an adjusted p-value whose p-values underflow, stored in place of zero."""
P_VALUE_KEYS: Final = frozenset({"p_value", "halves_p", "seeds_p"})
"""Keys holding a p-value in the stored records."""
ADJUSTED_P_VALUE_KEYS: Final = frozenset({"p_value_holm", "halves_adjusted", "seeds_adjusted"})
"""Keys holding an adjusted p-value; ``adjusted`` beside a ``p_value`` is one too."""
ECL_RELATIVE_ERROR_TARGET: Final = 0.02
"""Largest relative standard error of an expected credit loss."""
SEED_BLOCKS: Final = 3
"""Independent seed blocks of a headline cell."""


class ClaimError(ValueError):
    """Raised when a claim or the register cannot be formed."""


class Quantity(StrEnum):
    """Quantities declared by the study, by descriptive name."""

    FAILURE_INCIDENCE = "failure_incidence"
    SURVIVAL = "survival"
    SHORTFALL = "shortfall"
    HEADROOM = "headroom"
    SOLVENCY_AT_FAILURE = "solvency_at_failure"
    NAV = "nav"
    LEAST_SEVERE_SHOCK = "least_severe_shock"
    CONTRACT_TERM_EFFECT = "contract_term_effect"
    POLICY_DIFFERENCE = "policy_difference"
    EXPOSURE = "exposure"
    EXPECTED_CREDIT_LOSS = "expected_credit_loss"
    DEPENDENCE = "dependence"
    DEFAULT_LIQUIDITY_EFFECT = "default_liquidity_effect"
    INTERACTION = "interaction"
    TAIL_ATTRIBUTION = "tail_attribution"
    TAIL_LAW_SENSITIVITY = "tail_law_sensitivity"
    TERMINAL_LIQUIDITY = "terminal_liquidity"
    FLAT_PATH_OUTCOME = "flat_path_outcome"
    SCENARIO_OUTCOME = "scenario_outcome"
    DECLARED_SENSITIVITY = "declared_sensitivity"
    CONVERGENCE = "convergence"
    CALIBRATION_SPREAD = "calibration_spread"
    SIZING_COMPARISON = "sizing_comparison"


DECLARED_QUANTITIES: Final = tuple(Quantity)
"""Every quantity the register must cover."""

CELL_QUANTITIES: Final = (
    Quantity.FAILURE_INCIDENCE,
    Quantity.SURVIVAL,
    Quantity.SHORTFALL,
    Quantity.HEADROOM,
    Quantity.SOLVENCY_AT_FAILURE,
    Quantity.NAV,
    Quantity.TERMINAL_LIQUIDITY,
    Quantity.TAIL_ATTRIBUTION,
)
"""Quantities reported for every stochastic cell."""

FACTOR_QUANTITY: Final[Mapping[Factor, Quantity]] = {
    Factor.POLICY: Quantity.POLICY_DIFFERENCE,
    Factor.STANDBY_LIMIT: Quantity.CONTRACT_TERM_EFFECT,
    Factor.CONTRACT_TERM: Quantity.CONTRACT_TERM_EFFECT,
    Factor.DEFAULT: Quantity.DEFAULT_LIQUIDITY_EFFECT,
    Factor.LAW: Quantity.TAIL_LAW_SENSITIVITY,
    Factor.SENSITIVITY: Quantity.DECLARED_SENSITIVITY,
    Factor.CALIBRATION_SET: Quantity.CALIBRATION_SPREAD,
}
"""Quantity of the contrasts of each factor."""

_SECTION: Final[Mapping[Quantity, str]] = {
    Quantity.FAILURE_INCIDENCE: "failure_incidence",
    Quantity.SURVIVAL: "survival",
    Quantity.SHORTFALL: "shortfall",
    Quantity.HEADROOM: "headroom",
    Quantity.SOLVENCY_AT_FAILURE: "solvency_at_failure",
    Quantity.NAV: "nav",
    Quantity.TERMINAL_LIQUIDITY: "terminal_liquidity",
    Quantity.TAIL_ATTRIBUTION: "tail_attribution",
}


# Claims --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Claim:
    """One entry of the register.

    Attributes:
        quantity: Declared quantity.
        subject: Cell, contrast or search key, or the name of a study record.
        artefact: Where the full result is stored.
        status: ``reported``, ``NOT VERIFIED``, ``not_computed``, ``unconverged`` or
            ``not_applicable``.
        value: Reported value with its interval, counts and conditioning; None when not
            computed.
        reason: Documented reason a value is not computed or not reported as a finding.
        by_design: True for a subject the study design does not compute.
        computed_again: Disclosure of each cell the entry rests on that was computed again
            after the study ran (``recomputation_disclosure``, with the cell's key and, for
            a comparison, its arm); empty, and left out of the stored entry, otherwise.
    """

    quantity: str
    subject: str
    artefact: str
    status: str
    value: Mapping[str, object] | None
    reason: str | None = None
    by_design: bool = False
    computed_again: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        if self.quantity not in {str(q) for q in Quantity}:
            raise ClaimError(f"{self.quantity!r} is not a declared quantity")
        if self.status not in CLAIM_STATUSES:
            raise ClaimError(f"unknown claim status {self.status!r}")
        if self.status in (NOT_COMPUTED, NOT_APPLICABLE):
            if self.value is not None or not (self.reason and self.reason.strip()):
                raise ClaimError(f"{self.subject}: a value not computed carries its reason")
        elif self.value is None:
            raise ClaimError(f"{self.subject}: a claim carries its stored value")
        if self.status in (NOT_VERIFIED, UNCONVERGED) and not self.reason:
            raise ClaimError(f"{self.subject}: a {self.status} claim states why")
        if self.by_design and self.status != NOT_COMPUTED:
            raise ClaimError(f"{self.subject}: only a value not computed is so by design")


def claim_record(claim: Claim) -> dict[str, object]:
    """Plain data of a register entry; the disclosure of cells computed again only when the
    entry rests on one."""
    record = plain_record(claim)
    if not claim.computed_again:
        record.pop("computed_again", None)
    return record


def short_name(key: str) -> str:
    """First sixteen hexadecimal digits of the SHA-256 digest of a key."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _get(mapping: Mapping[str, object], *path: str) -> object:
    item: object = mapping
    for name in path:
        if not isinstance(item, Mapping) or name not in item:
            return None
        item = item[name]
    return item


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _items(value: object) -> list[object]:
    return list(value) if isinstance(value, list | tuple) else []


def _is_zero(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value == 0


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def stated_p_values(value: object) -> object:
    """A record with every p-value that underflows to zero stated as below the smallest
    representable value (``P_VALUE_UNDERFLOW``, ``ADJUSTED_P_VALUE_UNDERFLOW``) instead of
    zero; every other value unchanged."""
    if isinstance(value, Mapping):
        out: dict[str, object] = {}
        for key, item in value.items():
            adjusted = key in ADJUSTED_P_VALUE_KEYS or (key == "adjusted" and "p_value" in value)
            if adjusted and _is_zero(item):
                out[key] = ADJUSTED_P_VALUE_UNDERFLOW
            elif key in P_VALUE_KEYS and _is_zero(item):
                out[key] = P_VALUE_UNDERFLOW
            else:
                out[key] = stated_p_values(item)
        return out
    if isinstance(value, list | tuple):
        return [stated_p_values(item) for item in value]
    return value


def stated_record(payload: Mapping[str, object]) -> dict[str, object]:
    """A record payload with its underflowing p-values stated (``stated_p_values``)."""
    stated = stated_p_values(payload)
    assert isinstance(stated, dict)
    return stated


def p_value_number(value: object) -> float | None:
    """The number of a stored p-value: zero for one stated as underflowing; None for
    anything else that is not a finite number."""
    if value in (P_VALUE_UNDERFLOW, ADJUSTED_P_VALUE_UNDERFLOW):
        return 0.0
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _proportion_value(value: object) -> dict[str, object] | None:
    item = _mapping(value)
    if not item:
        return None
    return {
        k: item.get(k)
        for k in (
            "events",
            "trials",
            "estimate",
            "lower",
            "upper",
            "one_sided",
            "wording",
            "precision",
        )
    }


def _mean_value(value: object) -> dict[str, object] | None:
    item = _mapping(value)
    if not item:
        return None
    return {k: item.get(k) for k in ("n_paths", "mean", "mean_lower", "mean_upper", "precision")}


def _quantile_value(value: object, level: float) -> dict[str, object] | None:
    for item in _items(_get(_mapping(value), "quantiles")):
        entry = _mapping(item)
        if entry.get("level") == level:
            return {
                k: entry.get(k)
                for k in ("level", "value", "lower", "upper", "coverage", "precision")
            }
    return None


def _cell_value(quantity: Quantity, aggregate: Mapping[str, object]) -> dict[str, object]:
    """Headline value of one cell quantity, with the cell's conditioning and counts; the
    full estimate stays in the aggregate."""
    section = _mapping(aggregate.get(_SECTION[quantity]))
    value: dict[str, object] = {
        "context": aggregate.get("context"),
        "counts": aggregate.get("counts"),
    }
    if quantity is Quantity.FAILURE_INCIDENCE:
        value.update(
            contractual=_proportion_value(section.get("contractual")),
            numerical=_proportion_value(section.get("numerical")),
            economic=_proportion_value(section.get("economic")),
            bound_as_failures=section.get("bound_as_failures"),
            bound_as_survivors=section.get("bound_as_survivors"),
            resolution_bound=section.get("resolution_bound"),
            resolution_note=section.get("resolution_note"),
        )
    elif quantity is Quantity.SURVIVAL:
        survival = section.get("survival")
        lower, upper = section.get("lower"), section.get("upper")
        value.update(
            rmst=section.get("rmst"),
            rmst_lower=section.get("rmst_lower"),
            rmst_upper=section.get("rmst_upper"),
            rmst_precision=section.get("rmst_precision"),
            survival_at_horizon=survival[-1] if isinstance(survival, list) and survival else None,
            survival_at_horizon_lower=lower[-1] if isinstance(lower, list) and lower else None,
            survival_at_horizon_upper=upper[-1] if isinstance(upper, list) and upper else None,
        )
    elif quantity is Quantity.SHORTFALL:
        causes = section.get("causes")
        value.update(
            failures=section.get("failures"),
            numerical=section.get("numerical"),
            economic=section.get("economic"),
            share_mean=_mean_value(section.get("share_all")),
            share_median=_quantile_value(section.get("share_all"), 0.5),
            share_economic_mean=_mean_value(section.get("share_economic")),
            leading_cause=causes[0] if isinstance(causes, list) and causes else None,
        )
    elif quantity is Quantity.HEADROOM:
        dist = section.get("distribution")
        value.update(
            mean=_mean_value(dist),
            quantile_1pct=_quantile_value(dist, 0.01),
            median=_quantile_value(dist, 0.5),
            negative=_proportion_value(section.get("negative")),
            negative_numerical=_proportion_value(section.get("negative_numerical")),
            numerical_threshold=section.get("threshold"),
        )
    elif quantity is Quantity.SOLVENCY_AT_FAILURE:
        value.update(
            positive_nav_share=_proportion_value(section.get("positive_all")),
            ratio_median=_quantile_value(section.get("ratio_all"), 0.5),
            positive_nav_share_economic=_proportion_value(section.get("positive_economic")),
        )
    elif quantity is Quantity.NAV:
        value.update(
            insolvency=_proportion_value(section.get("insolvency")),
            drawdown_share_median=_quantile_value(section.get("drawdown_share"), 0.5),
            drawdown_share_99pct=_quantile_value(section.get("drawdown_share"), 0.99),
            horizon_nav_survivors=_mean_value(section.get("horizon_nav_survivors")),
        )
    elif quantity is Quantity.TERMINAL_LIQUIDITY:
        value.update(
            survivors=section.get("survivors"),
            gross=_mean_value(section.get("gross")),
            net=_mean_value(section.get("net")),
            with_new_financing=_proportion_value(section.get("with_new_financing")),
            note=section.get("note"),
        )
    elif quantity is Quantity.TAIL_ATTRIBUTION:
        value.update(
            failing=_proportion_value(section.get("failing")),
            economic_failing=_proportion_value(section.get("economic_failing")),
            all_paths=_proportion_value(section.get("all_paths")),
        )
    return value


# Sources -------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CellSource:
    """A declared cell with its stored aggregate, or the documented reason it has none.

    Attributes:
        cell: The cell.
        aggregate: Stored aggregate; None when not computed.
        reason: Reason it was not computed (from its stored status).
    """

    cell: Cell
    aggregate: Mapping[str, object] | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ContrastSource:
    """A declared contrast with its stored record, or the reason it has none.

    Attributes:
        contrast: The contrast.
        record: Stored comparison record; None when not computed.
        reason: Reason it was not computed.
        family_size: Contrasts reported together with it.
        quantity: Declared quantity it is entered under; that of its factor when None.
        adjusted_p_value: Holm-adjusted exact-test p-value of its contractual failure
            difference across its family; None when not adjusted.
    """

    contrast: Contrast
    record: Mapping[str, object] | None
    reason: str | None = None
    family_size: int = 1
    quantity: Quantity | None = None
    adjusted_p_value: float | None = None


@dataclass(frozen=True, slots=True)
class SearchSource:
    """A declared reverse-stress search with its reported outcome, or the reason it has
    none.

    Attributes:
        target: The search target.
        outcome: The reported outcome; None when nothing is stored or when ``record`` is
            given.
        record_name: Name of the stored search record.
        reason: Reason nothing is stored.
        record: The stored search record, passed through unchanged with its wording and
            resolution; None when not given. For a search repeated with the full scan, the
            current record.
        repetition: For a search repeated with the full scan: that it was repeated, why,
            the earlier and the current severities; None otherwise.
    """

    target: ReverseTarget
    outcome: SearchOutcome | None
    record_name: str
    reason: str | None = None
    record: Mapping[str, object] | None = None
    repetition: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class RecordClaim:
    """A value of a study-level record.

    Attributes:
        subject: What the value is of.
        artefact: Where the record is stored.
        value: The value with its interval and counts.
        status: Claim status.
        reason: Reason for a status other than ``reported``.
        by_design: True for a value the study design does not compute.
    """

    subject: str
    artefact: str
    value: Mapping[str, object] | None
    status: str = REPORTED
    reason: str | None = None
    by_design: bool = False


def _cell_claims(source: CellSource) -> list[Claim]:
    cell = source.cell
    artefact = f"cells/{cell.short_hash}"
    if cell.stochastic:
        quantities: tuple[Quantity, ...] = CELL_QUANTITIES
    elif cell.shock is not None and cell.shock.is_flat:
        quantities = (Quantity.FLAT_PATH_OUTCOME,)
    else:
        quantities = (Quantity.SCENARIO_OUTCOME,)
    if source.aggregate is None:
        if not (source.reason and source.reason.strip()):
            raise ClaimError(f"no stored result or documented reason for {cell.key}")
        return [
            Claim(str(q), cell.key, artefact, NOT_COMPUTED, None, source.reason) for q in quantities
        ]
    aggregate = source.aggregate
    if aggregate.get("context") is None or _get(aggregate, "context", "key") != cell.key:
        raise ClaimError(f"the stored aggregate of {cell.short_hash} is of another cell")
    status = aggregate.get("status")
    if status not in (REPORTED, NOT_VERIFIED):
        raise ClaimError(f"{cell.short_hash}: unknown aggregate status {status!r}")
    reason = (
        None
        if status == REPORTED
        else "paths with a computational status exceed 0.1% or no path is financial"
    )
    again = _cell_disclosure(cell, aggregate)
    if cell.stochastic and aggregate.get("sampled") is not None:
        return _sampled_claims(source, aggregate, str(status), reason, again)
    claims = []
    for quantity in quantities:
        if quantity in _SECTION:
            if _SECTION[quantity] not in aggregate:
                raise ClaimError(f"{cell.short_hash}: the aggregate lacks {quantity}")
            if quantity is Quantity.TAIL_ATTRIBUTION and aggregate.get("tail_attribution") is None:
                raise ClaimError(f"{cell.short_hash}: a stochastic cell has its tail attribution")
            value: dict[str, object] = _cell_value(quantity, aggregate)
        else:
            value = {
                "context": aggregate.get("context"),
                "counts": aggregate.get("counts"),
                "outcome": aggregate.get("scenario"),
                "label": aggregate.get("flat_path_label"),
            }
        claims.append(
            Claim(
                str(quantity),
                cell.key,
                f"{artefact}#{quantity}",
                str(status),
                value,
                reason,
                computed_again=again,
            )
        )
    return claims


def _cell_disclosure(
    cell: Cell, aggregate: Mapping[str, object]
) -> tuple[Mapping[str, object], ...]:
    """The disclosure of a cell computed again, as its aggregate carries it; empty
    otherwise."""
    found = aggregate.get("computed_again")
    if not isinstance(found, Mapping):
        return ()
    return ({"cell": cell.key, **found},)


def _contrast_disclosure(record: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    """The disclosures of the cells of a comparison computed again, as its record carries
    them; empty otherwise."""
    found = record.get("computed_again")
    if not isinstance(found, list | tuple):
        return ()
    return tuple(item for item in found if isinstance(item, Mapping))


def _sampled_claims(
    source: CellSource,
    aggregate: Mapping[str, object],
    status: str,
    reason: str | None,
    again: tuple[Mapping[str, object], ...] = (),
) -> list[Claim]:
    """Claims of an arm run on a paired sample: its design-weighted incidence; every other
    cell quantity is reported as a change from the reference in its comparison records."""
    cell = source.cell
    artefact = f"cells/{cell.short_hash}"
    statement = str(aggregate.get("statement") or "")
    claims = [
        Claim(
            str(Quantity.FAILURE_INCIDENCE),
            cell.key,
            f"{artefact}#{Quantity.FAILURE_INCIDENCE}",
            status,
            {
                "context": aggregate.get("context"),
                "counts": aggregate.get("counts"),
                "sampled": aggregate.get("sampled"),
                "weighted_incidence": aggregate.get("weighted_incidence"),
            },
            reason,
            computed_again=again,
        )
    ]
    claims += [
        Claim(str(q), cell.key, artefact, NOT_COMPUTED, None, statement, computed_again=again)
        for q in CELL_QUANTITIES
        if q is not Quantity.FAILURE_INCIDENCE
    ]
    return claims


def _binary_value(record: Mapping[str, object]) -> list[dict[str, object]]:
    out = []
    for item in _items(record.get("binary")):
        entry = _mapping(item)
        out.append(
            {
                k: entry.get(k)
                for k in (
                    "outcome",
                    "n_pairs",
                    "excluded",
                    "both",
                    "other_only",
                    "base_only",
                    "neither",
                    "base_rate",
                    "other_rate",
                    "difference",
                    "lower",
                    "upper",
                    "interval_method",
                    "p_value",
                    "half_width",
                    "precision_target",
                    "target_met",
                    "precision",
                    "bound_low",
                    "bound_high",
                    "weighted",
                    "market_selection",
                    "wording",
                    "resolution_bound",
                    "resolution_note",
                )
            }
        )
    return out


def _continuous_value(record: Mapping[str, object]) -> list[dict[str, object]]:
    out = []
    for item in _items(record.get("continuous")):
        entry = _mapping(item)
        out.append(
            {
                k: entry.get(k)
                for k in (
                    "outcome",
                    "statistic",
                    "n_pairs",
                    "base_value",
                    "other_value",
                    "difference",
                    "lower",
                    "upper",
                    "weighted",
                    "precision",
                    "reason",
                )
            }
        )
    return out


_TARGETED_BINARY_FIELDS: Final = (
    "outcome",
    "reference",
    "sampled_pairs",
    "excluded",
    "both",
    "other_only",
    "base_only",
    "change",
    "other_rate",
    "standard_error",
    "design_variance",
    "simulation_variance",
    "lower",
    "upper",
    "interval_method",
    "design_lower",
    "design_upper",
    "variance_note",
    "p_value",
    "test_method",
    "precision",
    "remainder_bound",
    "target_met_with_remainder",
    "remainder_changes",
    "subsampled_changes",
    "escalation_rule",
    "escalation",
    "strata",
    "statement",
    "wording",
)


def _targeted_value(record: Mapping[str, object]) -> dict[str, object]:
    binary = [
        {k: _mapping(item).get(k) for k in _TARGETED_BINARY_FIELDS}
        for item in _items(record.get("binary"))
    ]
    return {
        "design": record.get("design"),
        "binary": binary,
        "continuous": _continuous_value(record),
        "computational": record.get("computational"),
        "reference_computational": record.get("reference_computational"),
    }


def _paired_sampling(
    record: Mapping[str, object], base_paths: int | None, other_paths: int | None
) -> dict[str, object]:
    """Which paths a paired comparison is on, as its register entry states it.

    * A record carrying the sample its pairs were drawn by is on a subsample: the entry
      names the stratum when the design of the sample holds one stratum, and carries the
      sample and the note of the record.
    * ``EVERY_PATH`` only when the paths compared are every path that both cells hold.
    * ``FIRST_PATHS`` otherwise, with the paths each cell holds and ``FIRST_PATHS_NOTE``.
    * None when the record does not state the paths compared or held.

    ``base_paths`` and ``other_paths`` are the paths the cells hold by their aggregates;
    where one is None the count of the record stands for it.
    """
    sample = record.get("sample")
    if isinstance(sample, Mapping):
        strata = _items(_get(sample, "design", "strata"))
        name = _mapping(strata[0]).get("name") if len(strata) == 1 else None
        label = f"subsample of the {name} stratum" if name else "subsample"
        return {"sampling": label, "sample": dict(sample), "note": record.get("note")}
    compared = _count(record.get("n_paths"))
    base = _count(record.get("base_paths")) if base_paths is None else base_paths
    other = _count(record.get("other_paths")) if other_paths is None else other_paths
    if compared is None or base is None or other is None:
        return {"sampling": None}
    if compared == base == other:
        return {"sampling": EVERY_PATH}
    return {
        "sampling": FIRST_PATHS,
        "base_paths": base,
        "other_paths": other,
        "note": FIRST_PATHS_NOTE,
    }


def _contrast_claim(
    source: ContrastSource, reasons: Mapping[str, str], paths: Mapping[str, int]
) -> Claim:
    contrast = source.contrast
    quantity = FACTOR_QUANTITY[contrast.factor] if source.quantity is None else source.quantity
    artefact = f"{CONTRAST_KIND}/{short_name(contrast.key)}"
    if source.record is None:
        reason = source.reason
        if not reason:
            missing = [c for c in (contrast.base, contrast.other) if c.key in reasons]
            if missing:
                reason = f"a cell of the contrast was not computed: {reasons[missing[0].key]}"
        if not reason:
            raise ClaimError(f"no stored result or documented reason for {contrast.key}")
        return Claim(str(quantity), contrast.key, artefact, NOT_COMPUTED, None, reason)
    record = source.record
    targeted = record.get("kind") == "targeted"
    if targeted:
        if record.get("base") != contrast.base.key or record.get("other") != contrast.other.key:
            raise ClaimError(f"the stored record {artefact} is of another contrast")
    elif record.get("key") != contrast.key:
        raise ClaimError(f"the stored record {artefact} is of another contrast")
    statuses = [reasons.get(contrast.base.key), reasons.get(contrast.other.key)]
    if targeted and record.get("status") != REPORTED:
        statuses.append("computational statuses of the targeted sample exceed the limit")
    value: dict[str, object] = {
        "factor": str(contrast.factor),
        "base": contrast.base.key,
        "other": contrast.other.key,
        "disclosure": record.get("disclosure"),
        "contrasts_reported_together": source.family_size,
        "multiplicity": MULTIPLICITY_NOTE.format(m=source.family_size),
        "p_value_holm": source.adjusted_p_value,
        "status": record.get("status"),
        "computational": record.get("computational"),
    }
    if targeted:
        value["sampling"] = "targeted"
        value.update(_targeted_value(record))
    else:
        value.update(
            _paired_sampling(record, paths.get(contrast.base.key), paths.get(contrast.other.key)),
            n_paths=record.get("n_paths"),
            binary=_binary_value(record),
            continuous=_continuous_value(record),
        )
    not_verified = any(s is not None for s in statuses)
    return Claim(
        str(quantity),
        contrast.key,
        artefact,
        NOT_VERIFIED if not_verified else REPORTED,
        value,
        "a cell of the contrast is not verified" if not_verified else None,
        computed_again=_contrast_disclosure(record),
    )


def _record_search_claim(source: SearchSource, stored: Mapping[str, object]) -> Claim:
    """A claim carrying a stored search record unchanged, with the statement of its
    repetition when it was repeated with the full scan."""
    target = source.target
    artefact = f"reverse/{source.record_name}"
    if stored.get("target") != target.key:
        raise ClaimError(f"the stored record {artefact} is of another search")
    stated = stated_search(stored)
    record: Mapping[str, object] = (
        stated if source.repetition is None else {**stated, "repetition": source.repetition}
    )
    quantity = str(Quantity.LEAST_SEVERE_SHOCK)
    if record.get("status") != "computed":
        reason = record.get("reason") or record.get("statement") or source.reason
        if not (isinstance(reason, str) and reason.strip()):
            raise ClaimError(f"no documented reason for {target.key}")
        return Claim(quantity, target.key, artefact, NOT_COMPUTED, None, reason)
    if search_unconverged(record):
        return Claim(
            quantity,
            target.key,
            artefact,
            UNCONVERGED,
            dict(record),
            "the final verification found a closer failure; no least-severe statement",
        )
    return Claim(quantity, target.key, artefact, REPORTED, dict(record))


def _search_claim(source: SearchSource) -> Claim:
    target = source.target
    artefact = f"reverse/{source.record_name}"
    if source.record is not None:
        return _record_search_claim(source, source.record)
    outcome = source.outcome
    if outcome is None:
        if not (source.reason and source.reason.strip()):
            raise ClaimError(f"no stored result or documented reason for {target.key}")
        return Claim(
            str(Quantity.LEAST_SEVERE_SHOCK),
            target.key,
            artefact,
            NOT_COMPUTED,
            None,
            source.reason,
        )
    if not outcome.computed:
        return Claim(
            str(Quantity.LEAST_SEVERE_SHOCK),
            target.key,
            artefact,
            NOT_COMPUTED,
            None,
            source.reason or "not computed within the declared budget",
        )
    value = plain_record(outcome)
    if not outcome.failure_found:
        value["statement"] = "no failure found within the searched ball"
    if not outcome.converged:
        value["statement"] = UNCONVERGED_SEARCH_STATEMENT
        return Claim(
            str(Quantity.LEAST_SEVERE_SHOCK),
            target.key,
            artefact,
            UNCONVERGED,
            value,
            "the final verification found a closer failure; no least-severe statement",
        )
    return Claim(str(Quantity.LEAST_SEVERE_SHOCK), target.key, artefact, REPORTED, value)


def _change_claim(change: SeverityChange, artefact: str) -> Claim:
    subject = f"{change.base}->{change.other}"
    if change.statement == "not computed":
        return Claim(
            str(Quantity.CONTRACT_TERM_EFFECT),
            subject,
            artefact,
            NOT_COMPUTED,
            None,
            "a search of the pair was not computed",
        )
    status = REPORTED if change.difference is not None else UNCONVERGED
    reason = None if status == REPORTED else change.statement
    if status == UNCONVERGED and "converge" not in change.statement:
        status, reason = REPORTED, None
    value = plain_record(change)
    value["direction_set"] = TERM_DIRECTION_SET_NOTE
    return Claim(str(Quantity.CONTRACT_TERM_EFFECT), subject, artefact, status, value, reason)


# Study design: what is computed and what is not -----------------------------------------------


STANDBY_UNSEARCHED_OPTIMISED: Final = 0.0
"""Standby limit of the named points at which the rolling-horizon policy is not searched."""
RESILIENCE_NOT_COMPUTED_REASON: Final = (
    "not computed by design: outside the 22 resilience cells of the study design; "
    "nothing is interpolated or filled"
)
SEARCH_NOT_COMPUTED_REASON: Final = (
    "not computed by design: the study design does not search this configuration, policy, "
    "ramp length and scope; nothing is interpolated or filled"
)
OPTIMISED_STANDBY_NOT_COMPUTED_REASON: Final = (
    "not computed by design: the study design searches the rolling-horizon policy at the "
    "named points with the reference standby limit of 5 only, so its named points with "
    "the standby limit 0 are not searched; nothing is interpolated or filled"
)
TERM_DIRECTION_SET_NOTE: Final = (
    "the searches of the contract-term variants use the direction set of the reference "
    "configuration's named points (1,024 scrambled Sobol directions plus axes and "
    "diagonals), so that each variant is searched with the same directions as its "
    "reference search"
)


def _resilience_point(cell: Cell) -> tuple[str, str, str] | None:
    """Grid point of a resilience cell; None for a cell of another design."""
    if not (
        cell.stochastic
        and isinstance(cell.funding, FundingRegimeRef)
        and cell.law == PRIMARY_LAW
        and cell.default.mode is DefaultMode.NONE
        and cell.terms.is_reference
        and cell.sensitivity.is_reference
        and cell.standby_limit == STANDBY_REFERENCE
        and cell.policy in RESILIENCE_POLICIES
        and cell.covariance is not None
    ):
        return None
    return cell.configuration, cell.funding.name, cell.covariance


def check_design(
    cells: Sequence[Cell],
    targets: Sequence[ReverseTarget] = (),
    named: Collection[LatticePoint] = (),
) -> None:
    """Check that the declared cells and searches lie within the study design: every
    resilience cell among the 22, every search at reference terms in a family the design
    searches (``named`` gives the named lattice points), and every search at other terms
    on the reference with the waterfall policy, the 5-day ramp and the reference standby.

    Raises:
        ClaimError: If a cell or search lies outside the design.
    """
    for cell in cells:
        point = _resilience_point(cell)
        if point is not None and point not in RESILIENCE_COMPUTED:
            raise ClaimError(f"{cell.key} lies outside the computed resilience cells")
    named_keys = {p.key for p in named}
    for target in targets:
        if not target.sensitivity.is_reference:
            continue
        if not target.terms.is_reference:
            if not (
                target.configuration == REFERENCE_CONFIGURATION
                and target.policy == "waterfall"
                and target.ramp_days == 5
                and target.standby_limit == STANDBY_REFERENCE
            ):
                raise ClaimError(f"{target.key} is a term search outside the design")
            continue
        scope = "named" if target.funding.key in named_keys else "lattice"
        if not search_family_computed(target.configuration, target.policy, target.ramp_days, scope):
            raise ClaimError(f"{target.key} lies outside the searched families")


def design_claims() -> list[Claim]:
    """Register entries of every subject the study design does not compute: each cell
    quantity of the 32 resilience cells outside the 22, every reverse-stress family not
    searched, and the named points with the standby limit 0 of each family searched with
    the rolling-horizon policy. Each is marked not computed by design with its reason."""
    out: list[Claim] = []
    policies = ",".join(RESILIENCE_POLICIES)
    for cfg, regime, cov in RESILIENCE_GRID:
        if (cfg, regime, cov) in RESILIENCE_COMPUTED:
            continue
        subject = (
            f"resilience|cfg={cfg}|fund=regime:{regime}|cov={cov}|law={PRIMARY_LAW}"
            f"|standby={STANDBY_REFERENCE!r}|policies={policies}"
        )
        out += [
            Claim(
                str(q),
                subject,
                "design/resilience",
                NOT_COMPUTED,
                None,
                RESILIENCE_NOT_COMPUTED_REASON,
                by_design=True,
            )
            for q in CELL_QUANTITIES
        ]
    for cfg, policy, ramp, scope in SEARCH_FAMILIES:
        if search_family_computed(cfg, policy, ramp, scope):
            if policy == OPTIMISED_POLICY and scope == "named":
                out.append(
                    Claim(
                        str(Quantity.LEAST_SEVERE_SHOCK),
                        f"reverse-family|cfg={cfg}|policy={policy}|ramp={ramp}|scope={scope}"
                        f"|standby={STANDBY_UNSEARCHED_OPTIMISED!r}",
                        "design/reverse",
                        NOT_COMPUTED,
                        None,
                        OPTIMISED_STANDBY_NOT_COMPUTED_REASON,
                        by_design=True,
                    )
                )
            continue
        out.append(
            Claim(
                str(Quantity.LEAST_SEVERE_SHOCK),
                f"reverse-family|cfg={cfg}|policy={policy}|ramp={ramp}|scope={scope}",
                "design/reverse",
                NOT_COMPUTED,
                None,
                SEARCH_NOT_COMPUTED_REASON,
                by_design=True,
            )
        )
    return out


# Sizing model against the engine -------------------------------------------------------------


SIZING_REPLACED: Final = "replaced"
SIZING_WITHDRAWN_REASON: Final = (
    "withdrawn: the cell of this first-order figure is not computed by the engine in the "
    "study design; the figure is not restated"
)


@dataclass(frozen=True, slots=True)
class SizingFigure:
    """Coordinates of an earlier first-order sizing figure of the resilience table.

    Attributes:
        configuration: Configuration.
        funding: Funding regime.
        covariance: Covariance regime.
        law: Innovation law.
        policy: Policy.
    """

    configuration: str
    funding: str
    covariance: str
    law: str
    policy: str

    def cell(self) -> Cell:
        """The engine cell of the figure, at the reference standby limit and terms."""
        return Cell(
            self.configuration,
            FundingRegimeRef(self.funding),
            STANDBY_REFERENCE,
            self.policy,
            covariance=self.covariance,
            law=self.law,
        )


def sizing_figure_grid() -> tuple[SizingFigure, ...]:
    """The first-order resilience figures of the reference configuration: every funding
    regime, covariance regime and innovation law under the never-sells and rule policies."""
    return tuple(
        SizingFigure(REFERENCE_CONFIGURATION, regime, cov, law, policy)
        for law in INNOVATION_LAWS
        for regime in FUNDING_REGIMES
        for cov in COVARIANCE_REGIMES
        for policy in RESILIENCE_POLICIES
    )


def sizing_claims(
    comparisons: Sequence[tuple[Cell, SizingComparison]],
    figures: Sequence[SizingFigure],
    artefact: str,
    engine: Mapping[str, IncidenceEstimate] | None = None,
) -> list[RecordClaim]:
    """Register entries of the sizing comparison: for every compared cell the sizing model
    beside the engine on the same paths, and for every earlier first-order figure whether
    the engine result of its cell replaces it (``engine`` gives the incidence of computed
    cells without a sizing comparison) or it is withdrawn.

    Raises:
        ClaimError: If a cell is compared twice.
    """
    by_key: dict[str, tuple[Cell, SizingComparison]] = {}
    for cell, comparison in comparisons:
        if cell.key in by_key:
            raise ClaimError(f"{cell.key} is compared twice")
        by_key[cell.key] = (cell, comparison)
    out = [
        RecordClaim(
            f"sizing|{key}",
            artefact,
            {"cell": key, "comparison": plain_record(comparison)},
        )
        for key, (_, comparison) in by_key.items()
    ]
    for figure in figures:
        key = figure.cell().key
        subject = (
            f"sizing_figure|cfg={figure.configuration}|fund=regime:{figure.funding}"
            f"|cov={figure.covariance}|law={figure.law}|policy={figure.policy}"
        )
        computed = (engine or {}).get(key)
        if key not in by_key and computed is not None:
            out.append(
                RecordClaim(
                    subject,
                    artefact,
                    {
                        "status": SIZING_REPLACED,
                        "cell": key,
                        "engine": computed.as_record(),
                        "sizing_on_engine_paths": None,
                    },
                )
            )
        elif key in by_key:
            comparison = by_key[key][1]
            out.append(
                RecordClaim(
                    subject,
                    artefact,
                    {
                        "status": SIZING_REPLACED,
                        "cell": key,
                        "engine": plain_record(comparison.engine),
                        "engine_numerical": comparison.engine_numerical,
                        "engine_economic": comparison.engine_economic,
                        "sizing_on_engine_paths": plain_record(comparison.sizing),
                    },
                )
            )
        else:
            out.append(
                RecordClaim(subject, artefact, None, NOT_COMPUTED, SIZING_WITHDRAWN_REASON, True)
            )
    return out


# Register ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClaimRegister:
    """Every declared quantity with its claims, or the documented reason it has none.

    Attributes:
        claims: Claims in quantity order, then in the order of their sources.
        reasons: Documented reason of each quantity that has no claim.
    """

    claims: tuple[Claim, ...]
    reasons: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        covered = {c.quantity for c in self.claims}
        for quantity in DECLARED_QUANTITIES:
            if quantity in covered:
                continue
            reason = self.reasons.get(str(quantity))
            if not (reason and reason.strip()):
                raise ClaimError(f"no stored result or documented reason for {quantity}")
        keys = [(c.quantity, c.subject) for c in self.claims]
        if len(set(keys)) != len(keys):
            raise ClaimError("a subject appears twice for one quantity")

    def coverage(self) -> dict[str, dict[str, int]]:
        """Claims of each quantity by status, with the subjects not computed by design
        counted again under ``not_computed_by_design``."""
        out: dict[str, dict[str, int]] = {}
        for quantity in DECLARED_QUANTITIES:
            counts = dict.fromkeys((*CLAIM_STATUSES, BY_DESIGN), 0)
            for claim in self.claims:
                if claim.quantity == quantity:
                    counts[claim.status] += 1
                    counts[BY_DESIGN] += int(claim.by_design)
            out[str(quantity)] = counts
        return out

    def as_record(self) -> dict[str, object]:
        """Plain-data record."""
        return {
            "quantities": [str(q) for q in DECLARED_QUANTITIES],
            "coverage": self.coverage(),
            "reasons": dict(self.reasons),
            "claims": [claim_record(c) for c in self.claims],
        }

    def part_envelopes(self, run_id: str = "") -> dict[str, Envelope]:
        """The claims of each declared quantity with a claim as a stored record, named by
        the quantity, with underflowing p-values stated (``stated_p_values``)."""
        out: dict[str, Envelope] = {}
        for quantity in DECLARED_QUANTITIES:
            claims = [claim_record(c) for c in self.claims if c.quantity == quantity]
            if claims:
                payload = stated_record({"quantity": str(quantity), "claims": claims})
                out[str(quantity)] = Envelope(
                    REGISTER_KIND, REGISTER_SCHEMA_VERSION, run_id, payload
                )
        return out

    def envelope(self, run_id: str = "") -> Envelope:
        """The index of the register as a stored record: every declared quantity, the
        coverage, the reasons of quantities without a claim, and the stored record holding
        the claims of each quantity with its digest. The claims are stored one record per
        quantity (``part_envelopes``) so that no published file exceeds the size limit."""
        parts = [
            {
                "quantity": name,
                "record": f"{REGISTER_KIND}/{name}",
                "claims": len(_items(part.payload.get("claims"))),
                "payload_sha256": part.as_record()["payload_sha256"],
            }
            for name, part in self.part_envelopes(run_id).items()
        ]
        payload = {
            "quantities": [str(q) for q in DECLARED_QUANTITIES],
            "coverage": self.coverage(),
            "reasons": dict(self.reasons),
            "claims": len(self.claims),
            "parts": parts,
        }
        return Envelope(REGISTER_KIND, REGISTER_SCHEMA_VERSION, run_id, payload)


def build_register(
    *,
    cells: Sequence[CellSource] = (),
    contrasts: Sequence[ContrastSource] = (),
    searches: Sequence[SearchSource] = (),
    severity_changes: Sequence[SeverityChange] = (),
    records: Mapping[Quantity, Sequence[RecordClaim]] | None = None,
    reasons: Mapping[Quantity, str] | None = None,
    by_design: Sequence[Claim] = (),
) -> ClaimRegister:
    """Generate the register from stored results.

    Args:
        cells: Every declared cell with its aggregate or reason.
        contrasts: Every declared contrast with its record or reason.
        searches: Every declared reverse-stress search.
        severity_changes: Changes of the least severity between term variants of a search.
        records: Values of study-level records, by quantity.
        reasons: Documented reason of a quantity with no stored result at all.
        by_design: Subjects the study design does not compute (``design_claims``).

    Raises:
        ClaimError: If a declared subject or quantity has neither a stored result nor a
            documented reason, or a stored result belongs to another subject.
    """
    claims: list[Claim] = []
    unverified: dict[str, str] = {}
    paths: dict[str, int] = {}
    for source in cells:
        made = _cell_claims(source)
        claims.extend(made)
        if made and made[0].status != REPORTED:
            unverified[source.cell.key] = made[0].reason or made[0].status
        held = _count(_get(source.aggregate or {}, "counts", "paths"))
        if held is not None:
            paths[source.cell.key] = held
    for item in contrasts:
        claims.append(_contrast_claim(item, unverified, paths))
    for search in searches:
        claims.append(_search_claim(search))
    for change in severity_changes:
        claims.append(_change_claim(change, f"reverse/{short_name(change.other)}"))
    for quantity, entries in (records or {}).items():
        for entry in entries:
            claims.append(
                Claim(
                    str(quantity),
                    entry.subject,
                    entry.artefact,
                    entry.status,
                    entry.value,
                    entry.reason,
                    entry.by_design,
                )
            )
    for claim in by_design:
        if not claim.by_design:
            raise ClaimError(f"{claim.subject} is not marked as not computed by design")
        claims.append(claim)
    order = {str(q): i for i, q in enumerate(DECLARED_QUANTITIES)}
    claims.sort(key=lambda c: order[c.quantity])
    return ClaimRegister(tuple(claims), {str(k): v for k, v in (reasons or {}).items()})


def _status_reason(store: StudyStore, cell: Cell) -> str | None:
    state = store.read_state(cell, "status")
    if state is None or state.get("state") != NOT_COMPUTED:
        return None
    reason = state.get("reason")
    return str(reason) if reason else "not computed within the declared budget"


def cell_sources(store: StudyStore, groups: Sequence[DesignGroup]) -> tuple[CellSource, ...]:
    """Every cell of the groups, once, with its stored aggregate or stored reason."""
    seen: dict[str, CellSource] = {}
    for group in groups:
        for cell in group.cells:
            if cell.key in seen:
                continue
            aggregate = store.read_aggregate(cell)
            seen[cell.key] = CellSource(
                cell, aggregate, None if aggregate is not None else _status_reason(store, cell)
            )
    return tuple(seen.values())


def contrast_sources(
    store: StudyStore, groups: Sequence[DesignGroup]
) -> tuple[ContrastSource, ...]:
    """Every contrast of the groups, once, with its stored record and its family size (the
    contrasts of its group)."""
    seen: dict[str, ContrastSource] = {}
    for group in groups:
        size = len(group.contrasts)
        for contrast in group.contrasts:
            if contrast.key in seen:
                continue
            stored = store.read_record(
                CONTRAST_KIND, short_name(contrast.key), schema_version=CONTRAST_SCHEMA_VERSION
            )
            seen[contrast.key] = ContrastSource(
                contrast, None if stored is None else stored.payload, None, size
            )
    return tuple(seen.values())


def contrast_envelope(record: Mapping[str, object], run_id: str = "") -> Envelope:
    """A comparison record as stored: kind ``contrast``, named ``short_name(key)``, its
    underflowing p-values stated (``stated_p_values``)."""
    return Envelope(CONTRAST_KIND, CONTRAST_SCHEMA_VERSION, run_id, stated_record(record))


# Study-level records -------------------------------------------------------------------------


def dependence_claims(record: Mapping[str, object], artefact: str) -> list[RecordClaim]:
    """Claims of the stored dependence study: every dependence measure with its standard
    error, interval and event counts."""
    out: list[RecordClaim] = []
    for book in _items(record.get("books")):
        book_map = _mapping(book)
        for law in _items(book_map.get("laws")):
            law_map = _mapping(law)
            for case in _items(law_map.get("cases")):
                case_map = _mapping(case)
                for entry in _items(case_map.get("dependence")):
                    item = _mapping(entry)
                    subject = (
                        f"dependence|book={book_map.get('book')}|law={law_map.get('law')}"
                        f"|regime={law_map.get('regime')}|preset={case_map.get('preset')}"
                        f"|beta={case_map.get('beta')!r}|dealer={item.get('dealer')}"
                        f"|basis={item.get('basis')}|period={item.get('margin_period')}"
                        f"|move={item.get('move')!r}"
                    )
                    out.append(RecordClaim(subject, artefact, dict(item)))
    return out


def credit_loss_claims(record: Mapping[str, object], artefact: str) -> list[RecordClaim]:
    """Claims of the expected credit losses of the stored dependence study, each with its
    relative standard error checked against the 2% target and its calibration spread."""
    out: list[RecordClaim] = []
    for book in _items(record.get("books")):
        book_map = _mapping(book)
        for law in _items(book_map.get("laws")):
            law_map = _mapping(law)
            for case in _items(law_map.get("cases")):
                case_map = _mapping(case)
                for entry in _items(case_map.get("expected_credit_loss")):
                    item = dict(_mapping(entry))
                    loss = item.get("expected_loss")
                    error = item.get("standard_error")
                    relative = (
                        float(error) / abs(float(loss))
                        if isinstance(loss, int | float)
                        and isinstance(error, int | float)
                        and loss != 0
                        else None
                    )
                    item["relative_standard_error"] = relative
                    item["target"] = ECL_RELATIVE_ERROR_TARGET
                    item["target_met"] = (
                        relative is not None and relative <= ECL_RELATIVE_ERROR_TARGET
                    )
                    item["preset"] = case_map.get("preset")
                    item["annual_intensity"] = case_map.get("annual_intensity")
                    item["synthetic"] = case_map.get("synthetic")
                    subject = (
                        f"credit_loss|book={book_map.get('book')}|law={law_map.get('law')}"
                        f"|regime={law_map.get('regime')}|preset={case_map.get('preset')}"
                        f"|beta={case_map.get('beta')!r}|dealer={item.get('dealer')}"
                        f"|basis={item.get('basis')}"
                    )
                    out.append(RecordClaim(subject, artefact, item))
    return out


def exposure_claims(record: Mapping[str, object], artefact: str) -> list[RecordClaim]:
    """Claims of a stored exposure record (``estimate.exposure_record``): for each profile
    the EPE, effective EPE, peak expected exposure and peak potential future exposure at
    each level with the days on which its precision target is not met."""
    out: list[RecordClaim] = []
    for entry in _items(record.get("profiles")):
        item = _mapping(entry)
        expected = [v for v in _items(item.get("expected")) if isinstance(v, int | float)]
        pfe = []
        for q in _items(item.get("potential_future_exposure")):
            level = _mapping(q)
            values = _items(level.get("value"))
            numbers = [v for v in values if isinstance(v, int | float)]
            peak = max(numbers) if numbers else None
            day = values.index(peak) if peak is not None else None
            pfe.append(
                {
                    "level": level.get("level"),
                    "peak": peak,
                    "peak_day": day,
                    "peak_lower": None if day is None else _items(level.get("lower"))[day],
                    "peak_upper": None if day is None else _items(level.get("upper"))[day],
                    "coverage": level.get("coverage"),
                    "precision_target": level.get("precision_target"),
                    "days": max(len(values) - 1, 0),
                    "days_target_not_met": level.get("days_target_not_met"),
                }
            )
        positive = [v for v in _items(item.get("positive_share"))[1:] if isinstance(v, int | float)]
        subject = (
            f"exposure|netting_set={item.get('netting_set')}|measure={item.get('measure')}"
            f"|period={item.get('margin_period')}|move={item.get('move')!r}"
        )
        value = {
            "n_paths": item.get("n_paths"),
            "epe": item.get("epe"),
            "effective_epe": item.get("effective_epe"),
            "peak_expected": max(expected) if expected else None,
            "potential_future_exposure": pfe,
            "positive_share_minimum": min(positive) if positive else None,
            "positive_share_maximum": max(positive) if positive else None,
        }
        out.append(RecordClaim(subject, artefact, value))
    return out


def interaction_claims(record: Mapping[str, object], artefact: str) -> list[RecordClaim]:
    """Claims of a stored interaction record: every effect of every decomposition."""
    out: list[RecordClaim] = []
    base = f"interaction|policy={record.get('policy')}|beta={record.get('beta')!r}"
    for group in ("risk_difference", "economic", "log_odds", "headroom"):
        for decomposition in _items(record.get(group)):
            dec = _mapping(decomposition)
            for effect in _items(dec.get("effects")):
                item = _mapping(effect)
                subject = (
                    f"{base}|outcome={dec.get('outcome')}|scale={dec.get('scale')}"
                    f"|form={dec.get('parameterisation')}|effect={item.get('name')}"
                )
                value = dict(item)
                value.update(
                    cell_values=dec.get("cell_values"),
                    cell_events=dec.get("cell_events"),
                    included=record.get("included"),
                    excluded=record.get("excluded"),
                    events=record.get("events"),
                    numerical_events=record.get("numerical_events"),
                    economic_events=record.get("economic_events"),
                    disclosure=record.get("disclosure"),
                )
                out.append(RecordClaim(subject, artefact, value))
    if record.get("log_odds_reason"):
        out.append(
            RecordClaim(
                f"{base}|outcome=failure|scale=log_odds",
                artefact,
                {"statement": record.get("log_odds_reason"), "events": record.get("events")},
            )
        )
    return out


# Convergence and calibration spread ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HeadlineEstimate:
    """A headline quantity of one block of paths.

    Attributes:
        estimate: The estimate.
        standard_error: Its standard error.
        events: Events behind it (failures, or discordant pairs of a paired difference);
            None for a quantity that rests on no event count.
        numerical_events: Of the failures, those of numerical scale (unmet amount below
            1e-6); None when ``events`` counts no failures.
    """

    estimate: float
    standard_error: float
    events: int | None
    numerical_events: int | None = None


def _quantile_error(values: FloatArray, level: float) -> tuple[float, float]:
    """Empirical quantile and a standard error read from its distribution-free interval:
    half its width over the normal quantile of the interval's level; NaN when unbounded."""
    found = quantiles(values, (level,))[0]
    z = float(stats.norm.ppf(0.5 + LEVEL / 2.0))
    width = found.upper - found.lower
    return found.value, (width / (2.0 * z) if math.isfinite(width) else math.nan)


def headline_estimates(
    summary: SummaryArray, horizon: int = HORIZON_DAYS
) -> dict[str, HeadlineEstimate]:
    """Headline quantities of one block of paths of one cell: the contractual failure
    incidence, the restricted mean survival time and the 5% quantile of the daily minimum
    headroom, over the financial paths. Paths carrying the design weights of the
    conditional-on-default design give self-normalised estimates; their headroom quantile
    is given without a standard error.

    Raises:
        ClaimError: If fewer than two paths are financial.
    """
    array = check_summary(summary)
    keep = financial_mask(array)
    n = int(np.count_nonzero(keep))
    if n < 2:
        raise ClaimError("headline estimates need at least two financial paths")
    failure = binary_outcome(array, "failure")
    events = int(np.nansum(failure))
    numerical = int(np.nansum(binary_outcome(array, "numerical_failure")))
    survival_time = np.where(
        keep, np.minimum(array["survival_days"].astype(np.float64), float(horizon)), np.nan
    )
    headroom_values = np.where(keep, array["min_headroom"], np.nan)
    try:
        weights = default_weights(array)
    except EstimateError as exc:
        raise ClaimError(str(exc)) from None
    out: dict[str, HeadlineEstimate] = {}
    if weights is not None:
        rate = weighted_mean(array, failure, bounds=(0.0, 1.0))
        rmst = weighted_mean(array, survival_time, bounds=(1.0, float(horizon)))
        if rate is None or rmst is None:
            raise ClaimError("headline estimates need at least two financial paths")
        out["failure_incidence"] = HeadlineEstimate(
            rate.estimate, rate.standard_error, events, numerical
        )
        out["restricted_mean_survival"] = HeadlineEstimate(
            rmst.estimate, rmst.standard_error, events, numerical
        )
        q = reweighted_quantile(headroom_values, weights, HEADROOM_QUANTILE)
        out["min_headroom_q05"] = HeadlineEstimate(q.estimate, math.nan, None)
        return out
    p = events / n
    out["failure_incidence"] = HeadlineEstimate(p, math.sqrt(p * (1.0 - p) / n), events, numerical)
    times = survival_time[keep]
    out["restricted_mean_survival"] = HeadlineEstimate(
        float(times.mean()), float(times.std(ddof=1)) / math.sqrt(n), events, numerical
    )
    value, error = _quantile_error(headroom_values[keep], HEADROOM_QUANTILE)
    out["min_headroom_q05"] = HeadlineEstimate(value, error, None)
    return out


def paired_headline(base: SummaryArray, other: SummaryArray) -> HeadlineEstimate:
    """Paired difference in contractual failure incidence ``other - base`` of one block on
    identical paths, with the standard error of the mean per-path difference; its events
    are the discordant pairs.

    Raises:
        ClaimError: If the blocks are not on identical paths or fewer than two paths are
            financial in both.
    """
    first, second = check_summary(base), check_summary(other)
    if first.shape != second.shape or not np.array_equal(first["path_id"], second["path_id"]):
        raise ClaimError("a paired difference compares identical paths")
    d = binary_outcome(second, "failure") - binary_outcome(first, "failure")
    d = d[np.isfinite(d)]
    n = int(d.shape[0])
    if n < 2:
        raise ClaimError("a paired difference needs at least two financial pairs")
    return HeadlineEstimate(
        float(d.mean()), float(d.std(ddof=0)) / math.sqrt(n), int(np.count_nonzero(d))
    )


@dataclass(frozen=True, slots=True)
class ConvergenceItem:
    """A headline quantity of a headline cell on its seed blocks.

    Attributes:
        cell: Cell key, or ``base->other`` for a paired difference.
        quantity: Headline quantity.
        halves: The first and the second half of the first seed block.
        blocks: The three seed blocks.
        events: Events over the three blocks; None for a quantity with no event count.
        numerical_events: Of the failures, those of numerical scale; None when not counted.
    """

    cell: str
    quantity: str
    halves: tuple[HeadlineEstimate, HeadlineEstimate]
    blocks: tuple[HeadlineEstimate, HeadlineEstimate, HeadlineEstimate]
    events: int | None
    numerical_events: int | None = None


@dataclass(frozen=True, slots=True)
class ConvergenceRecord:
    """Outcome of the convergence check of one item.

    Attributes:
        cell: Cell key.
        quantity: Headline quantity.
        events: Events over the three blocks; None for a quantity with no event count.
        numerical_events: Of the failures, those of numerical scale; None when not counted.
        tested: True when both tests were computed.
        eligible: True with at least 100 events (or, for a quantity with no event count, a
            finite variance); a claim is made only for an eligible item.
        halves_p: p-value of the halves test.
        seeds_p: p-value of the test of the three blocks.
        halves_adjusted: Holm-adjusted p-value across the list; None when not eligible.
        seeds_adjusted: The same for the blocks.
        passed: True when neither adjusted test rejects at 1%; None without a claim.
        statement: Plain statement of the outcome.
    """

    cell: str
    quantity: str
    events: int | None
    tested: bool
    eligible: bool
    halves_p: float | None
    seeds_p: float | None
    halves_adjusted: float | None
    seeds_adjusted: float | None
    passed: bool | None
    statement: str
    numerical_events: int | None = None


def _split(block: SummaryArray) -> tuple[SummaryArray, SummaryArray]:
    array = check_summary(block)
    half = int(array.shape[0]) // 2
    if half < 2:
        raise ClaimError("a seed block holds at least four paths")
    return array[:half], array[half:]


def _blocks(
    blocks: Sequence[SummaryArray],
) -> tuple[SummaryArray, SummaryArray, SummaryArray]:
    if len(blocks) != SEED_BLOCKS:
        raise ClaimError(f"a headline cell has {SEED_BLOCKS} seed blocks")
    return check_summary(blocks[0]), check_summary(blocks[1]), check_summary(blocks[2])


def _event_total(estimates: Sequence[HeadlineEstimate]) -> int | None:
    counts = [e.events for e in estimates]
    return None if any(c is None for c in counts) else sum(c for c in counts if c is not None)


def _numerical_total(estimates: Sequence[HeadlineEstimate]) -> int | None:
    counts = [e.numerical_events for e in estimates]
    return None if any(c is None for c in counts) else sum(c for c in counts if c is not None)


def items_for(cell: Cell, blocks: Sequence[SummaryArray]) -> tuple[ConvergenceItem, ...]:
    """Convergence items of every headline quantity of a cell from its three seed blocks
    (the first block is split into halves for the halves test).

    Raises:
        ClaimError: If three blocks are not given or a block is too small.
    """
    first, second, third = _blocks(blocks)
    low, high = _split(first)
    halves = [headline_estimates(b) for b in (low, high)]
    whole = [headline_estimates(b) for b in (first, second, third)]
    return tuple(
        ConvergenceItem(
            cell.key,
            name,
            (halves[0][name], halves[1][name]),
            (whole[0][name], whole[1][name], whole[2][name]),
            _event_total([w[name] for w in whole]),
            _numerical_total([w[name] for w in whole]),
        )
        for name in CELL_HEADLINE_QUANTITIES
    )


def paired_items_for(
    base: Cell,
    other: Cell,
    base_blocks: Sequence[SummaryArray],
    other_blocks: Sequence[SummaryArray],
) -> ConvergenceItem:
    """Convergence item of the paired difference in incidence between two policies of a
    headline cell, from the three seed blocks of each.

    Raises:
        ClaimError: If the blocks are not paired or too small.
    """
    b, o = _blocks(base_blocks), _blocks(other_blocks)
    b_low, b_high = _split(b[0])
    o_low, o_high = _split(o[0])
    whole = tuple(paired_headline(x, y) for x, y in zip(b, o, strict=True))
    return ConvergenceItem(
        f"{base.key}->{other.key}",
        PAIRED_HEADLINE_QUANTITY,
        (paired_headline(b_low, o_low), paired_headline(b_high, o_high)),
        (whole[0], whole[1], whole[2]),
        _event_total(whole),
    )


def _testable(item: ConvergenceItem) -> bool:
    values = (*item.halves, *item.blocks)
    return all(
        math.isfinite(v.estimate) and math.isfinite(v.standard_error) and v.standard_error > 0.0
        for v in values
    )


def convergence(items: Sequence[ConvergenceItem]) -> tuple[ConvergenceRecord, ...]:
    """The convergence check over the declared list of headline items: the halves of the
    first seed block against each other and the three blocks against one another, each by
    one two-sided test at 1%, Holm-corrected across the eligible items of the list. No
    claim is made for a quantity with fewer than 100 events; that is stated.

    Raises:
        ClaimError: If the list is empty or an item repeats.
    """
    if not items:
        raise ClaimError("the convergence check needs a declared list")
    names = [f"{i.cell}#{i.quantity}" for i in items]
    if len(set(names)) != len(names):
        raise ClaimError("an item repeats in the convergence list")
    testable = [i for i in items if _testable(i)]
    results = {}
    if testable:
        checked = convergence_checks(
            [
                ConvergenceInput(
                    name=f"{i.cell}#{i.quantity}",
                    halves=(
                        (i.halves[0].estimate, i.halves[0].standard_error),
                        (i.halves[1].estimate, i.halves[1].standard_error),
                    ),
                    seeds=tuple((v.estimate, v.standard_error) for v in i.blocks),
                    events=i.events,
                    finite_variance=True,
                )
                for i in testable
            ]
        )
        results = {r.name: r for r in checked}
    out = []
    for item, name in zip(items, names, strict=True):
        events = item.events
        result = results.get(name)
        if result is None:
            if events == 0:
                statement = "no event: the bound is reported and no convergence claim is made"
            elif events is not None and events < CONVERGENCE_MIN_EVENTS:
                statement = (
                    f"no claim: {events} events, fewer than {CONVERGENCE_MIN_EVENTS}; "
                    "not tested because a standard error is zero or undefined"
                )
            else:
                statement = "not tested: a standard error is zero or undefined"
            out.append(
                ConvergenceRecord(
                    item.cell,
                    item.quantity,
                    events,
                    False,
                    False,
                    None,
                    None,
                    None,
                    None,
                    None,
                    statement,
                    item.numerical_events,
                )
            )
            continue
        if not result.eligible:
            statement = (
                f"no claim: {events} events, fewer than {CONVERGENCE_MIN_EVENTS}; "
                "the tests are a diagnostic only"
            )
        elif result.passed:
            statement = "no difference at 1% after Holm correction"
        else:
            statement = "a difference at 1% after Holm correction"
        out.append(
            ConvergenceRecord(
                cell=item.cell,
                quantity=item.quantity,
                events=events,
                tested=True,
                eligible=result.eligible,
                halves_p=result.halves.p_value,
                seeds_p=result.seeds.p_value,
                halves_adjusted=result.halves_adjusted,
                seeds_adjusted=result.seeds_adjusted,
                passed=result.passed,
                statement=statement,
                numerical_events=item.numerical_events,
            )
        )
    return tuple(out)


def convergence_claims(records: Sequence[ConvergenceRecord], artefact: str) -> list[RecordClaim]:
    """Register entries of the convergence check, one per item, each with its statement."""
    return [
        RecordClaim(f"convergence|{r.cell}|{r.quantity}", artefact, plain_record(r))
        for r in records
    ]


NO_DEFAULT_CALIBRATION_REASON: Final = (
    "not applicable to the calibration: the cell models no dealer default, so its paths "
    "carry no default weights and its quantities do not depend on the intensity calibration"
)
ECL_SPREAD_NOTE: Final = (
    "the value under each calibration set is taken from the stored dependence record "
    "without any run; that record holds no effective sample size"
)
ESS_NOT_STORED: Final = (
    "not computed: the stored dependence record holds the value under each calibration set "
    "but no effective sample size, and its quantities are taken from it without any run"
)
DEPENDENCE_SPREAD_NOT_STORED: Final = (
    "not computed: the stored dependence record holds the spread across calibration sets "
    "only at each agreement's own close-out period with no default-contingent move; the "
    "other close-out periods and moves would need a new counterparty study run"
)


def _spread_value(spread: Mapping[str, object]) -> dict[str, object]:
    value = dict(spread)
    value["effective_sample_sizes"] = None
    value["effective_sample_size_status"] = ESS_NOT_STORED
    value["note"] = ECL_SPREAD_NOTE
    return value


def stored_calibration_claims(record: Mapping[str, object], artefact: str) -> list[RecordClaim]:
    """Calibration-spread entries of the stored dependence record: the expected credit loss
    of each dealer and basis, and the dependence measure at each agreement's own close-out
    period with no move, each with its value under every set; one entry per case states
    that the other close-out periods and moves have no stored spread."""
    out: list[RecordClaim] = []
    for book in _items(record.get("books")):
        book_map = _mapping(book)
        for law in _items(book_map.get("laws")):
            law_map = _mapping(law)
            periods = _mapping(law_map.get("reference_margin_period"))
            for case in _items(law_map.get("cases")):
                case_map = _mapping(case)
                base = (
                    f"book={book_map.get('book')}|law={law_map.get('law')}"
                    f"|regime={law_map.get('regime')}|preset={case_map.get('preset')}"
                    f"|beta={case_map.get('beta')!r}"
                )
                for entry in _items(case_map.get("expected_credit_loss")):
                    item = _mapping(entry)
                    spread = item.get("calibration_spread")
                    subject = (
                        f"calibration_spread|credit_loss|{base}|dealer={item.get('dealer')}"
                        f"|basis={item.get('basis')}"
                    )
                    if isinstance(spread, Mapping):
                        out.append(RecordClaim(subject, artefact, _spread_value(spread)))
                    else:
                        out.append(
                            RecordClaim(
                                subject,
                                artefact,
                                None,
                                NOT_COMPUTED,
                                "not computed: the stored record holds no spread for it",
                            )
                        )
                across = _mapping(case_map.get("dependence_across_calibration_sets"))
                for dealer, by_basis in across.items():
                    for basis, spread in _mapping(by_basis).items():
                        period = periods.get(dealer, MARGIN_PERIOD_DAYS)
                        value = _spread_value(_mapping(spread))
                        value.update(margin_period=period, move=0.0)
                        out.append(
                            RecordClaim(
                                f"calibration_spread|dependence|{base}|dealer={dealer}"
                                f"|basis={basis}|period={period}|move=0.0",
                                artefact,
                                value,
                            )
                        )
                out.append(
                    RecordClaim(
                        f"calibration_spread|dependence|{base}|other_periods_and_moves",
                        artefact,
                        None,
                        NOT_COMPUTED,
                        DEPENDENCE_SPREAD_NOT_STORED,
                    )
                )
    return out


def default_effect_calibration_claims(
    contrast: Contrast,
    spread: Sequence[Mapping[str, object]],
    artefact: str,
) -> list[RecordClaim]:
    """Register entries of the calibration spread of the default-effect quantities of one
    forced-default contrast, one per quantity."""
    return [
        RecordClaim(f"calibration_spread|{contrast.key}|{item.get('quantity')}", artefact, item)
        for item in spread
    ]


@dataclass(frozen=True, slots=True)
class CalibrationQuantity:
    """Spread of one headline quantity across the calibration sets.

    Attributes:
        quantity: Headline quantity.
        sets: Calibration sets, increasing; set 0 is the production curve.
        values: The quantity under the weights of each set.
        effective_sample_sizes: Kish effective sample size of each set's weights over the
            paths the quantity is taken over.
        production: The value under set 0.
        minimum: Smallest value.
        maximum: Largest value.
        standard_deviation: Sample standard deviation across sets.
    """

    quantity: str
    sets: tuple[int, ...]
    values: tuple[float, ...]
    effective_sample_sizes: tuple[float, ...]
    production: float
    minimum: float
    maximum: float
    standard_deviation: float


def calibration_reweighting(
    summary: SummaryArray,
    weights_by_set: Mapping[int, FloatArray],
    *,
    other: SummaryArray | None = None,
    horizon: int = HORIZON_DAYS,
) -> tuple[CalibrationQuantity, ...]:
    """Calibration-uncertainty spread of the headline quantities of a cell by reweighting:
    the same final paths under the weights each calibration set gives every path, with the
    effective sample size of each set. With ``other`` (another policy on identical paths)
    the paired difference in incidence ``other - summary`` is included.

    Raises:
        ClaimError: If set 0 is missing, a weight vector does not match the paths, or the
            paired arms are not on identical paths.
    """
    if 0 not in weights_by_set:
        raise ClaimError("the spread includes calibration set 0")
    array = check_summary(summary)
    keep = financial_mask(array)
    series: dict[str, FloatArray] = {
        "failure_incidence": binary_outcome(array, "failure"),
        "restricted_mean_survival": np.where(
            keep, np.minimum(array["survival_days"].astype(np.float64), float(horizon)), np.nan
        ),
    }
    headroom_values = np.where(keep, array["min_headroom"], np.nan)
    if other is not None:
        second = check_summary(other)
        if second.shape != array.shape or not np.array_equal(second["path_id"], array["path_id"]):
            raise ClaimError("a paired difference compares identical paths")
        series[PAIRED_HEADLINE_QUANTITY] = binary_outcome(second, "failure") - binary_outcome(
            array, "failure"
        )
    sets = tuple(sorted(weights_by_set))
    results: dict[str, list[Reweighted]] = {}
    try:
        for k in sets:
            weights = np.asarray(weights_by_set[k], dtype=np.float64)
            if weights.shape != (array.shape[0],):
                raise ClaimError(f"calibration set {k}: one weight per path")
            for name, values in series.items():
                results.setdefault(name, []).append(reweighted_mean(values, weights))
            results.setdefault("min_headroom_q05", []).append(
                reweighted_quantile(headroom_values, weights, HEADROOM_QUANTILE)
            )
    except WeightedError as exc:
        raise ClaimError(str(exc)) from None
    out = []
    for name in (*CELL_HEADLINE_QUANTITIES, PAIRED_HEADLINE_QUANTITY):
        if name not in results:
            continue
        found = tuple(r.estimate for r in results[name])
        spread = calibration_spread(dict(zip(sets, found, strict=True)))
        out.append(
            CalibrationQuantity(
                quantity=name,
                sets=sets,
                values=found,
                effective_sample_sizes=tuple(r.effective_sample_size for r in results[name]),
                production=spread.production,
                minimum=spread.minimum,
                maximum=spread.maximum,
                standard_deviation=spread.standard_deviation,
            )
        )
    return tuple(out)


def calibration_claims(
    cell: Cell, spread: Sequence[CalibrationQuantity] | None, artefact: str
) -> list[RecordClaim]:
    """Register entries of the calibration spread of a headline cell. A cell without dealer
    defaults does not depend on the intensity calibration: each headline quantity is then
    entered as not applicable with that reason."""
    if cell.default.mode is DefaultMode.NONE or spread is None:
        none = cell.default.mode is DefaultMode.NONE
        reason = (
            NO_DEFAULT_CALIBRATION_REASON if none else "no calibration weights stored for the cell"
        )
        return [
            RecordClaim(
                f"calibration_spread|{cell.key}|{name}",
                artefact,
                None,
                NOT_APPLICABLE if none else NOT_COMPUTED,
                reason,
            )
            for name in (*CELL_HEADLINE_QUANTITIES, PAIRED_HEADLINE_QUANTITY)
        ]
    return [
        RecordClaim(f"calibration_spread|{cell.key}|{item.quantity}", artefact, plain_record(item))
        for item in spread
    ]


# Exact tests of a family of contrasts --------------------------------------------------------


EXACT_MCNEMAR: Final = "exact_mcnemar"
"""Exact test of a paired difference on every path: the exact McNemar test."""


@dataclass(frozen=True, slots=True)
class FamilyTest:
    """Exact test of the contractual failure difference of one contrast of a family.

    Attributes:
        contrast: Contrast key.
        p_value: Two-sided exact p-value.
        adjusted: Holm-adjusted p-value across the contrasts of the family tested.
        test_method: The exact test.
    """

    contrast: str
    p_value: float
    adjusted: float
    test_method: str


def _failure_test(record: Mapping[str, object]) -> tuple[float, str] | None:
    for item in _items(record.get("binary")):
        entry = _mapping(item)
        if entry.get("outcome") != "failure":
            continue
        p = p_value_number(entry.get("p_value"))
        if p is None:
            return None
        return p, str(entry.get("test_method") or EXACT_MCNEMAR)
    return None


def family_tests(sources: Sequence[ContrastSource]) -> tuple[FamilyTest, ...]:
    """Exact-test p-values of the contractual failure difference of the computed contrasts
    of one family, each with its Holm-adjusted value across them, in the order given."""
    found = [
        (source.contrast.key, *test)
        for source in sources
        if source.record is not None and (test := _failure_test(source.record)) is not None
    ]
    adjusted = holm_adjusted([p for _, p, _ in found])
    return tuple(
        FamilyTest(key, p, a, method) for (key, p, method), a in zip(found, adjusted, strict=True)
    )


def with_family_tests(
    sources: Sequence[ContrastSource], tests: Sequence[FamilyTest]
) -> list[ContrastSource]:
    """The sources with the Holm-adjusted p-value of each tested contrast."""
    by_key = {t.contrast: t.adjusted for t in tests}
    return [replace(s, adjusted_p_value=by_key.get(s.contrast.key)) for s in sources]


# Group summaries -----------------------------------------------------------------------------


def group_summary(
    group: DesignGroup,
    cells: Sequence[CellSource],
    contrasts: Sequence[ContrastSource] = (),
    run_id: str = "",
    tests: Sequence[FamilyTest] = (),
) -> Envelope:
    """Summary of a design group as a stored record: cells by status, searches, contrasts,
    the multiplicity statement and the exact tests of the contractual failure difference
    with their Holm-adjusted values, with the forecast disclosure when the optimised policy
    is among its cells.

    Raises:
        ClaimError: If a source is not of the group.
    """
    keys = {c.key for c in group.cells}
    status_counts = dict.fromkeys((REPORTED, NOT_VERIFIED, NOT_COMPUTED, "pending"), 0)
    for source in cells:
        if source.cell.key not in keys:
            raise ClaimError(f"{source.cell.key} is not a cell of {group.id}")
        if source.aggregate is not None:
            status_counts[str(source.aggregate.get("status"))] += 1
        elif source.reason:
            status_counts[NOT_COMPUTED] += 1
        else:
            status_counts["pending"] += 1
    contrast_keys = {c.key for c in group.contrasts}
    done = 0
    for item in contrasts:
        if item.contrast.key not in contrast_keys:
            raise ClaimError(f"{item.contrast.key} is not a contrast of {group.id}")
        done += item.record is not None
    m = len(group.contrasts)
    again = [
        disclosure
        for source in cells
        if source.aggregate is not None
        for disclosure in _cell_disclosure(source.cell, source.aggregate)
    ]
    payload: dict[str, object] = {
        "id": group.id,
        "title": group.title,
        "cells": len(group.cells),
        "stochastic_cells": len(group.stochastic_cells),
        "deterministic_cells": len(group.deterministic_cells),
        "cells_by_status": status_counts,
        "searches": len(group.targets),
        "contrasts": m,
        "contrasts_computed": done,
        "multiplicity": MULTIPLICITY_NOTE.format(m=m) if m > 1 else None,
        "exact_tests": {
            "outcome": "failure",
            "adjustment": "holm",
            "tested": len(tests),
            "tests": [plain_record(t) for t in tests],
        },
        "disclosure": (
            FORECAST_DISCLOSURE
            if any(c.policy == OPTIMISED_POLICY for c in group.cells)
            or any(t.policy == OPTIMISED_POLICY for t in group.targets)
            else None
        ),
    }
    if again:
        payload["computed_again"] = again
    return Envelope(
        GROUP_SUMMARY_KIND, GROUP_SUMMARY_SCHEMA_VERSION, run_id, stated_record(payload)
    )


# Restatement of the resilience figures -------------------------------------------------------


def _incidence_row(
    cell: Cell, estimate: IncidenceEstimate | None, reason: str | None
) -> dict[str, object]:
    row: dict[str, object] = {
        "cell": cell.key,
        "configuration": cell.configuration,
        "funding": cell.funding.key,
        "covariance": cell.covariance,
        "law": cell.law,
        "policy": cell.policy,
        "standby_limit": cell.standby_limit,
        "disclosure": FORECAST_DISCLOSURE if cell.policy == OPTIMISED_POLICY else None,
    }
    if estimate is None:
        row.update(status=NOT_COMPUTED, reason=reason)
        return row
    row.update(
        status=estimate.status,
        paths=estimate.counts.paths,
        computational=estimate.counts.computational,
        contractual=None if estimate.contractual is None else plain_record(estimate.contractual),
        numerical_events=None if estimate.numerical is None else estimate.numerical.events,
        economic=None if estimate.economic is None else plain_record(estimate.economic),
        bound_as_failures=estimate.bound_as_failures,
        bound_as_survivors=estimate.bound_as_survivors,
    )
    return row


def flat_lattice_counts(
    outcomes: Sequence[tuple[Cell, ScenarioOutcome]],
) -> list[dict[str, object]]:
    """Flat-market failures over the funding lattice per configuration and policy: the
    lattice points (with both standby levels) failing on the flat path, of those run."""
    table: dict[tuple[str, str], list[int]] = {}
    for cell, outcome in outcomes:
        if not isinstance(cell.funding, LatticePoint):
            continue
        entry = table.setdefault((cell.configuration, cell.policy), [0, 0, 0])
        entry[0] += 1
        entry[1] += int(outcome.failed)
        entry[2] += int(outcome.failed and outcome.numerical)
    return [
        {
            "configuration": configuration,
            "policy": policy,
            "points_run": counts[0],
            "points_failing": counts[1],
            "points_failing_numerical": counts[2],
            "disclosure": FORECAST_DISCLOSURE if policy == OPTIMISED_POLICY else None,
        }
        for (configuration, policy), counts in sorted(table.items())
    ]


def resilience_restatement(
    cells: Sequence[tuple[Cell, SummaryArray | None, str | None]],
    flat: Sequence[tuple[Cell, ScenarioOutcome]] = (),
) -> dict[str, object]:
    """The resilience figures restated from the full engine: every stochastic cell given
    with its incidence, counts and interval (or the reason it was not computed), the counts
    of cells with no failure observed and of cells in which every path fails, and the
    flat-market outcomes over the funding lattice.

    Raises:
        ClaimError: If a cell has neither paths nor a reason.
    """
    rows = []
    none_observed = every_path = 0
    for cell, summary, reason in cells:
        if summary is None:
            if not reason:
                raise ClaimError(f"no stored result or documented reason for {cell.key}")
            rows.append(_incidence_row(cell, None, reason))
            continue
        estimate = failure_incidence(summary)
        rows.append(_incidence_row(cell, estimate, None))
        if estimate.contractual is not None:
            none_observed += estimate.contractual.events == 0
            every_path += estimate.contractual.events == estimate.contractual.trials
    regime_flat = [
        {
            "cell": c.key,
            "configuration": c.configuration,
            "funding": c.funding.key,
            "standby_limit": c.standby_limit,
            "policy": c.policy,
            "outcome": plain_record(o),
            "disclosure": FORECAST_DISCLOSURE if c.policy == OPTIMISED_POLICY else None,
        }
        for c, o in flat
        if isinstance(c.funding, FundingRegimeRef)
    ]
    return {
        "cells": rows,
        "cells_with_no_failure_observed": none_observed,
        "cells_where_every_path_fails": every_path,
        "flat_regime_outcomes": regime_flat,
        "flat_lattice": flat_lattice_counts(flat),
        "source": "event engine, final paths",
        "disclosure": FORECAST_DISCLOSURE,
    }


__all__ = [
    "ADJUSTED_P_VALUE_KEYS",
    "ADJUSTED_P_VALUE_UNDERFLOW",
    "BY_DESIGN",
    "CELL_HEADLINE_QUANTITIES",
    "CELL_QUANTITIES",
    "CLAIM_STATUSES",
    "CONTRAST_KIND",
    "CONTRAST_SCHEMA_VERSION",
    "DECLARED_QUANTITIES",
    "DEPENDENCE_SPREAD_NOT_STORED",
    "ECL_RELATIVE_ERROR_TARGET",
    "ESS_NOT_STORED",
    "EVERY_PATH",
    "EXACT_MCNEMAR",
    "FACTOR_QUANTITY",
    "FIRST_PATHS",
    "FIRST_PATHS_NOTE",
    "GROUP_SUMMARY_KIND",
    "HEADLINE_QUANTITIES",
    "HEADROOM_QUANTILE",
    "NOT_APPLICABLE",
    "NOT_COMPUTED",
    "NO_DEFAULT_CALIBRATION_REASON",
    "PAIRED_HEADLINE_POLICIES",
    "PAIRED_HEADLINE_QUANTITY",
    "P_VALUE_KEYS",
    "P_VALUE_UNDERFLOW",
    "REGISTER_KIND",
    "RESILIENCE_COMPUTED",
    "RESILIENCE_GRID",
    "RESILIENCE_POLICIES",
    "SEARCH_FAMILIES",
    "SEARCH_SCOPES",
    "SEED_BLOCKS",
    "SIZING_REPLACED",
    "SMALLEST_DOUBLE",
    "UNCONVERGED",
    "CalibrationQuantity",
    "CellSource",
    "Claim",
    "ClaimError",
    "ClaimRegister",
    "ContrastSource",
    "ConvergenceItem",
    "ConvergenceRecord",
    "FamilyTest",
    "HeadlineEstimate",
    "Quantity",
    "RecordClaim",
    "SearchSource",
    "SizingFigure",
    "build_register",
    "calibration_claims",
    "calibration_reweighting",
    "cell_sources",
    "check_design",
    "claim_record",
    "contrast_envelope",
    "contrast_sources",
    "convergence",
    "convergence_claims",
    "credit_loss_claims",
    "default_effect_calibration_claims",
    "dependence_claims",
    "design_claims",
    "exposure_claims",
    "family_tests",
    "flat_lattice_counts",
    "group_summary",
    "headline_estimates",
    "interaction_claims",
    "items_for",
    "p_value_number",
    "paired_headline",
    "paired_items_for",
    "resilience_restatement",
    "search_family_computed",
    "short_name",
    "sizing_claims",
    "sizing_figure_grid",
    "stated_p_values",
    "stated_record",
    "stored_calibration_claims",
    "with_family_tests",
]
