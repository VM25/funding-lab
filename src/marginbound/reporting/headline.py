"""The headline record: the principal measured findings of the study for readers.

``headline_record`` assembles, from the results the build has just derived from the
stored per-path records (cell aggregates, comparison records, search records, the pooled
audit, the interaction and convergence records, the sizing comparison, the calibration
spread and the claim register), one record holding every figure as measured, each with
its counts, interval, the precision achieved and whether its target was met (``None``
where no target applies). Nothing is typed by hand, rounded, filtered or reworded: the
figures are copied from the records they come from, and a figure that was not computed
is carried with its reason.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from marginbound.reporting.claims import FIRST_PATHS_NOTE, TERM_DIRECTION_SET_NOTE
from marginbound.reporting.disclosure import UNCONVERGED_SEARCH_STATEMENT, search_unconverged
from marginbound.reporting.estimate import NOT_VERIFIED
from marginbound.reporting.paired import FORECAST_DISCLOSURE
from marginbound.stress.cells import (
    NAMED_LATTICE_POINTS,
    OPTIMISED_POLICY,
    Cell,
    Contrast,
    Factor,
    LatticePoint,
)
from marginbound.stress.design import (
    HEADLINE_CELLS,
    RESILIENCE_POINTS,
    RESILIENCE_POLICIES,
    ResiliencePoint,
    headline_label,
)
from marginbound.stress.reverse import SUPERSEDES, SearchMethod
from marginbound.stress.study import SearchWork, StudyPlan

HEADLINE_KIND: Final = "headline"
HEADLINE_SCHEMA_VERSION: Final = 2
HEADROOM_LEVEL: Final = 0.05
"""Quantile of the daily minimum headroom reported for every resilience cell."""
FRONTIER_POLICIES: Final = ("waterfall", "buffer")
"""Policies of the lattice-wide frontier."""
FRONTIER_CONFIGURATION: Final = "lev14-cash10"
FRONTIER_RAMP: Final = 5
LATTICE_STANDBY_LIMITS: Final = (0.0, 5.0)
"""Standby limits of the 192 lattice points."""
CONDITIONING: Final = (
    "every figure is conditional on the synthetic institution, its configuration, funding "
    "regime, covariance regime and policy; no unconditional failure probability is stated"
)
NUMERICAL_NOTE: Final = (
    "failures with an unmet amount below 1e-6 are counted separately from economically "
    "significant failures; the contractual definition of failure is unchanged"
)
NOT_A_FINDING: Final = (
    "NOT VERIFIED: a cell of the contrast has paths with a computational status above 0.1% "
    "of the cell, so the figure is not reported as a finding; bound_low and bound_high give "
    "the difference with every path of unknown outcome set to lower and to raise it"
)
DOMAIN_NOTE: Final = (
    "the ball of radius 8 in whitened coordinates of the four shock coordinates; the "
    "monotonicity assumption of the search is audited and the audit is reported pooled "
    "over the study in least_severe_shock.pooled_audit, with its concentration by family "
    "and lattice-point class"
)
CURRENT_RESULTS_NOTE: Final = (
    "every search is reported by its current result: a search repeated with the full scan "
    "by its repetition, with its earlier result kept and stated beside it; the pooled audit "
    "counts the searches as audited at the time"
)
NO_ECONOMIC_STATEMENT_NOTE: Final = (
    "numerical_scale_without_economic_statement counts results whose least-severe failure "
    "found is of numerical scale and that state no least-severe economically significant "
    "failure, numerical_scale_without_economic_statement_full_scan those of them found by a "
    "full scan; a full scan stops at the first radius at which any direction fails, so the "
    "count is not a statement that no economically significant failure exists inside the "
    "domain"
)
CONVERGED_RESULTS_NOTE: Final = (
    "the statistics are over converged results only: an unconverged search carries no "
    "least-severe statement, so its failure is counted in failures_found and in unconverged "
    "and not here"
)
NOT_VERIFIED_TARGETS: Final = (
    "a figure whose status is NOT VERIFIED is not a finding: its target verdict is counted "
    "under not_verified, neither as met nor as not met"
)
CLOSE_OUT_COUNTS_NOTE: Final = (
    "in each close-out figure, n_paths counts the paths the figure is taken over; not_defined "
    "counts paths with a financial status on which the quantity is not defined within the "
    "run: the path's liquidity failure came before the dealer's default was determined (all "
    "three close-out figures), or, for the cash payable at close-out only, the close-out "
    "valuation day fell after the horizon so the amount was not fixed; "
    "computational counts paths with a non-financial status"
)
GAUSSIAN_POLICY_NOTE: Final = (
    "the paired difference in incidence between the waterfall and buffer policies under "
    "Gaussian innovations, on the identical paths of the tail-law cells"
)


def _map(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _list(value: object) -> list[object]:
    return list(value) if isinstance(value, list | tuple) else []


def _get(value: object, *path: str) -> object:
    for key in path:
        value = _map(value).get(key)
    return value


def precision_of(value: Mapping[str, object]) -> dict[str, object]:
    """The precision achieved and the target of a reported figure."""
    found = _map(value.get("precision"))
    return {
        "half_width": found.get("half_width"),
        "relative": found.get("relative"),
        "target": found.get("target"),
        "target_met": found.get("target_met"),
        "statement": found.get("statement"),
    }


def proportion(value: object) -> dict[str, object] | None:
    """An incidence or share: estimate, events, trials, exact interval and precision."""
    item = _map(value)
    if not item:
        return None
    return {
        "estimate": item.get("estimate"),
        "events": item.get("events"),
        "trials": item.get("trials", item.get("n_paths")),
        "lower": item.get("lower"),
        "upper": item.get("upper"),
        "one_sided": item.get("one_sided"),
        "wording": item.get("wording"),
        "precision": precision_of(item),
    }


def _quantile(distribution: object, level: float) -> dict[str, object] | None:
    for entry in _list(_map(distribution).get("quantiles")):
        item = _map(entry)
        if item.get("level") == level:
            return {
                "level": level,
                "estimate": item.get("value", item.get("estimate")),
                "lower": item.get("lower"),
                "upper": item.get("upper"),
                "coverage": item.get("coverage"),
                "n_paths": _map(distribution).get("n_paths"),
                "precision": precision_of(item),
            }
    return None


def _mean(value: object) -> dict[str, object] | None:
    item = _map(value)
    if not item:
        return None
    return {
        "mean": item.get("mean", item.get("estimate")),
        "lower": item.get("mean_lower", item.get("lower")),
        "upper": item.get("mean_upper", item.get("upper")),
        "n_paths": item.get("n_paths"),
        "precision": precision_of(item),
    }


def _binary(record: Mapping[str, object], outcome: str) -> dict[str, object] | None:
    for entry in _list(record.get("binary")):
        item = _map(entry)
        if item.get("outcome") != outcome:
            continue
        keep = (
            "n_pairs",
            "sampled_pairs",
            "both",
            "other_only",
            "base_only",
            "neither",
            "base_rate",
            "other_rate",
            "difference",
            "change",
            "lower",
            "upper",
            "interval_method",
            "excluded",
            "p_value",
            "test_method",
            "half_width",
            "precision_target",
            "target_met",
            "target_met_with_remainder",
            "remainder_bound",
            "remainder_changes",
            "subsampled_changes",
            "escalation_rule",
            "escalation",
            "design_lower",
            "design_upper",
            "variance_note",
            "bound_low",
            "bound_high",
            "effective_sample_size",
            "wording",
            "statement",
            "resolution_note",
        )
        found = {k: item[k] for k in keep if k in item}
        found["precision"] = precision_of(item)
        return found
    return None


def _continuous(record: Mapping[str, object], outcome: str) -> dict[str, object] | None:
    for entry in _list(record.get("continuous")):
        item = _map(entry)
        if item.get("outcome") == outcome and item.get("statistic") == "mean":
            return {
                "base_value": item.get("base_value"),
                "other_value": item.get("other_value"),
                "difference": item.get("difference"),
                "lower": item.get("lower"),
                "upper": item.get("upper"),
                "n_pairs": item.get("n_pairs"),
                "weighted": item.get("weighted"),
                "precision": precision_of(item),
            }
    return None


def _counts(aggregate: Mapping[str, object]) -> dict[str, object]:
    counts = _map(aggregate.get("counts"))
    return {
        "paths": counts.get("paths"),
        "financial": counts.get("financial"),
        "computational": counts.get("computational"),
        "status": aggregate.get("status"),
    }


# Sources ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HeadlineSources:
    """Results the headline record is assembled from.

    Attributes:
        plan: The plan.
        aggregates: Aggregate of every cell with a result, by cell key.
        contrasts: Comparison record of every contrast, by contrast key.
        searches: Stored record of every search, by search key.
        escalated: Whether each sampled arm was extended to every path, by cell key.
        audit: The pooled audit of the searches.
        severity_changes: Changes of the least-severe shock between term variants.
        interactions: Interaction records.
        restatement: The restatement of the resilience figures.
        convergence: Convergence records.
        register: The claim register as a record.
        calibration: The calibration-spread record of the default effects.
        named_points: Named lattice points by name.
        adjusted_p_values: Holm-adjusted exact-test p-value of each contrast's
            contractual failure difference across its family, by contrast key.
        gaussian_policy: The paired policy differences under Gaussian innovations.
        optimiser: The record of the rolling-horizon policy's properties.
        superseded: The earlier record of every search repeated with the full scan, by
            search key (``searches`` holds its current record).
    """

    plan: StudyPlan
    aggregates: Mapping[str, Mapping[str, object]]
    contrasts: Mapping[str, Mapping[str, object]]
    searches: Mapping[str, Mapping[str, object]]
    escalated: Mapping[str, bool]
    audit: Mapping[str, object]
    severity_changes: Sequence[Mapping[str, object]]
    interactions: Sequence[Mapping[str, object]]
    restatement: Mapping[str, object]
    convergence: Sequence[Mapping[str, object]]
    register: Mapping[str, object]
    calibration: Mapping[str, object] = field(default_factory=dict)
    named_points: Mapping[str, LatticePoint] = field(default_factory=dict)
    adjusted_p_values: Mapping[str, float | None] = field(default_factory=dict)
    gaussian_policy: Sequence[Contrast] = ()
    optimiser: Mapping[str, object] = field(default_factory=dict)
    superseded: Mapping[str, Mapping[str, object]] = field(default_factory=dict)


# Sections --------------------------------------------------------------------------------


def _point_record(point: ResiliencePoint) -> dict[str, object]:
    return {
        "label": headline_label(point),
        "configuration": point.configuration,
        "funding": point.regime,
        "covariance": point.covariance,
    }


def resilience_section(sources: HeadlineSources) -> list[dict[str, object]]:
    """Every resilience cell and policy: incidence with its numerical and economic split,
    restricted mean survival and the 5% quantile of minimum headroom."""
    rows: list[dict[str, object]] = []
    for point in RESILIENCE_POINTS:
        for policy in RESILIENCE_POLICIES:
            cell = point.cell(policy)
            aggregate = sources.aggregates.get(cell.key)
            row: dict[str, object] = {**_point_record(point), "policy": policy, "cell": cell.key}
            if aggregate is None:
                row["computed"] = False
                rows.append(row)
                continue
            incidence = _map(aggregate.get("failure_incidence"))
            survival = _map(aggregate.get("survival"))
            row.update(
                computed=True,
                counts=_counts(aggregate),
                failure_incidence=proportion(incidence.get("contractual")),
                economic_failures=proportion(incidence.get("economic")),
                numerical_failures=proportion(incidence.get("numerical")),
                resolution_bound=incidence.get("resolution_bound"),
                restricted_mean_survival={
                    "estimate": survival.get("rmst"),
                    "lower": survival.get("rmst_lower"),
                    "upper": survival.get("rmst_upper"),
                    "horizon": survival.get("horizon"),
                    "n_paths": survival.get("n_paths"),
                    "precision": precision_of({"precision": survival.get("rmst_precision")}),
                },
                min_headroom_q05=_quantile(
                    _get(aggregate, "headroom", "distribution"), HEADROOM_LEVEL
                ),
                terminal_liquidity={
                    "survivors": _get(aggregate, "terminal_liquidity", "survivors"),
                    "gross": _mean(_get(aggregate, "terminal_liquidity", "gross")),
                    "net_of_last_day_financing": _mean(
                        _get(aggregate, "terminal_liquidity", "net")
                    ),
                    "with_new_financing": proportion(
                        _get(aggregate, "terminal_liquidity", "with_new_financing")
                    ),
                },
            )
            rows.append(row)
    return rows


def _contrast_row(
    contrast: Contrast,
    record: Mapping[str, object] | None,
    adjusted: Mapping[str, float | None] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "contrast": contrast.key,
        "base_policy": contrast.base.policy,
        "other_policy": contrast.other.policy,
    }
    if record is None:
        row["computed"] = False
        return row
    status = record.get("status")
    row.update(
        computed=True,
        status=status,
        finding=status == "reported",
        computational=record.get("computational"),
        failure=_binary(record, "failure"),
        economic_failure=_binary(record, "economic_failure"),
        numerical_failure=_binary(record, "numerical_failure"),
        min_headroom=_continuous(record, "min_headroom"),
        p_value_holm=(adjusted or {}).get(contrast.key),
    )
    if status != "reported":
        row["status_note"] = NOT_A_FINDING
    disclosure = record.get("disclosure")
    if disclosure:
        row["disclosure"] = disclosure
    again = record.get("computed_again")
    if again:
        row["computed_again"] = again
    paired = _paired_paths(record)
    if paired:
        row["paired_paths"] = paired
    return row


def _paired_paths(record: Mapping[str, object]) -> dict[str, object] | None:
    """The path counts of a comparison made on fewer paths than one of its cells holds,
    with the note that says so; None for every other comparison."""
    counts = [record.get(name) for name in ("n_paths", "base_paths", "other_paths")]
    if any(isinstance(c, bool) or not isinstance(c, int) for c in counts):
        return None
    n, base, other = (int(str(c)) for c in counts)
    if max(base, other) <= n:
        return None
    return {"n_paths": n, "base_paths": base, "other_paths": other, "note": FIRST_PATHS_NOTE}


def _group_contrasts(plan: StudyPlan, letter: str) -> tuple[Contrast, ...]:
    group = plan.find(letter)
    return () if group is None else group.design.contrasts


def headline_differences(sources: HeadlineSources) -> list[dict[str, object]]:
    """The paired policy differences in the headline cells."""
    headline = {point.key: label for label, point in HEADLINE_CELLS}
    rows = []
    for contrast in _group_contrasts(sources.plan, "C"):
        if contrast.factor is not Factor.POLICY:
            continue
        base = contrast.base
        key = (base.configuration, str(getattr(base.funding, "name", "")), base.covariance)
        if key not in headline or base.law != "student_t":
            continue
        row = _contrast_row(
            contrast, sources.contrasts.get(contrast.key), sources.adjusted_p_values
        )
        row["label"] = headline[key]
        rows.append(row)
    return rows


def _flat_counts(cells: Sequence[Cell], sources: HeadlineSources) -> dict[str, object]:
    failed = numerical = run = 0
    labels: Counter[str] = Counter()
    for cell in cells:
        label = _map(_map(sources.aggregates.get(cell.key)).get("flat_path_label"))
        if not label:
            continue
        run += 1
        flat = _map(label.get("flat"))
        failed += int(flat.get("failed") is True)
        numerical += int(flat.get("failed") is True and flat.get("numerical") is True)
        labels[str(label.get("label"))] += 1
    return {
        "points": len(cells),
        "points_run": run,
        "failing": failed,
        "failing_numerical": numerical,
        "failing_economic": failed - numerical,
        "labels": dict(sorted(labels.items())),
    }


def flat_path_section(sources: HeadlineSources) -> dict[str, object]:
    """Flat-path failure counts over the 192 lattice points (96 funding points at standby
    limits 0 and 5) by configuration and policy at the reference terms, and for each
    contract-term variant of the reference configuration."""
    group = sources.plan.find("A")
    cells = () if group is None else group.design.cells
    lattice = [c for c in cells if isinstance(c.funding, LatticePoint)]
    base: dict[tuple[str, str], list[Cell]] = {}
    variants: dict[tuple[str, str], list[Cell]] = {}
    for cell in lattice:
        if cell.terms.key == "reference" and cell.standby_limit in LATTICE_STANDBY_LIMITS:
            base.setdefault((cell.configuration, cell.policy), []).append(cell)
        elif cell.terms.key == "reference":
            name = f"standby_limit:{cell.standby_limit!r}"
            variants.setdefault((name, cell.policy), []).append(cell)
        else:
            variants.setdefault((cell.terms.key, cell.policy), []).append(cell)
    return {
        "by_configuration_and_policy": [
            {
                "configuration": cfg,
                "policy": policy,
                **_flat_counts(members, sources),
                **_disclosure(policy),
            }
            for (cfg, policy), members in sorted(base.items())
        ],
        "term_variants": [
            {
                "variant": variant,
                "policy": policy,
                **_flat_counts(members, sources),
                **_disclosure(policy),
            }
            for (variant, policy), members in sorted(variants.items())
        ],
        "note": "exact flat-market outcomes; no sampling error",
        "disclosure": FORECAST_DISCLOSURE,
    }


def _disclosure(policy: str) -> dict[str, object]:
    """The forecast disclosure of a row of the rolling-horizon policy; empty otherwise."""
    return {"disclosure": FORECAST_DISCLOSURE} if policy == OPTIMISED_POLICY else {}


def _point_name(sources: HeadlineSources, point: LatticePoint) -> str | None:
    for name, named in sources.named_points.items():
        if named == point:
            return name
    return None


def _severity_of(item: object) -> object:
    return _map(item).get("severity") if item else None


def _repetition(
    payload: Mapping[str, object], earlier: Mapping[str, object] | None
) -> dict[str, object]:
    """Whether a search was repeated with the full scan, why, and its earlier result."""
    if earlier is None:
        return {"repeated": False}
    block = _map(payload.get(SUPERSEDES))
    candidate = _map(earlier.get("candidate"))
    return {
        "repeated": True,
        "repetition_reason": block.get("reason"),
        "supersedes": block.get("record"),
        "earlier_outcome": earlier.get("outcome"),
        "earlier_statement": (
            UNCONVERGED_SEARCH_STATEMENT
            if search_unconverged(earlier)
            else earlier.get("statement")
        ),
        "earlier_severity": candidate.get("severity") if candidate else None,
        "earlier_numerical_scale": candidate.get("numerical_scale") if candidate else None,
        "earlier_least_severe_economic": _severity_of(earlier.get("least_severe_economic")),
        "earlier_method": _get(earlier, "method", "used"),
    }


def _search_row(
    work: SearchWork,
    payload: Mapping[str, object] | None,
    name: str | None,
    earlier: Mapping[str, object] | None = None,
) -> dict[str, object]:
    target = work.target
    row: dict[str, object] = {
        "search": target.key,
        "part": work.part,
        "configuration": target.configuration,
        "point": name,
        "standby_limit": target.standby_limit,
        "policy": target.policy,
        "ramp_days": target.ramp_days,
        "terms": target.terms.key,
        "directions": work.sobol,
    }
    row.update(_disclosure(target.policy))
    if payload is None:
        row["computed"] = False
        return row
    candidate = _map(payload.get("candidate"))
    binding = _map(candidate.get("binding"))
    economic = _map(payload.get("least_severe_economic"))
    economic_binding = _map(economic.get("binding"))
    resolution = _map(payload.get("resolution"))
    domain = _map(payload.get("domain"))
    unconverged = search_unconverged(payload)
    row.update(
        computed=True,
        outcome=payload.get("outcome"),
        converged=payload.get("converged"),
        severity=candidate.get("severity"),
        numerical_scale=candidate.get("numerical_scale") if candidate else None,
        binding_obligation=binding.get("obligation"),
        binding_counterparty=binding.get("counterparty"),
        binding_day=binding.get("day"),
        least_severe_economic=economic.get("severity") if economic else None,
        economic_binding_obligation=economic_binding.get("obligation"),
        economic_binding_counterparty=economic_binding.get("counterparty"),
        economic_binding_day=economic_binding.get("day"),
        statement=UNCONVERGED_SEARCH_STATEMENT if unconverged else payload.get("statement"),
        angular_resolution=resolution.get("angular"),
        overstatement_fraction=resolution.get("overstatement_fraction"),
        overstatement_bound=resolution.get("overstatement_bound"),
        radial_resolution=resolution.get("radial"),
        domain_radius=domain.get("radius"),
        domain=DOMAIN_NOTE,
        method=_get(payload, "method", "used"),
        fell_back=_get(payload, "method", "fell_back"),
        **_repetition(payload, earlier),
    )
    return row


def _across_points(values: Sequence[float]) -> dict[str, object]:
    found = sorted(values)
    middle = None
    if found:
        half = len(found) // 2
        middle = found[half] if len(found) % 2 else (found[half - 1] + found[half]) / 2.0
    return {
        "count": len(found),
        "smallest_across_points": found[0] if found else None,
        "median_across_points": middle,
        "largest_across_points": found[-1] if found else None,
    }


def _severity_summary(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Outcomes of the searches of a frontier, with the failures found split into those of
    numerical scale (unmet amount below 1e-6) and economically significant ones, and the
    least-severe shocks found summarised across lattice points over the converged results:
    over the economically significant candidates, and over each search's least-severe
    economically significant failure (whether or not its candidate is of numerical scale).
    The numerical-scale results that state no least-severe economically significant
    failure are counted, with how many of them are results of a full scan; the count does
    not say that no economically significant failure exists inside the domain."""
    computed = [r for r in rows if r.get("computed")]
    outcomes = Counter(str(r.get("outcome")) for r in computed)
    failing = [r for r in computed if r.get("outcome") == "failure_found"]
    numerical = [r for r in failing if r.get("numerical_scale") is True]
    economic = [r for r in failing if r.get("numerical_scale") is not True]
    converged = [r for r in failing if r.get("converged")]
    unstated = [r for r in numerical if r.get("least_severe_economic") is None]

    def severities(items: Sequence[Mapping[str, object]], name: str) -> list[float]:
        return [float(str(r[name])) for r in items if isinstance(r.get(name), int | float)]

    return {
        "points": len(rows),
        "computed": len(computed),
        "by_outcome": dict(sorted(outcomes.items())),
        "failures_found": {
            "economic": len(economic),
            "numerical_scale": len(numerical),
            "numerical_scale_without_economic_statement": len(unstated),
            "numerical_scale_without_economic_statement_full_scan": sum(
                1 for r in unstated if r.get("method") == SearchMethod.FULL_SCAN
            ),
            "numerical_scale_note": NO_ECONOMIC_STATEMENT_NOTE,
        },
        "unconverged": sum(1 for r in failing if not r.get("converged")),
        "least_severe_found": {
            "economic_candidates": _across_points(
                severities(
                    [r for r in converged if r.get("numerical_scale") is not True], "severity"
                )
            ),
            "numerical_scale_candidates": _across_points(
                severities([r for r in converged if r.get("numerical_scale") is True], "severity")
            ),
            "least_severe_economic": _across_points(severities(converged, "least_severe_economic")),
            "least_severe_note": CONVERGED_RESULTS_NOTE,
            "wording": (
                "statistics across lattice points of the least-severe failure found by each "
                "search at its stated resolution; none is a minimum"
            ),
        },
    }


def reverse_section(sources: HeadlineSources) -> dict[str, object]:
    """Least-severe shocks at the named points and the summary of the two lattice-wide
    frontiers from the current result of every search (a search repeated with the full
    scan by its repetition, with its earlier result beside it), the pooled audit as
    audited at the time with the repetitions beside it, and the searches repeated with the
    full scan with the non-monotonicity of failure they measure."""
    named: list[dict[str, object]] = []
    frontier: dict[str, list[dict[str, object]]] = {p: [] for p in FRONTIER_POLICIES}
    for work in sources.plan.searches():
        target = work.target
        name = _point_name(sources, target.funding)
        row = _search_row(
            work, sources.searches.get(work.key), name, sources.superseded.get(work.key)
        )
        if work.part in ("named", "one_day", "optimised"):
            named.append(row)
        if (
            target.configuration == FRONTIER_CONFIGURATION
            and target.ramp_days == FRONTIER_RAMP
            and target.policy in FRONTIER_POLICIES
            and target.terms.key == "reference"
            and work.part in ("frontier", "named")
        ):
            frontier[target.policy].append(row)
    computed = [_map(p) for p in sources.searches.values()]
    audited = [_map(sources.superseded.get(k, p)) for k, p in sources.searches.items()]
    repetition = _map(sources.audit.get("repetition"))
    return {
        "named_points": named,
        "domain": DOMAIN_NOTE,
        "disclosure": FORECAST_DISCLOSURE,
        "frontiers": {policy: _severity_summary(rows) for policy, rows in frontier.items()},
        "results": CURRENT_RESULTS_NOTE,
        "pooled_audit": dict(sources.audit),
        "fell_back": sum(1 for p in audited if _get(p, "method", "fell_back") is True),
        "repeated_with_full_scan": len(sources.superseded),
        "repeated_searches": _list(repetition.get("searches")),
        "non_monotonicity": {
            "by_lattice_point_class": _list(repetition.get("non_monotonicity")),
            "note": repetition.get("note"),
        },
        "unconverged": sum(1 for p in computed if search_unconverged(p)),
        "outcomes": dict(sorted(Counter(str(p.get("outcome")) for p in computed).items())),
        "wording": (
            "a least-severe failure found by this search at the stated resolution; never a "
            "minimum or a guarantee"
        ),
    }


def terms_section(sources: HeadlineSources) -> dict[str, object]:
    """Contract-term effects with their escalation status, and the changes of the
    least-severe shock of the term variants."""
    rows = []
    for contrast in _group_contrasts(sources.plan, "D"):
        row = _contrast_row(
            contrast, sources.contrasts.get(contrast.key), sources.adjusted_p_values
        )
        other = contrast.other
        row.update(
            factor=str(contrast.factor),
            variant=other.terms.key,
            standby_limit=other.standby_limit,
            funding=str(getattr(other.funding, "name", other.funding)),
            configuration=other.configuration,
            covariance=other.covariance,
            escalated_to_every_path=bool(sources.escalated.get(other.key, False)),
        )
        rows.append(row)
    again = []
    group = sources.plan.find("D")
    for cell in () if group is None else group.design.cells:
        found = _map(sources.aggregates.get(cell.key)).get("computed_again")
        if isinstance(found, Mapping):
            again.append(
                {
                    "cell": cell.key,
                    "variant": cell.terms.key,
                    "standby_limit": cell.standby_limit,
                    "funding": str(getattr(cell.funding, "name", cell.funding)),
                    "configuration": cell.configuration,
                    "covariance": cell.covariance,
                    "policy": cell.policy,
                    **found,
                }
            )
    return {
        "contrasts": rows,
        "cells_computed_again": again,
        "not_verified": [r["contrast"] for r in rows if r.get("computed") and not r["finding"]],
        "least_severe_shock_changes": [dict(c) for c in sources.severity_changes],
        "direction_set": TERM_DIRECTION_SET_NOTE,
    }


def tail_law_section(sources: HeadlineSources) -> list[dict[str, object]]:
    """Gaussian against Student-t innovations on the same paths."""
    rows = []
    for contrast in _group_contrasts(sources.plan, "E"):
        row = _contrast_row(
            contrast, sources.contrasts.get(contrast.key), sources.adjusted_p_values
        )
        row.update(
            base_law=contrast.base.law,
            other_law=contrast.other.law,
            configuration=contrast.base.configuration,
            funding=str(getattr(contrast.base.funding, "name", contrast.base.funding)),
            covariance=contrast.base.covariance,
            paths=_get(sources.contrasts.get(contrast.key), "n_paths"),
        )
        rows.append(row)
    for contrast in sources.gaussian_policy:
        row = _contrast_row(
            contrast, sources.contrasts.get(contrast.key), sources.adjusted_p_values
        )
        row.update(
            base_law=contrast.base.law,
            other_law=contrast.other.law,
            configuration=contrast.base.configuration,
            funding=str(getattr(contrast.base.funding, "name", contrast.base.funding)),
            covariance=contrast.base.covariance,
            paths=_get(sources.contrasts.get(contrast.key), "n_paths"),
            comparison=GAUSSIAN_POLICY_NOTE,
        )
        rows.append(row)
    return rows


def _effects(record: Mapping[str, object], group: str) -> list[dict[str, object]]:
    out = []
    for decomposition in _list(record.get(group)):
        item = _map(decomposition)
        out.append(
            {
                "outcome": item.get("outcome"),
                "scale": item.get("scale"),
                "parameterisation": item.get("parameterisation"),
                "cell_values": item.get("cell_values"),
                "cell_events": item.get("cell_events"),
                "effects": [
                    {
                        "name": _map(e).get("name"),
                        "estimate": _map(e).get("estimate"),
                        "lower": _map(e).get("lower"),
                        "upper": _map(e).get("upper"),
                        "precision": precision_of(_map(e)),
                    }
                    for e in _list(item.get("effects"))
                ],
            }
        )
    return out


def interaction_section(sources: HeadlineSources) -> dict[str, object]:
    """The interaction decompositions and the liquidity effect of a default, with what the
    path counts of the close-out figures count."""
    decompositions = []
    for record in sources.interactions:
        decompositions.append(
            {
                "policy": record.get("policy"),
                "beta": record.get("beta"),
                "paths": record.get("n_paths"),
                "events": record.get("events"),
                "economic_events": record.get("economic_events"),
                "numerical_events": record.get("numerical_events"),
                "effective_sample_size": record.get("effective_sample_size"),
                "failure_risk_difference": _effects(record, "risk_difference"),
                "min_headroom": _effects(record, "headroom"),
                "log_odds": _effects(record, "log_odds") or record.get("log_odds_reason"),
            }
        )
    effects = []
    for contrast in _group_contrasts(sources.plan, "F"):
        row = _contrast_row(
            contrast, sources.contrasts.get(contrast.key), sources.adjusted_p_values
        )
        forced = contrast.other
        close_out = _get(sources.aggregates.get(forced.key), "conditional", "close_out")
        row.update(
            beta=forced.default.beta,
            dealer=forced.default.dealer,
            funding=str(getattr(forced.funding, "name", forced.funding)),
            covariance=forced.covariance,
            trapped_collateral=_weighted(_get(close_out, "trapped_collateral")),
            cash_payable_at_close_out=_weighted(_get(close_out, "payable")),
            close_out_in_horizon_share=_weighted(_get(close_out, "in_horizon_share")),
        )
        effects.append(row)
    return {
        "decompositions": decompositions,
        "default_effects": effects,
        "close_out_counts": CLOSE_OUT_COUNTS_NOTE,
    }


def _weighted(value: object) -> dict[str, object] | None:
    item = _map(value)
    if not item:
        return None
    return {
        "estimate": item.get("estimate"),
        "lower": item.get("lower"),
        "upper": item.get("upper"),
        "n_paths": item.get("n_paths"),
        "events": item.get("events"),
        "effective_sample_size": item.get("effective_sample_size"),
        "computational": item.get("computational"),
        "not_defined": item.get("not_defined"),
        "precision": precision_of(item),
    }


def optimised_section(sources: HeadlineSources) -> list[dict[str, object]]:
    """The optimised policy against the rule policies, with the bound for the unsampled
    remainder and the forecast-treatment disclosure."""
    rows = []
    for contrast in _group_contrasts(sources.plan, "G"):
        record = sources.contrasts.get(contrast.key)
        row = _contrast_row(contrast, record, sources.adjusted_p_values)
        other = contrast.other
        row.update(
            factor=str(contrast.factor),
            configuration=other.configuration,
            funding=str(getattr(other.funding, "name", other.funding)),
            covariance=other.covariance,
            sensitivity=other.sensitivity.key,
            terminal_liquidity_gross=None
            if record is None
            else _continuous(record, "terminal_free_cash"),
            terminal_liquidity_net=None
            if record is None
            else _continuous(record, "terminal_free_cash_net"),
            total_cost=None if record is None else _continuous(record, "total_cost"),
            design=None if record is None else record.get("design"),
            note=None if record is None else record.get("note"),
        )
        rows.append(row)
    return rows


def _claims(register: Mapping[str, object]) -> list[Mapping[str, object]]:
    return [_map(c) for c in _list(register.get("claims"))]


def sizing_section(sources: HeadlineSources) -> dict[str, object]:
    """The sizing model against the engine for every computed cell, and which earlier
    sizing figures are replaced and which withdrawn."""
    cells = []
    replaced = []
    withdrawn = []
    for claim in _claims(sources.register):
        if claim.get("quantity") != "sizing_comparison":
            continue
        subject = str(claim.get("subject"))
        value = _map(claim.get("value"))
        if subject.startswith("sizing|cell/"):
            cells.append({"subject": subject, "status": claim.get("status"), **value})
        elif claim.get("status") == "not_computed":
            withdrawn.append({"figure": subject, "reason": claim.get("reason")})
        else:
            replaced.append({"figure": subject, **value})
    return {"cells": cells, "figures_replaced": replaced, "figures_withdrawn": withdrawn}


def convergence_section(sources: HeadlineSources) -> dict[str, object]:
    """The convergence checks with their counts."""
    records = [dict(r) for r in sources.convergence]
    return {
        "records": records,
        "checks": len(records),
        "eligible": sum(1 for r in records if r.get("eligible")),
        "passed": sum(1 for r in records if r.get("eligible") and r.get("passed")),
        "not_passed": sum(1 for r in records if r.get("eligible") and not r.get("passed")),
        "below_event_floor": sum(1 for r in records if not r.get("eligible")),
    }


_VERDICTS: Final = ("target_met", "target_met_with_remainder")


def _verdicts(value: Mapping[str, object]) -> list[bool]:
    """The target verdicts a figure carries itself: its own flags and its precision's."""
    flags = [value.get(name) for name in _VERDICTS]
    flags.append(_map(value.get("precision")).get("target_met"))
    return [f for f in flags if isinstance(f, bool)]


def _target_flags(value: object, found: list[bool]) -> None:
    """One verdict per figure: a mapping carrying a verdict is one figure, met only when
    every verdict it carries is met (a paired figure repeats its verdict beside its
    precision, and a sampled figure adds the verdict with the remainder bound); the search
    goes no deeper inside a figure."""
    if isinstance(value, Mapping):
        flags = _verdicts(value)
        if flags:
            found.append(all(flags))
            return
        for item in value.values():
            _target_flags(item, found)
    elif isinstance(value, list | tuple):
        for item in value:
            _target_flags(item, found)


def precision_section(sources: HeadlineSources) -> dict[str, object]:
    """Counts of precision targets met and not met in the register, by quantity, one
    verdict per figure carrying a target: a figure is met only when the half-width meets
    its target and, for a sampled figure with a bound on its unsampled remainder, the
    half-width plus that bound does too."""
    by_quantity: dict[str, dict[str, int]] = {}
    exposure = {"met": 0, "not_met": 0}
    for claim in _claims(sources.register):
        if claim.get("quantity") == "exposure":
            for level in _list(_map(claim.get("value")).get("potential_future_exposure")):
                days, missed = _map(level).get("days"), _map(level).get("days_target_not_met")
                if isinstance(days, int) and isinstance(missed, int):
                    exposure["met"] += days - missed
                    exposure["not_met"] += missed
            continue
        flags: list[bool] = []
        _target_flags(claim.get("value"), flags)
        if not flags:
            continue
        counts = by_quantity.setdefault(
            str(claim.get("quantity")), {"met": 0, "not_met": 0, "not_verified": 0}
        )
        if claim.get("status") == NOT_VERIFIED:
            counts["not_verified"] += len(flags)
            continue
        counts["met"] += sum(1 for f in flags if f)
        counts["not_met"] += sum(1 for f in flags if not f)
    return {
        "by_quantity": dict(sorted(by_quantity.items())),
        "met": sum(c["met"] for c in by_quantity.values()),
        "not_met": sum(c["not_met"] for c in by_quantity.values()),
        "not_verified": sum(c["not_verified"] for c in by_quantity.values()),
        "not_verified_note": NOT_VERIFIED_TARGETS,
        "exposure_profile_days": exposure,
        "note": (
            "incidences carry no half-width target and are reported with the half-width "
            "achieved; paired differences and expected credit losses carry theirs, counted "
            "once per figure (a sampled figure with a bound on its unsampled remainder is "
            "met only when the half-width plus that bound meets the target); potential "
            "future exposures carry theirs per profile and day"
        ),
    }


def unconverged_section(sources: HeadlineSources) -> dict[str, object]:
    """The searches whose current result found a failure that its final verification did
    not confirm as the least severe found, counted over current results only."""
    keys = sorted(
        str(p.get("target")) for p in sources.searches.values() if search_unconverged(_map(p))
    )
    return {
        "current_results": len(keys),
        "searches": keys,
        "statement": UNCONVERGED_SEARCH_STATEMENT,
        "counted_over": ("the current result of every search; a superseded result is not counted"),
    }


def register_section(sources: HeadlineSources) -> dict[str, object]:
    """Counts of register entries computed and not computed, the latter by reason."""
    statuses: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for claim in _claims(sources.register):
        status = str(claim.get("status"))
        statuses[status] += 1
        if status in ("not_computed", "not_applicable"):
            reasons[f"{status}: {claim.get('reason')}"] += 1
    return {
        "entries": sum(statuses.values()),
        "by_status": dict(sorted(statuses.items())),
        "not_computed_by_reason": [
            {"reason": reason, "entries": count} for reason, count in sorted(reasons.items())
        ],
        "coverage": sources.register.get("coverage"),
    }


def computational_section(sources: HeadlineSources) -> list[dict[str, object]]:
    """Paths with a computational status, by design group."""
    rows = []
    for group in sources.plan.groups:
        cells = group.design.cells
        if not cells:
            continue
        paths = computational = 0
        stored = 0
        for cell in cells:
            aggregate = sources.aggregates.get(cell.key)
            if aggregate is None:
                continue
            stored += 1
            counts = _map(aggregate.get("counts"))
            paths += int(str(counts.get("paths", 0)))
            computational += int(str(counts.get("computational", 0)))
        rows.append(
            {
                "group": group.letter,
                "id": group.design.id,
                "cells": len(cells),
                "cells_with_results": stored,
                "paths": paths,
                "computational_paths": computational,
            }
        )
    return rows


def optimiser_section(sources: HeadlineSources) -> dict[str, object]:
    """Properties of the rolling-horizon policy over every stored path it ran, with the
    forecast disclosure."""
    return {**dict(sources.optimiser), "disclosure": FORECAST_DISCLOSURE}


def calibration_section(sources: HeadlineSources) -> dict[str, object]:
    """The calibration spread of the default effects, as computed."""
    return dict(sources.calibration)


def headline_record(sources: HeadlineSources) -> dict[str, object]:
    """The headline record of the study."""
    return {
        "conditioning": CONDITIONING,
        "numerical_scale": NUMERICAL_NOTE,
        "headline_cells": [
            {"label": label, **_point_record(point)} for label, point in HEADLINE_CELLS
        ],
        "named_points": list(NAMED_LATTICE_POINTS),
        "resilience": resilience_section(sources),
        "headline_policy_differences": headline_differences(sources),
        "flat_path_failures": flat_path_section(sources),
        "least_severe_shock": reverse_section(sources),
        "unconverged_searches": unconverged_section(sources),
        "contract_terms": terms_section(sources),
        "tail_law": tail_law_section(sources),
        "interaction": interaction_section(sources),
        "optimised_policy": optimised_section(sources),
        "optimiser_properties": optimiser_section(sources),
        "sizing": sizing_section(sources),
        "convergence": convergence_section(sources),
        "calibration_spread": calibration_section(sources),
        "precision_targets": precision_section(sources),
        "register": register_section(sources),
        "computational_paths": computational_section(sources),
    }


__all__ = [
    "CONDITIONING",
    "HEADLINE_KIND",
    "HEADLINE_SCHEMA_VERSION",
    "HeadlineSources",
    "headline_record",
    "precision_of",
    "proportion",
]
