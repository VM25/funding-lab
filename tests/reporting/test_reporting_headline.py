"""The headline record, assembled from constructed results."""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from marginbound.reporting import headline as headline_module
from marginbound.reporting.disclosure import UNCONVERGED_SEARCH_STATEMENT
from marginbound.reporting.estimate import cell_aggregate, flat_path_label
from marginbound.reporting.headline import (
    CONDITIONING,
    HeadlineSources,
    flat_path_section,
    headline_record,
    precision_section,
    register_section,
    resilience_section,
)
from marginbound.reporting.paired import FORECAST_DISCLOSURE
from marginbound.stress.cells import (
    REFERENCE_CONFIGURATION,
    Cell,
    Contrast,
    Factor,
    LatticePoint,
    MarketShock,
)
from marginbound.stress.design import HEADLINE, RESILIENCE_POINTS, RESILIENCE_POLICIES
from marginbound.stress.study import StudyPlan
from marginbound.stress.summary import SummaryArray, empty_summary


def _rows(n: int, failures: int) -> SummaryArray:
    a = empty_summary(n)
    a["path_id"] = np.arange(n)
    a["survival_days"] = 30
    a["censored"] = 1
    for name in ("failure_amount", "unmet_amount", "nav_at_failure", "default_weight"):
        a[name] = math.nan
    a["min_headroom"] = np.linspace(1.0, 20.0, n)
    a["nav_horizon"] = 101.0
    a["terminal_free_cash"] = 10.0
    a["terminal_free_cash_net"] = 9.0
    a["numerical_unmet"] = -1
    for i in range(failures):
        a["status"][i] = 1
        a["survival_days"][i] = 10
        a["censored"][i] = 0
        a["failure_day"][i] = 10
        a["failure_class"][i] = 1
        a["failure_counterparty"][i] = 1
        a["failure_position"][i] = 9
        a["unmet_amount"][i] = 0.5 if i else 1e-8
        a["numerical_unmet"][i] = 0 if i else 1
        a["nav_at_failure"][i] = 60.0
        a["min_headroom"][i] = -0.5
        a["terminal_free_cash"][i] = math.nan
        a["terminal_free_cash_net"][i] = math.nan
    return a


def _flat(
    point: LatticePoint, standby: float, policy: str, fail: bool
) -> tuple[Cell, dict[str, object]]:
    cell = Cell(REFERENCE_CONFIGURATION, point, standby, policy, shock=MarketShock.flat())
    rows = _rows(1, 1 if fail else 0)
    rows["path_id"] = -1
    label = flat_path_label(cell, rows)
    return cell, {"flat_path_label": label.as_record()}


def _plan(flat: tuple[Cell, ...]) -> StudyPlan:
    groups = [SimpleNamespace(letter="A", design=SimpleNamespace(id="flat", cells=flat))]
    return cast(
        StudyPlan,
        SimpleNamespace(
            groups=groups,
            find=lambda letter: groups[0] if letter == "A" else None,
            searches=lambda: (),
        ),
    )


def _sources(
    aggregates: Mapping[str, Mapping[str, object]],
    plan: StudyPlan,
    register: Mapping[str, object] | None = None,
) -> HeadlineSources:
    return HeadlineSources(
        plan=plan,
        aggregates=aggregates,
        contrasts={},
        searches={},
        escalated={},
        audit={"audit": {"directions": 8, "violations": 0}},
        severity_changes=(),
        interactions=(),
        restatement={},
        convergence=({"eligible": True, "passed": True}, {"eligible": False}),
        register=register or {"claims": [], "coverage": {}},
    )


def test_resilience_and_flat_sections() -> None:
    h1 = HEADLINE["H1"]
    cell = h1.cell("waterfall")
    aggregate = cell_aggregate(cell, _rows(200, 3), opening_nav=100.0)
    first = LatticePoint(0.5, 0.07, 0.0, True, 1.0)
    second = LatticePoint(1.0, 0.05, 1.0, True, 1.0)
    cells = [
        _flat(first, 0.0, "waterfall", True),
        _flat(second, 5.0, "waterfall", False),
        _flat(first, 10.0, "waterfall", False),
    ]
    aggregates = {cell.key: aggregate, **{c.key: a for c, a in cells}}
    sources = _sources(aggregates, _plan(tuple(c for c, _ in cells)))
    rows = resilience_section(sources)
    assert len(rows) == len(RESILIENCE_POINTS) * len(RESILIENCE_POLICIES)
    row = next(r for r in rows if r["cell"] == cell.key)
    assert row["label"] == "H1" and row["computed"] is True
    incidence = row["failure_incidence"]
    assert isinstance(incidence, dict)
    assert incidence["events"] == 3 and incidence["trials"] == 200
    numerical = row["numerical_failures"]
    economic = row["economic_failures"]
    assert isinstance(numerical, dict) and isinstance(economic, dict)
    assert numerical["events"] == 1 and economic["events"] == 2
    liquidity = row["terminal_liquidity"]
    assert isinstance(liquidity, dict)
    gross, net = liquidity["gross"], liquidity["net_of_last_day_financing"]
    assert isinstance(gross, dict) and isinstance(net, dict)
    assert gross["mean"] == 10.0 and net["mean"] == 9.0
    headroom = row["min_headroom_q05"]
    assert isinstance(headroom, dict) and headroom["level"] == 0.05
    assert sum(1 for r in rows if not r["computed"]) == len(rows) - 1
    flat = flat_path_section(sources)
    bases = flat["by_configuration_and_policy"]
    variants = flat["term_variants"]
    assert isinstance(bases, list) and isinstance(variants, list)
    (base,) = bases
    assert base["points"] == 2 and base["failing"] == 1 and base["failing_numerical"] == 1
    (variant,) = variants
    assert variant["variant"] == "standby_limit:10.0" and variant["failing"] == 0


def test_precision_and_register_counts() -> None:
    register = {
        "claims": [
            {
                "quantity": "policy_difference",
                "status": "reported",
                "value": {"binary": [{"target_met": True}, {"target_met": False}]},
            },
            {
                "quantity": "contract_term_effect",
                "status": "reported",
                "value": {"target_met_with_remainder": True, "precision": {"target_met": None}},
            },
            {"quantity": "exposure", "status": "not_computed", "value": None, "reason": "r"},
            {"quantity": "calibration_spread", "status": "not_applicable", "reason": "n"},
        ],
        "coverage": {"exposure": {"not_computed": 1}},
    }
    sources = _sources({}, _plan(()), register)
    precision = precision_section(sources)
    assert precision["met"] == 2 and precision["not_met"] == 1
    assert precision["by_quantity"] == {
        "contract_term_effect": {"met": 1, "not_met": 0, "not_verified": 0},
        "policy_difference": {"met": 1, "not_met": 1, "not_verified": 0},
    }
    counts = register_section(sources)
    assert counts["entries"] == 4
    assert counts["by_status"] == {"not_applicable": 1, "not_computed": 1, "reported": 2}
    assert counts["not_computed_by_reason"] == [
        {"reason": "not_applicable: n", "entries": 1},
        {"reason": "not_computed: r", "entries": 1},
    ]
    record = headline_record(sources)
    assert record["conditioning"] == CONDITIONING
    convergence = record["convergence"]
    assert isinstance(convergence, dict)
    assert convergence["passed"] == 1 and convergence["below_event_floor"] == 1


def test_a_figure_carrying_repeated_verdicts_is_counted_once() -> None:
    register = {
        "claims": [
            {
                "quantity": "policy_difference",
                "status": "reported",
                "value": {
                    "binary": [
                        {"target_met": True, "precision": {"target_met": True}},
                        {"target_met": False, "precision": {"target_met": False}},
                    ]
                },
            },
            {
                "quantity": "policy_difference",
                "status": "reported",
                "value": {
                    "binary": [
                        {
                            "precision": {"target_met": True},
                            "target_met_with_remainder": False,
                            "strata": [{"target_met": True}],
                        }
                    ]
                },
            },
            {
                "quantity": "expected_credit_loss",
                "status": "reported",
                "value": {"target_met": True},
            },
        ],
        "coverage": {},
    }
    precision = precision_section(_sources({}, _plan(()), register))
    assert precision["by_quantity"] == {
        "expected_credit_loss": {"met": 1, "not_met": 0, "not_verified": 0},
        "policy_difference": {"met": 1, "not_met": 2, "not_verified": 0},
    }
    assert precision["met"] == 2 and precision["not_met"] == 2


def test_a_figure_not_verified_is_counted_apart_from_the_targets_met() -> None:
    register = {
        "claims": [
            {
                "quantity": "contract_term_effect",
                "status": "reported",
                "value": {"binary": [{"target_met": True}]},
            },
            {
                "quantity": "contract_term_effect",
                "status": "NOT VERIFIED",
                "value": {
                    "binary": [{"target_met": True}, {"target_met": True}, {"target_met": False}]
                },
            },
        ],
        "coverage": {},
    }
    precision = precision_section(_sources({}, _plan(()), register))
    assert precision["by_quantity"] == {
        "contract_term_effect": {"met": 1, "not_met": 0, "not_verified": 3}
    }
    assert precision["met"] == 1 and precision["not_met"] == 0
    assert precision["not_verified"] == 3
    assert "NOT VERIFIED" in str(precision["not_verified_note"])


def _search(outcome: str, severity: float | None, **extra: object) -> dict[str, object]:
    candidate = None
    if severity is not None:
        candidate = {
            "severity": severity,
            "numerical_scale": extra.pop("numerical_scale", False),
            "binding": {"obligation": "incremental_borrowing", "counterparty": "repo_lender"},
        }
    return {
        "outcome": outcome,
        "converged": extra.pop("converged", True),
        "candidate": candidate,
        "least_severe_economic": extra.pop("economic", None),
        "statement": "least-severe failure found by this search at the stated resolution",
        "resolution": {"angular": 0.38, "radial": 0.01},
        "domain": {"radius": 8.0},
        "method": {"fell_back": False},
        **extra,
    }


def test_frontier_summary_splits_numerical_scale_failures() -> None:
    rows = [
        {"computed": True, **_search("failure_found", 0.1957, numerical_scale=True)},
        {
            "computed": True,
            **_search(
                "failure_found",
                0.1979,
                numerical_scale=True,
                economic={"severity": 0.8265, "binding": {}},
            ),
        },
        {"computed": True, **_search("failure_found", 3.2)},
        {"computed": True, **_search("failure_found", 0.5, converged=False)},
        {"computed": True, **_search("no_failure_found", None)},
    ]
    for row in rows:
        candidate = row.get("candidate")
        if isinstance(candidate, dict):
            row["severity"] = candidate["severity"]
            row["numerical_scale"] = candidate["numerical_scale"]
        economic = row.get("least_severe_economic")
        row["least_severe_economic"] = (
            economic.get("severity") if isinstance(economic, dict) else None
        )
    summary = headline_module._severity_summary(rows)
    assert summary["failures_found"] == {
        "economic": 2,
        "numerical_scale": 2,
        "numerical_scale_without_economic_failure": 1,
    }
    found = summary["least_severe_found"]
    assert isinstance(found, dict)
    assert found["economic_candidates"] == {
        "count": 1,
        "smallest_across_points": 3.2,
        "median_across_points": 3.2,
        "largest_across_points": 3.2,
    }
    assert found["numerical_scale_candidates"]["smallest_across_points"] == 0.1957
    assert found["least_severe_economic"]["smallest_across_points"] == 0.8265
    assert "minimum" not in str(sorted(found["economic_candidates"]))


def test_search_rows_state_unconverged_results_and_the_disclosure() -> None:
    from marginbound.stress.cells import ReverseTarget

    target = ReverseTarget(
        "lev64-cash10", LatticePoint(0.0, 0.1, 0.0, False, 1.5), 5.0, "rolling_horizon", 5
    )
    work = cast(Any, SimpleNamespace(target=target, part="optimised", sobol=256))
    payload = _search(
        "failure_found",
        0.01716,
        converged=False,
        numerical_scale=False,
        economic={"severity": 0.01716, "binding": {"obligation": "variation_margin"}},
    )
    row = headline_module._search_row(work, payload, "severe")
    assert row["statement"] == UNCONVERGED_SEARCH_STATEMENT
    assert "stored_statement" not in row
    assert str(payload["statement"]) not in str(row)
    assert row["numerical_scale"] is False and row["least_severe_economic"] == 0.01716
    assert row["economic_binding_obligation"] == "variation_margin"
    assert row["disclosure"] == FORECAST_DISCLOSURE
    assert row["domain_radius"] == 8.0 and "pooled_audit" in str(row["domain"])


def test_the_least_severe_shock_reports_current_results_and_repetitions() -> None:
    from marginbound.stress.cells import ReverseTarget

    def work(standby: float, policy: str = "waterfall") -> SimpleNamespace:
        target = ReverseTarget(
            "lev14-cash10", LatticePoint(0.0, 0.05, 1.0, True, 1.0), standby, policy, 5
        )
        return SimpleNamespace(target=target, part="frontier", sobol=256, key=target.key)

    repeated, fell_back = work(5.0), work(0.0)
    earlier = _search("no_failure_found", None, method={"fell_back": False, "used": "x"})
    current = _search(
        "failure_found",
        0.1979,
        numerical_scale=True,
        method={"fell_back": False, "used": "full_scan"},
        supersedes={"record": "reverse/abc", "reason": "repeated with the full scan"},
    )
    fallback = _search("failure_found", 0.1957, numerical_scale=True, method={"fell_back": True})
    repetition = {"searches": [{"target": repeated.key}], "non_monotonicity": [{"x": 1}]}
    plan = cast(
        StudyPlan,
        SimpleNamespace(groups=[], find=lambda _: None, searches=lambda: (repeated, fell_back)),
    )
    sources = HeadlineSources(
        plan=plan,
        aggregates={},
        contrasts={},
        searches={repeated.key: current, fell_back.key: fallback},
        superseded={repeated.key: earlier},
        escalated={},
        audit={"audit": {"searches": 2}, "repetition": repetition},
        severity_changes=(),
        interactions=(),
        restatement={},
        convergence=(),
        register={"claims": [], "coverage": {}},
    )
    section = headline_module.reverse_section(sources)
    waterfall = section["frontiers"]["waterfall"]  # type: ignore[index]
    assert waterfall["by_outcome"] == {"failure_found": 2}
    assert waterfall["failures_found"]["numerical_scale"] == 2
    assert section["fell_back"] == 1 and section["repeated_with_full_scan"] == 1
    assert section["repeated_searches"] == [{"target": repeated.key}]
    assert section["non_monotonicity"]["by_lattice_point_class"] == [{"x": 1}]  # type: ignore[index]
    assert section["pooled_audit"] == {"audit": {"searches": 2}, "repetition": repetition}
    row = headline_module._search_row(cast(Any, repeated), current, None, earlier)
    assert row["repeated"] is True and row["earlier_outcome"] == "no_failure_found"
    assert row["earlier_severity"] is None and row["severity"] == 0.1979
    assert row["repetition_reason"] == "repeated with the full scan"
    assert row["supersedes"] == "reverse/abc" and row["method"] == "full_scan"
    plain = headline_module._search_row(cast(Any, fell_back), fallback, None)
    assert plain["repeated"] is False


def test_a_contrast_not_verified_is_flagged_and_carries_its_bounds() -> None:
    base = HEADLINE["H2"].cell("waterfall")
    other = base.but(standby_limit=0.0)
    contrast = Contrast(Factor.STANDBY_LIMIT, base, other)
    record = {
        "status": "NOT VERIFIED",
        "computational": {"base": 0, "other": 9, "paths": 8000},
        "binary": [
            {
                "outcome": "failure",
                "n_pairs": 7991,
                "excluded": 9,
                "difference": -0.0433,
                "bound_low": -0.044375,
                "bound_high": -0.04325,
                "target_met": True,
                "precision": {"target_met": True},
            }
        ],
        "continuous": [],
    }
    row = headline_module._contrast_row(contrast, record, {contrast.key: 0.01})
    assert row["status"] == "NOT VERIFIED" and row["finding"] is False
    assert row["status_note"] == headline_module.NOT_A_FINDING
    assert row["p_value_holm"] == 0.01
    failure = row["failure"]
    assert isinstance(failure, dict)
    assert (failure["excluded"], failure["bound_low"], failure["bound_high"]) == (
        9,
        -0.044375,
        -0.04325,
    )
    reported = headline_module._contrast_row(contrast, dict(record, status="reported"))
    assert reported["finding"] is True and "status_note" not in reported


def test_flat_rows_of_the_rolling_horizon_policy_carry_the_disclosure() -> None:
    point = LatticePoint(0.5, 0.07, 0.0, True, 1.0)
    cells = [_flat(point, 0.0, "rolling_horizon", True), _flat(point, 0.0, "waterfall", True)]
    sources = _sources({c.key: a for c, a in cells}, _plan(tuple(c for c, _ in cells)))
    flat = flat_path_section(sources)
    rows = flat["by_configuration_and_policy"]
    assert isinstance(rows, list)
    by_policy = {r["policy"]: r for r in rows}
    assert by_policy["rolling_horizon"]["disclosure"] == FORECAST_DISCLOSURE
    assert "disclosure" not in by_policy["waterfall"]
