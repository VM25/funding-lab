"""Pieces of the results build that read stored records alone: the severity changes of the
contract-term variants, the concentration of the search audit and the properties of the
rolling-horizon policy."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pytest

from marginbound.reporting.paired import FORECAST_DISCLOSURE
from marginbound.reporting.results import (
    REASON_CORRECTIONS,
    audit_concentration,
    compared_severities,
    optimiser_counts,
    term_changes,
)
from marginbound.stress.cells import (
    REFERENCE_CONFIGURATION,
    LatticePoint,
    MarketShock,
    term_variants,
)
from marginbound.stress.study import RECOVERY_NOT_RUN, SearchWork
from marginbound.stress.summary import empty_summary

TIGHTENED = LatticePoint(0.5, 0.07, 0.0, True, 1.0)


def _payload(
    key: str,
    outcome: str,
    severity: float | None,
    *,
    violating: tuple[int, ...] = (),
    funding: str = "lattice:rho=0.0:h=0.1:k=1.0:renew=1:m=1.0",
    standby: float = 5.0,
) -> dict[str, object]:
    return {
        "target": key,
        "status": "computed",
        "outcome": outcome,
        "configuration": REFERENCE_CONFIGURATION,
        "policy": "waterfall",
        "ramp_days": 5,
        "funding": funding,
        "standby_limit": standby,
        "directions": {"set": "sobol256_axes_diagonals"},
        "verification": {"status": "converged" if severity is not None else "not_applicable"},
        "candidate": None if severity is None else {"severity": severity},
        "resolution": {"radial": 0.01, "overstatement_bound": None},
        "domain": {"radius": 8.0},
        "audit": {
            "counts": {
                "searches": 1,
                "directions": 8,
                "violations": len(violating),
                "searches_with_violation": int(bool(violating)),
            },
            "violating": list(violating),
        },
        "method": {"fell_back": bool(violating)},
    }


def _work(standby: float, part: str, terms_index: int | None = None) -> SearchWork:
    from marginbound.stress.cells import REFERENCE_TERMS, ReverseTarget

    terms = REFERENCE_TERMS if terms_index is None else term_variants()[terms_index]
    target = ReverseTarget(REFERENCE_CONFIGURATION, TIGHTENED, standby, "waterfall", 5, terms)
    return SearchWork(target, 1024, part, (), target.cell(MarketShock.flat()))


def test_term_changes_include_the_standby_limits_searched_at_the_named_points() -> None:
    reference, standby_zero = _work(5.0, "named"), _work(0.0, "named")
    variant_index = next(i for i, t in enumerate(term_variants()) if not t.is_reference)
    variant = _work(5.0, "terms", variant_index)
    standby_ten = _work(10.0, "terms")
    payloads = {
        reference.key: _payload(reference.key, "no_failure_found", None),
        standby_zero.key: _payload(standby_zero.key, "failure_found", 4.9375),
        variant.key: _payload(variant.key, "failure_found", 6.0),
        standby_ten.key: _payload(standby_ten.key, "no_failure_found", None),
    }
    changes = term_changes([reference, standby_zero, variant, standby_ten], payloads)
    assert [(c.base, c.other) for c in changes] == [
        (reference.key, variant.key),
        (reference.key, standby_ten.key),
        (reference.key, standby_zero.key),
    ]
    zero = changes[-1]
    assert zero.difference is None and zero.direction == "decrease"
    assert zero.bound == pytest.approx(8.0 - 4.9375)
    assert term_changes([standby_zero, reference], payloads) == []


def test_audit_concentration_by_family_and_point_class() -> None:
    payloads = [
        _payload("a", "failure_found", 0.1957, violating=(249,)),
        _payload("b", "no_failure_found", None),
        _payload(
            "c", "no_failure_found", None, funding="lattice:rho=1.0:h=0.1:k=0.0:renew=0:m=1.0"
        ),
    ]
    found = cast(dict[str, Any], audit_concentration(payloads))
    (family,) = found["by_family"]
    assert family["searches"] == 3 and family["violations"] == 1
    assert family["searches_with_violation"] == 1
    classes = {
        (r["overnight_rollover"], r["uncommitted_availability"]): r for r in found["by_point_class"]
    }
    assert classes[(0.0, 1.0)]["searches"] == 2 and classes[(0.0, 1.0)]["violations"] == 1
    assert classes[(1.0, 0.0)]["searches"] == 1 and classes[(1.0, 0.0)]["violations"] == 0
    (search,) = found["searches_with_violation"]
    assert search["target"] == "a" and search["violating_directions"] == [249]
    assert found["violating_directions"] == [
        {"direction_set": "sobol256_axes_diagonals", "directions": [249]}
    ]


def test_audit_rows_of_the_rolling_horizon_policy_carry_the_disclosure() -> None:
    rolling = {
        **_payload("r", "no_failure_found", None),
        "policy": "rolling_horizon",
        "configuration": "lev64-cash10",
    }
    payloads = [rolling, _payload("w", "failure_found", 0.2, violating=(89,))]
    found = cast(dict[str, Any], audit_concentration(payloads))
    rows = {r["policy"]: r for r in found["by_family"]}
    assert rows["rolling_horizon"]["disclosure"] == FORECAST_DISCLOSURE
    assert "disclosure" not in rows["waterfall"]
    assert all("disclosure" not in r for r in found["by_point_class"])


def test_compared_severities_of_a_repeated_search() -> None:
    assert compared_severities(3.2, 0.1957) == {
        "earlier": 3.2,
        "current": 0.1957,
        "comparison": "smaller",
        "difference": pytest.approx(3.2 - 0.1957),
    }
    assert compared_severities(None, 0.2)["comparison"] == "found only by the full scan"
    assert compared_severities(None, 0.2)["difference"] is None
    assert compared_severities(1.0, None)["comparison"] == "found only by probe and bisect"
    assert compared_severities(None, None)["comparison"] == "no failure found by either"
    assert compared_severities(1.0, 1.5)["comparison"] == "larger"
    assert compared_severities(1.0, 1.0)["difference"] == 0.0


def test_optimiser_counts_over_stored_paths() -> None:
    rows = empty_summary(4)
    rows["path_id"] = np.arange(4)
    rows["unmet_amount"] = math.nan
    rows["status"] = [0, 1, 1, 0]
    rows["failure_day"] = [0, 6, 9, 0]
    rows["unmet_amount"][1:3] = [5e-6, 0.4]
    rows["numerical_unmet"] = [0, 0, 0, 0]
    rows["policy_rejections"] = [0, 1, 0, -1]
    rows["policy_clips"] = [2, 0, 0, -1]
    rows["engine_rejections"] = 0
    found = optimiser_counts(rows)
    assert found["path_runs"] == 4 and found["failures"] == 2
    assert found["failures_unmet_below_1e-5"] == 1 and found["failures_unmet_below_1e-6"] == 0
    assert found["validator_rejections"] == 1 and found["paths_with_validator_rejection"] == 1
    assert found["validator_clips"] == 2 and found["paths_with_validation_record"] == 3
    assert found["engine_rejections"] == 0
    statuses = found["statuses"]
    assert isinstance(statuses, dict)
    assert statuses["valid"] == 2 and statuses["liquidity_failure"] == 2


def test_the_stale_recovery_reason_is_corrected() -> None:
    corrected = REASON_CORRECTIONS[RECOVERY_NOT_RUN]
    assert "no exposure-only run is made in this study" in RECOVERY_NOT_RUN
    assert "exposure-only run of this study computes exposure profiles" in corrected
