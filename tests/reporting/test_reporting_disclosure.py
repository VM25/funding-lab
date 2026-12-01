"""Disclosures carried by derived records: cells computed again after the study ran, and
searches whose final verification is unconverged."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from marginbound.reporting import headline as headline_module
from marginbound.reporting.claims import (
    DECLARED_QUANTITIES,
    UNCONVERGED,
    Claim,
    SearchSource,
    build_register,
    claim_record,
)
from marginbound.reporting.disclosure import (
    RECOMPUTED_STATEMENT,
    UNCONVERGED_SEARCH_STATEMENT,
    recomputation_disclosure,
    search_unconverged,
    stated_search,
)
from marginbound.reporting.headline import HeadlineSources
from marginbound.stress.cells import LatticePoint, ReverseTarget
from marginbound.stress.study import StudyPlan

STORED = "least-severe failure found by this search at the stated resolution"


def _counts(computational: int, failures: int) -> dict[str, object]:
    return {
        "paths": 100,
        "computational": computational,
        "failures": failures,
        "numerical_failures": 1,
        "economic_failures": failures - 1,
        "statuses": {"computational_error": computational, "liquidity_failure": failures},
    }


def _entry(state: str = "done") -> dict[str, object]:
    return {
        "index": 1,
        "state": state,
        "reason": "computed again at the corrected engine",
        "code_version": "c0de",
        "plans": [{"name": "random.terms"}, {"name": "escalation.terms"}],
        "earlier": {"random.terms": _counts(0, 10), "escalation.terms": _counts(9, 20)},
        "current": {"random.terms": _counts(0, 10), "escalation.terms": _counts(0, 29)},
        "files": {"b.npy": "superseded-1-b.npy", "a.npy": "superseded-1-a.npy"},
        "escalation": {"same_as_stored": True},
    }


def test_a_cell_computed_again_is_disclosed_from_its_stored_state() -> None:
    assert recomputation_disclosure([]) is None
    assert recomputation_disclosure([_entry("running")]) is None
    found = recomputation_disclosure([_entry()])
    assert found is not None
    assert found["computed_again"] is True and found["times"] == 1
    assert found["statement"] == RECOMPUTED_STATEMENT
    assert "kept as superseded" in RECOMPUTED_STATEMENT
    (computation,) = cast(list[dict[str, Any]], found["computations"])
    assert computation["reason"] == "computed again at the corrected engine"
    assert computation["code_version"] == "c0de"
    assert [p["plan"] for p in computation["plans"]] == ["random.terms", "escalation.terms"]
    assert computation["plans"][1]["before"]["computational"] == 9
    assert computation["plans"][1]["after"]["failures"] == 29
    assert computation["before"] == {
        "paths": 200,
        "computational": 9,
        "failures": 30,
        "numerical_failures": 2,
        "economic_failures": 28,
        "statuses": {"computational_error": 9, "liquidity_failure": 30},
    }
    assert computation["after"]["computational"] == 0
    assert computation["after"]["statuses"] == {"computational_error": 0, "liquidity_failure": 39}
    assert computation["superseded_files"] == ["superseded-1-a.npy", "superseded-1-b.npy"]
    assert computation["escalation_decision_same_as_stored"] is True


def _search(outcome: str, status: str, converged: bool, **extra: object) -> dict[str, object]:
    return {
        "target": extra.pop("target", "reverse/1|x"),
        "status": "computed",
        "outcome": outcome,
        "converged": converged,
        "verification": {"status": status},
        "statement": STORED,
        **extra,
    }


def test_an_unconverged_search_is_stated_as_such_whatever_its_stored_statement() -> None:
    unconverged = _search("failure_found", "unconverged", False)
    converged = _search("failure_found", "converged", True)
    nothing = _search("no_failure_found", "not_applicable", False)
    assert search_unconverged(unconverged)
    assert not search_unconverged(converged) and not search_unconverged(nothing)
    assert search_unconverged({"outcome": "failure_found", "converged": False})
    stated = stated_search(unconverged)
    assert stated["statement"] == UNCONVERGED_SEARCH_STATEMENT
    assert unconverged["statement"] == STORED
    assert stated_search(converged) == converged
    # A repeated search quotes its earlier result: an unconverged one is stated as such.
    current = _search(
        "failure_found",
        "converged",
        True,
        supersedes={"record": "reverse/a", "earlier": {"statement": STORED, "severity": 3.2}},
    )
    quoted = stated_search(current, unconverged)["supersedes"]
    assert quoted["earlier"] == {"statement": UNCONVERGED_SEARCH_STATEMENT, "severity": 3.2}  # type: ignore[index]
    assert stated_search(current, converged) == current
    assert current["supersedes"]["earlier"]["statement"] == STORED  # type: ignore[index]


def test_register_entries_state_unconverged_searches_and_disclose_only_when_needed() -> None:
    target = ReverseTarget(
        "lev14-cash10", LatticePoint(0.5, 0.07, 0.0, False, 1.5), 0.0, "waterfall", 5
    )
    record = _search("failure_found", "unconverged", False, target=target.key)
    register = build_register(
        searches=[SearchSource(target, None, target.short_hash, record=record)],
        reasons={q: "not in this test" for q in DECLARED_QUANTITIES},
    )
    (claim,) = register.claims
    assert claim.status == UNCONVERGED
    assert claim.value is not None and claim.value["statement"] == UNCONVERGED_SEARCH_STATEMENT
    assert "computed_again" not in claim_record(claim)
    disclosed = Claim(
        claim.quantity,
        claim.subject,
        claim.artefact,
        claim.status,
        claim.value,
        claim.reason,
        computed_again=({"cell": "c", "statement": RECOMPUTED_STATEMENT},),
    )
    assert claim_record(disclosed)["computed_again"] == [
        {"cell": "c", "statement": RECOMPUTED_STATEMENT}
    ]


def test_the_headline_counts_unconverged_searches_over_current_results_only() -> None:
    current = {
        "a": _search("failure_found", "unconverged", False, target="reverse/a"),
        "b": _search("failure_found", "converged", True, target="reverse/b"),
        "c": _search("failure_found", "converged", True, target="reverse/c"),
    }
    superseded = {"c": _search("failure_found", "unconverged", False, target="reverse/c")}
    plan = cast(StudyPlan, SimpleNamespace(groups=[], find=lambda _: None, searches=lambda: ()))
    sources = HeadlineSources(
        plan=plan,
        aggregates={},
        contrasts={},
        searches=current,
        superseded=superseded,
        escalated={},
        audit={},
        severity_changes=(),
        interactions=(),
        restatement={},
        convergence=(),
        register={"claims": [], "coverage": {}},
    )
    section = headline_module.unconverged_section(sources)
    assert section["current_results"] == 1 and section["searches"] == ["reverse/a"]
    assert section["statement"] == UNCONVERGED_SEARCH_STATEMENT
    # The earlier result of a repeated search, when unconverged, is stated as such.
    row = headline_module._repetition(current["c"], superseded["c"])
    assert row["earlier_statement"] == UNCONVERGED_SEARCH_STATEMENT
    assert headline_module._repetition(current["c"], current["b"])["earlier_statement"] == STORED
