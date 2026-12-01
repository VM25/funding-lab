"""Statements every derived record carries about the provenance of what it reports.

Two kinds of provenance are stated wherever a result rests on them:

* a cell computed again after the study ran (``marginbound.stress.recompute``): its
  aggregate, every comparison involving it, its register entries, the contract-term section
  of the headline and the study results summary carry ``recomputation_disclosure``, built
  from the cell's stored recomputation state: that the cell was computed again at corrected
  code, why, the path statuses and failure counts of each of its plans before and after,
  and that the earlier per-path records are kept as superseded;
* a reverse-stress search whose final verification did not converge: every derived record
  states ``UNCONVERGED_SEARCH_STATEMENT`` for it, whatever statement the stored search
  record holds (``stated_search``); the stored record is never edited.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from marginbound.stress.recompute import DONE as RECOMPUTED_DONE
from marginbound.stress.reverse import SUPERSEDES as SUPERSEDES_KEY

RECOMPUTED_STATEMENT: Final = (
    "computed again at corrected code after the study ran: every figure of this cell is "
    "from its latest computation; the per-path records and states of the earlier "
    "computation are kept as superseded and published with the per-path records"
)
"""Statement of a cell computed again."""
RECOMPUTED_COUNTS: Final = (
    "paths",
    "computational",
    "failures",
    "numerical_failures",
    "economic_failures",
)
"""Counts of a plan's rows compared before and after the computation again."""
UNCONVERGED_SEARCH_STATEMENT: Final = (
    "a failure was found, and the final verification found a closer failure; no "
    "least-severe statement is made for this search"
)
"""Statement of a search whose final verification is unconverged, in every derived record."""


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _totals(plans: Mapping[str, object]) -> dict[str, object]:
    """Counts of every plan of a computation added together, path statuses included."""
    totals: dict[str, object] = {}
    statuses: dict[str, int] = {}
    for name in RECOMPUTED_COUNTS:
        totals[name] = sum(_count(_mapping(item).get(name)) for item in plans.values())
    for item in plans.values():
        for status, count in _mapping(_mapping(item).get("statuses")).items():
            statuses[str(status)] = statuses.get(str(status), 0) + _count(count)
    totals["statuses"] = dict(sorted(statuses.items()))
    return totals


def _plan_names(entry: Mapping[str, object]) -> list[str]:
    listed = entry.get("plans")
    names = [
        str(_mapping(p).get("name"))
        for p in (listed if isinstance(listed, list) else [])
        if _mapping(p).get("name") is not None
    ]
    extra = sorted(
        {str(k) for k in (*_mapping(entry.get("earlier")), *_mapping(entry.get("current")))}
        - set(names)
    )
    return [*names, *extra]


def recomputation_disclosure(
    entries: Sequence[Mapping[str, object]],
) -> dict[str, object] | None:
    """The disclosure of a cell computed again, from the entries of its stored
    recomputation state (oldest first); None when no computation again is finished.

    Each finished computation gives its reason and code version as stored, the path
    statuses and failure counts of each plan before and after and their totals, the files
    kept as superseded, and whether the escalation decision the corrected rows give equals
    the stored one (None for a cell with no escalation).
    """
    done = [e for e in entries if e.get("state") == RECOMPUTED_DONE]
    if not done:
        return None
    computations: list[dict[str, object]] = []
    for entry in done:
        earlier = _mapping(entry.get("earlier"))
        current = _mapping(entry.get("current"))
        escalation = _mapping(entry.get("escalation"))
        computations.append(
            {
                "index": entry.get("index"),
                "reason": entry.get("reason"),
                "code_version": entry.get("code_version"),
                "plans": [
                    {"plan": name, "before": earlier.get(name), "after": current.get(name)}
                    for name in _plan_names(entry)
                ],
                "before": _totals(earlier),
                "after": _totals(current),
                "superseded_files": sorted(str(v) for v in _mapping(entry.get("files")).values()),
                "escalation_decision_same_as_stored": escalation.get("same_as_stored"),
            }
        )
    return {
        "computed_again": True,
        "times": len(computations),
        "statement": RECOMPUTED_STATEMENT,
        "earlier_records": "kept as superseded",
        "computations": computations,
    }


def search_unconverged(payload: Mapping[str, object]) -> bool:
    """True for a stored search that found a failure whose final verification is
    unconverged (by the verification's status; by the convergence flag for a record whose
    verification states none)."""
    if payload.get("outcome") != "failure_found":
        return False
    status = _mapping(payload.get("verification")).get("status")
    if status is not None:
        return status == "unconverged"
    return payload.get("converged") is False


def stated_search(
    payload: Mapping[str, object], earlier: Mapping[str, object] | None = None
) -> dict[str, object]:
    """A stored search record as every derived record states it: for an unconverged
    search the statement is ``UNCONVERGED_SEARCH_STATEMENT``, and for a repeated search
    whose superseded record ``earlier`` is unconverged the earlier result quoted in its
    superseding block says so as well. Every other field is passed through unchanged; the
    stored record itself is not edited."""
    stated = dict(payload)
    if search_unconverged(payload):
        stated["statement"] = UNCONVERGED_SEARCH_STATEMENT
    block = payload.get(SUPERSEDES_KEY)
    if earlier is not None and isinstance(block, Mapping) and search_unconverged(earlier):
        quoted = block.get("earlier")
        if isinstance(quoted, Mapping):
            stated[SUPERSEDES_KEY] = {
                **block,
                "earlier": {**quoted, "statement": UNCONVERGED_SEARCH_STATEMENT},
            }
    return stated


__all__ = [
    "RECOMPUTED_DONE",
    "RECOMPUTED_STATEMENT",
    "UNCONVERGED_SEARCH_STATEMENT",
    "recomputation_disclosure",
    "search_unconverged",
    "stated_search",
]
