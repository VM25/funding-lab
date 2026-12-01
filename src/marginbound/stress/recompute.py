"""Computing stored cells again at corrected code, keeping the earlier records.

``recompute_cells`` computes a finished stochastic cell again on exactly the paths its
stored plans name: the plans themselves (samples, selections and the stored escalation
decision's extension) are kept and passed to the runner as given, so no sample is drawn and
no decision is taken again. Before anything is computed, every per-path summary file of the
cell and its status, timing, precision and fault states are renamed
``superseded-<n>-<name>`` in the same directory: they stay beside the new files, are never
deleted, are packed with the published records and are never read as current data. The
cell's ``recomputation`` state records, for each computation again, why it was made, the
code it was made at, the files it superseded, the statuses and failure counts of each plan
before and after, and the escalation decision the corrected rows would give, beside the
stored decision that chose the paths.

The work is resumable: the state is written before the files are renamed and marked done
only when every plan is complete again, so an interrupted computation resumes from its
stored pieces without renaming anything twice.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from marginbound.stress.cells import Cell, CellResolver, DesignGroup
from marginbound.stress.runner import (
    PIECE_PATHS,
    STATE_FAULTS,
    STATE_PRECISION,
    STATE_STATUS,
    STATE_TIMING,
    CellStatus,
    PlanSpec,
    RunnerError,
    StudyRunner,
    plan_complete,
    read_plan_rows,
    stored_plan,
)
from marginbound.stress.sampling import PathPlan
from marginbound.stress.storage import StudyStore
from marginbound.stress.summary import (
    STATUS_CODES,
    SummaryArray,
    computational_mask,
    economic_failure_mask,
    failure_mask,
    numerical_failure_mask,
)
from marginbound.stress.targeted import (
    ESCALATION_STATE_PREFIX,
    EscalationPlan,
    escalation_decision,
)

STATE_RECOMPUTATION: Final = "recomputation"
"""State of a cell recording every computation of it again."""
SUPERSEDED_PREFIX: Final = "superseded-"
"""Prefix of a file kept after the cell was computed again."""
SUPERSEDED_STATES: Final = (STATE_STATUS, STATE_TIMING, STATE_PRECISION, STATE_FAULTS)
"""States of a cell that describe its computed rows and are superseded with them."""
RUNNING: Final = "running"
DONE: Final = "done"
GROUP_ID: Final = "recomputation"
GROUP_TITLE: Final = "Cells computed again at corrected code"


class RecomputeError(RuntimeError):
    """Raised when a cell cannot be computed again."""


def superseded_name(index: int, name: str) -> str:
    """Name under which a file of a cell is kept by its ``index``-th computation again."""
    return f"{SUPERSEDED_PREFIX}{index}-{name}"


def rows_summary(rows: SummaryArray) -> dict[str, object]:
    """Paths, paths by status and failure counts of summary rows: every liquidity failure,
    those of numerical scale and those economically significant."""
    codes = rows["status"]
    return {
        "paths": int(rows.shape[0]),
        "statuses": {
            str(status): int(np.count_nonzero(codes == code))
            for status, code in STATUS_CODES.items()
        },
        "computational": int(np.count_nonzero(computational_mask(rows))),
        "failures": int(np.count_nonzero(failure_mask(rows))),
        "numerical_failures": int(np.count_nonzero(numerical_failure_mask(rows))),
        "economic_failures": int(np.count_nonzero(economic_failure_mask(rows))),
    }


def _plans_summary(store: StudyStore, cell: Cell, plans: Sequence[PathPlan]) -> dict[str, object]:
    return {plan.name: rows_summary(read_plan_rows(store, cell, plan)) for plan in plans}


def _stored_plans(store: StudyStore, cell: Cell, names: Sequence[str]) -> tuple[PathPlan, ...]:
    found: list[PathPlan] = []
    for name in names:
        plan = stored_plan(store, cell, name)
        if plan is None:
            raise RecomputeError(f"plan {name} of {cell.short_hash} is not stored")
        found.append(plan)
    return tuple(found)


def recomputation_record(store: StudyStore, cell: Cell) -> list[dict[str, object]]:
    """Every computation of a cell again, oldest first; empty when there is none."""
    payload = store.read_state(cell, STATE_RECOMPUTATION)
    entries = payload.get("recomputations") if payload else None
    if not isinstance(entries, list):
        return []
    return [dict(entry) for entry in entries if isinstance(entry, Mapping)]


def _write_record(store: StudyStore, cell: Cell, entries: Sequence[Mapping[str, object]]) -> None:
    store.write_state(cell, STATE_RECOMPUTATION, {"recomputations": [dict(e) for e in entries]})


def _files_to_supersede(store: StudyStore, cell: Cell) -> list[str]:
    directory = store.cell_directory(cell)
    states = {f"{name}.state.json" for name in SUPERSEDED_STATES}
    return sorted(
        p.name
        for p in directory.iterdir()
        if p.is_file()
        and not p.name.startswith((SUPERSEDED_PREFIX, "."))
        and (p.suffix == ".npy" or p.name in states)
    )


@dataclass(frozen=True, slots=True)
class CellRecomputation:
    """A cell computed again.

    Attributes:
        cell: The cell.
        index: Its computation again, counted from one.
        plans: The stored plans run again, as stored.
        earlier: Statuses and failure counts of each plan before.
        current: The same after; None until the cell is complete again.
        escalation: The escalation decision the current rows give beside the stored one;
            None when the cell has no escalation plan or its pairs are not all current.
    """

    cell: Cell
    index: int
    plans: tuple[PathPlan, ...]
    earlier: Mapping[str, object]
    current: Mapping[str, object] | None = None
    escalation: Mapping[str, object] | None = None


def prepare(
    store: StudyStore,
    cell: Cell,
    names: Sequence[str],
    *,
    reason: str,
    code_version: str,
) -> CellRecomputation:
    """Record a computation of a finished cell again and rename its computed files and
    states as superseded; an unfinished computation again is resumed as recorded.

    Raises:
        RecomputeError: If the cell is deterministic, has no plan, a plan is not stored or
            not complete, the cell is not finished, the reason is empty, or the cell was
            computed again already for the same reason at the same code.
    """
    if not cell.stochastic:
        raise RecomputeError(f"{cell.short_hash} is a deterministic cell")
    if not names:
        raise RecomputeError(f"{cell.short_hash} has no plan")
    if not reason.strip():
        raise RecomputeError("a computation again states its reason")
    plans = _stored_plans(store, cell, names)
    entries = recomputation_record(store, cell)
    if entries and entries[-1].get("state") == RUNNING:
        entry = entries[-1]
        if entry.get("reason") != reason or entry.get("code_version") != code_version:
            raise RecomputeError(
                f"{cell.short_hash} is being computed again for another reason or code"
            )
        index = int(str(entry.get("index")))
        earlier = entry.get("earlier")
        files = entry.get("files")
        if not isinstance(earlier, Mapping) or not isinstance(files, Mapping):
            raise RecomputeError(f"{cell.short_hash}: unreadable recomputation state")
    else:
        if any(
            e.get("reason") == reason and e.get("code_version") == code_version for e in entries
        ):
            raise RecomputeError(
                f"{cell.short_hash} was computed again already for this reason at this code"
            )
        status = store.read_state(cell, STATE_STATUS)
        if not status or status.get("state") != str(CellStatus.DONE):
            raise RecomputeError(f"{cell.short_hash} is not finished")
        for plan in plans:
            if not plan_complete(store, cell, plan):
                raise RecomputeError(f"plan {plan.name} of {cell.short_hash} is not complete")
        index = len(entries) + 1
        earlier = _plans_summary(store, cell, plans)
        files = {name: superseded_name(index, name) for name in _files_to_supersede(store, cell)}
        entries.append(
            {
                "index": index,
                "reason": reason,
                "code_version": code_version,
                "state": RUNNING,
                "plans": [
                    {"name": p.name, "digest": p.digest, "path_count": p.path_count} for p in plans
                ],
                "files": files,
                "earlier": earlier,
            }
        )
        _write_record(store, cell, entries)
    directory = store.cell_directory(cell)
    for name, kept in sorted(files.items()):
        source, target = directory / str(name), directory / str(kept)
        if source.is_file():
            if target.exists():
                raise RecomputeError(f"{cell.short_hash}: {kept} exists already")
            source.rename(target)
        elif not target.is_file():
            raise RecomputeError(f"{cell.short_hash}: neither {name} nor {kept} is stored")
    return CellRecomputation(cell, index, plans, dict(earlier))


def _read_kept_state(directory: Path, name: str) -> Mapping[str, object] | None:
    path = directory / name
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8")).get("payload")
    return payload if isinstance(payload, Mapping) else None


def _carry_contrasts(store: StudyStore, item: CellRecomputation, files: Mapping[str, str]) -> None:
    """Keep in the new precision state the earlier contrast entries that do not depend on
    the rows (those with no paired estimate)."""
    kept = files.get(f"{STATE_PRECISION}.state.json")
    if kept is None:
        return
    earlier = _read_kept_state(store.cell_directory(item.cell), kept)
    current = store.read_state(item.cell, STATE_PRECISION)
    if earlier is None or current is None:
        return
    before = earlier.get("contrasts")
    after = current.get("contrasts")
    contrasts = dict(after) if isinstance(after, Mapping) else {}
    if isinstance(before, Mapping):
        for key, entry in before.items():
            if isinstance(entry, Mapping) and entry.get("paired") is None:
                contrasts.setdefault(str(key), dict(entry))
    store.write_state(item.cell, STATE_PRECISION, {**current, "contrasts": contrasts})


def escalation_again(
    store: StudyStore, spec: EscalationPlan, current: set[str]
) -> dict[str, object] | None:
    """The escalation decision the current rows of a variant's pairs give, beside the stored
    decision; None unless every variant of the pairs is in ``current``. Nothing is written:
    the stored decision keeps naming the paths."""
    if any(variant.key not in current for _, variant in spec.pairs):
        return None
    sample = spec.source.sample(store)
    rows = [
        (
            _rows(store, reference, spec.source.population),
            _rows(store, variant, spec.source.name),
        )
        for reference, variant in spec.pairs
    ]
    decision = escalation_decision(sample, rows, rule=spec.source.design.escalate)
    again = decision.as_state()
    name = f"{ESCALATION_STATE_PREFIX}{spec.source.design.name}"
    stored = store.read_state(spec.pairs[0][1], name)
    return {
        "stored": None if stored is None else _decision_summary(stored),
        "at_current_rows": _decision_summary(again),
        "same_as_stored": stored is not None and dict(stored) == again,
    }


def _rows(store: StudyStore, cell: Cell, name: str) -> SummaryArray:
    plan = stored_plan(store, cell, name)
    if plan is None:
        raise RecomputeError(f"plan {name} of {cell.short_hash} is not stored")
    return read_plan_rows(store, cell, plan)


def _decision_summary(state: Mapping[str, object]) -> dict[str, object]:
    changed = state.get("changed")
    return {
        "escalate": state.get("escalate"),
        "compared": state.get("compared"),
        "changed": len(changed) if isinstance(changed, list) else None,
        "unknown": state.get("unknown"),
    }


@dataclass(frozen=True, slots=True)
class RecomputeOutcome:
    """What a computation again did.

    Attributes:
        cells: Each cell computed again, with its statuses before and after.
        path_runs: Paths computed in this session.
        machine_seconds: Worker-seconds spent in this session.
        wall_seconds: Elapsed seconds of this session's runner.
    """

    cells: tuple[CellRecomputation, ...]
    path_runs: int
    machine_seconds: float
    wall_seconds: float


def recompute_cells(
    store: StudyStore,
    cells: Sequence[Cell],
    specs: Mapping[str, Sequence[PlanSpec]],
    resolver_factory: Callable[[], CellResolver],
    *,
    reason: str,
    code_version: str,
    workers: int,
    piece_paths: int = PIECE_PATHS,
) -> RecomputeOutcome:
    """Compute finished cells again on the paths of their stored plans, keeping the earlier
    files as superseded (module docstring).

    Args:
        store: Storage of the study.
        cells: The cells.
        specs: Plans of every cell of the study by key, given or deferred; their names
            choose the stored plans run again and an escalation plan its pairs.
        resolver_factory: Builds the cell resolver in every worker.
        reason: Why the cells are computed again; stored with each.
        code_version: Digest of the code they are computed at.
        workers: Worker processes; 0 runs in this process.
        piece_paths: Paths of a piece of work.

    Raises:
        RecomputeError: If a cell cannot be computed again or does not finish.
    """
    if not cells:
        raise RecomputeError("no cell is named")
    if len({c.key for c in cells}) != len(cells):
        raise RecomputeError("a cell is named twice")
    prepared = [
        prepare(
            store,
            cell,
            tuple(spec.name for spec in specs.get(cell.key, ())),
            reason=reason,
            code_version=code_version,
        )
        for cell in cells
    ]
    runner = StudyRunner(store, resolver_factory, workers=workers, piece_paths=piece_paths)
    try:
        outcome = runner.run(
            [DesignGroup(GROUP_ID, GROUP_TITLE, tuple(cells))],
            {item.cell.key: item.plans for item in prepared},
        )
    except RunnerError as exc:
        raise RecomputeError(str(exc)) from exc
    for item in prepared:
        result = outcome.cells[item.cell.key]
        if result.status is not CellStatus.DONE:
            raise RecomputeError(
                f"{item.cell.short_hash} did not finish: {result.status} {result.reason}"
            )
    done = {item.cell.key for item in prepared}
    finished: list[CellRecomputation] = []
    for item in prepared:
        entries = recomputation_record(store, item.cell)
        entry = entries[-1]
        files = entry.get("files")
        _carry_contrasts(store, item, files if isinstance(files, Mapping) else {})
        current = _plans_summary(store, item.cell, item.plans)
        escalation = next(
            (
                escalation_again(store, spec, done)
                for spec in specs.get(item.cell.key, ())
                if isinstance(spec, EscalationPlan)
            ),
            None,
        )
        entry.update(state=DONE, current=current, escalation=escalation)
        _write_record(store, item.cell, entries)
        finished.append(
            CellRecomputation(item.cell, item.index, item.plans, item.earlier, current, escalation)
        )
    throughput = outcome.throughput
    return RecomputeOutcome(
        tuple(finished),
        throughput.path_runs,
        throughput.machine_seconds,
        throughput.wall_seconds,
    )


__all__ = [
    "DONE",
    "RUNNING",
    "STATE_RECOMPUTATION",
    "SUPERSEDED_PREFIX",
    "SUPERSEDED_STATES",
    "CellRecomputation",
    "RecomputeError",
    "RecomputeOutcome",
    "escalation_again",
    "prepare",
    "recomputation_record",
    "recompute_cells",
    "rows_summary",
    "superseded_name",
]
