"""Sample-based verification of the study's stored results.

Before the principal run the plan declares a fixed sample of paths, deterministic
scenarios and searches, chosen by a seeded draw from the plan alone (``draw_sample``), and
stores it with the study. ``verify_reproduction`` then:

* simulates every sampled path and scenario again from the inputs and compares its summary
  row bit for bit with the stored row;
* runs every sampled search again (with the probe order of its stored predecessors) and
  compares its record byte for byte with the stored one;
* rebuilds every aggregate, comparison, study record and the claim register from the
  stored per-path records into a separate store and compares every file byte for byte
  with the stored results.

This is sample-based verification: it checks a declared sample of the computation and the
derivation of every reported figure from the stored records. It is not a full
computational reproduction of the study and is never described as one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from marginbound.calibration.parameters import read_parameters
from marginbound.market.streams import PRODUCTION, ROOT_SEED, stream_key
from marginbound.reporting.manifest import Envelope
from marginbound.stress.cells import Cell, ReverseTarget
from marginbound.stress.reverse import (
    REVERSE_RECORD_KIND,
    REVERSE_SCHEMA_VERSION,
    reverse_search,
    search_geometry,
    shock_model,
)
from marginbound.stress.runner import RunnerError, read_cell_rows, resolve_cell, run_block, run_ids
from marginbound.stress.scenarios import PARAMETER_FILE, ResolverFactory, StudyResolver
from marginbound.stress.searching import SearchPool, flat_outcome, probe_order
from marginbound.stress.storage import StudyStore, npy_bytes
from marginbound.stress.study import StudyPlan

SAMPLE_KIND: Final = "reproduction_sample"
"""Kind of the stored reproduction sample."""
SAMPLE_RECORD: Final = "sample"
VERIFICATION_KIND: Final = "reproduction"
"""Kind of the stored outcome of a verification."""
SAMPLE_SOURCE: Final = "reproduction"
"""Stream source of the draw, keyed by the plan's digest."""
SAMPLE_PATHS: Final = 96
"""Stochastic paths of the sample."""
SAMPLE_SCENARIOS: Final = 24
"""Deterministic scenarios of the sample."""
SAMPLE_SEARCHES: Final = 3
"""Searches of the sample."""
REBUILD_DIRECTORY: Final = "reproduction_rebuild"
"""Study root, under the unpublished files, of the rebuilt results."""
STATEMENT: Final = (
    "sample-based verification: a declared sample of paths, scenarios and searches was "
    "simulated again and compared bit for bit with the stored records, and every "
    "aggregate, comparison and the claim register were rebuilt from the stored per-path "
    "records and compared byte for byte; this is not a full computational reproduction "
    "of the study"
)


class ReproductionError(RuntimeError):
    """Raised when the sample cannot be drawn, stored or verified."""


@dataclass(frozen=True, slots=True)
class ReproductionSample:
    """The declared sample.

    Attributes:
        plan: Digest of the plan it was drawn from.
        paths: Sampled stochastic paths: cell key and a rank in [0, 1) giving the position
            among the cell's stored paths.
        scenarios: Keys of sampled deterministic cells.
        searches: Keys of sampled search targets.
    """

    plan: str
    paths: tuple[tuple[str, float], ...]
    scenarios: tuple[str, ...]
    searches: tuple[str, ...]

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "plan": self.plan,
            "source": f"{SAMPLE_SOURCE}.{self.plan[:16]}",
            "paths": [{"cell": cell, "rank": rank} for cell, rank in self.paths],
            "scenarios": list(self.scenarios),
            "searches": list(self.searches),
        }

    @classmethod
    def from_record(cls, payload: Mapping[str, object]) -> ReproductionSample:
        """The sample of its stored form.

        Raises:
            ReproductionError: If the form is invalid.
        """
        try:
            paths = payload["paths"]
            scenarios = payload["scenarios"]
            searches = payload["searches"]
            if not (
                isinstance(paths, list)
                and isinstance(scenarios, list)
                and isinstance(searches, list)
            ):
                raise ReproductionError("a stored sample holds lists")
            return cls(
                plan=str(payload["plan"]),
                paths=tuple((str(item["cell"]), float(item["rank"])) for item in paths),
                scenarios=tuple(str(v) for v in scenarios),
                searches=tuple(str(v) for v in searches),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ReproductionError(f"unreadable reproduction sample: {exc}") from None


def draw_sample(
    plan: StudyPlan,
    *,
    paths: int = SAMPLE_PATHS,
    scenarios: int = SAMPLE_SCENARIOS,
    searches: int = SAMPLE_SEARCHES,
    root_seed: int = ROOT_SEED,
) -> ReproductionSample:
    """The sample of a plan by a draw keyed by its digest: stochastic cells with
    replacement and a uniform rank within each, deterministic cells and searches without
    replacement."""
    generator = np.random.Generator(
        np.random.Philox(
            key=stream_key(root_seed, f"{SAMPLE_SOURCE}.{plan.digest[:16]}", PRODUCTION)
        )
    )
    cells = plan.cells()
    stochastic = [c.key for c in cells if c.stochastic]
    deterministic = [c.key for c in cells if not c.stochastic]
    targets = [w.key for w in plan.searches()]
    drawn_paths: list[tuple[str, float]] = []
    if stochastic:
        indices = generator.integers(0, len(stochastic), size=paths)
        ranks = generator.random(size=paths)
        drawn_paths = [(stochastic[int(i)], float(r)) for i, r in zip(indices, ranks, strict=True)]
    chosen_scenarios = (
        sorted(
            int(i)
            for i in generator.choice(
                len(deterministic), min(scenarios, len(deterministic)), replace=False
            )
        )
        if deterministic
        else []
    )
    chosen_searches = (
        sorted(
            int(i)
            for i in generator.choice(len(targets), min(searches, len(targets)), replace=False)
        )
        if targets
        else []
    )
    return ReproductionSample(
        plan=plan.digest,
        paths=tuple(drawn_paths),
        scenarios=tuple(deterministic[i] for i in chosen_scenarios),
        searches=tuple(targets[i] for i in chosen_searches),
    )


def store_sample(store: StudyStore, plan: StudyPlan) -> ReproductionSample:
    """Store the plan's sample, or check the stored one.

    Raises:
        ReproductionError: If the stored sample is of another plan or differs.
    """
    sample = draw_sample(plan)
    stored = store.read_record(SAMPLE_KIND, SAMPLE_RECORD)
    if stored is None:
        store.write_record(Envelope(SAMPLE_KIND, 1, "", sample.as_record()), SAMPLE_RECORD)
        return sample
    found = ReproductionSample.from_record(stored.payload)
    if found != sample:
        raise ReproductionError("the stored reproduction sample is not the plan's")
    return found


@dataclass(frozen=True, slots=True)
class Verification:
    """Outcome of a verification.

    Attributes:
        paths: Sampled paths compared.
        paths_identical: Of those, bit-for-bit identical.
        scenarios: Sampled scenarios compared.
        scenarios_identical: Of those, identical.
        searches: Sampled searches compared.
        searches_identical: Of those, identical.
        rebuilt_files: Result files rebuilt and compared.
        rebuilt_identical: Of those, identical.
        differences: What differed.
        statement: Plain statement of what this verification is.
    """

    paths: int
    paths_identical: int
    scenarios: int
    scenarios_identical: int
    searches: int
    searches_identical: int
    rebuilt_files: int
    rebuilt_identical: int
    differences: tuple[str, ...]
    statement: str = STATEMENT

    @property
    def passed(self) -> bool:
        """True when everything compared is identical."""
        return not self.differences

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "paths": self.paths,
            "paths_identical": self.paths_identical,
            "scenarios": self.scenarios,
            "scenarios_identical": self.scenarios_identical,
            "searches": self.searches,
            "searches_identical": self.searches_identical,
            "rebuilt_files": self.rebuilt_files,
            "rebuilt_identical": self.rebuilt_identical,
            "differences": list(self.differences),
            "passed": self.passed,
            "statement": self.statement,
        }


def _resimulate_path(resolver: StudyResolver, cell: Cell, path_id: int) -> bytes:
    inputs = resolve_cell(resolver, cell)
    return npy_bytes(run_ids(inputs, [path_id]).rows)


def _published_files(store: StudyStore) -> dict[str, Path]:
    base = store.public
    if not base.is_dir():
        return {}
    return {p.relative_to(base).as_posix(): p for p in sorted(base.rglob("*.json"))}


def verify_reproduction(
    plan: StudyPlan,
    store: StudyStore,
    root: Path,
    *,
    rebuild: Callable[[StudyStore], None],
    workers: int = 0,
    log: Callable[[str], None] = lambda line: None,
) -> Verification:
    """Verify the stored results on the declared sample and by rebuilding every result.

    Args:
        plan: The plan.
        store: Storage of the study.
        root: Repository root.
        rebuild: Builds every result of the plan from ``store`` into the store given.
        workers: Worker processes of the sampled searches (0 runs them in this process).
        log: Receives one line per stage.

    Raises:
        ReproductionError: If no sample is stored or it is of another plan.
    """
    stored = store.read_record(SAMPLE_KIND, SAMPLE_RECORD)
    if stored is None:
        raise ReproductionError("no reproduction sample is stored; run the study first")
    sample = ReproductionSample.from_record(stored.payload)
    if sample.plan != plan.digest:
        raise ReproductionError("the stored sample is of another plan")
    resolver = StudyResolver.from_root(root)
    by_key = {c.key: c for c in plan.cells()}
    specs = plan.plans()
    differences: list[str] = []
    same_paths = 0
    for key, rank in sample.paths:
        cell = by_key[key]
        names = tuple(spec.name for spec in specs.get(key, ()))
        try:
            rows = read_cell_rows(store, cell, names)
        except RunnerError as exc:
            differences.append(f"path of {cell.short_hash}: {exc}")
            continue
        if rows.shape[0] == 0:
            differences.append(f"path of {cell.short_hash}: no stored path")
            continue
        position = min(math.floor(rank * rows.shape[0]), rows.shape[0] - 1)
        path_id = int(rows["path_id"][position])
        if _resimulate_path(resolver, cell, path_id) == npy_bytes(rows[position : position + 1]):
            same_paths += 1
        else:
            differences.append(f"path {path_id} of {cell.short_hash}")
    log(f"reproduction: {same_paths} of {len(sample.paths)} sampled paths identical")
    same_scenarios = 0
    for key in sample.scenarios:
        cell = by_key[key]
        try:
            rows = read_cell_rows(store, cell)
        except RunnerError as exc:
            differences.append(f"scenario {cell.short_hash}: {exc}")
            continue
        again = run_block(resolve_cell(resolver, cell), None).rows
        if npy_bytes(again) == npy_bytes(rows):
            same_scenarios += 1
        else:
            differences.append(f"scenario {cell.short_hash}")
    log(f"reproduction: {same_scenarios} of {len(sample.scenarios)} sampled scenarios identical")
    same_searches = _verify_searches(plan, store, root, sample.searches, workers, differences)
    log(f"reproduction: {same_searches} of {len(sample.searches)} sampled searches identical")
    twin = StudyStore(root, study_root=store.local / REBUILD_DIRECTORY)
    rebuild(twin)
    original = _published_files(store)
    rebuilt = _published_files(twin)
    same_files = 0
    for name, path in rebuilt.items():
        first = original.get(name)
        if first is not None and first.read_bytes() == path.read_bytes():
            same_files += 1
        else:
            differences.append(f"rebuilt file {name}")
    log(f"reproduction: {same_files} of {len(rebuilt)} rebuilt result files identical")
    verification = Verification(
        paths=len(sample.paths),
        paths_identical=same_paths,
        scenarios=len(sample.scenarios),
        scenarios_identical=same_scenarios,
        searches=len(sample.searches),
        searches_identical=same_searches,
        rebuilt_files=len(rebuilt),
        rebuilt_identical=same_files,
        differences=tuple(differences),
    )
    store.write_record(
        Envelope(VERIFICATION_KIND, 1, "", verification.as_record()),
        "verification",
        published=False,
    )
    return verification


def _verify_searches(
    plan: StudyPlan,
    store: StudyStore,
    root: Path,
    keys: Sequence[str],
    workers: int,
    differences: list[str],
) -> int:
    works = {w.key: w for w in plan.searches()}
    targets: dict[str, ReverseTarget] = {k: w.target for k, w in works.items()}
    model = shock_model(read_parameters(root / PARAMETER_FILE))
    pool = SearchPool(ResolverFactory(root), workers)
    same = 0
    try:
        for key in keys:
            work = works[key]
            target = work.target
            found = store.read_record(
                REVERSE_RECORD_KIND, target.short_hash, schema_version=REVERSE_SCHEMA_VERSION
            )
            flat = flat_outcome(store, work.flat_cell)
            if found is None or flat is None:
                differences.append(f"search {target.short_hash}: not stored")
                continue
            geometry = search_geometry(work.sobol)
            order = probe_order(store, work, geometry.directions.count, targets)
            result = reverse_search(
                target,
                pool.evaluator(target),
                model,
                geometry=geometry,
                order=order,
                flat_path=flat,
                replay_evaluator=pool.evaluator(target, full=True),
            )
            again = Envelope(
                REVERSE_RECORD_KIND, REVERSE_SCHEMA_VERSION, found.run_id, result.payload()
            )
            if again.text() == found.text():
                same += 1
            else:
                differences.append(f"search {target.short_hash}")
    finally:
        pool.close()
    return same


__all__ = [
    "REBUILD_DIRECTORY",
    "SAMPLE_KIND",
    "SAMPLE_PATHS",
    "SAMPLE_SCENARIOS",
    "SAMPLE_SEARCHES",
    "STATEMENT",
    "VERIFICATION_KIND",
    "ReproductionError",
    "ReproductionSample",
    "Verification",
    "draw_sample",
    "store_sample",
    "verify_reproduction",
]
