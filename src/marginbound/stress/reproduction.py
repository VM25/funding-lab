"""Sample-based verification of the study's stored results.

Before the principal run the plan declares a fixed sample of paths, deterministic
scenarios and searches, chosen by a seeded draw from the plan alone (``draw_sample``), and
stores it with the study. ``verify_reproduction`` then:

* simulates every sampled path and scenario again from the inputs and compares its summary
  row with the stored row;
* runs every sampled search again (with the probe order of its stored predecessors) and
  compares its record with the stored one;
* rebuilds every aggregate, comparison, study record and the claim register from the
  stored per-path records into a separate store and compares every file with the stored
  results.

Bit-for-bit agreement is defined on the reference platform only: the operating system and
processor architecture on which the stored sample was generated, recorded with the sample
(``Platform``). On that platform every comparison is bit for bit (byte for byte for the
records). On any other platform floating-point results may differ in their last digits, so
numbers are compared within ``RELATIVE_TOLERANCE`` and ``ABSOLUTE_TOLERANCE`` and every
other value exactly, and the verification states that bit-for-bit agreement is defined for
the reference platform only.

A sampled cell computed again after the study ran (``marginbound.stress.recompute``) and a
sampled search repeated with the full scan (``marginbound.stress.searching``) are compared
with their current records: the cell's rows of its latest computation, and the search run
again with the full scan against the record that supersedes the earlier one. The
verification lists them and says so in its statement.

This is sample-based verification: it checks a declared sample of the computation and the
derivation of every reported figure from the stored records. It is not a full
computational reproduction of the study and is never described as one.
"""

from __future__ import annotations

import json
import math
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from marginbound.calibration.parameters import read_parameters
from marginbound.market.streams import PRODUCTION, ROOT_SEED, stream_key
from marginbound.reporting.manifest import Envelope
from marginbound.stress.cells import Cell, ReverseTarget
from marginbound.stress.recompute import DONE, recomputation_record
from marginbound.stress.reverse import (
    REVERSE_RECORD_KIND,
    REVERSE_SCHEMA_VERSION,
    SUPERSEDES,
    SearchMethod,
    SearchSettings,
    reverse_search,
    search_geometry,
    shock_model,
    without_supersession,
)
from marginbound.stress.runner import RunnerError, read_cell_rows, resolve_cell, run_block, run_ids
from marginbound.stress.scenarios import PARAMETER_FILE, ResolverFactory, StudyResolver
from marginbound.stress.searching import SearchPool, current_search, flat_outcome, probe_order
from marginbound.stress.storage import StudyStore, npy_bytes
from marginbound.stress.study import StudyPlan
from marginbound.stress.summary import SUMMARY_DTYPE, SummaryArray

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
    "simulated again and compared with the stored records, and every aggregate, comparison "
    "and the claim register were rebuilt from the stored per-path records and compared with "
    "the stored results; this is not a full computational reproduction of the study"
)
"""What the verification is; ``comparison_statement`` adds how it compared."""
RELATIVE_TOLERANCE: Final = 1e-9
"""Relative tolerance of a number compared off the reference platform."""
ABSOLUTE_TOLERANCE: Final = 1e-12
"""Absolute tolerance of a number compared off the reference platform."""
BIT_FOR_BIT: Final = "bit_for_bit"
WITHIN_TOLERANCE: Final = "within_tolerance"


@dataclass(frozen=True, slots=True)
class Platform:
    """An operating system and processor architecture.

    Attributes:
        system: Operating system name (``platform.system()``).
        machine: Processor architecture (``platform.machine()``).
    """

    system: str
    machine: str

    def __post_init__(self) -> None:
        if not (self.system.strip() and self.machine.strip()):
            raise ReproductionError("a platform names its system and processor architecture")

    @classmethod
    def current(cls) -> Platform:
        """The platform of this process."""
        return cls(platform.system(), platform.machine())

    @classmethod
    def parse(cls, text: str) -> Platform:
        """The platform of a text ``system/machine``, such as ``Darwin/arm64``.

        Raises:
            ReproductionError: If the text is not of that form.
        """
        system, sep, machine = text.partition("/")
        if not sep:
            raise ReproductionError(f"a platform is system/machine, got {text!r}")
        return cls(system.strip(), machine.strip())

    @property
    def text(self) -> str:
        """``system/machine``."""
        return f"{self.system}/{self.machine}"

    def as_record(self) -> dict[str, str]:
        """Plain-data form."""
        return {"system": self.system, "machine": self.machine}


def comparison_statement(reference: Platform, current: Platform) -> str:
    """What the comparisons of a verification on ``current`` mean."""
    if reference == current:
        return (
            f"run on the reference platform {reference.text}, on which the stored sample was "
            "generated: every re-simulated path, scenario and search and every rebuilt file "
            "was compared bit for bit"
        )
    return (
        f"run on {current.text}, not on the reference platform {reference.text} on which the "
        "stored sample was generated: bit-for-bit agreement is defined for the reference "
        "platform only, so numbers were compared within a relative tolerance of "
        f"{RELATIVE_TOLERANCE!r} and an absolute tolerance of {ABSOLUTE_TOLERANCE!r} and "
        "every other value exactly"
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
        platform: Platform on which the stored sample was generated; None when not
            recorded.
    """

    plan: str
    paths: tuple[tuple[str, float], ...]
    scenarios: tuple[str, ...]
    searches: tuple[str, ...]
    platform: Platform | None = None

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        record: dict[str, object] = {
            "plan": self.plan,
            "source": f"{SAMPLE_SOURCE}.{self.plan[:16]}",
            "paths": [{"cell": cell, "rank": rank} for cell, rank in self.paths],
            "scenarios": list(self.scenarios),
            "searches": list(self.searches),
        }
        if self.platform is not None:
            record["platform"] = self.platform.as_record()
        return record

    def draw(self) -> ReproductionSample:
        """The sample without its platform: what the draw gives."""
        return ReproductionSample(self.plan, self.paths, self.scenarios, self.searches)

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
            found = payload.get("platform")
            if found is not None and not isinstance(found, Mapping):
                raise ReproductionError("a stored platform is a mapping")
            return cls(
                plan=str(payload["plan"]),
                paths=tuple((str(item["cell"]), float(item["rank"])) for item in paths),
                scenarios=tuple(str(v) for v in scenarios),
                searches=tuple(str(v) for v in searches),
                platform=(
                    None if found is None else Platform(str(found["system"]), str(found["machine"]))
                ),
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


def store_sample(
    store: StudyStore, plan: StudyPlan, *, generated_on: Platform | None = None
) -> ReproductionSample:
    """Store the plan's sample with the platform its paths are generated on (this
    process's when ``generated_on`` is None), or check the stored one.

    Raises:
        ReproductionError: If the stored sample is of another plan or differs.
    """
    sample = draw_sample(plan)
    stored = store.read_record(SAMPLE_KIND, SAMPLE_RECORD)
    if stored is None:
        where = Platform.current() if generated_on is None else generated_on
        recorded = ReproductionSample(
            sample.plan, sample.paths, sample.scenarios, sample.searches, where
        )
        store.write_record(Envelope(SAMPLE_KIND, 1, "", recorded.as_record()), SAMPLE_RECORD)
        return recorded
    found = ReproductionSample.from_record(stored.payload)
    if found.draw() != sample:
        raise ReproductionError("the stored reproduction sample is not the plan's")
    return found


def record_platform(store: StudyStore, generated_on: Platform) -> ReproductionSample:
    """Record on the stored sample the platform on which it was generated; a sample that
    records it already must record the same one.

    Raises:
        ReproductionError: If no sample is stored or it records another platform.
    """
    stored = store.read_record(SAMPLE_KIND, SAMPLE_RECORD)
    if stored is None:
        raise ReproductionError("no reproduction sample is stored; run the study first")
    found = ReproductionSample.from_record(stored.payload)
    if found.platform is not None:
        if found.platform != generated_on:
            raise ReproductionError(
                f"the stored sample was generated on {found.platform.text}, "
                f"not on {generated_on.text}"
            )
        return found
    recorded = ReproductionSample(
        found.plan, found.paths, found.scenarios, found.searches, generated_on
    )
    store.write_record(
        Envelope(SAMPLE_KIND, stored.schema_version, stored.run_id, recorded.as_record()),
        SAMPLE_RECORD,
    )
    return recorded


@dataclass(frozen=True, slots=True)
class Verification:
    """Outcome of a verification.

    Attributes:
        paths: Sampled paths compared.
        paths_matching: Of those, matching the stored rows (bit for bit on the reference
            platform, within the tolerance elsewhere).
        scenarios: Sampled scenarios compared.
        scenarios_matching: Of those, matching.
        searches: Sampled searches compared.
        searches_matching: Of those, matching.
        rebuilt_files: Result files rebuilt and compared.
        rebuilt_matching: Of those, matching.
        differences: What differed.
        reference_platform: Platform on which the stored sample was generated.
        platform: Platform of this verification.
        current_records: Sampled cells computed again and sampled searches repeated after
            the study ran, each compared with its current record, as statements.
        rebuilt_not_published: Rebuilt files of folders that are not published and are
            absent from the results compared with, counted and not compared.
    """

    paths: int
    paths_matching: int
    scenarios: int
    scenarios_matching: int
    searches: int
    searches_matching: int
    rebuilt_files: int
    rebuilt_matching: int
    differences: tuple[str, ...]
    reference_platform: Platform
    platform: Platform
    current_records: tuple[str, ...] = ()
    rebuilt_not_published: int = 0

    @property
    def passed(self) -> bool:
        """True when everything compared matches."""
        return not self.differences

    @property
    def bit_for_bit(self) -> bool:
        """True on the reference platform, where every comparison is bit for bit."""
        return self.platform == self.reference_platform

    @property
    def comparison(self) -> str:
        """``bit_for_bit`` on the reference platform, ``within_tolerance`` elsewhere."""
        return BIT_FOR_BIT if self.bit_for_bit else WITHIN_TOLERANCE

    @property
    def statement(self) -> str:
        """Plain statement of what this verification is and how it compared."""
        text = f"{STATEMENT}; {comparison_statement(self.reference_platform, self.platform)}"
        if self.current_records:
            text += (
                f"; {len(self.current_records)} sampled records were computed again or "
                "repeated after the study ran, and each was compared with its current record"
            )
        return text

    def as_record(self) -> dict[str, object]:
        """Plain-data form."""
        return {
            "paths": self.paths,
            "paths_matching": self.paths_matching,
            "scenarios": self.scenarios,
            "scenarios_matching": self.scenarios_matching,
            "searches": self.searches,
            "searches_matching": self.searches_matching,
            "rebuilt_files": self.rebuilt_files,
            "rebuilt_matching": self.rebuilt_matching,
            "rebuilt_not_published": self.rebuilt_not_published,
            "differences": list(self.differences),
            "passed": self.passed,
            "reference_platform": self.reference_platform.as_record(),
            "platform": self.platform.as_record(),
            "comparison": self.comparison,
            "current_records": list(self.current_records),
            "tolerance": None
            if self.bit_for_bit
            else {"relative": RELATIVE_TOLERANCE, "absolute": ABSOLUTE_TOLERANCE},
            "statement": self.statement,
        }


def _close(first: float, second: float) -> bool:
    if math.isnan(first) or math.isnan(second):
        return math.isnan(first) and math.isnan(second)
    return math.isclose(first, second, rel_tol=RELATIVE_TOLERANCE, abs_tol=ABSOLUTE_TOLERANCE)


def rows_match(first: SummaryArray, second: SummaryArray, *, exact: bool) -> bool:
    """Whether two blocks of summary rows match: bit for bit when ``exact``, otherwise
    every floating-point column within the tolerance and every other column exactly."""
    if exact:
        return npy_bytes(first) == npy_bytes(second)
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    for name in SUMMARY_DTYPE.names or ():
        a, b = first[name], second[name]
        if np.issubdtype(a.dtype, np.floating):
            if not np.allclose(
                a, b, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE, equal_nan=True
            ):
                return False
        elif not np.array_equal(a, b):
            return False
    return True


def values_match(first: object, second: object) -> bool:
    """Whether two plain-data values match: numbers within the tolerance, every other
    value exactly, mappings key by key and lists item by item."""
    numbers = (int, float)
    if isinstance(first, bool) or isinstance(second, bool):
        return first is second
    if isinstance(first, numbers) and isinstance(second, numbers):
        return _close(float(first), float(second))
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        return first.keys() == second.keys() and all(
            values_match(first[k], second[k]) for k in first
        )
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(
            values_match(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def texts_match(first: str | bytes, second: str | bytes, *, exact: bool) -> bool:
    """Whether two stored records match: byte for byte when ``exact``, otherwise as
    JSON values by ``values_match``."""
    a = first.encode("utf-8") if isinstance(first, str) else first
    b = second.encode("utf-8") if isinstance(second, str) else second
    if exact or a == b:
        return a == b
    try:
        return values_match(json.loads(a), json.loads(b))
    except ValueError:
        return False


def _resimulate_path(resolver: StudyResolver, cell: Cell, path_id: int) -> SummaryArray:
    inputs = resolve_cell(resolver, cell)
    return run_ids(inputs, [path_id]).rows


def _published_files(base: Path) -> dict[str, Path]:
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
    generated_on: Platform | None = None,
    current: Platform | None = None,
    results: Path | None = None,
    not_published: Sequence[str] = (),
    log: Callable[[str], None] = lambda line: None,
) -> Verification:
    """Verify the stored results on the declared sample and by rebuilding every result:
    bit for bit on the platform on which the stored sample was generated, within the
    tolerance on any other.

    Args:
        plan: The plan.
        store: Storage of the study.
        root: Repository root.
        rebuild: Builds every result of the plan from ``store`` into the store given.
        workers: Worker processes of the sampled searches (0 runs them in this process).
        generated_on: Platform on which the stored sample was generated, recorded on a
            stored sample that does not record it; it must equal the one recorded.
        current: Platform of this verification; this process's when None.
        results: Folder of the stored results the rebuilt ones are compared with;
            ``store.public`` when None (another folder when the store was restored from the
            published records).
        not_published: Top-level folders of results that are not published: a rebuilt file
            of one of them that is absent from ``results`` is counted, not compared.
        log: Receives one line per stage.

    Raises:
        ReproductionError: If no sample is stored, it is of another plan, or the platform
            it was generated on is neither recorded nor given.
    """
    stored = store.read_record(SAMPLE_KIND, SAMPLE_RECORD)
    if stored is None:
        raise ReproductionError("no reproduction sample is stored; run the study first")
    sample = ReproductionSample.from_record(stored.payload)
    if sample.plan != plan.digest:
        raise ReproductionError("the stored sample is of another plan")
    if generated_on is not None:
        sample = record_platform(store, generated_on)
    reference = sample.platform
    if reference is None:
        raise ReproductionError(
            "the platform on which the stored sample was generated is not recorded; give it"
        )
    here = Platform.current() if current is None else current
    exact = here == reference
    log(f"reproduction: {comparison_statement(reference, here)}")
    resolver = StudyResolver.from_root(root)
    by_key = {c.key: c for c in plan.cells()}
    specs = plan.plans()
    differences: list[str] = []
    latest_records: dict[str, str] = {}
    same_paths = 0
    for key, rank in sample.paths:
        cell = by_key[key]
        note = recomputed_note(store, cell)
        if note is not None:
            latest_records.setdefault(cell.short_hash, note)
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
        again = _resimulate_path(resolver, cell, path_id)
        if rows_match(again, rows[position : position + 1], exact=exact):
            same_paths += 1
        else:
            differences.append(f"path {path_id} of {cell.short_hash}")
    log(f"reproduction: {same_paths} of {len(sample.paths)} sampled paths match")
    same_scenarios = 0
    for key in sample.scenarios:
        cell = by_key[key]
        try:
            rows = read_cell_rows(store, cell)
        except RunnerError as exc:
            differences.append(f"scenario {cell.short_hash}: {exc}")
            continue
        if rows_match(run_block(resolve_cell(resolver, cell), None).rows, rows, exact=exact):
            same_scenarios += 1
        else:
            differences.append(f"scenario {cell.short_hash}")
    log(f"reproduction: {same_scenarios} of {len(sample.scenarios)} sampled scenarios match")
    same_searches = _verify_searches(
        plan, store, root, sample.searches, workers, differences, latest_records, exact=exact
    )
    log(f"reproduction: {same_searches} of {len(sample.searches)} sampled searches match")
    twin = StudyStore(root, study_root=store.local / REBUILD_DIRECTORY)
    rebuild(twin)
    original = _published_files(store.public if results is None else results)
    rebuilt = _published_files(twin.public)
    same_files = 0
    unpublished = 0
    for name, path in rebuilt.items():
        first = original.get(name)
        if first is None and name.split("/", 1)[0] in not_published:
            unpublished += 1
        elif first is not None and texts_match(first.read_bytes(), path.read_bytes(), exact=exact):
            same_files += 1
        else:
            differences.append(f"rebuilt file {name}")
    compared = len(rebuilt) - unpublished
    log(f"reproduction: {same_files} of {compared} rebuilt result files match")
    if unpublished:
        log(f"reproduction: {unpublished} rebuilt files of unpublished folders not compared")
    verification = Verification(
        paths=len(sample.paths),
        paths_matching=same_paths,
        scenarios=len(sample.scenarios),
        scenarios_matching=same_scenarios,
        searches=len(sample.searches),
        searches_matching=same_searches,
        rebuilt_files=compared,
        rebuilt_matching=same_files,
        differences=tuple(differences),
        reference_platform=reference,
        platform=here,
        current_records=tuple(latest_records.values()),
        rebuilt_not_published=unpublished,
    )
    store.write_record(
        Envelope(VERIFICATION_KIND, 1, "", verification.as_record()),
        "verification",
        published=False,
    )
    return verification


def recomputed_note(store: StudyStore, cell: Cell) -> str | None:
    """Statement that a sampled cell's rows are those of its latest computation again;
    None for a cell never computed again."""
    done = [e for e in recomputation_record(store, cell) if e.get("state") == DONE]
    if not done:
        return None
    latest = done[-1]
    return (
        f"cell {cell.short_hash}: compared with the rows of its computation again "
        f"{latest.get('index')} at code {str(latest.get('code_version'))[:16]} "
        f"({latest.get('reason')})"
    )


def _verify_searches(
    plan: StudyPlan,
    store: StudyStore,
    root: Path,
    keys: Sequence[str],
    workers: int,
    differences: list[str],
    latest_records: dict[str, str],
    *,
    exact: bool = True,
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
            latest = current_search(store, target)
            if latest is not None and latest[1] != target.short_hash:
                payload, name = latest
                result = reverse_search(
                    target,
                    pool.evaluator(target),
                    model,
                    geometry=geometry,
                    settings=SearchSettings(method=SearchMethod.FULL_SCAN),
                    flat_path=flat,
                    replay_evaluator=pool.evaluator(target, full=True),
                )
                stored = store.read_record(
                    REVERSE_RECORD_KIND, name, schema_version=REVERSE_SCHEMA_VERSION
                )
                run_id = found.run_id if stored is None else stored.run_id
                repeated = {**result.payload(), SUPERSEDES: payload.get(SUPERSEDES)}
                again = Envelope(REVERSE_RECORD_KIND, REVERSE_SCHEMA_VERSION, run_id, repeated)
                written = Envelope(REVERSE_RECORD_KIND, REVERSE_SCHEMA_VERSION, run_id, payload)
                latest_records.setdefault(
                    target.short_hash,
                    f"search {target.short_hash}: repeated with the full scan and compared "
                    f"with its current record {REVERSE_RECORD_KIND}/{name}",
                )
            else:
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
                written = Envelope(
                    found.kind,
                    found.schema_version,
                    found.run_id,
                    without_supersession(found.payload),
                )
            if texts_match(again.text(), written.text(), exact=exact):
                same += 1
            else:
                differences.append(f"search {target.short_hash}")
    finally:
        pool.close()
    return same


__all__ = [
    "ABSOLUTE_TOLERANCE",
    "BIT_FOR_BIT",
    "REBUILD_DIRECTORY",
    "RELATIVE_TOLERANCE",
    "SAMPLE_KIND",
    "SAMPLE_PATHS",
    "SAMPLE_SCENARIOS",
    "SAMPLE_SEARCHES",
    "STATEMENT",
    "VERIFICATION_KIND",
    "WITHIN_TOLERANCE",
    "Platform",
    "ReproductionError",
    "ReproductionSample",
    "Verification",
    "comparison_statement",
    "draw_sample",
    "recomputed_note",
    "record_platform",
    "rows_match",
    "store_sample",
    "texts_match",
    "values_match",
    "verify_reproduction",
]
