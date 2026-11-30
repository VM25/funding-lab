"""Study record of the dependence between default timing and close-out exposure.

``run_dependence_study`` computes, on one range of production paths of the exposure-only
run, for each book (the reference book and the control book), innovation law, intensity
preset and ``beta`` of the declared grid:

* the dependence measure ``W = sum_t E[w_t XE(t)] / sum_t E[w_t] E[XE(t)]`` of each dealer's
  netting set and pooled over both, on collateralised and uncollateralised exposure, for
  close-out periods of 1, 5 and 10 business days and each default-contingent move, with its
  delete-one-batch jackknife standard error, the batch count, a two-sided 95% normal
  interval and the event counts behind it (paths with a sampled default of the dealer
  within the horizon, with its exact interval, and paths with positive close-out exposure
  on some day; for the pooled measure the counts are summed over the two dealers, so a
  path counts once for each dealer);
* the expected credit loss of each dealer at the agreement's close-out period and no move,
  on both bases, with its standard error;
* the spread of both across the ten calibration sets: the same estimators on the same paths
  with the frozen scale curves of each set (set 0 is the production curve), reported as the
  value of each set, the minimum, the maximum and the standard deviation.

Paths are processed in blocks in identifier order; every sum is accumulated into the
batches of the whole range, so the record does not depend on the block size beyond
rounding. Every dealer of a book carries the same preset and ``beta``. The record carries
its schema version, a run identifier (the SHA-256 digest of the settings, the code version
and the checksums of every input), the root seed, the path range, the checksums of the
configuration, parameter and calibration files, and the checksum of the research protocol
when one is given. Amounts are USD millions; intensities per year.

The sign and size of the dependence measure are findings, not acceptance criteria.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Annotated, Any, Final

import numpy as np
import typer

from marginbound.calibration.parameters import DistributionName, read_parameters
from marginbound.config.schema import load_fund_config
from marginbound.counterparty.calibrate import (
    DEFAULT_DIRECTORY,
    MANIFEST_NAME,
    SCALES_FOLDER,
    load_scale_curves,
)
from marginbound.counterparty.estimators import (
    AGGREGATE,
    BATCH_COUNT,
    INTERVAL_LEVEL,
    DependenceAccumulator,
    DependenceMeasure,
    calibration_spread,
    clopper_pearson,
)
from marginbound.counterparty.exposure import netting_set_paths
from marginbound.counterparty.jump import assumption_label
from marginbound.counterparty.sampling import NO_DEFAULT, ThresholdSet, first_passage_days
from marginbound.counterparty.study import ROWS_PER_CHUNK, CounterpartyModel, DealerIntensity
from marginbound.counterparty.types import (
    BETA_GRID,
    BOOKS,
    CLOSE_OUT_PERIODS,
    DEALERS,
    DEFAULT_MOVES,
    INNOVATION_LAWS,
    INTENSITY_PRESETS,
    MARGIN_PERIOD_DAYS,
    RECOVERY_RATE,
    CounterpartyError,
    ExposureBasis,
    FloatArray,
    IntensityPreset,
    ScaleCurve,
    close_out_exposure,
    intensity_paths,
    intensity_preset,
)
from marginbound.market.paths import simulate
from marginbound.market.streams import PRODUCTION, ROOT_SEED, PathBlock

SCHEMA_VERSION: Final = 1
"""Schema version of the dependence study record."""
DEFAULT_OUTPUT: Final = Path("data/study/dependence")
DEFAULT_PARAMETERS: Final = Path("data/calibration/parameters.json")
BOOK_CONFIGURATIONS: Final[Mapping[str, Path]] = {
    "reference": Path("config/reference.json"),
    "right_way_control": Path("config/control.json"),
}
"""Configuration file of each book."""
STUDY_PATHS: Final = 1_000_000
"""Production paths of the principal study run."""
BLOCK_PATHS: Final = 20_000
"""Paths simulated and accumulated together."""


class DependenceStudyError(CounterpartyError):
    """Raised for invalid study settings or inputs."""


@dataclass(frozen=True, slots=True)
class DependenceStudySettings:
    """What the dependence study computes and on which paths.

    Attributes:
        books: Books, keys of ``configurations``.
        configurations: Configuration file of each book.
        laws: Innovation laws.
        regime: Covariance regime.
        presets: Intensity presets.
        betas: Dependence parameters.
        margin_periods: Close-out periods ``M`` of the dependence measure.
        moves: Default-contingent moves ``J`` of the dependence measure.
        n_paths: Production paths.
        start: Local index of the first production path.
        block_paths: Paths simulated and accumulated together.
        batches: Batches of the standard errors.
        recovery_rate: ``rho_R`` of the expected credit loss.
        root_seed: Root seed of every stream.
        parameters: Calibrated parameter file.
        calibration: Directory of the stored intensity calibration.
        protocol: Research protocol whose checksum the record cites; None to cite none.
    """

    books: tuple[str, ...] = BOOKS
    configurations: Mapping[str, Path] = field(default_factory=lambda: dict(BOOK_CONFIGURATIONS))
    laws: tuple[DistributionName, ...] = INNOVATION_LAWS
    regime: str = "full"
    presets: tuple[IntensityPreset, ...] = INTENSITY_PRESETS
    betas: tuple[float, ...] = BETA_GRID
    margin_periods: tuple[int, ...] = CLOSE_OUT_PERIODS
    moves: tuple[float, ...] = DEFAULT_MOVES
    n_paths: int = STUDY_PATHS
    start: int = 0
    block_paths: int = BLOCK_PATHS
    batches: int = BATCH_COUNT
    recovery_rate: float = RECOVERY_RATE
    root_seed: int = ROOT_SEED
    parameters: Path = DEFAULT_PARAMETERS
    calibration: Path = DEFAULT_DIRECTORY
    protocol: Path | None = None

    def __post_init__(self) -> None:
        if not self.books or any(book not in self.configurations for book in self.books):
            raise DependenceStudyError("every book needs a configuration file")
        if not self.laws or any(law not in INNOVATION_LAWS for law in self.laws):
            raise DependenceStudyError(f"laws must be among {INNOVATION_LAWS}")
        for name in ("presets", "betas", "margin_periods", "moves"):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values):
                raise DependenceStudyError(f"{name} are distinct and at least one")
        if self.n_paths < self.batches or self.batches < 2:
            raise DependenceStudyError("at least two batches and one path per batch")
        if self.block_paths < 1 or self.start < 0:
            raise DependenceStudyError("a positive block size and a non-negative start")
        for move in self.moves:
            assumption_label(move)

    def as_record(self) -> dict[str, Any]:
        """Plain-data form, part of the run identifier."""
        return {
            "books": list(self.books),
            "configurations": {book: self.configurations[book].as_posix() for book in self.books},
            "laws": list(self.laws),
            "regime": self.regime,
            "presets": [p.name for p in self.presets],
            "betas": list(self.betas),
            "margin_periods": list(self.margin_periods),
            "moves": list(self.moves),
            "n_paths": self.n_paths,
            "start": self.start,
            "batches": self.batches,
            "recovery_rate": self.recovery_rate,
            "root_seed": self.root_seed,
            "parameters": self.parameters.as_posix(),
            "calibration": self.calibration.as_posix(),
        }


# Accumulation -------------------------------------------------------------------------------

type _Case = tuple[str, float]
"""(preset name, beta)."""
type _Exposure = tuple[str, ExposureBasis, int, float]
"""(dealer, basis, close-out period, move)."""


@dataclass(slots=True)
class _Loss:
    """Sums of the path totals of the expected credit loss."""

    total: float = 0.0
    square: float = 0.0
    rows: int = 0

    def add(self, totals: FloatArray) -> None:
        self.total += math.fsum(totals.tolist())
        self.square += math.fsum((totals * totals).tolist())
        self.rows += int(totals.shape[0])

    def result(self) -> tuple[float, float]:
        mean = self.total / self.rows
        variance = max(self.square - self.rows * mean * mean, 0.0) / (self.rows - 1)
        return mean, math.sqrt(variance / self.rows)


@dataclass(slots=True)
class _BookLaw:
    """Accumulators of one book and law."""

    dependence: dict[tuple[_Case, ExposureBasis, int, float], DependenceAccumulator]
    spread: dict[tuple[_Case, int, ExposureBasis], DependenceAccumulator]
    losses: dict[tuple[_Case, int, str, ExposureBasis], _Loss]
    defaults: dict[tuple[_Case, str], int]
    exposed: dict[_Exposure, int]
    sets: tuple[int, ...]


def _curves(
    settings: DependenceStudySettings, law: DistributionName
) -> dict[_Case, tuple[ScaleCurve, ...]]:
    stored = load_scale_curves(law, settings.regime, directory=settings.calibration)
    curves: dict[_Case, tuple[ScaleCurve, ...]] = {}
    for preset in settings.presets:
        for beta in settings.betas:
            key = (preset.name, float(beta))
            if key not in stored:
                raise DependenceStudyError(
                    f"the stored calibration lacks {law} {settings.regime} {key}"
                )
            curves[key] = stored[key]
    return curves


def _accumulate(
    settings: DependenceStudySettings,
    model: CounterpartyModel,
    curves: Mapping[_Case, tuple[ScaleCurve, ...]],
    log: Callable[[str], None],
) -> _BookLaw:
    dealers: tuple[str, ...] = tuple(d for d in DEALERS if d in model.dealers)
    sets = tuple(range(min(len(c) for c in curves.values())))
    bases = tuple(ExposureBasis)
    rows = settings.n_paths
    horizon = model.timeline.horizon
    state = _BookLaw(
        dependence={
            (case, basis, m, j): DependenceAccumulator(
                dealers, rows, basis, batches=settings.batches, horizon=horizon
            )
            for case in curves
            for basis in bases
            for m in settings.margin_periods
            for j in settings.moves
        },
        spread={
            (case, k, basis): DependenceAccumulator(
                dealers, rows, basis, batches=settings.batches, horizon=horizon
            )
            for case in curves
            for k in sets
            for basis in bases
        },
        losses={
            (case, k, dealer, basis): _Loss()
            for case in curves
            for k in sets
            for dealer in dealers
            for basis in bases
        },
        defaults={(case, dealer): 0 for case in curves for dealer in dealers},
        exposed={
            (dealer, basis, m, j): 0
            for dealer in dealers
            for basis in bases
            for m in settings.margin_periods
            for j in settings.moves
        },
        sets=sets,
    )
    loss_share = 1.0 - settings.recovery_rate
    full = PathBlock(PRODUCTION, settings.start, rows)
    for block in full.chunks(settings.block_paths):
        market = simulate(model.market, block, root_seed=settings.root_seed)
        netting = netting_set_paths(model.exposure, market, chunk_size=ROWS_PER_CHUNK)
        distress = model.distress(market)
        thresholds = ThresholdSet.for_block(block, dealers, root_seed=settings.root_seed)
        exposures = {
            (dealer, m, j): close_out_exposure(
                netting[dealer], model.exposure.timing(dealer, m), horizon, j
            )
            for dealer in dealers
            for m in settings.margin_periods
            for j in settings.moves
        }
        reference = {
            dealer: close_out_exposure(
                netting[dealer], model.exposure.timing(dealer, None), horizon, 0.0
            )
            for dealer in dealers
        }
        for (dealer, m, j), exposure in exposures.items():
            for basis in bases:
                positive = np.any(exposure.exposure(basis)[:, 1:] > 0.0, axis=1)
                state.exposed[(dealer, basis, m, j)] += int(np.count_nonzero(positive))
        ids = block.path_ids
        for case, by_set in curves.items():
            for k in sets:
                base = intensity_paths(dealers[0], by_set[k], distress, model.timeline)
                weights = base.default_weights()
                terms = {"annual_intensity": base.annual_intensity, "beta": base.beta}
                for dealer in dealers:
                    for basis in bases:
                        values = reference[dealer].exposure(basis)
                        state.spread[(case, k, basis)].add_aligned(
                            dealer,
                            ids,
                            weights,
                            values,
                            margin_period=reference[dealer].margin_period,
                            move=0.0,
                            **terms,
                        )
                        totals = loss_share * (weights[:, 1:] * values[:, 1:]).sum(axis=1)
                        state.losses[(case, k, dealer, basis)].add(totals)
                if k != 0:
                    continue
                for dealer in dealers:
                    days = first_passage_days(base.cumulative, thresholds.of(dealer))
                    state.defaults[(case, dealer)] += int(np.count_nonzero(days > NO_DEFAULT))
                    for m in settings.margin_periods:
                        for j in settings.moves:
                            exposure = exposures[(dealer, m, j)]
                            for basis in bases:
                                state.dependence[(case, basis, m, j)].add_aligned(
                                    dealer,
                                    ids,
                                    weights,
                                    exposure.exposure(basis),
                                    margin_period=m,
                                    move=j,
                                    **terms,
                                )
        log(f"  paths {block.start + block.count - settings.start} of {rows}")
    return state


# Record -------------------------------------------------------------------------------------


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _measure_record(
    measure: DependenceMeasure,
    *,
    sampled_defaults: int,
    exposed_paths: int,
    rows: int | None,
) -> dict[str, Any]:
    """One measure with its counts; ``rows`` gives the sampled default probability its
    exact interval, None for the pooled measure, whose counts are summed over the dealers."""
    low, high = measure.interval(INTERVAL_LEVEL)
    interval = None if rows is None else clopper_pearson(sampled_defaults, rows)
    return {
        "dealer": measure.dealer,
        "basis": str(measure.basis),
        "margin_period": measure.margin_period,
        "move": measure.move,
        "assumption": measure.assumption,
        "value": _finite(measure.value),
        "standard_error": _finite(measure.standard_error),
        "interval": [_finite(low), _finite(high)],
        "interval_level": INTERVAL_LEVEL,
        "numerator": measure.numerator,
        "denominator": measure.denominator,
        "n_paths": measure.n_paths,
        "batches": measure.batches,
        "sampled_defaults": sampled_defaults,
        "sampled_default_interval": None if interval is None else [interval.lower, interval.upper],
        "sampled_default_interval_one_sided": None if interval is None else interval.one_sided,
        "paths_with_exposure": exposed_paths,
    }


def _spread_record(values: Mapping[int, float]) -> dict[str, Any]:
    spread = calibration_spread(values)
    return {
        "sets": list(spread.sets),
        "values": [_finite(v) for v in spread.values],
        "production": _finite(spread.production),
        "minimum": _finite(spread.minimum),
        "maximum": _finite(spread.maximum),
        "standard_deviation": _finite(spread.standard_deviation),
    }


def _book_law_record(
    settings: DependenceStudySettings,
    model: CounterpartyModel,
    state: _BookLaw,
) -> dict[str, Any]:
    dealers: tuple[str, ...] = tuple(d for d in DEALERS if d in model.dealers)
    rows = settings.n_paths
    bases = tuple(ExposureBasis)
    cases = []
    for preset in settings.presets:
        for beta in settings.betas:
            case = (preset.name, float(beta))
            sampled: dict[str, int] = {dealer: state.defaults[(case, dealer)] for dealer in dealers}
            sampled[AGGREGATE] = sum(sampled.values())
            dependence = []
            for basis in bases:
                for m in settings.margin_periods:
                    for j in settings.moves:
                        accumulator = state.dependence[(case, basis, m, j)]
                        for dealer in (*dealers, AGGREGATE):
                            exposed = (
                                sum(state.exposed[(d, basis, m, j)] for d in dealers)
                                if dealer == AGGREGATE
                                else state.exposed[(dealer, basis, m, j)]
                            )
                            dependence.append(
                                _measure_record(
                                    accumulator.result(dealer),
                                    sampled_defaults=sampled[dealer],
                                    exposed_paths=exposed,
                                    rows=None if dealer == AGGREGATE else rows,
                                )
                            )
            losses = []
            spread: dict[str, Any] = {}
            for dealer in dealers:
                for basis in bases:
                    by_set = {
                        k: state.losses[(case, k, dealer, basis)].result() for k in state.sets
                    }
                    mean, error = by_set[0]
                    losses.append(
                        {
                            "dealer": dealer,
                            "basis": str(basis),
                            "recovery_rate": settings.recovery_rate,
                            "expected_loss": mean,
                            "standard_error": error,
                            "n_paths": rows,
                            "calibration_spread": _spread_record(
                                {k: v[0] for k, v in by_set.items()}
                            ),
                        }
                    )
            for basis in bases:
                for dealer in (*dealers, AGGREGATE):
                    values = {
                        k: state.spread[(case, k, basis)].result(dealer).value for k in state.sets
                    }
                    spread.setdefault(dealer, {})[str(basis)] = _spread_record(values)
            cases.append(
                {
                    "preset": preset.name,
                    "annual_intensity": preset.annual_intensity,
                    "synthetic": preset.synthetic,
                    "beta": float(beta),
                    "dependence": dependence,
                    "expected_credit_loss": losses,
                    "dependence_across_calibration_sets": spread,
                }
            )
    return {
        "law": model.law,
        "regime": model.regime,
        "dealers": list(dealers),
        "reference_margin_period": {
            dealer: model.exposure.timing(dealer, None).margin_period for dealer in dealers
        },
        "calibration_sets": list(state.sets),
        "cases": cases,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _version() -> str:
    try:
        return metadata.version("marginbound")
    except metadata.PackageNotFoundError:
        return "unknown"


def _inputs(settings: DependenceStudySettings) -> dict[str, Any]:
    scales = {
        f"{law}-{settings.regime}": _sha256(
            settings.calibration / SCALES_FOLDER / f"{law}-{settings.regime}.json"
        )
        for law in settings.laws
    }
    return {
        "configurations": {
            book: {
                "path": settings.configurations[book].as_posix(),
                "sha256": _sha256(settings.configurations[book]),
            }
            for book in settings.books
        },
        "parameters": {
            "path": settings.parameters.as_posix(),
            "sha256": _sha256(settings.parameters),
        },
        "calibration": {
            "directory": settings.calibration.as_posix(),
            "manifest_sha256": _sha256(settings.calibration / MANIFEST_NAME),
            "scales_sha256": scales,
        },
        "protocol": (None if settings.protocol is None else {"sha256": _sha256(settings.protocol)}),
    }


def run_identifier(settings: DependenceStudySettings) -> str:
    """SHA-256 digest of the settings, the code version and the checksums of the inputs."""
    content = {
        "schema_version": SCHEMA_VERSION,
        "settings": settings.as_record(),
        "inputs": _inputs(settings),
        "version": _version(),
    }
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dependence_study(
    settings: DependenceStudySettings, *, log: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """Compute the dependence study record.

    Raises:
        DependenceStudyError: If the stored calibration lacks a case of the settings.
        CalibrationRunError: If the stored calibration cannot be read.
    """
    note = log if log is not None else (lambda _: None)
    parameters = read_parameters(settings.parameters)
    books = []
    for book in settings.books:
        configuration = load_fund_config(settings.configurations[book])
        laws = []
        for law in settings.laws:
            note(f"{book} {law} {settings.regime}")
            curves = _curves(settings, law)
            first = settings.presets[0]
            model = CounterpartyModel.build(
                configuration,
                parameters,
                [DealerIntensity(dealer, first, float(settings.betas[0])) for dealer in DEALERS],
                regime=settings.regime,
                law=law,
                directory=settings.calibration,
                root_seed=settings.root_seed,
            )
            state = _accumulate(settings, model, curves, note)
            laws.append(_book_law_record(settings, model, state))
        books.append({"book": book, "laws": laws})
    first_id = PRODUCTION.path_id(settings.start)
    return {
        "schema_version": SCHEMA_VERSION,
        "content": "dependence between default timing and close-out exposure",
        "run_id": run_identifier(settings),
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "root_seed": settings.root_seed,
        "sample": {
            "purpose": PRODUCTION.label,
            "first_path_id": first_id,
            "last_path_id": first_id + settings.n_paths - 1,
            "n_paths": settings.n_paths,
            "batches": settings.batches,
        },
        "settings": settings.as_record(),
        "inputs": _inputs(settings),
        "version": _version(),
        "reference_margin_period_days": MARGIN_PERIOD_DAYS,
        "books": books,
    }


def write_record(record: Mapping[str, Any], out_dir: Path = DEFAULT_OUTPUT) -> Path:
    """Write a study record as ``dependence-<run identifier>.json``; returns its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"dependence-{record['run_id'][:16]}.json"
    path.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    return path


def read_record(path: Path) -> dict[str, Any]:
    """Read a study record.

    Raises:
        DependenceStudyError: If the file cannot be read or has another schema.
    """
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DependenceStudyError(f"cannot read {path}: {exc}") from exc
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        raise DependenceStudyError(f"{path} has an unexpected schema")
    return record


# Command line -------------------------------------------------------------------------------

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Run a study.")


@app.command()
def study(
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Directory of the study records.")
    ] = DEFAULT_OUTPUT,
    paths: Annotated[int, typer.Option("--paths", min=2, help="Production paths.")] = STUDY_PATHS,
    start: Annotated[int, typer.Option("--start", min=0, help="First production path.")] = 0,
    block: Annotated[int, typer.Option("--block", min=1, help="Paths per block.")] = BLOCK_PATHS,
    law: Annotated[list[str] | None, typer.Option("--law", help="Innovation law.")] = None,
    regime: Annotated[str, typer.Option("--regime", help="Covariance regime.")] = "full",
    preset: Annotated[list[str] | None, typer.Option("--preset", help="Intensity preset.")] = None,
    calibration: Annotated[
        Path, typer.Option("--calibration", help="Directory of the intensity calibration.")
    ] = DEFAULT_DIRECTORY,
    protocol: Annotated[
        Path | None, typer.Option("--protocol", help="Research protocol file to cite.")
    ] = None,
) -> None:
    """Dependence between default timing and close-out exposure for both books."""
    laws: tuple[DistributionName, ...] = INNOVATION_LAWS
    if law:
        chosen = [item for item in INNOVATION_LAWS if item in law]
        if len(chosen) != len(set(law)):
            raise typer.BadParameter(f"laws must be among {INNOVATION_LAWS}")
        laws = tuple(chosen)
    settings = DependenceStudySettings(
        laws=laws,
        regime=regime,
        presets=tuple(intensity_preset(p) for p in preset) if preset else INTENSITY_PRESETS,
        n_paths=paths,
        start=start,
        block_paths=block,
        calibration=calibration,
        protocol=protocol,
    )
    record = dependence_study(settings, log=typer.echo)
    typer.echo(f"wrote {write_record(record, out_dir)}")


__all__ = [
    "BOOK_CONFIGURATIONS",
    "SCHEMA_VERSION",
    "DependenceStudyError",
    "DependenceStudySettings",
    "app",
    "dependence_study",
    "read_record",
    "run_identifier",
    "write_record",
]
