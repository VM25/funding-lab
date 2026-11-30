"""Calibration of the default-intensity scales and the distress-index tables.

Run with ``python -m marginbound.counterparty.calibrate run``. For every innovation law,
covariance regime (the calm regime included), intensity preset and ``beta`` of the
declared grid the run produces:

* under the Student-t, the table of the distribution of the cumulative sell-off of each
  regime, from the distress-table stream, with its Kolmogorov distances;
* the day-by-day scale ``a(t)`` solved on each of the ten calibration sets, with every
  root's residual and bracket; set 0 is the frozen scale, sets 1 to 9 measure the
  calibration uncertainty;
* the out-of-sample verification of every scale on the verification set;
* the terminal-only constant scale, for comparison only;
* the reported quantities: the time profile of the scale against
  ``exp(-beta^2 (t - 1) / 60)``, the cross-path coefficient of variation of the horizon
  default probability, the distribution of the default day given a default, and the ratio
  of the joint default probability of two dealers to the product of their marginals for
  every pair of ``beta`` values, with delete-one-batch jackknife standard errors.

Layout of the output directory (``data/calibration/intensity`` by default):

``manifest.json``
    Schema version, root seed, checksums of the parameter and configuration files, the
    grid, the declared grid of laws, regimes, presets and ``beta``, every sample (purpose,
    first global path identifier, path count), numerical settings, package versions, a
    verification summary and the SHA-256 checksum of every other file.
``run_record.json``
    Wall times of the run and the worker count; not part of the numerical output.
``distress/student_t-<regime>.json``, ``.ranks.npy``, ``.values.npy``
    Distress table of a regime: metadata and per-day diagnostics; the ranks (1-based) of
    the stored order statistics; their values, shape (days + 1, knots), row ``t`` for day
    ``t``.
``scales/<law>-<regime>.json``
    For each preset and ``beta``: the target curve, the approximation, and per
    calibration set the scale (days 0 to 30, 0 at day 0), its root records, its
    verification and the reported quantities; the terminal-only scale; and per preset the
    joint-default ratio matrices.

Every number in these files is a deterministic function of the root seed, the parameter
file and the configuration: it does not depend on the worker count or on the order in
which jobs complete.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from importlib import metadata
from multiprocessing import get_context
from pathlib import Path
from typing import Annotated, Any, Final

import numpy as np
import numpy.typing as npt
import scipy
import typer

from marginbound.calibration.parameters import DistributionName, read_parameters
from marginbound.config.schema import load_fund_config
from marginbound.counterparty.distress import (
    FOURIER_POINTS,
    FOURIER_STEP,
    TABLE_BODY_SPACING,
    TABLE_TAIL_SPACING,
    ClipCounts,
    DistressTable,
    distress_index,
    distress_values,
    read_distress_table,
    sell_off,
    table_stem,
    tabulate_distress,
    write_distress_table,
)
from marginbound.counterparty.intensity import (
    ProductAccumulator,
    coefficient_of_variation,
    coefficient_of_variation_vector,
    default_day_distribution,
    joint_ratio_matrix,
    mean_default_day,
    scale_approximation,
    scale_profile,
    target_default_day_distribution,
    total_variation,
)
from marginbound.counterparty.matching import (
    VERIFICATION_BATCH_PATHS,
    CurveAccumulator,
    MatchingResult,
    VerificationResult,
    batches,
    match_survival_curve,
    match_terminal_only,
)
from marginbound.counterparty.types import (
    BETA_GRID,
    CALIBRATION_PATHS,
    CALIBRATION_SETS,
    COVARIANCE_REGIMES,
    DISTRESS_HORIZON_DAYS,
    DISTRESS_INDEX_CLIP,
    DISTRESS_TABLE_PATHS,
    HORIZON_DAYS,
    INNOVATION_LAWS,
    INTENSITY_PRESETS,
    OPTIONAL_COVARIANCE_REGIMES,
    ROOT_RESIDUAL_TOLERANCE,
    VERIFICATION_PATHS,
    VERIFICATION_RELATIVE_TOLERANCE,
    VERIFICATION_STANDARD_ERRORS,
    CounterpartyError,
    CounterpartyTimeline,
    DistressIndex,
    IntensityPreset,
    ScaleCurve,
    intensity_preset,
)
from marginbound.market.calendar import simulation_grid
from marginbound.market.paths import (
    EquityPaths,
    MarketModel,
    MarketPaths,
    configured_market_model,
    simulate_equity,
)
from marginbound.market.streams import (
    DISTRESS_TABLE,
    ROOT_SEED,
    VERIFICATION,
    PathBlock,
    Purpose,
    Source,
    calibration_set,
)

FloatArray = npt.NDArray[np.float64]

SCHEMA_VERSION: Final = 1
"""Schema version of the files of the intensity calibration."""
DEFAULT_DIRECTORY: Final = Path("data/calibration/intensity")
DEFAULT_CONFIGURATION: Final = Path("config/reference.json")
DEFAULT_PARAMETERS: Final = Path("data/calibration/parameters.json")
MANIFEST_NAME: Final = "manifest.json"
RUN_RECORD_NAME: Final = "run_record.json"
DISTRESS_FOLDER: Final = "distress"
SCALES_FOLDER: Final = "scales"
CALIBRATION_CHUNK_PATHS: Final = 200_000
"""Calibration paths whose distress index is computed at a time."""
CALIBRATION_TABLE_DAYS_PER_PASS: Final = 10
"""Days sorted per generation pass of a distress table in the calibration run."""
VERIFICATION_GROUP_BATCHES: Final = 10
"""Verification batches processed by one job; groups are merged in path order."""
DEFAULT_WORKERS: Final = 5
INDEX_DAYS: Final = HORIZON_DAYS - 1
"""The intensity of day ``t`` uses ``Z_{t-1}``: days 0 to 29 of the index are needed."""
ALL_REGIMES: Final = (*COVARIANCE_REGIMES, *OPTIONAL_COVARIANCE_REGIMES)


class CalibrationRunError(CounterpartyError):
    """Raised for invalid calibration settings or unreadable calibration files."""


@dataclass(frozen=True, slots=True)
class CalibrationSettings:
    """What an intensity calibration run computes and on how many paths.

    Attributes:
        laws: Innovation laws.
        regimes: Covariance regimes.
        presets: Intensity presets.
        betas: Dependence parameters.
        table_paths: Paths of each distress table.
        calibration_paths: Paths of each calibration set.
        calibration_sets: Number of calibration sets, 1 to 10; set 0 is the frozen scale.
        verification_paths: Paths of the verification set.
        root_seed: Root seed of every stream.
        chunk_paths: Calibration paths whose index is computed at a time.
        batch_paths: Verification paths per batch of the moment accumulation.
        table_days_per_pass: Days sorted per generation pass of a table.
        configuration: Fund configuration file (its time grid is used).
        parameters: Calibrated parameter file.
    """

    laws: tuple[DistributionName, ...] = INNOVATION_LAWS
    regimes: tuple[str, ...] = ALL_REGIMES
    presets: tuple[IntensityPreset, ...] = INTENSITY_PRESETS
    betas: tuple[float, ...] = BETA_GRID
    table_paths: int = DISTRESS_TABLE_PATHS
    calibration_paths: int = CALIBRATION_PATHS
    calibration_sets: int = CALIBRATION_SETS
    verification_paths: int = VERIFICATION_PATHS
    root_seed: int = ROOT_SEED
    chunk_paths: int = CALIBRATION_CHUNK_PATHS
    batch_paths: int = VERIFICATION_BATCH_PATHS
    table_days_per_pass: int = CALIBRATION_TABLE_DAYS_PER_PASS
    configuration: Path = DEFAULT_CONFIGURATION
    parameters: Path = DEFAULT_PARAMETERS

    def __post_init__(self) -> None:
        if not self.laws or any(law not in INNOVATION_LAWS for law in self.laws):
            raise CalibrationRunError(f"laws must be among {INNOVATION_LAWS}")
        if not self.regimes or any(regime not in ALL_REGIMES for regime in self.regimes):
            raise CalibrationRunError(f"regimes must be among {ALL_REGIMES}")
        if not self.presets or not self.betas:
            raise CalibrationRunError("at least one preset and one beta")
        if len(set(self.betas)) != len(self.betas) or not all(math.isfinite(b) for b in self.betas):
            raise CalibrationRunError("betas are finite and distinct")
        if not 1 <= self.calibration_sets <= CALIBRATION_SETS:
            raise CalibrationRunError(f"calibration sets must be in 1..{CALIBRATION_SETS}")
        for name in ("table_paths", "calibration_paths", "verification_paths"):
            if getattr(self, name) < 2:
                raise CalibrationRunError(f"{name} must be at least 2")
        for name in ("chunk_paths", "batch_paths", "table_days_per_pass"):
            if getattr(self, name) < 1:
                raise CalibrationRunError(f"{name} must be positive")

    @property
    def meets_standards(self) -> bool:
        """True when every sample is at least the declared minimum size."""
        return (
            self.table_paths >= DISTRESS_TABLE_PATHS
            and self.calibration_paths >= CALIBRATION_PATHS
            and self.calibration_sets == CALIBRATION_SETS
            and self.verification_paths >= VERIFICATION_PATHS
        )

    @property
    def cases(self) -> tuple[tuple[IntensityPreset, float], ...]:
        """Every (preset, beta), preset-major."""
        return tuple((preset, beta) for preset in self.presets for beta in self.betas)


# Building blocks ----------------------------------------------------------------------------


def build_model(settings: CalibrationSettings, regime: str, law: DistributionName) -> MarketModel:
    """Market model of a regime and law on the configuration's grid (horizon and close-out
    extension)."""
    configuration = load_fund_config(settings.configuration)
    parameters = read_parameters(settings.parameters)
    return configured_market_model(configuration, parameters, regime, law)


def block_distress(
    model: MarketModel,
    block: PathBlock,
    table: DistressTable | None,
    *,
    n_days: int = INDEX_DAYS,
    chunk_paths: int = CALIBRATION_CHUNK_PATHS,
    root_seed: int = ROOT_SEED,
) -> tuple[DistressIndex, ClipCounts]:
    """Distress index of days 0 to ``n_days`` of a block of paths, computed chunk by chunk
    into one array stored day-major, so that each day's column is contiguous."""
    rows = np.zeros((n_days + 1, block.count))
    totals = [0, 0, 0, 0]
    for chunk in block.chunks(chunk_paths):
        equity = simulate_equity(model, chunk, n_days, root_seed=root_seed)
        z, counts = distress_values(sell_off(equity), model, table)
        offset = chunk.start - block.start
        rows[:, offset : offset + chunk.count] = z.T
        for i, value in enumerate(
            (counts.values, counts.outside_table, counts.index_bound, counts.clipped)
        ):
            totals[i] += value
    clip = ClipCounts(*totals)
    student = model.law == "student_t"
    distress = DistressIndex(
        law=model.law,
        regime=model.regime,
        path_ids=block.path_ids,
        values=rows.T,
        table_ks_distance=table.ks_distance if (student and table is not None) else None,
        clipped_share=clip.share if student else None,
    )
    return distress, clip


@dataclass(frozen=True, slots=True)
class SetOutcome:
    """Matched curves of one calibration set.

    Attributes:
        law: Innovation law.
        regime: Covariance regime.
        set_index: Calibration set.
        clip: Clipping of the set's distress index.
        results: Matching result of each case, in the settings' case order.
        in_sample: Canonical in-sample check of each case (set 0 only, else empty).
        terminal: Terminal-only result of each case (set 0 only, else empty).
        seconds: Wall time of the job.
    """

    law: DistributionName
    regime: str
    set_index: int
    clip: ClipCounts
    results: tuple[MatchingResult, ...]
    in_sample: tuple[VerificationResult, ...]
    terminal: tuple[MatchingResult, ...]
    seconds: float


def calibrate_set(
    settings: CalibrationSettings,
    law: DistributionName,
    regime: str,
    set_index: int,
    table: DistressTable | None,
) -> SetOutcome:
    """Solve every case on calibration set ``set_index``."""
    start = time.perf_counter()
    model = build_model(settings, regime, law)
    timeline = CounterpartyTimeline(model.dates)
    block = PathBlock(calibration_set(set_index), 0, settings.calibration_paths)
    distress, clip = block_distress(
        model,
        block,
        table,
        chunk_paths=settings.chunk_paths,
        root_seed=settings.root_seed,
    )
    results: list[MatchingResult] = []
    in_sample: list[VerificationResult] = []
    terminal: list[MatchingResult] = []
    for preset, beta in settings.cases:
        result = match_survival_curve(
            preset.annual_intensity, beta, distress, timeline, calibration_set=set_index
        )
        results.append(result)
        if set_index == 0:
            accumulator = CurveAccumulator(result.curve, timeline)
            for batch in batches(distress, settings.batch_paths):
                accumulator.add(batch)
            in_sample.append(accumulator.result())
            terminal.append(
                match_terminal_only(
                    preset.annual_intensity, beta, distress, timeline, calibration_set=0
                )
            )
    return SetOutcome(
        law=law,
        regime=regime,
        set_index=set_index,
        clip=clip,
        results=tuple(results),
        in_sample=tuple(in_sample),
        terminal=tuple(terminal),
        seconds=time.perf_counter() - start,
    )


@dataclass(slots=True)
class VerificationGroup:
    """Verification moments of a group of consecutive batches.

    Attributes:
        law: Innovation law.
        regime: Covariance regime.
        group: Index of the group in path order.
        curves: Accumulator of each case and calibration set, keyed (case index, set).
        terminal: Accumulator of each case's terminal-only curve.
        products: Horizon-probability products per (preset index, set) across betas.
        clip: Clipping of the group's distress index.
        seconds: Wall time of the job.
    """

    law: DistributionName
    regime: str
    group: int
    curves: dict[tuple[int, int], CurveAccumulator]
    terminal: dict[int, CurveAccumulator]
    products: dict[tuple[int, int], ProductAccumulator]
    clip: ClipCounts
    seconds: float = 0.0

    def extend(self, other: VerificationGroup) -> None:
        """Append the batches of the next group."""
        for key, accumulator in self.curves.items():
            accumulator.extend(other.curves[key])
        for index, accumulator in self.terminal.items():
            accumulator.extend(other.terminal[index])
        for key, product in self.products.items():
            product.extend(other.products[key])
        self.clip = ClipCounts(
            self.clip.values + other.clip.values,
            self.clip.outside_table + other.clip.outside_table,
            self.clip.index_bound + other.clip.index_bound,
            self.clip.clipped + other.clip.clipped,
        )
        self.seconds += other.seconds


def verify_group(
    settings: CalibrationSettings,
    law: DistributionName,
    regime: str,
    group: int,
    curves: Mapping[tuple[int, int], ScaleCurve],
    terminal: Mapping[int, ScaleCurve],
    table: DistressTable | None,
) -> VerificationGroup:
    """Accumulate the verification moments of group ``group`` of the verification set."""
    start = time.perf_counter()
    model = build_model(settings, regime, law)
    timeline = CounterpartyTimeline(model.dates)
    batch = settings.batch_paths
    first = group * VERIFICATION_GROUP_BATCHES * batch
    count = min(VERIFICATION_GROUP_BATCHES * batch, settings.verification_paths - first)
    accumulators = {key: CurveAccumulator(curve, timeline) for key, curve in curves.items()}
    terminal_accumulators = {
        key: CurveAccumulator(curve, timeline) for key, curve in terminal.items()
    }
    n_betas = len(settings.betas)
    products = {
        (p, s): ProductAccumulator(n_betas)
        for p in range(len(settings.presets))
        for s in range(settings.calibration_sets)
    }
    totals = [0, 0, 0, 0]
    for chunk in PathBlock(VERIFICATION, first, count).chunks(batch):
        distress, clip = block_distress(
            model, chunk, table, chunk_paths=batch, root_seed=settings.root_seed
        )
        for i, value in enumerate(
            (clip.values, clip.outside_table, clip.index_bound, clip.clipped)
        ):
            totals[i] += value
        for p in range(len(settings.presets)):
            for s in range(settings.calibration_sets):
                columns = [accumulators[(p * n_betas + b, s)].add(distress) for b in range(n_betas)]
                products[(p, s)].add(np.column_stack(columns))
        for accumulator in terminal_accumulators.values():
            accumulator.add(distress)
    return VerificationGroup(
        law=law,
        regime=regime,
        group=group,
        curves=accumulators,
        terminal=terminal_accumulators,
        products=products,
        clip=ClipCounts(*totals),
        seconds=time.perf_counter() - start,
    )


# Records ------------------------------------------------------------------------------------


def _floats(values: Iterable[float]) -> list[float]:
    return [float(v) for v in values]


def _verification_record(result: VerificationResult) -> dict[str, Any]:
    return {
        "n_paths": result.n_paths,
        "estimate": _floats(result.estimate),
        "standard_error": _floats(result.standard_error),
        "passed": result.passed,
        "max_relative_gap": result.max_relative_gap,
        "max_bound_ratio": result.max_bound_ratio,
    }


def _default_day_record(
    result: VerificationResult, target: FloatArray, reference: FloatArray | None = None
) -> dict[str, Any]:
    distribution = default_day_distribution(result.mean_weights)
    record: dict[str, Any] = {
        "distribution": _floats(distribution),
        "mean_day": mean_default_day(distribution),
        "total_variation_to_target": total_variation(
            distribution, target_default_day_distribution(target)
        ),
    }
    if reference is not None:
        record["total_variation_to_curve_matched"] = total_variation(distribution, reference)
    return record


def _set_record(
    settings: CalibrationSettings,
    result: MatchingResult,
    verification: VerificationResult,
    in_sample: VerificationResult | None,
) -> dict[str, Any]:
    purpose = calibration_set(result.curve.calibration_set)
    variance = verification.horizon_standard_deviation**2
    distribution = default_day_distribution(verification.mean_weights)
    record: dict[str, Any] = {
        "calibration_set": result.curve.calibration_set,
        "purpose": purpose.label,
        "first_path_id": purpose.first_path_id,
        "n_paths": result.curve.n_paths,
        "scale": _floats(result.curve.scale),
        "max_residual": result.max_residual,
        "solver_in_sample_gap": result.in_sample_gap,
        "unique": result.unique,
        "roots": {
            "max_iterations": max(day.iterations for day in result.days),
            "max_floor_value": max(day.floor_value for day in result.days),
            "min_upper_value": min(day.upper_value for day in result.days),
            "min_slope": min(day.slope for day in result.days),
        },
        "verification": _verification_record(verification),
        "horizon_probability": {
            "mean": verification.horizon_mean,
            "standard_deviation": verification.horizon_standard_deviation,
            "coefficient_of_variation": coefficient_of_variation(
                verification.horizon_mean, variance
            ),
        },
        "mean_default_day": mean_default_day(distribution),
    }
    if in_sample is not None:
        gap = np.abs(np.asarray(in_sample.estimate) - np.asarray(in_sample.target))
        record["canonical_in_sample_gap"] = float(np.max(gap))
        record["days"] = {
            "iterations": [day.iterations for day in result.days],
            "residual": _floats(day.residual for day in result.days),
            "floor_value": _floats(day.floor_value for day in result.days),
            "upper_scale": _floats(day.upper_scale for day in result.days),
            "upper_value": _floats(day.upper_value for day in result.days),
            "slope": _floats(day.slope for day in result.days),
        }
        record["default_day"] = _default_day_record(verification, verification.target)
    return record


def _case_record(
    settings: CalibrationSettings,
    preset: IntensityPreset,
    beta: float,
    results: Sequence[MatchingResult],
    verifications: Sequence[VerificationResult],
    in_sample: VerificationResult,
    terminal: MatchingResult,
    terminal_verification: VerificationResult,
) -> dict[str, Any]:
    target = results[0].target
    profiles = np.stack([scale_profile(r.curve) for r in results])
    primary = verifications[0]
    matched_days = default_day_distribution(primary.mean_weights)
    terminal_target_gap = (
        float(terminal_verification.estimate[1] - target[1]) / float(target[1])
        if target[1] > 0.0
        else 0.0
    )
    sets = [
        _set_record(settings, r, v, in_sample if i == 0 else None)
        for i, (r, v) in enumerate(zip(results, verifications, strict=True))
    ]
    return {
        "preset": preset.name,
        "annual_intensity": preset.annual_intensity,
        "beta": beta,
        "target": _floats(target),
        "approximation": _floats(scale_approximation(beta)),
        "profile": _floats(profiles[0]),
        "profile_across_sets": {
            "minimum": _floats(profiles.min(axis=0)),
            "maximum": _floats(profiles.max(axis=0)),
            "standard_deviation": _floats(
                profiles.std(axis=0, ddof=1) if len(results) > 1 else np.zeros(target.size)
            ),
        },
        "passed": primary.passed,
        "sets_passed": sum(1 for v in verifications if v.passed),
        "max_relative_gap": primary.max_relative_gap,
        "max_bound_ratio": primary.max_bound_ratio,
        "max_relative_gap_by_set": [v.max_relative_gap for v in verifications],
        "sets": sets,
        "terminal_only": {
            "scale": float(terminal.curve.scale[1]),
            "max_residual": terminal.max_residual,
            "solver_in_sample_gap": terminal.in_sample_gap,
            "verification": _verification_record(terminal_verification),
            "day_one_relative_gap": terminal_target_gap,
            "default_day": _default_day_record(terminal_verification, target, matched_days),
        },
    }


def _joint_record(
    settings: CalibrationSettings, preset_index: int, products: Mapping[tuple[int, int], Any]
) -> dict[str, Any]:
    by_set = []
    for s in range(settings.calibration_sets):
        accumulator: ProductAccumulator = products[(preset_index, s)]
        ratio, ratio_error = accumulator.jackknife(joint_ratio_matrix)
        cv, cv_error = accumulator.jackknife(coefficient_of_variation_vector)
        by_set.append(
            {
                "calibration_set": s,
                "ratio": [_floats(row) for row in ratio],
                "ratio_standard_error": [_floats(row) for row in ratio_error],
                "coefficient_of_variation": _floats(cv),
                "coefficient_of_variation_standard_error": _floats(cv_error),
            }
        )
    return {
        "preset": settings.presets[preset_index].name,
        "betas": list(settings.betas),
        "batches": products[(preset_index, 0)].batches,
        "by_set": by_set,
    }


def _scales_record(
    settings: CalibrationSettings,
    model: MarketModel,
    table: DistressTable | None,
    outcomes: Sequence[SetOutcome],
    verification: VerificationGroup,
) -> dict[str, Any]:
    if table is not None and model.law != "student_t":
        raise CalibrationRunError("a distress table belongs to the Student-t law only")
    timeline = CounterpartyTimeline(model.dates)
    cases = []
    for index, (preset, beta) in enumerate(settings.cases):
        results = [outcome.results[index] for outcome in outcomes]
        verifications = [
            verification.curves[(index, s)].result() for s in range(settings.calibration_sets)
        ]
        cases.append(
            _case_record(
                settings,
                preset,
                beta,
                results,
                verifications,
                outcomes[0].in_sample[index],
                outcomes[0].terminal[index],
                verification.terminal[index].result(),
            )
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "law": model.law,
        "regime": model.regime,
        "nu": model.nu if model.law == "student_t" else None,
        "equity_factor": float(model.factor[0, 0]),
        "horizon": HORIZON_DAYS,
        "index_horizon": DISTRESS_HORIZON_DAYS,
        "dates": [d.isoformat() for d in model.dates[: HORIZON_DAYS + 1]],
        "year_fractions": _floats(timeline.intensity_year_fractions()[: HORIZON_DAYS + 1]),
        "distress": {
            "table": table_stem(model.regime) if table is not None else None,
            "table_ks_distance": table.ks_distance if table is not None else None,
            "calibration_clipped_share": [o.clip.share for o in outcomes],
            "verification_clipped_share": verification.clip.share,
            "verification_outside_table": verification.clip.outside_table,
            "verification_index_bound": verification.clip.index_bound,
        },
        "calibration": {
            "n_paths": settings.calibration_paths,
            "sets": settings.calibration_sets,
            "frozen_set": 0,
        },
        "verification": {
            "purpose": VERIFICATION.label,
            "first_path_id": VERIFICATION.first_path_id,
            "n_paths": settings.verification_paths,
            "batch_paths": settings.batch_paths,
            "relative_tolerance": VERIFICATION_RELATIVE_TOLERANCE,
            "standard_errors": VERIFICATION_STANDARD_ERRORS,
        },
        "cases": cases,
        "joint_default": [
            _joint_record(settings, p, verification.products) for p in range(len(settings.presets))
        ],
    }


# Run ----------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _dump(path: Path, record: Mapping[str, Any], *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(record, separators=(",", ":"), allow_nan=False)
    else:
        text = json.dumps(record, indent=1, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "unknown"


@dataclass(slots=True)
class _Pipeline:
    settings: CalibrationSettings
    workers: int
    tables: dict[str, DistressTable] = field(default_factory=dict)
    sets: dict[tuple[str, str], dict[int, SetOutcome]] = field(default_factory=dict)
    groups: dict[tuple[str, str], dict[int, VerificationGroup]] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)


def _groups(settings: CalibrationSettings) -> int:
    per_group = VERIFICATION_GROUP_BATCHES * settings.batch_paths
    return -(-settings.verification_paths // per_group)


def _curves_for(
    pipeline: _Pipeline, law: str, regime: str
) -> tuple[dict[tuple[int, int], ScaleCurve], dict[int, ScaleCurve]]:
    outcomes = pipeline.sets[(law, regime)]
    curves = {
        (index, s): outcomes[s].results[index].curve
        for s in range(pipeline.settings.calibration_sets)
        for index in range(len(pipeline.settings.cases))
    }
    terminal = {
        index: outcomes[0].terminal[index].curve for index in range(len(pipeline.settings.cases))
    }
    return curves, terminal


type _Job = tuple[str, tuple[Any, ...]]


def _execute(pipeline: _Pipeline, submit: Callable[[_Job], Future[Any]]) -> None:
    settings = pipeline.settings
    pending: dict[Future[Any], _Job] = {}

    def launch(job: _Job) -> None:
        pending[submit(job)] = job

    for regime in settings.regimes:
        if "student_t" in settings.laws:
            launch(("table", (regime,)))
    for law in settings.laws:
        for regime in settings.regimes:
            pipeline.sets[(law, regime)] = {}
            pipeline.groups[(law, regime)] = {}
            if law == "gaussian":
                for s in range(settings.calibration_sets):
                    launch(("set", (law, regime, s)))
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            kind, arguments = pending.pop(future)
            outcome = future.result()
            if kind == "table":
                regime = arguments[0]
                pipeline.tables[regime] = outcome
                for s in range(settings.calibration_sets):
                    launch(("set", ("student_t", regime, s)))
            elif kind == "set":
                law, regime, s = arguments
                pipeline.sets[(law, regime)][s] = outcome
                if len(pipeline.sets[(law, regime)]) == settings.calibration_sets:
                    for g in range(_groups(settings)):
                        launch(("verify", (law, regime, g)))
            else:
                law, regime, g = arguments
                pipeline.groups[(law, regime)][g] = outcome


def _run_job(settings: CalibrationSettings, job: _Job, context: Mapping[str, Any]) -> Any:
    kind, arguments = job
    if kind == "table":
        (regime,) = arguments
        start = time.perf_counter()
        model = build_model(settings, regime, "student_t")
        table = tabulate_distress(
            model,
            settings.table_paths,
            root_seed=settings.root_seed,
            days_per_pass=settings.table_days_per_pass,
        )
        return table, time.perf_counter() - start
    if kind == "set":
        law, regime, s = arguments
        return calibrate_set(settings, law, regime, s, context.get(f"table:{regime}"))
    law, regime, g = arguments
    curves, terminal = context[f"curves:{law}:{regime}"]
    return verify_group(settings, law, regime, g, curves, terminal, context.get(f"table:{regime}"))


def _job_entry(settings: CalibrationSettings, job: _Job, context: dict[str, Any]) -> Any:
    return _run_job(settings, job, context)


def run_calibration(
    settings: CalibrationSettings,
    out_dir: Path = DEFAULT_DIRECTORY,
    *,
    workers: int = DEFAULT_WORKERS,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the intensity calibration and write its files to ``out_dir``; returns the
    manifest.

    Raises:
        CalibrationRunError: If the worker count is not positive.
        MatchingError: If a root cannot be solved to the tolerance.
    """
    if workers < 1:
        raise CalibrationRunError("at least one worker")
    started = time.perf_counter()
    pipeline = _Pipeline(settings, workers)
    tables_seconds: dict[str, float] = {}

    def note(message: str) -> None:
        if log is not None:
            log(message)

    def context_for(job: _Job) -> dict[str, Any]:
        kind, arguments = job
        context: dict[str, Any] = {}
        if kind == "set":
            law, regime, _ = arguments
            if law == "student_t":
                context[f"table:{regime}"] = pipeline.tables[regime]
        elif kind == "verify":
            law, regime, _ = arguments
            if law == "student_t":
                context[f"table:{regime}"] = pipeline.tables[regime]
            context[f"curves:{law}:{regime}"] = _curves_for(pipeline, law, regime)
        return context

    def unwrap(job: _Job, value: Any) -> Any:
        if job[0] == "table":
            table, seconds = value
            tables_seconds[job[1][0]] = seconds
            note(f"table {job[1][0]}: {seconds:.1f} s")
            return table
        note(f"{job[0]} {job[1]}: {value.seconds:.1f} s")
        return value

    if workers == 1:

        def submit_inline(job: _Job) -> Future[Any]:
            future: Future[Any] = Future()
            future.set_result(unwrap(job, _job_entry(settings, job, context_for(job))))
            return future

        _execute(pipeline, submit_inline)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:

            def submit_pool(job: _Job) -> Future[Any]:
                inner = pool.submit(_job_entry, settings, job, context_for(job))
                outer: Future[Any] = Future()

                def relay(source: Future[Any]) -> None:
                    error = source.exception()
                    if error is not None:
                        outer.set_exception(error)
                    else:
                        outer.set_result(unwrap(job, source.result()))

                inner.add_done_callback(relay)
                return outer

            _execute(pipeline, submit_pool)
    computed = time.perf_counter() - started
    manifest = _write_outputs(pipeline, out_dir)
    run_record = {
        "schema_version": SCHEMA_VERSION,
        "finished": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "workers": workers,
        "cpu_count": os.cpu_count(),
        "wall_seconds": time.perf_counter() - started,
        "compute_seconds": computed,
        "table_seconds": tables_seconds,
        "set_seconds": {
            f"{law}-{regime}": [outcomes[s].seconds for s in sorted(outcomes)]
            for (law, regime), outcomes in pipeline.sets.items()
        },
        "verification_seconds": {
            f"{law}-{regime}": [groups[g].seconds for g in sorted(groups)]
            for (law, regime), groups in pipeline.groups.items()
        },
    }
    _dump(out_dir / RUN_RECORD_NAME, run_record)
    return manifest


def _merged_groups(groups: Mapping[int, VerificationGroup]) -> VerificationGroup:
    ordered = [groups[g] for g in sorted(groups)]
    merged = ordered[0]
    for group in ordered[1:]:
        merged.extend(group)
    return merged


def _write_outputs(pipeline: _Pipeline, out_dir: Path) -> dict[str, Any]:
    settings = pipeline.settings
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for regime in settings.regimes:
        if regime in pipeline.tables:
            written.extend(write_distress_table(out_dir / DISTRESS_FOLDER, pipeline.tables[regime]))
    summary = []
    for law in settings.laws:
        for regime in settings.regimes:
            model = build_model(settings, regime, law)
            outcomes = [pipeline.sets[(law, regime)][s] for s in range(settings.calibration_sets)]
            merged = _merged_groups(pipeline.groups[(law, regime)])
            table = pipeline.tables.get(regime) if law == "student_t" else None
            record = _scales_record(settings, model, table, outcomes, merged)
            path = out_dir / SCALES_FOLDER / f"{law}-{regime}.json"
            _dump(path, record, compact=True)
            written.append(path)
            summary.append(
                {
                    "law": law,
                    "regime": regime,
                    "cases": len(record["cases"]),
                    "passed": sum(1 for case in record["cases"] if case["passed"]),
                    "max_bound_ratio": max(case["max_bound_ratio"] for case in record["cases"]),
                    "max_relative_gap": max(case["max_relative_gap"] for case in record["cases"]),
                    "max_residual": max(
                        s["max_residual"] for case in record["cases"] for s in case["sets"]
                    ),
                    "all_unique": all(
                        s["unique"] for case in record["cases"] for s in case["sets"]
                    ),
                }
            )
    configuration = load_fund_config(settings.configuration)
    grid = simulation_grid(configuration.time)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "content": "frozen default-intensity scales and distress-index tables",
        "root_seed": settings.root_seed,
        "meets_declared_sample_sizes": settings.meets_standards,
        "parameter_file": {
            "path": settings.parameters.as_posix(),
            "sha256": _sha256(settings.parameters),
        },
        "configuration_file": {
            "path": settings.configuration.as_posix(),
            "sha256": _sha256(settings.configuration),
        },
        "grid": {
            "dates": [d.isoformat() for d in grid.dates],
            "horizon": HORIZON_DAYS,
            "index_horizon": DISTRESS_HORIZON_DAYS,
        },
        "laws": list(settings.laws),
        "regimes": list(settings.regimes),
        "presets": [
            {
                "name": p.name,
                "annual_intensity": p.annual_intensity,
                "comparison": p.comparison,
                "synthetic": p.synthetic,
            }
            for p in settings.presets
        ],
        "betas": list(settings.betas),
        "samples": {
            "source": str(Source.MARKET_EQUITY),
            "distress_table": _sample(DISTRESS_TABLE, settings.table_paths),
            "calibration": [
                _sample(calibration_set(s), settings.calibration_paths)
                for s in range(settings.calibration_sets)
            ],
            "verification": _sample(VERIFICATION, settings.verification_paths),
        },
        "numerics": {
            "root_residual_tolerance": ROOT_RESIDUAL_TOLERANCE,
            "verification_relative_tolerance": VERIFICATION_RELATIVE_TOLERANCE,
            "verification_standard_errors": VERIFICATION_STANDARD_ERRORS,
            "verification_batch_paths": settings.batch_paths,
            "distress_index_clip": DISTRESS_INDEX_CLIP,
            "table_tail_spacing": TABLE_TAIL_SPACING,
            "table_body_spacing": TABLE_BODY_SPACING,
            "fourier_points": FOURIER_POINTS,
            "fourier_step": FOURIER_STEP,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "marginbound": _version("marginbound"),
            "platform": f"{sys.platform}-{platform.machine()}",
        },
        "verification_summary": summary,
        "files": {path.relative_to(out_dir).as_posix(): _sha256(path) for path in written},
    }
    _dump(out_dir / MANIFEST_NAME, manifest)
    return manifest


def _sample(purpose: Purpose, n_paths: int) -> dict[str, Any]:
    return {
        "purpose": purpose.label,
        "slot": purpose.slot,
        "first_path_id": purpose.first_path_id,
        "n_paths": n_paths,
    }


# Loaders ------------------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CalibrationRunError(f"cannot read {path}: {exc}") from exc
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        raise CalibrationRunError(f"{path} has an unexpected schema")
    return record


def load_manifest(directory: Path = DEFAULT_DIRECTORY) -> dict[str, Any]:
    """The manifest of a calibration directory."""
    return _read_json(directory / MANIFEST_NAME)


def load_scales_record(
    law: DistributionName, regime: str, directory: Path = DEFAULT_DIRECTORY
) -> dict[str, Any]:
    """The full record of a law and regime."""
    return _read_json(directory / SCALES_FOLDER / f"{law}-{regime}.json")


def _preset_name(preset: str | IntensityPreset) -> str:
    return preset.name if isinstance(preset, IntensityPreset) else intensity_preset(preset).name


def _case(record: Mapping[str, Any], preset: str, beta: float) -> Mapping[str, Any]:
    for case in record["cases"]:
        if case["preset"] == preset and float(case["beta"]) == float(beta):
            found: Mapping[str, Any] = case
            return found
    raise CalibrationRunError(f"no calibrated case for preset {preset} and beta {beta}")


def _curve(
    record: Mapping[str, Any], case: Mapping[str, Any], entry: Mapping[str, Any]
) -> ScaleCurve:
    return ScaleCurve(
        law=record["law"],
        regime=record["regime"],
        annual_intensity=float(case["annual_intensity"]),
        beta=float(case["beta"]),
        scale=np.asarray(entry["scale"], dtype=np.float64),
        calibration_set=int(entry["calibration_set"]),
        n_paths=int(entry["n_paths"]),
        max_residual=float(entry["max_residual"]),
    )


def load_scale_curve(
    law: DistributionName,
    regime: str,
    preset: str | IntensityPreset,
    beta: float,
    *,
    calibration_set: int = 0,
    directory: Path = DEFAULT_DIRECTORY,
) -> ScaleCurve:
    """A frozen scale curve; set 0 is the production curve.

    Raises:
        CalibrationRunError: If the files or the case are missing.
    """
    record = load_scales_record(law, regime, directory)
    case = _case(record, _preset_name(preset), beta)
    for entry in case["sets"]:
        if int(entry["calibration_set"]) == calibration_set:
            return _curve(record, case, entry)
    raise CalibrationRunError(f"no calibration set {calibration_set} in the record")


def load_scale_curves(
    law: DistributionName, regime: str, *, directory: Path = DEFAULT_DIRECTORY
) -> dict[tuple[str, float], tuple[ScaleCurve, ...]]:
    """Every frozen curve of a law and regime, keyed (preset name, beta), by set."""
    record = load_scales_record(law, regime, directory)
    return {
        (case["preset"], float(case["beta"])): tuple(
            _curve(record, case, entry) for entry in case["sets"]
        )
        for case in record["cases"]
    }


def load_terminal_curve(
    law: DistributionName,
    regime: str,
    preset: str | IntensityPreset,
    beta: float,
    *,
    directory: Path = DEFAULT_DIRECTORY,
) -> ScaleCurve:
    """The terminal-only constant scale of a case, solved on calibration set 0; for
    comparison only."""
    record = load_scales_record(law, regime, directory)
    case = _case(record, _preset_name(preset), beta)
    first = case["sets"][0]
    scale = np.zeros(len(first["scale"]))
    scale[1:] = float(case["terminal_only"]["scale"])
    return ScaleCurve(
        law=record["law"],
        regime=record["regime"],
        annual_intensity=float(case["annual_intensity"]),
        beta=float(case["beta"]),
        scale=scale,
        calibration_set=0,
        n_paths=int(first["n_paths"]),
        max_residual=float(case["terminal_only"]["max_residual"]),
    )


def load_distress_table(regime: str, *, directory: Path = DEFAULT_DIRECTORY) -> DistressTable:
    """The stored Student-t distress table of a regime."""
    return read_distress_table(directory / DISTRESS_FOLDER, regime)


def distress_for(
    paths: MarketPaths | EquityPaths, model: MarketModel, *, directory: Path = DEFAULT_DIRECTORY
) -> DistressIndex:
    """Distress index of paths of ``model``, with the stored table of the model's regime
    under the Student-t.

    Raises:
        CounterpartyError: If the stored table does not belong to the model.
    """
    student = model.law == "student_t"
    table = load_distress_table(model.regime, directory=directory) if student else None
    return distress_index(paths, model, table)


# Command line -------------------------------------------------------------------------------

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Tabulate the distress index and match the default-intensity survival curves.",
)


def _parse_presets(names: Sequence[str] | None) -> tuple[IntensityPreset, ...]:
    if not names:
        return INTENSITY_PRESETS
    return tuple(intensity_preset(name) for name in names)


@app.command()
def run(
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Directory of the intensity files.")
    ] = DEFAULT_DIRECTORY,
    workers: Annotated[int, typer.Option("--workers", min=1, help="Worker processes.")] = (
        DEFAULT_WORKERS
    ),
    law: Annotated[list[str] | None, typer.Option("--law", help="Innovation law.")] = None,
    regime: Annotated[list[str] | None, typer.Option("--regime", help="Covariance regime.")] = None,
    preset: Annotated[list[str] | None, typer.Option("--preset", help="Intensity preset.")] = None,
    table_paths: Annotated[int, typer.Option("--table-paths", min=2)] = DISTRESS_TABLE_PATHS,
    calibration_paths: Annotated[
        int, typer.Option("--calibration-paths", min=2)
    ] = CALIBRATION_PATHS,
    calibration_sets: Annotated[
        int, typer.Option("--calibration-sets", min=1, max=CALIBRATION_SETS)
    ] = CALIBRATION_SETS,
    verification_paths: Annotated[
        int, typer.Option("--verification-paths", min=2)
    ] = VERIFICATION_PATHS,
    seed: Annotated[int, typer.Option("--seed", help="Root seed.")] = ROOT_SEED,
    configuration: Annotated[
        Path, typer.Option("--configuration", help="Fund configuration file.")
    ] = DEFAULT_CONFIGURATION,
    parameters: Annotated[
        Path, typer.Option("--parameters", help="Calibrated parameter file.")
    ] = DEFAULT_PARAMETERS,
) -> None:
    """Run the calibration and write the frozen scales, tables and manifest."""
    laws: tuple[DistributionName, ...] = INNOVATION_LAWS
    if law:
        chosen = [item for item in INNOVATION_LAWS if item in law]
        if len(chosen) != len(set(law)):
            raise typer.BadParameter(f"laws must be among {INNOVATION_LAWS}")
        laws = tuple(chosen)
    settings = CalibrationSettings(
        laws=laws,
        regimes=tuple(regime) if regime else ALL_REGIMES,
        presets=_parse_presets(preset),
        table_paths=table_paths,
        calibration_paths=calibration_paths,
        calibration_sets=calibration_sets,
        verification_paths=verification_paths,
        root_seed=seed,
        configuration=configuration,
        parameters=parameters,
    )
    manifest = run_calibration(settings, out_dir, workers=workers, log=typer.echo)
    _print_summary(manifest)


def _print_summary(manifest: Mapping[str, Any]) -> None:
    for row in manifest["verification_summary"]:
        typer.echo(
            f"{row['law']:>9} {row['regime']:>15}: {row['passed']}/{row['cases']} verified, "
            f"largest gap/bound {row['max_bound_ratio']:.3f}, largest relative gap "
            f"{row['max_relative_gap']:.5f}, largest residual {row['max_residual']:.1e}"
        )


@app.command()
def report(
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Directory of the intensity files.")
    ] = DEFAULT_DIRECTORY,
) -> None:
    """Print the verification summary of a calibration directory."""
    _print_summary(load_manifest(out_dir))


if __name__ == "__main__":
    app()
