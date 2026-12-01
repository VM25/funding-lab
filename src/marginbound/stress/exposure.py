"""Exposure profiles of the reference book by the exposure-only engine.

The stored dependence record of the counterparty study holds the dependence measure and
the expected credit losses on 1,000,000 production paths but no exposure profiles. This
module computes them once, on the first ``EXPOSURE_PATHS`` of the same production paths
(identifiers ``0`` to ``EXPOSURE_PATHS - 1``), with the same configuration, parameter file,
covariance regime, innovation law and root seed. The exposure-only engine values the two
derivatives netting sets and their collateral on every path; nothing defaults and the fund
cannot fail, so no event-engine run is involved.

For each netting set and their path-by-path sum the record holds current exposure
(collateralised and uncollateralised) and close-out exposure for close-out periods of 1, 5
and 10 business days, with close-out exposure split into replacement cost and posted
collateral: expected exposure with its standard error, potential future exposure at 95%
and 99% with its distribution-free order-statistic interval and whether the precision
target is met on each day, the probability that exposure is positive with its exact
interval, EPE and effective EPE (``reporting.estimate.exposure_record``).

The record is a canonical envelope of kind ``exposure`` stored as
``data/study/exposure/exposure-<run16>.json`` beside its run manifest
``manifest-<run16>.json``; ``<run16>`` begins the run identifier. Amounts are USD
millions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from marginbound.calibration.parameters import read_parameters
from marginbound.config.schema import load_fund_config
from marginbound.counterparty.exposure import (
    ExposureConfiguration,
    ExposureResult,
    simulated_exposure_profiles,
)
from marginbound.counterparty.types import CLOSE_OUT_PERIODS, PFE_LEVELS
from marginbound.market.paths import configured_market_model
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.streams import PRODUCTION, ROOT_SEED, PathBlock
from marginbound.reporting.estimate import exposure_record
from marginbound.reporting.manifest import (
    Envelope,
    ManifestError,
    RunManifest,
    content_hash,
    file_sha256,
)
from marginbound.stress.storage import PUBLIC_STUDY_DIR, atomic_write_text

EXPOSURE_KIND: Final = "exposure"
"""Kind of the exposure record and the folder that holds it."""
EXPOSURE_SCHEMA_VERSION: Final = 1
EXPOSURE_PATHS: Final = 200_000
"""Production paths of the exposure profiles."""
EXPOSURE_BOOK: Final = Path("config/reference.json")
"""Configuration of the reference book, as in the stored dependence record."""
EXPOSURE_PARAMETERS: Final = Path("data/calibration/parameters.json")
EXPOSURE_REGIME: Final = "full"
"""Covariance regime of the stored dependence record."""
EXPOSURE_MOVES: Final = (0.0,)
"""Default-contingent moves of the close-out measures: none."""
EXPOSURE_CHUNK_PATHS: Final = 10_000
RECORD_PREFIX: Final = "exposure-"
MANIFEST_PREFIX: Final = "manifest-"
ENGINE_NOTE: Final = (
    "exposure-only engine: both parties perform and nothing defaults; no event-engine run"
)


class ExposureStudyError(RuntimeError):
    """Raised when the exposure record cannot be computed, written or read."""


@dataclass(frozen=True, slots=True)
class ExposureStudy:
    """A computed exposure record with its run manifest.

    Attributes:
        record: The record envelope.
        manifest: The run manifest.
    """

    record: Envelope
    manifest: RunManifest


def _hashes(root: Path) -> dict[str, str]:
    try:
        return {
            "configuration": file_sha256(root / EXPOSURE_BOOK),
            "parameters": file_sha256(root / EXPOSURE_PARAMETERS),
        }
    except ManifestError as exc:
        raise ExposureStudyError(str(exc)) from None


def exposure_payload(
    result: ExposureResult,
    *,
    law: str,
    start: int,
    hashes: Mapping[str, str],
    root_seed: int = ROOT_SEED,
) -> dict[str, object]:
    """Payload of the exposure record: the sample, the inputs by checksum and every
    profile."""
    first = PRODUCTION.path_id(start)
    return {
        "content": "exposure profiles of the reference book by the exposure-only engine",
        "engine": ENGINE_NOTE,
        "book": "reference",
        "law": law,
        "regime": EXPOSURE_REGIME,
        "root_seed": root_seed,
        "sample": {
            "purpose": PRODUCTION.label,
            "first_path_id": first,
            "last_path_id": first + result.n_paths - 1,
            "n_paths": result.n_paths,
            "note": "the first paths of the stored dependence record's production sample",
        },
        "inputs": {
            "configuration_sha256": hashes["configuration"],
            "parameters_sha256": hashes["parameters"],
        },
        "exposure": exposure_record(result),
    }


def compute_exposure(
    root: Path,
    *,
    protocol_checksum: str,
    n_paths: int = EXPOSURE_PATHS,
    start: int = 0,
    chunk_paths: int = EXPOSURE_CHUNK_PATHS,
    root_seed: int = ROOT_SEED,
) -> ExposureStudy:
    """Exposure profiles of the reference book on production paths
    ``[start, start + n_paths)``, with the record's run manifest.

    Raises:
        ExposureStudyError: If an input cannot be read or the count is not positive.
    """
    if n_paths < 1 or start < 0:
        raise ExposureStudyError("a positive path count and a non-negative start")
    hashes = _hashes(root)
    configuration = load_fund_config(root / EXPOSURE_BOOK)
    parameters = read_parameters(root / EXPOSURE_PARAMETERS)
    market = configured_market_model(configuration, parameters, EXPOSURE_REGIME)
    setting = ExposureConfiguration.from_model(
        configuration, market, sofr_spread_from_parameters(parameters)
    )
    result = simulated_exposure_profiles(
        setting,
        market,
        PathBlock(PRODUCTION, start, n_paths),
        margin_periods=CLOSE_OUT_PERIODS,
        moves=EXPOSURE_MOVES,
        levels=PFE_LEVELS,
        chunk_size=chunk_paths,
        root_seed=root_seed,
    )
    manifest = RunManifest.create(
        configuration_hash=content_hash({"configuration:reference": hashes["configuration"]}),
        parameter_hash=hashes["parameters"],
        protocol_checksum=protocol_checksum,
        seeds={"principal": root_seed},
        inputs={"configuration:reference": hashes["configuration"]},
        solver_diagnostics={"exposure_only": {"paths": n_paths, "first_local_index": start}},
    )
    payload = exposure_payload(
        result, law=str(market.law), start=start, hashes=hashes, root_seed=root_seed
    )
    return ExposureStudy(
        Envelope(EXPOSURE_KIND, EXPOSURE_SCHEMA_VERSION, manifest.run_id, payload), manifest
    )


def exposure_directory(public: Path) -> Path:
    """Folder of the exposure record under a published study folder."""
    return public / EXPOSURE_KIND


def write_exposure(public: Path, study: ExposureStudy) -> tuple[Path, Path]:
    """Write the record and its manifest; returns their paths."""
    directory = exposure_directory(public)
    stem = study.manifest.run_id[:16]
    record = directory / f"{RECORD_PREFIX}{stem}.json"
    manifest = directory / f"{MANIFEST_PREFIX}{stem}.json"
    atomic_write_text(record, study.record.text())
    atomic_write_text(manifest, study.manifest.envelope().text())
    return record, manifest


def stored_exposure(public: Path) -> tuple[str, Mapping[str, object]] | None:
    """The stored exposure record of a published study folder as (artefact name,
    payload); None when none is stored.

    Raises:
        ExposureStudyError: If more than one record is stored or it cannot be read.
    """
    directory = exposure_directory(public)
    found = sorted(directory.glob(f"{RECORD_PREFIX}*.json")) if directory.is_dir() else []
    if not found:
        return None
    if len(found) > 1:
        raise ExposureStudyError("more than one exposure record is stored")
    path = found[0]
    try:
        envelope = Envelope.from_text(
            path.read_text(encoding="utf-8"),
            kind=EXPOSURE_KIND,
            schema_version=EXPOSURE_SCHEMA_VERSION,
        )
    except (OSError, ManifestError) as exc:
        raise ExposureStudyError(f"{path.name}: {exc}") from None
    return f"{EXPOSURE_KIND}/{path.stem}", envelope.payload


def default_public(root: Path) -> Path:
    """The published study folder of a repository root."""
    return root / PUBLIC_STUDY_DIR


__all__ = [
    "ENGINE_NOTE",
    "EXPOSURE_BOOK",
    "EXPOSURE_KIND",
    "EXPOSURE_PATHS",
    "EXPOSURE_SCHEMA_VERSION",
    "ExposureStudy",
    "ExposureStudyError",
    "compute_exposure",
    "default_public",
    "exposure_directory",
    "exposure_payload",
    "stored_exposure",
    "write_exposure",
]
