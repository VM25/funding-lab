"""Run manifest and the versioned record envelope of every stored result.

**Canonical JSON.** Every stored record is written as canonical JSON: keys sorted, no
insignificant whitespace, UTF-8, floats in their shortest round-trip form, and a final
newline. A non-finite float is preserved as the object ``{"$float": "nan"}``,
``{"$float": "inf"}`` or ``{"$float": "-inf"}``, so the text is standard JSON and reading
it back restores the value. The same content therefore always gives the same bytes.

**Envelope.** A stored result is ``{"envelope": 1, "kind", "schema_version", "run_id",
"payload_sha256", "payload"}``: the record kind, the schema version of its payload, the
run identifier it belongs to, and the SHA-256 digest of the canonical payload, checked on
reading.

**Run manifest.** The run identifier is the SHA-256 digest of the configuration hash, the
parameter hash, the seeds and the code version. The manifest adds the checksum of the
research protocol (only its checksum is stored), the versions of the packages, the
tolerances, the solver options and diagnostics, and the count of paths by status. Every
hash is of content, never of a location; the manifest holds no file path.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel

from marginbound.counterparty.estimators import COMPUTATIONAL_SHARE_LIMIT, SMALL_UNMET_AMOUNT
from marginbound.institution.inventory import CONSERVATION_TOLERANCE
from marginbound.institution.ledger import NEGATIVE_TOLERANCE
from marginbound.institution.state import STATE_TOLERANCE
from marginbound.policies.plantypes import CHECK_TOLERANCE, CUSHION, ROUNDING_GRID
from marginbound.policies.validator import CLIP_TOLERANCE
from marginbound.simulation.records import PathStatus

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None

ENVELOPE_VERSION: Final = 1
"""Version of the record envelope."""
MANIFEST_SCHEMA_VERSION: Final = 1
"""Schema version of the run manifest payload."""
MANIFEST_KIND: Final = "run_manifest"
"""Record kind of a run manifest."""
NON_FINITE_TAG: Final = "$float"
"""Key of the object that preserves a non-finite float."""
PACKAGES: Final = ("marginbound", "numpy", "scipy", "highspy", "polars", "pydantic", "typer")
"""Packages whose installed versions a manifest records, with the Python version."""

TOLERANCES: Final[Mapping[str, float]] = MappingProxyType(
    {
        "ledger_identity": STATE_TOLERANCE,
        "inventory_conservation": CONSERVATION_TOLERANCE,
        "free_balance_floor": NEGATIVE_TOLERANCE,
        "hand_case": 1e-9,
        "derivative_at_inception": 1e-10,
        "derivative_benchmark_notional": 1e-10,
        "derivative_benchmark_relative": 1e-8,
        "par_rate_benchmark": 1e-10,
        "note_price_benchmark_per_100": 1e-6,
        "optimiser_residual": CHECK_TOLERANCE,
        "optimiser_rounding_grid": ROUNDING_GRID,
        "optimiser_cushion": CUSHION,
        "validator_clip": CLIP_TOLERANCE,
        "exposure_brute_force": 1e-12,
        "dependence_at_independence": 1e-12,
        "matching_relative_gap": 0.005,
        "reproduction": 1e-9,
        "numerical_unmet_amount": SMALL_UNMET_AMOUNT,
        "computational_share_limit": COMPUTATIONAL_SHARE_LIMIT,
    }
)
"""Tolerances in force, fixed before evaluation; amounts in USD millions."""


class ManifestError(ValueError):
    """Raised for an invalid manifest, envelope or record."""


# Canonical JSON --------------------------------------------------------------------------


def to_json_value(value: object) -> JsonValue:
    """Plain JSON value of mappings, sequences, numbers, text, None and booleans; a
    non-finite float becomes its tagged object; tuples become lists.

    Raises:
        ManifestError: If the value has no JSON form or a mapping key is not text.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        text = "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
        return {NON_FINITE_TAG: text}
    if isinstance(value, Mapping):
        out: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ManifestError(f"a record key is text, got {key!r}")
            if key == NON_FINITE_TAG:
                raise ManifestError(f"{NON_FINITE_TAG!r} is a reserved key")
            out[key] = to_json_value(item)
        return out
    if isinstance(value, Sequence):
        return [to_json_value(item) for item in value]
    item = getattr(value, "item", None)
    if callable(item):
        return to_json_value(item())
    raise ManifestError(f"no JSON form for {type(value).__name__}")


def from_json_value(value: object) -> object:
    """The value with every tagged non-finite float restored; other values unchanged."""
    if isinstance(value, dict):
        if set(value) == {NON_FINITE_TAG}:
            tag = value[NON_FINITE_TAG]
            if tag not in ("nan", "inf", "-inf"):
                raise ManifestError(f"unknown non-finite tag {tag!r}")
            return float(str(tag))
        return {key: from_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [from_json_value(item) for item in value]
    return value


def _dump(value: JsonValue) -> str:
    """Canonical text of a value already in JSON form, with a final newline."""
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text + "\n"


def canonical_json(value: object) -> str:
    """Canonical JSON text of a value, with a final newline."""
    return _dump(to_json_value(value))


def sha256_text(text: str) -> str:
    """SHA-256 digest of UTF-8 text, hexadecimal."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_hash(value: object) -> str:
    """SHA-256 digest of the canonical JSON of a value; a pydantic model is taken in its
    JSON form."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return sha256_text(canonical_json(value))


def file_sha256(path: Path) -> str:
    """SHA-256 digest of a file's bytes.

    Raises:
        ManifestError: If the file cannot be read.
    """
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError as exc:
        raise ManifestError(f"cannot read {path.name}: {exc.strerror}") from None
    return digest.hexdigest()


def code_digest(package_root: Path | None = None) -> str:
    """SHA-256 digest of the package source: every ``.py`` file under the package, by its
    path relative to the package and its bytes, in sorted order."""
    root = Path(__file__).resolve().parents[1] if package_root is None else package_root
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def package_versions(packages: Sequence[str] = PACKAGES) -> dict[str, str]:
    """Installed version of each package, and of Python."""
    versions = {"python": platform.python_version()}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


# Envelope --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Envelope:
    """A stored result with its kind, schema version and run identifier.

    Attributes:
        kind: Record kind, lower-case text.
        schema_version: Schema version of the payload.
        run_id: Run identifier the record belongs to; empty when it belongs to none.
        payload: The result, plain data.
    """

    kind: str
    schema_version: int
    run_id: str
    payload: Mapping[str, object]

    def __post_init__(self) -> None:
        if not (isinstance(self.kind, str) and self.kind.strip()):
            raise ManifestError("an envelope names its kind")
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int):
            raise ManifestError("a schema version is an integer")
        if self.schema_version < 1:
            raise ManifestError("a schema version is positive")
        if not isinstance(self.run_id, str):
            raise ManifestError("a run identifier is text")
        if not isinstance(self.payload, Mapping):
            raise ManifestError("a payload is a mapping")

    def as_record(self) -> dict[str, JsonValue]:
        """Plain-data form with the payload digest."""
        payload = to_json_value(self.payload)
        return {
            "envelope": ENVELOPE_VERSION,
            "kind": self.kind,
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "payload_sha256": sha256_text(_dump(payload)),
            "payload": payload,
        }

    def text(self) -> str:
        """Canonical JSON text of the envelope."""
        return _dump(self.as_record())

    @classmethod
    def from_text(
        cls, text: str, *, kind: str | None = None, schema_version: int | None = None
    ) -> Envelope:
        """The envelope of a stored text, its payload digest checked.

        Args:
            text: Stored text.
            kind: Expected kind; any when None.
            schema_version: Expected schema version; any when None.

        Raises:
            ManifestError: If the text is not an envelope, the digest disagrees, or the
                kind or schema version differs from the one expected.
        """
        try:
            raw = json.loads(text)
        except ValueError as exc:
            raise ManifestError(f"not JSON: {exc}") from None
        if not isinstance(raw, dict) or raw.get("envelope") != ENVELOPE_VERSION:
            raise ManifestError("not a record envelope of a known version")
        if set(raw) != {
            "envelope",
            "kind",
            "schema_version",
            "run_id",
            "payload_sha256",
            "payload",
        }:
            raise ManifestError("an envelope has exactly its six fields")
        payload = raw["payload"]
        if not isinstance(payload, dict):
            raise ManifestError("a payload is a mapping")
        if sha256_text(_dump(payload)) != raw["payload_sha256"]:
            raise ManifestError("the payload digest disagrees with the payload")
        if kind is not None and raw["kind"] != kind:
            raise ManifestError(f"expected a {kind} record, got {raw['kind']!r}")
        if schema_version is not None and raw["schema_version"] != schema_version:
            raise ManifestError(
                f"expected schema version {schema_version}, got {raw['schema_version']!r}"
            )
        restored = from_json_value(payload)
        if not isinstance(restored, dict):
            raise ManifestError("a payload is a mapping")
        return cls(str(raw["kind"]), int(raw["schema_version"]), str(raw["run_id"]), restored)


# Run manifest ----------------------------------------------------------------------------


def run_identifier(
    configuration_hash: str, parameter_hash: str, seeds: Mapping[str, int], code_version: str
) -> str:
    """Run identifier: the SHA-256 digest of the configuration hash, the parameter hash,
    the seeds and the code version."""
    return content_hash(
        {
            "configuration": configuration_hash,
            "parameters": parameter_hash,
            "seeds": dict(seeds),
            "code": code_version,
        }
    )


def status_counts(statuses: Sequence[PathStatus | str]) -> dict[str, int]:
    """Count of paths by status, every status present with zero where none."""
    counts = {str(status): 0 for status in PathStatus}
    for status in statuses:
        key = str(PathStatus(status))
        counts[key] += 1
    return counts


_HEX64 = frozenset("0123456789abcdef")


def _digest(value: str, name: str) -> str:
    if not (isinstance(value, str) and len(value) == 64 and set(value) <= _HEX64):
        raise ManifestError(f"{name} is a SHA-256 hexadecimal digest")
    return value


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Manifest of a run.

    Attributes:
        run_id: Run identifier (``run_identifier`` of the fields below).
        configuration_hash: Content hash of the configurations of the run.
        parameter_hash: Content hash of the parameter file.
        protocol_checksum: SHA-256 checksum of the research protocol revision in force.
        seeds: Root seeds by name.
        code_version: Digest of the package source (``code_digest``).
        package_versions: Installed versions by package.
        tolerances: Tolerances in force.
        solver_options: Options of every optimiser solve.
        solver_diagnostics: Diagnostics of the solves (counts, timings, retries).
        status_counts: Paths by status.
        inputs: Content hashes of other inputs by name (lattice, regimes, calibration).
    """

    run_id: str
    configuration_hash: str
    parameter_hash: str
    protocol_checksum: str
    seeds: Mapping[str, int]
    code_version: str
    package_versions: Mapping[str, str]
    tolerances: Mapping[str, float] = field(default_factory=lambda: dict(TOLERANCES))
    solver_options: Mapping[str, object] = field(default_factory=dict)
    solver_diagnostics: Mapping[str, object] = field(default_factory=dict)
    status_counts: Mapping[str, int] = field(default_factory=lambda: status_counts(()))
    inputs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "run_id",
            "configuration_hash",
            "parameter_hash",
            "protocol_checksum",
            "code_version",
        ):
            _digest(getattr(self, name), name)
        for name, digest in self.inputs.items():
            _digest(digest, f"input {name}")
        if not self.seeds or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.seeds.values()
        ):
            raise ManifestError("seeds are non-negative integers, at least one")
        expected = run_identifier(
            self.configuration_hash, self.parameter_hash, self.seeds, self.code_version
        )
        if self.run_id != expected:
            raise ManifestError("the run identifier disagrees with its inputs")
        if set(self.status_counts) != {str(s) for s in PathStatus} or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 0
            for v in self.status_counts.values()
        ):
            raise ManifestError("status counts name every status with a non-negative count")

    @classmethod
    def create(
        cls,
        *,
        configuration_hash: str,
        parameter_hash: str,
        protocol_checksum: str,
        seeds: Mapping[str, int],
        code_version: str | None = None,
        solver_options: Mapping[str, object] | None = None,
        solver_diagnostics: Mapping[str, object] | None = None,
        statuses: Sequence[PathStatus | str] = (),
        inputs: Mapping[str, str] | None = None,
    ) -> RunManifest:
        """A manifest with its run identifier, the installed package versions, the code
        digest of the installed source (when not given) and the tolerances in force."""
        code = code_digest() if code_version is None else code_version
        return cls(
            run_id=run_identifier(configuration_hash, parameter_hash, seeds, code),
            configuration_hash=configuration_hash,
            parameter_hash=parameter_hash,
            protocol_checksum=protocol_checksum,
            seeds=dict(seeds),
            code_version=code,
            package_versions=package_versions(),
            solver_options=dict(solver_options or {}),
            solver_diagnostics=dict(solver_diagnostics or {}),
            status_counts=status_counts(statuses),
            inputs=dict(inputs or {}),
        )

    def with_statuses(self, statuses: Sequence[PathStatus | str]) -> RunManifest:
        """The same manifest with the status counts of ``statuses`` added."""
        counts = dict(self.status_counts)
        for key, value in status_counts(statuses).items():
            counts[key] += value
        return RunManifest(
            self.run_id,
            self.configuration_hash,
            self.parameter_hash,
            self.protocol_checksum,
            self.seeds,
            self.code_version,
            self.package_versions,
            self.tolerances,
            self.solver_options,
            self.solver_diagnostics,
            counts,
            self.inputs,
        )

    def _plain(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "configuration_hash": self.configuration_hash,
            "parameter_hash": self.parameter_hash,
            "protocol_checksum": self.protocol_checksum,
            "seeds": dict(self.seeds),
            "code_version": self.code_version,
            "package_versions": dict(self.package_versions),
            "tolerances": dict(self.tolerances),
            "solver_options": dict(self.solver_options),
            "solver_diagnostics": dict(self.solver_diagnostics),
            "status_counts": dict(self.status_counts),
            "inputs": dict(self.inputs),
        }

    def as_record(self) -> dict[str, JsonValue]:
        """Plain JSON form; non-finite floats tagged as in canonical JSON."""
        record = to_json_value(self._plain())
        if not isinstance(record, dict):
            raise ManifestError("a manifest record is a mapping")
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> RunManifest:
        """The manifest of a plain-data record, as ``as_record`` gives it or as a stored
        envelope's payload holds it.

        Raises:
            ManifestError: If a field is missing or invalid.
        """
        record = _map(from_json_value(dict(record)))
        try:
            return cls(
                run_id=str(record["run_id"]),
                configuration_hash=str(record["configuration_hash"]),
                parameter_hash=str(record["parameter_hash"]),
                protocol_checksum=str(record["protocol_checksum"]),
                seeds=_int_map(record["seeds"]),
                code_version=str(record["code_version"]),
                package_versions={k: str(v) for k, v in _map(record["package_versions"]).items()},
                tolerances={k: _float(v) for k, v in _map(record["tolerances"]).items()},
                solver_options=_map(record["solver_options"]),
                solver_diagnostics=_map(record["solver_diagnostics"]),
                status_counts=_int_map(record["status_counts"]),
                inputs={k: str(v) for k, v in _map(record["inputs"]).items()},
            )
        except KeyError as exc:
            raise ManifestError(f"the manifest lacks {exc}") from None

    def envelope(self) -> Envelope:
        """The manifest as a stored record."""
        return Envelope(MANIFEST_KIND, MANIFEST_SCHEMA_VERSION, self.run_id, self._plain())


def _map(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ManifestError("expected a mapping")
    return {str(k): v for k, v in value.items()}


def _int_map(value: object) -> dict[str, int]:
    out: dict[str, int] = {}
    for key, item in _map(value).items():
        if isinstance(item, bool) or not isinstance(item, int):
            raise ManifestError(f"{key} is an integer")
        out[key] = item
    return out


def _float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ManifestError("a tolerance is a number")
    return float(value)


__all__ = [
    "ENVELOPE_VERSION",
    "MANIFEST_KIND",
    "MANIFEST_SCHEMA_VERSION",
    "NON_FINITE_TAG",
    "PACKAGES",
    "TOLERANCES",
    "Envelope",
    "JsonValue",
    "ManifestError",
    "RunManifest",
    "canonical_json",
    "code_digest",
    "content_hash",
    "file_sha256",
    "from_json_value",
    "package_versions",
    "run_identifier",
    "sha256_text",
    "status_counts",
    "to_json_value",
]
