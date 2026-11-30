"""Run manifest, canonical JSON and the record envelope."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from marginbound.config.schema import load_fund_config
from marginbound.market.streams import ROOT_SEED
from marginbound.reporting.manifest import (
    MANIFEST_KIND,
    TOLERANCES,
    Envelope,
    ManifestError,
    RunManifest,
    canonical_json,
    code_digest,
    content_hash,
    file_sha256,
    from_json_value,
    run_identifier,
    sha256_text,
    status_counts,
    to_json_value,
)
from marginbound.simulation.records import PathStatus

ROOT = Path(__file__).resolve().parents[2]
DIGEST = "ab" * 32


def _manifest(
    *, protocol_checksum: str = "03" * 32, seeds: dict[str, int] | None = None
) -> RunManifest:
    return RunManifest.create(
        configuration_hash="01" * 32,
        parameter_hash="02" * 32,
        protocol_checksum=protocol_checksum,
        seeds={"root": ROOT_SEED} if seeds is None else seeds,
        code_version="04" * 32,
        solver_options={"random_seed": 0, "time_limit": math.inf, "presolve": "on"},
        solver_diagnostics={"solves": 120, "retries": 1},
        statuses=["valid", "valid", "liquidity_failure", PathStatus.COMPUTATIONAL_ERROR],
        inputs={"lattice": "05" * 32},
    )


def test_canonical_json_is_deterministic_and_preserves_non_finite_values() -> None:
    first = {"b": [1, 2.5, math.nan], "a": {"y": math.inf, "x": -math.inf}, "c": (True, None)}
    second = {"c": [True, None], "a": {"x": -math.inf, "y": math.inf}, "b": [1, 2.5, math.nan]}
    text = canonical_json(first)
    assert text == canonical_json(second)
    assert text.endswith("\n") and "\n" not in text[:-1]
    assert "NaN" not in text and "Infinity" not in text
    restored = from_json_value(json.loads(text))
    assert isinstance(restored, dict)
    assert math.isnan(restored["b"][2])
    assert restored["a"] == {"x": -math.inf, "y": math.inf}
    assert to_json_value(0.1) == 0.1
    with pytest.raises(ManifestError):
        canonical_json({"$float": "nan"})
    with pytest.raises(ManifestError):
        canonical_json({1: "a"})
    with pytest.raises(ManifestError):
        canonical_json({"a": object()})


def test_envelope_round_trip_and_digest_check() -> None:
    envelope = Envelope("cell_aggregate", 2, DIGEST, {"value": math.nan, "count": 3})
    text = envelope.text()
    assert text == envelope.text()
    record = json.loads(text)
    assert list(record) == sorted(
        ["envelope", "kind", "schema_version", "run_id", "payload_sha256", "payload"]
    )
    assert record["payload_sha256"] == sha256_text(
        json.dumps(record["payload"], sort_keys=True, separators=(",", ":")) + "\n"
    )
    back = Envelope.from_text(text, kind="cell_aggregate", schema_version=2)
    assert back.run_id == DIGEST and back.payload["count"] == 3
    value = back.payload["value"]
    assert isinstance(value, float) and math.isnan(value)
    tampered = text.replace('"count":3', '"count":4')
    with pytest.raises(ManifestError):
        Envelope.from_text(tampered)
    with pytest.raises(ManifestError):
        Envelope.from_text(text, kind="run_manifest")
    with pytest.raises(ManifestError):
        Envelope.from_text(text, schema_version=1)
    with pytest.raises(ManifestError):
        Envelope("", 1, "", {})
    with pytest.raises(ManifestError):
        Envelope.from_text("[]")


def test_run_identifier_depends_on_exactly_its_inputs() -> None:
    base = run_identifier("01" * 32, "02" * 32, {"root": ROOT_SEED}, "04" * 32)
    assert base == run_identifier("01" * 32, "02" * 32, {"root": ROOT_SEED}, "04" * 32)
    assert len(base) == 64
    assert base != run_identifier("01" * 32, "02" * 32, {"root": ROOT_SEED + 1}, "04" * 32)
    assert base != run_identifier("09" * 32, "02" * 32, {"root": ROOT_SEED}, "04" * 32)
    assert base != run_identifier("01" * 32, "02" * 32, {"root": ROOT_SEED}, "09" * 32)
    manifest = _manifest()
    assert manifest.run_id == base
    assert _manifest(protocol_checksum="07" * 32).run_id == base


def test_manifest_content_and_round_trip() -> None:
    manifest = _manifest()
    assert manifest.status_counts == {
        "valid": 2,
        "liquidity_failure": 1,
        "invalid_input": 0,
        "optimiser_error": 0,
        "computational_error": 1,
    }
    assert set(manifest.package_versions) >= {"python", "numpy", "scipy", "highspy", "marginbound"}
    assert manifest.tolerances == dict(TOLERANCES)
    assert RunManifest.from_record(manifest.as_record()) == manifest
    envelope = manifest.envelope()
    assert envelope.kind == MANIFEST_KIND and envelope.run_id == manifest.run_id
    stored = Envelope.from_text(envelope.text(), kind=MANIFEST_KIND)
    assert RunManifest.from_record(stored.payload) == manifest
    more = manifest.with_statuses(["valid", "optimiser_error"])
    assert more.status_counts["valid"] == 3 and more.status_counts["optimiser_error"] == 1
    text = envelope.text()
    assert '"/' not in text
    with pytest.raises(ManifestError):
        RunManifest.from_record({**manifest.as_record(), "run_id": "0" * 64})
    with pytest.raises(ManifestError):
        _manifest(protocol_checksum="not a digest")
    with pytest.raises(ManifestError):
        _manifest(seeds={})


def test_tolerances_are_those_fixed_before_evaluation() -> None:
    assert TOLERANCES["ledger_identity"] == 1e-9
    assert TOLERANCES["inventory_conservation"] == 1e-9
    assert TOLERANCES["free_balance_floor"] == 1e-12
    assert TOLERANCES["optimiser_residual"] == 1e-6
    assert TOLERANCES["optimiser_rounding_grid"] == 1e-6
    assert TOLERANCES["exposure_brute_force"] == 1e-12
    assert TOLERANCES["reproduction"] == 1e-9
    assert TOLERANCES["numerical_unmet_amount"] == 1e-6
    assert TOLERANCES["computational_share_limit"] == 0.001


def test_hashes_of_content_and_code() -> None:
    config = load_fund_config(ROOT / "config" / "reference.json")
    assert content_hash(config) == content_hash(config.model_dump(mode="json"))
    assert content_hash({"a": 1, "b": 2}) == content_hash({"b": 2, "a": 1})
    assert code_digest() == code_digest()
    assert len(file_sha256(ROOT / "config" / "reference.json")) == 64
    with pytest.raises(ManifestError):
        file_sha256(ROOT / "config" / "absent.json")
    assert status_counts([]) == {str(s): 0 for s in PathStatus}
