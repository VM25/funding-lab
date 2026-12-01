"""Exposure profiles of the reference book by the exposure-only engine."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from marginbound.reporting.manifest import Envelope, RunManifest
from marginbound.stress.exposure import (
    EXPOSURE_BOOK,
    EXPOSURE_KIND,
    ExposureStudyError,
    compute_exposure,
    exposure_directory,
    stored_exposure,
    write_exposure,
)

ROOT = Path(__file__).resolve().parents[2]
CHECKSUM = "0" * 64


def test_exposure_record_and_manifest(tmp_path: Path) -> None:
    study = compute_exposure(ROOT, protocol_checksum=CHECKSUM, n_paths=40, chunk_paths=15)
    again = compute_exposure(ROOT, protocol_checksum=CHECKSUM, n_paths=40, chunk_paths=40)
    assert study.record.text() == again.record.text()
    payload = study.record.payload
    sample = payload["sample"]
    assert isinstance(sample, dict)
    assert sample["n_paths"] == 40 and sample["first_path_id"] == 0
    exposure = payload["exposure"]
    assert isinstance(exposure, dict)
    assert exposure["netting_sets"] == ["dealer_a", "dealer_b", "aggregate"]
    assert exposure["margin_periods"] == [1, 5, 10]
    assert exposure["levels"] == [0.95, 0.99]
    profiles = exposure["profiles"]
    assert isinstance(profiles, list) and len(profiles) == 2 * 3 + 4 * 3 * 3
    measures = {p["measure"] for p in profiles}
    assert {"close_out_replacement_cost", "close_out_posted_collateral"} <= measures
    assert study.manifest.protocol_checksum == CHECKSUM
    assert study.record.run_id == study.manifest.run_id
    record, manifest = write_exposure(tmp_path, study)
    assert record.parent == exposure_directory(tmp_path)
    assert (
        RunManifest.from_record(Envelope.from_text(manifest.read_text(encoding="utf-8")).payload)
        == study.manifest
    )
    found = stored_exposure(tmp_path)
    assert found is not None
    artefact, stored = found
    assert artefact == f"{EXPOSURE_KIND}/{record.stem}"
    assert stored == payload
    assert stored_exposure(tmp_path / "none") is None
    shutil.copyfile(record, record.with_name("exposure-0000000000000000.json"))
    with pytest.raises(ExposureStudyError):
        stored_exposure(tmp_path)


def test_exposure_refuses_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ExposureStudyError):
        compute_exposure(ROOT, protocol_checksum=CHECKSUM, n_paths=0)
    assert not (tmp_path / EXPOSURE_BOOK).exists()
    with pytest.raises(ExposureStudyError):
        compute_exposure(tmp_path, protocol_checksum=CHECKSUM, n_paths=4)
