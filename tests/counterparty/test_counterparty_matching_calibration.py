"""The calibration run: its files, manifest, loaders and determinism, on small samples."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from counterparty_testing import model

from marginbound.counterparty.calibrate import (
    CalibrationRunError,
    CalibrationSettings,
    distress_for,
    load_distress_table,
    load_manifest,
    load_scale_curve,
    load_scale_curves,
    load_scales_record,
    load_terminal_curve,
    run_calibration,
)
from marginbound.counterparty.distress import distress_index
from marginbound.counterparty.intensity import cumulative_default_probability
from marginbound.counterparty.matching import match_survival_curve
from marginbound.counterparty.types import (
    ROOT_RESIDUAL_TOLERANCE,
    CounterpartyTimeline,
    intensity_paths,
    intensity_preset,
)
from marginbound.market.paths import simulate_equity
from marginbound.market.streams import PathBlock, calibration_set

SETTINGS = CalibrationSettings(
    regimes=("full",),
    presets=(intensity_preset("low"), intensity_preset("high")),
    betas=(-1.0, 0.0, 2.0),
    table_paths=3_000,
    calibration_paths=2_000,
    calibration_sets=3,
    verification_paths=12_000,
    chunk_paths=900,
    batch_paths=1_000,
    table_days_per_pass=15,
)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("intensity") / "inline"
    run_calibration(SETTINGS, out, workers=1)
    return out


def test_files_and_manifest(directory: Path) -> None:
    manifest = load_manifest(directory)
    assert manifest["root_seed"] == SETTINGS.root_seed
    assert manifest["meets_declared_sample_sizes"] is False
    assert manifest["laws"] == ["student_t", "gaussian"] and manifest["regimes"] == ["full"]
    samples = manifest["samples"]
    assert samples["distress_table"]["n_paths"] == 3_000
    assert samples["distress_table"]["purpose"] == "distress_table"
    assert [s["purpose"] for s in samples["calibration"]] == [
        f"intensity_calibration.{k}" for k in range(3)
    ]
    assert [s["first_path_id"] for s in samples["calibration"]] == [
        calibration_set(k).first_path_id for k in range(3)
    ]
    assert samples["verification"]["n_paths"] == 12_000
    expected = {
        "distress/student_t-full.json",
        "distress/student_t-full.ranks.npy",
        "distress/student_t-full.values.npy",
        "scales/student_t-full.json",
        "scales/gaussian-full.json",
    }
    assert set(manifest["files"]) == expected
    for name, digest in manifest["files"].items():
        assert _digest(directory / name) == digest
    assert manifest["numerics"]["root_residual_tolerance"] == ROOT_RESIDUAL_TOLERANCE
    summary = {(row["law"], row["regime"]): row for row in manifest["verification_summary"]}
    for row in summary.values():
        assert row["cases"] == 6 and row["all_unique"] is True
        assert row["max_residual"] <= ROOT_RESIDUAL_TOLERANCE
    record = json.loads((directory / "run_record.json").read_text())
    assert record["workers"] == 1 and record["wall_seconds"] > 0.0


def test_worker_count_does_not_change_any_file(directory: Path, tmp_path: Path) -> None:
    manifest = run_calibration(SETTINGS, tmp_path / "pool", workers=2)
    assert manifest["files"] == load_manifest(directory)["files"]


def test_loaded_curves_are_the_frozen_scales(directory: Path) -> None:
    tl = CounterpartyTimeline(model().dates)
    m = model("reference", "full", "gaussian")
    block = PathBlock(calibration_set(1), 0, SETTINGS.calibration_paths)
    distress = distress_index(simulate_equity(m, block, 29), m)
    solved = match_survival_curve(0.10, 2.0, distress, tl, calibration_set=1)
    loaded = load_scale_curve(
        "gaussian", "full", "high", 2.0, calibration_set=1, directory=directory
    )
    np.testing.assert_array_equal(loaded.scale, solved.curve.scale)
    assert loaded.calibration_set == 1 and loaded.n_paths == SETTINGS.calibration_paths
    assert loaded.max_residual == solved.max_residual
    # Frozen: applying the stored scale reproduces the target on its calibration set.
    pd = cumulative_default_probability(intensity_paths("dealer_a", loaded, distress, tl))
    np.testing.assert_allclose(
        pd.mean(axis=0), tl.target_cumulative_probability(0.10), rtol=1e-12, atol=1e-13
    )
    curves = load_scale_curves("student_t", "full", directory=directory)
    assert set(curves) == {(p, b) for p in ("low", "high") for b in (-1.0, 0.0, 2.0)}
    assert all(len(sets) == 3 for sets in curves.values())
    np.testing.assert_allclose(curves[("low", 0.0)][0].scale[1:], 0.001, rtol=1e-13)
    terminal = load_terminal_curve("gaussian", "full", "low", -1.0, directory=directory)
    np.testing.assert_array_equal(terminal.scale[1:], terminal.scale[1])
    assert terminal.scale[0] == 0.0


def test_stored_table_and_index(directory: Path) -> None:
    table = load_distress_table("full", directory=directory)
    m = model("reference", "full", "student_t")
    assert table.n_paths == 3_000 and table.matches(m) and table.ks_distance is not None
    paths = simulate_equity(m, PathBlock(calibration_set(0), 0, 50))
    np.testing.assert_array_equal(
        distress_for(paths, m, directory=directory).values,
        distress_index(paths, m, table).values,
    )
    gaussian = model("reference", "full", "gaussian")
    np.testing.assert_array_equal(
        distress_for(paths, gaussian, directory=directory).values,
        distress_index(paths, gaussian).values,
    )


def test_scales_record_content(directory: Path) -> None:
    record = load_scales_record("student_t", "full", directory)
    assert record["law"] == "student_t" and record["horizon"] == 30
    assert len(record["dates"]) == 31 and record["year_fractions"][1] == pytest.approx(2 / 365)
    for case in record["cases"]:
        assert len(case["sets"]) == 3 and len(case["target"]) == 31
        primary = case["sets"][0]
        assert primary["canonical_in_sample_gap"] <= ROOT_RESIDUAL_TOLERANCE + 1e-15
        assert len(primary["days"]["slope"]) == 30 and min(primary["days"]["slope"]) > 0.0
        assert max(primary["days"]["floor_value"]) <= 0.0
        assert min(primary["days"]["upper_value"]) > 0.0
        assert case["passed"] == primary["verification"]["passed"]
        assert case["sets_passed"] == sum(s["verification"]["passed"] for s in case["sets"])
        distribution = primary["default_day"]["distribution"]
        assert sum(distribution) == pytest.approx(1.0, abs=1e-12)
        assert case["approximation"][1] == 1.0
        assert "scale" in case["terminal_only"]
    assert record["distress"]["table"] == "student_t-full"
    assert record["distress"]["table_ks_distance"] is not None
    gaussian = load_scales_record("gaussian", "full", directory)["distress"]
    assert gaussian["table"] is None and gaussian["table_ks_distance"] is None
    assert gaussian["verification_outside_table"] == 0
    joint = record["joint_default"]
    assert [j["preset"] for j in joint] == ["low", "high"]
    ratio = np.asarray(joint[0]["by_set"][0]["ratio"])
    np.testing.assert_allclose(ratio[1], 1.0, rtol=1e-12)
    assert joint[0]["batches"] == 12


def test_loader_and_settings_errors(directory: Path, tmp_path: Path) -> None:
    with pytest.raises(CalibrationRunError):
        load_scale_curve("gaussian", "full", "medium", 2.0, directory=directory)
    with pytest.raises(CalibrationRunError):
        load_scale_curve("gaussian", "full", "low", 0.5, directory=directory)
    with pytest.raises(CalibrationRunError):
        load_scale_curve("gaussian", "full", "low", 0.0, calibration_set=7, directory=directory)
    with pytest.raises(CalibrationRunError):
        load_manifest(tmp_path)
    (tmp_path / "manifest.json").write_text('{"schema_version": 0}')
    with pytest.raises(CalibrationRunError):
        load_manifest(tmp_path)
    for change in (
        {"laws": ("laplace",)},
        {"regimes": ("unknown",)},
        {"betas": (1.0, 1.0)},
        {"calibration_sets": 11},
        {"verification_paths": 1},
        {"batch_paths": 0},
    ):
        with pytest.raises(CalibrationRunError):
            CalibrationSettings(**change)
    with pytest.raises(CalibrationRunError):
        run_calibration(SETTINGS, tmp_path / "none", workers=0)
    assert CalibrationSettings().meets_standards


def test_committed_calibration_is_complete_and_consistent() -> None:
    directory = Path("data/calibration/intensity")
    manifest = load_manifest(directory)
    assert manifest["meets_declared_sample_sizes"] is True
    assert manifest["samples"]["distress_table"]["n_paths"] >= 10_000_000
    assert len(manifest["samples"]["calibration"]) == 10
    assert all(s["n_paths"] >= 4_000_000 for s in manifest["samples"]["calibration"])
    assert manifest["samples"]["verification"]["n_paths"] >= 4_000_000
    for name, digest in manifest["files"].items():
        assert _digest(directory / name) == digest
    regimes = ("full", "equity_stressed", "rate_stressed", "calm")
    assert tuple(manifest["regimes"]) == regimes
    for regime in regimes:
        assert load_distress_table(regime, directory=directory).matches(
            model("reference", regime, "student_t")
        )
        for law in ("student_t", "gaussian"):
            distress = load_scales_record(law, regime, directory)["distress"]
            assert (distress["table"] is None) is (law == "gaussian")
            assert (distress["table_ks_distance"] is None) is (law == "gaussian")
            curves = load_scale_curves(law, regime, directory=directory)
            assert len(curves) == 21 and all(len(sets) == 10 for sets in curves.values())
            for sets in curves.values():
                assert all(c.max_residual <= ROOT_RESIDUAL_TOLERANCE for c in sets)
