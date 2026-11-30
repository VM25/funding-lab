"""The dependence study record: every figure against a direct computation on the same
paths, exactly one at independence, independent of the block size, and its spread across
calibration sets; on a small calibration written for the test."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from counterparty_testing import DEALER_A, DEALER_B, reference_parameters
from typer.testing import CliRunner

from marginbound.cli import app as cli
from marginbound.config.schema import load_fund_config
from marginbound.counterparty.calibrate import CalibrationSettings, run_calibration
from marginbound.counterparty.dependence import (
    BOOK_CONFIGURATIONS,
    SCHEMA_VERSION,
    DependenceStudyError,
    DependenceStudySettings,
    dependence_study,
    read_record,
    run_identifier,
    write_record,
)
from marginbound.counterparty.estimators import (
    AGGREGATE,
    dependence_measure,
    expected_credit_loss,
)
from marginbound.counterparty.study import CounterpartyModel, DealerIntensity
from marginbound.counterparty.types import CounterpartyError, ExposureBasis, intensity_preset
from marginbound.market.streams import PRODUCTION, PathBlock

PATHS = 900
BATCHES = 10
CALIBRATION = CalibrationSettings(
    regimes=("full",),
    presets=(intensity_preset("high"),),
    betas=(0.0, 2.0),
    table_paths=3_000,
    calibration_paths=2_000,
    calibration_sets=2,
    verification_paths=4_000,
    chunk_paths=900,
    batch_paths=1_000,
    table_days_per_pass=15,
)


@pytest.fixture(scope="module")
def calibration(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("dependence") / "intensity"
    run_calibration(CALIBRATION, out, workers=1)
    return out


def _settings(calibration: Path, block: int = 250) -> DependenceStudySettings:
    return DependenceStudySettings(
        laws=("student_t",),
        presets=(intensity_preset("high"),),
        betas=(0.0, 2.0),
        margin_periods=(1, 10),
        moves=(0.0, -0.05),
        n_paths=PATHS,
        block_paths=block,
        batches=BATCHES,
        calibration=calibration,
    )


@pytest.fixture(scope="module")
def record(calibration: Path) -> dict[str, Any]:
    return dependence_study(_settings(calibration))


def _case(record: dict[str, Any], book: str, beta: float) -> dict[str, Any]:
    (laws,) = [b["laws"] for b in record["books"] if b["book"] == book]
    (cases,) = [law["cases"] for law in laws if law["law"] == "student_t"]
    (case,) = [c for c in cases if c["beta"] == beta]
    found: dict[str, Any] = case
    return found


def _entry(case: dict[str, Any], dealer: str, basis: str, m: int, j: float) -> dict[str, Any]:
    (entry,) = [
        e
        for e in case["dependence"]
        if (e["dealer"], e["basis"], e["margin_period"], e["move"]) == (dealer, basis, m, j)
    ]
    found: dict[str, Any] = entry
    return found


def _paths(calibration: Path, book: str, beta: float, calibration_set: int = 0) -> Any:
    model = CounterpartyModel.build(
        load_fund_config(BOOK_CONFIGURATIONS[book]),
        reference_parameters(),
        [DealerIntensity.of(d, "high", beta) for d in (DEALER_A, DEALER_B)],
        regime="full",
        law="student_t",
        calibration_set=calibration_set,
        directory=calibration,
    )
    return model.simulate(PathBlock(PRODUCTION, 0, PATHS))


def test_record_identity_and_sample(
    record: dict[str, Any], calibration: Path, tmp_path: Path
) -> None:
    assert record["schema_version"] == SCHEMA_VERSION
    assert record["run_id"] == run_identifier(_settings(calibration))
    assert record["sample"] == {
        "purpose": "production",
        "first_path_id": PRODUCTION.first_path_id,
        "last_path_id": PRODUCTION.first_path_id + PATHS - 1,
        "n_paths": PATHS,
        "batches": BATCHES,
    }
    assert [b["book"] for b in record["books"]] == ["reference", "right_way_control"]
    inputs = record["inputs"]
    assert set(inputs["configurations"]) == {"reference", "right_way_control"}
    assert inputs["calibration"]["scales_sha256"].keys() == {"student_t-full"}
    assert inputs["protocol"] is None
    case = _case(record, "reference", 2.0)
    entries = case["dependence"]
    assert len(entries) == 3 * 2 * 2 * 2
    labels = {e["move"]: e["assumption"] for e in entries}
    assert labels[0.0] is None and "Synthetic assumption" in labels[-0.05]
    path = write_record(record, tmp_path)
    assert read_record(path) == record
    (tmp_path / "bad.json").write_text('{"schema_version": 0}')
    with pytest.raises(DependenceStudyError):
        read_record(tmp_path / "bad.json")


@pytest.mark.parametrize("book", ["reference", "right_way_control"])
def test_dependence_equals_the_direct_estimator(
    record: dict[str, Any], calibration: Path, book: str
) -> None:
    paths = _paths(calibration, book, 2.0)
    case = _case(record, book, 2.0)
    for basis in ExposureBasis:
        for m in (1, 10):
            for j in (0.0, -0.05):
                tops, bottoms = 0.0, 0.0
                for dealer in (DEALER_A, DEALER_B):
                    exposure = paths.close_out(dealer, m, j)
                    direct = dependence_measure(
                        paths.intensities[dealer], exposure, basis, batches=BATCHES
                    )
                    entry = _entry(case, dealer, str(basis), m, j)
                    assert entry["value"] == pytest.approx(direct.value, rel=1e-12)
                    assert entry["standard_error"] == pytest.approx(direct.standard_error, rel=1e-9)
                    assert entry["batches"] == BATCHES and entry["n_paths"] == PATHS
                    positive = np.any(exposure.exposure(basis)[:, 1:] > 0.0, axis=1)
                    assert entry["paths_with_exposure"] == int(positive.sum())
                    defaults = int(paths.defaults.defaulted(dealer).sum())
                    assert entry["sampled_defaults"] == defaults
                    tops += direct.numerator
                    bottoms += direct.denominator
                pooled = _entry(case, AGGREGATE, str(basis), m, j)
                assert pooled["value"] == pytest.approx(tops / bottoms, rel=1e-12)
                assert pooled["sampled_default_interval"] is None


def test_independence_gives_exactly_one_and_no_spread(record: dict[str, Any]) -> None:
    for book in ("reference", "right_way_control"):
        case = _case(record, book, 0.0)
        for entry in case["dependence"]:
            assert abs(entry["value"] - 1.0) <= 1e-12
        for by_basis in case["dependence_across_calibration_sets"].values():
            for spread in by_basis.values():
                assert spread["sets"] == [0, 1]
                assert spread["standard_deviation"] == 0.0
                assert spread["minimum"] == spread["maximum"]


def test_expected_loss_and_spread_against_direct_estimators(
    record: dict[str, Any], calibration: Path
) -> None:
    case = _case(record, "reference", 2.0)
    by_set = [_paths(calibration, "reference", 2.0, k) for k in (0, 1)]
    for dealer in (DEALER_A, DEALER_B):
        for basis in ExposureBasis:
            (loss,) = [
                e
                for e in case["expected_credit_loss"]
                if (e["dealer"], e["basis"]) == (dealer, str(basis))
            ]
            values = []
            measures = []
            for paths in by_set:
                exposure = paths.close_out(dealer)
                values.append(
                    expected_credit_loss(paths.intensities[dealer], exposure, basis=basis)
                )
                measures.append(
                    dependence_measure(
                        paths.intensities[dealer], exposure, basis, batches=BATCHES
                    ).value
                )
            assert loss["expected_loss"] == pytest.approx(values[0].expected_loss, rel=1e-12)
            assert loss["standard_error"] == pytest.approx(values[0].standard_error, rel=1e-9)
            spread = loss["calibration_spread"]
            assert spread["values"] == pytest.approx([v.expected_loss for v in values], rel=1e-12)
            assert spread["production"] == spread["values"][0]
            dependence = case["dependence_across_calibration_sets"][dealer][str(basis)]
            assert dependence["values"] == pytest.approx(measures, rel=1e-12)
            reference = _entry(case, dealer, str(basis), 10, 0.0)
            assert dependence["production"] == pytest.approx(reference["value"], rel=1e-12)


def test_block_size_changes_nothing_beyond_rounding(
    record: dict[str, Any], calibration: Path
) -> None:
    other = dependence_study(_settings(calibration, block=PATHS))
    assert other["run_id"] == record["run_id"]
    for book in ("reference", "right_way_control"):
        for beta in (0.0, 2.0):
            ours = _case(record, book, beta)["dependence"]
            theirs = _case(other, book, beta)["dependence"]
            for a, b in zip(ours, theirs, strict=True):
                assert a["value"] == pytest.approx(b["value"], rel=1e-12)
                assert a["sampled_defaults"] == b["sampled_defaults"]


def test_settings_are_checked(calibration: Path) -> None:
    for change in (
        {"books": ("unknown",)},
        {"laws": ("laplace",)},
        {"betas": (1.0, 1.0)},
        {"n_paths": 5, "batches": 10},
        {"block_paths": 0},
        {"moves": (-1.5,)},
    ):
        with pytest.raises(CounterpartyError):
            DependenceStudySettings(**change)
    missing = DependenceStudySettings(
        laws=("student_t",),
        presets=(intensity_preset("low"),),
        n_paths=20,
        batches=2,
        calibration=calibration,
    )
    with pytest.raises(DependenceStudyError):
        dependence_study(missing)


def test_the_command_line_offers_the_study() -> None:
    plain = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200"}
    result = CliRunner().invoke(cli, ["run", "study", "--help"], env=plain)
    assert result.exit_code == 0
    text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--paths" in text and "--protocol" in text
