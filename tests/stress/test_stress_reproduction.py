"""What bit for bit means in the sample-based verification: the reference platform recorded
with the stored sample, exact comparison on it, comparison within the stated tolerance on
any other, and the statement of each."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest
from stress_testing import ROOT

from marginbound.reporting.manifest import Envelope
from marginbound.stress.cells import (
    REFERENCE_CONFIGURATION,
    Cell,
    DesignGroup,
    FundingRegimeRef,
    MarketShock,
)
from marginbound.stress.reproduction import (
    ABSOLUTE_TOLERANCE,
    RELATIVE_TOLERANCE,
    SAMPLE_KIND,
    SAMPLE_RECORD,
    Platform,
    ReproductionError,
    ReproductionSample,
    comparison_statement,
    draw_sample,
    record_platform,
    rows_match,
    store_sample,
    texts_match,
    values_match,
    verify_reproduction,
)
from marginbound.stress.storage import StudyStore
from marginbound.stress.study import StudyGroup, StudyPlan, StudyScale
from marginbound.stress.summary import empty_summary

REFERENCE = Platform("Darwin", "arm64")
OTHER = Platform("Linux", "x86_64")


def _plan() -> StudyPlan:
    flat = Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef("severe"),
        5.0,
        "waterfall",
        shock=MarketShock.flat(),
    )
    group = StudyGroup("A", "flat", "Flat market", DesignGroup("flat", "Flat market", (flat,)))
    return StudyPlan((group,), StudyScale())


def _rows() -> np.ndarray:
    rows = empty_summary(2)
    rows["path_id"] = [3, 4]
    rows["min_headroom"] = [1.25, -0.5]
    rows["unmet_amount"] = [np.nan, 0.75]
    rows["status"] = [0, 1]
    return rows


def test_rows_match_bit_for_bit_or_within_the_tolerance() -> None:
    first = _rows()
    assert rows_match(first, first.copy(), exact=True)
    close = first.copy()
    close["min_headroom"][0] *= 1.0 + 0.1 * RELATIVE_TOLERANCE
    assert not rows_match(first, close, exact=True)
    assert rows_match(first, close, exact=False)
    far = first.copy()
    far["min_headroom"][0] *= 1.0 + 10.0 * RELATIVE_TOLERANCE
    assert not rows_match(first, far, exact=False)
    status = first.copy()
    status["status"][1] = 0
    assert not rows_match(first, status, exact=False)


def test_records_match_byte_for_byte_or_as_values_within_the_tolerance() -> None:
    first = '{"a": 1.0, "b": [0.5, "x", true, null]}'
    second = '{"a": 1.0000000000001, "b": [0.5, "x", true, null]}'
    assert not texts_match(first, second, exact=True)
    assert texts_match(first, second, exact=False)
    assert not texts_match(first, '{"a": 1.1, "b": [0.5, "x", true, null]}', exact=False)
    assert not texts_match(first, '{"a": 1.0, "b": [0.5, "y", true, null]}', exact=False)
    assert values_match(ABSOLUTE_TOLERANCE / 2.0, 0.0)
    assert not values_match(True, 1)
    assert not values_match({"a": 1}, {"b": 1})


def test_the_statement_says_where_bit_for_bit_is_defined() -> None:
    same = comparison_statement(REFERENCE, REFERENCE)
    assert "reference platform Darwin/arm64" in same and "bit for bit" in same
    other = comparison_statement(REFERENCE, OTHER)
    assert "bit-for-bit agreement is defined for the reference platform only" in other
    assert "run on Linux/x86_64" in other and "Darwin/arm64" in other
    assert repr(RELATIVE_TOLERANCE) in other and repr(ABSOLUTE_TOLERANCE) in other
    assert Platform.parse("Darwin/arm64") == REFERENCE
    with pytest.raises(ReproductionError):
        Platform.parse("Darwin")


def test_the_sample_records_the_platform_it_was_generated_on(tmp_path: Path) -> None:
    plan = _plan()
    store = StudyStore(tmp_path, study_root=tmp_path / "study")
    sample = store_sample(store, plan)
    assert sample.platform == Platform.current()
    assert sample.draw() == draw_sample(plan)
    assert store_sample(store, plan) == sample
    stored = store.read_record(SAMPLE_KIND, SAMPLE_RECORD)
    assert stored is not None and stored.payload["platform"] == Platform.current().as_record()
    assert ReproductionSample.from_record(stored.payload) == sample


def test_a_sample_without_its_platform_needs_it_given(tmp_path: Path) -> None:
    plan = _plan()
    store = StudyStore(tmp_path, study_root=tmp_path / "study")
    unrecorded = draw_sample(plan)
    store.write_record(Envelope(SAMPLE_KIND, 1, "", unrecorded.as_record()), SAMPLE_RECORD)
    with pytest.raises(ReproductionError, match="not recorded"):
        verify_reproduction(plan, store, ROOT, rebuild=lambda twin: None)
    verification = verify_reproduction(
        plan, store, ROOT, rebuild=lambda twin: None, generated_on=REFERENCE, current=OTHER
    )
    assert verification.reference_platform == REFERENCE and verification.platform == OTHER
    assert not verification.bit_for_bit
    assert "defined for the reference platform only" in verification.statement
    assert verification.as_record()["comparison"] == "within_tolerance"
    stored = store.read_record(SAMPLE_KIND, SAMPLE_RECORD)
    assert stored is not None and stored.payload["platform"] == REFERENCE.as_record()
    assert record_platform(store, REFERENCE).platform == REFERENCE
    with pytest.raises(ReproductionError):
        record_platform(store, OTHER)
    same = verify_reproduction(plan, store, ROOT, rebuild=lambda twin: None, current=REFERENCE)
    assert same.bit_for_bit and same.as_record()["tolerance"] is None
