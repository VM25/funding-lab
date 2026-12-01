"""Website datasets of the stress and counterparty views, built from the repository's own
published records: provenance of every figure, labels, plain text, size, spot values against
the records, replays and determinism."""

from __future__ import annotations

import json
import math
import platform
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from marginbound.reporting.site import STATUSES, UNITS, SiteContext, datasets
from marginbound.reporting.site.outcomes import DATASETS

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "data" / "study"
pytestmark = [
    pytest.mark.skipif(
        not (STUDY / "headline" / "headline.json").is_file(),
        reason="the published records are not present",
    ),
    pytest.mark.skipif(
        (platform.system(), platform.machine()) != ("Darwin", "arm64"),
        reason="replays of published cases match bit for bit on the reference platform only",
    ),
]

SIZE_LIMIT = 400_000
"""Bytes a dataset may take, so that it loads at once."""
FORBIDDEN = re.compile(
    r"\b(we|our|us|you|your|i|simulation|simulated|paths?|dataset|artefact|artifact|payload|"
    r"cells?|pipeline|algorithm|parameters?|hypothesis|experiment|protocol|validation|test|"
    r"bug|todo|implementation|code|api|json|novel|robust|comprehensive|seamless|powerful|"
    r"cutting-edge|state-of-the-art|institutional-grade|live|real|engine|H[1-4])\b",
    re.IGNORECASE,
)
"""Words that must not appear in visible text."""
FAILURE_INCIDENCE = re.compile(
    r"(?:^|\.)(?:failure|economic_failure|numerical_failure)\.(?:base|other)_rate$"
    r"|failure_incidence|weighted_incidence|\.value\.(?:contractual|economic)$"
)
"""Cited fields of a share of failing trials (not a difference, a p-value or another share)."""


def _text(data: object) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


@pytest.fixture(scope="module")
def built() -> dict[str, Any]:
    context = SiteContext(ROOT)
    return {name: json.loads(_text(build(context))) for name, build in DATASETS.items()}


def _walk(node: object, path: str = "") -> Iterator[tuple[str, object]]:
    yield path, node
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _walk(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _walk(value, f"{path}[{i}]")


def _figures(data: object) -> Iterator[tuple[str, Mapping[str, Any]]]:
    for path, node in _walk(data):
        if isinstance(node, dict) and "source" in node:
            yield path, node


def _visible(node: object, field: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key not in ("key", "source", "unit", "status"):
                yield from _visible(value, key)
    elif isinstance(node, list):
        for value in node:
            yield from _visible(value, field)
    elif isinstance(node, str):
        yield field, node


def _find(rows: list[Any], key: str) -> Any:
    found = [row for row in rows if row["key"] == key]
    assert len(found) == 1, key
    return found[0]


def _claim_index(field: str) -> int:
    found = re.search(r"claims\[(\d+)\]", field)
    assert found is not None, field
    return int(found.group(1))


def _record(relative: str) -> Any:
    return json.loads((ROOT / relative).read_text())


def test_the_module_datasets_are_registered() -> None:
    assert set(DATASETS) <= set(datasets())


def test_every_dataset_is_small(built: dict[str, Any]) -> None:
    for name, data in built.items():
        assert len(_text(data).encode()) < SIZE_LIMIT, name


def test_every_figure_cites_an_existing_record_with_a_declared_unit(
    built: dict[str, Any],
) -> None:
    for name, data in built.items():
        figures = list(_figures(data))
        assert figures, name
        for path, item in figures:
            where = f"{name}{path}"
            assert (ROOT / item["source"]["file"]).is_file(), where
            assert item["source"]["field"], where
            assert item["unit"] in UNITS, where
            assert item["status"] in STATUSES, where
            assert ("value" in item) != ("values" in item), where
            if item["status"] in ("not_computed", "not_applicable"):
                assert item.get("value") is None, where
            if item["status"] == "not_computed":
                assert item.get("note"), where
            if item["status"] == "no_failure_observed":
                assert item["value"] == 0.0 and item["upper"] > 0.0, where
            if item["status"] == "computed" and item.get("value") is None and "value" in item:
                assert item.get("note"), where
            numbers = [item.get("value"), *item.get("values", [])]
            for bound in (item.get("lower"), item.get("upper")):
                numbers.extend(bound if isinstance(bound, list) else [bound])
            for value in numbers:
                assert value is None or math.isfinite(value), where


def test_zero_failure_incidence_reads_no_failure_observed(built: dict[str, Any]) -> None:
    checked = 0
    for name, data in built.items():
        for path, item in _figures(data):
            if (
                item["unit"] != "share"
                or item.get("value") != 0
                or not FAILURE_INCIDENCE.search(item["source"]["field"])
            ):
                continue
            where = f"{name}{path}"
            assert item["status"] == "no_failure_observed", where
            assert item["events"] == 0 and item["trials"] > 0, where
            checked += 1
    assert checked > 0


def test_every_key_has_a_label(built: dict[str, Any]) -> None:
    for name, data in built.items():
        for path, node in _walk(data):
            if isinstance(node, dict) and "key" in node:
                assert isinstance(node.get("label"), str) and node["label"], f"{name}{path}"


def test_visible_text_is_plain(built: dict[str, Any]) -> None:
    for name, data in built.items():
        for field, text in _visible(data):
            assert "\u2014" not in text and "\u2013" not in text, (name, text)
            if field in ("callTime", "settlementTime"):
                continue
            assert FORBIDDEN.search(text) is None, (name, field, text)
            assert re.search(r"lev\d|_", text) is None, (name, field, text)


def test_availability_states_every_combination(built: dict[str, Any]) -> None:
    rows = built["stress"]["availability"]
    assert len(rows) == 54
    computed = [row for row in rows if row["status"] == "computed"]
    assert len(computed) == 22
    assert all(row["reason"] for row in rows if row["status"] == "not_computed")
    optimising = [r for r in computed if r["policies"][4]["status"] == "computed"]
    assert len(optimising) == 4
    assert sum(1 for row in computed if "normalMoves" in row) == 4


def test_failure_incidence_equals_the_register(built: dict[str, Any]) -> None:
    cells = built["stress"]["cells"]
    assert len(cells) == 88 + 12 + 4
    cell = _find(cells, "lev14-cash10|severe|rate_stressed|student_t|waterfall")
    contractual = cell["failure"]["contractual"]
    assert (contractual["events"], contractual["trials"]) == (1705, 8000)
    assert cell["failure"]["economic"]["events"] == 1698
    assert cell["failure"]["numerical"]["events"] == 7
    register = _record(contractual["source"]["file"])
    index = _claim_index(contractual["source"]["field"])
    published = register["payload"]["claims"][index]["value"]["contractual"]
    assert contractual["value"] == published["estimate"]
    assert contractual["lower"] == published["lower"]
    quiet = _find(cells, "lev14-cash10|tightened|full|student_t|buffer")
    assert quiet["failure"]["contractual"]["status"] == "no_failure_observed"
    sampled = _find(cells, "lev14-cash10|tightened|rate_stressed|student_t|rolling_horizon")
    assert sampled["estimation"]["key"] == "targeted_sample"
    assert sampled["failure"]["contractual"]["value"] == pytest.approx(0.0038125)
    assert sampled["survival"]["atHorizon"]["status"] == "not_computed"


def test_differences_and_law_sensitivity_equal_the_records(built: dict[str, Any]) -> None:
    data = built["stress-differences"]
    assert len(data["differences"]) == 132 + 12
    row = _find(
        data["differences"], "lev14-cash10|severe|rate_stressed|student_t|buffer|borrowed_buffer"
    )
    assert row["failure"]["value"] == pytest.approx(0.008)
    headline = _record("data/study/headline/headline.json")["payload"]
    law = _find(
        data["lawSensitivity"],
        "lev14-cash10|severe|rate_stressed|student_t|waterfall|gaussian|waterfall",
    )
    assert (law["base"]["events"], law["other"]["value"]) == (861, 0.252)
    entry = headline["tail_law"][4]
    assert law["failure"]["value"] == entry["failure"]["difference"]


def test_scenarios_and_replays(built: dict[str, Any]) -> None:
    data = built["stress-scenarios"]
    assert len(data["scenarios"]) == 42
    assert len(data["replays"]) == 3
    claims = _record("data/study/claim_register/scenario_outcome.json")["payload"]["claims"]
    for replay in data["replays"]:
        for policy in replay["policies"]:
            series = policy["headroom"]
            assert series["source"]["field"].endswith(" replay")
            index = _claim_index(series["source"]["field"])
            published = claims[index]["value"]["outcome"]
            assert (
                min(v for v in series["values"][1:] if v is not None) == published["min_headroom"]
            )
            assert policy["outcome"]["failed"] == published["failed"]
            assert len(series["values"]) == 31
        assert len(replay["market"]["equityChange"]["values"]) == 31
    first = data["replays"][0]["policies"]
    assert [p["outcome"]["failed"] for p in first] == [True, False, False, False, False]
    counts = _find(data["failingCounts"], "lev14-cash10|severe|5")["byPolicy"]
    assert [c["value"] for c in counts] == [42, 0, 0, 0, 0]
    assert all(c["trials"] == 42 for c in counts)
    catalogue = built["stress-catalogue"]["rows"]
    assert len(catalogue) == 4 * 42
    assert all(len(row["outcomes"]) == 5 for row in catalogue)


def test_counterparty_figures_equal_the_records(built: dict[str, Any]) -> None:
    data = built["counterparty"]
    assert [d["independentAmount"]["required"]["value"] for d in data["dealers"]] == [
        pytest.approx(3.6),
        pytest.approx(2.1),
    ]
    presets = data["defaultModel"]["presets"]
    assert [p["key"] for p in presets] == ["low", "medium", "high"]
    assert presets[1]["horizonDefaultProbability"]["value"] == pytest.approx(0.002408, rel=1e-3)
    effects = data["defaultEffects"]
    assert len(effects) == 16
    effect = _find(effects, "full|normal|waterfall|0")
    assert effect["headroomChange"]["value"] == pytest.approx(0.24804884880029654)
    assert effect["cashPayable"]["notDefined"]["value"] == 488
    dependence = data["dependence"]["rows"]
    assert len(dependence) == 2 * 7 * 3 * 2
    neutral = _find(dependence, "reference|0|aggregate|collateralised")
    assert all(f["value"] == pytest.approx(1.0) for f in neutral["byCloseOut"])
    record = _record("data/study/dependence/dependence-eef8544a0bf7623f.json")
    for item in _find(dependence, "right_way_control|2|dealer_a|uncollateralised")["byCloseOut"]:
        found = item["source"]["field"]
        node: Any = record
        for step in re.findall(r"([^.\[\]]+)|\[(\d+)\]", found):
            node = node[step[0]] if step[0] else node[int(step[1])]
        assert node == item["value"]
    losses = data["creditLosses"]
    assert len(losses) == 3 * 7
    exposure = built["counterparty-exposure"]["profiles"]
    assert len(exposure) == 42
    current = _find(exposure, "dealer_a|current|-")
    assert current["expectedPositive"]["value"] == pytest.approx(0.10101154865222463)
    assert len(current["pfe"]["q99"]["values"]) == 31


def test_the_build_is_deterministic(built: dict[str, Any]) -> None:
    context = SiteContext(ROOT)
    for name, build in DATASETS.items():
        assert _text(build(context)) == _text(built[name]), name
