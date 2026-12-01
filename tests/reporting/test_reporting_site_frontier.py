"""The reverse-stress, methodology and label datasets of the website, built from the
published records of the repository."""

from __future__ import annotations

import json
import platform
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from marginbound.reporting.site import SiteContext, SiteError
from marginbound.reporting.site.frontier import DATASETS, para

pytestmark = pytest.mark.skipif(
    (platform.system(), platform.machine()) != ("Darwin", "arm64"),
    reason="replays of published cases match bit for bit on the reference platform only",
)

ROOT = Path(__file__).resolve().parents[2]
NOT_SHOWN = {"key", "file", "field", "notice", "citation", "url", "repository", "provider"}
"""Fields that are never visible copy, or are third-party text reproduced verbatim."""
FORBIDDEN = re.compile(
    r"\b(we|our|you|your|they|them|it|simulation run|paths?|dataset|artefact|payload|cells?"
    r"|pipeline|algorithm|parameters?|hypothes[ie]s|experiments?|protocol|validation|tests?"
    r"|bug|todo|implementation|code|api|json|novel|robust|comprehensive|seamless|powerful"
    r"|cutting-edge|state-of-the-art|institutional-grade|engine|software|H[1-4])\b"
    "|[\u2013\u2014]"
    r"|lev\d\d-cash|rolling_horizon|rate_stressed|no_sales"
)
"""Pronouns, engineering and research language, dashes and internal identifiers."""

Data = dict[str, Any]


@pytest.fixture(scope="module")
def built() -> dict[str, Data]:
    context = SiteContext(ROOT)
    return {name: cast(Data, build(context)) for name, build in DATASETS.items()}


def _figures(node: object) -> Iterator[Mapping[str, Any]]:
    if isinstance(node, Mapping):
        if "unit" in node and "source" in node and "status" in node:
            yield node
            return
        for value in node.values():
            yield from _figures(value)
    elif isinstance(node, list):
        for value in node:
            yield from _figures(value)


def _copy(node: object, name: str = "") -> Iterator[str]:
    if isinstance(node, Mapping):
        if "unit" in node and "source" in node:
            note = node.get("note")
            if isinstance(note, str):
                yield note
            return
        for key, value in node.items():
            if key not in NOT_SHOWN:
                yield from _copy(value, key)
    elif isinstance(node, list):
        for value in node:
            yield from _copy(value, name)
    elif isinstance(node, str):
        yield node


def _keyed(node: object) -> Iterator[Mapping[str, Any]]:
    if isinstance(node, Mapping):
        if "key" in node:
            yield node
        for value in node.values():
            yield from _keyed(value)
    elif isinstance(node, list):
        for value in node:
            yield from _keyed(value)


def test_every_figure_names_an_existing_record(built: dict[str, Data]) -> None:
    for data in built.values():
        for found in _figures(data):
            file = found["source"]["file"]
            assert (ROOT / file).exists(), file
            assert found["source"]["field"]
            if found["status"] == "computed":
                assert isinstance(found["value"], int | float)


def test_every_key_has_a_label(built: dict[str, Data]) -> None:
    for data in built.values():
        for node in _keyed(data):
            assert any(name in node for name in ("label", "short", "heading")), node["key"]


def test_visible_copy_follows_the_public_rules(built: dict[str, Data]) -> None:
    for data in built.values():
        for text in _copy(data):
            assert not FORBIDDEN.search(text), text


def test_paragraph_placeholders_match_their_figures() -> None:
    with pytest.raises(SiteError):
        para("A fund of {nav}.")


def test_frontier_matches_the_headline_record(built: dict[str, Data]) -> None:
    head = json.loads((ROOT / "data/study/headline/headline.json").read_text())
    frontiers = head["payload"]["least_severe_shock"]["frontiers"]
    reverse = built["reverse"]
    points = reverse["frontier"]["points"]
    assert len(points) == 192
    waterfall = [p["results"]["waterfall"]["outcome"]["key"] for p in points]
    assert waterfall.count("flat_path_failure") == 36
    assert waterfall.count("no_failure_found") == 78
    assert waterfall.count("numerical_only") == 24
    assert waterfall.count("unconverged") == 1
    assert waterfall.count("failure_found") == 53
    buffer = [p["results"]["buffer"]["outcome"]["key"] for p in points]
    assert buffer.count("no_failure_found") == frontiers["buffer"]["by_outcome"]["no_failure_found"]
    summary = reverse["frontier"]["summary"]["waterfall"]
    stats = frontiers["waterfall"]["least_severe_found"]["least_severe_economic"]
    assert summary["median"]["value"] == stats["median_across_points"]
    assert summary["smallest"]["value"] == stats["smallest_across_points"]
    severities = [
        p["results"]["waterfall"]["severity"]["value"]
        for p in points
        if p["results"]["waterfall"]["outcome"]["key"] == "failure_found"
    ]
    assert min(severities) == stats["smallest_across_points"]
    assert max(severities) == stats["largest_across_points"]
    levels = {c["key"]: {lv["key"] for lv in c["levels"]} for c in reverse["fundingCoordinates"]}
    for point in points:
        for name, level in zip(levels, point["levels"], strict=True):
            assert level in levels[name]


def test_spot_values_equal_the_published_records(built: dict[str, Data]) -> None:
    reverse = built["reverse"]
    audit = reverse["audit"]
    assert audit["pooled"]["searches"]["value"] == 475
    assert audit["pooled"]["violations"]["value"] == 22
    assert audit["family"]["upperBound"]["value"] == pytest.approx(0.0259, abs=1e-4)
    assert audit["noFailureOnAssumption"]["value"] == 348
    assert audit["limit24"]["count"]["value"] == 24
    any_failure = {c["key"]: c["count"]["value"] for c in audit["repeated"]["anyFailure"]}
    assert any_failure == {
        "smaller": 16,
        "found only by the full scan": 10,
        "equal": 8,
        "no failure found by either": 6,
    }
    outcomes = reverse["outcomes"]
    assert (outcomes["failureFound"]["value"], outcomes["flatPathFailure"]["value"]) == (121, 163)
    meta = built["meta"]["scale"]
    assert meta["trials"]["value"] == 631462
    assert meta["registerEntries"]["value"] == 29105
    assert meta["notComputedByDesign"]["value"] == 371
    for point in reverse["frontier"]["points"]:
        result = point["results"]["waterfall"]
        if "binding" not in result or "unmet" not in result["binding"]:
            continue
        figure = result["binding"]["unmet"]
        record = json.loads((ROOT / figure["source"]["file"]).read_text())
        field = figure["source"]["field"].removeprefix("payload.").split(".")
        value: Any = record["payload"]
        for part in field:
            value = value[part]
        assert figure["value"] == value


def test_replays_reproduce_their_published_failures(built: dict[str, Data]) -> None:
    replays = built["reverse"]["replays"]
    assert len(replays) >= 3
    for case in replays:
        record = json.loads((ROOT / case["severity"]["source"]["file"]).read_text())
        block = case["severity"]["source"]["field"].split(".")[1]
        binding = record["payload"][block]["binding"]
        assert case["failure"]["day"]["value"] == binding["day"]
        assert case["failure"]["unmet"]["value"] == binding["unmet_amount"]
        assert case["failure"]["obligation"]["key"] == binding["obligation"]
        assert case["days"][-1]["failureDay"] is True
        assert case["days"][-1]["day"]["value"] == binding["day"]
        assert all(d["day"]["source"]["field"] == "replay" for d in case["days"])


def test_notices_are_copied_verbatim(built: dict[str, Data]) -> None:
    manifest = json.loads((ROOT / "data/manifest.json").read_text())["sources"]
    blocks = {b["key"]: b for b in built["methodology"]["blocks"]}
    for source in blocks["data_sources"]["sources"]:
        assert source["notice"] == manifest[source["key"]]["notice"]
        assert source["citation"] == manifest[source["key"]]["citation"]


def test_headings_and_paragraphs_are_short(built: dict[str, Data]) -> None:
    for block in built["methodology"]["blocks"]:
        assert len(block["heading"].split()) <= 8
        for paragraph in block["paragraphs"]:
            assert len(paragraph["text"].split()) <= 45


def test_build_is_deterministic(built: dict[str, Data]) -> None:
    context = SiteContext(ROOT)
    for name, build in DATASETS.items():
        again = json.dumps(build(context), sort_keys=True, separators=(",", ":"))
        first = json.dumps(built[name], sort_keys=True, separators=(",", ":"))
        assert again == first
        assert len(first) < 480_000
