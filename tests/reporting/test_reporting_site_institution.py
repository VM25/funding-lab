"""Website datasets of the institution, its funding and its collateral, on the repository's
published records."""

from __future__ import annotations

import json
import platform
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from marginbound.reporting.site import STATUSES, UNITS, SiteContext
from marginbound.reporting.site.institution import DATASETS

ROOT = Path(__file__).resolve().parents[2]
HEADLINE = ROOT / "data" / "study" / "headline" / "headline.json"
pytestmark = [
    pytest.mark.skipif(not HEADLINE.is_file(), reason="no published records"),
    pytest.mark.skipif(
        (platform.system(), platform.machine()) != ("Darwin", "arm64"),
        reason="replays of published cases match bit for bit on the reference platform only",
    ),
]

DASHES = ("\u2013", "\u2014")
FAILURE_INCIDENCE = re.compile(
    r"(?:^|\.)(?:failure|economic_failure|numerical_failure)\.(?:base|other)_rate$"
    r"|failure_incidence|weighted_incidence|\.value\.(?:contractual|economic)$"
)
"""Cited fields of a share of failing trials (not a difference, a p-value or another share)."""


@pytest.fixture(scope="module")
def built() -> dict[str, Any]:
    context = SiteContext(ROOT)
    return {name: build(context) for name, build in DATASETS.items()}


def _walk(value: Any) -> Iterator[Any]:
    yield value
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)


def _figures(value: Any) -> list[dict[str, Any]]:
    return [item for item in _walk(value) if isinstance(item, dict) and "source" in item]


def _resolve(record: Any, path: str) -> Any:
    found = record
    for step in path.replace("]", "").replace("[", ".").split("."):
        found = found[int(step)] if isinstance(found, list) else found[step]
    return found


def _text(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for name, item in value.items():
            if name in ("key", "source", "record", "unit") or (
                name == "status" and isinstance(item, str)
            ):
                continue
            found.extend(_text(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_text(item))
    elif isinstance(value, str):
        found.append(value)
    return found


def test_every_figure_cites_an_existing_record_with_a_declared_unit(
    built: dict[str, Any],
) -> None:
    figures = _figures(built)
    assert len(figures) > 1000
    for item in figures:
        assert item["unit"] in UNITS
        assert item["status"] in STATUSES
        assert (ROOT / item["source"]["file"]).is_file(), item["source"]
        assert item["source"]["field"]


def test_every_published_field_cited_holds_the_value(built: dict[str, Any]) -> None:
    files: dict[str, Any] = {}
    checked = 0
    for item in _figures(built):
        source = item["source"]
        field = source["field"]
        if field == "replay" or field.startswith("opening:") or "*" in field or " " in field:
            continue
        if item["value"] is None:
            continue
        if source["file"] not in files:
            files[source["file"]] = json.loads((ROOT / source["file"]).read_text())
        assert _resolve(files[source["file"]], field) == item["value"], source
        checked += 1
    assert checked > 1000


def test_every_key_has_a_label_and_copy_has_no_dash(built: dict[str, Any]) -> None:
    for item in _walk(built):
        if isinstance(item, dict) and "key" in item:
            assert isinstance(item.get("label"), str) and item["label"], item
    for text in _text(built):
        assert not any(dash in text for dash in DASHES), text
        assert "_" not in text, text


def test_opening_profile_of_the_reference_fund(built: dict[str, Any]) -> None:
    reference = built["institution"]["configurations"][0]
    assert reference["key"] == "lev14-cash10"
    rows = {row["key"]: row["value"]["value"] for row in reference["balance_sheet"]["rows"]}
    assert rows["nav"] == 100.0
    assert rows["total_assets"] == 140.0
    assert reference["balance_sheet"]["leverage"]["value"] == 1.4
    assert reference["encumbrance"]["repo_pool"]["value"] == 45.0
    assert reference["encumbrance"]["unencumbered_treasuries"]["value"] == 39.0


def test_resilience_matches_the_published_counts(built: dict[str, Any]) -> None:
    reference = built["institution"]["configurations"][0]
    row = next(
        item
        for item in reference["resilience"]
        if item["funding"]["key"] == "tightened" and item["market"]["key"] == "rate_stressed"
    )
    policies = {item["policy"]["key"]: item["incidence"] for item in row["policies"]}
    assert (policies["waterfall"]["events"], policies["waterfall"]["trials"]) == (23, 8000)
    assert (policies["no_sales"]["events"], policies["no_sales"]["trials"]) == (110, 8000)
    assert policies["rolling_horizon"]["value"] == pytest.approx(0.0038125)
    normal = next(
        item
        for item in reference["resilience"]
        if item["funding"]["key"] == "normal" and item["market"]["key"] == "rate_stressed"
    )
    assert all(
        item["incidence"]["status"] == "no_failure_observed"
        for item in normal["policies"]
        if item["policy"]["key"] != "rolling_horizon"
    )
    unstressed = next(
        item
        for item in reference["resilience"]
        if item["funding"]["key"] == "normal" and item["market"]["key"] == "full"
    )
    optimising = next(
        item["incidence"]
        for item in unstressed["policies"]
        if item["policy"]["key"] == "rolling_horizon"
    )
    assert optimising["status"] == "no_failure_observed"
    assert (optimising["events"], optimising["trials"]) == (0, 300)
    assert optimising["upper"] == pytest.approx(1 - 0.05 ** (1 / 300))
    for item in _figures(built):
        if item["status"] == "no_failure_observed":
            assert item.get("events") == 0 and item.get("trials"), item["source"]
    computed = sum(
        row["computed"]
        for configuration in built["institution"]["configurations"]
        for row in configuration["resilience"]
    )
    missing = [
        row
        for configuration in built["institution"]["configurations"]
        for row in configuration["resilience"]
        if not row["computed"]
    ]
    assert (computed, len(missing)) == (22, 32)
    assert all(row["reason"]["status"] == "not_computed" for row in missing)
    solvency = built["institution"]["solvency"]
    assert solvency["cells_with_failures"]["value"] == 96
    assert solvency["cells_all_failures_solvent"]["value"] == 96


def test_flat_market_ledgers_are_replayed_and_match(built: dict[str, Any]) -> None:
    funding = built["funding"]
    assert funding["replay_mismatches"] == []
    assert len(funding["timelines"]) == 15
    assert all(item["replayed"] for item in funding["timelines"])
    severe = next(
        item
        for item in funding["timelines"]
        if item["funding"]["key"] == "severe" and item["policy"]["key"] == "no_sales"
    )
    outcome = severe["outcome"]
    assert outcome["failure_day"]["value"] == 10
    assert outcome["obligation"]["key"] == "term_repo"
    days = severe["ledger"]["days"]
    assert days[-1]["day"] == 10
    assert days[-1]["headroom"]["value"] == -outcome["unmet_amount"]["value"]
    assert days[-1]["headroom"]["value"] == outcome["min_headroom"]["value"]


def test_drivers_and_policy_comparison(built: dict[str, Any]) -> None:
    terms = built["funding"]["contract_terms"]
    standby = next(
        item
        for item in terms
        if item["key"] == "standby_limit:0.0"
        and item["funding"]["key"] == "severe"
        and item["policy"]["key"] == "waterfall"
    )
    assert standby["variant_incidence"]["value"] == 0.998875
    assert standby["reference_incidence"]["value"] == 0.213125
    flat = {
        (row["configuration"]["key"], row["policy"]["key"]): row["failing"]["value"]
        for row in built["collateral"]["flat_outcomes"]
    }
    assert flat[("lev14-cash10", "no_sales")] == 66
    assert flat[("lev64-cash10", "waterfall")] == 108
    assert len(built["collateral"]["differences"]) == 132
    assert len(built["collateral"]["optimising"]) == 12


def test_zero_failure_incidence_reads_no_failure_observed(built: dict[str, Any]) -> None:
    zero = [
        item
        for item in _figures(built)
        if item["unit"] == "share"
        and item["value"] == 0
        and FAILURE_INCIDENCE.search(item["source"]["field"])
    ]
    assert len(zero) >= 36
    for item in zero:
        assert item["status"] == "no_failure_observed", item["source"]
        assert item["events"] == 0 and item["trials"] > 0, item["source"]
    terms = built["funding"]["contract_terms"]
    for index, field, trials, upper in (
        (11, "variant_incidence", 1500, 0.002652846942858611),
        (17, "variant_incidence", 1500, 0.002652846942858611),
        (23, "variant_incidence", 1500, 0.002652846942858611),
        (35, "variant_incidence", 8000, 0.00037439643035241943),
        (41, "variant_incidence", 8000, 0.00037439643035241943),
        (47, "variant_incidence", 8000, 0.00037439643035241943),
        (51, "reference_incidence", 8000, 0.00037439643035241943),
    ):
        item = terms[index][field]
        assert item["source"]["field"].startswith(f"payload.contract_terms.contrasts[{index}]")
        assert item["status"] == "no_failure_observed"
        assert (item["value"], item["events"], item["trials"]) == (0.0, 0, trials)
        assert item["upper"] == pytest.approx(upper)
        assert terms[index]["every_trial"] is (trials == 8000)
    for index in (9, 10, 11):
        other = built["collateral"]["optimising"][index]["failure"]["other"]
        assert other["source"]["field"] == f"payload.optimised_policy[{index}].failure.other_rate"
        assert other["status"] == "no_failure_observed"
        assert (other["value"], other["events"], other["trials"]) == (0.0, 0, 300)
        assert other["upper"] == pytest.approx(1 - 0.05 ** (1 / 300))
        assert other["note"].startswith("Observed on a sample of the trials of this case")


def test_build_is_deterministic(built: dict[str, Any]) -> None:
    context = SiteContext(ROOT)
    again = {name: build(context) for name, build in DATASETS.items()}
    for name, value in built.items():
        first = json.dumps(value, sort_keys=True, separators=(",", ":"))
        assert first == json.dumps(again[name], sort_keys=True, separators=(",", ":"))
        assert len(first) < 440_000, name
