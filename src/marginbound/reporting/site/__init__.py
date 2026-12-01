"""Export of the published results for the public website.

Every dataset is built from the published records under ``data/study``, the committed
configurations and the calibration parameters, and from nothing else: no figure is computed
here that the published records do not already hold or imply by arithmetic on the committed
configuration. Each exported figure carries the file and field it comes from, so that every
number shown on the website can be traced to its record.

A dataset is one JSON file. The builders live in the modules named in ``BUILDERS``; each
exposes ``DATASETS``, a mapping from dataset name to a function of the ``SiteContext``.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

BUILDERS: Final = ("institution", "outcomes", "frontier")
"""Modules of this package that build datasets."""
DEFAULT_OUT: Final = "frontend/public/data"
"""Folder the datasets are written to, relative to the repository root."""
STATUSES: Final = (
    "computed",
    "not_computed",
    "no_failure_observed",
    "not_applicable",
    "unconverged",
)
"""Status of an exported figure."""
UNITS: Final = ("usd_m", "share", "count", "days", "ratio", "severity", "rate", "pp")
"""Unit of an exported figure; a share and a rate are fractions, not percentages."""

Dataset = Callable[["SiteContext"], Mapping[str, object]]


class SiteError(ValueError):
    """A dataset cannot be built from the published records."""


@dataclass(slots=True)
class SiteContext:
    """The repository root and its published records, read once.

    Attributes:
        root: Repository root.
    """

    root: Path
    _cache: dict[str, object] = field(default_factory=dict)

    @property
    def study(self) -> Path:
        """Folder of the published study records."""
        return self.root / "data" / "study"

    def load(self, relative: str) -> object:
        """A JSON file under the repository root, parsed once.

        Raises:
            SiteError: If the file is missing.
        """
        if relative not in self._cache:
            path = self.root / relative
            if not path.is_file():
                raise SiteError(f"no published record at {relative}")
            self._cache[relative] = json.loads(path.read_text())
        return self._cache[relative]

    def headline(self) -> Mapping[str, object]:
        """Payload of the headline record."""
        record = self.load("data/study/headline/headline.json")
        if not isinstance(record, dict) or not isinstance(record.get("payload"), dict):
            raise SiteError("the headline record has no payload")
        payload: Mapping[str, object] = record["payload"]
        return payload


def figure(
    value: float | int | None,
    unit: str,
    file: str,
    field_path: str,
    *,
    status: str = "computed",
    lower: float | None = None,
    upper: float | None = None,
    events: int | None = None,
    trials: int | None = None,
    note: str | None = None,
) -> dict[str, object]:
    """One exported figure with its unit, status and the record it comes from.

    Raises:
        SiteError: If the unit or status is not a declared one.
    """
    if unit not in UNITS:
        raise SiteError(f"unknown unit {unit!r}")
    if status not in STATUSES:
        raise SiteError(f"unknown status {status!r}")
    item: dict[str, object] = {
        "value": value,
        "unit": unit,
        "status": status,
        "source": {"file": file, "field": field_path},
    }
    optional: dict[str, object | None] = {
        "lower": lower,
        "upper": upper,
        "events": events,
        "trials": trials,
        "note": note,
    }
    item.update({name: found for name, found in optional.items() if found is not None})
    return item


def datasets() -> dict[str, Dataset]:
    """Every dataset builder, by dataset name.

    Raises:
        SiteError: If two modules build a dataset of the same name.
    """
    found: dict[str, Dataset] = {}
    for name in BUILDERS:
        try:
            module = importlib.import_module(f"{__name__}.{name}")
        except ModuleNotFoundError as exc:
            if exc.name != f"{__name__}.{name}":
                raise
            continue
        builders: Mapping[str, Dataset] = module.DATASETS
        for dataset, build in builders.items():
            if dataset in found:
                raise SiteError(f"dataset {dataset!r} is built twice")
            found[dataset] = build
    return found


def build_site(root: Path, out: Path | None = None) -> dict[str, int]:
    """Write every dataset as compact JSON with sorted keys; returns each file's size in
    bytes by dataset name.

    Raises:
        SiteError: If a dataset cannot be built or holds a non-finite number.
    """
    target = root / DEFAULT_OUT if out is None else out
    target.mkdir(parents=True, exist_ok=True)
    context = SiteContext(root)
    sizes: dict[str, int] = {}
    for name, build in sorted(datasets().items()):
        try:
            text = json.dumps(
                build(context), sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        except ValueError as exc:
            raise SiteError(f"dataset {name!r}: {exc}") from None
        path = target / f"{name}.json"
        path.write_text(text + "\n")
        sizes[name] = path.stat().st_size
    return sizes


__all__ = [
    "BUILDERS",
    "DEFAULT_OUT",
    "STATUSES",
    "UNITS",
    "Dataset",
    "SiteContext",
    "SiteError",
    "build_site",
    "datasets",
    "figure",
]
