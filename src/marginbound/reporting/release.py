"""Release manifest: the size and SHA-256 checksum of every file the repository tracks.

**Listing.** The files are exactly those ``git ls-files -z`` lists in the repository root,
less the manifest itself, which is named under ``excluded``. A listed file missing from
the working tree is an error.

**Content.** The manifest records the package version and the Python requirement read
from ``pyproject.toml``, the Python version pinned in ``.python-version``, the checksum of
``uv.lock``, the digest of the package source (``code_digest``), the checksum of the
published-set manifest, and one entry per file with its path, size and checksum. It holds
no timestamp, host name, absolute path or commit identifier, so the same tree always gives
the same bytes.

**Tree digest.** ``tree_sha256`` is the SHA-256 digest of the text made of one line
``<sha256>  <path>`` per file in byte order of path, each line ended by a newline: the
output format of ``shasum -a 256``.
"""

from __future__ import annotations

import json
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from marginbound.reporting.manifest import (
    JsonValue,
    code_digest,
    file_sha256,
    sha256_text,
    to_json_value,
)

RELEASE_KIND: Final = "release_manifest"
"""Record kind of a release manifest."""
RELEASE_SCHEMA_VERSION: Final = 1
"""Schema version of the release manifest."""
RELEASE_NAME: Final = "computational release candidate"
"""Name of the release."""
DEFAULT_MANIFEST: Final = "release/manifest.json"
"""Path of the release manifest relative to the repository root."""
LOCK_FILE: Final = "uv.lock"
"""Path of the dependency lock file relative to the repository root."""
PUBLISHED_MANIFEST: Final = "data/study/publication/manifest.json"
"""Path of the published-set manifest relative to the repository root."""
PACKAGE_SOURCE: Final = "src/marginbound"
"""Path of the package source relative to the repository root."""
METHOD: Final = (
    "The files are those listed by 'git ls-files -z' in the repository root, less the "
    "manifest itself, sorted by the bytes of their paths. tree_sha256 is the SHA-256 digest "
    "of one line '<sha256>  <path>' per file in that order, each ended by a newline, as "
    "printed by 'shasum -a 256'; for paths without spaces, quotes or non-ASCII characters it "
    "equals the output of: git ls-files | grep -v '^release/manifest.json$' | LC_ALL=C sort "
    "| xargs shasum -a 256 | shasum -a 256"
)
"""How the listing and the tree digest are made."""
COMPARED_FIELDS: Final = (
    "version",
    "lock_sha256",
    "code_digest",
    "published_set_sha256",
    "tree_sha256",
)
"""Top-level fields whose agreement a comparison reports."""


class ReleaseError(ValueError):
    """Raised when a release manifest cannot be built, read or compared."""


def tracked_files(root: Path) -> list[str]:
    """Paths of the files git tracks under ``root``, relative to it, in byte order.

    Raises:
        ReleaseError: If git is not installed or ``root`` is not in a git repository.
    """
    try:
        done = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=False)
    except FileNotFoundError:
        raise ReleaseError("the git executable is not installed") from None
    except NotADirectoryError:
        raise ReleaseError(f"{root} is not a directory") from None
    if done.returncode != 0:
        message = done.stderr.decode("utf-8", "replace").strip()
        raise ReleaseError(f"{root} is not in a git repository: {message}")
    names = [name.decode("utf-8") for name in done.stdout.split(b"\0") if name]
    return sorted(set(names), key=_order)


def build_release_manifest(root: Path, manifest: str = DEFAULT_MANIFEST) -> dict[str, JsonValue]:
    """The release manifest of the tree under ``root``.

    Args:
        root: Repository root.
        manifest: Path of the manifest relative to ``root``; left out of the listing.

    Raises:
        ReleaseError: If git fails, a tracked file is missing from the working tree or
            cannot be read, or ``pyproject.toml`` lacks the package version.
    """
    excluded = _relative(manifest)
    files: list[JsonValue] = []
    lines: list[str] = []
    total = 0
    for path in tracked_files(root):
        if path == excluded:
            continue
        target = root / path
        if not target.is_file():
            raise ReleaseError(f"tracked file {path} is missing from the working tree")
        size = target.stat().st_size
        digest = file_sha256(target)
        files.append({"path": path, "bytes": size, "sha256": digest})
        lines.append(f"{digest}  {path}\n")
        total += size
    project = _project(root)
    version_file = root / ".python-version"
    published = root / PUBLISHED_MANIFEST
    record = to_json_value(
        {
            "kind": RELEASE_KIND,
            "schema_version": RELEASE_SCHEMA_VERSION,
            "release": {"name": RELEASE_NAME, "version": project["version"]},
            "python": version_file.read_text().strip() if version_file.is_file() else None,
            "requires_python": project.get("requires-python"),
            "lock": {"path": LOCK_FILE, "sha256": _optional_sha256(root / LOCK_FILE)},
            "code_digest": code_digest(root / PACKAGE_SOURCE),
            "published_set": {
                "manifest": PUBLISHED_MANIFEST,
                "sha256": file_sha256(published) if published.is_file() else None,
            },
            "files": files,
            "file_count": len(files),
            "total_bytes": total,
            "tree_sha256": sha256_text("".join(lines)),
            "excluded": [excluded],
            "method": METHOD,
        }
    )
    if not isinstance(record, dict):
        raise ReleaseError("a release manifest is a mapping")
    return record


def release_manifest_text(record: dict[str, JsonValue]) -> str:
    """JSON text of a release manifest: sorted keys, two-space indent, final newline."""
    return json.dumps(record, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def write_release_manifest(root: Path, manifest: str = DEFAULT_MANIFEST) -> Path:
    """Write the release manifest of the tree under ``root`` and return its path."""
    record = build_release_manifest(root, manifest)
    path = root / _relative(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(release_manifest_text(record), encoding="utf-8")
    return path


@dataclass(frozen=True, slots=True)
class ReleaseComparison:
    """Comparison of a stored release manifest with the tree.

    Attributes:
        files: Files listed in the tree now.
        missing_from_tree: Paths in the manifest that the tree no longer lists.
        not_in_manifest: Paths the tree lists that the manifest does not.
        changed: Paths in both whose size or checksum differs.
        fields: Agreement of each top-level field in ``COMPARED_FIELDS``.
    """

    files: int
    missing_from_tree: tuple[str, ...]
    not_in_manifest: tuple[str, ...]
    changed: tuple[str, ...]
    fields: dict[str, bool]

    @property
    def passed(self) -> bool:
        """True when no path differs and every compared field agrees."""
        return not (self.missing_from_tree or self.not_in_manifest or self.changed) and all(
            self.fields.values()
        )

    def as_record(self) -> dict[str, JsonValue]:
        """Plain JSON form."""
        return {
            "files": self.files,
            "missing_from_tree": list(self.missing_from_tree),
            "not_in_manifest": list(self.not_in_manifest),
            "changed": list(self.changed),
            "fields_agree": dict(self.fields),
            "passed": self.passed,
        }


def read_release_manifest(root: Path, manifest: str = DEFAULT_MANIFEST) -> dict[str, object]:
    """The stored release manifest.

    Raises:
        ReleaseError: If the file is missing, is not JSON or is not a release manifest.
    """
    path = root / _relative(manifest)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ReleaseError(f"no release manifest at {manifest}") from None
    except ValueError as exc:
        raise ReleaseError(f"{manifest} is not JSON: {exc}") from None
    if not isinstance(raw, dict) or raw.get("kind") != RELEASE_KIND:
        raise ReleaseError(f"{manifest} is not a release manifest")
    if raw.get("schema_version") != RELEASE_SCHEMA_VERSION:
        raise ReleaseError(f"{manifest} has an unknown schema version")
    return raw


def compare_release_manifest(root: Path, manifest: str = DEFAULT_MANIFEST) -> ReleaseComparison:
    """Compare the stored release manifest with the tree under ``root``.

    Raises:
        ReleaseError: If the stored manifest cannot be read or the tree's manifest cannot
            be built (a tracked file missing from the working tree among the causes).
    """
    stored = read_release_manifest(root, manifest)
    current: dict[str, object] = dict(build_release_manifest(root, manifest))
    before = _entries(stored)
    after = _entries(current)
    changed = sorted((p for p in before.keys() & after.keys() if before[p] != after[p]), key=_order)
    fields = {name: _field(stored, name) == _field(current, name) for name in COMPARED_FIELDS}
    return ReleaseComparison(
        files=len(after),
        missing_from_tree=tuple(sorted(before.keys() - after.keys(), key=_order)),
        not_in_manifest=tuple(sorted(after.keys() - before.keys(), key=_order)),
        changed=tuple(changed),
        fields=fields,
    )


def _order(path: str) -> bytes:
    return path.encode("utf-8")


def _relative(manifest: str) -> str:
    path = Path(manifest)
    if path.is_absolute() or ".." in path.parts:
        raise ReleaseError(f"the manifest path {manifest} is relative to the repository root")
    return path.as_posix()


def _optional_sha256(path: Path) -> str | None:
    return file_sha256(path) if path.is_file() else None


def _project(root: Path) -> dict[str, object]:
    try:
        with (root / "pyproject.toml").open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ReleaseError(f"cannot read pyproject.toml: {exc}") from None
    project = data.get("project")
    if not isinstance(project, dict) or not isinstance(project.get("version"), str):
        raise ReleaseError("pyproject.toml names no project version")
    return project


def _entries(record: dict[str, object]) -> dict[str, tuple[object, object]]:
    files = record.get("files")
    if not isinstance(files, list):
        raise ReleaseError("a release manifest lists its files")
    out: dict[str, tuple[object, object]] = {}
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ReleaseError("a release manifest entry names its path")
        out[entry["path"]] = (entry.get("bytes"), entry.get("sha256"))
    return out


def _field(record: dict[str, object], name: str) -> object:
    if name == "version":
        return _nested(record, "release", "version")
    if name == "lock_sha256":
        return _nested(record, "lock", "sha256")
    if name == "published_set_sha256":
        return _nested(record, "published_set", "sha256")
    return record.get(name)


def _nested(record: dict[str, object], outer: str, inner: str) -> object:
    value = record.get(outer)
    return value.get(inner) if isinstance(value, dict) else None


__all__ = [
    "COMPARED_FIELDS",
    "DEFAULT_MANIFEST",
    "LOCK_FILE",
    "METHOD",
    "PACKAGE_SOURCE",
    "PUBLISHED_MANIFEST",
    "RELEASE_KIND",
    "RELEASE_NAME",
    "RELEASE_SCHEMA_VERSION",
    "ReleaseComparison",
    "ReleaseError",
    "build_release_manifest",
    "compare_release_manifest",
    "read_release_manifest",
    "release_manifest_text",
    "tracked_files",
    "write_release_manifest",
]
