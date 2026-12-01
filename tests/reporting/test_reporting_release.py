"""Release manifest: the checksum of every tracked file, written and checked."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from marginbound.cli import app
from marginbound.reporting.release import (
    DEFAULT_MANIFEST,
    ReleaseError,
    build_release_manifest,
    compare_release_manifest,
    release_manifest_text,
    write_release_manifest,
)

GIT = shutil.which("git")
SHASUM = shutil.which("shasum")
pytestmark = pytest.mark.skipif(GIT is None, reason="the git executable is not installed")

runner = CliRunner()

PYPROJECT = '[project]\nname = "marginbound"\nversion = "9.8.7"\nrequires-python = ">=3.12"\n'


def _build(root: Path) -> dict[str, Any]:
    return build_release_manifest(root)


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    files = {
        "pyproject.toml": PYPROJECT,
        ".python-version": "3.12\n",
        "uv.lock": "lock\n",
        "src/marginbound/__init__.py": "VALUE = 1\n",
        "data/study/publication/manifest.json": "{}\n",
        "docs/a note.md": "text with a space in the path\n",
        "b.txt": "b\n",
        "A.txt": "upper\n",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    _git(root, "init", "-q")
    _git(root, "add", "--", *files)
    (root / "untracked.txt").write_text("not tracked\n")
    return root


def test_manifest_lists_exactly_the_tracked_files(repo: Path) -> None:
    record = _build(repo)
    paths = [entry["path"] for entry in record["files"]]
    assert paths == sorted(
        [
            ".python-version",
            "A.txt",
            "b.txt",
            "data/study/publication/manifest.json",
            "docs/a note.md",
            "pyproject.toml",
            "src/marginbound/__init__.py",
            "uv.lock",
        ],
        key=lambda p: p.encode("utf-8"),
    )
    assert "untracked.txt" not in paths
    assert record["file_count"] == len(paths)
    assert record["total_bytes"] == sum((repo / p).stat().st_size for p in paths)
    assert record["release"] == {"name": "computational release candidate", "version": "9.8.7"}
    assert record["python"] == "3.12"
    assert record["requires_python"] == ">=3.12"
    assert record["lock"]["path"] == "uv.lock"
    assert record["published_set"]["manifest"] == "data/study/publication/manifest.json"


def test_manifest_leaves_itself_out(repo: Path) -> None:
    write_release_manifest(repo)
    _git(repo, "add", "--", DEFAULT_MANIFEST)
    record = _build(repo)
    paths = [entry["path"] for entry in record["files"]]
    assert DEFAULT_MANIFEST not in paths
    assert record["excluded"] == [DEFAULT_MANIFEST]
    assert compare_release_manifest(repo).passed


def test_writing_twice_gives_identical_bytes(repo: Path) -> None:
    first = write_release_manifest(repo).read_bytes()
    second = write_release_manifest(repo).read_bytes()
    assert first == second
    assert first == release_manifest_text(build_release_manifest(repo)).encode("utf-8")
    assert first.endswith(b"}\n")
    text = first.decode("utf-8")
    assert str(repo) not in text
    assert json.loads(text)["kind"] == "release_manifest"


def test_check_passes_on_an_unchanged_tree(repo: Path) -> None:
    write_release_manifest(repo)
    result = compare_release_manifest(repo)
    assert result.passed
    assert result.missing_from_tree == result.not_in_manifest == result.changed == ()
    assert all(result.fields.values())


def test_changing_a_tracked_file_fails_the_check(repo: Path) -> None:
    write_release_manifest(repo)
    (repo / "b.txt").write_text("changed\n")
    result = compare_release_manifest(repo)
    assert not result.passed
    assert result.changed == ("b.txt",)
    assert not result.fields["tree_sha256"]


def test_a_tracked_file_missing_from_the_tree_is_an_error(repo: Path) -> None:
    write_release_manifest(repo)
    (repo / "b.txt").unlink()
    with pytest.raises(ReleaseError, match=r"b\.txt"):
        compare_release_manifest(repo)


def test_a_file_removed_from_the_index_is_missing_from_the_tree(repo: Path) -> None:
    write_release_manifest(repo)
    _git(repo, "rm", "-q", "-f", "--", "b.txt")
    result = compare_release_manifest(repo)
    assert not result.passed
    assert result.missing_from_tree == ("b.txt",)


def test_a_newly_tracked_file_fails_the_check(repo: Path) -> None:
    write_release_manifest(repo)
    _git(repo, "add", "--", "untracked.txt")
    result = compare_release_manifest(repo)
    assert not result.passed
    assert result.not_in_manifest == ("untracked.txt",)


def test_changed_lock_and_code_fields_are_reported(repo: Path) -> None:
    write_release_manifest(repo)
    (repo / "uv.lock").write_text("other\n")
    (repo / "src/marginbound/__init__.py").write_text("VALUE = 2\n")
    result = compare_release_manifest(repo)
    assert not result.fields["lock_sha256"]
    assert not result.fields["code_digest"]
    assert result.fields["version"]


def test_tree_digest_matches_an_independent_computation(repo: Path) -> None:
    record = _build(repo)
    lines = []
    for path in sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*") if p.is_file()):
        if path.startswith(".git/") or path == "untracked.txt":
            continue
        digest = hashlib.sha256((repo / path).read_bytes()).hexdigest()
        lines.append(f"{digest}  {path}\n")
    lines.sort(key=lambda line: line.split("  ", 1)[1].encode("utf-8"))
    assert record["tree_sha256"] == hashlib.sha256("".join(lines).encode()).hexdigest()


@pytest.mark.skipif(SHASUM is None, reason="the shasum executable is not installed")
def test_tree_digest_matches_the_shell_pipeline(repo: Path) -> None:
    _git(repo, "rm", "-q", "--cached", "--", "docs/a note.md")
    write_release_manifest(repo)
    _git(repo, "add", "--", DEFAULT_MANIFEST)
    pipeline = (
        "git ls-files | grep -v '^release/manifest.json$' | LC_ALL=C sort"
        " | xargs shasum -a 256 | shasum -a 256"
    )
    out = subprocess.run(
        ["sh", "-c", pipeline], cwd=repo, check=True, capture_output=True, text=True
    )
    assert out.stdout.split()[0] == _build(repo)["tree_sha256"]


def test_a_directory_outside_a_repository_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ReleaseError, match="repository"):
        build_release_manifest(tmp_path)


def test_cli_writes_then_checks(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(repo)
    written = runner.invoke(app, ["verify", "release", "--write"])
    assert written.exit_code == 0, written.output
    assert (repo / DEFAULT_MANIFEST).is_file()
    checked = runner.invoke(app, ["verify", "release"])
    assert checked.exit_code == 0, checked.output
    record = json.loads(checked.output)
    assert record["passed"] is True
    assert record["files"] == 8
    (repo / "A.txt").write_text("changed\n")
    failed = runner.invoke(app, ["verify", "release"])
    assert failed.exit_code == 1
    assert json.loads(failed.output)["changed"] == ["A.txt"]


def test_cli_reports_a_missing_manifest(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(repo)
    result = runner.invoke(app, ["verify", "release", "--manifest", "release/other.json"])
    assert result.exit_code == 1
    assert "release/other.json" in result.output
