"""Command-line interface for market data retrieval, validation and normalisation."""

from pathlib import Path
from typing import Annotated

import typer

from marginbound.data.manifest import (
    Manifest,
    ManifestError,
    read_manifest,
    read_manifest_or_empty,
    write_manifest,
)
from marginbound.data.pipeline import (
    BuildResult,
    PipelineHaltedError,
    compare_manifest,
    compare_outputs,
    run_build,
    write_outputs,
)
from marginbound.data.quality import GateResult, GateStatus
from marginbound.data.retrieve import (
    DEFAULT_TIMEOUT_S,
    RetrievalError,
    StoreOutcome,
    fetch_source,
    source_record,
)
from marginbound.data.sample import dropped_counts, max_gap
from marginbound.data.sources import SOURCES, get_source

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Retrieve, validate and normalise market data.",
)

DataDir = Annotated[
    Path, typer.Option("--data-dir", help="Data directory holding raw/, processed/ and local/.")
]
MANIFEST_NAME = "manifest.json"


def _echo_gate(result: GateResult) -> None:
    typer.echo(f"{result.status.value.upper():4}  {result.name}  {result.detail}")


def _echo_summary(result: BuildResult) -> None:
    for sid, data in result.sources.items():
        frame = data.normalized
        typer.echo(
            f"source {sid}: raw rows {data.raw_rows} ({data.raw_first}..{data.raw_last}), "
            f"window rows {frame.height}, sha256 {data.record.sha256[:12]}"
        )
    sample = result.sample
    typer.echo(
        f"model calendar: {sample.calendar.height} dates, {sample.changes.height} changes, "
        f"max gap {max_gap(sample.changes).days} days, "
        f"{sample.changes.filter(sample.changes['equity_days'] > 1).height} changes carry "
        "more than one equity observation"
    )
    for reason, count in dropped_counts(sample.dropped).items():
        typer.echo(f"dropped {count:4d}  {reason}")
    if sample.absences is not None:
        for name, series in sample.absences.series.items():
            typer.echo(
                f"absent {name} [{series.calendar}]: {len(series.closures)} closures, "
                f"{len(series.missing)} missing"
            )
        for pattern, count in sample.absences.patterns().items():
            typer.echo(f"absent weekdays {count:4d}  {pattern}")


@app.command()
def fetch(
    data_dir: DataDir = Path("data"),
    source: Annotated[
        list[str] | None, typer.Option("--source", help="Source id; repeat for several.")
    ] = None,
    timeout_s: Annotated[float, typer.Option("--timeout", help="Timeout in seconds.")] = (
        DEFAULT_TIMEOUT_S
    ),
) -> None:
    """Download raw source files and record their checksums in the manifest."""
    try:
        selected = [get_source(s) for s in source] if source else list(SOURCES)
    except KeyError as exc:
        raise typer.BadParameter(f"unknown source {exc.args[0]!r}") from exc
    manifest_path = data_dir / MANIFEST_NAME
    manifest = _load_manifest(manifest_path, allow_missing=True)
    failures = 0
    for item in selected:
        try:
            stored = fetch_source(item, data_dir, timeout_s=timeout_s)
        except RetrievalError as exc:
            failures += 1
            typer.echo(f"FAIL  fetch:{item.id}  {exc}", err=True)
            continue
        manifest = manifest.with_source(source_record(item, stored, data_dir))
        line = f"{stored.outcome.value}  {item.id}  {stored.bytes} bytes sha256 {stored.sha256}"
        if stored.outcome is StoreOutcome.CHECKSUM_MISMATCH:
            line += f" (previous {stored.previous_sha256} kept as {stored.previous_path})"
        typer.echo(line)
    write_manifest(manifest_path, manifest)
    if failures:
        raise typer.Exit(code=1)


def _load_manifest(path: Path, *, allow_missing: bool = False) -> Manifest:
    try:
        return read_manifest_or_empty(path) if allow_missing else read_manifest(path)
    except ManifestError as exc:
        typer.echo(f"FAIL  manifest  {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _run(data_dir: Path) -> BuildResult:
    manifest = _load_manifest(data_dir / MANIFEST_NAME)
    try:
        result = run_build(data_dir, manifest)
    except PipelineHaltedError as exc:
        for gate in exc.results:
            _echo_gate(gate)
        typer.echo("pipeline stopped at a failed gate; no output written", err=True)
        raise typer.Exit(code=1) from exc
    for gate in result.gates:
        _echo_gate(gate)
    return result


@app.command()
def build(data_dir: DataDir = Path("data")) -> None:
    """Validate raw files, write processed outputs and update the manifest."""
    manifest_path = data_dir / MANIFEST_NAME
    result = _run(data_dir)
    manifest = write_outputs(result, data_dir, _load_manifest(manifest_path))
    write_manifest(manifest_path, manifest)
    _echo_summary(result)


@app.command()
def check(data_dir: DataDir = Path("data")) -> None:
    """Re-run every gate and compare recomputed outputs with the files on disk."""
    result = _run(data_dir)
    manifest = _load_manifest(data_dir / MANIFEST_NAME)
    comparisons = compare_outputs(result, data_dir, manifest) + compare_manifest(result, manifest)
    for gate in comparisons:
        _echo_gate(gate)
    _echo_summary(result)
    if any(g.status is GateStatus.FAIL for g in comparisons):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
