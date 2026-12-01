"""Command that exports the published results for the website."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from marginbound.reporting.site import DEFAULT_OUT, SiteError, build_site

ROOT = Path(__file__).resolve().parents[4]

export_app = typer.Typer(
    help="Export published results.",
    no_args_is_help=True,
)


@export_app.callback()
def _group() -> None:
    """Export published results."""


@export_app.command("site")
def export_site(
    out: Annotated[
        str,
        typer.Option(help="Folder for the datasets, relative to the repository root."),
    ] = DEFAULT_OUT,
) -> None:
    """Write the website's datasets from the published records, the committed configurations
    and the calibration parameters. Nothing is simulated beyond replaying published paths."""
    try:
        sizes = build_site(ROOT, ROOT / out)
    except SiteError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(json.dumps({"out": out, "datasets": sizes}, indent=1))


__all__ = ["export_app"]
