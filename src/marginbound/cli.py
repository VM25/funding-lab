"""Command-line interface."""

import typer

from marginbound import __version__
from marginbound.calibration.cli import app as calibrate_app
from marginbound.config.cli import app as config_app
from marginbound.counterparty.calibrate import app as intensity_app
from marginbound.data.cli import app as data_app
from marginbound.reporting.site.commands import export_app
from marginbound.sizing.cli import app as sizing_app
from marginbound.stress.commands import run_app, stress_app, verify_app

app = typer.Typer(no_args_is_help=True, add_completion=False)
app.add_typer(data_app, name="data")
app.add_typer(calibrate_app, name="calibrate")
app.add_typer(intensity_app, name="intensity")
app.add_typer(config_app, name="config")
app.add_typer(sizing_app, name="sizing")
app.add_typer(run_app, name="run")
app.add_typer(stress_app, name="stress")
app.add_typer(verify_app, name="verify")
app.add_typer(export_app, name="export")


@app.callback()
def main() -> None:
    """Institutional funding, collateral and counterparty risk simulation."""


@app.command()
def version() -> None:
    """Print the installed package version."""
    typer.echo(__version__)
