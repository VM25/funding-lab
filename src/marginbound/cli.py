"""Command-line interface."""

import typer

from marginbound import __version__

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """Institutional funding, collateral and counterparty risk simulation."""


@app.command()
def version() -> None:
    """Print the installed package version."""
    typer.echo(__version__)
