"""Command-line tools for fund configurations.

Exit codes of validate: 0 feasible, 1 infeasible, 2 invalid input.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from marginbound.config.opening import OpeningReport, Status, opening_report
from marginbound.config.schema import ConfigError, load_fund_config
from marginbound.config.timegrid import CalendarError

EXIT_FEASIBLE = 0
EXIT_INFEASIBLE = 1
EXIT_INVALID = 2

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """Fund configuration tools."""


def _number(value: float) -> str:
    return f"{value:,.6f}"


def format_report(report: OpeningReport) -> str:
    """Plain-text table of an opening report (USD millions)."""
    sheet = report.balance_sheet
    leverage = "n/a" if sheet.leverage is None else f"{sheet.leverage:.6f}"
    lines = [
        f"configuration {report.config_name}  as of {report.as_of.isoformat()}  (USD millions)",
        "",
        f"total assets       {_number(sheet.total_assets):>18}",
        f"total liabilities  {_number(sheet.total_liabilities):>18}",
        f"NAV                {_number(sheet.nav):>18}",
        f"leverage           {leverage:>18}",
        f"unencumbered UST   {_number(report.unencumbered_treasuries):>18}",
        "",
    ]
    header = f"{'test':<34} {'requirement':>16} {'provided':>16} {'surplus':>16}  status"
    lines += [header, "-" * len(header)]
    for check in report.checks:
        lines.append(
            f"{check.name:<34} {_number(check.requirement):>16} {_number(check.provided):>16} "
            f"{_number(check.surplus):>16}  {check.status.value}"
        )
        if check.note and check.status is Status.FAIL:
            lines.append(f"  {check.note}")
    lines += ["", f"{'date item':<34} {'date':<12} {'stated':>6} {'grid':>6}  status"]
    for date_check in report.date_checks:
        stated = "" if date_check.stated_day is None else str(date_check.stated_day)
        grid_day = "" if date_check.grid_day is None else str(date_check.grid_day)
        lines.append(
            f"{date_check.item:<34} {date_check.date.isoformat():<12} {stated:>6} {grid_day:>6}"
            f"  {date_check.status.value}" + (f"  {date_check.note}" if date_check.note else "")
        )
    lines += ["", "feasible" if report.feasible else "infeasible"]
    return "\n".join(lines)


@app.command()
def validate(
    path: Annotated[Path, typer.Argument(help="Fund configuration JSON file.")],
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the report as JSON instead of a table.")
    ] = False,
) -> None:
    """Validate a fund configuration and report opening feasibility."""
    try:
        config = load_fund_config(path)
        report = opening_report(config)
    except (ConfigError, CalendarError) as exc:
        typer.echo(f"invalid input: {exc}", err=True)
        raise typer.Exit(EXIT_INVALID) from exc
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(format_report(report))
    raise typer.Exit(EXIT_FEASIBLE if report.feasible else EXIT_INFEASIBLE)
