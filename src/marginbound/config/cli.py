"""Command-line tools for fund configurations.

Exit codes of validate: 0 feasible, 1 infeasible, 2 invalid input. Exit codes of the grid
commands: 0 every point constructible, 1 at least one point not constructible, 2 invalid
input. Exit codes of lattice: 0 every cross-check passes, 1 at least one fails, 2 invalid
input. Exit codes of control: 0 written and feasible, 1 written but infeasible, 2 invalid
input.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from marginbound.config.control import right_way_control
from marginbound.config.grid import (
    GridError,
    GridPoint,
    GridRow,
    build_grid,
    grid_rows,
    write_grid,
)
from marginbound.config.lattice import (
    ConsistencyCheck,
    all_passed,
    funding_consistency,
    load_funding_lattice,
)
from marginbound.config.opening import OpeningReport, Status, opening_report
from marginbound.config.schema import (
    ConfigError,
    fund_config_json,
    load_fund_config,
    load_regime_set,
)
from marginbound.config.timegrid import CalendarError

EXIT_FEASIBLE = 0
EXIT_INFEASIBLE = 1
EXIT_INVALID = 2

DEFAULT_REFERENCE = Path("config/reference.json")
DEFAULT_GRID_DIR = Path("config/grid")
DEFAULT_LATTICE = Path("config/lattice.json")
DEFAULT_REGIMES = Path("config/regimes.json")
DEFAULT_CONTROL = Path("config/control.json")

app = typer.Typer(no_args_is_help=True, add_completion=False)
grid_app = typer.Typer(no_args_is_help=True, add_completion=False, help="Configuration grid.")
app.add_typer(grid_app, name="grid")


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


def _grid_points(reference: Path) -> tuple[GridPoint, ...]:
    try:
        return build_grid(load_fund_config(reference))
    except (ConfigError, CalendarError, GridError) as exc:
        typer.echo(f"invalid input: {exc}", err=True)
        raise typer.Exit(EXIT_INVALID) from exc


def _grid_exit(points: tuple[GridPoint, ...]) -> typer.Exit:
    return typer.Exit(
        EXIT_FEASIBLE if all(point.constructible for point in points) else EXIT_INFEASIBLE
    )


def format_grid(rows: tuple[GridRow, ...]) -> str:
    """Plain-text table of grid rows (USD millions)."""
    lines: list[str] = []
    for row in rows:
        status = "constructible" if row.constructible else "not constructible"
        lines.append(f"{row.label}  leverage {row.leverage:.1f}x  cash {row.cash:.2f}  {status}")
        if row.reason:
            lines.append(f"  reason: {row.reason}")
        if not row.independent_amounts:
            lines.append("")
            continue
        by_line = "  ".join(
            f"{line_id} {value:,.6f}" for line_id, value in row.unencumbered_by_line
        )
        hedge = "n/a" if row.hedge_ratio is None else f"{row.hedge_ratio:.6f}"
        lines += [
            f"  feasible                 {'yes' if row.feasible else 'no'}",
            f"  unencumbered Treasuries  {row.unencumbered_treasuries:,.6f}  ({by_line})",
        ]
        lines += [
            f"  independent amount {position.dealer_id:<10} required {position.requirement:,.6f}"
            f"  posted {position.posted_securities + position.posted_cash:,.6f}"
            f"  valued {position.valued:,.6f}"
            for position in row.independent_amounts
        ]
        lines += [
            f"  repo principal           {row.repo_principal:,.6f}",
            f"  repo pool                {row.repo_pool:,.6f}",
            f"  lender cap               {row.uncommitted_cap:,.6f}",
            f"  swap notional            {row.swap_notional:,.6f}",
            f"  hedge ratio              {hedge}",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


@grid_app.command("build")
def grid_build(
    reference: Annotated[
        Path, typer.Option(help="Reference fund configuration JSON file.")
    ] = DEFAULT_REFERENCE,
    out: Annotated[Path, typer.Option(help="Directory for the grid configurations.")] = (
        DEFAULT_GRID_DIR
    ),
) -> None:
    """Build every grid point from the reference and write the constructible ones."""
    points = _grid_points(reference)
    written = {path.stem for path in write_grid(points, out)}
    for point in points:
        if point.label in written:
            typer.echo(f"{point.label}  written {out / (point.label + '.json')}")
        else:
            typer.echo(f"{point.label}  not constructible: {point.reason}")
    raise _grid_exit(points)


@grid_app.command("report")
def grid_report(
    reference: Annotated[
        Path, typer.Option(help="Reference fund configuration JSON file.")
    ] = DEFAULT_REFERENCE,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the rows as JSON instead of a table.")
    ] = False,
) -> None:
    """Report one row per grid point built from the reference."""
    points = _grid_points(reference)
    rows = grid_rows(points)
    if json_output:
        typer.echo(json.dumps([row.model_dump(mode="json") for row in rows], indent=2))
    else:
        typer.echo(format_grid(rows), nl=False)
    raise _grid_exit(points)


def format_checks(checks: tuple[ConsistencyCheck, ...]) -> str:
    """Plain-text table of consistency checks."""
    header = f"{'check':<52} {'lattice':>12} {'other':>12}  status"
    lines = [header, "-" * len(header)]
    lines += [
        f"{check.name:<52} {check.expected:>12} {check.actual:>12}  "
        + ("pass" if check.passed else "FAIL")
        for check in checks
    ]
    return "\n".join(lines) + "\n"


@app.command()
def lattice(
    lattice_path: Annotated[
        Path, typer.Option("--lattice", help="Funding-lattice JSON file.")
    ] = DEFAULT_LATTICE,
    regimes: Annotated[Path, typer.Option(help="Funding-regime JSON file.")] = DEFAULT_REGIMES,
    reference: Annotated[
        Path, typer.Option(help="Fund configuration JSON file.")
    ] = DEFAULT_REFERENCE,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the checks as JSON instead of a table.")
    ] = False,
) -> None:
    """Validate the lattice and regime files and cross-check them with a configuration."""
    try:
        funding = load_funding_lattice(lattice_path)
        regime_set = load_regime_set(regimes)
        config = load_fund_config(reference)
    except ConfigError as exc:
        typer.echo(f"invalid input: {exc}", err=True)
        raise typer.Exit(EXIT_INVALID) from exc
    checks = funding_consistency(funding, regime_set, config)
    if json_output:
        typer.echo(json.dumps([check.model_dump(mode="json") for check in checks], indent=2))
    else:
        typer.echo(
            f"lattice {lattice_path}: {funding.levels.point_count} points, "
            f"{len(funding.named_points)} named points, onset day {funding.onset_day}"
        )
        typer.echo(f"regimes {regimes}: {len(regime_set.regimes)} regimes")
        typer.echo(format_checks(checks), nl=False)
        typer.echo("consistent" if all_passed(checks) else "inconsistent")
    raise typer.Exit(EXIT_FEASIBLE if all_passed(checks) else EXIT_INFEASIBLE)


@app.command()
def control(
    reference: Annotated[
        Path, typer.Option(help="Reference fund configuration JSON file.")
    ] = DEFAULT_REFERENCE,
    out: Annotated[Path, typer.Option(help="Control configuration file to write.")] = (
        DEFAULT_CONTROL
    ),
) -> None:
    """Write the right-way control configuration: forwards long, swaps receive-fixed."""
    try:
        config = right_way_control(load_fund_config(reference))
        report = opening_report(config)
    except (ConfigError, CalendarError) as exc:
        typer.echo(f"invalid input: {exc}", err=True)
        raise typer.Exit(EXIT_INVALID) from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(fund_config_json(config), encoding="utf-8")
    typer.echo(f"{config.name}  written {out}  {'feasible' if report.feasible else 'infeasible'}")
    raise typer.Exit(EXIT_FEASIBLE if report.feasible else EXIT_INFEASIBLE)


if __name__ == "__main__":
    app()
