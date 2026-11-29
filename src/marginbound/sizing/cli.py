"""Command-line interface for first-order liquidity sizing.

Every output states the simplifications of the first-order model. Funding terms come from
the funding-lattice file and the funding-regime file, which must agree with each other and
with the configuration. Exit codes: 0 success, 2 invalid input.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Final

import typer

from marginbound.calibration.backtest import BacktestError
from marginbound.calibration.parameters import (
    DistributionName,
    ParameterFile,
    ParameterFileError,
    read_parameters,
)
from marginbound.config.grid import GridError
from marginbound.config.lattice import FundingLattice, load_funding_lattice
from marginbound.config.schema import (
    ConfigError,
    FundConfig,
    RegimeSet,
    load_fund_config,
    load_regime_set,
)
from marginbound.config.timegrid import CalendarError
from marginbound.sizing.family import FamilyError, configuration_family
from marginbound.sizing.flat import cell_label, flat_lattice
from marginbound.sizing.funding import (
    FundingScenario,
    LatticePoint,
    funding_checks,
    named_point,
    point_by_label,
    regime_point,
)
from marginbound.sizing.model import (
    SIMPLIFICATIONS,
    Policy,
    SizingOptions,
    prepare_book,
    simulate,
)
from marginbound.sizing.paths import DEFAULT_ROOT_SEED, PathError, path_model
from marginbound.sizing.sensitivities import SizingError
from marginbound.sizing.summary import as_record, summarise
from marginbound.sizing.thresholds import ThresholdRow, thresholds

EXIT_INVALID: Final = 2
DEFAULT_CONFIG: Final = Path("config/reference.json")
DEFAULT_PARAMETERS: Final = Path("data/calibration/parameters.json")
DEFAULT_LATTICE: Final = Path("config/lattice.json")
DEFAULT_REGIMES: Final = Path("config/regimes.json")
DEFAULT_PATHS: Final = 200_000
DEFAULT_CHUNK: Final = 50_000

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="First-order liquidity sizing: thresholds, flat-market outcomes and simulation.",
)

ConfigOption = Annotated[Path, typer.Option("--config", help="Fund configuration JSON file.")]
ParametersOption = Annotated[Path, typer.Option("--parameters", help="Parameter file.")]
LatticeOption = Annotated[Path, typer.Option("--lattice", help="Funding-lattice file.")]
RegimesOption = Annotated[Path, typer.Option("--regimes", help="Funding-regime file.")]


class InnovationLaw(StrEnum):
    """Innovation law of a run."""

    SELECTED = "selected"
    """The law selected in the parameter file."""
    GAUSSIAN = "gaussian"
    STUDENT_T = "student_t"

    @property
    def distribution(self) -> DistributionName | None:
        """Law passed to the path model; ``None`` for the selected one."""
        match self:
            case InnovationLaw.GAUSSIAN:
                return "gaussian"
            case InnovationLaw.STUDENT_T:
                return "student_t"
            case InnovationLaw.SELECTED:
                return None


JsonOption = Annotated[bool, typer.Option("--json", help="Print JSON instead of text.")]

_INPUT_ERRORS = (
    ConfigError,
    CalendarError,
    GridError,
    ParameterFileError,
    PathError,
    SizingError,
    FamilyError,
    BacktestError,
    KeyError,
)


def _fail(exc: Exception) -> typer.Exit:
    typer.echo(f"invalid input: {exc}", err=True)
    return typer.Exit(EXIT_INVALID)


def _load(
    config: Path, parameters: Path, lattice: Path, regimes: Path
) -> tuple[FundConfig, ParameterFile, FundingLattice, RegimeSet]:
    try:
        fund = load_fund_config(config)
        grid = load_funding_lattice(lattice)
        regime_set = load_regime_set(regimes)
        funding_checks(grid, regime_set, fund)
        return fund, read_parameters(parameters), grid, regime_set
    except _INPUT_ERRORS as exc:
        raise _fail(exc) from exc


def _emit(payload: dict[str, object], json_output: bool) -> None:
    if json_output:
        typer.echo(json.dumps(payload, indent=2))
        return
    for key, value in payload.items():
        typer.echo(f"{key}: {json.dumps(value)}")


@app.callback()
def main() -> None:
    """First-order liquidity sizing."""


@app.command()
def run(
    config: ConfigOption = DEFAULT_CONFIG,
    parameters: ParametersOption = DEFAULT_PARAMETERS,
    lattice: LatticeOption = DEFAULT_LATTICE,
    regimes: RegimesOption = DEFAULT_REGIMES,
    funding: Annotated[str, typer.Option(help="Named funding regime.")] = "normal",
    point: Annotated[
        str | None,
        typer.Option(help="Lattice point label, for example rho0.5-h7-k0-renew-m1-s5."),
    ] = None,
    standby_limit: Annotated[
        float | None,
        typer.Option(min=0.0, help="Standby limit level of the regime (USD millions)."),
    ] = None,
    covariance: Annotated[str, typer.Option(help="Covariance regime name.")] = "full",
    law: Annotated[
        InnovationLaw, typer.Option("--distribution", help="Innovation law.")
    ] = InnovationLaw.SELECTED,
    policy: Annotated[Policy, typer.Option(help="Decision policy.")] = Policy.WATERFALL,
    paths: Annotated[int, typer.Option(min=1, help="Number of paths.")] = DEFAULT_PATHS,
    seed: Annotated[int, typer.Option(help="Root seed of the market stream.")] = (
        DEFAULT_ROOT_SEED
    ),
    chunk: Annotated[int, typer.Option(min=1, help="Paths per block.")] = DEFAULT_CHUNK,
    restricted: Annotated[
        bool, typer.Option("--restricted", help="Hold variation margin received as restricted.")
    ] = False,
    renewal_notice: Annotated[
        int | None, typer.Option(min=0, help="Term-renewal notice override (business days).")
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Simulate paths of the first-order model and summarise failure incidence.

    The funding terms are those of the named regime ``--funding`` of the regime file at the
    standby level ``--standby-limit`` (the configured limit when omitted), or of the lattice
    point labelled ``--point``. The output labels the cell with its flat-path outcome.
    """
    fund, params, grid, regime_set = _load(config, parameters, lattice, regimes)
    try:
        chosen: LatticePoint
        terms: FundingScenario
        if point is not None:
            chosen = point_by_label(grid, point)
            terms = chosen.scenario(grid)
        else:
            limit = fund.standby.limit if standby_limit is None else standby_limit
            chosen, terms = regime_point(regime_set, grid, funding, limit)
        options = SizingOptions(restricted, chosen.standby_limit, renewal_notice)
        book = prepare_book(fund, params, options)
        model = path_model(params, covariance, law.distribution)
        outcomes = simulate(
            book,
            model,
            terms,
            policy,
            n_paths=paths,
            root_seed=seed,
            chunk=chunk,
            received_margin_restricted=restricted,
        )
        summary = summarise(outcomes, equity_compared=model.window.equity_compared)
        label = cell_label(
            book,
            terms,
            policy,
            failures=summary.incidence.failures,
            paths=summary.incidence.paths,
            received_margin_restricted=restricted,
        )
    except _INPUT_ERRORS as exc:
        raise _fail(exc) from exc
    payload: dict[str, object] = {
        "config": book.name,
        "funding": chosen.name or chosen.label,
        "point": chosen.label,
        "covariance": covariance,
        "distribution": model.distribution,
        "nu": model.nu if model.distribution == "student_t" else None,
        "policy": policy.value,
        "seed": seed,
        "options": as_record(options),
        "summary": as_record(summary),
        "flat_path": as_record(label),
    }
    _emit(payload, json_output)


@app.command("thresholds")
def thresholds_command(
    config: ConfigOption = DEFAULT_CONFIG,
    parameters: ParametersOption = DEFAULT_PARAMETERS,
    lattice: LatticeOption = DEFAULT_LATTICE,
    regimes: RegimesOption = DEFAULT_REGIMES,
    json_output: JsonOption = False,
) -> None:
    """Closed-form one-day moves at which the next day's call exceeds same-day resources,
    at every named point and standby level of the lattice."""
    fund, params, grid, _ = _load(config, parameters, lattice, regimes)
    try:
        rows: list[ThresholdRow] = []
        for limit in grid.levels.standby_limit:
            book = prepare_book(fund, params, SizingOptions(standby_limit=limit))
            for named in grid.named_points:
                chosen = named_point(grid, named.name, limit)
                rows.extend(thresholds(book, chosen.scenario(grid)))
    except _INPUT_ERRORS as exc:
        raise _fail(exc) from exc
    _emit({"simplifications": list(SIMPLIFICATIONS), "rows": as_record(rows)}, json_output)


@app.command()
def flat(
    config: ConfigOption = DEFAULT_CONFIG,
    parameters: ParametersOption = DEFAULT_PARAMETERS,
    lattice: LatticeOption = DEFAULT_LATTICE,
    regimes: RegimesOption = DEFAULT_REGIMES,
    policy: Annotated[Policy, typer.Option(help="Decision policy.")] = Policy.WATERFALL,
    json_output: JsonOption = False,
) -> None:
    """Flat-market outcome at every point of the funding lattice."""
    fund, params, grid, _ = _load(config, parameters, lattice, regimes)
    try:
        outcomes = flat_lattice(fund, params, grid, policy)
    except _INPUT_ERRORS as exc:
        raise _fail(exc) from exc
    if json_output:
        _emit(
            {"simplifications": list(SIMPLIFICATIONS), "outcomes": as_record(list(outcomes))},
            True,
        )
        return
    typer.echo("simplifications: " + "; ".join(SIMPLIFICATIONS))
    for item in outcomes:
        if item.failed:
            typer.echo(
                f"{item.point.label}  failure day {item.day} {item.deadline} deadline "
                f"{item.obligation} {item.counterparty}"
                + (f" {item.detail}" if item.detail else "")
                + f" unmet {item.unmet:.6f}"
            )
        else:
            typer.echo(f"{item.point.label}  no failure")


@app.command()
def family(
    reference: ConfigOption = DEFAULT_CONFIG,
    json_output: JsonOption = False,
) -> None:
    """The fixed family of six configurations built from the reference."""
    try:
        members = configuration_family(load_fund_config(reference))
    except _INPUT_ERRORS as exc:
        raise _fail(exc) from exc
    _emit(
        {"family": [{"label": m.label, "leverage": m.leverage, "cash": m.cash} for m in members]},
        json_output,
    )
