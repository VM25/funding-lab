"""Command-line interface for first-order liquidity sizing.

Every output states the simplifications of the first-order model. Exit codes: 0 success,
2 invalid input.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Final

import typer

from marginbound.calibration.backtest import BacktestError
from marginbound.calibration.parameters import ParameterFile, ParameterFileError, read_parameters
from marginbound.config.grid import GridError, build_grid
from marginbound.config.schema import (
    ConfigError,
    FundConfig,
    RegimeSet,
    load_fund_config,
    load_regime_set,
)
from marginbound.config.timegrid import CalendarError
from marginbound.sizing.flat import flat_lattice
from marginbound.sizing.model import (
    SIMPLIFICATIONS,
    BufferRestore,
    FundingScenario,
    Policy,
    SizingOptions,
    policy_note,
    prepare_book,
    run_model,
    simulate,
)
from marginbound.sizing.paths import DEFAULT_ROOT_SEED, PathError, flat_paths, path_model
from marginbound.sizing.selection import (
    SELECTION_CASH,
    SELECTION_CELL,
    GridCandidate,
    SelectionError,
    select_configurations,
)
from marginbound.sizing.sensitivities import SizingError
from marginbound.sizing.summary import as_record, summarise
from marginbound.sizing.thresholds import thresholds

EXIT_INVALID: Final = 2
DEFAULT_CONFIG: Final = Path("config/reference.json")
DEFAULT_PARAMETERS: Final = Path("data/calibration/parameters.json")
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
RegimesOption = Annotated[Path, typer.Option("--regimes", help="Funding-regime file.")]
JsonOption = Annotated[bool, typer.Option("--json", help="Print JSON instead of text.")]
ControlOption = Annotated[
    bool, typer.Option("--control", help="Right-way control book: every direction reversed.")
]
RestoreOption = Annotated[
    BufferRestore,
    typer.Option("--buffer-restore", help="Order of selling and borrowing in the buffer policy."),
]

_INPUT_ERRORS = (
    ConfigError,
    CalendarError,
    GridError,
    ParameterFileError,
    PathError,
    SizingError,
    SelectionError,
    BacktestError,
    KeyError,
)


def _fail(exc: Exception) -> typer.Exit:
    typer.echo(f"invalid input: {exc}", err=True)
    return typer.Exit(EXIT_INVALID)


def _load(
    config: Path, parameters: Path, regimes: Path
) -> tuple[FundConfig, ParameterFile, RegimeSet]:
    try:
        return load_fund_config(config), read_parameters(parameters), load_regime_set(regimes)
    except _INPUT_ERRORS as exc:
        raise _fail(exc) from exc


def _ia_notice(config: FundConfig) -> int:
    return max(a.independent_amount.multiplier_notice_days for a in config.agreements)


def _scenario(config: FundConfig, regimes: RegimeSet, name: str) -> FundingScenario:
    return FundingScenario.from_regime(regimes.regime(name), regimes.onset_day, _ia_notice(config))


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
    regimes: RegimesOption = DEFAULT_REGIMES,
    funding: Annotated[str, typer.Option(help="Funding regime name.")] = "normal",
    covariance: Annotated[str, typer.Option(help="Covariance regime name.")] = "full",
    policy: Annotated[Policy, typer.Option(help="Decision policy.")] = Policy.WATERFALL,
    paths: Annotated[int, typer.Option(min=1, help="Number of paths.")] = DEFAULT_PATHS,
    seed: Annotated[int, typer.Option(help="Root seed of the market stream.")] = (
        DEFAULT_ROOT_SEED
    ),
    chunk: Annotated[int, typer.Option(min=1, help="Paths per block.")] = DEFAULT_CHUNK,
    restricted: Annotated[
        bool, typer.Option("--restricted", help="Hold variation margin received as restricted.")
    ] = False,
    standby_limit: Annotated[
        float | None, typer.Option(min=0.0, help="Standby limit override (USD millions).")
    ] = None,
    renewal_notice: Annotated[
        int | None, typer.Option(min=0, help="Term-renewal notice override (business days).")
    ] = None,
    control: ControlOption = False,
    buffer_restore: RestoreOption = BufferRestore.BORROW_FIRST,
    json_output: JsonOption = False,
) -> None:
    """Simulate paths of the first-order model and summarise failure incidence."""
    fund, params, regime_set = _load(config, parameters, regimes)
    options = SizingOptions(restricted, standby_limit, renewal_notice, control, buffer_restore)
    try:
        book = prepare_book(fund, params, options)
        scenario = _scenario(fund, regime_set, funding)
        model = path_model(params, covariance)
        outcomes = simulate(
            book,
            model,
            scenario,
            policy,
            n_paths=paths,
            root_seed=seed,
            chunk=chunk,
            received_margin_restricted=restricted,
            buffer_restore=buffer_restore,
        )
    except _INPUT_ERRORS as exc:
        raise _fail(exc) from exc
    payload: dict[str, object] = {
        "config": book.name,
        "funding": funding,
        "covariance": covariance,
        "distribution": model.distribution,
        "policy": policy.value,
        "seed": seed,
        "options": as_record(options),
        "summary": as_record(summarise(outcomes)),
    }
    note = policy_note(policy, buffer_restore)
    if note is not None:
        payload["policy_note"] = note
    _emit(payload, json_output)


@app.command("thresholds")
def thresholds_command(
    config: ConfigOption = DEFAULT_CONFIG,
    parameters: ParametersOption = DEFAULT_PARAMETERS,
    regimes: RegimesOption = DEFAULT_REGIMES,
    control: ControlOption = False,
    json_output: JsonOption = False,
) -> None:
    """Closed-form one-day moves at which the next day's call exceeds same-day resources."""
    fund, params, regime_set = _load(config, parameters, regimes)
    try:
        book = prepare_book(fund, params, SizingOptions(right_way_control=control))
        rows = [
            row
            for regime in regime_set.regimes
            for row in thresholds(book, _scenario(fund, regime_set, regime.name))
        ]
    except _INPUT_ERRORS as exc:
        raise _fail(exc) from exc
    _emit(
        {"simplifications": list(SIMPLIFICATIONS), "rows": as_record(rows)},
        json_output,
    )


@app.command()
def flat(
    config: ConfigOption = DEFAULT_CONFIG,
    parameters: ParametersOption = DEFAULT_PARAMETERS,
    policy: Annotated[Policy, typer.Option(help="Decision policy.")] = Policy.WATERFALL,
    onset: Annotated[int, typer.Option(min=1, help="Onset day.")] = 5,
    control: ControlOption = False,
    buffer_restore: RestoreOption = BufferRestore.BORROW_FIRST,
    json_output: JsonOption = False,
) -> None:
    """Flat-market outcome at every point of the funding lattice."""
    try:
        fund, params = load_fund_config(config), read_parameters(parameters)
        outcomes = flat_lattice(
            fund,
            params,
            policy,
            onset_day=onset,
            options=SizingOptions(right_way_control=control, buffer_restore=buffer_restore),
        )
    except _INPUT_ERRORS as exc:
        raise _fail(exc) from exc
    note = policy_note(policy, buffer_restore)
    if json_output:
        _emit(
            {
                "simplifications": list(SIMPLIFICATIONS),
                "policy_note": note,
                "outcomes": as_record(list(outcomes)),
            },
            True,
        )
        return
    typer.echo("simplifications: " + "; ".join(SIMPLIFICATIONS))
    if note is not None:
        typer.echo("policy note: " + note)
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
def select(
    reference: ConfigOption = DEFAULT_CONFIG,
    parameters: ParametersOption = DEFAULT_PARAMETERS,
    regimes: RegimesOption = DEFAULT_REGIMES,
    paths: Annotated[int, typer.Option(min=1, help="Number of paths.")] = DEFAULT_PATHS,
    seed: Annotated[int, typer.Option(help="Root seed of the market stream.")] = (
        DEFAULT_ROOT_SEED
    ),
    chunk: Annotated[int, typer.Option(min=1, help="Paths per block.")] = DEFAULT_CHUNK,
    buffer_restore: RestoreOption = BufferRestore.BORROW_FIRST,
    json_output: JsonOption = False,
) -> None:
    """Apply the selection rule to the grid built from the reference configuration."""
    fund, params, regime_set = _load(reference, parameters, regimes)
    funding, covariance, policy_name = SELECTION_CELL
    policy = Policy(policy_name)
    try:
        grid = build_grid(fund)
        model = path_model(params, covariance)
        candidates: list[GridCandidate] = []
        for point in grid:
            if not point.constructible or point.config is None:
                candidates.append(
                    GridCandidate(point.label, point.leverage, point.cash, False, point.reason)
                )
                continue
            book = prepare_book(point.config, params)
            scenario = _scenario(point.config, regime_set, funding)
            flat_run = run_model(
                book,
                flat_paths(book.horizon_days),
                scenario,
                policy,
                buffer_restore=buffer_restore,
            )
            flat_failure = None
            if flat_run.failed[0]:
                key = flat_run.obligations[int(flat_run.obligation[0])]
                flat_failure = (
                    f"day {int(flat_run.failure_day[0])} {key.obligation.value} "
                    f"unmet {float(flat_run.unmet[0]):.6f}"
                )
            share = None
            if point.cash == SELECTION_CASH and flat_failure is None:
                outcomes = simulate(
                    book,
                    model,
                    scenario,
                    policy,
                    n_paths=paths,
                    root_seed=seed,
                    chunk=chunk,
                    buffer_restore=buffer_restore,
                )
                share = float(outcomes.failed.mean())
            candidates.append(
                GridCandidate(
                    point.label, point.leverage, point.cash, True, "", flat_failure, share
                )
            )
        result = select_configurations(candidates)
    except _INPUT_ERRORS as exc:
        raise _fail(exc) from exc
    _emit(
        {
            "simplifications": list(SIMPLIFICATIONS),
            "selection_cell": list(SELECTION_CELL),
            "policy_note": policy_note(policy, buffer_restore),
            "buffer_restore": buffer_restore.value,
            "paths": paths,
            "seed": seed,
            "candidates": as_record(candidates),
            "result": as_record(result),
        },
        json_output,
    )
