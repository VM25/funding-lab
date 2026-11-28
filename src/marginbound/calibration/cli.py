"""Command-line interface for the calibration."""

from pathlib import Path
from typing import Annotated, Final

import numpy as np
import typer

from marginbound.calibration.backtest import MC_SUMS
from marginbound.calibration.parameters import (
    ParameterFile,
    ParameterFileError,
    read_parameters,
    write_parameters,
)
from marginbound.calibration.pipeline import (
    DEFAULT_ROOT_SEED,
    TRADING_DAYS_PER_YEAR,
    CalibrationError,
    load_inputs,
    run_calibration,
)
from marginbound.calibration.records import (
    CandidateRecord,
    Diagnostics,
    DiagnosticsFileError,
    read_diagnostics,
    write_diagnostics,
)
from marginbound.data.manifest import ManifestError

PARAMETERS_NAME: Final = "parameters.json"
DIAGNOSTICS_NAME: Final = "diagnostics.json"

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Estimate rate factors, the innovation covariance and its distribution.",
)

DataDir = Annotated[Path, typer.Option("--data-dir", help="Data directory with the manifest.")]
OutDir = Annotated[Path, typer.Option("--out-dir", help="Directory of the calibration files.")]


@app.command()
def run(
    data_dir: DataDir = Path("data"),
    out_dir: OutDir = Path("data/calibration"),
    seed: Annotated[int, typer.Option("--seed", help="Root seed of the keyed streams.")] = (
        DEFAULT_ROOT_SEED
    ),
    mc_sums: Annotated[
        int, typer.Option("--mc-sums", help="Simulated Student-t sums per quantile set.")
    ] = MC_SUMS,
) -> None:
    """Calibrate and write the parameter and diagnostics files."""
    try:
        inputs = load_inputs(data_dir)
    except (CalibrationError, ManifestError) as exc:
        typer.echo(f"FAIL  inputs  {exc}", err=True)
        raise typer.Exit(code=1) from exc
    result = run_calibration(inputs, root_seed=seed, n_sums=mc_sums)
    write_parameters(out_dir / PARAMETERS_NAME, result.parameters)
    write_diagnostics(out_dir / DIAGNOSTICS_NAME, result.diagnostics)
    typer.echo(f"wrote {out_dir / PARAMETERS_NAME} and {out_dir / DIAGNOSTICS_NAME}")
    _summary(result.parameters, result.diagnostics)


@app.command()
def report(out_dir: OutDir = Path("data/calibration")) -> None:
    """Print a summary of the calibration files."""
    try:
        parameters = read_parameters(out_dir / PARAMETERS_NAME)
        diagnostics = read_diagnostics(out_dir / DIAGNOSTICS_NAME)
    except (ParameterFileError, DiagnosticsFileError) as exc:
        typer.echo(f"FAIL  read  {exc}", err=True)
        raise typer.Exit(code=1) from exc
    _summary(parameters, diagnostics)


def _fmt(values: tuple[float, ...], spec: str = "10.4f") -> str:
    return " ".join(format(v, spec) for v in values)


def _table(record: CandidateRecord) -> None:
    typer.echo(
        f"  {record.distribution}: any Holm rejection {record.any_rejected}, "
        f"largest statistic {record.max_statistic:.3f}"
    )
    typer.echo(
        "    series           h  level   n    exp     x   quantile   mc_se   LR      "
        "p_LR    p_binom  p_holm  rej"
    )
    for r in record.rows:
        se = "-" if r.mc_standard_error is None else f"{r.mc_standard_error:.5f}"
        typer.echo(
            f"    {r.series:16} {r.horizon_days:1d}  {r.level:5.3f} {r.n_obs:5d} "
            f"{r.expected_exceedances:6.2f} {r.exceedances:4d} {r.model_quantile:9.4f} "
            f"{se:>7} {r.kupiec_statistic:7.3f} {r.kupiec_p_value:7.4f} "
            f"{r.binomial_p_value:7.4f} {r.holm_adjusted_p_value:7.4f} {r.holm_reject!s:>5}"
        )


def _summary(parameters: ParameterFile, diagnostics: Diagnostics) -> None:
    s = parameters.sample
    typer.echo(
        f"sample {s.first_change_date}..{s.last_change_date}, {s.n_changes} changes, "
        f"max gap {s.max_gap_days} days"
    )
    f = diagnostics.factors
    typer.echo(
        f"explained variance {_fmt(f.explained_variance)} "
        f"(cumulative {f.cumulative_explained_variance:.6f})"
    )
    typer.echo("loadings, bp per unit factor (node maturity years: f1 f2 f3):")
    for m, row in zip(parameters.node_maturities_years, f.loadings_bp, strict=True):
        typer.echo(f"  {m:5.2f}: {_fmt(row, '9.4f')}")
    typer.echo(f"residual share by node {_fmt(f.residual_share, '9.5f')}")
    full = np.asarray(parameters.regimes.full.sigma)
    typer.echo("full-sample Sigma (f1, f2, f3, equity log return):")
    for row in parameters.regimes.full.sigma:
        typer.echo(f"  {_fmt(row, '13.6e')}")
    typer.echo(
        f"annualised equity volatility {np.sqrt(TRADING_DAYS_PER_YEAR * full[3, 3]):.4f}; "
        f"daily factor sd {_fmt(tuple(np.sqrt(np.diag(full))[:3]), '.6f')}"
    )
    d = parameters.distribution
    typer.echo(
        f"nu {d.nu:.4f} (at bound {d.nu_at_bound}); log-likelihood gain {d.log_likelihood_gain:.3f}"
    )
    p = d.primary_rule
    typer.echo(
        f"primary rule: LR {p.statistic:.3f}, p {p.p_value:.3e}, critical {p.critical_value:.4f}, "
        f"Gaussian rejected {p.gaussian_rejected}; selected {d.selected}"
    )
    c = d.coverage_rule
    typer.echo(f"coverage rule: {c.outcome}, would select {c.selected}, limitation {c.limitation}")
    typer.echo("coverage tests, full-sample Sigma:")
    _table(diagnostics.gaussian)
    _table(diagnostics.student_t_coverage)
    typer.echo("regimes:")
    for g in diagnostics.regimes:
        typer.echo(
            f"  {g.regime:8} {g.start}..{g.end} n={g.n_obs:4d} margin sd ratio "
            f"{g.margin_outflow_sd_ratio:.3f} repo sd ratio {g.repo_collateral_sd_ratio:.3f} "
            f"component sd ratio {_fmt(g.component_sd_ratio, '.3f')} "
            f"equity vol {g.annualised_equity_volatility:.4f}"
        )
    t0 = parameters.as_of
    typer.echo(
        f"as of {t0.as_of}: nodes {_fmt(t0.node_values, '.5f')}, SOFR {t0.sofr_fixing:.4f}, "
        f"DV01 {t0.swap_dv01_per_bp:.6f} per bp (synthetic spread "
        f"{parameters.swap_spread.long_spread})"
    )
    typer.echo("split sample:")
    for sp in diagnostics.split_sample:
        o = sp.coverage_on_test_half
        typer.echo(
            f"  fit {sp.fit_start}..{sp.fit_end}, test {sp.test_start}..{sp.test_end}: "
            f"nu {sp.nu:.3f}, LR on fit half {sp.rules_on_fit_half.lr_statistic:.2f}, "
            f"coverage on test half {o.coverage_outcome}"
        )
        _table(sp.gaussian)
        _table(sp.student_t)
    typer.echo("sd ratios (empirical / model):")
    for q in diagnostics.sd_ratios:
        typer.echo(f"  {q.series:16} h={q.horizon_days:2d} n={q.n_blocks:4d} ratio {q.ratio:.4f}")
    typer.echo("excess kurtosis (empirical, Student-t model):")
    for k in diagnostics.kurtosis:
        model = "inf" if k.student_t_model is None else f"{k.student_t_model:.3f}"
        typer.echo(
            f"  {k.series:16} h={k.horizon_days:2d} n={k.n_blocks:4d} {k.empirical:8.3f} {model}"
        )
    typer.echo("paths with a negative node:")
    for nn in diagnostics.negative_nodes:
        typer.echo(
            f"  {nn.regime:8} {nn.distribution:9} {nn.paths_negative:6d}/{nn.n_paths} "
            f"share {nn.share:.6f} upper95 {nn.upper_bound_95:.2e}"
        )


if __name__ == "__main__":
    app()
