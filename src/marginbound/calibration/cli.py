"""Command-line interface for the calibration."""

from pathlib import Path
from typing import Annotated, Final

import typer

from marginbound.calibration.assumptions import AssumptionError, read_assumptions
from marginbound.calibration.backtest import MC_SUMS
from marginbound.calibration.parameters import (
    ParameterFile,
    ParameterFileError,
    read_parameters,
    write_parameters,
)
from marginbound.calibration.pipeline import (
    DEFAULT_ROOT_SEED,
    CalibrationError,
    EquitySource,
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
MIN_MC_SUMS: Final = 2_000_000
"""Smallest number of simulated Student-t sums accepted per quantile set."""
DEFAULT_ASSUMPTIONS: Final = Path("config/equity_assumptions.json")

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Estimate the regime simulation covariances, the tail parameter and rate factors.",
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
        int,
        typer.Option(
            "--mc-sums", min=MIN_MC_SUMS, help="Simulated Student-t sums per quantile set."
        ),
    ] = MC_SUMS,
    equity_source: Annotated[
        EquitySource,
        typer.Option(
            "--equity-source",
            help="estimate: equity block from the equity return series; synthetic: from "
            "the declared assumptions, with no equity file.",
        ),
    ] = EquitySource.ESTIMATE,
    assumptions_path: Annotated[
        Path,
        typer.Option("--assumptions", help="Equity assumptions for the synthetic source."),
    ] = DEFAULT_ASSUMPTIONS,
) -> None:
    """Calibrate and write the parameter and diagnostics files."""
    try:
        inputs = load_inputs(data_dir, equity_source)
        assumptions = (
            read_assumptions(assumptions_path) if equity_source is EquitySource.SYNTHETIC else None
        )
    except (CalibrationError, ManifestError, AssumptionError) as exc:
        typer.echo(f"FAIL  inputs  {exc}", err=True)
        raise typer.Exit(code=1) from exc
    try:
        result = run_calibration(inputs, root_seed=seed, n_sums=mc_sums, assumptions=assumptions)
    except CalibrationError as exc:
        typer.echo(f"FAIL  calibration  {exc}", err=True)
        raise typer.Exit(code=1) from exc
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
        f"  {record.distribution}: Holm rejections on exact binomial p-values "
        f"{record.holm_rejections}, largest Kupiec statistic {record.max_statistic:.3f}"
    )
    typer.echo(
        "    series              h  level   n    exp     x   quantile   mc_se   LR      "
        "p_asym  p_binom  p_holm  rej"
    )
    for r in record.rows:
        se = "-" if r.mc_standard_error is None else f"{r.mc_standard_error:.5f}"
        typer.echo(
            f"    {r.series:19} {r.horizon_days:1d}  {r.level:5.3f} {r.n_obs:5d} "
            f"{r.expected_exceedances:6.2f} {r.exceedances:4d} {r.model_quantile:9.4f} "
            f"{se:>7} {r.kupiec_statistic:7.3f} {r.kupiec_p_value:7.4f} "
            f"{r.binomial_p_value:7.4f} {r.holm_adjusted_p_value:7.4f} {r.holm_reject!s:>5}"
        )


def _summary(parameters: ParameterFile, diagnostics: Diagnostics) -> None:
    s = parameters.sample
    typer.echo(
        f"sample ({s.calendar}) {s.first_change_date}..{s.last_change_date}, "
        f"{s.n_changes} changes, max gap {s.max_gap_days} days"
    )
    typer.echo(f"equity block: {parameters.equity.basis} ({parameters.equity.label})")
    f = diagnostics.factors
    typer.echo(
        f"explained variance {_fmt(f.explained_variance)} "
        f"(cumulative {f.cumulative_explained_variance:.6f})"
    )
    typer.echo("loadings, bp per unit factor (node maturity years: f1 f2 f3):")
    for m, row in zip(parameters.node_maturities_years, f.loadings_bp, strict=True):
        typer.echo(f"  {m:5.2f}: {_fmt(row, '9.4f')}")
    fb = parameters.factors
    typer.echo(f"captured share by node {_fmt(fb.captured_share, '.4f')}")
    typer.echo(f"full-sample covariance ({', '.join(fb.components)}):")
    for row in fb.covariance:
        typer.echo(f"  {_fmt(row, '13.6e')}")
    d = parameters.distribution
    for label, lr in (
        ("rule in force (likelihood ratio)", d.likelihood_ratio_rule),
        ("four-dimensional likelihood ratio", d.likelihood_ratio_four_dimensional),
    ):
        typer.echo(
            f"{label} on {len(lr.components)} components: nu {lr.nu:.4f}, gain "
            f"{lr.log_likelihood_gain:.3f}, LR {lr.statistic:.3f}, p {lr.p_value:.3e}, "
            f"critical {lr.critical_value:.4f}, Gaussian rejected {lr.gaussian_rejected}"
        )
    typer.echo(f"selected {d.selected}")
    t = d.tail
    iv = t.interval
    typer.echo(
        f"shared nu {t.nu:.4f} on {', '.join(t.estimated_on)} (n={t.n_obs}, at bound "
        f"{t.at_bound}): profile maximum {t.log_likelihood:.3f}; {iv.confidence:.0%} "
        f"likelihood interval [{iv.lower:.4f}, {iv.upper:.4f}] (open below {iv.lower_at_bound}, "
        f"open above {iv.upper_at_bound})"
    )
    typer.echo(
        f"  w_q {t.mixing.truncation_point:.6e} at q {t.mixing.truncation_quantile:.0e}, "
        f"k {t.mixing.scale_adjustment:.8f}"
    )
    a = d.adequacy
    typer.echo(
        f"adequacy at nu {a.nu:.4f}: {a.holm_rejections} Holm rejections of {a.n_tests}, "
        f"{a.outcome}"
    )
    r = d.rejected_alternative.coverage
    typer.echo(
        f"rejected alternative nu {r.nu:.4f} ({len(d.rejected_alternative.estimated_on)} "
        f"series): {r.holm_rejections} Holm rejections of {r.n_tests}, {r.outcome}"
    )
    c = d.coverage_rule
    typer.echo(
        f"original coverage rule: {c.outcome}, would select {c.selected}, limitation "
        f"{c.limitation}; Holm rejections Gaussian {c.gaussian_holm_rejections}, "
        f"Student-t {c.student_t_holm_rejections}"
    )
    typer.echo("coverage tests, model standard deviations from the full-sample omega:")
    _table(diagnostics.gaussian)
    _table(diagnostics.student_t_coverage)
    typer.echo("rejected alternative (nine-series likelihood nu):")
    _table(diagnostics.rejected_alternative.coverage)
    typer.echo("regimes (sd ratio against the full sample):")
    regimes = parameters.regimes.by_name()
    for g in diagnostics.regimes:
        rp = regimes[g.regime]
        wl = g.window_likelihood_ratio
        wr = rp.window_range
        ratios = " ".join(f"{k}={v:.3f}" for k, v in g.sd_ratio.items())
        typer.echo(
            f"  {g.regime:15} {g.start}..{g.end} n={g.n_obs:4d} rule {g.rule} "
            f"({g.selecting_series}) equity vol {g.annualised_equity_volatility:.4f}"
        )
        typer.echo(
            f"    smallest eigenvalue {rp.smallest_eigenvalue:.6e}; window LR "
            f"{wl.lr_statistic:.2f} (window nu {wl.nu:.4f}, not used)"
        )
        equity = (
            "-"
            if wr.equity_largest is None or wr.equity_smallest is None
            else f"[{wr.equity_smallest:.6f}, {wr.equity_largest:.6f}]"
        )
        typer.echo(
            f"    window range {wr.node} bp [{wr.node_smallest * 1e4:.2f}, "
            f"{wr.node_largest * 1e4:.2f}]; equity log return {equity}"
        )
        typer.echo(f"    {ratios}")
        typer.echo(f"    captured share by node {_fmt(g.captured_share, '.4f')}")
    t0 = parameters.as_of
    o = t0.overnight
    typer.echo(
        f"as of {t0.as_of}: nodes {_fmt(t0.node_values, '.5f')}; r_on {o.r_on:.6f} "
        f"(median of {len(o.fixings)} fixings {o.fixing_dates[0]}..{o.fixing_dates[-1]}), "
        f"r_cc {o.r_cc:.6f}, as-of fixing {o.sensitivity_fixing:.6f}"
    )
    typer.echo(
        f"  short spread {t0.short_spread:.6f}, swap DV01 {t0.swap_dv01_per_bp:.6f} per bp "
        f"(synthetic long spread {parameters.swap_spread.long_spread})"
    )
    typer.echo("split sample:")
    for sp in diagnostics.split_sample:
        out = sp.coverage_on_test_half
        typer.echo(
            f"  fit {sp.fit_start}..{sp.fit_end}, test {sp.test_start}..{sp.test_end}: "
            f"nu {sp.nu:.3f}, LR on fit half {sp.rules_on_fit_half.lr_statistic:.2f}, "
            f"coverage on test half {out.coverage_outcome}"
        )
        _table(sp.gaussian)
        _table(sp.student_t)
    typer.echo("sd ratios (empirical / model):")
    for q in diagnostics.sd_ratios:
        typer.echo(f"  {q.series:19} h={q.horizon_days:2d} n={q.n_blocks:4d} ratio {q.ratio:.4f}")
    typer.echo("excess kurtosis (empirical, Student-t model, truncated mixing):")
    for k in diagnostics.kurtosis:
        model = (
            k.student_t_model if isinstance(k.student_t_model, str) else f"{k.student_t_model:.3f}"
        )
        typer.echo(
            f"  {k.series:19} h={k.horizon_days:2d} n={k.n_blocks:4d} {k.empirical:8.3f} "
            f"{model} truncated {k.student_t_truncated_model:.3f}"
        )
    typer.echo("simulated paths: negative node; one-day move beyond the window range:")
    for pr in diagnostics.paths:
        equity = (
            "-"
            if pr.equity is None
            else f"{pr.equity.paths_beyond:6d} ({pr.equity.share_beyond:.6f})"
        )
        typer.echo(
            f"  {pr.regime:15} {pr.distribution:9} nu {pr.nu:7.3f} negative "
            f"{pr.paths_negative:6d}/{pr.n_paths} ({pr.share_negative:.6f}); equity {equity}; "
            f"{pr.node.component} {pr.node.paths_beyond:6d} ({pr.node.share_beyond:.6f}); "
            f"either {pr.paths_beyond_any:6d} ({pr.share_beyond_any:.6f})"
        )


if __name__ == "__main__":
    app()
