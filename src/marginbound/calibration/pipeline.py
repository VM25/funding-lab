"""End-to-end calibration from the validated model sample to the parameter file.

Inputs are the aligned model sample and the processed SOFR extract written by the data
pipeline; both are verified against the SHA-256 recorded in the data manifest before use.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

from marginbound.calibration.asof import (
    SPREAD_LONG_FROM_YEARS,
    SPREAD_SHORT_TO_YEARS,
    SWAP_SPREAD_LONG,
    AsOfState,
    as_of_state,
)
from marginbound.calibration.backtest import (
    COVERAGE_LEVELS,
    MC_SUMS,
    Distribution,
    SimulatedQuantiles,
    simulate_t_sum_quantiles,
)
from marginbound.calibration.covariance import (
    Regime,
    RegimeWindow,
    innovation_covariance,
    innovation_matrix,
    regime_windows,
)
from marginbound.calibration.diagnostics import (
    KURTOSIS_HORIZONS_DAYS,
    SD_RATIO_HORIZONS_DAYS,
    empirical_excess_kurtosis,
    model_excess_kurtosis,
    negative_node_share,
    sd_ratio,
)
from marginbound.calibration.factors import (
    NODE_MATURITIES_YEARS,
    FactorModel,
    FloatArray,
    fit_factors,
    project,
)
from marginbound.calibration.parameters import (
    AsOfParameters,
    CoverageRuleSummary,
    DistributionParameters,
    InputChecksum,
    LikelihoodRatioSummary,
    ParameterFile,
    RegimeCovariance,
    Regimes,
    SampleDescriptor,
    SourceNote,
    SwapSpreadAssumption,
)
from marginbound.calibration.records import (
    Diagnostics,
    FactorRecord,
    KurtosisRecord,
    MeanRecord,
    MonteCarloRecord,
    NegativeNodeRecord,
    RegimeRecord,
    RuleOutcome,
    SdRatioRecord,
    SplitSampleRecord,
    StudentTRecord,
    candidate_record,
)
from marginbound.calibration.selection import (
    Selection,
    SeriesInput,
    candidate_table,
    coverage_rule,
    coverage_tests,
    likelihood_ratio_rule,
    select_distribution,
)
from marginbound.calibration.series import BookSeries, empirical_series, model_weights
from marginbound.calibration.student_t import StudentTFit, fit_student_t
from marginbound.data.manifest import Manifest, read_manifest, sha256_file
from marginbound.data.sample import EQUITY_COLUMN, NODE_COLUMNS
from marginbound.data.sources import MODEL_WINDOW, SOURCES

DEFAULT_ROOT_SEED: Final = 20251231
TRADING_DAYS_PER_YEAR: Final = 252.0
BP2: Final = 1e8
BP: Final = 1e4
PROFILE_RECORD_STRIDE: Final = 10
"""Every tenth grid point of the profile likelihood is recorded."""
INPUT_OUTPUTS: Final = ("model_sample", "sofr", "treasury_zero", "treasury_bills")
MANIFEST_NAME: Final = "manifest.json"


class CalibrationError(Exception):
    """Raised when the calibration inputs are missing or fail verification."""


@dataclass(frozen=True, slots=True)
class CalibrationInputs:
    """Verified inputs."""

    changes: pl.DataFrame
    sofr: pl.DataFrame
    manifest: Manifest


def load_inputs(data_dir: Path) -> CalibrationInputs:
    """Read the model sample and SOFR extract after checking their manifest checksums.

    Raises:
        CalibrationError: If the manifest lacks a record, a file is missing, or a
            checksum differs from the manifest.
    """
    manifest = read_manifest(data_dir / MANIFEST_NAME)
    frames: dict[str, pl.DataFrame] = {}
    for name in ("model_sample", "sofr"):
        record = manifest.outputs.get(name)
        if record is None:
            raise CalibrationError(f"manifest has no output record {name!r}")
        path = data_dir / record.path
        if not path.is_file():
            raise CalibrationError(f"input not found: {path}")
        actual = sha256_file(path)
        if actual != record.sha256:
            raise CalibrationError(
                f"checksum mismatch for {path}: {actual} != manifest {record.sha256}"
            )
        frames[name] = pl.read_parquet(path)
    return CalibrationInputs(changes=frames["model_sample"], sofr=frames["sofr"], manifest=manifest)


@dataclass(frozen=True, slots=True)
class SampleArrays:
    """Arrays of one estimation sample."""

    dates: list[date]
    node_changes: FloatArray
    equity: FloatArray

    def slice(self, start: int, stop: int) -> "SampleArrays":
        """Rows ``start`` to ``stop``."""
        return SampleArrays(
            dates=self.dates[start:stop],
            node_changes=self.node_changes[start:stop],
            equity=self.equity[start:stop],
        )


def sample_arrays(changes: pl.DataFrame) -> SampleArrays:
    """Node changes (decimals) and equity log returns from the model sample."""
    ordered = changes.sort("date")
    nodes = ordered.select([f"d_{c}" for c in NODE_COLUMNS]).to_numpy().astype(np.float64)
    equity = ordered.get_column(EQUITY_COLUMN).to_numpy().astype(np.float64)
    return SampleArrays(
        dates=ordered.get_column("date").to_list(), node_changes=nodes, equity=equity
    )


@dataclass(frozen=True, slots=True)
class SampleFit:
    """Factors, covariance and Student-t fit of one sample."""

    factors: FactorModel
    x: FloatArray
    sigma: FloatArray
    smallest_eigenvalue: float
    t_fit: StudentTFit


def fit_sample(sample: SampleArrays) -> SampleFit:
    """Fit loadings, innovation covariance and degrees of freedom on ``sample``."""
    model = fit_factors(sample.node_changes)
    x = innovation_matrix(project(sample.node_changes, model.loadings), sample.equity)
    sigma, smallest = innovation_covariance(x)
    return SampleFit(
        factors=model, x=x, sigma=sigma, smallest_eigenvalue=smallest, t_fit=fit_student_t(x, sigma)
    )


def series_inputs(
    sample: SampleArrays, loadings: FloatArray, sigma: FloatArray, dv01: float
) -> dict[str, SeriesInput]:
    """Empirical test series on ``sample`` with model standard deviations from ``sigma``."""
    out: dict[str, SeriesInput] = {}
    for series in BookSeries:
        values = empirical_series(series, sample.node_changes, sample.equity, dv01)
        w = model_weights(series, loadings, dv01)
        out[series.value] = SeriesInput(values=values, daily_sd=float(np.sqrt(w @ sigma @ w)))
    return out


def simulate(nu: float, root_seed: int, label: str, n_sums: int) -> SimulatedQuantiles:
    """Five-day unit-variance Student-t sum quantiles for the coverage levels."""
    return simulate_t_sum_quantiles(
        nu, 5, COVERAGE_LEVELS, root_seed, f"backtest.student_t.h5.{label}", n_sums=n_sums
    )


def _rule_outcome(selection: Selection) -> RuleOutcome:
    lr = selection.primary
    return RuleOutcome(
        lr_statistic=lr.statistic,
        lr_p_value=lr.p_value,
        lr_critical_value=lr.critical_value,
        lr_selected=lr.selected.value,
        coverage_outcome=selection.coverage.outcome.value,
        coverage_selected=selection.coverage.selected.value,
        coverage_limitation=selection.coverage.limitation,
    )


def _regime_covariance(fit: SampleFit, window: RegimeWindow) -> tuple[FloatArray, float]:
    return innovation_covariance(fit.x[window.start_index : window.stop_index])


def _matrix(m: FloatArray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in m)


def _vector(v: FloatArray) -> tuple[float, ...]:
    return tuple(float(a) for a in v)


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Parameter file and diagnostics."""

    parameters: ParameterFile
    diagnostics: Diagnostics


def _split_sample(
    sample: SampleArrays,
    dv01: float,
    fit_range: tuple[int, int],
    test_range: tuple[int, int],
    root_seed: int,
    label: str,
    n_sums: int,
) -> tuple[SplitSampleRecord, MonteCarloRecord]:
    fit_part = sample.slice(*fit_range)
    test_part = sample.slice(*test_range)
    fit = fit_sample(fit_part)
    sim = simulate(fit.t_fit.nu, root_seed, label, n_sums)
    test_series = series_inputs(test_part, fit.factors.loadings, fit.sigma, dv01)
    fit_series = series_inputs(fit_part, fit.factors.loadings, fit.sigma, dv01)
    in_fit = select_distribution(fit.t_fit, fit_series, {5: sim})
    gaussian = candidate_table(
        Distribution.GAUSSIAN, coverage_tests(Distribution.GAUSSIAN, test_series, None)
    )
    student_t = candidate_table(
        Distribution.STUDENT_T,
        coverage_tests(Distribution.STUDENT_T, test_series, fit.t_fit.nu, {5: sim}),
    )
    decision = coverage_rule(gaussian, student_t)
    lr = likelihood_ratio_rule(fit.t_fit)
    record = SplitSampleRecord(
        fit_start=fit_part.dates[0],
        fit_end=fit_part.dates[-1],
        test_start=test_part.dates[0],
        test_end=test_part.dates[-1],
        nu=fit.t_fit.nu,
        rules_on_fit_half=_rule_outcome(in_fit),
        coverage_on_test_half=RuleOutcome(
            lr_statistic=lr.statistic,
            lr_p_value=lr.p_value,
            lr_critical_value=lr.critical_value,
            lr_selected=lr.selected.value,
            coverage_outcome=decision.outcome.value,
            coverage_selected=decision.selected.value,
            coverage_limitation=decision.limitation,
        ),
        gaussian=candidate_record(gaussian),
        student_t=candidate_record(student_t),
    )
    return record, _mc_record(label, sim)


def _mc_record(label: str, sim: SimulatedQuantiles) -> MonteCarloRecord:
    return MonteCarloRecord(
        sample=label,
        nu=sim.nu,
        horizon_days=sim.horizon,
        n_sums=sim.n_sums,
        stream=f"backtest.student_t.h5.{label}",
        levels=sim.levels,
        unit_variance_quantiles=_vector(sim.quantiles),
        standard_errors=_vector(sim.standard_errors),
    )


def _checksums(manifest: Manifest) -> dict[str, InputChecksum]:
    out: dict[str, InputChecksum] = {}
    for sid, record in manifest.sources.items():
        out[f"source.{sid}"] = InputChecksum(path=record.raw_file, sha256=record.sha256)
    for name in INPUT_OUTPUTS:
        output = manifest.outputs.get(name)
        if output is None:
            raise CalibrationError(f"manifest has no output record {name!r}")
        out[f"output.{name}"] = InputChecksum(path=output.path, sha256=output.sha256)
    return out


def _regime_record(
    window: RegimeWindow,
    sigma: FloatArray,
    full_sigma: FloatArray,
    weights: Mapping[str, FloatArray],
) -> RegimeRecord:
    sd = np.sqrt(np.diag(sigma))
    full_sd = np.sqrt(np.diag(full_sigma))
    w_m = weights[BookSeries.MARGIN_OUTFLOW.value]
    w_r = weights[BookSeries.REPO_COLLATERAL.value]
    return RegimeRecord(
        regime=window.regime.value,
        start=window.start,
        end=window.end,
        n_obs=window.stop_index - window.start_index,
        margin_outflow_variance=window.series_variance,
        margin_outflow_sd_ratio=float(np.sqrt((w_m @ sigma @ w_m) / (w_m @ full_sigma @ w_m))),
        repo_collateral_sd_ratio=float(np.sqrt((w_r @ sigma @ w_r) / (w_r @ full_sigma @ w_r))),
        component_sd=_vector(sd),
        component_sd_ratio=_vector(sd / full_sd),
        annualised_equity_volatility=float(np.sqrt(TRADING_DAYS_PER_YEAR * sigma[-1, -1])),
    )


def run_calibration(
    inputs: CalibrationInputs, root_seed: int = DEFAULT_ROOT_SEED, n_sums: int = MC_SUMS
) -> CalibrationResult:
    """Run the full calibration and diagnostics."""
    sample = sample_arrays(inputs.changes)
    state: AsOfState = as_of_state(inputs.changes, inputs.sofr)
    dv01 = state.dv01_per_bp
    fit = fit_sample(sample)
    loadings = fit.factors.loadings
    sim_full = simulate(fit.t_fit.nu, root_seed, "full", n_sums)
    series = series_inputs(sample, loadings, fit.sigma, dv01)
    selection = select_distribution(fit.t_fit, series, {5: sim_full})
    weights = {s.value: model_weights(s, loadings, dv01) for s in BookSeries}

    windows = regime_windows(series[BookSeries.MARGIN_OUTFLOW.value].values, sample.dates)
    regime_sigmas: dict[Regime, tuple[FloatArray, float]] = {}
    for window in windows:
        regime_sigmas[window.regime] = (
            (fit.sigma, fit.smallest_eigenvalue)
            if window.regime is Regime.FULL
            else _regime_covariance(fit, window)
        )

    def regime_cov(window: RegimeWindow) -> RegimeCovariance:
        sigma, smallest = regime_sigmas[window.regime]
        return RegimeCovariance(
            start=window.start,
            end=window.end,
            n_obs=window.stop_index - window.start_index,
            sigma=_matrix(sigma),
            smallest_eigenvalue=smallest,
        )

    full_w, stressed_w, calm_w = windows
    regimes = Regimes(
        full=regime_cov(full_w), stressed=regime_cov(stressed_w), calm=regime_cov(calm_w)
    )

    n = len(sample.dates)
    half = n // 2
    split_first, mc_first = _split_sample(
        sample, dv01, (0, half), (half, n), root_seed, "first_half", n_sums
    )
    split_second, mc_second = _split_sample(
        sample, dv01, (half, n), (0, half), root_seed, "second_half", n_sums
    )

    nu = fit.t_fit.nu
    sd_ratios = tuple(
        SdRatioRecord(
            series=name,
            horizon_days=r.horizon,
            n_blocks=r.n_blocks,
            empirical_sd=r.empirical_sd,
            model_sd=r.model_sd,
            ratio=r.ratio,
        )
        for name, data in series.items()
        for r in (sd_ratio(data.values, data.daily_sd, h) for h in SD_RATIO_HORIZONS_DAYS)
    )
    kurtosis: list[KurtosisRecord] = []
    for name, data in series.items():
        for h in KURTOSIS_HORIZONS_DAYS:
            blocks, value = empirical_excess_kurtosis(data.values, h)
            kurtosis.append(
                KurtosisRecord(
                    series=name,
                    horizon_days=h,
                    n_blocks=blocks,
                    empirical=value,
                    gaussian_model=0.0,
                    student_t_model=model_excess_kurtosis(Distribution.STUDENT_T, nu, h),
                )
            )
    negative: list[NegativeNodeRecord] = []
    for window in windows:
        sigma, _ = regime_sigmas[window.regime]
        for dist in Distribution:
            share = negative_node_share(state.node_values, loadings, sigma, dist, nu, root_seed)
            negative.append(
                NegativeNodeRecord(
                    regime=window.regime.value,
                    distribution=dist.value,
                    n_paths=share.n_paths,
                    horizon_days=share.horizon_days,
                    paths_negative=share.paths_negative,
                    share=share.share,
                    upper_bound_95=share.upper_bound,
                )
            )

    mean_x = fit.x.mean(axis=0)
    se_x = fit.x.std(axis=0, ddof=1) / np.sqrt(n)
    model = fit.factors
    t_fit = fit.t_fit
    diagnostics = Diagnostics(
        root_seed=root_seed,
        factors=FactorRecord(
            eigenvalues_bp2=_vector(model.eigenvalues * BP2),
            explained_variance=_vector(model.explained_variance),
            cumulative_explained_variance=float(np.sum(model.explained_variance)),
            loadings_bp=_matrix(loadings * BP),
            node_variance_bp2=_vector(model.node_variance * BP2),
            residual_variance_bp2=_vector(model.residual_variance * BP2),
            residual_share=_vector(model.residual_share),
        ),
        student_t=StudentTRecord(
            nu=t_fit.nu,
            at_bound=t_fit.at_bound,
            log_likelihood=t_fit.log_likelihood,
            gaussian_log_likelihood=t_fit.gaussian_log_likelihood,
            gain=t_fit.gain,
            profile_grid=_vector(t_fit.grid[::PROFILE_RECORD_STRIDE]),
            profile_log_likelihood=_vector(t_fit.profile[::PROFILE_RECORD_STRIDE]),
        ),
        selection=_rule_outcome(selection),
        gaussian=candidate_record(selection.gaussian_table),
        student_t_coverage=candidate_record(selection.student_t_table),
        monte_carlo=(_mc_record("full", sim_full), mc_first, mc_second),
        regimes=tuple(
            _regime_record(w, regime_sigmas[w.regime][0], fit.sigma, weights) for w in windows
        ),
        split_sample=(split_first, split_second),
        sd_ratios=sd_ratios,
        kurtosis=tuple(kurtosis),
        negative_nodes=tuple(negative),
        means=MeanRecord(
            innovations=_vector(mean_x),
            innovation_t_statistics=_vector(mean_x / se_x),
            margin_outflow=float(series[BookSeries.MARGIN_OUTFLOW.value].values.mean()),
            repo_collateral=float(series[BookSeries.REPO_COLLATERAL.value].values.mean()),
        ),
        daily_model_sd={name: data.daily_sd for name, data in series.items()},
    )

    gaps = inputs.changes.get_column("gap_days").max()
    if not isinstance(gaps, int):
        raise CalibrationError("model sample has no gap column values")
    primary = selection.primary
    parameters = ParameterFile(
        sample=SampleDescriptor(
            window_start=MODEL_WINDOW.start,
            window_end=MODEL_WINDOW.end,
            first_change_date=sample.dates[0],
            last_change_date=sample.dates[-1],
            n_changes=n,
            max_gap_days=gaps,
        ),
        input_checksums=_checksums(inputs.manifest),
        node_maturities_years=NODE_MATURITIES_YEARS,
        loadings=_matrix(loadings),
        explained_variance=_vector(model.explained_variance),
        regimes=regimes,
        distribution=DistributionParameters(
            selected=selection.selected.value,
            nu=t_fit.nu,
            nu_at_bound=t_fit.at_bound,
            log_likelihood_gain=t_fit.gain,
            primary_rule=LikelihoodRatioSummary(
                statistic=primary.statistic,
                p_value=primary.p_value,
                critical_value=primary.critical_value,
                gaussian_rejected=primary.gaussian_rejected,
            ),
            coverage_rule=CoverageRuleSummary(
                outcome=selection.coverage.outcome.value,
                selected=selection.coverage.selected.value,
                limitation=selection.coverage.limitation,
            ),
        ),
        as_of=AsOfParameters(
            as_of=state.as_of,
            node_values=_vector(state.node_values),
            sofr_fixing=state.sofr_fixing,
            short_spread=state.swap_spread_short,
            swap_discount_factors=_vector(state.swap_discount_factors),
            swap_dv01_per_bp=dv01,
        ),
        swap_spread=SwapSpreadAssumption(
            long_spread=SWAP_SPREAD_LONG,
            long_from_years=SPREAD_LONG_FROM_YEARS,
            short_to_years=SPREAD_SHORT_TO_YEARS,
            description=(
                "Synthetic SOFR-minus-Treasury zero spread: constant for maturities of one "
                "year and more, set at the short end so the 0.25-year SOFR zero rate equals "
                "the overnight fixing, linear in between. Not an observed swap curve."
            ),
        ),
        equity_parameter_basis="estimate",
        sources={
            s.id.value: SourceNote(provider=s.provider, citation=s.citation, notice=s.notice)
            for s in SOURCES
        },
    )
    return CalibrationResult(parameters=parameters, diagnostics=diagnostics)
