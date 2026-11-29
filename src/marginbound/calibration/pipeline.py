"""End-to-end calibration from validated data to the parameter file.

Two equity sources are supported:

* ``estimate``: the aligned model sample (Treasury nodes and the equity log return) and
  the SOFR extract. The equity entries of every regime covariance are sample estimates.
* ``synthetic``: the committed Treasury zero, bill and SOFR extracts only. Node changes
  are taken on the dates on which every node is observed; the degrees of freedom and the
  selection rules use the three rate factors; regime windows use rate-only series; the
  equity entries come from the declared assumptions.

Every input is verified against the SHA-256 recorded in the data manifest before use.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

import numpy as np
import polars as pl

from marginbound.calibration.asof import (
    OVERNIGHT_FIXINGS,
    SPREAD_LONG_FROM_YEARS,
    SPREAD_SHORT_TO_YEARS,
    SWAP_SPREAD_LONG,
    AsOfState,
    as_of_state,
)
from marginbound.calibration.assumptions import (
    EquityAssumptions,
    synthetic_innovation_covariance,
)
from marginbound.calibration.backtest import (
    COVERAGE_LEVELS,
    MC_SUMS,
    Distribution,
    SimulatedQuantiles,
    simulate_t_sum_quantiles,
)
from marginbound.calibration.covariance import (
    REGIME_WINDOW,
    NodeResiduals,
    Regime,
    RegimeWindow,
    WindowRule,
    check_positive_definite,
    full_window,
    innovation_covariance,
    innovation_matrix,
    node_residuals,
    select_window,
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
    sample_covariance,
)
from marginbound.calibration.parameters import (
    INNOVATION_COMPONENTS,
    AsOfParameters,
    CoverageRuleSummary,
    DistributionParameters,
    EquityBlock,
    EquitySensitivity,
    InputChecksum,
    LikelihoodRatioSummary,
    OvernightParameters,
    ParameterFile,
    RegimeParameters,
    Regimes,
    RegimeWindowSpec,
    SampleDescriptor,
    SourceTerms,
    SwapSpreadAssumption,
)
from marginbound.calibration.records import (
    Diagnostics,
    FactorRecord,
    KurtosisRecord,
    MeanRecord,
    MonteCarloRecord,
    NegativeNodeRecord,
    NodeVarianceRecord,
    OvernightRecord,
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
from marginbound.calibration.student_t import NU_MAX, NU_MIN, StudentTFit, fit_student_t
from marginbound.data.manifest import Manifest, SourceRecord, read_manifest, sha256_file
from marginbound.data.sample import BILL_NODES, EQUITY_COLUMN, NODE_COLUMNS, ZERO_NODES
from marginbound.data.sources import MODEL_WINDOW, DateWindow, SourceId

DEFAULT_ROOT_SEED: Final = 20251231
TRADING_DAYS_PER_YEAR: Final = 252.0
BP2: Final = 1e8
BP: Final = 1e4
MANIFEST_NAME: Final = "manifest.json"
FACTOR_COMPONENTS: Final = INNOVATION_COMPONENTS[:3]
PROFILE_FINE_UNTIL: Final = 10.0
"""The profile likelihood is recorded every 0.1 up to this ``nu`` and every 1.0 beyond."""


class CalibrationError(Exception):
    """Raised when the calibration inputs are missing, fail verification or are
    inconsistent."""


class EquitySource(StrEnum):
    """Origin of the equity block."""

    ESTIMATE = "estimate"
    SYNTHETIC = "synthetic"


ESTIMATE_OUTPUTS: Final = ("model_sample", "sofr", "treasury_zero", "treasury_bills")
SYNTHETIC_OUTPUTS: Final = ("treasury_zero", "treasury_bills", "sofr")
ESTIMATE_SOURCES: Final = tuple(SourceId)
SYNTHETIC_SOURCES: Final = (SourceId.FED_GSW, SourceId.FED_H15_BILLS, SourceId.NYFED_SOFR)
ESTIMATE_SERIES: Final = (BookSeries.MARGIN_OUTFLOW, BookSeries.REPO_COLLATERAL)
SYNTHETIC_SERIES: Final = (BookSeries.SWAP_MARGIN_OUTFLOW, BookSeries.REPO_COLLATERAL)


@dataclass(frozen=True, slots=True)
class CalibrationInputs:
    """Verified inputs.

    Attributes:
        equity_source: Origin of the equity block.
        changes: One row per change date: ``date``, ``gap_days``, the node levels and
            the ``d_<node>`` changes, plus ``equity_log_return`` for an estimate.
        sofr: Frame ``date, rate`` of SOFR fixings, decimals.
        manifest: Data manifest.
        outputs: Names of the manifest outputs read.
    """

    equity_source: EquitySource
    changes: pl.DataFrame
    sofr: pl.DataFrame
    manifest: Manifest
    outputs: tuple[str, ...]


def _verified(data_dir: Path, manifest: Manifest, name: str) -> pl.DataFrame:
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
    return pl.read_parquet(path)


def rate_only_changes(
    zero: pl.DataFrame, bills: pl.DataFrame, window: DateWindow = MODEL_WINDOW
) -> pl.DataFrame:
    """Node changes between consecutive dates in ``window`` on which every node is
    observed. No value is filled or interpolated.

    Raises:
        CalibrationError: If fewer than two such dates exist.
    """
    levels = (
        zero.select("date", *ZERO_NODES)
        .join(bills.select("date", *BILL_NODES), on="date", how="inner")
        .filter(pl.col("date").is_between(window.start, window.end, closed="both"))
        .drop_nulls()
        .sort("date")
        .select("date", *NODE_COLUMNS)
    )
    if levels.height < 2:
        raise CalibrationError("fewer than two dates with every node observed")
    return (
        levels.with_columns(
            pl.col("date").shift(1).alias("prev_date"),
            *[(pl.col(c) - pl.col(c).shift(1)).alias(f"d_{c}") for c in NODE_COLUMNS],
        )
        .slice(1)
        .with_columns((pl.col("date") - pl.col("prev_date")).dt.total_days().alias("gap_days"))
    )


def load_inputs(
    data_dir: Path, equity_source: EquitySource = EquitySource.ESTIMATE
) -> CalibrationInputs:
    """Read and verify the inputs of ``equity_source``.

    The estimate path reads the model sample; the synthetic path reads only the
    committed rate extracts and needs no equity file.

    Raises:
        CalibrationError: If the manifest lacks a record, a file is missing, or a
            checksum differs from the manifest.
    """
    manifest = read_manifest(data_dir / MANIFEST_NAME)
    sofr = _verified(data_dir, manifest, "sofr")
    outputs: tuple[str, ...]
    if equity_source is EquitySource.ESTIMATE:
        changes = _verified(data_dir, manifest, "model_sample")
        outputs = ESTIMATE_OUTPUTS
    else:
        changes = rate_only_changes(
            _verified(data_dir, manifest, "treasury_zero"),
            _verified(data_dir, manifest, "treasury_bills"),
        )
        outputs = SYNTHETIC_OUTPUTS
    return CalibrationInputs(
        equity_source=equity_source,
        changes=changes,
        sofr=sofr,
        manifest=manifest,
        outputs=outputs,
    )


@dataclass(frozen=True, slots=True)
class SampleArrays:
    """Arrays of one estimation sample.

    Attributes:
        dates: Change dates.
        node_changes: Node changes, shape (observations, nodes), decimals.
        equity: Equity log return per observation, or ``None`` without equity.
    """

    dates: list[date]
    node_changes: FloatArray
    equity: FloatArray | None

    def slice(self, start: int, stop: int) -> "SampleArrays":
        """Rows ``start`` to ``stop``."""
        return SampleArrays(
            dates=self.dates[start:stop],
            node_changes=self.node_changes[start:stop],
            equity=None if self.equity is None else self.equity[start:stop],
        )


def sample_arrays(changes: pl.DataFrame, with_equity: bool) -> SampleArrays:
    """Node changes (decimals) and, if requested, equity log returns."""
    ordered = changes.sort("date")
    nodes = ordered.select([f"d_{c}" for c in NODE_COLUMNS]).to_numpy().astype(np.float64)
    equity = (
        ordered.get_column(EQUITY_COLUMN).to_numpy().astype(np.float64) if with_equity else None
    )
    return SampleArrays(
        dates=ordered.get_column("date").to_list(), node_changes=nodes, equity=equity
    )


@dataclass(frozen=True, slots=True)
class SampleFit:
    """Factors, covariance and Student-t fit of one sample.

    ``x`` and ``sigma`` cover ``(f1, f2, f3, e)`` with equity and ``(f1, f2, f3)``
    without it.
    """

    factors: FactorModel
    f: FloatArray
    x: FloatArray
    sigma: FloatArray
    smallest_eigenvalue: float
    t_fit: StudentTFit


def fit_sample(sample: SampleArrays) -> SampleFit:
    """Fit loadings, innovation covariance and degrees of freedom on ``sample``."""
    model = fit_factors(sample.node_changes)
    f = project(sample.node_changes, model.loadings)
    x = f if sample.equity is None else innovation_matrix(f, sample.equity)
    sigma, smallest = innovation_covariance(x)
    return SampleFit(
        factors=model,
        f=f,
        x=x,
        sigma=sigma,
        smallest_eigenvalue=smallest,
        t_fit=fit_student_t(x, sigma),
    )


def series_inputs(
    sample: SampleArrays,
    loadings: FloatArray,
    sigma: FloatArray,
    dv01: float,
    series: tuple[BookSeries, ...],
) -> dict[str, SeriesInput]:
    """Empirical test series on ``sample`` with model standard deviations from ``sigma``."""
    include_equity = sample.equity is not None
    out: dict[str, SeriesInput] = {}
    for s in series:
        values = empirical_series(s, sample.node_changes, sample.equity, dv01)
        w = model_weights(s, loadings, dv01, include_equity)
        out[s.value] = SeriesInput(values=values, daily_sd=float(np.sqrt(w @ sigma @ w)))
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
    series: tuple[BookSeries, ...],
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
    test_series = series_inputs(test_part, fit.factors.loadings, fit.sigma, dv01, series)
    fit_series = series_inputs(fit_part, fit.factors.loadings, fit.sigma, dv01, series)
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


def _checksums(
    manifest: Manifest, sources: tuple[SourceId, ...], outputs: tuple[str, ...]
) -> dict[str, InputChecksum]:
    out: dict[str, InputChecksum] = {}
    for sid in sources:
        record = _source_record(manifest, sid)
        out[f"source.{sid.value}"] = InputChecksum(path=record.raw_file, sha256=record.sha256)
    for name in outputs:
        output = manifest.outputs.get(name)
        if output is None:
            raise CalibrationError(f"manifest has no output record {name!r}")
        out[f"output.{name}"] = InputChecksum(path=output.path, sha256=output.sha256)
    return out


def _source_record(manifest: Manifest, sid: SourceId) -> SourceRecord:
    record = manifest.sources.get(sid.value)
    if record is None:
        raise CalibrationError(f"manifest has no source record {sid.value!r}")
    return record


def source_terms(manifest: Manifest, sources: tuple[SourceId, ...]) -> dict[str, SourceTerms]:
    """Provenance and terms of ``sources`` copied from the manifest.

    Raises:
        CalibrationError: If a source record is missing or has no stated terms.
    """
    out: dict[str, SourceTerms] = {}
    for sid in sources:
        r = _source_record(manifest, sid)
        if r.raw_redistributable is None or r.derived_publishable is None or not r.terms_basis:
            raise CalibrationError(f"manifest source {sid.value!r} has no stated terms")
        out[sid.value] = SourceTerms(
            provider=r.provider,
            raw_file=r.raw_file,
            sha256=r.sha256,
            retrieval_date=r.retrieved_utc.date(),
            raw_redistributable=r.raw_redistributable,
            derived_publishable=r.derived_publishable,
            terms_basis=r.terms_basis,
            citation=r.citation,
            notice=r.notice,
        )
    return out


def equity_citation(record: SourceRecord) -> str:
    """Citation carried by every parameter derived from the equity return file."""
    return (
        "Equity parameters estimated from the daily market return (Mkt-RF plus RF). "
        f"Source: {record.citation} "
        f"File {Path(record.raw_file).name} downloaded {record.retrieved_utc.date()}, "
        f"SHA-256 {record.sha256}. "
        "Only derived statistics are published; the source data are not redistributed."
    )


def _window_note(window: RegimeWindow, equity_source: EquitySource) -> str:
    if window.rule is WindowRule.FULL_SAMPLE:
        if window.regime is Regime.EQUITY_STRESSED:
            return (
                "No equity return series: rate block and node residuals of the full sample; "
                "equity volatility scaled by the declared multiplier."
            )
        return "Full sample."
    size = "largest" if window.rule is WindowRule.LARGEST_VARIANCE else "smallest"
    text = (
        f"Contiguous {window.n_obs}-observation window of {size} sample variance of "
        f"{window.selecting_series}; loadings held at their full-sample values."
    )
    if equity_source is EquitySource.SYNTHETIC:
        text += " Equity entries from the declared assumptions."
    return text


def regime_windows(
    sample: SampleArrays,
    series: Mapping[str, SeriesInput],
    equity_source: EquitySource,
    window: int = REGIME_WINDOW,
) -> tuple[RegimeWindow, ...]:
    """Full, equity-stressed, rate-stressed and calm windows.

    With an equity series the equity-stressed window has the largest equity variance;
    without one it is the full sample. The rate-stressed window has the largest variance
    of the repo-pool value change; the calm window the smallest variance of the margin
    outflow (its rate leg without equity).
    """
    dates = sample.dates
    full = full_window(dates)
    if sample.equity is not None:
        equity_stressed = select_window(
            Regime.EQUITY_STRESSED,
            WindowRule.LARGEST_VARIANCE,
            EQUITY_COLUMN,
            sample.equity,
            dates,
            window,
        )
    else:
        equity_stressed = RegimeWindow(
            regime=Regime.EQUITY_STRESSED,
            rule=WindowRule.FULL_SAMPLE,
            selecting_series=None,
            start_index=full.start_index,
            stop_index=full.stop_index,
            start=full.start,
            end=full.end,
            series_variance=None,
        )
    calm_series = (
        BookSeries.MARGIN_OUTFLOW
        if equity_source is EquitySource.ESTIMATE
        else BookSeries.SWAP_MARGIN_OUTFLOW
    )
    rate_stressed = select_window(
        Regime.RATE_STRESSED,
        WindowRule.LARGEST_VARIANCE,
        BookSeries.REPO_COLLATERAL.value,
        series[BookSeries.REPO_COLLATERAL.value].values,
        dates,
        window,
    )
    calm = select_window(
        Regime.CALM,
        WindowRule.SMALLEST_VARIANCE,
        calm_series.value,
        series[calm_series.value].values,
        dates,
        window,
    )
    return full, equity_stressed, rate_stressed, calm


@dataclass(frozen=True, slots=True)
class RegimeEstimate:
    """Covariance and node residuals of one regime."""

    window: RegimeWindow
    sigma: FloatArray
    smallest_eigenvalue: float
    residuals: NodeResiduals
    multiplier: float | None


def estimate_regime(
    window: RegimeWindow,
    sample: SampleArrays,
    fit: SampleFit,
    assumptions: EquityAssumptions | None,
) -> RegimeEstimate:
    """Covariance and residual variances of ``window`` with the full-sample loadings.

    Raises:
        CalibrationError: If the synthetic path has no assumptions.
    """
    rows = slice(window.start_index, window.stop_index)
    factor_cov = sample_covariance(fit.f[rows])
    factor_cov = 0.5 * (factor_cov + factor_cov.T)
    if sample.equity is not None:
        sigma, smallest = innovation_covariance(fit.x[rows])
        multiplier = None
    else:
        if assumptions is None:
            raise CalibrationError("the synthetic equity source needs equity assumptions")
        sigma = synthetic_innovation_covariance(factor_cov, assumptions, window.regime.value)
        smallest = check_positive_definite(sigma)
        multiplier = assumptions.multiplier(window.regime.value)
    residuals = node_residuals(sample.node_changes[rows], fit.factors.loadings, sigma[:3, :3])
    return RegimeEstimate(
        window=window,
        sigma=sigma,
        smallest_eigenvalue=smallest,
        residuals=residuals,
        multiplier=multiplier,
    )


def _sd_ratios(
    estimate: RegimeEstimate,
    sample: SampleArrays,
    fit: SampleFit,
    series: Mapping[str, SeriesInput],
) -> dict[str, float]:
    rows = slice(estimate.window.start_index, estimate.window.stop_index)
    out: dict[str, float] = {}
    for k, name in enumerate(FACTOR_COMPONENTS):
        out[name] = float(np.std(fit.f[rows, k], ddof=1) / np.std(fit.f[:, k], ddof=1))
    if sample.equity is not None:
        out[EQUITY_COLUMN] = float(
            np.std(sample.equity[rows], ddof=1) / np.std(sample.equity, ddof=1)
        )
    elif estimate.multiplier is not None:
        out[EQUITY_COLUMN] = estimate.multiplier
    for name, data in series.items():
        out[name] = float(np.std(data.values[rows], ddof=1) / np.std(data.values, ddof=1))
    return out


def _regime_record(
    estimate: RegimeEstimate,
    sample: SampleArrays,
    fit: SampleFit,
    series: Mapping[str, SeriesInput],
    equity_source: EquitySource,
) -> RegimeRecord:
    w = estimate.window
    r = estimate.residuals
    return RegimeRecord(
        regime=w.regime.value,
        rule=w.rule.value,
        selecting_series=w.selecting_series,
        selecting_series_variance=w.series_variance,
        start=w.start,
        end=w.end,
        n_obs=w.n_obs,
        sd_ratio=_sd_ratios(estimate, sample, fit, series),
        annualised_equity_volatility=_annual_vol(estimate.sigma),
        equity_basis=_basis(equity_source),
        nodes=NodeVarianceRecord(
            node_variance_bp2=_vector(r.node_variance * BP2),
            factor_variance_bp2=_vector(r.factor_variance * BP2),
            residual_variance_bp2=_vector(r.residual_variance * BP2),
            captured_share=_vector(r.captured_share),
            floored=r.floored,
        ),
    )


def _annual_vol(sigma: FloatArray) -> float:
    return float(np.sqrt(TRADING_DAYS_PER_YEAR * sigma[3, 3]))


def _correlations(sigma: FloatArray) -> tuple[float, float, float]:
    sd = np.sqrt(np.diag(sigma))
    c = sigma[:3, 3] / (sd[:3] * sd[3])
    return float(c[0]), float(c[1]), float(c[2])


def _basis(equity_source: EquitySource) -> Literal["estimate", "assumption"]:
    return "estimate" if equity_source is EquitySource.ESTIMATE else "assumption"


def _profile_indices(grid: FloatArray) -> list[int]:
    fine = 10
    coarse = 100
    return [
        i
        for i, nu in enumerate(grid)
        if (i % fine == 0 and nu <= PROFILE_FINE_UNTIL) or i % coarse == 0 or i == len(grid) - 1
    ]


def _equity_block(
    estimates: tuple[RegimeEstimate, ...],
    equity_source: EquitySource,
    manifest: Manifest,
    assumptions: EquityAssumptions | None,
) -> EquityBlock:
    vols = {e.window.regime.value: _annual_vol(e.sigma) for e in estimates}
    corrs = {e.window.regime.value: _correlations(e.sigma) for e in estimates}
    if equity_source is EquitySource.ESTIMATE:
        record = _source_record(manifest, SourceId.FRENCH_DAILY_FACTORS)
        return EquityBlock(
            basis="estimate",
            label="estimate from data",
            annual_volatility=vols,
            correlation_with_factors=corrs,
            source_id=SourceId.FRENCH_DAILY_FACTORS.value,
            download_date=record.retrieved_utc.date(),
            source_sha256=record.sha256,
            citation=equity_citation(record),
        )
    if assumptions is None:
        raise CalibrationError("the synthetic equity source needs equity assumptions")
    ranges = assumptions.sensitivity_ranges
    return EquityBlock(
        basis="assumption",
        label="synthetic assumption",
        annual_volatility=vols,
        correlation_with_factors=corrs,
        volatility_multipliers={
            e.window.regime.value: assumptions.multiplier(e.window.regime.value) for e in estimates
        },
        sensitivity=EquitySensitivity(
            annual_volatility=(ranges.annual_volatility.low, ranges.annual_volatility.high),
            correlation=(ranges.correlation.low, ranges.correlation.high),
        ),
    )


def _regime_parameters(e: RegimeEstimate, equity_source: EquitySource) -> RegimeParameters:
    w = e.window
    return RegimeParameters(
        window=RegimeWindowSpec(
            rule=w.rule.value,
            selecting_series=w.selecting_series,
            start=w.start,
            end=w.end,
            n_obs=w.n_obs,
            note=_window_note(w, equity_source),
        ),
        sigma=_matrix(e.sigma),
        smallest_eigenvalue=e.smallest_eigenvalue,
        node_residual_variance=_vector(e.residuals.residual_variance),
        equity_volatility_multiplier=e.multiplier,
    )


def _overnight(state: AsOfState) -> OvernightParameters:
    o = state.overnight
    return OvernightParameters(
        rule=(
            f"Median of the {OVERNIGHT_FIXINGS} SOFR fixings on the US bond-market business "
            "days ending at the as-of date, excluding the last business day of any year; "
            "the as-of fixing is the declared sensitivity value."
        ),
        fixing_dates=o.fixing_dates,
        fixings=o.fixings,
        r_on=o.r_on,
        r_cc=o.r_cc,
        sensitivity_fixing=state.sofr_fixing,
        sensitivity_r_cc=state.sofr_fixing_cc,
    )


def run_calibration(
    inputs: CalibrationInputs,
    root_seed: int = DEFAULT_ROOT_SEED,
    n_sums: int = MC_SUMS,
    assumptions: EquityAssumptions | None = None,
) -> CalibrationResult:
    """Run the calibration and diagnostics.

    Raises:
        CalibrationError: If the synthetic path has no assumptions, or the sample lacks
            a gap column.
    """
    equity_source = inputs.equity_source
    synthetic = equity_source is EquitySource.SYNTHETIC
    if synthetic and assumptions is None:
        raise CalibrationError("the synthetic equity source needs equity assumptions")
    test_series = SYNTHETIC_SERIES if synthetic else ESTIMATE_SERIES
    used_sources = SYNTHETIC_SOURCES if synthetic else ESTIMATE_SOURCES
    sample = sample_arrays(inputs.changes, with_equity=not synthetic)
    state = as_of_state(inputs.changes, inputs.sofr)
    dv01 = state.dv01_per_bp
    fit = fit_sample(sample)
    loadings = fit.factors.loadings
    components: tuple[str, ...] = INNOVATION_COMPONENTS if not synthetic else FACTOR_COMPONENTS
    sim_full = simulate(fit.t_fit.nu, root_seed, "full", n_sums)
    series = series_inputs(sample, loadings, fit.sigma, dv01, test_series)
    selection = select_distribution(fit.t_fit, series, {5: sim_full})

    windows = regime_windows(sample, series, equity_source)
    estimates = tuple(estimate_regime(w, sample, fit, assumptions) for w in windows)
    full_estimate = estimates[0]

    n = len(sample.dates)
    half = n // 2
    split_first, mc_first = _split_sample(
        sample, dv01, test_series, (0, half), (half, n), root_seed, "first_half", n_sums
    )
    split_second, mc_second = _split_sample(
        sample, dv01, test_series, (half, n), (0, half), root_seed, "second_half", n_sums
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
            t_kurtosis = model_excess_kurtosis(Distribution.STUDENT_T, nu, h)
            kurtosis.append(
                KurtosisRecord(
                    series=name,
                    horizon_days=h,
                    n_blocks=blocks,
                    empirical=value,
                    gaussian_model=0.0,
                    student_t_model="infinite" if t_kurtosis is None else t_kurtosis,
                )
            )
    negative: list[NegativeNodeRecord] = []
    for e in estimates:
        for dist in Distribution:
            share = negative_node_share(
                state.node_values,
                loadings,
                e.sigma,
                dist,
                nu,
                root_seed,
                residual_variance=e.residuals.residual_variance,
            )
            negative.append(
                NegativeNodeRecord(
                    regime=e.window.regime.value,
                    distribution=dist.value,
                    includes_node_residuals=True,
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
    profile_idx = _profile_indices(t_fit.grid)
    equity = _equity_block(estimates, equity_source, inputs.manifest, assumptions)
    diagnostics = Diagnostics(
        equity_basis=equity.basis,
        equity_citation=equity.citation,
        test_series=tuple(series),
        root_seed=root_seed,
        overnight=OvernightRecord(
            r_on=state.overnight.r_on,
            r_cc=state.overnight.r_cc,
            sensitivity_fixing=state.sofr_fixing,
            short_spread=state.swap_spread_short,
            swap_dv01_per_bp=dv01,
        ),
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
            nu_bounds=(NU_MIN, NU_MAX),
            components=components,
            n_obs=t_fit.n_obs,
            at_bound=t_fit.at_bound,
            log_likelihood=t_fit.log_likelihood,
            gaussian_log_likelihood=t_fit.gaussian_log_likelihood,
            gain=t_fit.gain,
            profile_grid=_vector(t_fit.grid[profile_idx]),
            profile_log_likelihood=_vector(t_fit.profile[profile_idx]),
        ),
        selection=_rule_outcome(selection),
        gaussian=candidate_record(selection.gaussian_table),
        student_t_coverage=candidate_record(selection.student_t_table),
        monte_carlo=(_mc_record("full", sim_full), mc_first, mc_second),
        regimes=tuple(_regime_record(e, sample, fit, series, equity_source) for e in estimates),
        split_sample=(split_first, split_second),
        sd_ratios=sd_ratios,
        kurtosis=tuple(kurtosis),
        negative_nodes=tuple(negative),
        means=MeanRecord(
            components=components,
            innovations=_vector(mean_x),
            innovation_t_statistics=_vector(mean_x / se_x),
            series={name: float(data.values.mean()) for name, data in series.items()},
        ),
        daily_model_sd={name: data.daily_sd for name, data in series.items()},
    )

    gaps = inputs.changes.get_column("gap_days").max()
    if not isinstance(gaps, int):
        raise CalibrationError("sample has no gap column values")
    primary = selection.primary
    by_regime = {e.window.regime: e for e in estimates}
    description = (
        "Calibrated parameters: rate factors and node residuals from Federal Reserve "
        "Treasury curve data, overnight rate from SOFR, "
        + (
            "equity block a synthetic assumption (no equity return series used)."
            if synthetic
            else "equity block estimated from the Kenneth R. French Data Library market return."
        )
    )
    parameters = ParameterFile(
        provenance="calibration",
        description=description,
        sample=SampleDescriptor(
            calendar="rates_only" if synthetic else "rates_and_equity",
            window_start=MODEL_WINDOW.start,
            window_end=MODEL_WINDOW.end,
            first_change_date=sample.dates[0],
            last_change_date=sample.dates[-1],
            n_changes=n,
            max_gap_days=gaps,
        ),
        input_checksums=_checksums(inputs.manifest, used_sources, inputs.outputs),
        node_maturities_years=NODE_MATURITIES_YEARS,
        loadings=_matrix(loadings),
        explained_variance=_vector(model.explained_variance),
        regimes=Regimes(
            full=_regime_parameters(full_estimate, equity_source),
            equity_stressed=_regime_parameters(by_regime[Regime.EQUITY_STRESSED], equity_source),
            rate_stressed=_regime_parameters(by_regime[Regime.RATE_STRESSED], equity_source),
            calm=_regime_parameters(by_regime[Regime.CALM], equity_source),
        ),
        distribution=DistributionParameters(
            selected=selection.selected.value,
            nu=t_fit.nu,
            nu_bounds=(NU_MIN, NU_MAX),
            nu_at_bound=t_fit.at_bound,
            estimated_on=components,
            log_likelihood_gain=t_fit.gain,
            likelihood_ratio_rule=LikelihoodRatioSummary(
                statistic=primary.statistic,
                p_value=primary.p_value,
                critical_value=primary.critical_value,
                gaussian_rejected=primary.gaussian_rejected,
                selected=primary.selected.value,
            ),
            coverage_rule=CoverageRuleSummary(
                outcome=selection.coverage.outcome.value,
                selected=selection.coverage.selected.value,
                limitation=selection.coverage.limitation,
                gaussian_holm_rejections=sum(selection.gaussian_table.holm_reject),
                student_t_holm_rejections=sum(selection.student_t_table.holm_reject),
            ),
        ),
        as_of=AsOfParameters(
            as_of=state.as_of,
            node_values=_vector(state.node_values),
            overnight=_overnight(state),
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
                "year and more; up to 0.25 years equal to the continuously compounded "
                "overnight rate less the 0.25-year Treasury zero rate; linear in between. "
                "Not an observed swap curve."
            ),
        ),
        equity=equity,
        sources=source_terms(inputs.manifest, used_sources),
    )
    return CalibrationResult(parameters=parameters, diagnostics=diagnostics)
