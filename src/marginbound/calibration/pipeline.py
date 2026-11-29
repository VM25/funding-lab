"""End-to-end calibration from validated data to the parameter file.

The simulated innovation vector is ``x = (dz_3m, ..., dz_10y, e)``: the eight zero-rate
changes, decimals, and the equity log return. For each covariance regime the simulation
covariance ``Omega`` is the sample covariance of ``x`` over the regime window and ``nu``
is fitted by profile likelihood of the nine-dimensional Student-t with covariance
``Omega``; the truncation of the chi-square mixing variable at ``nu`` is stored with it.
The innovation distribution is chosen by the likelihood-ratio test on the full-sample
nine-dimensional innovations; the test on the three rate factors and the equity return
is reported beside it.

Two equity sources are supported:

* ``estimate``: the aligned model sample (Treasury nodes and the equity log return) and
  the SOFR extract. The equity row and column of every ``Omega`` are sample estimates.
* ``synthetic``: the committed Treasury zero, bill and SOFR extracts only. Node changes
  are taken on the dates on which every node is observed; ``nu`` and the selection rules
  use the eight node series (three rate factors for the four-dimensional test); regime
  windows use rate-only series; the equity row and column of every ``Omega`` come from
  the declared assumptions.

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
from marginbound.calibration.assumptions import EquityAssumptions, synthetic_omega
from marginbound.calibration.backtest import (
    COVERAGE_LEVELS,
    MC_SUMS,
    Distribution,
    SimulatedQuantiles,
    simulate_t_sum_quantiles,
)
from marginbound.calibration.covariance import (
    REGIME_WINDOW,
    Regime,
    RegimeWindow,
    WindowRule,
    captured_share,
    check_positive_definite,
    full_window,
    innovation_matrix,
    sample_extremes,
    select_window,
)
from marginbound.calibration.diagnostics import (
    KURTOSIS_HORIZONS_DAYS,
    SD_RATIO_HORIZONS_DAYS,
    UPPER_BOUND_CONFIDENCE,
    BeyondCounts,
    clopper_pearson_upper,
    empirical_excess_kurtosis,
    model_excess_kurtosis,
    sd_ratio,
    simulate_path_summary,
)
from marginbound.calibration.factors import (
    NODE_MATURITIES_YEARS,
    FactorModel,
    FloatArray,
    fit_factors,
    project,
    sample_covariance,
)
from marginbound.calibration.mixing import (
    TRUNCATION_QUANTILE,
    TruncatedMixing,
    mixing_excess_kurtosis,
    truncated_mixing,
)
from marginbound.calibration.parameters import (
    EQUITY_COMPONENT,
    FACTOR_COMPONENTS,
    INNOVATION_COMPONENTS,
    NODE_COMPONENTS,
    AsOfParameters,
    CoverageRuleSummary,
    DistributionParameters,
    EquityBlock,
    EquitySensitivity,
    FactorBlock,
    InputChecksum,
    LikelihoodRatioSummary,
    MixingParameters,
    OvernightParameters,
    ParameterFile,
    RegimeParameters,
    Regimes,
    RegimeWindowSpec,
    SampleDescriptor,
    SampleExtremesBlock,
    SourceTerms,
    SwapSpreadAssumption,
)
from marginbound.calibration.records import (
    BeyondSampleRecord,
    Diagnostics,
    FactorRecord,
    KurtosisRecord,
    MeanRecord,
    MixingRecord,
    MonteCarloRecord,
    OvernightRecord,
    PathRecord,
    RegimeRecord,
    RuleOutcome,
    SdRatioRecord,
    SplitSampleRecord,
    TailFitRecord,
    candidate_record,
)
from marginbound.calibration.selection import (
    LikelihoodRatioDecision,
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
RATE_FACTORS: Final = FACTOR_COMPONENTS[:3]
REFERENCE_NODE_YEARS: Final = 5.0
"""Node whose one-day moves are compared with the sample extremes."""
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

    @property
    def x(self) -> FloatArray:
        """Observed innovations: node changes and, when observed, the equity return."""
        return innovation_matrix(self.node_changes, self.equity)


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


def _symmetric_covariance(x: FloatArray) -> FloatArray:
    cov = sample_covariance(x)
    out: FloatArray = 0.5 * (cov + cov.T)
    return out


@dataclass(frozen=True, slots=True)
class ObservedFit:
    """Sample covariance of the observed innovations and the Student-t fit on them.

    ``covariance`` covers the nine components with an equity series and the eight node
    changes without one.
    """

    covariance: FloatArray
    t_fit: StudentTFit


def fit_observed(sample: SampleArrays) -> ObservedFit:
    """Sample covariance of ``sample.x`` and ``nu`` by profile likelihood on it.

    Raises:
        CovarianceError: If the covariance is not positive definite.
    """
    x = sample.x
    cov = _symmetric_covariance(x)
    check_positive_definite(cov)
    return ObservedFit(covariance=cov, t_fit=fit_student_t(x, cov))


def series_inputs(
    sample: SampleArrays,
    omega: FloatArray,
    dv01: float,
    series: tuple[BookSeries, ...],
) -> dict[str, SeriesInput]:
    """Empirical test series on ``sample`` with model standard deviations
    ``sqrt(w' Omega w)``.

    ``omega`` may be the nine-dimensional covariance or its node block; without an equity
    series only the node block is used.
    """
    include_equity = sample.equity is not None
    n_nodes = sample.node_changes.shape[1]
    out: dict[str, SeriesInput] = {}
    for s in series:
        values = empirical_series(s, sample.node_changes, sample.equity, dv01)
        w = model_weights(s, n_nodes, dv01, include_equity)
        block = omega[: w.shape[0], : w.shape[0]]
        out[s.value] = SeriesInput(values=values, daily_sd=float(np.sqrt(w @ block @ w)))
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
    fit = fit_observed(fit_part)
    nu = fit.t_fit.nu
    sim = simulate(nu, root_seed, label, n_sums)
    test_series = series_inputs(test_part, fit.covariance, dv01, series)
    fit_series = series_inputs(fit_part, fit.covariance, dv01, series)
    in_fit = select_distribution(fit.t_fit, fit_series, {5: sim})
    gaussian = candidate_table(
        Distribution.GAUSSIAN, coverage_tests(Distribution.GAUSSIAN, test_series, None)
    )
    student_t = candidate_table(
        Distribution.STUDENT_T,
        coverage_tests(Distribution.STUDENT_T, test_series, nu, {5: sim}),
    )
    decision = coverage_rule(gaussian, student_t)
    lr = in_fit.primary
    record = SplitSampleRecord(
        fit_start=fit_part.dates[0],
        fit_end=fit_part.dates[-1],
        test_start=test_part.dates[0],
        test_end=test_part.dates[-1],
        nu=nu,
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
    synthetic = equity_source is EquitySource.SYNTHETIC
    if window.rule is WindowRule.FULL_SAMPLE:
        if window.regime is Regime.EQUITY_STRESSED:
            return (
                "No equity return series: node block and nu of the full sample; equity "
                "volatility scaled by the declared multiplier."
            )
        if synthetic:
            return (
                "Full sample. Node block of omega and nu from the eight node series; "
                "equity row and column from the declared assumptions."
            )
        return "Full sample. Omega and nu estimated on the nine series."
    size = "largest" if window.rule is WindowRule.LARGEST_VARIANCE else "smallest"
    text = (
        f"Contiguous {window.n_obs}-observation window of {size} sample variance of "
        f"{window.selecting_series}; "
    )
    if synthetic:
        return text + (
            "node block of omega and nu from the eight node series in the window; equity "
            "row and column from the declared assumptions."
        )
    return text + "omega and nu estimated on the nine series in the window."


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
    """Simulation covariance and tail parameter of one regime.

    Attributes:
        window: Estimation window.
        omega: Nine-dimensional covariance of ``(dz, e)``.
        smallest_eigenvalue: Smallest eigenvalue of ``omega``.
        t_fit: Profile-likelihood fit of ``nu`` on the window.
        mixing: Truncated mixing at the fitted ``nu``.
        multiplier: Declared equity volatility multiplier, for an assumed equity block.
    """

    window: RegimeWindow
    omega: FloatArray
    smallest_eigenvalue: float
    t_fit: StudentTFit
    mixing: TruncatedMixing
    multiplier: float | None


def estimate_regime(
    window: RegimeWindow,
    sample: SampleArrays,
    loadings: FloatArray,
    assumptions: EquityAssumptions | None,
    truncation_quantile: float = TRUNCATION_QUANTILE,
) -> RegimeEstimate:
    """``Omega``, ``nu`` and the mixing truncation of ``window``.

    With an equity series, ``Omega`` is the sample covariance of the nine series in the
    window and ``nu`` is fitted on them. Without one, the node block and ``nu`` come from
    the eight node series and the equity row and column from the assumptions.

    Raises:
        CalibrationError: If the synthetic path has no assumptions.
        CovarianceError: If ``Omega`` is not positive definite.
    """
    part = sample.slice(window.start_index, window.stop_index)
    observed = fit_observed(part)
    if sample.equity is not None:
        omega = observed.covariance
        multiplier = None
    else:
        if assumptions is None:
            raise CalibrationError("the synthetic equity source needs equity assumptions")
        omega = synthetic_omega(observed.covariance, loadings, assumptions, window.regime.value)
        multiplier = assumptions.multiplier(window.regime.value)
    smallest = check_positive_definite(omega)
    return RegimeEstimate(
        window=window,
        omega=omega,
        smallest_eigenvalue=smallest,
        t_fit=observed.t_fit,
        mixing=truncated_mixing(observed.t_fit.nu, truncation_quantile),
        multiplier=multiplier,
    )


def _projection(loadings: FloatArray) -> FloatArray:
    """``T`` such that ``(f, e) = T x``: ``(L'L)^{-1} L'`` on the nodes, one on equity."""
    n_nodes, n_factors = loadings.shape
    t = np.zeros((n_factors + 1, n_nodes + 1), dtype=np.float64)
    t[:n_factors, :n_nodes] = np.linalg.solve(loadings.T @ loadings, loadings.T)
    t[n_factors, n_nodes] = 1.0
    return t


def factor_covariance(omega: FloatArray, loadings: FloatArray) -> FloatArray:
    """4 x 4 covariance of ``(f1, f2, f3, e)`` implied by ``omega``, ``T Omega T'``."""
    t = _projection(loadings)
    cov: FloatArray = t @ omega @ t.T
    out: FloatArray = 0.5 * (cov + cov.T)
    return out


def _annual_vol(omega: FloatArray) -> float:
    return float(np.sqrt(TRADING_DAYS_PER_YEAR * omega[-1, -1]))


def _correlations(omega: FloatArray, loadings: FloatArray) -> tuple[float, float, float]:
    cov = factor_covariance(omega, loadings)
    sd = np.sqrt(np.diag(cov))
    c = cov[:3, 3] / (sd[:3] * sd[3])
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


def _tail_record(
    fit: StudentTFit, components: tuple[str, ...], lr: LikelihoodRatioDecision
) -> TailFitRecord:
    idx = _profile_indices(fit.grid)
    return TailFitRecord(
        nu=fit.nu,
        nu_bounds=(NU_MIN, NU_MAX),
        components=components,
        n_obs=fit.n_obs,
        at_bound=fit.at_bound,
        log_likelihood=fit.log_likelihood,
        gaussian_log_likelihood=fit.gaussian_log_likelihood,
        gain=fit.gain,
        lr_statistic=lr.statistic,
        lr_p_value=lr.p_value,
        lr_critical_value=lr.critical_value,
        gaussian_rejected=lr.gaussian_rejected,
        profile_grid=_vector(fit.grid[idx]),
        profile_log_likelihood=_vector(fit.profile[idx]),
    )


def _lr_summary(
    fit: StudentTFit, components: tuple[str, ...], lr: LikelihoodRatioDecision
) -> LikelihoodRatioSummary:
    return LikelihoodRatioSummary(
        components=components,
        nu=fit.nu,
        log_likelihood_gain=fit.gain,
        statistic=lr.statistic,
        p_value=lr.p_value,
        critical_value=lr.critical_value,
        gaussian_rejected=lr.gaussian_rejected,
        selected=lr.selected.value,
    )


def _mixing_record(mixing: TruncatedMixing) -> MixingRecord:
    return MixingRecord(
        truncation_quantile=mixing.truncation_quantile,
        truncation_point=mixing.truncation_point,
        scale_adjustment=mixing.scale_adjustment,
        untruncated_scale_adjustment=mixing.nu / (mixing.nu - 2.0),
        model_excess_kurtosis=mixing_excess_kurtosis(mixing),
    )


def _sd_ratios(
    estimate: RegimeEstimate, full: RegimeEstimate, series: Mapping[str, SeriesInput]
) -> dict[str, float]:
    rows = slice(estimate.window.start_index, estimate.window.stop_index)
    ratio = np.sqrt(np.diag(estimate.omega) / np.diag(full.omega))
    out = {name: float(r) for name, r in zip(INNOVATION_COMPONENTS, ratio, strict=True)}
    if estimate.multiplier is not None:
        out[EQUITY_COMPONENT] = estimate.multiplier
    for name, data in series.items():
        out[name] = float(np.std(data.values[rows], ddof=1) / np.std(data.values, ddof=1))
    return out


def _regime_record(
    estimate: RegimeEstimate,
    full: RegimeEstimate,
    sample: SampleArrays,
    loadings: FloatArray,
    series: Mapping[str, SeriesInput],
    equity_source: EquitySource,
    components: tuple[str, ...],
) -> RegimeRecord:
    w = estimate.window
    rows = slice(w.start_index, w.stop_index)
    n_nodes = len(NODE_COMPONENTS)
    return RegimeRecord(
        regime=w.regime.value,
        rule=w.rule.value,
        selecting_series=w.selecting_series,
        selecting_series_variance=w.series_variance,
        start=w.start,
        end=w.end,
        n_obs=w.n_obs,
        smallest_eigenvalue=estimate.smallest_eigenvalue,
        tail=_tail_record(estimate.t_fit, components, likelihood_ratio_rule(estimate.t_fit)),
        mixing=_mixing_record(estimate.mixing),
        sd_ratio=_sd_ratios(estimate, full, series),
        annualised_equity_volatility=_annual_vol(estimate.omega),
        equity_basis=_basis(equity_source),
        node_sd_bp=_vector(np.sqrt(np.diag(estimate.omega)[:n_nodes]) * BP),
        captured_share=_vector(captured_share(sample.node_changes[rows], loadings)),
    )


def _equity_block(
    estimates: tuple[RegimeEstimate, ...],
    loadings: FloatArray,
    equity_source: EquitySource,
    manifest: Manifest,
    assumptions: EquityAssumptions | None,
) -> EquityBlock:
    vols = {e.window.regime.value: _annual_vol(e.omega) for e in estimates}
    corrs = {e.window.regime.value: _correlations(e.omega, loadings) for e in estimates}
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


def _regime_parameters(
    e: RegimeEstimate, equity_source: EquitySource, components: tuple[str, ...]
) -> RegimeParameters:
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
        omega=_matrix(e.omega),
        smallest_eigenvalue=e.smallest_eigenvalue,
        nu=e.t_fit.nu,
        nu_at_bound=e.t_fit.at_bound,
        nu_estimated_on=components,
        mixing=MixingParameters(
            truncation_quantile=e.mixing.truncation_quantile,
            truncation_point=e.mixing.truncation_point,
            scale_adjustment=e.mixing.scale_adjustment,
        ),
        annual_equity_volatility=_annual_vol(e.omega),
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


def _beyond_record(component: str, counts: BeyondCounts, n_paths: int) -> BeyondSampleRecord:
    return BeyondSampleRecord(
        component=component,
        sample_largest=counts.largest,
        sample_smallest=counts.smallest,
        paths_above=counts.above,
        paths_below=counts.below,
        paths_beyond=counts.beyond,
        share_beyond=counts.beyond / n_paths,
        upper_bound_95=clopper_pearson_upper(counts.beyond, n_paths, UPPER_BOUND_CONFIDENCE),
    )


def path_records(
    estimates: tuple[RegimeEstimate, ...],
    node_values: FloatArray,
    extremes: SampleExtremesBlock,
    root_seed: int,
) -> tuple[PathRecord, ...]:
    """Negative-node and beyond-sample counts per regime and distribution."""
    ref = NODE_MATURITIES_YEARS.index(REFERENCE_NODE_YEARS)
    node_bounds = (extremes.node_smallest[ref], extremes.node_largest[ref])
    equity_bounds = (
        None
        if extremes.equity_largest is None or extremes.equity_smallest is None
        else (extremes.equity_smallest, extremes.equity_largest)
    )
    out: list[PathRecord] = []
    for e in estimates:
        for dist in Distribution:
            summary = simulate_path_summary(
                node_values,
                e.omega,
                dist,
                e.mixing,
                root_seed,
                ref,
                node_bounds,
                equity_bounds,
            )
            n = summary.n_paths
            out.append(
                PathRecord(
                    regime=e.window.regime.value,
                    distribution=dist.value,
                    nu=e.mixing.nu,
                    n_paths=n,
                    horizon_days=summary.horizon_days,
                    paths_negative=summary.paths_negative,
                    share_negative=summary.paths_negative / n,
                    upper_bound_95_negative=clopper_pearson_upper(
                        summary.paths_negative, n, UPPER_BOUND_CONFIDENCE
                    ),
                    equity=None
                    if summary.equity is None
                    else _beyond_record(EQUITY_COMPONENT, summary.equity, n),
                    node=_beyond_record(NODE_COMPONENTS[ref], summary.node, n),
                )
            )
    return tuple(out)


def factor_block(model: FactorModel, full_omega: FloatArray, loadings: FloatArray) -> FactorBlock:
    """Loadings, explained variance, captured share by node and the full-sample 4 x 4
    covariance of the factors and the equity return."""
    cov = factor_covariance(full_omega, loadings)
    return FactorBlock(
        loadings=_matrix(loadings),
        explained_variance=_vector(model.explained_variance),
        captured_share=_vector(1.0 - model.residual_share),
        covariance=_matrix(cov),
        smallest_eigenvalue=check_positive_definite(cov),
    )


def extremes_block(sample: SampleArrays) -> SampleExtremesBlock:
    """Full-sample largest and smallest one-day changes."""
    ext = sample_extremes(sample.x)
    n_nodes = len(NODE_COMPONENTS)
    observed = sample.equity is not None
    return SampleExtremesBlock(
        node_largest=_vector(ext.largest[:n_nodes]),
        node_smallest=_vector(ext.smallest[:n_nodes]),
        equity_largest=float(ext.largest[n_nodes]) if observed else None,
        equity_smallest=float(ext.smallest[n_nodes]) if observed else None,
    )


def run_calibration(
    inputs: CalibrationInputs,
    root_seed: int = DEFAULT_ROOT_SEED,
    n_sums: int = MC_SUMS,
    assumptions: EquityAssumptions | None = None,
    truncation_quantile: float = TRUNCATION_QUANTILE,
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
    components: tuple[str, ...] = NODE_COMPONENTS if synthetic else INNOVATION_COMPONENTS
    components_4d: tuple[str, ...] = RATE_FACTORS if synthetic else FACTOR_COMPONENTS
    sample = sample_arrays(inputs.changes, with_equity=not synthetic)
    state = as_of_state(inputs.changes, inputs.sofr)
    dv01 = state.dv01_per_bp
    model = fit_factors(sample.node_changes)
    loadings = model.loadings
    n = len(sample.dates)

    full = estimate_regime(
        full_window(sample.dates), sample, loadings, assumptions, truncation_quantile
    )
    series = series_inputs(sample, full.omega, dv01, test_series)
    sim_full = simulate(full.t_fit.nu, root_seed, "full", n_sums)
    selection = select_distribution(full.t_fit, series, {5: sim_full})

    f = project(sample.node_changes, loadings)
    x4 = f if sample.equity is None else np.column_stack([f, sample.equity])
    fit4 = fit_student_t(x4, _symmetric_covariance(x4))
    lr4 = likelihood_ratio_rule(fit4)

    regime_list = regime_windows(sample, series, equity_source)
    estimates = (
        full,
        *(
            estimate_regime(w, sample, loadings, assumptions, truncation_quantile)
            for w in regime_list[1:]
        ),
    )
    by_regime = {e.window.regime: e for e in estimates}

    half = n // 2
    split_first, mc_first = _split_sample(
        sample, dv01, test_series, (0, half), (half, n), root_seed, "first_half", n_sums
    )
    split_second, mc_second = _split_sample(
        sample, dv01, test_series, (half, n), (0, half), root_seed, "second_half", n_sums
    )

    nu = full.t_fit.nu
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
                    student_t_truncated_model=mixing_excess_kurtosis(full.mixing, h),
                )
            )

    extremes = extremes_block(sample)
    paths = path_records(estimates, state.node_values, extremes, root_seed)

    x = sample.x
    mean_x = x.mean(axis=0)
    se_x = x.std(axis=0, ddof=1) / np.sqrt(n)
    equity = _equity_block(estimates, loadings, equity_source, inputs.manifest, assumptions)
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
        likelihood_ratio=_tail_record(full.t_fit, components, selection.primary),
        likelihood_ratio_four_dimensional=_tail_record(fit4, components_4d, lr4),
        selection=_rule_outcome(selection),
        gaussian=candidate_record(selection.gaussian_table),
        student_t_coverage=candidate_record(selection.student_t_table),
        monte_carlo=(_mc_record("full", sim_full), mc_first, mc_second),
        regimes=tuple(
            _regime_record(e, full, sample, loadings, series, equity_source, components)
            for e in estimates
        ),
        split_sample=(split_first, split_second),
        sd_ratios=sd_ratios,
        kurtosis=tuple(kurtosis),
        paths=paths,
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
    description = (
        "Calibrated parameters: nine-dimensional simulation covariance and tail parameter "
        "per regime; zero-rate block from Federal Reserve Treasury curve data, overnight "
        "rate from SOFR, "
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
        regimes=Regimes(
            full=_regime_parameters(full, equity_source, components),
            equity_stressed=_regime_parameters(
                by_regime[Regime.EQUITY_STRESSED], equity_source, components
            ),
            rate_stressed=_regime_parameters(
                by_regime[Regime.RATE_STRESSED], equity_source, components
            ),
            calm=_regime_parameters(by_regime[Regime.CALM], equity_source, components),
        ),
        factors=factor_block(model, full.omega, loadings),
        sample_extremes=extremes,
        distribution=DistributionParameters(
            selected=selection.selected.value,
            nu_bounds=(NU_MIN, NU_MAX),
            likelihood_ratio_rule=_lr_summary(full.t_fit, components, primary),
            likelihood_ratio_four_dimensional=_lr_summary(fit4, components_4d, lr4),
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
