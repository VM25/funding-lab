"""Schema of the calibration diagnostics file.

Monetary quantities are in currency units; variances of node changes are in basis
points squared and standard deviations in basis points; loadings in basis points per
unit factor. The file holds summary statistics only; no daily observation of any input
series is recorded.
"""

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from marginbound.calibration.backtest import CoverageTest
from marginbound.calibration.selection import CandidateTable

Finite = Annotated[float, Field(allow_inf_nan=False)]
DistributionName = Literal["gaussian", "student_t"]
AdequacyOutcome = Literal["adequate", "limitation"]
RegimeName = Literal["full", "equity_stressed", "rate_stressed", "calm"]


class DiagnosticsFileError(ValueError):
    """Raised when a diagnostics file cannot be read or does not satisfy the schema."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class CoverageRow(_Model):
    """One coverage test."""

    series: str
    horizon_days: int
    level: Finite
    tail: Literal["lower", "upper"]
    n_obs: int
    expected_rate: Finite
    expected_exceedances: Finite
    exceedances: int
    model_quantile: Finite
    mc_standard_error: Finite | None
    kupiec_statistic: Finite
    kupiec_p_value: Finite
    binomial_p_value: Finite
    holm_adjusted_p_value: Finite
    holm_reject: bool


class CandidateRecord(_Model):
    """Coverage tests of one candidate; the Holm correction uses the exact binomial
    p-values, and the asymptotic Kupiec p-values are recorded beside them."""

    distribution: DistributionName
    holm_p_value_basis: Literal["binomial_exact"] = "binomial_exact"
    rows: tuple[CoverageRow, ...]
    any_rejected: bool
    holm_rejections: int
    max_statistic: Finite


def coverage_row(test: CoverageTest, adjusted: float, reject: bool) -> CoverageRow:
    """Record of one coverage test with its Holm outcome."""
    r = test.result
    return CoverageRow(
        series=test.series,
        horizon_days=test.horizon,
        level=test.level,
        tail=test.tail.value,
        n_obs=r.n_obs,
        expected_rate=r.expected_rate,
        expected_exceedances=r.n_obs * r.expected_rate,
        exceedances=r.exceedances,
        model_quantile=test.model_quantile,
        mc_standard_error=test.mc_standard_error,
        kupiec_statistic=r.statistic,
        kupiec_p_value=r.p_value,
        binomial_p_value=r.binomial_p_value,
        holm_adjusted_p_value=adjusted,
        holm_reject=reject,
    )


def candidate_record(table: CandidateTable) -> CandidateRecord:
    """Record of a candidate table."""
    return CandidateRecord(
        distribution=table.distribution.value,
        rows=tuple(
            coverage_row(t, a, r)
            for t, a, r in zip(table.tests, table.holm_adjusted, table.holm_reject, strict=True)
        ),
        any_rejected=table.any_rejected,
        holm_rejections=sum(table.holm_reject),
        max_statistic=table.max_statistic,
    )


class RuleOutcome(_Model):
    """Outcome of both selection rules on one sample."""

    lr_statistic: Finite
    lr_p_value: Finite
    lr_critical_value: Finite
    lr_selected: DistributionName
    coverage_outcome: Literal["gaussian_not_rejected", "student_t_not_rejected", "both_rejected"]
    coverage_selected: DistributionName
    coverage_limitation: bool


class TailFitRecord(_Model):
    """Profile-likelihood fit of ``nu`` with the likelihood-ratio test of the Gaussian;
    the profile is recorded on a thinned grid."""

    nu: Finite
    nu_bounds: tuple[Finite, Finite]
    components: tuple[str, ...]
    n_obs: int
    at_bound: bool
    log_likelihood: Finite
    gaussian_log_likelihood: Finite
    gain: Finite
    lr_statistic: Finite
    lr_p_value: Finite
    lr_critical_value: Finite
    gaussian_rejected: bool
    profile_grid: tuple[Finite, ...]
    profile_log_likelihood: tuple[Finite, ...]


class FactorRecord(_Model):
    """Principal-component diagnostics."""

    eigenvalues_bp2: tuple[Finite, ...]
    explained_variance: tuple[Finite, ...]
    cumulative_explained_variance: Finite
    loadings_bp: tuple[tuple[Finite, ...], ...]
    node_variance_bp2: tuple[Finite, ...]
    residual_variance_bp2: tuple[Finite, ...]
    residual_share: tuple[Finite, ...]


class MixingRecord(_Model):
    """Truncated mixing variable at the shared ``nu``.

    ``model_excess_kurtosis`` is the one-day excess kurtosis of any linear combination
    of the innovations under the truncated mixing, finite for every ``nu``.
    """

    truncation_quantile: Finite
    truncation_point: Finite
    scale_adjustment: Finite
    untruncated_scale_adjustment: Finite
    model_excess_kurtosis: Finite


class IntervalRecord(_Model):
    """Likelihood-based confidence interval of ``nu``; an end flagged at the bound is the
    end of the search interval, where the profile is still above the threshold."""

    confidence: Finite
    log_likelihood_drop: Finite
    lower: Finite
    upper: Finite
    lower_at_bound: bool
    upper_at_bound: bool


class ExposureTailRecord(_Model):
    """Fit of the shared ``nu`` on the full-sample exposure series, with their sample
    covariance (currency units squared), the likelihood interval and the truncated
    mixing at ``nu``."""

    fit: TailFitRecord
    covariance: tuple[tuple[Finite, ...], ...]
    interval: IntervalRecord
    mixing: MixingRecord


class WindowRangeRecord(_Model):
    """Largest and smallest one-day equity log return and reference-node change over a
    regime window; equity entries are ``None`` without an equity return series."""

    node: str
    node_largest: Finite
    node_smallest: Finite
    equity_largest: Finite | None
    equity_smallest: Finite | None


class RegimeRecord(_Model):
    """Window and covariance of one regime.

    ``window_likelihood_ratio`` is the likelihood-ratio test of the Gaussian on the
    window's simulated innovations, with ``nu`` fitted on the window; that ``nu`` is
    reported only and does not enter the simulation, which uses the shared ``nu``.

    ``sd_ratio`` is the sample standard deviation in the window over that of the full
    sample, for each innovation component and each test series; for an assumed equity
    block the equity entry is the declared multiplier. ``captured_share`` is the share of
    each node's window variance reproduced by the three factors with the full-sample
    loadings; it may exceed one. The simulation uses ``omega`` and reproduces every node
    variance regardless.
    """

    regime: RegimeName
    rule: Literal["full_sample", "largest_variance", "smallest_variance"]
    selecting_series: str | None
    selecting_series_variance: Finite | None
    start: date
    end: date
    n_obs: int
    smallest_eigenvalue: Finite
    window_likelihood_ratio: TailFitRecord
    window_range: WindowRangeRecord
    sd_ratio: dict[str, Finite]
    annualised_equity_volatility: Finite
    equity_basis: Literal["estimate", "assumption"]
    node_sd_bp: tuple[Finite, ...]
    captured_share: tuple[Finite, ...]


class SdRatioRecord(_Model):
    """Empirical against model standard deviation of non-overlapping multi-day sums,
    model from the full-sample ``omega``."""

    series: str
    horizon_days: int
    n_blocks: int
    empirical_sd: Finite
    model_sd: Finite
    ratio: Finite


class KurtosisRecord(_Model):
    """Excess kurtosis of non-overlapping sums: empirical, Gaussian, untruncated
    Student-t (``infinite`` when ``nu <= 4``) and Student-t with the truncated mixing,
    all at the shared ``nu``."""

    series: str
    horizon_days: int
    n_blocks: int
    empirical: Finite
    gaussian_model: Finite
    student_t_model: Finite | Literal["infinite"]
    student_t_truncated_model: Finite


class BeyondSampleRecord(_Model):
    """Simulated paths with a one-day move of one component outside its range over the
    regime window."""

    component: str
    window_largest: Finite
    window_smallest: Finite
    paths_above: int
    paths_below: int
    paths_beyond: int
    share_beyond: Finite
    upper_bound_95: Finite


class PathRecord(_Model):
    """Simulated 30-day paths of one regime and distribution, with the regime's
    ``omega`` and the shared ``nu`` and truncated mixing; ``equity`` is ``None`` without
    an equity return series. ``paths_beyond_any`` counts paths with some day on which
    the equity innovation or the reference-node change lies outside the window range."""

    regime: RegimeName
    distribution: DistributionName
    nu: Finite
    n_paths: int
    horizon_days: int
    paths_negative: int
    share_negative: Finite
    upper_bound_95_negative: Finite
    equity: BeyondSampleRecord | None
    node: BeyondSampleRecord
    paths_beyond_any: int
    share_beyond_any: Finite
    upper_bound_95_beyond_any: Finite


class SplitSampleRecord(_Model):
    """Fit on one half of the sample, coverage tests on the other; ``nu`` is fitted on
    the exposure series of the fit half."""

    fit_start: date
    fit_end: date
    test_start: date
    test_end: date
    nu: Finite
    rules_on_fit_half: RuleOutcome
    coverage_on_test_half: RuleOutcome
    gaussian: CandidateRecord
    student_t: CandidateRecord


class MonteCarloRecord(_Model):
    """Simulation of multi-day Student-t quantiles."""

    sample: str
    nu: Finite
    horizon_days: int
    n_sums: int
    stream: str
    levels: tuple[Finite, ...]
    unit_variance_quantiles: tuple[Finite, ...]
    standard_errors: tuple[Finite, ...]


class MeanRecord(_Model):
    """Sample means, against the zero-mean model."""

    components: tuple[str, ...]
    innovations: tuple[Finite, ...]
    innovation_t_statistics: tuple[Finite, ...]
    series: dict[str, Finite]


class OvernightRecord(_Model):
    """Overnight rate and the swap sensitivity on the resulting curve."""

    r_on: Finite
    r_cc: Finite
    sensitivity_fixing: Finite
    short_spread: Finite
    swap_dv01_per_bp: Finite


class AdequacyRecord(_Model):
    """Coverage tests of the Student-t at one ``nu``; a Holm rejection is recorded as a
    limitation."""

    nu: Finite
    components: tuple[str, ...]
    outcome: AdequacyOutcome
    coverage: CandidateRecord


def adequacy_outcome(table: CandidateTable) -> AdequacyOutcome:
    """``adequate`` when Holm rejects no test of ``table``, ``limitation`` otherwise."""
    return "limitation" if table.any_rejected else "adequate"


class Diagnostics(_Model):
    """Calibration diagnostics.

    ``student_t_coverage`` and ``adequacy`` hold the coverage tests at the shared
    ``nu``; ``rejected_alternative`` those at the nine-series likelihood value of ``nu``.
    """

    schema_version: Literal[4] = 4
    equity_basis: Literal["estimate", "assumption"]
    equity_citation: str | None
    test_series: tuple[str, ...]
    root_seed: int
    overnight: OvernightRecord
    factors: FactorRecord
    likelihood_ratio: TailFitRecord
    likelihood_ratio_four_dimensional: TailFitRecord
    tail: ExposureTailRecord
    adequacy: AdequacyRecord
    rejected_alternative: AdequacyRecord
    selection: RuleOutcome
    gaussian: CandidateRecord
    student_t_coverage: CandidateRecord
    monte_carlo: tuple[MonteCarloRecord, ...]
    regimes: tuple[RegimeRecord, ...]
    split_sample: tuple[SplitSampleRecord, ...]
    sd_ratios: tuple[SdRatioRecord, ...]
    kurtosis: tuple[KurtosisRecord, ...]
    paths: tuple[PathRecord, ...]
    means: MeanRecord
    daily_model_sd: dict[str, Finite]


def diagnostics_json(diagnostics: Diagnostics) -> str:
    """Deterministic indented JSON with a trailing newline."""
    payload = diagnostics.model_dump(mode="json")
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_diagnostics(path: Path, diagnostics: Diagnostics) -> None:
    """Write ``diagnostics`` to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(diagnostics_json(diagnostics), encoding="utf-8")


def read_diagnostics(path: Path) -> Diagnostics:
    """Read and validate a diagnostics file.

    Raises:
        DiagnosticsFileError: If the file is missing or invalid.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise DiagnosticsFileError(f"diagnostics file not found: {path}") from exc
    try:
        return Diagnostics.model_validate_json(text)
    except ValidationError as exc:
        raise DiagnosticsFileError(f"invalid diagnostics file {path}: {exc}") from exc
