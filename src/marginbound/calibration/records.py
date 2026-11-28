"""Schema of the calibration diagnostics file.

Monetary quantities are in currency units; variances of node changes are in basis
points squared; loadings in basis points per unit factor.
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
    """Coverage tests of one candidate."""

    distribution: DistributionName
    rows: tuple[CoverageRow, ...]
    any_rejected: bool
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


class StudentTRecord(_Model):
    """Profile-likelihood fit."""

    nu: Finite
    at_bound: bool
    log_likelihood: Finite
    gaussian_log_likelihood: Finite
    gain: Finite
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


class RegimeRecord(_Model):
    """Volatility of one regime against the full sample."""

    regime: Literal["full", "stressed", "calm"]
    start: date
    end: date
    n_obs: int
    margin_outflow_variance: Finite
    margin_outflow_sd_ratio: Finite
    repo_collateral_sd_ratio: Finite
    component_sd: tuple[Finite, ...]
    component_sd_ratio: tuple[Finite, ...]
    annualised_equity_volatility: Finite


class SdRatioRecord(_Model):
    """Empirical against model standard deviation of multi-day sums, full-sample Sigma."""

    series: str
    horizon_days: int
    n_blocks: int
    empirical_sd: Finite
    model_sd: Finite
    ratio: Finite


class KurtosisRecord(_Model):
    """Excess kurtosis of non-overlapping sums."""

    series: str
    horizon_days: int
    n_blocks: int
    empirical: Finite
    gaussian_model: Finite
    student_t_model: Finite | None


class NegativeNodeRecord(_Model):
    """Simulated paths with any negative zero-rate node."""

    regime: Literal["full", "stressed", "calm"]
    distribution: DistributionName
    n_paths: int
    horizon_days: int
    paths_negative: int
    share: Finite
    upper_bound_95: Finite


class SplitSampleRecord(_Model):
    """Fit on one half of the sample, coverage tests on the other."""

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

    innovations: tuple[Finite, ...]
    innovation_t_statistics: tuple[Finite, ...]
    margin_outflow: Finite
    repo_collateral: Finite


class Diagnostics(_Model):
    """Calibration diagnostics."""

    schema_version: Literal[1] = 1
    root_seed: int
    factors: FactorRecord
    student_t: StudentTRecord
    selection: RuleOutcome
    gaussian: CandidateRecord
    student_t_coverage: CandidateRecord
    monte_carlo: tuple[MonteCarloRecord, ...]
    regimes: tuple[RegimeRecord, ...]
    split_sample: tuple[SplitSampleRecord, ...]
    sd_ratios: tuple[SdRatioRecord, ...]
    kurtosis: tuple[KurtosisRecord, ...]
    negative_nodes: tuple[NegativeNodeRecord, ...]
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
