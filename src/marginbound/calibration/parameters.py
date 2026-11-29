"""Schema of the calibrated parameter file.

Units: rates, spreads and their changes are decimals per annum; loadings are the decimal
change of a node per unit factor; the covariance is of daily innovations
``x = (f1, f2, f3, e)`` with dimensionless factors and the equity log return ``e``;
residual variances are of daily node changes, decimal^2; monetary sensitivities are in
currency units. SOFR fixings are ACT/360 simple rates; ``r_cc`` is continuously
compounded ACT/365.
"""

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SCHEMA_VERSION: Literal[2] = 2
INNOVATION_COMPONENTS: tuple[str, ...] = ("f1", "f2", "f3", "equity_log_return")
REGIME_NAMES: tuple[str, ...] = ("full", "equity_stressed", "rate_stressed", "calm")
N_FACTORS = 3

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Finite = Annotated[float, Field(allow_inf_nan=False)]
NonNegative = Annotated[float, Field(allow_inf_nan=False, ge=0.0)]
DistributionName = Literal["gaussian", "student_t"]
SyntheticLabel = Literal["synthetic assumption"]


class ParameterFileError(ValueError):
    """Raised when a parameter file cannot be read or does not satisfy the schema."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class SampleDescriptor(_Model):
    """Estimation sample.

    Attributes:
        calendar: ``rates_and_equity`` when a date needs every node and the equity
            return, ``rates_only`` when it needs every node.
        window_start: First date of the model window.
        window_end: Last date of the model window.
        first_change_date: Date of the first observed change.
        last_change_date: Date of the last observed change.
        n_changes: Number of observed changes.
        max_gap_days: Largest calendar gap between consecutive model dates.
    """

    calendar: Literal["rates_and_equity", "rates_only"]
    window_start: date
    window_end: date
    first_change_date: date
    last_change_date: date
    n_changes: int = Field(ge=2)
    max_gap_days: int = Field(ge=1)


class InputChecksum(_Model):
    """SHA-256 of an input file as recorded in the data manifest."""

    path: str
    sha256: Sha256


class RegimeWindowSpec(_Model):
    """Observation window of a regime.

    Attributes:
        rule: ``full_sample``, ``largest_variance`` or ``smallest_variance``.
        selecting_series: Series whose variance selects the window, or ``None``.
        start: Date of the first observation in the window.
        end: Date of the last observation in the window.
        n_obs: Observations in the window.
        note: Statement of how the window enters the regime.
    """

    rule: Literal["full_sample", "largest_variance", "smallest_variance"]
    selecting_series: str | None
    start: date
    end: date
    n_obs: int = Field(ge=2)
    note: str


class RegimeParameters(_Model):
    """Innovation covariance and node residual variances of one regime.

    Attributes:
        window: Window of the rate block (and, when estimated, of the equity block).
        sigma: 4 x 4 covariance in the order of ``INNOVATION_COMPONENTS``.
        smallest_eigenvalue: Smallest eigenvalue of ``sigma``.
        node_residual_variance: Variance of the independent normal residual of each node,
            decimal^2, in the order of the node maturities.
        equity_volatility_multiplier: Declared multiplier of the annual equity volatility,
            present only when the equity block is an assumption.
    """

    window: RegimeWindowSpec
    sigma: tuple[tuple[Finite, ...], ...]
    smallest_eigenvalue: Finite = Field(gt=0.0)
    node_residual_variance: tuple[NonNegative, ...]
    equity_volatility_multiplier: Finite | None = None

    @model_validator(mode="after")
    def _square_symmetric(self) -> Self:
        size = len(INNOVATION_COMPONENTS)
        if len(self.sigma) != size or any(len(row) != size for row in self.sigma):
            raise ValueError(f"sigma must be {size} x {size}")
        for i in range(size):
            for j in range(i):
                if self.sigma[i][j] != self.sigma[j][i]:
                    raise ValueError("sigma must be symmetric")
        return self


class Regimes(_Model):
    """The four covariance regimes."""

    full: RegimeParameters
    equity_stressed: RegimeParameters
    rate_stressed: RegimeParameters
    calm: RegimeParameters

    def by_name(self) -> dict[str, RegimeParameters]:
        """Regimes keyed by name, in the order of ``REGIME_NAMES``."""
        return {
            "full": self.full,
            "equity_stressed": self.equity_stressed,
            "rate_stressed": self.rate_stressed,
            "calm": self.calm,
        }


class SwapSpreadAssumption(_Model):
    """Synthetic SOFR-minus-Treasury zero spread used for SOFR discounting."""

    synthetic: Literal[True] = True
    label: SyntheticLabel = "synthetic assumption"
    long_spread: Finite
    long_from_years: Finite
    short_to_years: Finite
    description: str


class OvernightParameters(_Model):
    """Overnight rate.

    Attributes:
        rule: Statement of how ``r_on`` is set.
        fixing_dates: Dates of the fixings in the median.
        fixings: SOFR fixings on those dates, ACT/360 decimals.
        r_on: Median fixing, ACT/360 decimal.
        r_cc: ``365 ln(1 + r_on / 360)``.
        sensitivity_fixing: As-of SOFR fixing, the declared sensitivity value of ``r_on``.
        sensitivity_r_cc: Continuously compounded equivalent of ``sensitivity_fixing``.
    """

    rule: str
    fixing_dates: tuple[date, ...]
    fixings: tuple[Finite, ...]
    r_on: Finite
    r_cc: Finite
    sensitivity_fixing: Finite
    sensitivity_r_cc: Finite

    @model_validator(mode="after")
    def _lengths(self) -> Self:
        if len(self.fixing_dates) != len(self.fixings) or not self.fixings:
            raise ValueError("fixing dates and fixings must be non-empty and of equal length")
        return self


class AsOfParameters(_Model):
    """State at the as-of date.

    Attributes:
        as_of: Valuation date.
        node_values: Zero rate at each node, decimals.
        overnight: Overnight rate.
        short_spread: ``r_cc - z(0.25)``, the synthetic spread up to the short bound.
        swap_discount_factors: SOFR discount factors at 1 to 5 years.
        swap_dv01_per_bp: Pay-fixed swap sensitivity, currency units per basis point.
    """

    as_of: date
    node_values: tuple[Finite, ...]
    overnight: OvernightParameters
    short_spread: Finite
    swap_discount_factors: tuple[Finite, ...]
    swap_dv01_per_bp: Finite = Field(gt=0.0)


class LikelihoodRatioSummary(_Model):
    """Outcome of the likelihood-ratio rule."""

    statistic: Finite = Field(ge=0.0)
    p_value: Finite = Field(ge=0.0, le=1.0)
    critical_value: Finite
    gaussian_rejected: bool
    selected: DistributionName


class CoverageRuleSummary(_Model):
    """Outcome of the coverage rule (Holm correction on exact binomial p-values)."""

    outcome: Literal["gaussian_not_rejected", "student_t_not_rejected", "both_rejected"]
    selected: DistributionName
    limitation: bool
    gaussian_holm_rejections: int = Field(ge=0)
    student_t_holm_rejections: int = Field(ge=0)


class DistributionParameters(_Model):
    """Innovation distribution.

    Attributes:
        selected: Distribution adopted by the rule in force.
        rule_in_force: Name of the rule that selects the distribution.
        nu: Fitted degrees of freedom of the multivariate Student-t.
        nu_bounds: Search interval of ``nu``.
        nu_at_bound: Whether ``nu`` lies at a bound of the interval.
        estimated_on: Innovation components used in the fit and the rules.
        log_likelihood_gain: Student-t over Gaussian log-likelihood at ``nu``.
        likelihood_ratio_rule: Outcome of the rule in force.
        coverage_rule: Outcome of the coverage rule, reported beside it.
    """

    selected: DistributionName
    rule_in_force: Literal["likelihood_ratio"] = "likelihood_ratio"
    nu: Finite = Field(gt=2.0)
    nu_bounds: tuple[Finite, Finite]
    nu_at_bound: bool
    estimated_on: tuple[str, ...]
    log_likelihood_gain: Finite
    likelihood_ratio_rule: LikelihoodRatioSummary
    coverage_rule: CoverageRuleSummary

    @model_validator(mode="after")
    def _selected_by_rule(self) -> Self:
        if self.selected != self.likelihood_ratio_rule.selected:
            raise ValueError("the selected distribution must be that of the rule in force")
        return self


class EquitySensitivity(_Model):
    """Sensitivity ranges of an assumed equity block."""

    annual_volatility: tuple[Finite, Finite]
    correlation: tuple[Finite, Finite]
    label: SyntheticLabel = "synthetic assumption"


class EquityBlock(_Model):
    """Equity entries of the regime covariances, stated per regime.

    Attributes:
        basis: ``estimate`` when computed from an equity return series, ``assumption``
            when declared.
        label: ``estimate from data`` or ``synthetic assumption``.
        annual_volatility: Annualised volatility of the equity log return by regime
            (252 trading days), decimal.
        correlation_with_factors: Correlation with ``f1, f2, f3`` by regime.
        volatility_multipliers: Declared regime multipliers, for an assumption.
        sensitivity: Declared sensitivity ranges, for an assumption.
        source_id: Data source of an estimate.
        download_date: Retrieval date of the source file of an estimate.
        source_sha256: SHA-256 of the source file of an estimate.
        citation: Citation that accompanies every parameter derived from the source.
    """

    basis: Literal["estimate", "assumption"]
    label: Literal["estimate from data", "synthetic assumption"]
    annual_volatility: dict[str, Finite]
    correlation_with_factors: dict[str, tuple[Finite, Finite, Finite]]
    volatility_multipliers: dict[str, Finite] | None = None
    sensitivity: EquitySensitivity | None = None
    source_id: str | None = None
    download_date: date | None = None
    source_sha256: Sha256 | None = None
    citation: str | None = None

    @model_validator(mode="after")
    def _basis_fields(self) -> Self:
        if set(self.annual_volatility) != set(REGIME_NAMES):
            raise ValueError(f"annual volatility must be given for {REGIME_NAMES}")
        if set(self.correlation_with_factors) != set(REGIME_NAMES):
            raise ValueError(f"correlations must be given for {REGIME_NAMES}")
        if self.basis == "estimate":
            if self.label != "estimate from data":
                raise ValueError("an estimate must be labelled 'estimate from data'")
            required = (self.source_id, self.download_date, self.source_sha256, self.citation)
            if any(v is None for v in required):
                raise ValueError("an estimate needs its source, download date, checksum, citation")
            if self.volatility_multipliers is not None or self.sensitivity is not None:
                raise ValueError("an estimate carries no declared multipliers or ranges")
        else:
            if self.label != "synthetic assumption":
                raise ValueError("an assumption must be labelled 'synthetic assumption'")
            if self.volatility_multipliers is None or self.sensitivity is None:
                raise ValueError("an assumption needs its multipliers and sensitivity ranges")
        return self


class SourceTerms(_Model):
    """Provenance and terms of a data source, as recorded in the data manifest."""

    provider: str
    raw_file: str
    sha256: Sha256
    retrieval_date: date
    raw_redistributable: bool
    derived_publishable: bool
    terms_basis: str
    citation: str
    notice: str


class ParameterFile(_Model):
    """Calibrated parameters.

    ``provenance`` is ``calibration`` for a file produced by the calibration pipeline and
    ``synthetic_fixture`` for a hand-set file of round values used in tests.
    """

    schema_version: Literal[2] = SCHEMA_VERSION
    provenance: Literal["calibration", "synthetic_fixture"]
    description: str
    sample: SampleDescriptor
    input_checksums: dict[str, InputChecksum]
    node_maturities_years: tuple[Finite, ...]
    innovation_components: tuple[str, ...] = INNOVATION_COMPONENTS
    loadings: tuple[tuple[Finite, ...], ...]
    explained_variance: tuple[Finite, ...]
    regimes: Regimes
    distribution: DistributionParameters
    as_of: AsOfParameters
    swap_spread: SwapSpreadAssumption
    equity: EquityBlock
    sources: dict[str, SourceTerms]

    @model_validator(mode="after")
    def _shapes(self) -> Self:
        n_nodes = len(self.node_maturities_years)
        if len(self.loadings) != n_nodes or any(len(row) != N_FACTORS for row in self.loadings):
            raise ValueError(f"loadings must be {n_nodes} x {N_FACTORS}")
        if len(self.as_of.node_values) != n_nodes:
            raise ValueError("as-of node values do not match the node maturities")
        if self.innovation_components != INNOVATION_COMPONENTS:
            raise ValueError(f"innovation components must be {INNOVATION_COMPONENTS}")
        if len(self.explained_variance) != N_FACTORS:
            raise ValueError(f"explained variance must have {N_FACTORS} entries")
        for name, regime in self.regimes.by_name().items():
            if len(regime.node_residual_variance) != n_nodes:
                raise ValueError(f"regime {name}: residual variances do not match the nodes")
            assumed = regime.equity_volatility_multiplier is not None
            if assumed != (self.equity.basis == "assumption"):
                raise ValueError(f"regime {name}: multiplier present only for an assumption")
        return self


def parameter_json(parameters: ParameterFile) -> str:
    """Deterministic indented JSON with a trailing newline."""
    payload = parameters.model_dump(mode="json")
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_parameters(path: Path, parameters: ParameterFile) -> None:
    """Write ``parameters`` to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(parameter_json(parameters), encoding="utf-8")


def read_parameters(path: Path) -> ParameterFile:
    """Read and validate a parameter file.

    Raises:
        ParameterFileError: If the file is missing or invalid.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ParameterFileError(f"parameter file not found: {path}") from exc
    try:
        return ParameterFile.model_validate_json(text)
    except ValidationError as exc:
        raise ParameterFileError(f"invalid parameter file {path}: {exc}") from exc
