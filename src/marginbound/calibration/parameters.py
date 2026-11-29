"""Schema of the calibrated parameter file.

Units: rates, spreads and their changes are decimals per annum; the simulation
covariance ``omega`` of a regime is of the daily innovations
``x = (dz_3m, dz_6m, dz_1y, dz_2y, dz_3y, dz_5y, dz_7y, dz_10y, e)``, node changes in
decimals and the equity log return ``e``; loadings are the decimal change of a node per
unit factor; the factor covariance is of ``(f1, f2, f3, e)`` with dimensionless factors;
monetary sensitivities are in currency units. SOFR fixings are ACT/360 simple rates;
``r_cc`` is continuously compounded ACT/365.

Simulation: ``x = A G / sqrt(W / nu)`` with ``G`` standard normal, ``W`` chi-square with
``nu`` degrees of freedom truncated below at ``truncation_point`` and
``A A' = omega / scale_adjustment``, so the covariance of ``x`` is ``omega``; under the
Gaussian, ``x = C G`` with ``C C' = omega``. Each regime has its own ``omega``; ``nu``,
the truncation point and the scale adjustment are those of ``distribution.tail`` and are
shared by every regime.
"""

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SCHEMA_VERSION: Literal[4] = 4
NODE_COMPONENTS: tuple[str, ...] = (
    "d_z3m",
    "d_z6m",
    "d_y1",
    "d_y2",
    "d_y3",
    "d_y5",
    "d_y7",
    "d_y10",
)
EQUITY_COMPONENT = "equity_log_return"
REFERENCE_NODE_COMPONENT: Literal["d_y5"] = "d_y5"
"""Node whose one-day changes are compared with the window range for tail attribution."""
INNOVATION_COMPONENTS: tuple[str, ...] = (*NODE_COMPONENTS, EQUITY_COMPONENT)
FACTOR_COMPONENTS: tuple[str, ...] = ("f1", "f2", "f3", EQUITY_COMPONENT)
REGIME_NAMES: tuple[str, ...] = ("full", "equity_stressed", "rate_stressed", "calm")
N_FACTORS = 3

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Finite = Annotated[float, Field(allow_inf_nan=False)]
NonNegative = Annotated[float, Field(allow_inf_nan=False, ge=0.0)]
DistributionName = Literal["gaussian", "student_t"]
AdequacyOutcome = Literal["adequate", "limitation"]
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


def _check_square_symmetric(matrix: tuple[tuple[float, ...], ...], size: int, name: str) -> None:
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError(f"{name} must be {size} x {size}")
    for i in range(size):
        for j in range(i):
            if matrix[i][j] != matrix[j][i]:
                raise ValueError(f"{name} must be symmetric")


class MixingParameters(_Model):
    """Truncated chi-square mixing variable of a regime.

    Attributes:
        truncation_quantile: Lower truncation quantile ``q`` of ``W``.
        truncation_point: ``w_q``, the ``q`` quantile of chi-square(``nu``).
        scale_adjustment: ``k = nu / (nu - 2) * S_{nu-2}(w_q) / S_nu(w_q)``.
    """

    truncation_quantile: Finite = Field(gt=0.0, lt=1.0)
    truncation_point: Finite = Field(gt=0.0)
    scale_adjustment: Finite = Field(gt=1.0)


class WindowRange(_Model):
    """Largest and smallest one-day value over a regime's calibration window.

    A simulated day lies beyond the window when its equity log-return innovation or its
    change at the reference node is outside these bounds.

    Attributes:
        node: Reference node component.
        node_largest: Largest one-day change at the reference node, decimal.
        node_smallest: Smallest one-day change at the reference node, decimal.
        equity_largest: Largest one-day equity log return, or ``None`` without an equity
            return series.
        equity_smallest: Smallest one-day equity log return, or ``None``.
    """

    node: Literal["d_y5"] = REFERENCE_NODE_COMPONENT
    node_largest: Finite
    node_smallest: Finite
    equity_largest: Finite | None
    equity_smallest: Finite | None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        pairs = [(self.node_smallest, self.node_largest)]
        if (self.equity_largest is None) != (self.equity_smallest is None):
            raise ValueError("equity bounds must both be given or both be absent")
        if self.equity_largest is not None and self.equity_smallest is not None:
            pairs.append((self.equity_smallest, self.equity_largest))
        if any(lo > hi for lo, hi in pairs):
            raise ValueError("a smallest value exceeds the largest")
        return self


class RegimeParameters(_Model):
    """Simulation covariance of one regime.

    Attributes:
        window: Estimation window.
        omega: 9 x 9 covariance of daily innovations in the order of
            ``INNOVATION_COMPONENTS``.
        smallest_eigenvalue: Smallest eigenvalue of ``omega``.
        window_range: One-day ranges over the window, for tail attribution.
        annual_equity_volatility: ``sqrt(252 omega_ee)``, decimal per annum.
        equity_volatility_multiplier: Declared multiplier of the annual equity volatility,
            present only when the equity block is an assumption.
    """

    window: RegimeWindowSpec
    omega: tuple[tuple[Finite, ...], ...]
    smallest_eigenvalue: Finite = Field(gt=0.0)
    window_range: WindowRange
    annual_equity_volatility: Finite = Field(gt=0.0)
    equity_volatility_multiplier: Finite | None = None

    @model_validator(mode="after")
    def _square_symmetric(self) -> Self:
        _check_square_symmetric(self.omega, len(INNOVATION_COMPONENTS), "omega")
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


class FactorBlock(_Model):
    """Rate factors of the full sample, used for stress coordinates and severity.

    Attributes:
        loadings: ``L``, shape (nodes, 3): the first three eigenvectors of the full-sample
            covariance of node changes, each scaled by the square root of its eigenvalue.
        explained_variance: Share of total node-change variance of each factor.
        captured_share: Share of each node's variance captured by the three factors,
            ``diag(L L') / diag(S)``.
        components: Order of ``covariance``.
        covariance: Full-sample 4 x 4 covariance of ``(f1, f2, f3, e)`` with
            ``f = (L'L)^{-1} L' dz``.
        smallest_eigenvalue: Smallest eigenvalue of ``covariance``.
    """

    loadings: tuple[tuple[Finite, ...], ...]
    explained_variance: tuple[Finite, ...]
    captured_share: tuple[Finite, ...]
    components: tuple[str, ...] = FACTOR_COMPONENTS
    covariance: tuple[tuple[Finite, ...], ...]
    smallest_eigenvalue: Finite = Field(gt=0.0)

    @model_validator(mode="after")
    def _shapes(self) -> Self:
        if self.components != FACTOR_COMPONENTS:
            raise ValueError(f"factor components must be {FACTOR_COMPONENTS}")
        if any(len(row) != N_FACTORS for row in self.loadings):
            raise ValueError(f"loadings must have {N_FACTORS} columns")
        if len(self.explained_variance) != N_FACTORS:
            raise ValueError(f"explained variance must have {N_FACTORS} entries")
        if len(self.captured_share) != len(self.loadings):
            raise ValueError("captured share must have one entry per node")
        _check_square_symmetric(self.covariance, len(FACTOR_COMPONENTS), "factor covariance")
        return self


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
    """Likelihood-ratio test of the Gaussian against the multivariate Student-t.

    Attributes:
        components: Innovation components of the test.
        nu: Fitted degrees of freedom.
        log_likelihood_gain: Student-t over Gaussian log-likelihood at ``nu``.
        statistic: ``2 max(gain, 0)``.
        p_value: p-value under the equal mixture of a point mass at zero and
            chi-square(1).
        critical_value: Rejection threshold at 5%.
        gaussian_rejected: Whether the statistic exceeds the critical value.
        selected: Distribution the test adopts.
    """

    components: tuple[str, ...]
    nu: Finite = Field(gt=2.0)
    log_likelihood_gain: Finite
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


class LikelihoodInterval(_Model):
    """Likelihood-based confidence interval of ``nu``: the values whose profile
    log-likelihood lies within ``chi2_1^{-1}(confidence) / 2`` of the maximum.

    Attributes:
        confidence: Confidence level.
        lower: Lower end.
        upper: Upper end.
        lower_at_bound: Whether ``lower`` is the lower bound of the search interval, so
            the interval is open on that side.
        upper_at_bound: Whether ``upper`` is the upper bound of the search interval.
    """

    confidence: Finite = Field(gt=0.0, lt=1.0)
    lower: Finite = Field(gt=2.0)
    upper: Finite = Field(gt=2.0)
    lower_at_bound: bool
    upper_at_bound: bool

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.lower > self.upper:
            raise ValueError("interval lower end exceeds the upper end")
        return self


class TailParameter(_Model):
    """Degrees of freedom of the Student-t, shared by every regime, and the truncated
    mixing variable at it.

    Attributes:
        nu: Profile-likelihood estimate.
        at_bound: Whether ``nu`` lies at a bound of the search interval.
        basis: Statement of the estimation basis.
        estimated_on: Test series of the profile likelihood.
        n_obs: Observations of the fit.
        log_likelihood: Maximum of the profile log-likelihood, natural-log units.
        interval: Likelihood-based confidence interval.
        mixing: Truncation of the mixing variable at ``nu``.
    """

    nu: Finite = Field(gt=2.0)
    at_bound: bool
    basis: str
    estimated_on: tuple[str, ...]
    n_obs: int = Field(ge=2)
    log_likelihood: Finite
    interval: LikelihoodInterval
    mixing: MixingParameters

    @model_validator(mode="after")
    def _inside_interval(self) -> Self:
        if not self.estimated_on:
            raise ValueError("the estimation series must be stated")
        if not self.interval.lower <= self.nu <= self.interval.upper:
            raise ValueError("nu lies outside its likelihood interval")
        return self


class AdequacySummary(_Model):
    """Coverage tests of the Student-t at a given ``nu`` (Holm correction on exact
    binomial p-values); any rejection is recorded as a limitation."""

    nu: Finite = Field(gt=2.0)
    n_tests: int = Field(ge=1)
    holm_rejections: int = Field(ge=0)
    outcome: AdequacyOutcome

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        if self.holm_rejections > self.n_tests:
            raise ValueError("more rejections than tests")
        expected = "adequate" if self.holm_rejections == 0 else "limitation"
        if self.outcome != expected:
            raise ValueError(f"outcome must be {expected!r} with {self.holm_rejections} rejections")
        return self


class RejectedTailAlternative(_Model):
    """A value of ``nu`` considered and not adopted, with its coverage outcome.

    Attributes:
        description: How the value was obtained.
        estimated_on: Components of the profile likelihood.
        coverage: Coverage tests of the Student-t at this value.
    """

    description: str
    estimated_on: tuple[str, ...]
    coverage: AdequacySummary


class DistributionParameters(_Model):
    """Innovation distribution.

    Attributes:
        selected: Distribution adopted by the rule in force.
        rule_in_force: Name of the rule that selects the family.
        nu_bounds: Search interval of every ``nu``.
        tail: Degrees of freedom used in every regime under the Student-t.
        adequacy: Coverage tests of the Student-t at ``tail.nu``.
        rejected_alternative: Nine-series likelihood value of ``nu``, not adopted.
        likelihood_ratio_rule: Test on the full-sample simulated innovations; the rule
            in force for the family.
        likelihood_ratio_four_dimensional: The same test on the three factors and the
            equity return (on the three factors without an equity series), reported
            beside it.
        coverage_rule: Outcome of the coverage rule with the Student-t at ``tail.nu``,
            reported beside it.
    """

    selected: DistributionName
    rule_in_force: Literal["likelihood_ratio"] = "likelihood_ratio"
    nu_bounds: tuple[Finite, Finite]
    tail: TailParameter
    adequacy: AdequacySummary
    rejected_alternative: RejectedTailAlternative
    likelihood_ratio_rule: LikelihoodRatioSummary
    likelihood_ratio_four_dimensional: LikelihoodRatioSummary
    coverage_rule: CoverageRuleSummary

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.selected != self.likelihood_ratio_rule.selected:
            raise ValueError("the selected distribution must be that of the rule in force")
        lo, hi = self.nu_bounds
        if not lo <= self.tail.nu <= hi:
            raise ValueError("nu outside the search interval")
        if self.adequacy.nu != self.tail.nu:
            raise ValueError("the adequacy record must be at the adopted nu")
        if self.coverage_rule.student_t_holm_rejections != self.adequacy.holm_rejections:
            raise ValueError("coverage rule and adequacy record differ")
        return self


class EquitySensitivity(_Model):
    """Sensitivity ranges of an assumed equity block."""

    annual_volatility: tuple[Finite, Finite]
    correlation: tuple[Finite, Finite]
    label: SyntheticLabel = "synthetic assumption"


class EquityBlock(_Model):
    """Equity row and column of the regime covariances, stated per regime.

    Attributes:
        basis: ``estimate`` when computed from an equity return series, ``assumption``
            when declared.
        label: ``estimate from data`` or ``synthetic assumption``.
        annual_volatility: Annualised volatility of the equity log return by regime
            (252 trading days), decimal.
        correlation_with_factors: Correlation with ``f1, f2, f3`` by regime, from
            ``omega`` and the full-sample loadings.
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

    schema_version: Literal[4] = SCHEMA_VERSION
    provenance: Literal["calibration", "synthetic_fixture"]
    description: str
    sample: SampleDescriptor
    input_checksums: dict[str, InputChecksum]
    node_maturities_years: tuple[Finite, ...]
    innovation_components: tuple[str, ...] = INNOVATION_COMPONENTS
    regimes: Regimes
    factors: FactorBlock
    distribution: DistributionParameters
    as_of: AsOfParameters
    swap_spread: SwapSpreadAssumption
    equity: EquityBlock
    sources: dict[str, SourceTerms]

    @model_validator(mode="after")
    def _shapes(self) -> Self:
        n_nodes = len(self.node_maturities_years)
        if self.innovation_components != INNOVATION_COMPONENTS:
            raise ValueError(f"innovation components must be {INNOVATION_COMPONENTS}")
        if n_nodes != len(NODE_COMPONENTS):
            raise ValueError(f"expected {len(NODE_COMPONENTS)} node maturities")
        if len(self.factors.loadings) != n_nodes:
            raise ValueError(f"loadings must be {n_nodes} x {N_FACTORS}")
        if len(self.as_of.node_values) != n_nodes:
            raise ValueError("as-of node values do not match the node maturities")
        estimated = self.equity.basis == "estimate"
        for name, regime in self.regimes.by_name().items():
            assumed = regime.equity_volatility_multiplier is not None
            if assumed != (self.equity.basis == "assumption"):
                raise ValueError(f"regime {name}: multiplier present only for an assumption")
            if regime.annual_equity_volatility != self.equity.annual_volatility[name]:
                raise ValueError(f"regime {name}: equity volatility differs from the block")
            if (regime.window_range.equity_largest is not None) != estimated:
                raise ValueError(
                    f"regime {name}: equity range present exactly for an estimated block"
                )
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
