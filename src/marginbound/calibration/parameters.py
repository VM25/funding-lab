"""Schema of the calibrated parameter file.

Units: rates, spreads and their changes are decimals per annum; loadings are the decimal
change of a node per unit factor; the covariance is of daily innovations
``x = (f1, f2, f3, e)`` with dimensionless factors and the equity log return ``e``;
monetary sensitivities are in currency units.
"""

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SCHEMA_VERSION: Literal[1] = 1
INNOVATION_COMPONENTS: tuple[str, ...] = ("f1", "f2", "f3", "equity_log_return")

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class ParameterFileError(ValueError):
    """Raised when a parameter file cannot be read or does not satisfy the schema."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class SampleDescriptor(_Model):
    """Estimation sample.

    Attributes:
        window_start: First date of the model window.
        window_end: Last date of the model window.
        first_change_date: Date of the first observed change.
        last_change_date: Date of the last observed change.
        n_changes: Number of observed changes.
        max_gap_days: Largest calendar gap between consecutive model dates.
    """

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


class RegimeCovariance(_Model):
    """Innovation covariance of one regime.

    Attributes:
        start: Date of the first observation in the window.
        end: Date of the last observation in the window.
        n_obs: Observations in the window.
        sigma: 4 x 4 covariance in the order of ``INNOVATION_COMPONENTS``.
        smallest_eigenvalue: Smallest eigenvalue of ``sigma``.
    """

    start: date
    end: date
    n_obs: int = Field(ge=2)
    sigma: tuple[tuple[Finite, ...], ...]
    smallest_eigenvalue: Finite = Field(gt=0.0)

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
    """Full-sample, stressed and calm covariances."""

    full: RegimeCovariance
    stressed: RegimeCovariance
    calm: RegimeCovariance


class SwapSpreadAssumption(_Model):
    """Synthetic SOFR-minus-Treasury zero spread used for SOFR discounting."""

    synthetic: Literal[True] = True
    long_spread: Finite
    long_from_years: Finite
    short_to_years: Finite
    description: str


class AsOfParameters(_Model):
    """State at the as-of date.

    Attributes:
        as_of: Valuation date.
        node_values: Zero rate at each node, decimals.
        sofr_fixing: Overnight SOFR fixing, decimal.
        short_spread: Spread at maturities up to the short bound implied by the fixing.
        swap_discount_factors: SOFR discount factors at 1 to 5 years.
        swap_dv01_per_bp: Pay-fixed swap sensitivity, currency units per basis point.
    """

    as_of: date
    node_values: tuple[Finite, ...]
    sofr_fixing: Finite
    short_spread: Finite
    swap_discount_factors: tuple[Finite, ...]
    swap_dv01_per_bp: Finite = Field(gt=0.0)


class LikelihoodRatioSummary(_Model):
    """Primary selection rule outcome."""

    statistic: Finite = Field(ge=0.0)
    p_value: Finite = Field(ge=0.0, le=1.0)
    critical_value: Finite
    gaussian_rejected: bool


class CoverageRuleSummary(_Model):
    """Coverage rule outcome, reported beside the primary rule."""

    outcome: Literal["gaussian_not_rejected", "student_t_not_rejected", "both_rejected"]
    selected: Literal["gaussian", "student_t"]
    limitation: bool


class DistributionParameters(_Model):
    """Innovation distribution."""

    selected: Literal["gaussian", "student_t"]
    nu: Finite = Field(gt=2.0)
    nu_at_bound: bool
    log_likelihood_gain: Finite
    primary_rule: LikelihoodRatioSummary
    coverage_rule: CoverageRuleSummary


class SourceNote(_Model):
    """Citation and notice of a data source."""

    provider: str
    citation: str
    notice: str


class ParameterFile(_Model):
    """Calibrated parameters.

    ``equity_parameter_basis`` states whether the equity entries of the covariances and
    the degrees of freedom are estimates from the equity return series or declared
    assumptions.
    """

    schema_version: Literal[1] = SCHEMA_VERSION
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
    equity_parameter_basis: Literal["estimate", "declared_assumption"]
    sources: dict[str, SourceNote]

    @model_validator(mode="after")
    def _shapes(self) -> Self:
        n_nodes = len(self.node_maturities_years)
        if len(self.loadings) != n_nodes or any(len(row) != 3 for row in self.loadings):
            raise ValueError(f"loadings must be {n_nodes} x 3")
        if len(self.as_of.node_values) != n_nodes:
            raise ValueError("as-of node values do not match the node maturities")
        if self.innovation_components != INNOVATION_COMPONENTS:
            raise ValueError(f"innovation components must be {INNOVATION_COMPONENTS}")
        if len(self.explained_variance) != 3:
            raise ValueError("explained variance must have three entries")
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
