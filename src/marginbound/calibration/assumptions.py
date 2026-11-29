"""Declared synthetic equity assumptions for a calibration without an equity series.

The file states an annual volatility of the equity log return, its correlation with
each rate factor, a volatility multiplier per stressed or calm regime (the full sample
has multiplier one) and the ranges over which these values are varied in sensitivity
runs. Every value carries the label ``synthetic assumption``.

Daily equity variance in a regime is ``(sigma_annual * multiplier)^2 / 252``; the
covariance with factor ``k`` is ``rho_k * sd(f_k) * sd(e)`` with ``sd(f_k)`` the factor
standard deviation of the regime window.
"""

from pathlib import Path
from typing import Final, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from marginbound.calibration.factors import FloatArray

SYNTHETIC_LABEL: Final = "synthetic assumption"
TRADING_DAYS_PER_YEAR: Final = 252.0
RATE_FACTORS: Final = ("f1", "f2", "f3")
MULTIPLIER_REGIMES: Final = ("equity_stressed", "rate_stressed", "calm")


class AssumptionError(ValueError):
    """Raised when the equity assumptions cannot be read or are inconsistent."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class LabelledValue(_Model):
    """A declared value with its unit and label."""

    value: float
    unit: str
    label: Literal["synthetic assumption"]


class LabelledRange(_Model):
    """A declared closed range with its unit and label."""

    low: float
    high: float
    unit: str
    label: Literal["synthetic assumption"]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.high < self.low:
            raise ValueError(f"range high {self.high} below low {self.low}")
        return self


class SensitivityRanges(_Model):
    """Sensitivity ranges of the equity assumptions."""

    annual_volatility: LabelledRange
    correlation: LabelledRange


class EquityAssumptions(_Model):
    """Synthetic equity assumptions."""

    schema_version: Literal[1] = 1
    description: str
    annual_volatility: LabelledValue
    correlation_with_rate_factors: dict[str, LabelledValue]
    regime_volatility_multipliers: dict[str, LabelledValue]
    sensitivity_ranges: SensitivityRanges

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.annual_volatility.value <= 0.0:
            raise ValueError("annual volatility must be positive")
        if set(self.correlation_with_rate_factors) != set(RATE_FACTORS):
            raise ValueError(f"correlations must be given for {RATE_FACTORS}")
        for name, rho in self.correlation_with_rate_factors.items():
            if not -1.0 < rho.value < 1.0:
                raise ValueError(f"correlation with {name} must lie in (-1, 1)")
        if set(self.regime_volatility_multipliers) != set(MULTIPLIER_REGIMES):
            raise ValueError(f"multipliers must be given for {MULTIPLIER_REGIMES}")
        if any(m.value <= 0.0 for m in self.regime_volatility_multipliers.values()):
            raise ValueError("volatility multipliers must be positive")
        vol = self.sensitivity_ranges.annual_volatility
        if not vol.low <= self.annual_volatility.value <= vol.high:
            raise ValueError("annual volatility lies outside its sensitivity range")
        corr = self.sensitivity_ranges.correlation
        if not -1.0 < corr.low <= corr.high < 1.0:
            raise ValueError("correlation range must lie inside (-1, 1)")
        values = self.correlation_with_rate_factors.values()
        if any(not corr.low <= r.value <= corr.high for r in values):
            raise ValueError("a correlation lies outside its sensitivity range")
        return self

    def correlations(self) -> FloatArray:
        """Correlation of the equity return with ``f1, f2, f3``."""
        return np.array(
            [self.correlation_with_rate_factors[k].value for k in RATE_FACTORS], dtype=np.float64
        )

    def multiplier(self, regime: str) -> float:
        """Volatility multiplier of ``regime``; one for the full sample.

        Raises:
            AssumptionError: If the regime has no multiplier.
        """
        if regime == "full":
            return 1.0
        try:
            return self.regime_volatility_multipliers[regime].value
        except KeyError as exc:
            raise AssumptionError(f"no volatility multiplier for regime {regime!r}") from exc

    def annual_volatility_of(self, regime: str) -> float:
        """Annual equity volatility in ``regime``, decimal."""
        return self.annual_volatility.value * self.multiplier(regime)


def synthetic_innovation_covariance(
    factor_covariance: FloatArray, assumptions: EquityAssumptions, regime: str
) -> FloatArray:
    """4 x 4 covariance of ``(f1, f2, f3, e)`` from a factor block and the assumptions.

    Raises:
        AssumptionError: If the factor block is not 3 x 3.
    """
    if factor_covariance.shape != (3, 3):
        raise AssumptionError(f"factor covariance must be 3 x 3, got {factor_covariance.shape}")
    daily_sd = assumptions.annual_volatility_of(regime) / np.sqrt(TRADING_DAYS_PER_YEAR)
    factor_sd = np.sqrt(np.diag(factor_covariance))
    cross = assumptions.correlations() * factor_sd * daily_sd
    sigma = np.zeros((4, 4), dtype=np.float64)
    sigma[:3, :3] = factor_covariance
    sigma[:3, 3] = cross
    sigma[3, :3] = cross
    sigma[3, 3] = daily_sd**2
    return sigma


def read_assumptions(path: Path) -> EquityAssumptions:
    """Read and validate an equity assumptions file.

    Raises:
        AssumptionError: If the file is missing or invalid.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise AssumptionError(f"equity assumptions not found: {path}") from exc
    try:
        return EquityAssumptions.model_validate_json(text)
    except ValidationError as exc:
        raise AssumptionError(f"invalid equity assumptions {path}: {exc}") from exc
