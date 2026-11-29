"""Synthetic SOFR spread at the as-of date and its declared sensitivities.

The long spread and the knots come from the parameter file, where they are labelled a
synthetic assumption. The short spread is ``r_cc - z(0.25)`` at the as-of date and is
held fixed over the horizon. The declared sensitivities replace the long spread by 0 and
by -0.50%, leaving the short spread unchanged.
"""

from typing import Final

from marginbound.calibration.parameters import ParameterFile
from marginbound.market.curves import SofrSpread
from marginbound.market.state import MarketState

BASE_CASE: Final = "base"
LONG_SPREAD_SENSITIVITIES: Final[dict[str, float]] = {
    "long_spread_zero": 0.0,
    "long_spread_minus_50bp": -0.0050,
}
"""Declared sensitivity values of the long spread, decimals."""
SHORT_SPREAD_CONSISTENCY_TOLERANCE: Final = 1e-12
"""Largest accepted difference between the stored and the recomputed short spread."""


class SpreadParameterError(ValueError):
    """Raised when the parameter file's spread terms are inconsistent."""


def sofr_spread_from_parameters(parameters: ParameterFile) -> SofrSpread:
    """Base-case synthetic SOFR spread at the as-of date.

    Raises:
        SpreadParameterError: If the stored short spread disagrees with ``r_cc - z(0.25)``.
    """
    terms = parameters.swap_spread
    state = MarketState.from_parameters(parameters)
    short = state.r_cc - state.treasury_curve().zero_rate(terms.short_to_years)
    if abs(short - parameters.as_of.short_spread) > SHORT_SPREAD_CONSISTENCY_TOLERANCE:
        raise SpreadParameterError(
            f"stored short spread {parameters.as_of.short_spread} differs from "
            f"r_cc - z({terms.short_to_years}) = {short}"
        )
    return SofrSpread(
        long_spread=terms.long_spread,
        short_spread=short,
        short_to_years=terms.short_to_years,
        long_from_years=terms.long_from_years,
        synthetic=terms.synthetic,
    )


def sofr_spread_cases(parameters: ParameterFile) -> dict[str, SofrSpread]:
    """The base-case spread and each declared long-spread sensitivity, by case name."""
    base = sofr_spread_from_parameters(parameters)
    cases = {BASE_CASE: base}
    for name, long_spread in LONG_SPREAD_SENSITIVITIES.items():
        cases[name] = base.with_long_spread(long_spread)
    return cases
