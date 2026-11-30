"""Variation-margin forecast of the rolling-horizon program.

The variation margin the fund pays on planning day ``h >= 1`` is called on the value change
of its netting sets over the business days from the previous close to the close before
day ``h``: the cumulative net margin flow over planning days ``1 ... h`` is driven by ``h``
daily innovations of the market. The forecast outflow of day ``h`` is

    ``max(Q(h) - Q(h - 1), 0)``,  ``Q(h) = Phi^{-1}(alpha) * sigma * sqrt(h)``,  ``Q(0) = 0``,

the ``alpha`` quantile (0.95; sensitivities 0.50 and 0.99) of the cumulative net outflow
over days ``1 ... h`` less that over ``1 ... h - 1``, floored at zero. ``sigma`` is the
standard deviation of the first-order daily outflow ``-g' x``: ``g`` is the gradient, at the
previous close, of the combined value of the netting sets of every dealer whose agreement is
open with respect to the daily innovation ``x = (dz_3m, ..., dz_10y, e)`` (Treasury node
changes in decimals, then the equity log return), and ``x`` has the full-sample covariance
``Omega``: ``sigma = sqrt(g' Omega g)``. The quantile is Gaussian whatever the innovation law
of the scenario; the covariance is the full-sample one in every scenario unless the declared
sensitivity of the scenario's own is chosen. The forecast has no mean: innovations have mean
zero and the carry of the equity forward offsets the drift of the index.

Sensitivities are those of the instruments package: the full revaluation of every trade of
a netting set with one node raised by one basis point, per basis point, scaled to a unit
decimal change; and the equity delta of the forwards times the index level, the value
change per unit log return. Swaps compounding the overnight rate over their current period
are valued with the overnight fixings published up to the previous close; without fixings
supplied, the previous close's overnight rate is the fixing of every business day since the
as-of date.

Amounts are USD millions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.schema import FundConfig
from marginbound.institution.state import InstitutionState
from marginbound.instruments.context import (
    BASIS_POINT,
    InstrumentError,
    OvernightFixings,
    ValuationContext,
)
from marginbound.instruments.forward import EquityForward
from marginbound.instruments.portfolio import Portfolio, build_portfolio
from marginbound.market.calendar import BusinessCalendar
from marginbound.market.curves import SofrSpread
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.state import MarketState
from marginbound.policies.plantypes import MARGIN_QUANTILE, PlanningInputError

FloatArray = npt.NDArray[np.float64]

FULL_SAMPLE: Final = "full"
"""Name of the full-sample covariance regime of the parameter file."""
_SYMMETRY_TOLERANCE: Final = 1e-12
"""Largest relative asymmetry accepted in a covariance matrix."""


@dataclass(frozen=True, slots=True)
class NettingSetSensitivity:
    """First-order value change of one netting set per unit daily innovation.

    Attributes:
        dealer: Dealer of the netting set.
        node_deltas: Value change per unit (decimal) rise of each Treasury node, USD
            millions, in node order.
        equity_delta: Value change per unit equity log return, USD millions.
    """

    dealer: str
    node_deltas: tuple[float, ...]
    equity_delta: float

    @property
    def gradient(self) -> tuple[float, ...]:
        """Gradient with respect to ``(dz_1, ..., dz_k, e)``."""
        return (*self.node_deltas, self.equity_delta)


@dataclass(frozen=True, slots=True)
class MarginForecast:
    """Forecast variation-margin outflow of each planning day.

    Attributes:
        quantile: Quantile of the cumulative net outflow.
        daily_std: Standard deviation of the first-order daily net outflow, USD millions.
        outflows: ``[h]`` outflow forecast for planning day ``h``; 0 for ``h = 0``.
        sensitivities: Sensitivities of the netting sets of the open dealers.
    """

    quantile: float
    daily_std: float
    outflows: tuple[float, ...]
    sensitivities: tuple[NettingSetSensitivity, ...]


def _check_quantile(quantile: float) -> float:
    if isinstance(quantile, bool) or not isinstance(quantile, int | float):
        raise PlanningInputError(f"the margin quantile must be a number, got {quantile!r}")
    value = float(quantile)
    if not 0.0 < value < 1.0:
        raise PlanningInputError(f"the margin quantile lies in (0, 1), got {value!r}")
    return value


def cumulative_outflow_quantile(daily_std: float, days: int, quantile: float) -> float:
    """``Phi^{-1}(alpha) sigma sqrt(days)``: the Gaussian ``alpha`` quantile of the net
    outflow cumulated over ``days`` independent daily innovations, USD millions."""
    if not (math.isfinite(daily_std) and daily_std >= 0.0):
        raise PlanningInputError(f"the daily standard deviation must be finite, got {daily_std!r}")
    if isinstance(days, bool) or not isinstance(days, int) or days < 0:
        raise PlanningInputError(f"days must be a non-negative integer, got {days!r}")
    z = NormalDist().inv_cdf(_check_quantile(quantile))
    return z * daily_std * math.sqrt(days)


def margin_outflows(
    daily_std: float, n: int, quantile: float = MARGIN_QUANTILE
) -> tuple[float, ...]:
    """Outflow forecast of planning days ``0 ... n - 1``: 0 on day 0, whose calls are
    notified, and ``max(Q(h) - Q(h - 1), 0)`` after."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise PlanningInputError(f"a plan has at least one day, got {n!r}")
    outflows = [0.0]
    for h in range(1, n):
        step = cumulative_outflow_quantile(daily_std, h, quantile) - cumulative_outflow_quantile(
            daily_std, h - 1, quantile
        )
        outflows.append(max(step, 0.0))
    return tuple(outflows)


def check_covariance(covariance: npt.ArrayLike, size: int) -> FloatArray:
    """The covariance as a ``size x size`` array of floats.

    Raises:
        PlanningInputError: If it has the wrong shape, is not finite or symmetric, or has a
            negative diagonal.
    """
    matrix = np.array(covariance, dtype=np.float64)
    if matrix.shape != (size, size):
        raise PlanningInputError(f"the covariance must be {size} x {size}, got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise PlanningInputError("the covariance must be finite")
    scale = max(float(np.max(np.abs(matrix))), 1.0e-300)
    if float(np.max(np.abs(matrix - matrix.T))) > _SYMMETRY_TOLERANCE * scale:
        raise PlanningInputError("the covariance must be symmetric")
    if np.any(np.diag(matrix) < 0.0):
        raise PlanningInputError("the covariance has a negative variance")
    matrix.setflags(write=False)
    return matrix


def netting_set_sensitivity(
    portfolio: Portfolio, dealer: str, context: ValuationContext
) -> NettingSetSensitivity:
    """First-order value change of a dealer's netting set at a valuation context.

    Raises:
        PlanningInputError: If an instrument cannot be valued there.
    """
    count = len(context.state.node_rates)
    nodes = [0.0] * count
    equity = 0.0
    try:
        for trade in portfolio.netting_set_trades(dealer):
            per_bp = trade.node_sensitivities(context)
            for k, value in enumerate(per_bp):
                nodes[k] += value / BASIS_POINT
            if isinstance(trade, EquityForward):
                equity += trade.equity_delta(context) * context.state.equity_index
    except InstrumentError as error:
        raise PlanningInputError(f"{dealer}: sensitivities cannot be computed: {error}") from error
    return NettingSetSensitivity(dealer, tuple(nodes), equity)


def daily_outflow_std(
    sensitivities: Sequence[NettingSetSensitivity], covariance: npt.ArrayLike
) -> float:
    """``sqrt(g' Omega g)`` with ``g`` the sum of the netting-set gradients: the standard
    deviation of the first-order daily net margin flow, USD millions."""
    if not sensitivities:
        return 0.0
    size = len(sensitivities[0].gradient)
    if any(len(s.gradient) != size for s in sensitivities):
        raise PlanningInputError("every netting set has a gradient of the same size")
    omega = check_covariance(covariance, size)
    gradient = np.zeros(size)
    for sensitivity in sensitivities:
        gradient += np.array(sensitivity.gradient, dtype=np.float64)
    variance = float(gradient @ omega @ gradient)
    if variance < 0.0:
        raise PlanningInputError(f"the covariance gives a negative variance {variance!r}")
    return math.sqrt(variance)


class MarginForecastModel:
    """Variation-margin forecast from the instruments of the fund and a covariance.

    Holds only what is fixed before the first decision: the instruments as contracted at
    the as-of date, the synthetic SOFR spread, the business calendar and the covariance;
    and, optionally, overnight fixings, of which only those published by the previous
    close of a decision are read.

    Args:
        portfolio: Instruments of the fund.
        spread: SOFR-minus-Treasury zero spread.
        calendar: Business calendar.
        covariance: Covariance of the daily innovation ``(dz_1, ..., dz_k, e)``.
        fixings: Overnight fixings; when omitted, the previous close's overnight rate is
            the fixing of every business day from the as-of date.

    Raises:
        PlanningInputError: If the covariance does not match the curve nodes.
    """

    def __init__(
        self,
        portfolio: Portfolio,
        spread: SofrSpread,
        calendar: BusinessCalendar,
        covariance: npt.ArrayLike,
        *,
        fixings: OvernightFixings | None = None,
    ) -> None:
        self.portfolio = portfolio
        self.spread = spread
        self.calendar = calendar
        self.covariance = np.array(covariance, dtype=np.float64)
        if self.covariance.ndim != 2:
            raise PlanningInputError("the covariance is a square matrix")
        check_covariance(self.covariance, self.covariance.shape[0])
        self.covariance.setflags(write=False)
        self.fixings = fixings

    @classmethod
    def from_parameters(
        cls,
        config: FundConfig,
        parameters: ParameterFile,
        *,
        regime: str = FULL_SAMPLE,
        fixings: OvernightFixings | None = None,
    ) -> MarginForecastModel:
        """The model of a configuration with the covariance of a regime of the parameter
        file: the full-sample one by default, a scenario's own as the declared sensitivity.

        Raises:
            PlanningInputError: If the regime is unknown or the instruments cannot be built.
        """
        regimes = parameters.regimes.by_name()
        if regime not in regimes:
            raise PlanningInputError(f"no covariance regime {regime!r}")
        as_of = MarketState.from_parameters(parameters, config.equity.index_level)
        spread = sofr_spread_from_parameters(parameters)
        calendar = BusinessCalendar.from_time_settings(config.time)
        try:
            portfolio = build_portfolio(config, as_of, spread, calendar)
        except InstrumentError as error:
            raise PlanningInputError(f"the instruments cannot be built: {error}") from error
        return cls(portfolio, spread, calendar, regimes[regime].omega, fixings=fixings)

    @classmethod
    def from_state(
        cls,
        state: InstitutionState,
        covariance: npt.ArrayLike,
        *,
        fixings: OvernightFixings | None = None,
    ) -> MarginForecastModel:
        """The model of an opened institution: its instruments, spread and calendar."""
        return cls(state.portfolio, state.spread, state.calendar, covariance, fixings=fixings)

    def context(self, prior_close: MarketState) -> ValuationContext:
        """Valuation context at the previous close, with the fixings published by then."""
        date = prior_close.date
        if self.fixings is None:
            fixings = OvernightFixings.constant(
                prior_close.overnight_rate, self.portfolio.as_of, date, self.calendar
            )
        else:
            fixings = OvernightFixings(
                {day: rate for day, rate in self.fixings.rates.items() if day <= date}
            )
        return ValuationContext(prior_close, self.spread, self.calendar, fixings)

    def sensitivities(
        self, prior_close: MarketState, dealers: Sequence[str]
    ) -> tuple[NettingSetSensitivity, ...]:
        """Sensitivities of the netting sets of ``dealers`` at the previous close."""
        context = self.context(prior_close)
        return tuple(netting_set_sensitivity(self.portfolio, d, context) for d in dealers)

    def forecast(
        self,
        prior_close: MarketState,
        dealers: Sequence[str],
        n: int,
        quantile: float = MARGIN_QUANTILE,
    ) -> MarginForecast:
        """Outflow forecast of planning days ``0 ... n - 1`` from the netting sets of
        ``dealers`` (those whose agreement is open; flows stop for the others)."""
        sensitivities = self.sensitivities(prior_close, dealers)
        expected = len(prior_close.node_rates) + 1
        if sensitivities and self.covariance.shape != (expected, expected):
            raise PlanningInputError(
                f"the covariance must be {expected} x {expected} for the curve nodes"
            )
        std = daily_outflow_std(sensitivities, self.covariance)
        return MarginForecast(
            quantile=_check_quantile(quantile),
            daily_std=std,
            outflows=margin_outflows(std, n, quantile),
            sensitivities=sensitivities,
        )
