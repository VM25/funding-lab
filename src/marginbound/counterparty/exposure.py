"""Exposure-only run: exposure of each netting set along many paths where both parties
perform and no party defaults or fails.

Per netting set ``k`` and path, on the business-day grid of the horizon and the close-out
extension (days 0 to 40):

* ``V_k(t)``: value of the dealer's trades at the close of ``t`` (``counterparty.valuation``);
* variation margin under the agreement's own terms: the call on day ``t`` is made on
  ``V_k(t - 1)`` against the balances after the settlements of ``t - 1``, with the threshold,
  the minimum transfer amount tested on the unrounded transfer and the split into a return
  of the opposite balance rounded down and a new delivery rounded up; it settles at the cash
  deadline of ``t``. ``R_k(t)``, ``Q_k(t)`` and ``C_k(t) = R_k(t) - Q_k(t)`` are the balances
  after the settlements of ``t``, zero at day 0;
* collateral interest: at the open of ``t`` the balances after the settlements of ``t - 1``
  accrue ACT/360 at the overnight rate of the close of ``t - 1`` plus the agreement's spread,
  over the calendar days since ``t - 1``, split by accrual month; interest owed to the fund on
  ``Q_k`` less interest owed by it on ``R_k``. The months up to the one the payment offset
  designates are paid at the cash deadline of the agreement's payment day. ``U_k(t)`` is the
  interest accrued and unpaid at the open of ``t``, the open's accrual included.

Exposure measures (column ``t`` of an array of default days is a default at the open of
``t``):

* current exposure ``CE_k(t) = max(V_k(t) - C_k(t), 0)`` at the close of ``t``;
* uncollateralised current exposure ``max(V_k(t), 0)``;
* close-out exposure ``XE_k(tau) = max(V^J_k(t_x) + U_k(tau) - C_k(tau - 1), 0)`` with the
  close-out dates of the agreement for a close-out period ``M``, split into the
  posted-collateral part ``min(Q_k(tau - 1), XE_k)`` and the replacement-cost part, and
  uncollateralised close-out exposure ``max(V^J_k(t_x), 0)``. ``V^J`` revalues the netting set
  at ``t_x`` with the index multiplied by ``1 + J`` when ``t_x >= tau``, the collateral
  balance unchanged (``marginbound.counterparty.close_out_exposure``).

Segregated independent amount posted by the fund is the fund's own property at a custodian
and enters no exposure. Exposures of the two netting sets are summed path by path, with no
netting across them; aggregate statistics come from the summed paths.

Statistics of a measure over days 0 to the horizon: expected exposure ``EE(t)``, the mean
across paths, with its standard error; potential future exposure ``PFE_q(t)``, the
empirical inverse-distribution quantile ``X_(ceil(q N))`` at 95% and 99%, with a
distribution-free two-sided order-statistic interval; the probability that exposure is
positive with its count, two-sided Wilson and Clopper-Pearson intervals and a one-sided
Clopper-Pearson upper bound; ``EPE = sum_t EE(t) w_t / sum_t w_t`` over days 1 to the
horizon, with ``w_t`` the calendar days from ``t`` to the next business day; and effective
expected positive exposure, the same average of the running maximum of ``EE`` from day 1.

Valuation and margin run in chunks of paths; every path's numbers depend only on that path,
so no result depends on the chunk size or on the order of the chunks.

Units: USD millions; rates as decimals; probabilities as decimals.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from types import MappingProxyType
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import stats

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.schema import (
    DerivativesAgreement,
    FundConfig,
    RoundingDirection,
    VariationMarginTerms,
)
from marginbound.config.timegrid import TimeGrid
from marginbound.counterparty.types import (
    CLOSE_OUT_PERIODS,
    HORIZON_DAYS,
    PFE_LEVELS,
    CloseOutExposure,
    CloseOutTiming,
    CounterpartyError,
    CounterpartyTimeline,
    NettingSetPaths,
    close_out_exposure,
)
from marginbound.counterparty.valuation import NettingSetValuation
from marginbound.instruments.context import InstrumentError, OvernightFixings
from marginbound.instruments.portfolio import Portfolio, build_portfolio
from marginbound.margin.variation import (
    GRID_TOLERANCE,
    MINIMUM_TRANSFER_TOLERANCE,
    month_segments,
    payment_through,
)
from marginbound.market.calendar import BusinessCalendar, simulation_grid
from marginbound.market.curves import SofrSpread
from marginbound.market.daycount import act_360
from marginbound.market.paths import MarketModel, MarketPaths, simulate
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.state import MarketState
from marginbound.market.streams import ROOT_SEED, PathBlock

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

AGGREGATE: Final = "aggregate"
"""Netting-set key of the sum of every netting set's exposure, path by path."""
DEFAULT_CHUNK_PATHS: Final = 10_000
"""Paths valued together; bounds the memory of the intermediate arrays."""
QUANTILE_CONFIDENCE: Final = 0.95
"""Two-sided confidence of the order-statistic interval of a quantile."""
PROPORTION_CONFIDENCE: Final = 0.95
"""Confidence of the intervals of the probability that exposure is positive: two-sided for
the Wilson and Clopper-Pearson intervals, one-sided for the upper bound."""
PFE_RELATIVE_WIDTH_TARGET: Final = 0.10
"""Precision target of a potential future exposure: an order-statistic interval no wider
than this share of the estimate, unless the estimate is the point mass at zero."""
BALANCE_RESIDUE: Final = 1e-12
"""A margin balance at or below this, USD millions, is representation residue and zero."""
INITIAL_STATE_TOLERANCE: Final = 1e-12
"""Largest accepted difference between the paths' day 0 and the as-of state."""


class ExposureMeasure(StrEnum):
    """Exposure measure of a netting set."""

    CURRENT = "current"
    """``max(V(t) - C(t), 0)`` at the close of ``t``."""
    CURRENT_UNCOLLATERALISED = "current_uncollateralised"
    """``max(V(t), 0)`` at the close of ``t``."""
    CLOSE_OUT = "close_out"
    """``XE(tau)`` for a default at the open of ``tau``."""
    CLOSE_OUT_POSTED_COLLATERAL = "close_out_posted_collateral"
    """``min(Q(tau - 1), XE(tau))``."""
    CLOSE_OUT_REPLACEMENT_COST = "close_out_replacement_cost"
    """``XE(tau) - min(Q(tau - 1), XE(tau))``."""
    CLOSE_OUT_UNCOLLATERALISED = "close_out_uncollateralised"
    """``max(V^J(t_x), 0)``."""

    @property
    def is_close_out(self) -> bool:
        """True for a measure of a default at the open of a day, which depends on the
        close-out period and the default-contingent move."""
        return self not in (ExposureMeasure.CURRENT, ExposureMeasure.CURRENT_UNCOLLATERALISED)


CURRENT_MEASURES: Final = (ExposureMeasure.CURRENT, ExposureMeasure.CURRENT_UNCOLLATERALISED)
CLOSE_OUT_MEASURES: Final = (
    ExposureMeasure.CLOSE_OUT,
    ExposureMeasure.CLOSE_OUT_POSTED_COLLATERAL,
    ExposureMeasure.CLOSE_OUT_REPLACEMENT_COST,
    ExposureMeasure.CLOSE_OUT_UNCOLLATERALISED,
)


# Configuration --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExposureConfiguration:
    """Contract terms and market conventions of an exposure-only run.

    Attributes:
        configuration: Fund configuration: trades and derivatives agreements.
        portfolio: Instruments built at the as-of close.
        grid: Business-day grid of the horizon and the close-out extension.
        calendar: Business calendar of payment and accrual dates.
        spread: Synthetic SOFR spread.
        initial: Market state at the as-of close (day 0).
        overnight_addon: Funding-spread add-on in force on each grid day, a level relative
            to the base overnight rate, simple ACT/360 decimal; zero on day 0.
        horizon: Last day on which a default can occur.
    """

    configuration: FundConfig
    portfolio: Portfolio
    grid: TimeGrid
    calendar: BusinessCalendar
    spread: SofrSpread
    initial: MarketState
    overnight_addon: tuple[float, ...]
    horizon: int = HORIZON_DAYS

    def __post_init__(self) -> None:
        if len(self.overnight_addon) != self.grid.last_day + 1:
            raise CounterpartyError(f"one add-on is needed per grid day 0..{self.grid.last_day}")
        if not all(math.isfinite(a) for a in self.overnight_addon) or self.overnight_addon[0]:
            raise CounterpartyError("add-ons are finite and zero on day 0")
        if self.initial.day != 0 or self.initial.date != self.grid.date_of(0):
            raise CounterpartyError("the initial state is day 0 on the grid's as-of date")
        if not 1 <= self.horizon < self.grid.last_day:
            raise CounterpartyError("the horizon must leave close-out days on the grid")
        first, last = self.grid.date_of(1), self.grid.date_of(self.grid.last_day)
        if self.portfolio.has_trade_cash_flow_between(first, last):
            raise CounterpartyError(
                "a trade cash flow falls inside the horizon or the close-out extension"
            )
        dealers = {agreement.dealer_id for agreement in self.configuration.agreements}
        missing = [d for d in self.portfolio.netting_sets if d not in dealers]
        if missing:
            raise CounterpartyError(f"netting sets without an agreement: {missing}")

    @classmethod
    def build(
        cls,
        configuration: FundConfig,
        parameters: ParameterFile,
        *,
        overnight_addon: Sequence[float] | None = None,
        spread: SofrSpread | None = None,
        horizon: int = HORIZON_DAYS,
    ) -> ExposureConfiguration:
        """Exposure configuration of a fund configuration at the parameter file's as-of
        close, on the configuration's grid.

        Args:
            configuration: Fund configuration.
            parameters: Calibrated parameter file: as-of curve, overnight rate and spread.
            overnight_addon: Add-on in force on each grid day; zero when None.
            spread: SOFR spread, for a spread sensitivity; the parameter file's when None.
            horizon: Last default day.

        Raises:
            CounterpartyError: If the instruments cannot be built or a term is invalid.
        """
        grid = simulation_grid(configuration.time)
        initial = MarketState.from_parameters(parameters, configuration.equity.index_level)
        addon = (0.0,) * (grid.last_day + 1) if overnight_addon is None else overnight_addon
        return cls._assemble(
            configuration,
            grid,
            initial,
            sofr_spread_from_parameters(parameters) if spread is None else spread,
            tuple(float(a) for a in addon),
            horizon,
        )

    @classmethod
    def from_model(
        cls,
        configuration: FundConfig,
        model: MarketModel,
        spread: SofrSpread,
        *,
        horizon: int = HORIZON_DAYS,
    ) -> ExposureConfiguration:
        """Exposure configuration on a market model's grid, as-of state and add-ons.

        Raises:
            CounterpartyError: If the instruments cannot be built or a term is invalid.
        """
        return cls._assemble(
            configuration, model.grid, model.initial, spread, model.overnight_addon, horizon
        )

    @classmethod
    def _assemble(
        cls,
        configuration: FundConfig,
        grid: TimeGrid,
        initial: MarketState,
        spread: SofrSpread,
        overnight_addon: tuple[float, ...],
        horizon: int,
    ) -> ExposureConfiguration:
        calendar = BusinessCalendar.from_time_settings(configuration.time)
        try:
            portfolio = build_portfolio(configuration, initial, spread, calendar)
        except InstrumentError as error:
            raise CounterpartyError(f"instruments cannot be built: {error}") from error
        return cls(
            configuration, portfolio, grid, calendar, spread, initial, overnight_addon, horizon
        )

    @property
    def dealers(self) -> tuple[str, ...]:
        """Netting sets, in portfolio order."""
        return self.portfolio.netting_sets

    @property
    def dates(self) -> tuple[dt.date, ...]:
        """Grid dates, day 0 to the last day."""
        return self.grid.dates

    @property
    def last_day(self) -> int:
        """Last grid day."""
        return self.grid.last_day

    def overnight_rates(self) -> FloatArray:
        """Overnight rate in force on each grid day, simple ACT/360 decimal, shape
        (days + 1,)."""
        base = self.initial.base_overnight_rate
        return np.array([base + addon for addon in self.overnight_addon])

    def fixings(self) -> OvernightFixings:
        """Overnight fixings: the rate in force on each grid day."""
        rates = self.overnight_rates()
        return OvernightFixings({day: float(rates[i]) for i, day in enumerate(self.dates)})

    def timeline(self) -> CounterpartyTimeline:
        """Counterparty timeline of the grid and horizon."""
        return CounterpartyTimeline(self.dates, self.horizon)

    def agreement(self, dealer: str) -> DerivativesAgreement:
        """Derivatives agreement of a dealer.

        Raises:
            CounterpartyError: If the dealer has no agreement.
        """
        for agreement in self.configuration.agreements:
            if agreement.dealer_id == dealer:
                return agreement
        raise CounterpartyError(f"no agreement with dealer {dealer!r}")

    def timing(self, dealer: str, margin_period: int | None = None) -> CloseOutTiming:
        """Close-out timing of a dealer's agreement; ``margin_period`` replaces ``M``."""
        return CloseOutTiming.from_terms(self.agreement(dealer).close_out, margin_period)

    def valuation(self, dealer: str) -> NettingSetValuation:
        """Vectorised valuation of a dealer's trades on the grid."""
        return NettingSetValuation.build(
            self.portfolio,
            dealer,
            self.dates,
            self.initial.node_maturities_years,
            self.spread,
            self.calendar,
            self.fixings(),
        )


# Variation margin -----------------------------------------------------------------------------


def _round(amount: FloatArray, increment: float, direction: RoundingDirection) -> FloatArray:
    """``amount`` rounded up or down to a multiple of ``increment``, with the representation
    guard of the margin component."""
    units = amount / increment
    if direction is RoundingDirection.UP:
        whole = np.ceil(units - GRID_TOLERANCE)
    else:
        whole = np.floor(units + GRID_TOLERANCE)
    rounded: FloatArray = np.maximum(whole, 0.0) * increment
    return rounded


def margin_transfers(
    terms: VariationMarginTerms,
    value: FloatArray,
    received: FloatArray,
    posted: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Balances ``(R_k, Q_k)`` after the call on one valuation close, path by path.

    The required balance is ``V`` less the threshold towards zero; the unrounded transfer
    ``X = required - (R - Q)``. No transfer when ``|X|`` is zero or below the minimum
    transfer amount. Otherwise a balance of the opposite sign is returned in full when
    ``|X|`` reaches it, else ``|X|`` is returned rounded by the return rounding (at most the
    balance); the rest is a new delivery rounded by the delivery rounding.

    Args:
        terms: Variation-margin terms.
        value: ``V_k`` at the valuation close, shape (paths,).
        received: ``R_k`` before the call, shape (paths,).
        posted: ``Q_k`` before the call, shape (paths,).

    Raises:
        CounterpartyError: If an input is not finite, a balance is negative or both balances
            of a path are positive.
    """
    if not (np.all(np.isfinite(value)) and np.all(np.isfinite(received))):
        raise CounterpartyError("netting-set values and balances must be finite")
    if not np.all(np.isfinite(posted)) or np.any(received < 0.0) or np.any(posted < 0.0):
        raise CounterpartyError("margin balances are finite and non-negative")
    if np.any((received > 0.0) & (posted > 0.0)):
        raise CounterpartyError("margin received and margin posted cannot both be non-zero")
    threshold = terms.threshold
    required = np.where(
        value > threshold,
        value - threshold,
        np.where(value < -threshold, value + threshold, 0.0),
    )
    unrounded = required - (received - posted)
    to_fund = unrounded > 0.0
    size = np.abs(unrounded)
    moves = (size != 0.0) & ~(size < terms.minimum_transfer_amount - MINIMUM_TRANSFER_TOLERANCE)
    opposite = np.where(to_fund, posted, received)
    full = moves & (opposite > 0.0) & (size >= opposite)
    partial = moves & (opposite > 0.0) & ~(size >= opposite)
    returned = np.where(
        full,
        opposite,
        np.where(
            partial,
            np.minimum(_round(size, terms.rounding, terms.return_rounding), opposite),
            0.0,
        ),
    )
    rest = np.where(full, size - opposite, np.where(partial, 0.0, np.where(moves, size, 0.0)))
    delivered = np.where(
        rest > 0.0, _round(np.maximum(rest, 0.0), terms.rounding, terms.delivery_rounding), 0.0
    )
    received_after = np.where(to_fund, received + delivered, received - returned)
    posted_after = np.where(to_fund, posted - returned, posted + delivered)
    return received_after, posted_after


def _clean(balance: FloatArray) -> FloatArray:
    cleaned: FloatArray = np.where(balance > BALANCE_RESIDUE, balance, 0.0)
    return cleaned


@dataclass(frozen=True, slots=True)
class CollateralPaths:
    """Variation-margin balances and unpaid collateral interest of one netting set.

    Attributes:
        received: ``R_k(t)`` after the settlements of ``t``, shape (paths, days + 1).
        posted: ``Q_k(t)`` after the settlements of ``t``, same shape.
        unpaid_at_open: ``U_k(t)`` at the open of ``t``, after the open's accrual.
    """

    received: FloatArray
    posted: FloatArray
    unpaid_at_open: FloatArray

    @property
    def collateral(self) -> FloatArray:
        """``C_k(t) = R_k(t) - Q_k(t)``."""
        balance: FloatArray = self.received - self.posted
        return balance


def collateral_paths(
    agreement: DerivativesAgreement,
    dates: Sequence[dt.date],
    overnight_rates: FloatArray,
    value: FloatArray,
) -> CollateralPaths:
    """Variation margin and collateral interest of a netting set whose parties perform.

    Args:
        agreement: The dealer's derivatives agreement.
        dates: Grid dates, day 0 to the last day.
        overnight_rates: Overnight rate in force on each grid day, shape (days + 1,).
        value: ``V_k(t)``, shape (paths, days + 1).

    Raises:
        CounterpartyError: If the shapes disagree or an input is not finite.
    """
    terms = agreement.variation_margin
    n_days = len(dates) - 1
    if value.ndim != 2 or value.shape[1] != n_days + 1:
        raise CounterpartyError(f"values must have shape (paths, {n_days + 1})")
    if overnight_rates.shape != (n_days + 1,) or not np.all(np.isfinite(overnight_rates)):
        raise CounterpartyError("one finite overnight rate is needed per grid day")
    rows = value.shape[0]
    received = np.zeros((rows, n_days + 1))
    posted = np.zeros((rows, n_days + 1))
    unpaid = np.zeros((rows, n_days + 1))
    payment_day = terms.interest_payment.day
    paid_through = payment_through(terms.interest_payment.date, terms.interest_payment_month_offset)
    accrued: dict[str, FloatArray] = {}
    balance_r = np.zeros(rows)
    balance_q = np.zeros(rows)
    for day in range(1, n_days + 1):
        rate = float(overnight_rates[day - 1]) + terms.interest_spread
        for month, first, last in month_segments(dates[day - 1], dates[day]):
            fraction = act_360(first, last)
            amount = balance_q * rate * fraction - balance_r * rate * fraction
            accrued[month] = accrued[month] + amount if month in accrued else amount
        total = np.zeros(rows)
        for month in sorted(accrued):
            total = total + accrued[month]
        unpaid[:, day] = total
        balance_r, balance_q = margin_transfers(
            terms, value[:, day - 1], _clean(balance_r), _clean(balance_q)
        )
        received[:, day] = balance_r
        posted[:, day] = balance_q
        if day == payment_day:
            accrued = {m: a for m, a in accrued.items() if m > paid_through}
    return CollateralPaths(received, posted, unpaid)


# Netting-set paths ----------------------------------------------------------------------------


def _check_paths(setting: ExposureConfiguration, paths: MarketPaths) -> None:
    if paths.dates != setting.dates:
        raise CounterpartyError("the market paths must cover the configuration's grid")
    if tuple(paths.node_years) != tuple(setting.initial.node_maturities_years):
        raise CounterpartyError("the market paths' node maturities differ from the as-of state")
    ids = np.asarray(paths.path_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise CounterpartyError("path identifiers are a one-dimensional integer array")
    rows = ids.shape[0]
    if paths.node_rates.shape != (rows, len(setting.dates), len(paths.node_years)):
        raise CounterpartyError("node rates must have shape (paths, days + 1, nodes)")
    if paths.equity_index.shape != (rows, len(setting.dates)):
        raise CounterpartyError("the equity index must have shape (paths, days + 1)")
    if not (np.all(np.isfinite(paths.node_rates)) and np.all(np.isfinite(paths.equity_index))):
        raise CounterpartyError("market paths must be finite")
    if np.any(paths.equity_index <= 0.0):
        raise CounterpartyError("the equity index must be positive")
    if rows:
        initial = np.asarray(setting.initial.node_rates)
        node_gap = np.max(np.abs(paths.node_rates[:, 0, :] - initial))
        index_gap = np.max(np.abs(paths.equity_index[:, 0] - setting.initial.equity_index))
        if max(float(node_gap), float(index_gap)) > INITIAL_STATE_TOLERANCE:
            raise CounterpartyError("day 0 of the market paths differs from the as-of state")


def _chunk_size(chunk_size: int) -> int:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise CounterpartyError(f"a chunk holds at least one path, got {chunk_size!r}")
    return chunk_size


def netting_set_paths(
    setting: ExposureConfiguration,
    market_paths: MarketPaths,
    *,
    chunk_size: int = DEFAULT_CHUNK_PATHS,
) -> dict[str, NettingSetPaths]:
    """Value, collateral, margin posted, unpaid interest and equity exposure of every
    netting set along the market paths, by dealer in portfolio order.

    Raises:
        CounterpartyError: If the paths do not match the configuration or are not finite,
            or the chunk size is not a positive integer.
    """
    size = _chunk_size(chunk_size)
    _check_paths(setting, market_paths)
    rows = market_paths.n_paths
    columns = len(setting.dates)
    rates = setting.overnight_rates()
    ids = np.asarray(market_paths.path_ids, dtype=np.int64)
    result: dict[str, NettingSetPaths] = {}
    for dealer in setting.dealers:
        valuation = setting.valuation(dealer)
        agreement = setting.agreement(dealer)
        value = np.zeros((rows, columns))
        posted = np.zeros((rows, columns))
        collateral = np.zeros((rows, columns))
        unpaid = np.zeros((rows, columns))
        exposure = np.zeros((rows, columns))
        for start in range(0, rows, size):
            stop = min(start + size, rows)
            node_rates = market_paths.node_rates[start:stop]
            equity = market_paths.equity_index[start:stop]
            chunk_value = valuation.values(node_rates, equity)
            margin = collateral_paths(agreement, setting.dates, rates, chunk_value)
            value[start:stop] = chunk_value
            posted[start:stop] = margin.posted
            collateral[start:stop] = margin.collateral
            unpaid[start:stop] = margin.unpaid_at_open
            exposure[start:stop] = valuation.equity_exposure(equity)
        result[dealer] = NettingSetPaths(
            dealer=dealer,
            path_ids=ids.copy(),
            value=value,
            collateral=collateral,
            posted=posted,
            unpaid_at_open=unpaid,
            equity_exposure=exposure,
        )
    return result


# Series ---------------------------------------------------------------------------------------


def exposure_series(
    paths: NettingSetPaths,
    measure: ExposureMeasure,
    timing: CloseOutTiming | None = None,
    *,
    horizon: int = HORIZON_DAYS,
    jump: float = 0.0,
) -> FloatArray:
    """Exposure of one netting set on each path for days 0 to the horizon, shape
    (paths, horizon + 1).

    A current measure is indexed by the close; a close-out measure by the default day, with
    column 0 zero, and needs the close-out timing.

    Raises:
        CounterpartyError: If a close-out measure has no timing or the paths are too short.
    """
    if not measure.is_close_out:
        if paths.n_days < horizon:
            raise CounterpartyError("the paths end before the horizon")
        if measure is ExposureMeasure.CURRENT:
            return paths.current_exposure()[:, : horizon + 1]
        return paths.uncollateralised_exposure()[:, : horizon + 1]
    if timing is None:
        raise CounterpartyError(f"{measure.value} needs the close-out timing")
    return _close_out_part(close_out_exposure(paths, timing, horizon, jump), measure)


def _close_out_part(exposure: CloseOutExposure, measure: ExposureMeasure) -> FloatArray:
    if measure is ExposureMeasure.CLOSE_OUT:
        return exposure.collateralised
    if measure is ExposureMeasure.CLOSE_OUT_POSTED_COLLATERAL:
        return exposure.posted_part
    if measure is ExposureMeasure.CLOSE_OUT_REPLACEMENT_COST:
        return exposure.replacement_part
    return exposure.uncollateralised


# Statistics -----------------------------------------------------------------------------------


def quantile_rank(level: float, n_paths: int) -> int:
    """1-based rank ``ceil(q N)`` of the empirical inverse-distribution quantile, with ``q``
    read as the decimal it is written as.

    Raises:
        CounterpartyError: If the level is not in (0, 1) or there is no path.
    """
    if not (math.isfinite(level) and 0.0 < level < 1.0):
        raise CounterpartyError(f"a quantile level is in (0, 1), got {level!r}")
    if n_paths < 1:
        raise CounterpartyError("a quantile needs at least one path")
    return max(1, math.ceil(Fraction(repr(float(level))) * n_paths))


def order_statistic_ranks(
    level: float, n_paths: int, confidence: float = QUANTILE_CONFIDENCE
) -> tuple[int | None, int | None, float]:
    """Ranks ``(l, u)`` of the distribution-free two-sided interval
    ``[X_(l), X_(u)]`` for the ``level`` quantile, and its exact coverage.

    With ``B ~ Binomial(N, q)``: ``l`` is the largest rank with ``P(B <= l - 1) <= a / 2``
    and ``u`` the smallest with ``P(B <= u - 1) >= 1 - a / 2``, ``a = 1 - confidence``;
    ``P(X_(l) <= xi_q <= X_(u)) >= P(l <= B <= u - 1) >= confidence``. A bound with no
    order statistic among the ``N`` paths is None: the interval is unbounded on that side
    and its coverage is computed with ``l = 0`` or ``u = N + 1``.

    Raises:
        CounterpartyError: If an input is out of range.
    """
    quantile_rank(level, n_paths)
    if not (math.isfinite(confidence) and 0.0 < confidence < 1.0):
        raise CounterpartyError(f"a confidence is in (0, 1), got {confidence!r}")
    tail = (1.0 - confidence) / 2.0
    law = stats.binom(n_paths, level)
    k = int(law.ppf(tail))
    while k >= 0 and float(law.cdf(k)) > tail:
        k -= 1
    while k + 1 <= n_paths and float(law.cdf(k + 1)) <= tail:
        k += 1
    lower = k + 1
    m = int(law.ppf(1.0 - tail))
    while m > 0 and float(law.cdf(m - 1)) >= 1.0 - tail:
        m -= 1
    while float(law.cdf(m)) < 1.0 - tail:
        m += 1
    upper = m + 1
    low_rank = lower if lower >= 1 else None
    high_rank = upper if upper <= n_paths else None
    coverage = float(law.cdf(min(upper, n_paths + 1) - 1)) - (
        float(law.cdf(lower - 1)) if lower >= 1 else 0.0
    )
    return low_rank, high_rank, coverage


@dataclass(frozen=True, slots=True)
class QuantileProfile:
    """Potential future exposure at one level for each day.

    Attributes:
        level: ``q``.
        confidence: Two-sided confidence of the order-statistic interval.
        rank: 1-based rank ``ceil(q N)`` of the estimate.
        lower_rank: Rank of the interval's lower bound; None when unbounded below.
        upper_rank: Rank of the interval's upper bound; None when unbounded above.
        coverage: Exact coverage of the interval for a continuous law.
        value: ``PFE_q(t) = X_(rank)``, shape (horizon + 1,).
        lower: ``X_(lower_rank)``; ``-inf`` when unbounded.
        upper: ``X_(upper_rank)``; ``+inf`` when unbounded.
    """

    level: float
    confidence: float
    rank: int
    lower_rank: int | None
    upper_rank: int | None
    coverage: float
    value: FloatArray
    lower: FloatArray
    upper: FloatArray

    def relative_width(self) -> FloatArray:
        """``(upper - lower) / value``; NaN where the estimate is zero."""
        width = self.upper - self.lower
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio: FloatArray = np.where(self.value > 0.0, width / self.value, np.nan)
        return ratio

    def precision_met(self, target: float = PFE_RELATIVE_WIDTH_TARGET) -> BoolArray:
        """True where the interval is no wider than ``target`` times the estimate, or where
        the estimate is zero (the point mass at zero is then reported)."""
        width = self.upper - self.lower
        met: BoolArray = (self.value == 0.0) | (
            np.isfinite(width) & (self.value > 0.0) & (width <= target * self.value)
        )
        return met


@dataclass(frozen=True, slots=True)
class ProportionProfile:
    """Probability that exposure is positive for each day.

    Attributes:
        n_paths: Paths.
        count: Paths with positive exposure, shape (horizon + 1,).
        share: ``count / n_paths``.
        confidence: Confidence of the intervals.
        wilson_lower: Two-sided Wilson score interval, lower bound (display).
        wilson_upper: Its upper bound.
        clopper_pearson_lower: Two-sided Clopper-Pearson interval, lower bound (claims).
        clopper_pearson_upper: Its upper bound.
        upper_bound: One-sided Clopper-Pearson upper bound; with no positive path it is the
            statement made, never zero.
    """

    n_paths: int
    count: IntArray
    share: FloatArray
    confidence: float
    wilson_lower: FloatArray
    wilson_upper: FloatArray
    clopper_pearson_lower: FloatArray
    clopper_pearson_upper: FloatArray
    upper_bound: FloatArray

    @property
    def zero_mass(self) -> FloatArray:
        """Probability that exposure is zero: ``1 - share``."""
        mass: FloatArray = 1.0 - self.share
        return mass


def proportion_profile(
    count: IntArray, n_paths: int, confidence: float = PROPORTION_CONFIDENCE
) -> ProportionProfile:
    """Share with its Wilson and Clopper-Pearson intervals and one-sided upper bound.

    Raises:
        CounterpartyError: If there is no path or a count is out of range.
    """
    counts = np.asarray(count, dtype=np.int64)
    if n_paths < 1 or np.any(counts < 0) or np.any(counts > n_paths):
        raise CounterpartyError("counts are between 0 and a positive number of paths")
    if not (math.isfinite(confidence) and 0.0 < confidence < 1.0):
        raise CounterpartyError(f"a confidence is in (0, 1), got {confidence!r}")
    n = float(n_paths)
    share = counts / n
    alpha = 1.0 - confidence
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    denominator = 1.0 + z * z / n
    centre = (share + z * z / (2.0 * n)) / denominator
    half = z * np.sqrt(share * (1.0 - share) / n + z * z / (4.0 * n * n)) / denominator
    k = counts.astype(np.float64)
    some = counts > 0
    short = counts < n_paths
    lower_a = np.where(some, k, 1.0)
    upper_b = np.where(short, n - k, 1.0)
    cp_lower = np.where(some, stats.beta.ppf(alpha / 2.0, lower_a, n - k + 1.0), 0.0)
    cp_upper = np.where(short, stats.beta.ppf(1.0 - alpha / 2.0, k + 1.0, upper_b), 1.0)
    bound = np.where(short, stats.beta.ppf(confidence, k + 1.0, upper_b), 1.0)
    return ProportionProfile(
        n_paths=n_paths,
        count=counts,
        share=share,
        confidence=confidence,
        wilson_lower=np.maximum(centre - half, 0.0),
        wilson_upper=np.minimum(centre + half, 1.0),
        clopper_pearson_lower=np.asarray(cp_lower, dtype=np.float64),
        clopper_pearson_upper=np.asarray(cp_upper, dtype=np.float64),
        upper_bound=np.asarray(bound, dtype=np.float64),
    )


def weighted_average(profile: FloatArray, weights: FloatArray) -> float:
    """``sum_{t >= 1} profile(t) w_t / sum_{t >= 1} w_t``, column 0 excluded.

    Raises:
        CounterpartyError: If the shapes differ or the weights do not sum to a positive
            number.
    """
    if profile.shape != weights.shape or profile.ndim != 1 or profile.shape[0] < 2:
        raise CounterpartyError("a profile and its weights have the same days")
    total = math.fsum(float(w) for w in weights[1:])
    if not total > 0.0:
        raise CounterpartyError("the weights must sum to a positive number")
    return math.fsum(float(e) * float(w) for e, w in zip(profile[1:], weights[1:], strict=True)) / (
        total
    )


def effective_profile(expected: FloatArray) -> FloatArray:
    """Effective expected exposure: ``max_{1 <= s <= t} EE(s)`` for ``t >= 1``, 0 at day 0."""
    effective = np.zeros(expected.shape)
    if expected.shape[0] > 1:
        effective[1:] = np.maximum.accumulate(expected[1:])
    return effective


@dataclass(frozen=True, slots=True)
class ExposureKey:
    """Identifies an exposure profile.

    Attributes:
        netting_set: Dealer, or ``AGGREGATE``.
        measure: Exposure measure.
        margin_period: Close-out period ``M`` of a close-out measure; None for a current one.
        jump: Default-contingent move ``J`` of a close-out measure; 0 for a current one.
    """

    netting_set: str
    measure: ExposureMeasure
    margin_period: int | None
    jump: float


@dataclass(frozen=True, slots=True)
class ExposureProfile:
    """Statistics of one exposure measure across paths, for days 0 to the horizon.

    Attributes:
        key: Netting set, measure, close-out period and default-contingent move.
        n_paths: Paths.
        expected: ``EE(t)``, shape (horizon + 1,).
        expected_standard_error: Sample standard deviation over ``sqrt(N)``; NaN for one
            path.
        quantiles: Potential future exposure at each level.
        positive: Probability that exposure is positive.
        weights: ``w_t``, calendar days from ``t`` to the next business day; 0 at day 0.
        epe: Expected positive exposure ``sum_t EE(t) w_t / sum_t w_t`` over days 1 to the
            horizon.
        effective_expected: Effective expected exposure, the running maximum of ``EE`` from
            day 1; 0 at day 0.
        effective_epe: Effective expected positive exposure, the same average of the
            effective expected exposure.
    """

    key: ExposureKey
    n_paths: int
    expected: FloatArray
    expected_standard_error: FloatArray
    quantiles: tuple[QuantileProfile, ...]
    positive: ProportionProfile
    weights: FloatArray
    epe: float
    effective_expected: FloatArray
    effective_epe: float

    def quantile(self, level: float) -> QuantileProfile:
        """Potential future exposure at a level.

        Raises:
            CounterpartyError: If the level was not computed.
        """
        for item in self.quantiles:
            if item.level == level:
                return item
        raise CounterpartyError(f"no quantile at level {level}")


def exposure_profile(
    series: FloatArray,
    weights: FloatArray,
    key: ExposureKey,
    *,
    levels: Sequence[float] = PFE_LEVELS,
    quantile_confidence: float = QUANTILE_CONFIDENCE,
    proportion_confidence: float = PROPORTION_CONFIDENCE,
) -> ExposureProfile:
    """Statistics of an exposure series of shape (paths, horizon + 1).

    Raises:
        CounterpartyError: If the series is empty, not finite or negative, or its days
            differ from the weights.
    """
    values = np.asarray(series, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != weights.shape[0]:
        raise CounterpartyError("an exposure series has shape (paths >= 1, horizon + 1)")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise CounterpartyError("exposures are finite and non-negative")
    n = values.shape[0]
    expected = values.mean(axis=0)
    if n > 1:
        standard_error = values.std(axis=0, ddof=1) / math.sqrt(n)
    else:
        standard_error = np.full(values.shape[1], np.nan)
    targets = []
    needed: set[int] = set()
    for level in levels:
        rank = quantile_rank(level, n)
        lower, upper, coverage = order_statistic_ranks(level, n, quantile_confidence)
        targets.append((float(level), rank, lower, upper, coverage))
        needed.update(r - 1 for r in (rank, lower, upper) if r is not None)
    ordered = np.partition(values, sorted(needed), axis=0) if needed else values
    quantiles = tuple(
        QuantileProfile(
            level=level,
            confidence=quantile_confidence,
            rank=rank,
            lower_rank=lower,
            upper_rank=upper,
            coverage=coverage,
            value=ordered[rank - 1].copy(),
            lower=ordered[lower - 1].copy()
            if lower is not None
            else np.full(values.shape[1], -np.inf),
            upper=ordered[upper - 1].copy()
            if upper is not None
            else np.full(values.shape[1], np.inf),
        )
        for level, rank, lower, upper, coverage in targets
    )
    positive = proportion_profile(
        np.count_nonzero(values > 0.0, axis=0).astype(np.int64), n, proportion_confidence
    )
    effective = effective_profile(expected)
    return ExposureProfile(
        key=key,
        n_paths=n,
        expected=expected,
        expected_standard_error=standard_error,
        quantiles=quantiles,
        positive=positive,
        weights=np.asarray(weights, dtype=np.float64).copy(),
        epe=weighted_average(expected, weights),
        effective_expected=effective,
        effective_epe=weighted_average(effective, weights),
    )


# Result -----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExposureResult:
    """Exposure profiles of an exposure-only run.

    Attributes:
        path_ids: Global path identifiers, shape (paths,).
        dates: Grid dates, day 0 to the last day.
        horizon: Last default day and last day of the profiles.
        margin_periods: Close-out periods of the close-out measures.
        moves: Default-contingent moves of the close-out measures.
        levels: Potential-future-exposure levels.
        netting_sets: Per-path arrays of each netting set, by dealer.
        timings: Close-out timing of each dealer's agreement at its own ``M``.
        profiles: Statistics of every measure, by key.
    """

    path_ids: IntArray
    dates: tuple[dt.date, ...]
    horizon: int
    margin_periods: tuple[int, ...]
    moves: tuple[float, ...]
    levels: tuple[float, ...]
    netting_sets: Mapping[str, NettingSetPaths]
    timings: Mapping[str, CloseOutTiming]
    profiles: Mapping[ExposureKey, ExposureProfile]

    @property
    def n_paths(self) -> int:
        """Paths."""
        return int(self.path_ids.shape[0])

    @property
    def dealers(self) -> tuple[str, ...]:
        """Netting sets, in portfolio order."""
        return tuple(self.netting_sets)

    def timing(self, dealer: str, margin_period: int) -> CloseOutTiming:
        """Close-out timing of a dealer at a close-out period.

        Raises:
            CounterpartyError: If the dealer is unknown.
        """
        if dealer not in self.timings:
            raise CounterpartyError(f"no netting set {dealer!r}")
        return dataclasses.replace(self.timings[dealer], margin_period=margin_period)

    def close_out(self, dealer: str, margin_period: int, jump: float = 0.0) -> CloseOutExposure:
        """Close-out exposure of a netting set for a default on each day of the horizon."""
        return close_out_exposure(
            self.netting_sets[dealer], self.timing(dealer, margin_period), self.horizon, jump
        )

    def series(
        self,
        measure: ExposureMeasure,
        netting_set: str = AGGREGATE,
        margin_period: int | None = None,
        jump: float = 0.0,
    ) -> FloatArray:
        """Per-path exposure of a measure, shape (paths, horizon + 1); the aggregate is the
        path-by-path sum over netting sets.

        Raises:
            CounterpartyError: If the netting set is unknown or a close-out measure has no
                close-out period.
        """
        if measure.is_close_out and margin_period is None:
            raise CounterpartyError(f"{measure.value} needs a close-out period")
        dealers = self.dealers if netting_set == AGGREGATE else (netting_set,)
        total = np.zeros((self.n_paths, self.horizon + 1))
        for dealer in dealers:
            if dealer not in self.netting_sets:
                raise CounterpartyError(f"no netting set {dealer!r}")
            timing = (
                self.timing(dealer, margin_period)
                if measure.is_close_out and margin_period is not None
                else None
            )
            total = total + exposure_series(
                self.netting_sets[dealer], measure, timing, horizon=self.horizon, jump=jump
            )
        return total

    def profile(
        self,
        measure: ExposureMeasure,
        netting_set: str = AGGREGATE,
        margin_period: int | None = None,
        jump: float = 0.0,
    ) -> ExposureProfile:
        """Profile of a measure; ``margin_period`` and ``jump`` apply to close-out
        measures only.

        Raises:
            CounterpartyError: If the profile was not computed.
        """
        key = _key(netting_set, measure, margin_period, jump)
        try:
            return self.profiles[key]
        except KeyError:
            raise CounterpartyError(f"no exposure profile {key}") from None

    def keys(self) -> Iterator[ExposureKey]:
        """Keys of every profile, in computation order."""
        return iter(self.profiles)


def _key(
    netting_set: str, measure: ExposureMeasure, margin_period: int | None, jump: float
) -> ExposureKey:
    if measure.is_close_out:
        if margin_period is None:
            raise CounterpartyError(f"{measure.value} needs a close-out period")
        return ExposureKey(netting_set, measure, int(margin_period), float(jump))
    return ExposureKey(netting_set, measure, None, 0.0)


def _periods(margin_periods: Sequence[int]) -> tuple[int, ...]:
    periods = tuple(margin_periods)
    if not periods or len(set(periods)) != len(periods):
        raise CounterpartyError("close-out periods are distinct and at least one is given")
    for period in periods:
        if isinstance(period, bool) or not isinstance(period, int) or period < 1:
            raise CounterpartyError(f"a close-out period is a positive integer, got {period!r}")
    return periods


def _moves(moves: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(move) for move in moves)
    if not values or len(set(values)) != len(values):
        raise CounterpartyError("default-contingent moves are distinct and at least one is given")
    for move in values:
        if not (math.isfinite(move) and move > -1.0):
            raise CounterpartyError("a default-contingent move is finite and above -100%")
    return values


def _levels(levels: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(level) for level in levels)
    if len(set(values)) != len(values):
        raise CounterpartyError("quantile levels are distinct")
    for level in values:
        quantile_rank(level, 1)
    return values


def profiles_of(
    netting_sets: Mapping[str, NettingSetPaths],
    timings: Mapping[str, CloseOutTiming],
    timeline: CounterpartyTimeline,
    *,
    margin_periods: Sequence[int] = CLOSE_OUT_PERIODS,
    moves: Sequence[float] = (0.0,),
    levels: Sequence[float] = PFE_LEVELS,
) -> ExposureResult:
    """Exposure profiles of netting-set paths: every measure for each netting set and for
    their path-by-path sum, at every close-out period and default-contingent move.

    Raises:
        CounterpartyError: If the netting sets disagree in paths or days, or an argument is
            invalid.
    """
    if not netting_sets:
        raise CounterpartyError("at least one netting set is needed")
    dealers = tuple(netting_sets)
    if set(timings) != set(dealers):
        raise CounterpartyError("one close-out timing is needed per netting set")
    first = netting_sets[dealers[0]]
    for paths in netting_sets.values():
        if not np.array_equal(paths.path_ids, first.path_ids) or paths.n_days != first.n_days:
            raise CounterpartyError("netting sets must cover the same paths and days")
    if first.path_ids.shape[0] < 1:
        raise CounterpartyError("an exposure profile needs at least one path")
    if first.n_days != timeline.last_day:
        raise CounterpartyError("the netting-set paths must cover the timeline")
    result = ExposureResult(
        path_ids=np.asarray(first.path_ids, dtype=np.int64).copy(),
        dates=timeline.dates,
        horizon=timeline.horizon,
        margin_periods=_periods(margin_periods),
        moves=_moves(moves),
        levels=_levels(levels),
        netting_sets=MappingProxyType(dict(netting_sets)),
        timings=MappingProxyType(dict(timings)),
        profiles=MappingProxyType({}),
    )
    weights = timeline.epe_weights()
    profiles: dict[ExposureKey, ExposureProfile] = {}
    variants: list[tuple[ExposureMeasure, int | None, float]] = [
        (measure, None, 0.0) for measure in CURRENT_MEASURES
    ]
    variants.extend(
        (measure, period, move)
        for period in result.margin_periods
        for move in result.moves
        for measure in CLOSE_OUT_MEASURES
    )
    for measure, period, move in variants:
        for netting_set in (*dealers, AGGREGATE):
            key = _key(netting_set, measure, period, move)
            series = result.series(measure, netting_set, period, move)
            profiles[key] = exposure_profile(series, weights, key, levels=result.levels)
    return dataclasses.replace(result, profiles=MappingProxyType(profiles))


def exposure_profiles(
    configuration: ExposureConfiguration,
    market_paths: MarketPaths,
    *,
    margin_periods: Sequence[int] = CLOSE_OUT_PERIODS,
    moves: Sequence[float] = (0.0,),
    levels: Sequence[float] = PFE_LEVELS,
    chunk_size: int = DEFAULT_CHUNK_PATHS,
) -> ExposureResult:
    """Exposure-only run on market paths: no default and no fund failure.

    Args:
        configuration: Contract terms and market conventions.
        market_paths: Market paths on the configuration's grid (horizon and extension).
        margin_periods: Close-out periods ``M`` of the close-out measures (1, 5 and 10 by
            default).
        moves: Default-contingent equity moves ``J`` of the close-out measures.
        levels: Potential-future-exposure levels.
        chunk_size: Paths valued together.

    Raises:
        CounterpartyError: If the paths do not match the configuration or an argument is
            invalid.
    """
    _periods(margin_periods)
    _moves(moves)
    _levels(levels)
    netting_sets = netting_set_paths(configuration, market_paths, chunk_size=chunk_size)
    timings = {dealer: configuration.timing(dealer) for dealer in netting_sets}
    return profiles_of(
        netting_sets,
        timings,
        configuration.timeline(),
        margin_periods=margin_periods,
        moves=moves,
        levels=levels,
    )


def simulated_exposure_profiles(
    configuration: ExposureConfiguration,
    model: MarketModel,
    block: PathBlock,
    *,
    margin_periods: Sequence[int] = CLOSE_OUT_PERIODS,
    moves: Sequence[float] = (0.0,),
    levels: Sequence[float] = PFE_LEVELS,
    chunk_size: int = DEFAULT_CHUNK_PATHS,
    root_seed: int = ROOT_SEED,
) -> ExposureResult:
    """Exposure-only run on a block of simulated paths, generated chunk by chunk so that
    only the netting-set arrays of the whole block are held at once.

    Raises:
        CounterpartyError: If the model's grid or as-of state differ from the
            configuration's, or an argument is invalid.
    """
    size = _chunk_size(chunk_size)
    _periods(margin_periods)
    _moves(moves)
    _levels(levels)
    if model.grid.dates != configuration.dates or model.initial != configuration.initial:
        raise CounterpartyError("the market model's grid or as-of state differ")
    if model.overnight_addon != configuration.overnight_addon:
        raise CounterpartyError("the market model's overnight add-ons differ")
    if block.count < 1:
        raise CounterpartyError("an exposure-only run needs at least one path")
    shape = (block.count, len(configuration.dates))
    names = ("value", "collateral", "posted", "unpaid_at_open", "equity_exposure")
    arrays = {dealer: {name: np.zeros(shape) for name in names} for dealer in configuration.dealers}
    filled = 0
    for chunk in block.chunks(size):
        paths = simulate(model, chunk, root_seed=root_seed)
        stop = filled + paths.n_paths
        for dealer, item in netting_set_paths(configuration, paths, chunk_size=size).items():
            for name in names:
                arrays[dealer][name][filled:stop] = getattr(item, name)
        filled = stop
    netting_sets = {
        dealer: NettingSetPaths(dealer=dealer, path_ids=block.path_ids, **arrays[dealer])
        for dealer in configuration.dealers
    }
    timings = {dealer: configuration.timing(dealer) for dealer in netting_sets}
    return profiles_of(
        netting_sets,
        timings,
        configuration.timeline(),
        margin_periods=margin_periods,
        moves=moves,
        levels=levels,
    )
