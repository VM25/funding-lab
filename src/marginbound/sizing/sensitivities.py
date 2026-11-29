"""First-order book of a fund configuration for liquidity sizing.

Every value is linear in the market state at the as-of date. Amounts are USD millions;
equity enters as the index ratio ``S / S0``; rates enter as cumulative changes of the
Treasury zero-rate nodes from the as-of close, in decimals.

- Equity forward of netting set ``k``: ``V = sign * N * (S / S0 - 1)``, with ``sign = -1``
  for a short position and ``+1`` for a long one.
- Overnight-index swap of netting set ``k``: ``V = sign * N * s * dz5_bp``, with ``s`` the
  per-unit sensitivity per basis point from the parameter file, ``dz5_bp`` the cumulative
  change of the 5-year node in basis points, ``sign = +1`` for pay-fixed and ``-1`` for
  receive-fixed.
- Treasury line: ``MV0 * (1 - D * dz)`` with ``D`` the modified duration of the line and
  ``dz`` the cumulative change at the node nearest to its residual maturity.
- Equity holding: ``MV0 * S / S0``.

Securities are held as quantities in units of opening market value, so that every price
factor is one at the as-of close.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.calibration.asof import SWAP_NOTIONAL
from marginbound.calibration.parameters import ParameterFile
from marginbound.config.opening import balance_sheet, treasury_valuation_percentage
from marginbound.config.schedule import independent_amount_requirements
from marginbound.config.schema import (
    CostLevel,
    EquityForward,
    ForwardPosition,
    FundConfig,
    Location,
    OvernightIndexSwap,
    SwapPosition,
)

FloatArray = npt.NDArray[np.float64]

BASIS_POINTS_PER_DECIMAL: Final = 1e4
SWAP_NODE_YEARS: Final = 5.0
"""Node whose change drives the swap values."""
DAYS_PER_YEAR: Final = 365.25
"""Year length used to measure residual maturity when matching a line to a node."""


class SizingError(ValueError):
    """Raised when a configuration or parameter file cannot be sized."""


@dataclass(frozen=True, slots=True)
class TermTranche:
    """Committed repo tranche: principal (USD millions) and maturity day on the grid."""

    tranche_id: str
    principal: float
    maturity_day: int


@dataclass(frozen=True, slots=True)
class SaleCosts:
    """Sale cost as a fraction of value sold and the equity daily sale limit.

    ``equity_daily_limit`` is the largest quantity of equity, in units of opening market
    value, sold on one day; ``None`` means no limit.
    """

    treasury_rate: float
    equity_rate: float
    equity_daily_limit: float | None


@dataclass(frozen=True, slots=True)
class SizingBook:
    """First-order description of a configuration.

    Line arrays are indexed by ``line_ids``: the Treasury lines in configuration order,
    then the equity line. Dealer arrays are indexed by ``dealers`` in agreement order.
    """

    name: str
    right_way_control: bool
    dealers: tuple[str, ...]
    lender: str
    line_ids: tuple[str, ...]
    n_treasury: int
    line_node_years: tuple[float, ...]
    """Node of each Treasury line (years)."""
    modified_durations: FloatArray
    """Modified duration of each Treasury line (years)."""
    equity_delta: FloatArray
    """Value change of each netting set per unit change of ``S / S0`` (USD millions)."""
    rate_delta_per_bp: FloatArray
    """Value change of each netting set per basis-point rise of the 5-year node."""
    swap_sensitivity_per_unit_bp: float
    """Swap value change per unit notional per basis point, from the parameter file."""
    ia_schedule: FloatArray
    """Independent-amount requirement of each dealer before the multiplier."""
    ia_valuation: FloatArray
    """Valuation percentage of each line as independent amount, shape (dealers, lines)."""
    ia_call_threshold: float
    opening_cash: float
    opening_nav: float
    free: FloatArray
    repo_pool: FloatArray
    standby_pool: FloatArray
    custodian: FloatArray
    """Quantities at each custodian, shape (dealers, lines)."""
    ia_cash: FloatArray
    overnight: float
    terms: tuple[TermTranche, ...]
    incremental: float
    uncommitted_cap: float
    repo_haircut: float
    repo_call_threshold: float
    renewal_term_days: int
    renewal_notice_days: int
    standby_limit: float
    standby_drawn: float
    standby_treasury_haircut: float
    standby_equity_haircut: float
    standby_equity_share: float
    standby_min_nav_fraction: float
    standby_call_threshold: float
    minimum_transfer: FloatArray
    """Minimum transfer amount of each dealer's variation margin."""
    sale_costs: dict[CostLevel, SaleCosts]
    horizon_days: int

    @property
    def n_lines(self) -> int:
        """Number of security lines, equity included."""
        return len(self.line_ids)

    @property
    def equity_index(self) -> int:
        """Index of the equity line."""
        return self.n_treasury

    @property
    def repo_principal(self) -> float:
        """Repo principal at the as-of close, all tranches and incremental borrowing."""
        return self.overnight + sum(term.principal for term in self.terms) + self.incremental


def _nearest_node(maturity: dt.date, as_of: dt.date, nodes: tuple[float, ...]) -> float:
    years = (maturity - as_of).days / DAYS_PER_YEAR
    return min(nodes, key=lambda node: (abs(node - years), node))


def swap_sensitivity_per_unit(parameters: ParameterFile) -> float:
    """Swap value change per unit notional per basis point.

    The parameter file states the sensitivity of the calibration swap notional; dividing by
    that notional gives the per-unit figure.
    """
    return parameters.as_of.swap_dv01_per_bp / SWAP_NOTIONAL


def build_book(
    config: FundConfig,
    parameters: ParameterFile,
    *,
    right_way_control: bool = False,
    standby_limit: float | None = None,
    renewal_notice_days: int | None = None,
) -> SizingBook:
    """First-order book of a configuration.

    Args:
        config: Fund configuration.
        parameters: Parameter file supplying the swap sensitivity and the node maturities.
        right_way_control: Reverse the direction of every forward and swap.
        standby_limit: Standby facility limit replacing the configured one.
        renewal_notice_days: Term-renewal notice replacing the configured one.

    Raises:
        SizingError: If the configuration cannot be represented to first order.
    """
    nodes = tuple(parameters.node_maturities_years)
    if SWAP_NODE_YEARS not in nodes:
        raise SizingError("the parameter file has no 5-year node")
    dealers = tuple(agreement.dealer_id for agreement in config.agreements)
    treasuries = config.treasuries
    line_ids = (*(line.line_id for line in treasuries), config.equity.line_id)
    index = {line_id: i for i, line_id in enumerate(line_ids)}
    n_lines, n_dealers = len(line_ids), len(dealers)

    per_unit = swap_sensitivity_per_unit(parameters)
    flip = -1.0 if right_way_control else 1.0
    equity_delta = np.zeros(n_dealers)
    rate_delta = np.zeros(n_dealers)
    for trade in config.trades:
        k = dealers.index(trade.netting_set)
        match trade:
            case EquityForward():
                sign = -1.0 if trade.position is ForwardPosition.SHORT else 1.0
                equity_delta[k] += flip * sign * trade.notional
            case OvernightIndexSwap():
                sign = 1.0 if trade.position is SwapPosition.PAY_FIXED else -1.0
                rate_delta[k] += flip * sign * trade.notional * per_unit

    requirements = independent_amount_requirements(config, multiplier=1.0)
    ia_schedule = np.array([req.schedule_total for req in requirements])
    ia_valuation = np.zeros((n_dealers, n_lines))
    thresholds = set()
    for k, dealer in enumerate(dealers):
        terms = config.agreement(dealer).independent_amount
        thresholds.add(terms.call_threshold)
        for i, line in enumerate(treasuries):
            ia_valuation[k, i] = treasury_valuation_percentage(line, terms, config.time.as_of)
    if len(thresholds) != 1:
        raise SizingError("independent-amount call thresholds must agree across dealers")

    free = np.zeros(n_lines)
    pool = np.zeros(n_lines)
    standby_pool = np.zeros(n_lines)
    custodian = np.zeros((n_dealers, n_lines))
    for entry in config.inventory:
        i = index[entry.line_id]
        match entry.location:
            case Location.FREE:
                free[i] += entry.market_value
            case Location.REPO_POOL:
                pool[i] += entry.market_value
            case Location.STANDBY_POOL:
                standby_pool[i] += entry.market_value
            case Location.CUSTODIAN:
                if entry.dealer_id is None:
                    raise SizingError("custodian entry without a dealer")
                custodian[dealers.index(entry.dealer_id), i] += entry.market_value
    if pool[index[config.equity.line_id]] > 0.0:
        raise SizingError("equity is not eligible for the repo pool")

    overnight = 0.0
    terms_out: list[TermTranche] = []
    for tranche in config.repo.tranches:
        if tranche.maturity is None:
            overnight += tranche.principal
        else:
            terms_out.append(
                TermTranche(tranche.tranche_id, tranche.principal, tranche.maturity.day)
            )

    costs = {
        level: SaleCosts(
            treasury_rate=config.sales.costs.level(level).treasury_rate,
            equity_rate=config.sales.costs.level(level).equity_rate,
            equity_daily_limit=(
                None
                if config.sales.costs.level(level).equity_daily_limit_fraction is None
                else float(config.sales.costs.level(level).equity_daily_limit_fraction or 0.0)
                * config.equity.opening_market_value
            ),
        )
        for level in CostLevel
    }
    mta = np.array([config.agreement(d).variation_margin.minimum_transfer_amount for d in dealers])
    ia_cash = np.array([config.cash_independent_amount(d) for d in dealers], dtype=np.float64)

    return SizingBook(
        name=config.name + ("-control" if right_way_control else ""),
        right_way_control=right_way_control,
        dealers=dealers,
        lender=config.repo.lender_id,
        line_ids=line_ids,
        n_treasury=len(treasuries),
        line_node_years=tuple(
            _nearest_node(line.maturity, config.time.as_of, nodes) for line in treasuries
        ),
        modified_durations=np.array([line.first_order_modified_duration for line in treasuries]),
        equity_delta=equity_delta,
        rate_delta_per_bp=rate_delta,
        swap_sensitivity_per_unit_bp=per_unit,
        ia_schedule=ia_schedule,
        ia_valuation=ia_valuation,
        ia_call_threshold=thresholds.pop(),
        opening_cash=config.opening_cash,
        opening_nav=balance_sheet(config).nav,
        free=free,
        repo_pool=pool,
        standby_pool=standby_pool,
        custodian=custodian,
        ia_cash=ia_cash,
        overnight=overnight,
        terms=tuple(terms_out),
        incremental=config.uncommitted.opening_drawn,
        uncommitted_cap=config.uncommitted_cap,
        repo_haircut=config.repo.haircut,
        repo_call_threshold=config.repo.call_threshold,
        renewal_term_days=config.repo.renewal_term_days,
        renewal_notice_days=(
            config.repo.term_renewal_notice_days
            if renewal_notice_days is None
            else renewal_notice_days
        ),
        standby_limit=config.standby.limit if standby_limit is None else standby_limit,
        standby_drawn=config.standby.opening_drawn,
        standby_treasury_haircut=config.standby.treasury_haircut,
        standby_equity_haircut=config.standby.equity_haircut,
        standby_equity_share=config.standby.equity_max_share_of_drawn,
        standby_min_nav_fraction=config.standby.min_nav_fraction,
        standby_call_threshold=config.standby.call_threshold,
        minimum_transfer=mta,
        sale_costs=costs,
        horizon_days=config.time.horizon_days,
    )


def price_factors(
    book: SizingBook,
    equity_ratio: FloatArray,
    node_change: FloatArray,
    node_years: tuple[float, ...],
) -> FloatArray:
    """Price factor of every line, value over opening market value.

    Args:
        book: Sizing book.
        equity_ratio: ``S / S0``, shape (paths,).
        node_change: Cumulative node changes in decimals, shape (paths, nodes).
        node_years: Maturities of the columns of ``node_change``.

    Returns:
        Array of shape (paths, lines).
    """
    columns = [
        1.0 - book.modified_durations[i] * node_change[:, node_years.index(book.line_node_years[i])]
        for i in range(book.n_treasury)
    ]
    columns.append(equity_ratio)
    return np.stack(columns, axis=1)


def netting_set_values(
    book: SizingBook,
    equity_ratio: FloatArray,
    node_change: FloatArray,
    node_years: tuple[float, ...],
) -> FloatArray:
    """First-order value of every netting set, shape (paths, dealers), USD millions.

    Positive values are claims of the fund on the dealer.
    """
    dz5_bp = node_change[:, node_years.index(SWAP_NODE_YEARS)] * BASIS_POINTS_PER_DECIMAL
    values: FloatArray = (equity_ratio - 1.0)[:, None] * book.equity_delta[None, :] + dz5_bp[
        :, None
    ] * book.rate_delta_per_bp[None, :]
    return values


def first_order_nav(
    *,
    free_cash: FloatArray,
    restricted_cash: FloatArray,
    securities: FloatArray,
    prices: FloatArray,
    receivables: FloatArray,
    cash_collateral: FloatArray,
    derivative_values: FloatArray,
    margin_balance: FloatArray,
    debt: FloatArray,
) -> FloatArray:
    """First-order net asset value, USD millions, shape (paths,).

    Args:
        free_cash: Free cash.
        restricted_cash: Variation margin received and held as restricted cash.
        securities: Quantity of every line over all locations, shape (paths, lines).
        prices: Price factor of every line, shape (paths, lines).
        receivables: Sale and unwind proceeds not yet settled, net of cost.
        cash_collateral: Cash margin with the lenders and cash independent amount.
        derivative_values: Netting-set values, shape (paths, dealers).
        margin_balance: Signed variation-margin balance ``R - Q`` per dealer.
        debt: Repo principal, incremental borrowing and standby drawn.
    """
    nav: FloatArray = (
        free_cash
        + restricted_cash
        + np.sum(securities * prices, axis=1)
        + receivables
        + cash_collateral
        + np.sum(derivative_values - margin_balance, axis=1)
        - debt
    )
    return nav
