"""First-order daily model of contractual cash and collateral demands.

Days 1 to the horizon, vectorised across paths. Obligations on day ``t`` come from the
close of ``t - 1``; the events of the day follow the timed order:

1. Notifications (10:00, prior-close marks): variation-margin calls both ways; the
   independent-amount, repo and standby coverage tests, pro forma for the secured-funding
   payments due in the securities window and for unwinds settling that day; the overnight
   rollover fraction and uncommitted availability; term maturities and their renewal; the
   standby conditions.
2. Decision (10:30): coverage deficits are met in free eligible securities where they
   allow, the rest in cash; the day's cash obligations are funded from free cash, then
   uncommitted borrowing, then the standby facility; the policy proposes sales, unwinds
   and further borrowing.
3. Securities window: (6a) yesterday's sale proceeds net of cost; (6a') unwind proceeds
   net of cost, applied only to the principal due to the lender in that day's securities
   window (overnight not rolled, incremental borrowing not rolled, term principal at a
   maturity that is not renewed, standby principal due), in the order of 6c, then to
   prepay overnight repo, the remainder to free cash; the cash part of a coverage deficit
   is not among them and stays due at the cash deadline; (6b) draws; (6c) overnight
   principal not rolled, incremental borrowing not rolled, term principal at a maturity
   that is not renewed, standby principal when a condition failed the day before; (6d)
   repo and standby coverage deliveries in securities; (6e) independent-amount deliveries
   in securities.
4. Close (16:00): marks of day ``t``; accepted sales and unwinds execute at these marks,
   at the sale cost in force on day ``t``.
5. Cash deadline (18:45): the cash part of coverage deficits (repo, standby, independent
   amount by dealer), variation margin by dealer with the larger amount called first and
   ties by dealer identifier; then variation margin received arrives, usable from the next
   day. There is no same-cutoff netting.

Funding terms come from a ``FundingScenario``: its normal terms apply until each coordinate
changes; the sale cost and the equity daily sale limit change on the onset day itself.

Contract rules at this level of detail:

- Variation margin: the unrounded transfer ``V_k(t-1) - C_k`` is made when its absolute
  value is at least the minimum transfer amount; afterwards ``C_k = V_k(t-1)``.
- Independent amount: requirement = schedule x multiplier; posted securities count at
  their valuation percentages. A deficit at or above the call threshold is delivered in
  free eligible Treasuries where they allow and the remainder in cash at the cash deadline.
- Repo coverage: pool value after the day's haircut plus cash margin against principal
  outstanding after the day's secured payments and unwind application. A deficit at or
  above the call threshold is delivered in free Treasuries where they allow, the rest in
  cash margin.
- Standby: within its limit and outside the uncommitted cap, against Treasuries and
  equities at the facility haircuts with equity counting for at most the configured share
  of the amount drawn; conditions are no failure and first-order NAV at the prior close at
  least the configured fraction of opening NAV. A failed condition ends the facility: no
  draw from that day and the amount drawn is due in the securities window of the next day.
- Uncommitted borrowing: at most availability x (cap - repo principal outstanding,
  including amounts falling due that day), against free Treasuries at the day's haircut.

Payment and failure rule: obligations are paid in full in the listed order; the first that
cannot be paid in full is the liquidity failure. Unwind proceeds are the only partial
settlement: an amount they do not cover stays due at its own position. Nothing later is
processed on a failed path.

Policies. Free securities are pledged and delivered in the order T2, T5, T10, then
equities (Treasuries by residual maturity, shortest first). Each policy looks one day
ahead with the forecasting rules: prices at the last close; funding terms not yet notified
stay as today. Tomorrow's known obligations are the overnight and incremental amounts not
rolled at today's fractions, a notified term non-renewal, a standby repayment after a
failed condition, and the cash part of the coverage calls implied at prior-close marks by
a notified change of the repo haircut or of the independent-amount multiplier (the part
free eligible securities can meet is set aside for that delivery).

- ``waterfall``: when tomorrow's known obligations exceed tomorrow's projected free cash,
  the shortfall is raised by selling free Treasuries shortest first, then unwinding pool
  collateral in the order T2, T10, T5 against amounts due to the lender tomorrow (the
  unwind is decided on the business day before the amount is due, and accepted only while
  pool coverage holds at tomorrow's haircut), then selling equities within the daily sale
  limit.
- ``buffer``: the waterfall with the target raised by the opening free cash, so that free
  cash is restored to its opening level by selling in the same order; uncommitted
  borrowing covers only what the sales cannot.
- ``borrowed_buffer``: as ``buffer``, but the restoration borrows first and sells only what
  borrowing cannot cover.
- ``no_sales``: the waterfall with no sale and no unwind (diagnostic).

Stated simplifications, also carried by every output (``SIMPLIFICATIONS``): linear
valuation; no interest, fees or coupons (the equity carry is omitted with them); no
rounding of transfers; no release of excess collateral; no dealer default; a constant
overnight rate; margin received and posted netted per dealer; the standby equity share
applied to each new draw, so that equity already pledged with earlier draws backed by
Treasuries never supports a later draw (the contract applies the share to the whole amount
drawn, which can allow a larger draw). The model is an approximate cross-check of
liquidity demands, not a simulation of the full contract set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.schema import CostLevel, FundConfig
from marginbound.sizing.funding import FundingScenario
from marginbound.sizing.paths import BoolArray, MarketPaths, PathModel, path_blocks
from marginbound.sizing.sensitivities import (
    FloatArray,
    SizingBook,
    SizingError,
    build_book,
    first_order_nav,
    netting_set_values,
    price_factors,
)

IntArray = npt.NDArray[np.int64]

PAYMENT_TOLERANCE: Final = 1e-9
"""Floating-point tolerance of the payment test, USD millions."""

SIMPLIFICATIONS: Final = (
    "linear valuation of every instrument at the as-of sensitivities",
    "no interest, fees or coupons; equity carry omitted",
    "no rounding of transfers",
    "no release of excess collateral",
    "no dealer default",
    "constant overnight rate",
    "margin received and posted netted per dealer",
    "standby equity share limit applied to each new draw, not to the whole amount drawn",
)
"""Stated simplifications of the first-order model, reported with every output."""

UNWIND_ORDER: Final = ("T2", "T10", "T5")
"""Order in which pool collateral is unwound, by line identifier."""


class Policy(StrEnum):
    """Decision policy."""

    NO_SALES = "no_sales"
    WATERFALL = "waterfall"
    BUFFER = "buffer"
    BORROWED_BUFFER = "borrowed_buffer"

    @property
    def sells(self) -> bool:
        """Whether the policy sells and unwinds."""
        return self is not Policy.NO_SALES

    @property
    def restores_buffer(self) -> bool:
        """Whether the policy restores free cash to its opening level."""
        return self in (Policy.BUFFER, Policy.BORROWED_BUFFER)


class Deadline(IntEnum):
    """Deadline at which a liquidity failure occurs."""

    NONE = 0
    SECURITIES = 1
    CASH = 2

    @property
    def label(self) -> str:
        """Lower-case name."""
        return self.name.lower()


class ObligationClass(StrEnum):
    """Class of a contractual obligation of the fund."""

    OVERNIGHT_REPO = "overnight_repo"
    INCREMENTAL_BORROWING = "incremental_borrowing"
    TERM_REPO = "term_repo"
    STANDBY_REPAYMENT = "standby_repayment"
    REPO_CASH_TOPUP = "repo_cash_topup"
    STANDBY_CASH_TOPUP = "standby_cash_topup"
    INDEPENDENT_AMOUNT_CASH = "independent_amount_cash"
    VARIATION_MARGIN = "variation_margin"


@dataclass(frozen=True, slots=True)
class ObligationKey:
    """Obligation identified by class, counterparty and, for term repo, tranche."""

    obligation: ObligationClass
    counterparty: str
    deadline: Deadline
    detail: str = ""


@dataclass(frozen=True, slots=True)
class SizingOptions:
    """Sensitivity options of a sizing run."""

    received_margin_restricted: bool = False
    standby_limit: float | None = None
    """Standby limit replacing the configured one (USD millions)."""
    renewal_notice_days: int | None = None
    """Term-renewal notice replacing the configured one (business days)."""


DEFAULT_OPTIONS: Final = SizingOptions()


def prepare_book(
    config: FundConfig, parameters: ParameterFile, options: SizingOptions = DEFAULT_OPTIONS
) -> SizingBook:
    """Sizing book of a configuration under the options."""
    return build_book(
        config,
        parameters,
        standby_limit=options.standby_limit,
        renewal_notice_days=options.renewal_notice_days,
    )


@dataclass(frozen=True, slots=True)
class DaySchedule:
    """Terms in force on one day."""

    rollover: float
    availability: float
    haircut: float
    ia_multiplier: float
    cost: CostLevel


@dataclass(frozen=True, slots=True)
class TermEvent:
    """Repayment of a term tranche at a maturity that is not renewed."""

    tranche_index: int
    due_day: int
    notice_day: int


def day_schedule(scenario: FundingScenario, day: int) -> DaySchedule:
    """Terms in force on a day: the scenario's normal terms until each coordinate changes.

    The sale cost and equity sale limit change on ``scenario.liquidation_day``, the onset
    day itself under a zero liquidation lag, and apply to sales executed at that day's close.
    """
    onset = scenario.onset_day
    normal = scenario.normal
    if day < onset:
        rollover = normal.overnight_rollover
    elif day == onset:
        rollover = scenario.overnight_rollover_onset
    else:
        rollover = scenario.overnight_rollover_after
    availability = (
        scenario.uncommitted_availability
        if day >= onset + scenario.availability_lag_days
        else normal.uncommitted_availability
    )
    haircut = (
        scenario.repo_haircut if day >= onset + scenario.haircut_lag_days else normal.repo_haircut
    )
    multiplier = (
        scenario.ia_multiplier if day >= scenario.ia_effective_day else normal.ia_multiplier
    )
    cost = scenario.liquidation_cost if day >= scenario.liquidation_day else normal.liquidation_cost
    return DaySchedule(rollover, availability, haircut, multiplier, cost)


def term_events(book: SizingBook, scenario: FundingScenario) -> tuple[TermEvent, ...]:
    """Term repayments on the horizon: maturities that are not renewed."""
    events: list[TermEvent] = []
    for j, term in enumerate(book.terms):
        maturity = term.maturity_day
        while maturity <= book.horizon_days:
            notice = maturity - book.renewal_notice_days
            renewed = (
                scenario.term_renewal
                if notice >= scenario.onset_day
                else scenario.normal.term_renewal
            )
            if not renewed:
                events.append(TermEvent(j, maturity, notice))
                break
            maturity += book.renewal_term_days
    return tuple(events)


@dataclass(frozen=True, slots=True)
class PathOutcomes:
    """Outcome of every path of a run.

    Attributes:
        path_ids: Path identifiers.
        failed: Whether a liquidity failure occurred.
        failure_day: Day of the failure, 0 when none.
        deadline: ``Deadline`` code of the failure.
        obligation: Index into ``obligations`` of the failing obligation, -1 when none.
        unmet: Unmet amount of the failing obligation.
        free_cash_at_failure: Free cash at the failing position.
        nav_at_failure: First-order NAV at the close of the failure day.
        min_headroom: Least free cash left after the payments of a deadline over the
            days run; minus the unmet amount on a failure.
        peak_obligation: Largest total of the day's cash obligations.
        standby_peak: Largest standby amount drawn.
        sold_value: Proceeds of sales and unwinds net of cost.
        unwound_value: Proceeds of unwinds net of cost.
        borrowed_peak: Largest incremental borrowing outstanding.
        equity_beyond: Whether the equity innovation of some day up to the failure day
            (day ``horizon`` on a surviving path) lies outside the regime's window range.
        node_beyond: Whether the 5-year node change of some day up to the failure day
            (day ``horizon`` on a surviving path) lies outside the regime's window range.
        obligations: Keys of the obligation codes.
        free_cash_close: Free cash at the end of each day (paths, days + 1), when traced.
    """

    path_ids: IntArray
    failed: BoolArray
    failure_day: IntArray
    deadline: IntArray
    obligation: IntArray
    unmet: FloatArray
    free_cash_at_failure: FloatArray
    nav_at_failure: FloatArray
    min_headroom: FloatArray
    peak_obligation: FloatArray
    standby_peak: FloatArray
    sold_value: FloatArray
    unwound_value: FloatArray
    borrowed_peak: FloatArray
    equity_beyond: BoolArray
    node_beyond: BoolArray
    obligations: tuple[ObligationKey, ...]
    free_cash_close: FloatArray | None = None


def pledge_order(book: SizingBook) -> tuple[int, ...]:
    """Treasury lines by residual maturity, shortest first."""
    return tuple(sorted(range(book.n_treasury), key=lambda i: (book.line_node_years[i], i)))


def unwind_order(book: SizingBook) -> tuple[int, ...]:
    """Pool lines in unwind order; lines not named in ``UNWIND_ORDER`` follow by maturity."""
    named = [book.line_ids.index(line) for line in UNWIND_ORDER if line in book.line_ids]
    rest = [i for i in pledge_order(book) if i not in named]
    return (*named, *rest)


def _take(
    available: FloatArray, unit_value: FloatArray, amount: FloatArray, order: tuple[int, ...]
) -> tuple[FloatArray, FloatArray]:
    """Quantities taken line by line in order to deliver ``amount`` of value.

    Args:
        available: Quantities available, shape (paths, lines).
        unit_value: Value counted per unit quantity, shape (paths, lines).
        amount: Value to deliver, shape (paths,).
        order: Lines in delivery order.

    Returns:
        Quantities taken (paths, lines) and the value delivered (paths,).
    """
    taken = np.zeros_like(available)
    remaining = np.maximum(amount, 0.0)
    for line in order:
        unit = unit_value[:, line]
        capacity = available[:, line] * unit
        value = np.minimum(remaining, capacity)
        with np.errstate(divide="ignore", invalid="ignore"):
            quantity = np.where(unit > 0.0, value / unit, 0.0)
        taken[:, line] = np.minimum(quantity, available[:, line])
        remaining = remaining - value
    return taken, np.maximum(amount, 0.0) - remaining


def _repo_units(book: SizingBook, prices: FloatArray, haircut: float) -> FloatArray:
    units = np.zeros_like(prices)
    units[:, : book.n_treasury] = prices[:, : book.n_treasury] * (1.0 - haircut)
    return units


def _standby_units(book: SizingBook, prices: FloatArray) -> FloatArray:
    units = np.zeros_like(prices)
    units[:, : book.n_treasury] = prices[:, : book.n_treasury] * (
        1.0 - book.standby_treasury_haircut
    )
    units[:, book.equity_index] = prices[:, book.equity_index] * (1.0 - book.standby_equity_haircut)
    return units


def _take_standby(
    book: SizingBook,
    available: FloatArray,
    prices: FloatArray,
    amount: FloatArray,
    equity_room: FloatArray,
    order: tuple[int, ...],
) -> tuple[FloatArray, FloatArray]:
    """Standby collateral: Treasuries in order, then equity up to ``equity_room`` of value."""
    units = _standby_units(book, prices)
    eq = book.equity_index
    equity_only = np.zeros_like(available)
    equity_only[:, eq] = available[:, eq]
    q_tr, v_tr = _take(available, units, amount, order)
    q_eq, v_eq = _take(equity_only, units, np.minimum(amount - v_tr, equity_room), (eq,))
    return q_tr + q_eq, v_tr + v_eq


def _standby_draw_capacity(
    book: SizingBook, available: FloatArray, prices: FloatArray
) -> FloatArray:
    """Largest new draw the available collateral supports under the equity share limit.

    A draw ``d`` needs ``T + min(E, s d) >= d`` with ``T`` and ``E`` the post-haircut values
    of Treasuries and equity, so ``d <= min(T / (1 - s), T + E)``. The share ``s`` is
    applied to the new draw alone, a stated simplification: under the contract equity
    counts for up to ``s`` of the whole amount drawn, so the headroom left by earlier draws
    backed by Treasuries can support a later draw in equity.
    """
    units = _standby_units(book, prices)
    treasury = np.sum(available[:, : book.n_treasury] * units[:, : book.n_treasury], axis=1)
    equity = available[:, book.equity_index] * units[:, book.equity_index]
    share = book.standby_equity_share
    by_share = treasury / (1.0 - share) if share < 1.0 else np.full_like(treasury, np.inf)
    capacity: FloatArray = np.minimum(by_share, treasury + equity)
    return capacity


def _apply_in_order(
    amount: FloatArray, dues: list[FloatArray]
) -> tuple[list[FloatArray], FloatArray]:
    """Apply ``amount`` to ``dues`` in order; returns the amounts applied and the rest."""
    rest = np.maximum(amount, 0.0)
    applied = []
    for due in dues:
        part = np.minimum(rest, due)
        applied.append(part)
        rest = rest - part
    return applied, rest


def within(first_day: IntArray, last_day: IntArray) -> BoolArray:
    """Whether a first day beyond the window range (0 when none) falls by ``last_day``."""
    inside: BoolArray = (first_day > 0) & (first_day <= last_day)
    return inside


class _Recorder:
    """Failure records and running statistics of a run."""

    def __init__(self, n: int) -> None:
        self.live = np.ones(n, dtype=np.bool_)
        self.failure_day = np.zeros(n, dtype=np.int64)
        self.deadline = np.zeros(n, dtype=np.int64)
        self.obligation = np.full(n, -1, dtype=np.int64)
        self.unmet = np.zeros(n)
        self.cash_at_failure = np.zeros(n)
        self.nav_at_failure = np.zeros(n)
        self.min_headroom = np.full(n, np.inf)

    def pay(
        self,
        cash: FloatArray,
        amount: FloatArray,
        code: int | IntArray,
        deadline: Deadline,
        day: int,
    ) -> tuple[FloatArray, BoolArray]:
        """Pay ``amount`` from ``cash`` in full or record the failure.

        Returns:
            Cash after payment and the mask of paths that paid.
        """
        due = self.live & (amount > 0.0)
        paid = due & (cash >= amount - PAYMENT_TOLERANCE)
        failing = due & ~paid
        if np.any(failing):
            self.failure_day[failing] = day
            self.deadline[failing] = int(deadline)
            codes = np.broadcast_to(np.asarray(code, dtype=np.int64), cash.shape)
            self.obligation[failing] = codes[failing]
            self.unmet[failing] = amount[failing] - cash[failing]
            self.cash_at_failure[failing] = cash[failing]
            self.min_headroom[failing] = np.minimum(
                self.min_headroom[failing], cash[failing] - amount[failing]
            )
            self.live &= ~failing
        new_cash = np.where(paid, np.maximum(cash - amount, 0.0), cash)
        return new_cash, paid

    def headroom(self, cash: FloatArray) -> None:
        """Record free cash after a deadline's payments on surviving paths."""
        self.min_headroom = np.where(
            self.live, np.minimum(self.min_headroom, cash), self.min_headroom
        )


def obligation_keys(book: SizingBook) -> tuple[ObligationKey, ...]:
    """Every obligation slot of a book, in failure-priority order."""
    keys = [
        ObligationKey(ObligationClass.OVERNIGHT_REPO, book.lender, Deadline.SECURITIES),
        ObligationKey(ObligationClass.INCREMENTAL_BORROWING, book.lender, Deadline.SECURITIES),
    ]
    keys += [
        ObligationKey(ObligationClass.TERM_REPO, book.lender, Deadline.SECURITIES, term.tranche_id)
        for term in book.terms
    ]
    keys += [
        ObligationKey(ObligationClass.STANDBY_REPAYMENT, book.lender, Deadline.SECURITIES),
        ObligationKey(ObligationClass.REPO_CASH_TOPUP, book.lender, Deadline.CASH),
        ObligationKey(ObligationClass.STANDBY_CASH_TOPUP, book.lender, Deadline.CASH),
    ]
    keys += [
        ObligationKey(ObligationClass.INDEPENDENT_AMOUNT_CASH, dealer, Deadline.CASH)
        for dealer in book.dealers
    ]
    keys += [
        ObligationKey(ObligationClass.VARIATION_MARGIN, dealer, Deadline.CASH)
        for dealer in book.dealers
    ]
    return tuple(keys)


def run_model(
    book: SizingBook,
    paths: MarketPaths,
    scenario: FundingScenario,
    policy: Policy,
    *,
    received_margin_restricted: bool = False,
    trace: bool = False,
) -> PathOutcomes:
    """Run the first-order model over days 1 to the horizon.

    Args:
        book: Sizing book.
        paths: Market paths covering at least the horizon.
        scenario: Funding scenario.
        policy: Decision policy.
        received_margin_restricted: Hold variation margin received as restricted cash.
        trace: Record free cash at the end of every day.

    Raises:
        SizingError: If the paths are shorter than the horizon or the onset day is not
            positive.
    """
    n_days = book.horizon_days
    if paths.n_days < n_days:
        raise SizingError(f"paths cover {paths.n_days} days, the horizon is {n_days}")
    if scenario.onset_day < 1:
        raise SizingError("the onset day must be at least 1")
    if not math.isclose(scenario.normal.repo_haircut, book.repo_haircut, abs_tol=1e-12):
        raise SizingError(
            f"the normal repo haircut {scenario.normal.repo_haircut} differs from the "
            f"configured {book.repo_haircut}"
        )
    n = paths.n_paths
    n_lines, n_dealers, n_terms = book.n_lines, len(book.dealers), len(book.terms)
    nt, eq = book.n_treasury, book.equity_index
    keys = obligation_keys(book)
    code_overnight, code_incremental = 0, 1
    code_term = 2
    code_standby = 2 + n_terms
    code_repo_topup, code_sb_topup = code_standby + 1, code_standby + 2
    code_ia = code_standby + 3
    code_vm = code_ia + n_dealers

    order = pledge_order(book)
    unwinds = unwind_order(book)
    ia_orders = [tuple(i for i in order if book.ia_valuation[k, i] > 0.0) for k in range(n_dealers)]
    tie_rank = sorted(range(n_dealers), key=lambda k: book.dealers[k])
    events = term_events(book, scenario)
    share = book.standby_equity_share

    cash = np.full(n, book.opening_cash)
    restricted = np.zeros(n)
    free = np.tile(book.free, (n, 1))
    pool = np.tile(book.repo_pool, (n, 1))
    sb_pool = np.tile(book.standby_pool, (n, 1))
    custodian = np.tile(book.custodian, (n, 1, 1))
    ia_cash = np.tile(book.ia_cash, (n, 1))
    pending_sale = np.zeros((n, n_lines))
    pending_unwind = np.zeros((n, n_lines))
    sale_receivable = np.zeros(n)
    unwind_receivable = np.zeros(n)
    repo_cash = np.zeros(n)
    sb_cash = np.zeros(n)
    balance = np.zeros((n, n_dealers))
    overnight = np.full(n, book.overnight)
    principal = np.tile(np.array([term.principal for term in book.terms]), (n, 1)).reshape(
        n, n_terms
    )
    incremental = np.full(n, book.incremental)
    drawn = np.full(n, book.standby_drawn)
    sb_end_day = np.zeros(n, dtype=np.int64)
    standby_peak = drawn.copy()
    borrowed_peak = incremental.copy()
    sold_value = np.zeros(n)
    unwound_value = np.zeros(n)
    peak = np.zeros(n)
    record = _Recorder(n)
    trace_cash = np.zeros((n, n_days + 1)) if trace else None
    if trace_cash is not None:
        trace_cash[:, 0] = cash

    node_years = paths.node_years

    def marks(day: int) -> tuple[FloatArray, FloatArray]:
        ratio = paths.equity_ratio[:, day]
        nodes = paths.node_change[:, day, :]
        return (
            price_factors(book, ratio, nodes, node_years),
            netting_set_values(book, ratio, nodes, node_years),
        )

    def nav(prices: FloatArray, values: FloatArray) -> FloatArray:
        securities = free + pool + sb_pool + custodian.sum(axis=1) + pending_sale + pending_unwind
        return first_order_nav(
            free_cash=cash,
            restricted_cash=restricted,
            securities=securities,
            prices=prices,
            receivables=sale_receivable + unwind_receivable,
            cash_collateral=repo_cash + sb_cash + ia_cash.sum(axis=1),
            derivative_values=values,
            margin_balance=balance,
            debt=overnight + principal.sum(axis=1) + incremental + drawn,
        )

    prices_prev, values_prev = marks(0)
    nav_prev = nav(prices_prev, values_prev)

    for day in range(1, n_days + 1):
        terms = day_schedule(scenario, day)
        terms_next = day_schedule(scenario, day + 1)
        costs = book.sale_costs[terms.cost]
        live = record.live.copy()
        live_f = live.astype(np.float64)
        p = prices_prev

        # --- 10:00 notifications on prior-close marks
        transfer = values_prev - balance
        made = (np.abs(transfer) >= book.minimum_transfer[None, :]) & live[:, None]
        receive = np.where(made, np.maximum(transfer, 0.0), 0.0)
        pay = np.where(made, np.maximum(-transfer, 0.0), 0.0)
        held = np.maximum(balance, 0.0)
        posted = np.maximum(-balance, 0.0)
        pay_return = np.minimum(pay, held) if received_margin_restricted else np.zeros_like(pay)
        pay_cash = pay - pay_return
        receive_return = np.minimum(receive, posted)
        receive_new = receive - receive_return

        ia_requirement = book.ia_schedule * terms.ia_multiplier
        ia_value = np.einsum("pkl,pl,kl->pk", custodian, p, book.ia_valuation) + ia_cash
        ia_deficit = ia_requirement[None, :] - ia_value
        ia_deficit = (
            np.where(ia_deficit >= book.ia_call_threshold, ia_deficit, 0.0) * live_f[:, None]
        )

        due_terms = np.zeros((n, n_terms))
        for event in events:
            if event.due_day == day:
                due_terms[:, event.tranche_index] = principal[:, event.tranche_index]
        overnight_due = (1.0 - terms.rollover) * overnight
        incremental_due = (1.0 - terms.availability) * incremental
        standby_due = np.where((sb_end_day > 0) & (sb_end_day == day - 1), drawn, 0.0)
        secured = overnight + principal.sum(axis=1) + incremental
        repo_due = overnight_due + incremental_due + due_terms.sum(axis=1)

        # 6a' unwind proceeds: amounts due to the lender in settlement order, then prepayment
        dues = [overnight_due, incremental_due, *(due_terms[:, j] for j in range(n_terms))]
        applied, rest = _apply_in_order(unwind_receivable, [*dues, standby_due])
        applied_overnight, applied_incremental = applied[0], applied[1]
        applied_terms = np.stack(applied[2 : 2 + n_terms], axis=1).reshape(n, n_terms)
        applied_standby = applied[2 + n_terms]
        unwind_prepay = np.minimum(rest, terms.rollover * overnight)
        unwind_free = rest - unwind_prepay

        repo_units = _repo_units(book, p, terms.haircut)
        repo_value = np.sum(pool * repo_units, axis=1) + repo_cash
        repo_requirement = secured - repo_due - unwind_prepay
        repo_deficit = repo_requirement - repo_value
        repo_deficit = (
            np.where(repo_deficit >= book.repo_call_threshold, repo_deficit, 0.0) * live_f
        )

        sb_units = _standby_units(book, p)
        sb_requirement = drawn - standby_due
        sb_equity_counted = np.minimum(sb_pool[:, eq] * sb_units[:, eq], share * sb_requirement)
        sb_value = np.sum(sb_pool[:, :nt] * sb_units[:, :nt], axis=1) + sb_equity_counted + sb_cash
        sb_deficit = sb_requirement - sb_value
        sb_deficit = np.where(sb_deficit >= book.standby_call_threshold, sb_deficit, 0.0) * live_f

        condition_fails = (
            live & (sb_end_day == 0) & (nav_prev < book.standby_min_nav_fraction * book.opening_nav)
        )
        sb_end_day = np.where(condition_fails, day, sb_end_day)
        standby_open = sb_end_day == 0

        overnight_pay = (overnight_due - applied_overnight) * live_f
        incremental_pay = (incremental_due - applied_incremental) * live_f
        term_pay = (due_terms - applied_terms) * live_f[:, None]
        standby_pay = (standby_due - applied_standby) * live_f

        # --- 10:30 decision: coverage deliveries in securities, then draws for the day
        available = free.copy()
        q_repo, v_repo = _take(available, repo_units, repo_deficit, order)
        available -= q_repo
        repo_cash_due = repo_deficit - v_repo
        sb_room_equity = np.maximum(share * sb_requirement - sb_equity_counted, 0.0)
        q_sb, v_sb = _take_standby(book, available, p, sb_deficit, sb_room_equity, order)
        available -= q_sb
        sb_cash_due = sb_deficit - v_sb
        q_ia = np.zeros((n, n_dealers, n_lines))
        ia_cash_due = np.zeros((n, n_dealers))
        for k in range(n_dealers):
            units = p * book.ia_valuation[k][None, :]
            q_k, v_k = _take(available, units, ia_deficit[:, k], ia_orders[k])
            available -= q_k
            q_ia[:, k, :] = q_k
            ia_cash_due[:, k] = ia_deficit[:, k] - v_k

        cash_window = overnight_pay + incremental_pay + term_pay.sum(axis=1) + standby_pay
        cash_deadline = repo_cash_due + sb_cash_due + ia_cash_due.sum(axis=1) + pay_cash.sum(axis=1)
        pre_cash = cash + sale_receivable + unwind_free
        shortfall = np.maximum(cash_window + cash_deadline - pre_cash, 0.0) * live_f

        cap_room = terms.availability * np.maximum(book.uncommitted_cap - secured, 0.0)
        collateral_room = np.sum(available * repo_units, axis=1)
        draw_u = np.minimum(shortfall, np.minimum(cap_room, collateral_room))
        q_u, _ = _take(available, repo_units, draw_u, order)
        available -= q_u
        shortfall = shortfall - draw_u

        sb_room = np.where(standby_open, np.maximum(book.standby_limit - drawn, 0.0), 0.0)
        draw_s = np.minimum(
            shortfall, np.minimum(sb_room, _standby_draw_capacity(book, available, p))
        )
        q_s, _ = _take_standby(book, available, p, draw_s, share * draw_s, order)
        available -= q_s

        q_sale = np.zeros((n, n_lines))
        q_unwind = np.zeros((n, n_lines))
        if policy.sells and day < n_days:
            # --- tomorrow's known obligations at today's notified terms
            overnight_next = terms.rollover * overnight - unwind_prepay
            incremental_next = terms.availability * incremental + draw_u
            principal_next = principal - due_terms
            drawn_next = drawn - standby_due + draw_s
            overnight_due_next = (1.0 - terms.rollover) * overnight_next
            incremental_due_next = (1.0 - terms.availability) * incremental_next
            term_due_next = np.zeros(n)
            for event in events:
                if event.due_day == day + 1 and event.notice_day <= day:
                    term_due_next += principal_next[:, event.tranche_index]
            standby_due_next = np.where(sb_end_day == day, drawn_next, 0.0)
            lender_due_next = (
                overnight_due_next + incremental_due_next + term_due_next + standby_due_next
            )
            pool_next = pool + q_repo + q_u
            repo_cash_next = repo_cash + repo_cash_due
            repo_requirement_next = (
                overnight_next
                + principal_next.sum(axis=1)
                + incremental_next
                - overnight_due_next
                - incremental_due_next
                - term_due_next
            )
            repo_units_next = _repo_units(book, p, terms_next.haircut)

            coverage_next = np.zeros(n)
            if terms_next.haircut != terms.haircut:
                call = repo_requirement_next - (
                    np.sum(pool_next * repo_units_next, axis=1) + repo_cash_next
                )
                call = np.where(call >= book.repo_call_threshold, call, 0.0) * live_f
                q_reserved, v_reserved = _take(available, repo_units_next, call, order)
                available -= q_reserved
                pool_next = pool_next + q_reserved
                coverage_next += call - v_reserved
            if terms_next.ia_multiplier != terms.ia_multiplier:
                requirement_next = book.ia_schedule * terms_next.ia_multiplier
                custodian_next = custodian + q_ia
                value_next = (
                    np.einsum("pkl,pl,kl->pk", custodian_next, p, book.ia_valuation)
                    + ia_cash
                    + ia_cash_due
                )
                for k in range(n_dealers):
                    call_k = requirement_next[k] - value_next[:, k]
                    call_k = np.where(call_k >= book.ia_call_threshold, call_k, 0.0) * live_f
                    units = p * book.ia_valuation[k][None, :]
                    q_reserved, v_reserved = _take(available, units, call_k, ia_orders[k])
                    available -= q_reserved
                    coverage_next += call_k - v_reserved

            obligations_next = lender_due_next + coverage_next
            end_cash = pre_cash + draw_u + draw_s - cash_window - cash_deadline
            margin_in = receive_return.sum(axis=1) + (
                0.0 if received_margin_restricted else receive_new.sum(axis=1)
            )
            projected = end_cash + margin_in
            target = obligations_next + (book.opening_cash if policy.restores_buffer else 0.0)
            need = np.maximum(target - projected, 0.0) * live_f
            borrow_room = np.maximum(cap_room - draw_u, 0.0)

            if policy is Policy.BORROWED_BUFFER:
                # borrowing first for the restoration only; the shortfall against
                # tomorrow's known obligations is raised by selling, as in the waterfall
                shortfall_next = np.maximum(obligations_next - projected, 0.0) * live_f
                room = np.minimum(borrow_room, np.sum(available * repo_units, axis=1))
                extra = np.minimum(np.maximum(need - shortfall_next, 0.0), room)
                q_extra, _ = _take(available, repo_units, extra, order)
                available -= q_extra
                q_u = q_u + q_extra
                draw_u = draw_u + extra
                borrow_room = borrow_room - extra
                rolled_short = (1.0 - terms.availability) * extra
                need = need - extra + rolled_short
                lender_due_next = lender_due_next + rolled_short

            # 1. free Treasuries, shortest first
            sale_units = np.zeros((n, n_lines))
            sale_units[:, :nt] = p[:, :nt] * (1.0 - costs.treasury_rate)
            sale_units[:, eq] = p[:, eq] * (1.0 - costs.equity_rate)
            q_t, v_t = _take(available, sale_units, need, order)
            available -= q_t
            need = need - v_t

            # 2. unwind pool collateral against amounts due to the lender tomorrow
            excess = (
                np.sum(pool_next * repo_units_next, axis=1) + repo_cash_next - repo_requirement_next
            )
            target_unwind = np.minimum(need, lender_due_next)
            for line in unwinds:
                proceeds_unit = sale_units[:, line]
                coverage_unit = repo_units_next[:, line]
                with np.errstate(divide="ignore", invalid="ignore"):
                    by_need = np.where(proceeds_unit > 0.0, target_unwind / proceeds_unit, 0.0)
                    by_cover = np.where(
                        coverage_unit > 0.0, np.maximum(excess, 0.0) / coverage_unit, 0.0
                    )
                quantity = np.minimum(np.minimum(by_need, by_cover), pool[:, line])
                quantity = np.maximum(quantity, 0.0)
                q_unwind[:, line] = quantity
                target_unwind = target_unwind - quantity * proceeds_unit
                excess = excess - quantity * coverage_unit
                need = need - quantity * proceeds_unit

            # 3. equities within the daily sale limit
            sellable = np.zeros_like(available)
            sellable[:, eq] = available[:, eq]
            if costs.equity_daily_limit is not None:
                sellable[:, eq] = np.minimum(sellable[:, eq], costs.equity_daily_limit)
            q_e, v_e = _take(sellable, sale_units, need, (eq,))
            available -= q_e
            need = need - v_e
            q_sale = q_t + q_e

            if policy is Policy.BUFFER:
                room = np.minimum(borrow_room, np.sum(available * repo_units, axis=1))
                extra = np.minimum(np.maximum(need, 0.0), room)
                q_extra, _ = _take(available, repo_units, extra, order)
                available -= q_extra
                q_u = q_u + q_extra
                draw_u = draw_u + extra

        # reservations at the decision
        free = free - q_sale
        pending_sale = pending_sale + q_sale
        pool = pool - q_unwind
        pending_unwind = pending_unwind + q_unwind

        peak = np.where(live, np.maximum(peak, cash_window + cash_deadline), peak)

        # --- 11:00 securities window
        cash = cash + sale_receivable * live_f
        sale_receivable = sale_receivable * (1.0 - live_f)
        cash = cash + unwind_free * live_f
        overnight = overnight - (applied_overnight + unwind_prepay) * live_f
        incremental = incremental - applied_incremental * live_f
        principal = principal - applied_terms * live_f[:, None]
        drawn = drawn - applied_standby * live_f
        unwind_receivable = unwind_receivable * (1.0 - live_f)

        cash = cash + (draw_u + draw_s) * live_f
        free = free - (q_u + q_s) * live_f[:, None]
        pool = pool + q_u * live_f[:, None]
        sb_pool = sb_pool + q_s * live_f[:, None]
        incremental = incremental + draw_u * live_f
        drawn = drawn + draw_s * live_f
        standby_peak = np.maximum(standby_peak, drawn)
        borrowed_peak = np.maximum(borrowed_peak, incremental)

        cash, paid = record.pay(cash, overnight_pay, code_overnight, Deadline.SECURITIES, day)
        overnight = overnight - np.where(paid, overnight_pay, 0.0)
        cash, paid = record.pay(cash, incremental_pay, code_incremental, Deadline.SECURITIES, day)
        incremental = incremental - np.where(paid, incremental_pay, 0.0)
        for j in range(n_terms):
            cash, paid = record.pay(cash, term_pay[:, j], code_term + j, Deadline.SECURITIES, day)
            principal[:, j] = principal[:, j] - np.where(paid, term_pay[:, j], 0.0)
        cash, paid = record.pay(cash, standby_pay, code_standby, Deadline.SECURITIES, day)
        drawn = drawn - np.where(paid, standby_pay, 0.0)

        alive = record.live.astype(np.float64)
        free = np.maximum(free - (q_repo + q_sb + q_ia.sum(axis=1)) * alive[:, None], 0.0)
        pool = pool + q_repo * alive[:, None]
        sb_pool = sb_pool + q_sb * alive[:, None]
        custodian = custodian + q_ia * alive[:, None, None]
        record.headroom(cash)

        # --- 16:00 close
        prices, values = marks(day)
        alive = record.live.astype(np.float64)
        sale_units_close = np.zeros((n, n_lines))
        sale_units_close[:, :nt] = prices[:, :nt] * (1.0 - costs.treasury_rate)
        sale_units_close[:, eq] = prices[:, eq] * (1.0 - costs.equity_rate)
        proceeds = np.sum(pending_sale * sale_units_close, axis=1) * alive
        unwound = np.sum(pending_unwind * sale_units_close, axis=1) * alive
        sale_receivable = sale_receivable + proceeds
        unwind_receivable = unwind_receivable + unwound
        sold_value = sold_value + proceeds + unwound
        unwound_value = unwound_value + unwound
        pending_sale = pending_sale * (1.0 - alive)[:, None]
        pending_unwind = pending_unwind * (1.0 - alive)[:, None]
        nav_close = nav(prices, values)
        failed_today = (record.failure_day == day) & ~record.live
        record.nav_at_failure = np.where(failed_today, nav_close, record.nav_at_failure)

        # --- 18:45 cash deadline
        cash, paid = record.pay(cash, repo_cash_due, code_repo_topup, Deadline.CASH, day)
        repo_cash = repo_cash + np.where(paid, repo_cash_due, 0.0)
        cash, paid = record.pay(cash, sb_cash_due, code_sb_topup, Deadline.CASH, day)
        sb_cash = sb_cash + np.where(paid, sb_cash_due, 0.0)
        for k in range(n_dealers):
            cash, paid = record.pay(cash, ia_cash_due[:, k], code_ia + k, Deadline.CASH, day)
            ia_cash[:, k] = ia_cash[:, k] + np.where(paid, ia_cash_due[:, k], 0.0)
        ranked = pay[:, tie_rank]
        sequence = np.argsort(-ranked, axis=1, kind="stable")
        dealer_order = np.asarray(tie_rank)[sequence]
        for position in range(n_dealers):
            dealer = dealer_order[:, position]
            amount = np.take_along_axis(pay_cash, dealer[:, None], axis=1)[:, 0]
            returned = np.take_along_axis(pay_return, dealer[:, None], axis=1)[:, 0]
            cash, paid = record.pay(cash, amount, code_vm + dealer, Deadline.CASH, day)
            settled = paid | (record.live & (amount <= 0.0))
            restricted = restricted - np.where(settled, returned, 0.0)
        record.headroom(cash)
        failed_today = (record.failure_day == day) & ~record.live
        record.nav_at_failure = np.where(failed_today, nav_close, record.nav_at_failure)

        survivors = record.live
        balance = np.where(made & survivors[:, None], values_prev, balance)
        inflow_new = receive_new.sum(axis=1)
        cash = cash + np.where(survivors, receive_return.sum(axis=1), 0.0)
        if received_margin_restricted:
            restricted = restricted + np.where(survivors, inflow_new, 0.0)
        else:
            cash = cash + np.where(survivors, inflow_new, 0.0)

        if trace_cash is not None:
            trace_cash[:, day] = cash
        prices_prev, values_prev = prices, values
        nav_prev = nav(prices, values)

    last_day = np.where(record.live, n_days, record.failure_day)
    return PathOutcomes(
        path_ids=paths.path_ids.copy(),
        failed=~record.live,
        failure_day=record.failure_day,
        deadline=record.deadline,
        obligation=record.obligation,
        unmet=record.unmet,
        free_cash_at_failure=record.cash_at_failure,
        nav_at_failure=record.nav_at_failure,
        min_headroom=record.min_headroom,
        peak_obligation=peak,
        standby_peak=standby_peak,
        sold_value=sold_value,
        unwound_value=unwound_value,
        borrowed_peak=borrowed_peak,
        equity_beyond=within(paths.first_equity_beyond_day, last_day),
        node_beyond=within(paths.first_node_beyond_day, last_day),
        obligations=keys,
        free_cash_close=trace_cash,
    )


_ARRAY_FIELDS: Final = (
    "path_ids",
    "failed",
    "failure_day",
    "deadline",
    "obligation",
    "unmet",
    "free_cash_at_failure",
    "nav_at_failure",
    "min_headroom",
    "peak_obligation",
    "standby_peak",
    "sold_value",
    "unwound_value",
    "borrowed_peak",
    "equity_beyond",
    "node_beyond",
)


def concatenate(outcomes: list[PathOutcomes]) -> PathOutcomes:
    """Outcomes of consecutive path blocks as one run.

    Raises:
        SizingError: If the blocks are empty or their obligation keys differ.
    """
    if not outcomes:
        raise SizingError("no outcomes to combine")
    keys = outcomes[0].obligations
    if any(item.obligations != keys for item in outcomes):
        raise SizingError("outcomes of different books cannot be combined")
    traces = [item.free_cash_close for item in outcomes]
    arrays = {
        name: np.concatenate([getattr(item, name) for item in outcomes]) for name in _ARRAY_FIELDS
    }
    return PathOutcomes(
        **arrays,
        obligations=keys,
        free_cash_close=(
            None
            if any(trace is None for trace in traces)
            else np.concatenate([trace for trace in traces if trace is not None])
        ),
    )


def simulate(
    book: SizingBook,
    path_model: PathModel,
    scenario: FundingScenario,
    policy: Policy,
    *,
    n_paths: int,
    root_seed: int,
    chunk: int,
    received_margin_restricted: bool = False,
) -> PathOutcomes:
    """Run paths ``0 .. n_paths - 1`` in blocks of at most ``chunk`` paths.

    The outcome of each path does not depend on ``n_paths`` or ``chunk``.
    """
    blocks = [
        run_model(
            book,
            block,
            scenario,
            policy,
            received_margin_restricted=received_margin_restricted,
        )
        for block in path_blocks(
            path_model,
            root_seed=root_seed,
            n_paths=n_paths,
            n_days=book.horizon_days,
            chunk=chunk,
        )
    ]
    return concatenate(blocks)
