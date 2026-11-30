"""Compact per-path summary of an engine run.

``summarise`` extracts from one path record (and, for a run with a default schedule, from
its close-out records) every per-path quantity the study's estimates need, as one row of
fixed-width numeric columns (``SUMMARY_DTYPE``); ``summary_array`` stacks rows into a
structured array that is cheap to store and aggregate for hundreds of thousands of paths.
Every column is an exact copy, or an exact function, of fields of the full record.

Conventions. Amounts are USD millions; days are business-day indices of the grid (day 0
the as-of close). A float column that does not apply to a path holds NaN; an integer day
column that does not apply holds 0; a flag holds 1 or 0, and -1 where it does not apply.
Counts the run does not record hold ``NOT_RECORDED`` (-1).

* **Financial days** are the days reconciled before the path is labelled post-failure:
  days 1 to the horizon on a surviving path, days 1 to the day the failure stops the path
  (the missed deadline, or the end of its grace period) on a failing one. Post-failure days
  are marked without cash movement and never enter a summary quantity other than
  ``nav_horizon``, ``terminal_free_cash`` and the default fields.
* **Daily headroom** is resources less obligations at the end of each financial day: free
  cash after the day's settlements less every obligation still owed overdue within a grace
  period; on a failure, the resources at the missed deadline less the obligation, which is
  minus the unmet amount. ``min_headroom`` is its smallest value and ``min_headroom_day``
  the first day it is reached. It is negative exactly on a path with a failure or an
  overdue obligation.
* **Drawdown** is the largest fall of close NAV below its running peak, the peak taken over
  the opening NAV and every earlier financial close.
* **Terminal free cash** is free cash at the horizon close, gross, and net of the financing
  newly taken on the horizon day: uncommitted borrowing and standby draws accepted at that
  day's decision.
* **Numerical-scale failures** are liquidity failures with an unmet amount below
  ``NUMERICAL_UNMET_AMOUNT``; they are failures under the contractual definition and are
  counted separately in every failure count.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple

import numpy as np
import numpy.typing as npt

from marginbound.counterparty.estimators import SMALL_UNMET_AMOUNT
from marginbound.counterparty.types import CloseOutRecord
from marginbound.funding.actions import BORROW, DRAW_STANDBY
from marginbound.institution.accounts import AttributionCategory
from marginbound.institution.positions import EventPosition
from marginbound.policies.optimised import RollingHorizonPolicy
from marginbound.simulation.obligations import ObligationKind
from marginbound.simulation.records import DailyRecord, PathRecord, PathStatus
from marginbound.simulation.standard import DefaultPathRun

BoolArray = npt.NDArray[np.bool_]
SummaryArray = npt.NDArray[np.void]
"""Structured array of ``SUMMARY_DTYPE`` rows."""

SUMMARY_SCHEMA_VERSION: Final = 1
"""Version of the summary columns."""
NUMERICAL_UNMET_AMOUNT: Final = SMALL_UNMET_AMOUNT
"""Unmet amount below which a failure is of numerical scale, USD millions."""
NOT_RECORDED: Final = -1
"""Value of a count the run does not record."""

STATUS_CODES: Final[dict[PathStatus, int]] = {
    PathStatus.VALID: 0,
    PathStatus.LIQUIDITY_FAILURE: 1,
    PathStatus.INVALID_INPUT: 2,
    PathStatus.OPTIMISER_ERROR: 3,
    PathStatus.COMPUTATIONAL_ERROR: 4,
}
"""Code of each path status."""
PARTIES: Final = ("repo_lender", "dealer_a", "dealer_b")
"""Parties a failing obligation can be owed to; code ``i + 1`` for ``PARTIES[i]``."""
SUMMARY_DEALERS: Final = ("dealer_a", "dealer_b")
"""Dealers of the close-out columns: suffix ``_a`` and ``_b``."""


class SummaryError(ValueError):
    """Raised when a record cannot be summarised or an array is not a summary array."""


class PathSummary(NamedTuple):
    """One row of the per-path summary; see ``SUMMARY_COLUMNS`` for units and meaning."""

    path_id: int
    status: int
    survival_days: int
    censored: int
    failure_day: int
    failure_position: int
    failure_class: int
    failure_counterparty: int
    failure_amount: float
    unmet_amount: float
    numerical_unmet: int
    nav_at_failure: float
    min_headroom: float
    min_headroom_day: int
    nav_min: float
    nav_min_day: int
    max_drawdown: float
    nav_horizon: float
    first_insolvent_day: int
    funding_cost: float
    liquidation_cost: float
    credit_loss: float
    terminal_free_cash: float
    terminal_new_borrowing: float
    terminal_new_standby: float
    terminal_free_cash_net: float
    engine_rejections: int
    policy_rejections: int
    policy_clips: int
    reconciliation_violations: int
    beyond_range: int
    default_weight: float
    default_day_a: int
    closeout_posted_a: float
    closeout_ia_a: float
    closeout_payable_a: float
    closeout_in_horizon_a: int
    default_day_b: int
    closeout_posted_b: float
    closeout_ia_b: float
    closeout_payable_b: float
    closeout_in_horizon_b: int


@dataclass(frozen=True, slots=True)
class SummaryColumn:
    """A column of the per-path summary.

    Attributes:
        name: Column name.
        dtype: NumPy type, explicit width and byte order.
        unit: Unit, or ``code``, ``flag``, ``day``, ``count``.
        definition: Exact definition from the path record.
    """

    name: str
    dtype: str
    unit: str
    definition: str


_D = "<f8"
SUMMARY_COLUMNS: Final[tuple[SummaryColumn, ...]] = (
    SummaryColumn(
        "path_id", "<i8", "identifier", "Global path identifier; -1 for a deterministic scenario."
    ),
    SummaryColumn(
        "status",
        "i1",
        "code",
        "Path status: 0 valid, 1 liquidity failure, 2 invalid input, "
        "3 optimiser error, 4 computational error.",
    ),
    SummaryColumn(
        "survival_days",
        "<i2",
        "day",
        "Business days to the missed deadline of the failure, or the horizon "
        "when censored; -1 for a non-financial status.",
    ),
    SummaryColumn(
        "censored", "i1", "flag", "1 when survival is censored at the horizon; 0 otherwise."
    ),
    SummaryColumn(
        "failure_day", "<i2", "day", "Day of the missed deadline of the failure; 0 without failure."
    ),
    SummaryColumn(
        "failure_position",
        "i1",
        "code",
        "Event-order position of the failing obligation (EventPosition value); 0 without failure.",
    ),
    SummaryColumn(
        "failure_class",
        "i1",
        "code",
        "Rank of the failing obligation's class in the settlement order "
        "(ObligationKind.rank, 1 first); 0 without failure.",
    ),
    SummaryColumn(
        "failure_counterparty",
        "i1",
        "code",
        "Party owed: 1 repo lender, 2 dealer A, 3 dealer B; 0 without failure.",
    ),
    SummaryColumn(
        "failure_amount", _D, "USD m", "Amount due of the failing obligation; NaN without failure."
    ),
    SummaryColumn(
        "unmet_amount", _D, "USD m", "Unmet amount at the missed deadline; NaN without failure."
    ),
    SummaryColumn(
        "numerical_unmet",
        "i1",
        "flag",
        "1 for a failure with an unmet amount below 1e-6; 0 otherwise.",
    ),
    SummaryColumn(
        "nav_at_failure", _D, "USD m", "NAV at the missed deadline; NaN without failure."
    ),
    SummaryColumn(
        "min_headroom",
        _D,
        "USD m",
        "Smallest daily headroom over the financial days, minus the unmet "
        "amount on a failure; NaN when no day was reconciled and no failure.",
    ),
    SummaryColumn(
        "min_headroom_day", "<i2", "day", "First day the smallest headroom is reached; 0 when NaN."
    ),
    SummaryColumn(
        "nav_min", _D, "USD m", "Smallest close NAV over the financial days; NaN without one."
    ),
    SummaryColumn(
        "nav_min_day", "<i2", "day", "First day of the smallest close NAV; 0 without one."
    ),
    SummaryColumn(
        "max_drawdown",
        _D,
        "USD m",
        "Largest fall of close NAV below its running peak over the opening NAV "
        "and the financial days; NaN without a financial day.",
    ),
    SummaryColumn(
        "nav_horizon",
        _D,
        "USD m",
        "NAV at the horizon close as recorded (marked without cash movement "
        "after a failure); NaN when the horizon was not reconciled.",
    ),
    SummaryColumn(
        "first_insolvent_day",
        "<i2",
        "day",
        "First day whose close NAV was at or below the insolvency threshold, "
        "any day; 0 when never.",
    ),
    SummaryColumn(
        "funding_cost",
        _D,
        "USD m",
        "Funding interest and fees over the financial days, a cost positive.",
    ),
    SummaryColumn(
        "liquidation_cost",
        _D,
        "USD m",
        "Transaction (liquidation) cost over the financial days, positive.",
    ),
    SummaryColumn(
        "credit_loss",
        _D,
        "USD m",
        "Credit loss recognised over the financial days, a loss positive.",
    ),
    SummaryColumn(
        "terminal_free_cash",
        _D,
        "USD m",
        "Free cash at the horizon close, gross; NaN when not reconciled.",
    ),
    SummaryColumn(
        "terminal_new_borrowing",
        _D,
        "USD m",
        "Uncommitted borrowing accepted at the horizon day's decision.",
    ),
    SummaryColumn(
        "terminal_new_standby", _D, "USD m", "Standby draws accepted at the horizon day's decision."
    ),
    SummaryColumn(
        "terminal_free_cash_net", _D, "USD m", "Terminal free cash less the two previous columns."
    ),
    SummaryColumn("engine_rejections", "<i4", "count", "Actions the engine rejected and omitted."),
    SummaryColumn(
        "policy_rejections",
        "<i4",
        "count",
        "Proposals the common validator rejected inside the rolling-horizon "
        "policy; -1 for a policy that keeps no validation record.",
    ),
    SummaryColumn(
        "policy_clips",
        "<i4",
        "count",
        "Clips the common validator made inside the rolling-horizon policy; "
        "-1 for a policy that keeps no validation record.",
    ),
    SummaryColumn(
        "reconciliation_violations", "<i4", "count", "Reconciliation identities found not to hold."
    ),
    SummaryColumn(
        "beyond_range",
        "i1",
        "flag",
        "1 when some day up to the failure (or the horizon) is beyond the "
        "regime window's one-day range in equity or at the 5-year node; -1 for "
        "a deterministic scenario.",
    ),
    SummaryColumn(
        "default_weight",
        _D,
        "probability",
        "Weight F_n = 1 - exp(-Lambda_n(H)) of the paired conditional-on-default "
        "design; NaN outside it.",
    ),
    SummaryColumn(
        "default_day_a",
        "<i2",
        "day",
        "Day of dealer A's default determined on the path; 0 when none.",
    ),
    SummaryColumn(
        "closeout_posted_a",
        _D,
        "USD m",
        "Variation margin posted to dealer A at its termination; NaN when none.",
    ),
    SummaryColumn(
        "closeout_ia_a",
        _D,
        "USD m",
        "Independent amount at dealer A's custodian at its default; NaN when none.",
    ),
    SummaryColumn(
        "closeout_payable_a",
        _D,
        "USD m",
        "Cash payable by the fund at dealer A's close-out, when the amount was "
        "fixed; NaN otherwise.",
    ),
    SummaryColumn(
        "closeout_in_horizon_a",
        "i1",
        "flag",
        "1 when dealer A's close-out settled inside the horizon; -1 when none.",
    ),
    SummaryColumn("default_day_b", "<i2", "day", "As default_day_a, for dealer B."),
    SummaryColumn("closeout_posted_b", _D, "USD m", "As closeout_posted_a, for dealer B."),
    SummaryColumn("closeout_ia_b", _D, "USD m", "As closeout_ia_a, for dealer B."),
    SummaryColumn("closeout_payable_b", _D, "USD m", "As closeout_payable_a, for dealer B."),
    SummaryColumn("closeout_in_horizon_b", "i1", "flag", "As closeout_in_horizon_a, for dealer B."),
)
"""Every column, in row order."""

if tuple(c.name for c in SUMMARY_COLUMNS) != PathSummary._fields:
    raise SummaryError("the summary columns and the summary row disagree")

SUMMARY_DTYPE: Final = np.dtype([(c.name, c.dtype) for c in SUMMARY_COLUMNS])
"""Packed structured type of a summary row."""


def _financial_days(record: PathRecord) -> tuple[DailyRecord, ...]:
    days: list[DailyRecord] = []
    for daily in record.daily:
        if daily.post_failure:
            break
        days.append(daily)
    return tuple(days)


def _overdue_amount(record: PathRecord, daily: DailyRecord) -> float:
    if not daily.obligations_overdue:
        return 0.0
    amounts = {item.obligation.identifier: item.obligation.amount for item in record.obligations}
    try:
        return math.fsum(amounts[identifier] for identifier in daily.obligations_overdue)
    except KeyError as exc:
        raise SummaryError(f"overdue obligation {exc} is not in the obligation book") from None


def _headroom(record: PathRecord, days: Sequence[DailyRecord]) -> tuple[float, int]:
    values = [(daily.free_cash - _overdue_amount(record, daily), daily.day) for daily in days]
    if record.failure is not None:
        values.append((-record.failure.unmet_amount, record.failure.day))
    if not values:
        return math.nan, 0
    smallest = min(value for value, _ in values)
    day = min(d for value, d in values if value == smallest)
    return smallest, day


def _nav_path(days: Sequence[DailyRecord], opening_nav: float) -> tuple[float, int, float]:
    if not days:
        return math.nan, 0, math.nan
    smallest = min(daily.nav for daily in days)
    day = next(daily.day for daily in days if daily.nav == smallest)
    peak = opening_nav
    drawdown = 0.0
    for daily in days:
        drawdown = max(drawdown, peak - daily.nav)
        peak = max(peak, daily.nav)
    return smallest, day, drawdown


def _cost(days: Sequence[DailyRecord], category: AttributionCategory) -> float:
    total = math.fsum(daily.attribution.get(str(category), 0.0) for daily in days)
    return 0.0 - total


def _horizon(record: PathRecord) -> DailyRecord | None:
    try:
        return record.day(record.horizon_days)
    except KeyError:
        return None


def _new_financing(record: PathRecord, kind: str) -> float:
    amounts: list[float] = []
    for action in record.actions:
        if action.day != record.horizon_days or not action.accepted or action.kind != kind:
            continue
        amount = action.action.get("amount")
        if isinstance(amount, bool) or not isinstance(amount, int | float):
            raise SummaryError(f"a {kind} action records no amount")
        amounts.append(float(amount))
    return math.fsum(amounts)


def _policy_counts(policy: object | None) -> tuple[int, int]:
    if not isinstance(policy, RollingHorizonPolicy):
        return NOT_RECORDED, NOT_RECORDED
    rejected = 0
    clips = 0
    for decision in policy.decisions:
        for entry in decision.validation.entries:
            rejected += 0 if entry.validation.accepted else 1
            clips += len(entry.clips)
    return rejected, clips


def _beyond(record: PathRecord, beyond_range: Sequence[bool] | BoolArray | None) -> int:
    if beyond_range is None:
        return -1
    flags = np.asarray(beyond_range, dtype=np.bool_)
    last = record.failure.day if record.failure is not None else record.horizon_days
    if flags.ndim != 1 or flags.shape[0] < last + 1:
        raise SummaryError(f"beyond-range flags must cover days 0 to {last}")
    return int(bool(np.any(flags[1 : last + 1])))


def _party(counterparty: str) -> int:
    try:
        return PARTIES.index(counterparty) + 1
    except ValueError:
        raise SummaryError(f"no party code for {counterparty!r}") from None


_NO_CLOSE_OUT: Final = (0, math.nan, math.nan, math.nan, -1)


def _close_out(
    records: Sequence[CloseOutRecord], dealer: str
) -> tuple[int, float, float, float, int]:
    found = [item for item in records if item.dealer == dealer]
    if not found:
        return _NO_CLOSE_OUT
    if len(found) > 1:
        raise SummaryError(f"two close-outs of {dealer}")
    item = found[0]
    payable = item.fund_payable if item.fixed else math.nan
    return (
        item.dates.default_day,
        item.posted,
        item.independent_amount,
        payable,
        int(item.settled_in_horizon),
    )


def summarise(
    run: PathRecord | DefaultPathRun,
    *,
    path_id: int,
    opening_nav: float,
    beyond_range: Sequence[bool] | BoolArray | None,
    policy: object | None = None,
    default_weight: float = math.nan,
) -> PathSummary:
    """The summary row of one path.

    Args:
        run: The path record, or the run with a default schedule (its close-out records
            fill the default columns).
        path_id: Global path identifier; ``DETERMINISTIC_PATH_ID`` for a scenario.
        opening_nav: NAV of the opened institution before the run, USD millions.
        beyond_range: Day-indexed flags of the market path (index 0 the as-of close) that
            a day's equity innovation or 5-year node change lies outside the regime
            window's range, covering at least day 0 to the failure day (or the horizon);
            None for a deterministic scenario.
        policy: The policy instance that ran this path and only this path; its validation
            record gives the policy-level counts. Rule policies keep none.
        default_weight: Weight ``F_n`` of the paired conditional-on-default design.

    Raises:
        SummaryError: If an input is inconsistent with the record.
    """
    if isinstance(run, DefaultPathRun):
        record, close_outs = run.record, run.close_outs
    elif isinstance(run, PathRecord):
        record, close_outs = run, ()
    else:
        raise SummaryError(f"expected a PathRecord or DefaultPathRun, got {run!r}")
    if not math.isfinite(opening_nav):
        raise SummaryError("the opening NAV is finite")
    if not (math.isnan(default_weight) or 0.0 <= default_weight <= 1.0):
        raise SummaryError("a default weight is a probability")
    failure = record.failure
    days = _financial_days(record)
    headroom, headroom_day = _headroom(record, days)
    nav_min, nav_min_day, drawdown = _nav_path(days, opening_nav)
    horizon = _horizon(record)
    terminal = math.nan if horizon is None else horizon.free_cash
    borrowing = _new_financing(record, BORROW)
    standby = _new_financing(record, DRAW_STANDBY)
    rejected, clips = _policy_counts(policy)
    a = _close_out(close_outs, SUMMARY_DEALERS[0])
    b = _close_out(close_outs, SUMMARY_DEALERS[1])
    unknown = {item.dealer for item in close_outs} - set(SUMMARY_DEALERS)
    if unknown:
        raise SummaryError(f"no close-out columns for {sorted(unknown)}")
    return PathSummary(
        path_id=int(path_id),
        status=STATUS_CODES[record.status],
        survival_days=-1 if record.survival_days is None else record.survival_days,
        censored=int(record.censored),
        failure_day=0 if failure is None else failure.day,
        failure_position=0 if failure is None else int(failure.position),
        failure_class=0 if failure is None else failure.kind.rank,
        failure_counterparty=0 if failure is None else _party(failure.counterparty),
        failure_amount=math.nan if failure is None else failure.amount,
        unmet_amount=math.nan if failure is None else failure.unmet_amount,
        numerical_unmet=int(failure is not None and failure.unmet_amount < NUMERICAL_UNMET_AMOUNT),
        nav_at_failure=math.nan if failure is None else failure.nav,
        min_headroom=headroom,
        min_headroom_day=headroom_day,
        nav_min=nav_min,
        nav_min_day=nav_min_day,
        max_drawdown=drawdown,
        nav_horizon=math.nan if horizon is None else horizon.nav,
        first_insolvent_day=record.first_insolvent_day or 0,
        funding_cost=_cost(days, AttributionCategory.FUNDING_COST),
        liquidation_cost=_cost(days, AttributionCategory.TRANSACTION_COST),
        credit_loss=_cost(days, AttributionCategory.CREDIT_LOSS),
        terminal_free_cash=terminal,
        terminal_new_borrowing=borrowing,
        terminal_new_standby=standby,
        terminal_free_cash_net=terminal - borrowing - standby,
        engine_rejections=sum(1 for action in record.actions if not action.accepted),
        policy_rejections=rejected,
        policy_clips=clips,
        reconciliation_violations=record.reconciliation_violations,
        beyond_range=_beyond(record, beyond_range),
        default_weight=float(default_weight),
        default_day_a=a[0],
        closeout_posted_a=a[1],
        closeout_ia_a=a[2],
        closeout_payable_a=a[3],
        closeout_in_horizon_a=a[4],
        default_day_b=b[0],
        closeout_posted_b=b[1],
        closeout_ia_b=b[2],
        closeout_payable_b=b[3],
        closeout_in_horizon_b=b[4],
    )


def summary_array(rows: Sequence[PathSummary]) -> SummaryArray:
    """Rows stacked into a structured array of ``SUMMARY_DTYPE``, in the order given.

    Raises:
        SummaryError: If a row is not a ``PathSummary``.
    """
    if any(not isinstance(row, PathSummary) for row in rows):
        raise SummaryError("rows must be PathSummary values")
    array: SummaryArray = np.array([tuple(row) for row in rows], dtype=SUMMARY_DTYPE)
    return array


def empty_summary(count: int = 0) -> SummaryArray:
    """A zero-filled summary array of ``count`` rows."""
    array: SummaryArray = np.zeros(count, dtype=SUMMARY_DTYPE)
    return array


def check_summary(array: object) -> SummaryArray:
    """The argument as a summary array.

    Raises:
        SummaryError: If it is not a one-dimensional array of ``SUMMARY_DTYPE``.
    """
    if not isinstance(array, np.ndarray) or array.dtype != SUMMARY_DTYPE or array.ndim != 1:
        raise SummaryError("expected a one-dimensional array of SUMMARY_DTYPE")
    checked: SummaryArray = array
    return checked


def row(array: SummaryArray, index: int) -> PathSummary:
    """Row ``index`` of a summary array as a ``PathSummary`` of Python numbers."""
    values = check_summary(array)[index].tolist()
    return PathSummary(*values)


# Masks -------------------------------------------------------------------------------------


def financial_mask(array: SummaryArray) -> BoolArray:
    """Paths with a financial status (valid or liquidity failure)."""
    status = check_summary(array)["status"]
    mask: BoolArray = status <= STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]
    return mask


def computational_mask(array: SummaryArray) -> BoolArray:
    """Paths with a non-financial status, excluded from financial denominators."""
    mask: BoolArray = ~financial_mask(array)
    return mask


def failure_mask(array: SummaryArray) -> BoolArray:
    """Paths with a liquidity failure under the contractual definition."""
    mask: BoolArray = check_summary(array)["status"] == STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]
    return mask


def numerical_failure_mask(array: SummaryArray) -> BoolArray:
    """Liquidity failures with an unmet amount below ``NUMERICAL_UNMET_AMOUNT``."""
    mask: BoolArray = failure_mask(array) & (array["numerical_unmet"] == 1)
    return mask


def economic_failure_mask(array: SummaryArray) -> BoolArray:
    """Liquidity failures with an unmet amount of at least ``NUMERICAL_UNMET_AMOUNT``."""
    mask: BoolArray = failure_mask(array) & (array["numerical_unmet"] == 0)
    return mask


def trapped_collateral(array: SummaryArray, dealer: str) -> npt.NDArray[np.float64]:
    """Collateral of the fund trapped by a dealer's default: variation margin posted at the
    termination plus the independent amount at the dealer's custodian; NaN without a
    default of the dealer.

    Raises:
        SummaryError: If the dealer has no close-out columns.
    """
    if dealer not in SUMMARY_DEALERS:
        raise SummaryError(f"no close-out columns for {dealer!r}")
    suffix = "_a" if dealer == SUMMARY_DEALERS[0] else "_b"
    checked = check_summary(array)
    total: npt.NDArray[np.float64] = (
        checked["closeout_posted" + suffix] + checked["closeout_ia" + suffix]
    )
    return total


def status_of(code: int) -> PathStatus:
    """Path status of a status code.

    Raises:
        SummaryError: If the code is unknown.
    """
    for status, value in STATUS_CODES.items():
        if value == code:
            return status
    raise SummaryError(f"unknown status code {code}")


def obligation_class_of(code: int) -> ObligationKind:
    """Obligation class of a ``failure_class`` code.

    Raises:
        SummaryError: If the code is unknown.
    """
    for kind in ObligationKind:
        if kind.rank == code:
            return kind
    raise SummaryError(f"unknown obligation class code {code}")


def position_of(code: int) -> EventPosition:
    """Event position of a ``failure_position`` code.

    Raises:
        SummaryError: If the code is unknown.
    """
    try:
        return EventPosition(code)
    except ValueError:
        raise SummaryError(f"unknown position code {code}") from None


def party_of(code: int) -> str:
    """Party of a ``failure_counterparty`` code.

    Raises:
        SummaryError: If the code is unknown.
    """
    if not 1 <= code <= len(PARTIES):
        raise SummaryError(f"unknown party code {code}")
    return PARTIES[code - 1]


__all__ = [
    "NOT_RECORDED",
    "NUMERICAL_UNMET_AMOUNT",
    "PARTIES",
    "STATUS_CODES",
    "SUMMARY_COLUMNS",
    "SUMMARY_DEALERS",
    "SUMMARY_DTYPE",
    "SUMMARY_SCHEMA_VERSION",
    "PathSummary",
    "SummaryArray",
    "SummaryColumn",
    "SummaryError",
    "check_summary",
    "computational_mask",
    "economic_failure_mask",
    "empty_summary",
    "failure_mask",
    "financial_mask",
    "numerical_failure_mask",
    "obligation_class_of",
    "party_of",
    "position_of",
    "row",
    "status_of",
    "summarise",
    "summary_array",
    "trapped_collateral",
]
