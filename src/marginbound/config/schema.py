"""Configuration schema for the fund, its contracts and the funding regimes.

All monetary amounts are USD millions. Rates, spreads, haircuts and percentages are
decimals (0.05 means 5%). Clock times are New York local times and label positions in the
daily event order. Day indices count business days on the simulation grid: day 0 is the
as-of date and day 1 is the first simulated business day. A lag of n days means n business
days after the reference day.

Terms that admit a single convention in the model are typed as literals so that every
contract term is explicit in the configuration file and an unsupported value is rejected
on load.
"""

from __future__ import annotations

import calendar
import datetime as dt
import itertools
import json
import math
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION: Literal[2] = 2

UsdMillions = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
PositiveUsdMillions = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
UnitRate = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
Haircut = Annotated[float, Field(ge=0.0, lt=1.0, allow_inf_nan=False)]
Spread = Annotated[float, Field(ge=-0.05, le=0.20, allow_inf_nan=False)]
Multiplier = Annotated[float, Field(ge=1.0, le=10.0, allow_inf_nan=False)]
Percentage = Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)]
Identifier = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")]
BusinessDays = Annotated[int, Field(ge=0, le=260)]
PositiveBusinessDays = Annotated[int, Field(ge=1, le=260)]
DayIndex = Annotated[int, Field(ge=0)]
Years = Annotated[float, Field(ge=0.0, le=100.0, allow_inf_nan=False)]

SWAP_PAR_RATE_SANITY_BOUND = 0.10
"""Largest par rate (decimal, annual) used to bound a swap's annuity and fixed-leg duration.

Ten percent lies well above any observed USD SOFR par swap rate. At this bound a 10-year
annual swap has an annuity of 6.14 years and an annuity-style fixed-leg modified duration
(fixed coupons alone) of 4.73 years; at a zero rate these are 10 and 5.5 years."""

_IMPLIED_RATE_ITERATIONS = 100
"""Bisection steps solving a level par rate from an annuity; the bracket narrows to below
1e-30 of the sanity bound, beyond double precision."""

BASIS_POINT = 1e-4


class ConfigError(ValueError):
    """Raised when a configuration file cannot be read or does not satisfy the schema."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


# ---------------------------------------------------------------------------
# Enumerations


class ForwardPosition(StrEnum):
    """Direction of the fund in an equity forward."""

    LONG = "long"
    SHORT = "short"


class SwapPosition(StrEnum):
    """Direction of the fund in an overnight-index swap."""

    PAY_FIXED = "pay_fixed"
    RECEIVE_FIXED = "receive_fixed"


class DurationBucket(StrEnum):
    """Fixed-leg modified-duration bucket of a swap, measured on the as-of curve.

    The duration is the annuity-style measure: the modified duration of the remaining fixed
    coupons alone, without the notional. Below 2 years; from 2 to 5 years inclusive; above
    5 years.
    """

    BELOW_2Y = "below_2y"
    FROM_2Y_TO_5Y = "from_2y_to_5y"
    ABOVE_5Y = "above_5y"

    def contains(self, duration_years: float) -> bool:
        """True when a modified duration in years falls in the bucket."""
        match self:
            case DurationBucket.BELOW_2Y:
                return duration_years < 2.0
            case DurationBucket.FROM_2Y_TO_5Y:
                return 2.0 <= duration_years <= 5.0
            case DurationBucket.ABOVE_5Y:
                return duration_years > 5.0

    def overlaps(self, lower_years: float, upper_years: float) -> bool:
        """True when the closed interval [lower, upper] meets the bucket."""
        match self:
            case DurationBucket.BELOW_2Y:
                return lower_years < 2.0
            case DurationBucket.FROM_2Y_TO_5Y:
                return lower_years <= 5.0 and upper_years >= 2.0
            case DurationBucket.ABOVE_5Y:
                return upper_years > 5.0


class Location(StrEnum):
    """Location of a security quantity. Every unit is in exactly one location."""

    FREE = "free"
    REPO_POOL = "repo_pool"
    STANDBY_POOL = "standby_pool"
    CUSTODIAN = "custodian"
    """Posted as independent amount for the dealer named on the inventory entry."""


class Commitment(StrEnum):
    """Commitment type of a funding line."""

    UNCOMMITTED = "uncommitted"
    COMMITTED = "committed"


class CostLevel(StrEnum):
    """Liquidation-cost level selected by a funding regime."""

    NORMAL = "normal"
    STRESSED = "stressed"
    SEVERE = "severe"


class DayCount(StrEnum):
    """Day-count convention."""

    ACT_360 = "ACT/360"
    ACT_365 = "ACT/365"
    ACT_ACT = "ACT/ACT"


class BusinessDayConvention(StrEnum):
    """Adjustment of an unadjusted contractual date that is not a business day."""

    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"


class RoundingDirection(StrEnum):
    """Direction in which a transfer amount is rounded to the rounding increment."""

    UP = "up"
    DOWN = "down"


class ReceivedCashUse(StrEnum):
    """Use of variation-margin cash received by the fund."""

    USABLE = "usable"
    """Free cash of the receiver, with a collateral-return liability."""
    RESTRICTED = "restricted"
    """Held as restricted cash; cannot fund other obligations."""


class Custody(StrEnum):
    """Holder of independent-amount collateral."""

    SEGREGATED_CUSTODIAN = "segregated_custodian"
    """Third-party custodian; not reusable by the dealer."""
    HELD_BY_DEALER = "held_by_dealer"
    """Held by the dealer; its value joins the unsecured claim on dealer default."""


class GraceObligation(StrEnum):
    """Obligations owed to a dealer that a grace period can cover."""

    VARIATION_MARGIN = "variation_margin"
    INDEPENDENT_AMOUNT = "independent_amount"
    CLOSE_OUT = "close_out"


class InterestTiming(StrEnum):
    """When interest on a funding line is paid in cash."""

    DAILY_WITH_ROLL = "daily_with_roll"
    AT_MATURITY = "at_maturity"


class UnwindApplication(StrEnum):
    """Destination of a pledged-security sale's net proceeds, applied in the listed order."""

    LENDER_DUE_TODAY = "lender_due_today"
    """Amounts due to the lender on the settlement day under the obligations in scope."""
    OVERNIGHT_PREPAYMENT = "overnight_prepayment"
    FREE_CASH = "free_cash"


class LenderObligation(StrEnum):
    """Obligations owed to the secured-funding lender."""

    REPO = "repo"
    """Repo tranches: principal, interest and coverage deficits."""
    INCREMENTAL = "incremental"
    """Uncommitted incremental overnight borrowing."""
    STANDBY = "standby"
    """Standby facility draws, interest, fees and standby pool deficits."""


class InterestPaidWith(StrEnum):
    """Payment that carries the interest earned on cash collateral."""

    OVERNIGHT_REPO_INTEREST = "overnight_repo_interest"
    STANDBY_INTEREST = "standby_interest"
    COLLATERAL_INTEREST = "collateral_interest"
    """Variation-margin collateral interest under the derivatives agreement."""


class CollateralInterestSettlement(StrEnum):
    """Settlement of the interest earned on cash collateral held by a secured party."""

    NETTED_WHEN_COVERED_ELSE_NEXT_WINDOW = "netted_when_covered_else_next_securities_window"
    """Netted against the interest named by interest_paid_with that the fund owes the same
    day when that interest is at least as large; otherwise paid to the fund at the start of
    the securities window unnetted_interest_payment_lag_days business days later."""
    WITH_COLLATERAL_INTEREST = "with_collateral_interest"
    """Paid on the collateral-interest payment date of the derivatives agreement."""


class CashDeadlinePayment(StrEnum):
    """Payments by the fund at the cash deadline."""

    COVERAGE_DEFICIT_CASH = "coverage_deficit_cash"
    """Cash parts of called coverage deficits."""
    VARIATION_MARGIN = "variation_margin"
    CLOSE_OUT_OWED_BY_FUND = "close_out_owed_by_fund"
    COLLATERAL_INTEREST = "collateral_interest"
    COMMITMENT_FEE = "commitment_fee"


CASH_DEADLINE_PAYMENT_ORDER = (
    CashDeadlinePayment.COVERAGE_DEFICIT_CASH,
    CashDeadlinePayment.VARIATION_MARGIN,
    CashDeadlinePayment.CLOSE_OUT_OWED_BY_FUND,
    CashDeadlinePayment.COLLATERAL_INTEREST,
    CashDeadlinePayment.COMMITMENT_FEE,
)
"""Settlement order of the fund's payments at the cash deadline; also the failure priority."""


class CashDeadlineReceipt(StrEnum):
    """Cash owed to the fund that arrives at the cash deadline, after every payment."""

    VARIATION_MARGIN = "variation_margin"
    COLLATERAL_INTEREST = "collateral_interest"
    CLOSE_OUT_OWED_TO_FUND = "close_out_owed_to_fund"


CASH_DEADLINE_RECEIPT_ORDER = (
    CashDeadlineReceipt.VARIATION_MARGIN,
    CashDeadlineReceipt.COLLATERAL_INTEREST,
    CashDeadlineReceipt.CLOSE_OUT_OWED_TO_FUND,
)
"""Order in which cash owed to the fund arrives at the cash deadline."""


class CoverageDeficitSource(StrEnum):
    """Collateral arrangement whose coverage test produced a deficit."""

    REPO_POOL = "repo_pool"
    STANDBY_POOL = "standby_pool"
    INDEPENDENT_AMOUNT = "independent_amount"
    """Independent-amount requirement of the dealer named on the entry."""


class CashCollateralScope(StrEnum):
    """What cash collateral held by a secured party secures."""

    POOL_AS_A_WHOLE = "pool_as_a_whole"
    """Every obligation secured by the pool, not a particular tranche or draw."""
    DEALER_REQUIREMENT = "dealer_requirement"
    """The independent-amount requirement of one dealer."""


class ClaimPart(StrEnum):
    """Component of an unsecured claim on a defaulted dealer's estate."""

    INDEPENDENT_AMOUNT = "independent_amount"
    POSTED_COLLATERAL = "posted_collateral"
    REPLACEMENT_COST = "replacement_cost"


IA_HELD_BY_DEALER_CLAIM_SPLIT = (
    ClaimPart.INDEPENDENT_AMOUNT,
    ClaimPart.POSTED_COLLATERAL,
    ClaimPart.REPLACEMENT_COST,
)
"""Order in which a positive claim is split when the dealer holds the independent amount."""


class StandbyCondition(StrEnum):
    """Conditions of availability of the standby facility."""

    NO_LIQUIDITY_FAILURE = "no_liquidity_failure"
    NAV_FLOOR = "nav_floor"
    """NAV at the latest close at least the minimum fraction of opening NAV."""
    NOTHING_OVERDUE_TO_LENDER = "nothing_overdue_to_lender"
    NO_OBLIGATION_PAST_DEADLINE = "no_obligation_past_deadline"
    """Cross-default: no obligation under any agreement unpaid past its deadline,
    including during a grace period."""
    ELIGIBLE_COLLATERAL_DELIVERED = "eligible_collateral_delivered"


class ScheduledDate(_Model):
    """A contractual date together with its stated business-day index on the grid."""

    date: dt.date
    day: DayIndex


def _is_business_day(day: dt.date, holidays: frozenset[dt.date]) -> bool:
    return day.weekday() < 5 and day not in holidays


def _add_months(day: dt.date, months: int) -> dt.date:
    month_index = day.month - 1 + months
    year, month = day.year + month_index // 12, month_index % 12 + 1
    return dt.date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


# ---------------------------------------------------------------------------
# Time


class TimeSettings(_Model):
    """Simulation calendar and time conventions.

    The holiday list is authoritative for the dates it covers; outside that range only
    weekends are treated as non-business days.
    """

    as_of: dt.date
    """Opening state, curves and inception terms are fixed at this close."""
    start: dt.date
    horizon_days: Annotated[int, Field(ge=1, le=260)]
    closeout_extension_days: BusinessDays
    """Business days of market factors beyond the horizon for exposure-only runs."""
    holidays: tuple[dt.date, ...]
    date_adjustment: BusinessDayConvention
    """Adjustment of a contractual date that falls on a non-business day."""
    accrual_periods_adjusted: bool
    """False when accrual periods run between unadjusted dates."""
    money_market_day_count: DayCount
    treasury_accrual_day_count: DayCount
    default_intensity_day_count: DayCount
    volatility_time: Literal["business_day"]
    """Volatility accrues per business day; a gap across non-business days is one draw."""

    @field_validator("holidays")
    @classmethod
    def _holidays_sorted_unique(cls, value: tuple[dt.date, ...]) -> tuple[dt.date, ...]:
        if list(value) != sorted(set(value)):
            raise ValueError("holidays must be strictly increasing")
        if any(day.weekday() >= 5 for day in value):
            raise ValueError("holidays must fall on weekdays")
        return value

    @model_validator(mode="after")
    def _start_follows_as_of(self) -> Self:
        holidays = frozenset(self.holidays)
        if not _is_business_day(self.as_of, holidays):
            raise ValueError("as_of must be a business day")
        if self.start <= self.as_of or not _is_business_day(self.start, holidays):
            raise ValueError("start must be a business day after as_of")
        probe = self.as_of + dt.timedelta(days=1)
        while probe < self.start:
            if _is_business_day(probe, holidays):
                raise ValueError("start must be the first business day after as_of")
            probe += dt.timedelta(days=1)
        return self

    @property
    def grid_days(self) -> int:
        """Number of business days on the grid, including the close-out extension."""
        return self.horizon_days + self.closeout_extension_days

    @property
    def last_grid_date(self) -> dt.date:
        """Calendar date of the last grid day, including the close-out extension."""
        holidays = frozenset(self.holidays)
        day, count = self.as_of, 0
        while count < self.grid_days:
            day += dt.timedelta(days=1)
            if _is_business_day(day, holidays):
                count += 1
        return day


# ---------------------------------------------------------------------------
# Holdings


def _parse_month_day(value: str) -> tuple[int, int]:
    parts = value.split("-")
    if len(parts) != 2 or not all(part.isdigit() and len(part) == 2 for part in parts):
        raise ValueError(f"month-day {value!r} must have the form MM-DD")
    month, day = int(parts[0]), int(parts[1])
    dt.date(2001, month, day)
    return month, day


class TreasuryLine(_Model):
    """A Treasury note line. Opening value is the dirty market value at the as-of close."""

    line_id: Identifier
    description: str
    maturity: dt.date
    coupon_month_days: tuple[str, ...] = Field(min_length=1, max_length=12)
    coupon_payments: tuple[ScheduledDate, ...]
    """Coupon payment dates falling on the simulation horizon, with stated day indices."""
    coupon_rate_increment: Annotated[float, Field(gt=0.0, le=0.01, allow_inf_nan=False)]
    """Coupon rate is the as-of par yield rounded down to this increment (decimal)."""
    face_rule: Literal["dirty_value_at_as_of"]
    """Face amount is solved so the dirty market value at the as-of close is the opening value."""
    opening_market_value: UsdMillions
    first_order_modified_duration: Years
    """Modified duration in years at the as-of date; a first-order reporting figure."""

    @field_validator("coupon_month_days")
    @classmethod
    def _valid_month_days(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        parsed = [_parse_month_day(item) for item in value]
        if parsed != sorted(set(parsed)):
            raise ValueError("coupon_month_days must be strictly increasing")
        return value

    @model_validator(mode="after")
    def _maturity_on_coupon_cycle(self) -> Self:
        if (self.maturity.month, self.maturity.day) not in self.coupon_month_pairs:
            raise ValueError("maturity must fall on a coupon month-day")
        return self

    @property
    def coupon_month_pairs(self) -> tuple[tuple[int, int], ...]:
        """Coupon anniversaries as (month, day) pairs."""
        return tuple(_parse_month_day(item) for item in self.coupon_month_days)


class EquityHolding(_Model):
    """Equity portfolio tracking a total-return index."""

    line_id: Identifier
    description: str
    index_level: PositiveUsdMillions
    """Index level at the as-of close (index points)."""
    opening_market_value: UsdMillions


class CashIndependentAmount(_Model):
    """Cash posted as independent amount for one dealer at the as-of close."""

    dealer_id: Identifier
    amount: UsdMillions


# ---------------------------------------------------------------------------
# Trades


class EquityForward(_Model):
    """Cash-settled forward on the total-return index, struck for zero value at the as-of date.

    Strike K = S0 / P_S(t0, T_F); value -N (S_t / S0 - P_S(t, T_F) / P_S(t0, T_F)) for a short.
    """

    instrument: Literal["equity_forward"] = "equity_forward"
    trade_id: Identifier
    netting_set: Identifier
    position: ForwardPosition
    notional: PositiveUsdMillions
    """Inception notional."""
    underlying: Literal["total_return_index"]
    strike_rule: Literal["zero_value_at_as_of"]
    settlement: Literal["cash"]
    settlement_date: dt.date


def _level_annuity(rate: float, tenor_years: float, periods_per_year: float) -> float:
    """Annuity in years of ``n = tenor f`` level periods at an annual par rate, ``f`` a year.

    ``(1 - (1 + r)^(-n)) / (r f)`` with ``r`` the rate per period; ``n / f`` at a zero rate.
    """
    periods = tenor_years * periods_per_year
    per_period = rate / periods_per_year
    if per_period == 0.0:
        return periods / periods_per_year
    return (1.0 - math.pow(1.0 + per_period, -periods)) / per_period / periods_per_year


def _level_coupon_duration(rate: float, tenor_years: float, periods_per_year: float) -> float:
    """Modified duration in years of ``n = tenor f`` level coupons at an annual rate.

    ``((1 + r) / r - n / ((1 + r)^n - 1)) / f`` with ``r`` the rate per period, the
    discounted mean payment time; ``(n + 1) / (2 f)`` at a zero rate.
    """
    periods = tenor_years * periods_per_year
    per_period = rate / periods_per_year
    if per_period == 0.0:
        return (periods + 1.0) / (2.0 * periods_per_year)
    growth = math.pow(1.0 + per_period, periods)
    return ((1.0 + per_period) / per_period - periods / (growth - 1.0)) / periods_per_year


def _implied_level_rate(annuity: float, tenor_years: float, periods_per_year: float) -> float:
    """Level annual rate in [0, sanity bound] whose annuity is closest to the given one.

    The annuity falls strictly as the rate rises, so bisection converges; an annuity
    outside the range of the bracket returns the nearer end.
    """
    low, high = 0.0, SWAP_PAR_RATE_SANITY_BOUND
    if annuity >= _level_annuity(low, tenor_years, periods_per_year):
        return low
    if annuity <= _level_annuity(high, tenor_years, periods_per_year):
        return high
    for _ in range(_IMPLIED_RATE_ITERATIONS):
        middle = 0.5 * (low + high)
        if _level_annuity(middle, tenor_years, periods_per_year) > annuity:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


class OvernightIndexSwap(_Model):
    """USD SOFR overnight-index swap with the fixed rate set to the as-of par rate.

    The schedule is unadjusted on the effective date's day of month; period ends are
    adjusted by period_end_convention and payments fall payment_lag_days business days
    after the adjusted period end.
    """

    instrument: Literal["overnight_index_swap"] = "overnight_index_swap"
    trade_id: Identifier
    netting_set: Identifier
    position: SwapPosition
    notional: PositiveUsdMillions
    """Inception notional."""
    effective: ScheduledDate
    maturity: dt.date
    """Unadjusted final period end."""
    period_end_convention: BusinessDayConvention
    payment_convention: BusinessDayConvention
    payment_lag_days: BusinessDays
    fixed_frequency_months: Annotated[int, Field(ge=1, le=12)]
    float_frequency_months: Annotated[int, Field(ge=1, le=12)]
    day_count: DayCount
    """Day count of both legs."""
    float_index: Literal["sofr_compounded"]
    fixed_rate_rule: Literal["as_of_par"]
    duration_bucket: DurationBucket
    """Bucket of the annuity-style fixed-leg modified duration (fixed coupons alone, without
    the notional) on the as-of curve, fixed for the horizon."""
    first_order_sensitivity_per_bp: Annotated[float, Field(gt=0.0, lt=1e-2, allow_inf_nan=False)]
    """Value change per unit notional per basis point of par rate (the annuity times 1e-4);
    a first-order figure."""

    @model_validator(mode="after")
    def _consistent_terms(self) -> Self:
        if self.maturity <= self.effective.date:
            raise ValueError("maturity must be after the effective date")
        lower, upper = self.duration_bounds_years
        if not self.duration_bucket.overlaps(lower, upper):
            raise ValueError(
                f"duration bucket {self.duration_bucket.value} is inconsistent with a tenor of "
                f"{self.tenor_years:.2f} years (fixed-leg modified duration between "
                f"{lower:.2f} and {upper:.2f} years at par rates up to "
                f"{SWAP_PAR_RATE_SANITY_BOUND:.0%})"
            )
        annuity = self.first_order_sensitivity_per_bp / BASIS_POINT
        annuity_lower, annuity_upper = self.annuity_bounds_years
        if not annuity_lower <= annuity <= annuity_upper:
            raise ValueError(
                f"sensitivity implies an annuity of {annuity:.2f} years, outside "
                f"[{annuity_lower:.2f}, {annuity_upper:.2f}] for a tenor of "
                f"{self.tenor_years:.2f} years"
            )
        implied = self.implied_duration_years
        if not self.duration_bucket.contains(implied):
            raise ValueError(
                f"sensitivity implies a fixed-leg modified duration of {implied:.2f} years, "
                f"outside the {self.duration_bucket.value} bucket"
            )
        return self

    @property
    def tenor_years(self) -> float:
        """Years from the effective date to the unadjusted maturity (ACT/365.25)."""
        return (self.maturity - self.effective.date).days / 365.25

    @property
    def fixed_periods_per_year(self) -> float:
        """Fixed-leg periods a year."""
        return 12 / self.fixed_frequency_months

    @property
    def annuity_bounds_years(self) -> tuple[float, float]:
        """Range of the annuity of a swap of this tenor on a level curve, years.

        The annuity is the par-rate sensitivity per unit notional. It is largest (the tenor)
        at a zero rate and smallest at the sanity bound on par rates.
        """
        return (
            _level_annuity(
                SWAP_PAR_RATE_SANITY_BOUND, self.tenor_years, self.fixed_periods_per_year
            ),
            self.tenor_years,
        )

    @property
    def duration_bounds_years(self) -> tuple[float, float]:
        """Range of the annuity-style fixed-leg modified duration of a swap of this tenor.

        The duration of the fixed coupons alone on a level curve: largest at a zero rate,
        where it is the mean payment time ``(n + 1) / (2 f)`` for ``n`` periods at ``f`` a
        year, and smallest at the sanity bound on par rates.
        """
        periods_per_year = self.fixed_periods_per_year
        return (
            _level_coupon_duration(SWAP_PAR_RATE_SANITY_BOUND, self.tenor_years, periods_per_year),
            _level_coupon_duration(0.0, self.tenor_years, periods_per_year),
        )

    @property
    def implied_duration_years(self) -> float:
        """Annuity-style fixed-leg modified duration implied by the stated sensitivity.

        The level par rate whose annuity equals the stated sensitivity over one basis
        point, clamped to the range from zero to the sanity bound, gives the duration of the
        fixed coupons alone on that level curve.
        """
        periods_per_year = self.fixed_periods_per_year
        rate = _implied_level_rate(
            self.first_order_sensitivity_per_bp / BASIS_POINT, self.tenor_years, periods_per_year
        )
        return _level_coupon_duration(rate, self.tenor_years, periods_per_year)

    @property
    def first_period_end(self) -> dt.date:
        """Unadjusted end of the first accrual period on either leg."""
        months = min(self.fixed_frequency_months, self.float_frequency_months)
        return _add_months(self.effective.date, months)


Trade = Annotated[EquityForward | OvernightIndexSwap, Field(discriminator="instrument")]


# ---------------------------------------------------------------------------
# Collateral rules shared by the repo pool, the standby pool and the independent amount


class CoverageDeficitRule(_Model):
    """Settlement of a called coverage deficit.

    A deficit is one obligation due by the cash deadline of the test day. At the decision
    step (election_time) the fund may elect to meet any part of it in eligible securities,
    delivered in the securities window by securities_deadline; an elected part not delivered
    in full there is a liquidity failure at that deadline. The remainder is a cash obligation
    at cash_deadline. With no election the whole deficit is due in cash.
    """

    obligation: Literal["single_obligation_due_by_cash_deadline"]
    election_time: dt.time
    securities_election: Literal["any_part_in_eligible_securities"]
    securities_deadline: dt.time
    undelivered_election: Literal["failure_at_securities_deadline"]
    remainder: Literal["cash_at_cash_deadline"]
    without_election: Literal["whole_deficit_in_cash"]
    cash_deadline: dt.time

    @model_validator(mode="after")
    def _ordered_times(self) -> Self:
        if not self.election_time < self.securities_deadline < self.cash_deadline:
            raise ValueError(
                "deficit rule times must satisfy election < securities deadline < cash deadline"
            )
        return self


class CashCollateralTerms(_Model):
    """Cash delivered to a secured party as collateral.

    Cash counts at the valuation percentage and earns overnight SOFR plus the spread, accrued
    on the interest day count and settled with the payment named by interest_paid_with under
    interest_settlement. Excess cash is released only on a request at release_request_time
    and, when release_in_full_on_full_repayment is true, in full once every obligation the
    cash secures is repaid. Released cash is paid release_payment_lag_days after the release
    at release_payment_time, the start of the securities window.
    """

    scope: CashCollateralScope
    valuation: Percentage
    interest_index: Literal["overnight_sofr"]
    interest_spread: Spread
    interest_day_count: DayCount
    interest_paid_with: InterestPaidWith
    interest_settlement: CollateralInterestSettlement
    unnetted_interest_payment_lag_days: PositiveBusinessDays | None
    """Business days after the accrual day on which interest not netted is paid to the fund;
    None when interest is paid with collateral interest."""
    unnetted_interest_payment_time: dt.time | None
    """Start of the securities window on that day; None when interest is paid with
    collateral interest."""
    release_excess_on_request: Literal[True]
    release_request_time: dt.time
    release_in_full_on_full_repayment: bool
    release_payment_lag_days: PositiveBusinessDays
    release_payment_time: dt.time

    @model_validator(mode="after")
    def _unnetted_payment_terms(self) -> Self:
        netted = (
            self.interest_settlement
            is CollateralInterestSettlement.NETTED_WHEN_COVERED_ELSE_NEXT_WINDOW
        )
        given = (self.unnetted_interest_payment_lag_days, self.unnetted_interest_payment_time)
        if netted and None in given:
            raise ValueError("netted cash-collateral interest needs its unnetted payment terms")
        if not netted and given != (None, None):
            raise ValueError(
                "cash-collateral interest paid with collateral interest has no unnetted "
                "payment terms"
            )
        if netted and self.unnetted_interest_payment_time != self.release_payment_time:
            raise ValueError(
                "unnetted cash-collateral interest is paid at the start of the securities "
                "window, with released cash"
            )
        return self


def _require_cash_collateral(
    terms: CashCollateralTerms,
    party: str,
    scope: CashCollateralScope,
    paid_with: InterestPaidWith,
    released_in_full: bool,
) -> None:
    if terms.scope is not scope:
        raise ValueError(f"{party} cash collateral must secure {scope.value}")
    if terms.interest_paid_with is not paid_with:
        raise ValueError(f"{party} cash collateral interest must be paid with {paid_with.value}")
    settlement = (
        CollateralInterestSettlement.WITH_COLLATERAL_INTEREST
        if paid_with is InterestPaidWith.COLLATERAL_INTEREST
        else CollateralInterestSettlement.NETTED_WHEN_COVERED_ELSE_NEXT_WINDOW
    )
    if terms.interest_settlement is not settlement:
        raise ValueError(f"{party} cash collateral interest settlement must be {settlement.value}")
    if terms.release_in_full_on_full_repayment is not released_in_full:
        raise ValueError(
            f"{party} cash collateral release_in_full_on_full_repayment must be "
            f"{str(released_in_full).lower()}"
        )


# ---------------------------------------------------------------------------
# Derivatives agreements


class VariationMarginTerms(_Model):
    """Daily cash variation margin, both directions.

    The required balance on the call day is V_k(t); the unrounded transfer is V_k(t) - C_k
    with C_k = R_k - Q_k. When the minimum-transfer test passes, the transfer is split into
    a return of any balance of the opposite sign, rounded by return_rounding, and a new
    delivery, rounded by delivery_rounding, so that at most one of R_k and Q_k is non-zero.
    """

    valuation_time: dt.time
    call_lag_days: PositiveBusinessDays
    call_time: dt.time
    settlement_time: dt.time
    """Cash deadline on the call day."""
    threshold: UsdMillions
    minimum_transfer_amount: UsdMillions
    minimum_transfer_basis: Literal["unrounded_total_transfer"]
    rounding: PositiveUsdMillions
    return_rounding: RoundingDirection
    delivery_rounding: RoundingDirection
    balance_rule: Literal["single_signed_balance"]
    """At most one of margin received and margin posted is non-zero after any transfer."""
    eligible_collateral: Literal["usd_cash"]
    interest_index: Literal["overnight_sofr"]
    interest_spread: Spread
    """Spread over overnight SOFR paid on cash collateral."""
    interest_day_count: DayCount
    interest_accrual_start: Literal["as_of"]
    interest_payment_month_offset: Annotated[int, Field(ge=0, le=12)]
    """Months after the accrual month in which collateral interest is paid."""
    interest_payment_business_day: Annotated[int, Field(ge=1, le=23)]
    """Business day of the payment month on which collateral interest is paid."""
    interest_payment_time: dt.time
    interest_payment: ScheduledDate
    """Interest payment date falling on the horizon, with its stated day index."""
    received_cash_use: ReceivedCashUse
    received_cash_use_sensitivity: ReceivedCashUse


class MarginSettlement(_Model):
    """Rules that apply across dealers at the cash deadline."""

    payment_order: Literal["larger_amount_first"]
    tie_break: Literal["dealer_id"]
    same_cutoff_netting: bool
    """True when cash received from one dealer at the deadline funds a payment due to
    another dealer at the same deadline."""
    same_cutoff_netting_sensitivity: bool


class SwapIndependentAmountRates(_Model):
    """Independent amount as a fraction of swap notional by duration bucket."""

    below_2y: UnitRate
    from_2y_to_5y: UnitRate
    above_5y: UnitRate

    def rate(self, bucket: DurationBucket) -> float:
        """Rate for a duration bucket."""
        match bucket:
            case DurationBucket.BELOW_2Y:
                return self.below_2y
            case DurationBucket.FROM_2Y_TO_5Y:
                return self.from_2y_to_5y
            case DurationBucket.ABOVE_5Y:
                return self.above_5y


class ValuationBucket(_Model):
    """Valuation percentage for Treasuries by residual maturity in whole years."""

    lower_years: Annotated[int, Field(ge=0, le=50)]
    """Inclusive lower bound."""
    upper_years: Annotated[int, Field(ge=1, le=50)]
    upper_inclusive: bool
    percentage: Percentage

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.upper_years <= self.lower_years:
            raise ValueError("upper_years must exceed lower_years")
        return self


class IndependentAmountTerms(_Model):
    """One-way contractual independent amount posted by the fund.

    Not regulatory initial margin. The requirement is the schedule on inception notional
    with swap duration buckets fixed at the as-of date, times the multiplier.
    """

    posted_by: Literal["fund"]
    equity_forward_rate: UnitRate
    swap_rates: SwapIndependentAmountRates
    notional_basis: Literal["inception"]
    duration_measurement: Literal["as_of_sofr_curve"]
    schedule_fixed_for_horizon: Literal[True]
    cash_collateral: CashCollateralTerms
    """Cash posted as independent amount: counted at its valuation, earning the overnight
    rate paid with collateral interest, released only as excess on request."""
    treasury_valuation: tuple[ValuationBucket, ...] = Field(min_length=1)
    """Contiguous buckets from zero; a residual maturity outside them is ineligible."""
    valuation_measurement: Literal["as_of"]
    """Residual maturity is measured at the as-of date and fixed for the horizon."""
    custody: Custody
    custody_sensitivity: Custody
    test_time: dt.time
    test_marks: Literal["prior_close"]
    call_threshold: UsdMillions
    """A deficit at or above this amount is called and due the same day."""
    deficit_rule: CoverageDeficitRule
    release_request_time: dt.time
    release_lag_days: BusinessDays
    """Released excess securities are free this many business days after the request."""
    multiplier: Multiplier
    multiplier_notice_days: BusinessDays

    @model_validator(mode="after")
    def _collateral_rules(self) -> Self:
        _require_cash_collateral(
            self.cash_collateral,
            "independent amount",
            CashCollateralScope.DEALER_REQUIREMENT,
            InterestPaidWith.COLLATERAL_INTEREST,
            released_in_full=False,
        )
        if self.cash_collateral.release_request_time != self.release_request_time:
            raise ValueError("cash and securities releases share one request time")
        if self.deficit_rule.election_time != self.release_request_time:
            raise ValueError("the deficit election is made at the decision step")
        return self

    @property
    def cash_valuation(self) -> float:
        """Valuation percentage of cash posted as independent amount."""
        return self.cash_collateral.valuation

    @field_validator("treasury_valuation")
    @classmethod
    def _contiguous_buckets(cls, value: tuple[ValuationBucket, ...]) -> tuple[ValuationBucket, ...]:
        if value[0].lower_years != 0:
            raise ValueError("treasury_valuation must start at zero years")
        for earlier, later in itertools.pairwise(value):
            if earlier.upper_years != later.lower_years or earlier.upper_inclusive:
                raise ValueError("treasury_valuation buckets must be contiguous and disjoint")
        return value


class TerminationTerms(_Model):
    """Fund failure, grace and termination events attributable to the fund."""

    grace_period_days: Annotated[int, Field(ge=0, le=5)]
    """Grace period in force; zero means a missed deadline is a liquidity failure."""
    grace_sensitivity_days: Annotated[int, Field(ge=1, le=5)]
    """Grace period of the declared sensitivity."""
    grace_obligations: tuple[GraceObligation, ...] = Field(min_length=1)
    """Obligations a grace period covers. Secured-funding obligations have no grace."""
    grace_cure_resources: Literal["settled_before_deadline"]
    grace_suspends_dealer_payments: bool
    """While overdue, the dealer suspends its own margin payments."""
    grace_blocks_standby: bool
    """While overdue, the standby facility cannot be drawn."""
    uncured_failure_date: Literal["original_deadline"]
    secured_funding_grace: Literal[False]
    """Secured-funding obligations have no grace period."""
    nav_decline_enabled: bool
    nav_decline_fraction: Annotated[float, Field(gt=0.0, lt=1.0, allow_inf_nan=False)]
    """Both dealers terminate when NAV at the prior close is at or below this fraction of
    opening NAV."""
    nav_decline_test_marks: Literal["prior_close"]
    nav_decline_termination_time: dt.time
    """Termination takes effect at the open of the day after the tested close."""
    nav_decline_margin_after_termination: Literal[False]
    """No margin moves after the termination time."""
    nav_decline_valuation_lag_days: BusinessDays
    """Close-out value is fixed at the close this many business days after termination."""
    nav_decline_settlement_amount: Literal["value_plus_unpaid_less_collateral"]
    """N_k = V_k + U_k - R_k + Q_k at the valuation close."""
    nav_decline_credit_loss: Literal[False]
    nav_decline_settlement_lag_days: BusinessDays
    """Either party pays its amount this many business days after termination."""
    nav_decline_settlement_time: dt.time
    nav_decline_fund_nonpayment: Literal["liquidity_failure_ia_applicable"]
    """Non-payment by the fund is a liquidity failure; the dealer may apply the independent
    amount."""
    nav_decline_ia_release: Literal["after_payment"]
    nav_decline_ia_free_lag_days: BusinessDays
    """The independent amount is free this many business days after termination."""

    @field_validator("grace_obligations")
    @classmethod
    def _unique_obligations(cls, value: tuple[GraceObligation, ...]) -> tuple[GraceObligation, ...]:
        if len(value) != len(set(value)):
            raise ValueError("grace_obligations must be unique")
        return value


class CloseOutTerms(_Model):
    """Dealer default and close-out.

    t_c = max(tau - last_settled_valuation_lag_days, last_settled_floor_day); no collateral
    exists before the first settlement. t_x = max(t_c + M, tau - valuation_floor_lag_days).
    Settlement amount N_k = V_k(t_x) + U_k - R_k + Q_k.
    """

    determination_time: dt.time
    margin_after_determination: Literal[False]
    """No variation margin, independent amount or collateral interest moves with the
    defaulted dealer from the determination time."""
    unsettled_calls_void: Literal[True]
    last_settled_valuation_lag_days: BusinessDays
    last_settled_floor_day: DayIndex
    collateral_before_first_settlement: Literal["zero"]
    margin_period_days: Annotated[int, Field(ge=1, le=60)]
    margin_period_sensitivity_days: tuple[Annotated[int, Field(ge=1, le=60)], ...]
    valuation_floor_lag_days: BusinessDays
    unpaid_amounts: Literal["collateral_interest_to_determination"]
    trade_cash_flow_in_window: Literal["rejected"]
    """A trade cash flow inside the horizon or close-out extension is invalid input."""
    settlement_amount: Literal["value_plus_unpaid_less_collateral"]
    """N_k = V_k(t_x) + U_k - R_k + Q_k."""
    fund_payment: Literal["cash_in_full"]
    settlement_lag_days: BusinessDays
    """An amount owed by the fund is paid in full this many business days after t_x."""
    settlement_time: dt.time
    claim_on_dealer: Literal["unsecured"]
    recovery_rate: UnitRate
    recovery_rate_sensitivities: tuple[UnitRate, ...]
    recovery_cash_in_horizon: Literal[False]
    """Recovery is held as a receivable; no recovery cash arrives inside the horizon."""
    ia_return_lag_days: BusinessDays
    """Segregated independent amount is released no earlier than tau plus this lag."""
    ia_return_after_valuation_lag_days: BusinessDays
    """... and no earlier than t_x plus this lag."""
    ia_free_lag_days: BusinessDays
    ia_retained_if_fund_unpaid: Literal[True]
    ia_offsets_estate_claim: Literal[False]
    ia_held_by_dealer_treatment: Literal["joins_unsecured_claim_at_determination"]
    """Custody sensitivity: independent amount held by the dealer is derecognised at tau."""
    ia_held_by_dealer_branch_amount: Literal["settlement_amount_plus_independent_amount"]
    """The branch is on N'_k = N_k + I_k(tau), with I_k(tau) the independent amount at tau."""
    ia_held_by_dealer_fund_owes: Literal["fund_pays_shortfall_ia_applied"]
    """When N'_k <= 0 the fund pays -N'_k and the independent amount is treated as applied."""
    ia_held_by_dealer_claim_split: tuple[ClaimPart, ...]
    """When N'_k > 0 the claim is split in this order, each part capped by what remains:
    min(I_k, N'_k), then min(Q_k, remainder), then the rest; each part carries loss
    1 - recovery_rate and a recovery claim of recovery_rate."""
    replace_terminated_hedges: Literal[False]

    @field_validator("ia_held_by_dealer_claim_split")
    @classmethod
    def _complete_claim_split(cls, value: tuple[ClaimPart, ...]) -> tuple[ClaimPart, ...]:
        if value != IA_HELD_BY_DEALER_CLAIM_SPLIT:
            raise ValueError(
                "ia_held_by_dealer_claim_split must be "
                + ", ".join(part.value for part in IA_HELD_BY_DEALER_CLAIM_SPLIT)
            )
        return value


class DerivativesAgreement(_Model):
    """Derivatives agreement and credit support terms with one dealer (one netting set)."""

    dealer_id: Identifier
    variation_margin: VariationMarginTerms
    independent_amount: IndependentAmountTerms
    termination: TerminationTerms
    close_out: CloseOutTerms


# ---------------------------------------------------------------------------
# Funding


class RepoTranche(_Model):
    """A repo tranche. Uncommitted tranches roll each business day at the lender's option."""

    tranche_id: Identifier
    principal: UsdMillions
    opening_accrued_interest: UsdMillions
    commitment: Commitment
    maturity: ScheduledDate | None
    spread: Spread
    """Spread over overnight SOFR."""

    @model_validator(mode="after")
    def _maturity_matches_commitment(self) -> Self:
        if self.commitment is Commitment.COMMITTED and self.maturity is None:
            raise ValueError("a committed tranche needs a maturity")
        if self.commitment is Commitment.UNCOMMITTED and self.maturity is not None:
            raise ValueError("an uncommitted overnight tranche has no fixed maturity")
        return self


class RepoTerms(_Model):
    """Repo with one lender against one Treasury collateral pool for all tranches."""

    lender_id: Identifier
    tranches: tuple[RepoTranche, ...] = Field(min_length=1)
    eligible_collateral: Literal["treasuries"]
    single_pool: Literal[True]
    haircut: Haircut
    """Haircut applied to every eligible line."""
    haircut_change_notice_time: dt.time
    haircut_change_lag_days: PositiveBusinessDays
    """A notified haircut applies from the coverage test this many business days later."""
    interest_index: Literal["overnight_sofr"]
    interest_day_count: DayCount
    interest_accrual_start: Literal["as_of"]
    overnight_interest_payment: InterestTiming
    term_interest_payment: InterestTiming
    rollover_decision: Literal["lender_each_morning"]
    rollover_notice_time: dt.time
    rollover_notice_days: BusinessDays
    """Advance notice of the overnight rollover fraction; zero means same-day notice."""
    term_renewal_notice_days: BusinessDays
    term_renewal_notice_sensitivity_days: tuple[BusinessDays, ...]
    term_renewal_binding: Literal[True]
    renewal_term_days: PositiveBusinessDays
    renewal_spread: Spread
    term_prepayment_allowed: Literal[False]
    coverage_test_time: dt.time
    coverage_marks: Literal["prior_close"]
    coverage_pro_forma_payments: Literal["principal_and_interest_due_in_securities_window"]
    """The test is pro forma for every principal and interest payment due to the lender in
    the securities window of the test day."""
    coverage_pro_forma_unwinds: Literal[True]
    """The test is pro forma for unwinds settling on the test day."""
    coverage_requirement: Literal["principal_plus_accrued_interest"]
    """Pool value after the haircut plus cash margin must cover principal plus accrued
    interest of every tranche and of incremental borrowing."""
    call_threshold: UsdMillions
    """A coverage deficit at or above this amount is called and due the same day."""
    deficit_rule: CoverageDeficitRule
    securities_deadline: dt.time
    cash_deadline: dt.time
    cash_margin: CashCollateralTerms
    """Cash delivered against a deficit: held as margin securing the pool as a whole, earning
    the overnight rate, released only as excess on request or in full when all repo debt is
    repaid. Its interest is netted against overnight repo interest due the same day when
    that is at least as large, and otherwise paid to the fund at the start of the next
    business day's securities window."""
    excess_request_time: dt.time
    release_on_repayment: bool
    """The fund may request release of the excess that a repayment creates."""
    release_lag_days: BusinessDays
    """Released securities are free this many business days after the request."""
    maturity_deadline: dt.time
    """Principal and interest at maturity are due in the securities window."""
    maturity_settlement: Literal["cash_against_lender_repayment_record"]
    """Maturity settles in cash against the lender's record of repayment."""
    rolled_amount_settles: Literal["interest_only"]
    dvp_unwind_allowed: bool
    unwind_settlement_lag_days: PositiveBusinessDays
    unwind_pending_location: Literal["repo_pool_flagged_sold"]
    """A pledged quantity sold stays in the pool, flagged as sold, until settlement."""
    unwind_flagged_releasable: Literal[False]
    """A quantity flagged as sold cannot be released or substituted."""
    unwind_proceeds: Literal["net_of_sale_cost"]
    unwind_application_order: tuple[UnwindApplication, ...] = Field(min_length=1)
    """Net proceeds are applied in this order at settlement, atomically with delivery."""
    unwind_lender_due_scope: tuple[LenderObligation, ...] = Field(min_length=1)
    """Obligations whose amounts due on the settlement day take the lender_due_today part."""
    unwind_lender_due_amounts: Literal["principal_and_interest_due_in_securities_window"]
    """The lender_due_today part covers only principal and interest due to the lender in the
    securities window of the settlement day."""
    unwind_deficit_cash_part: Literal["stays_due_at_cash_deadline"]
    """Proceeds are not applied to the cash part of a coverage deficit, which stays due at
    the cash deadline."""
    unwind_uncovered_due: Literal["remains_due_for_uncovered_part"]
    """An amount due not covered by the proceeds remains due for its uncovered part; this is
    the only partial settlement permitted."""
    unwind_acceptance_test: Literal["coverage_after_removal_and_net_proceeds"]
    unwind_acceptance_marks: Literal["prior_close"]
    unwind_acceptance_coupons: Literal["ex_coupon_on_or_before_settlement"]
    """Proceeds in the acceptance test exclude a coupon paid on or before the settlement
    date."""
    unwind_acceptance_haircut: Literal["settlement_day_haircut"]
    """A sale is accepted at the decision step only if pool coverage holds after removing the
    security and applying its net proceeds, on these marks at the settlement day's haircut."""
    unwind_term_maturity_lead_days: PositiveBusinessDays
    """An unwind against a maturing term tranche is decided this many business days before
    the maturity, so that it settles on the maturity day."""
    unwind_later_shortfall: Literal["next_coverage_test"]
    unwind_settlement_atomic: Literal[True]
    unwind_buyer_settlement_fails: Literal[False]
    substitution_allowed: bool
    substitution_request_time: dt.time
    substitution_release_lag_days: BusinessDays
    coupon_pass_through: bool
    lender_default: Literal[False]

    @field_validator("tranches")
    @classmethod
    def _unique_tranches(cls, value: tuple[RepoTranche, ...]) -> tuple[RepoTranche, ...]:
        ids = [tranche.tranche_id for tranche in value]
        if len(ids) != len(set(ids)):
            raise ValueError("tranche identifiers must be unique")
        return value

    @field_validator("unwind_application_order")
    @classmethod
    def _order_ends_in_free_cash(
        cls, value: tuple[UnwindApplication, ...]
    ) -> tuple[UnwindApplication, ...]:
        if len(value) != len(set(value)) or value[-1] is not UnwindApplication.FREE_CASH:
            raise ValueError("unwind_application_order must be unique and end in free_cash")
        return value

    @field_validator("unwind_lender_due_scope")
    @classmethod
    def _unique_scope(cls, value: tuple[LenderObligation, ...]) -> tuple[LenderObligation, ...]:
        if len(value) != len(set(value)):
            raise ValueError("unwind_lender_due_scope must be unique")
        return value

    @model_validator(mode="after")
    def _collateral_rules(self) -> Self:
        _require_cash_collateral(
            self.cash_margin,
            "repo",
            CashCollateralScope.POOL_AS_A_WHOLE,
            InterestPaidWith.OVERNIGHT_REPO_INTEREST,
            released_in_full=True,
        )
        rule = self.deficit_rule
        if (rule.securities_deadline, rule.cash_deadline) != (
            self.securities_deadline,
            self.cash_deadline,
        ):
            raise ValueError("the repo deficit rule must use the repo deadlines")
        if rule.election_time != self.excess_request_time:
            raise ValueError("the deficit election is made at the decision step")
        if self.cash_margin.release_request_time != self.excess_request_time:
            raise ValueError("cash margin release is requested at the decision step")
        if self.maturity_deadline != self.securities_deadline:
            raise ValueError("principal and interest at maturity are due in the securities window")
        if self.unwind_term_maturity_lead_days != self.unwind_settlement_lag_days:
            raise ValueError(
                "an unwind against a maturing term tranche must be decided so that it settles "
                "on the maturity day"
            )
        return self

    @property
    def principal(self) -> float:
        """Total repo principal outstanding."""
        return sum(tranche.principal for tranche in self.tranches)


class UncommittedBorrowing(_Model):
    """Incremental overnight borrowing from the repo lender into the repo pool.

    New borrowing on a day is at most the availability fraction times (cap - repo principal
    outstanding, all tranches and incremental). The cap is the opening repo principal plus
    cap_headroom; the standby facility is outside it.
    """

    cap_headroom: UsdMillions
    opening_drawn: UsdMillions
    spread: Spread
    """Spread over overnight SOFR."""
    tenor_days: Literal[1]
    roll: Literal["availability_fraction"]
    """Each borrowing matures the next business day and is rolled at that day's fraction."""
    collateral: Literal["repo_pool_at_repo_haircut"]
    availability_notice_time: dt.time
    request_time: dt.time
    settlement_time: dt.time


class StandbyFacility(_Model):
    """Committed secured standby facility from the repo lender. Bounded, priced, conditional."""

    commitment_end: dt.date
    extension_allowed: Literal[False]
    cancellable: Literal["on_failed_condition_only"]
    limit: UsdMillions
    limit_sensitivities: tuple[UsdMillions, ...]
    outside_uncommitted_cap: Literal[True]
    opening_drawn: UsdMillions
    separate_pool: Literal[True]
    treasury_haircut: Haircut
    equity_haircut: Haircut
    haircuts_fixed: Literal[True]
    """Haircuts are contractual for the commitment period; funding regimes do not change them."""
    equity_max_share_of_drawn: UnitRate
    """Equity collateral after haircut counts up to this fraction of the drawn amount."""
    conditions: tuple[StandbyCondition, ...] = Field(min_length=1)
    commitment_conditions: tuple[StandbyCondition, ...] = Field(min_length=1)
    """Conditions tested at test_time each business day and at each draw request; a failure
    ends the commitment permanently."""
    draw_conditions: tuple[StandbyCondition, ...] = Field(min_length=1)
    """Conditions applied to each new draw only; a request that fails one is rejected and
    the commitment continues."""
    min_nav_fraction: UnitRate
    """NAV floor of the nav_floor condition, as a fraction of opening NAV."""
    test_time: dt.time
    test_marks: Literal["prior_close"]
    test_at_draw_request: Literal[True]
    failed_condition_effect: Literal["commitment_ends_permanently"]
    """No draw is made from the day a commitment condition fails."""
    failed_condition_outstanding_draw: Literal["extended_once_at_same_rate"]
    failed_condition_repayment_lag_days: BusinessDays
    """The extended draw is due this many business days after the failure day."""
    failed_condition_fee: Literal["stops_accruing"]
    failed_draw_condition_effect: Literal["request_rejected_commitment_continues"]
    repayment_time: dt.time
    request_time: dt.time
    request_points_per_day: Literal[1]
    late_obligations_fundable_same_day: Literal[False]
    """An obligation that becomes known after the request time cannot be funded from the
    facility that day."""
    settlement_time: dt.time
    tenor_days: Literal[1]
    roll_time: dt.time
    interest_payment: InterestTiming
    permitted_use: Literal["any_obligation"]
    commitment_fee_rate: UnitRate
    """Annual fee on the undrawn limit."""
    fee_day_count: DayCount
    fee_accrual_start: Literal["as_of"]
    fee_period: Literal["to_prior_month_end"]
    fee_payment_business_day: Annotated[int, Field(ge=1, le=23)]
    """Business day of each month on which the fee for the prior month is paid."""
    fee_payment_time: dt.time
    fee_payment: ScheduledDate
    """First fee payment date on the horizon, with its stated day index."""
    drawn_spread: Spread
    """Spread over overnight SOFR on drawn amounts."""
    drawn_day_count: DayCount
    coverage_test_time: dt.time
    coverage_marks: Literal["prior_close"]
    coverage_pro_forma_payments: Literal["principal_and_interest_due_in_securities_window"]
    """As for repo, the test is pro forma for standby principal and interest due in the
    securities window of the test day."""
    coverage_requirement: Literal["drawn_plus_accrued_interest"]
    """Standby pool value after the facility haircuts must cover the drawn amount plus
    accrued interest."""
    call_threshold: UsdMillions
    """A standby pool coverage deficit at or above this amount is called and due the same
    day."""
    deficit_rule: CoverageDeficitRule
    cash_margin: CashCollateralTerms
    """Cash delivered against a standby pool deficit: held as margin securing the standby
    pool as a whole, earning the overnight rate, released only as excess on request or in
    full when all standby debt is repaid. Its interest is netted against standby interest due
    the same day when that is at least as large, and otherwise paid to the fund at the start
    of the next business day's securities window."""
    excess_request_time: dt.time
    release_lag_days: BusinessDays
    """Released standby securities are free this many business days after the request."""

    @field_validator("conditions", "commitment_conditions", "draw_conditions")
    @classmethod
    def _unique_conditions(
        cls, value: tuple[StandbyCondition, ...]
    ) -> tuple[StandbyCondition, ...]:
        if len(value) != len(set(value)):
            raise ValueError("standby conditions must be unique")
        return value

    @model_validator(mode="after")
    def _condition_partition(self) -> Self:
        commitment, draw = set(self.commitment_conditions), set(self.draw_conditions)
        if commitment & draw or commitment | draw != set(self.conditions):
            raise ValueError(
                "commitment_conditions and draw_conditions must partition the conditions"
            )
        if StandbyCondition.ELIGIBLE_COLLATERAL_DELIVERED not in draw:
            raise ValueError("the collateral condition applies to each draw")
        return self

    @model_validator(mode="after")
    def _collateral_rules(self) -> Self:
        _require_cash_collateral(
            self.cash_margin,
            "standby",
            CashCollateralScope.POOL_AS_A_WHOLE,
            InterestPaidWith.STANDBY_INTEREST,
            released_in_full=True,
        )
        if self.deficit_rule.election_time != self.request_time:
            raise ValueError("the deficit election is made at the decision step")
        if self.deficit_rule.securities_deadline != self.repayment_time:
            raise ValueError("standby deficit securities are delivered in the securities window")
        if self.cash_margin.release_request_time != self.excess_request_time:
            raise ValueError("cash margin release is requested at the decision step")
        return self


class SaleCost(_Model):
    """Transaction cost as a fraction of value sold, and the equity daily sale limit."""

    treasury_rate: UnitRate
    equity_rate: UnitRate
    equity_daily_limit_fraction: UnitRate | None
    """Maximum fraction of the opening equity position sold per day; None means no limit."""


class SaleCostSchedule(_Model):
    """Sale costs by liquidation-cost level."""

    normal: SaleCost
    stressed: SaleCost
    severe: SaleCost

    def level(self, level: CostLevel) -> SaleCost:
        """Costs for a liquidation-cost level."""
        match level:
            case CostLevel.NORMAL:
                return self.normal
            case CostLevel.STRESSED:
                return self.stressed
            case CostLevel.SEVERE:
                return self.severe


class SaleTerms(_Model):
    """Sale decision, reservation, execution, settlement and booking."""

    decision_time: dt.time
    reservation: Literal["pending_sale_on_acceptance"]
    """Accepted quantity cannot be pledged, delivered or released."""
    joint_validation: Literal[True]
    execution_time: dt.time
    execution_mark: Literal["closing_mark"]
    settlement_lag_days: PositiveBusinessDays
    cash_arrival_time: dt.time
    costs: SaleCostSchedule
    cost_and_limit_day: Literal["execution_day"]
    """A sale executed at the close of day t uses the cost level and equity daily sale limit
    in force on day t: normal before the regime onset, the regime's from the onset day."""
    coupon_treatment: Literal["proceeds_exclude_coupons_paid_on_or_before_settlement"]
    """Sale proceeds exclude every coupon with a payment date on or before the settlement
    date; that coupon is paid to the fund on its payment date."""
    excluded_coupon_booking: Literal["coupon_receivable_from_execution_to_payment"]
    """A coupon excluded from proceeds is carried as a coupon receivable from execution until
    its payment date."""
    derecognition: Literal["at_execution"]
    """The quantity sold is derecognised at execution."""
    undelivered_quantity: Literal["zero_value_unavailable_until_delivery"]
    """Until delivery the quantity sold stays in inventory at zero value and unavailable."""
    booking: Literal["gross_receivable_and_cost_payable"]
    """A receivable at gross proceeds and a cost payable, settling together."""
    receivable_is_free_cash: Literal[False]


class FailureTerms(_Model):
    """Liquidity failure, post-failure treatment and insolvency."""

    partial_payment: Literal[False]
    """An obligation is paid in full or is the liquidity failure."""
    partial_settlement_exception: Literal["unwind_proceeds_applied_to_lender_due"]
    """The one permitted partial settlement: unwind proceeds applied to an amount due to the
    lender, which remains due for its uncovered part."""
    failure_priority: Literal["settlement_order"]
    """Obligations at a deadline are judged in settlement order; the first unpaid is the
    failure and later ones are recorded as unpaid."""
    stop_on_liquidity_failure: Literal[True]
    post_failure_marking: Literal["mark_to_horizon_without_cash"]
    pool_post_failure_with_surviving: Literal[False]
    post_failure_close_out: Literal["marked_not_settled"]
    horizon_end_balances: Literal["carried_at_value"]
    """Outstanding repo, receivables, close-out claims and unreturned independent amounts
    are carried at their values at the horizon end; none is assumed settled."""
    survival_censoring: Literal["horizon_end"]
    insolvency_nav_threshold: Annotated[float, Field(allow_inf_nan=False)]
    """Insolvency when NAV at a close is at or below this amount."""
    insolvency_stops_path: Literal[False]


class DeficitCashPayment(_Model):
    """Cash part of one coverage deficit at the cash deadline."""

    source: CoverageDeficitSource
    dealer_id: Identifier | None
    """Dealer of an independent-amount deficit; None for the repo and standby pools."""

    @model_validator(mode="after")
    def _dealer_for_independent_amount(self) -> Self:
        needs_dealer = self.source is CoverageDeficitSource.INDEPENDENT_AMOUNT
        if needs_dealer != (self.dealer_id is not None):
            raise ValueError("only an independent-amount deficit names a dealer")
        return self

    @property
    def key(self) -> tuple[CoverageDeficitSource, str | None]:
        """Identity of the deficit."""
        return (self.source, self.dealer_id)


class CashDeadlineTerms(_Model):
    """Payments and receipts of the fund at the cash deadline.

    Payments are made in full in payment_order until the first that cannot be paid in full
    from free cash, which is the liquidity failure; later payments are recorded as unpaid.
    The cash parts of coverage deficits are paid in coverage_deficit_order: the repo pool,
    the standby pool, then the independent amount of each dealer in dealer-identifier order.
    Variation margin follows the margin-settlement order across dealers. Cash owed to the
    fund arrives after every payment, in receipt_order.
    """

    time: dt.time
    payment_order: tuple[CashDeadlinePayment, ...]
    coverage_deficit_order: tuple[DeficitCashPayment, ...] = Field(min_length=1)
    receipts_after_payments: Literal[True]
    receipt_order: tuple[CashDeadlineReceipt, ...]

    @field_validator("payment_order")
    @classmethod
    def _fixed_payment_order(
        cls, value: tuple[CashDeadlinePayment, ...]
    ) -> tuple[CashDeadlinePayment, ...]:
        if value != CASH_DEADLINE_PAYMENT_ORDER:
            raise ValueError(
                "payment_order must be "
                + ", ".join(payment.value for payment in CASH_DEADLINE_PAYMENT_ORDER)
            )
        return value

    @field_validator("receipt_order")
    @classmethod
    def _fixed_receipt_order(
        cls, value: tuple[CashDeadlineReceipt, ...]
    ) -> tuple[CashDeadlineReceipt, ...]:
        if value != CASH_DEADLINE_RECEIPT_ORDER:
            raise ValueError(
                "receipt_order must be "
                + ", ".join(receipt.value for receipt in CASH_DEADLINE_RECEIPT_ORDER)
            )
        return value

    @field_validator("coverage_deficit_order")
    @classmethod
    def _unique_deficits(
        cls, value: tuple[DeficitCashPayment, ...]
    ) -> tuple[DeficitCashPayment, ...]:
        keys = [payment.key for payment in value]
        if len(keys) != len(set(keys)):
            raise ValueError("coverage_deficit_order entries must be unique")
        return value


def coverage_deficit_order(dealer_ids: Sequence[str]) -> tuple[DeficitCashPayment, ...]:
    """Cash-deadline order of coverage-deficit cash parts for the given dealers.

    Repo pool, standby pool, then the independent amount of each dealer in
    dealer-identifier order.
    """
    return (
        DeficitCashPayment(source=CoverageDeficitSource.REPO_POOL, dealer_id=None),
        DeficitCashPayment(source=CoverageDeficitSource.STANDBY_POOL, dealer_id=None),
        *(
            DeficitCashPayment(source=CoverageDeficitSource.INDEPENDENT_AMOUNT, dealer_id=dealer)
            for dealer in sorted(dealer_ids)
        ),
    )


class InventoryEntry(_Model):
    """Opening market value of one line held at one location."""

    line_id: Identifier
    location: Location
    dealer_id: Identifier | None = None
    market_value: UsdMillions

    @model_validator(mode="after")
    def _dealer_for_custodian(self) -> Self:
        if self.location is Location.CUSTODIAN and self.dealer_id is None:
            raise ValueError("a custodian entry needs a dealer_id")
        if self.location is not Location.CUSTODIAN and self.dealer_id is not None:
            raise ValueError("only custodian entries carry a dealer_id")
        return self

    @property
    def key(self) -> tuple[str, Location, str | None]:
        """Identity of the holding position."""
        return (self.line_id, self.location, self.dealer_id)


# ---------------------------------------------------------------------------
# Fund configuration


class FundConfig(_Model):
    """Complete opening state and contract terms of the fund."""

    schema_version: Literal[2]
    name: Identifier
    time: TimeSettings
    opening_cash: UsdMillions
    """Free cash at the as-of close."""
    cash_independent_amounts: tuple[CashIndependentAmount, ...]
    treasuries: tuple[TreasuryLine, ...] = Field(min_length=1)
    equity: EquityHolding
    trades: tuple[Trade, ...]
    agreements: tuple[DerivativesAgreement, ...] = Field(min_length=1)
    margin_settlement: MarginSettlement
    repo: RepoTerms
    uncommitted: UncommittedBorrowing
    standby: StandbyFacility
    sales: SaleTerms
    cash_deadline: CashDeadlineTerms
    failure: FailureTerms
    inventory: tuple[InventoryEntry, ...]

    @model_validator(mode="after")
    def _cash_deadline_terms(self) -> Self:
        deadline = self.cash_deadline
        expected = coverage_deficit_order([agreement.dealer_id for agreement in self.agreements])
        if deadline.coverage_deficit_order != expected:
            raise ValueError(
                "coverage_deficit_order must be "
                + ", ".join(
                    payment.source.value
                    + ("" if payment.dealer_id is None else f" {payment.dealer_id}")
                    for payment in expected
                )
            )
        times: list[tuple[str, dt.time]] = [
            ("repo cash deadline", self.repo.cash_deadline),
            ("standby deficit cash deadline", self.standby.deficit_rule.cash_deadline),
            ("standby fee payment", self.standby.fee_payment_time),
        ]
        for agreement in self.agreements:
            dealer = agreement.dealer_id
            times += [
                (
                    f"{dealer} variation margin settlement",
                    agreement.variation_margin.settlement_time,
                ),
                (
                    f"{dealer} collateral interest payment",
                    agreement.variation_margin.interest_payment_time,
                ),
                (
                    f"{dealer} independent-amount deficit cash deadline",
                    agreement.independent_amount.deficit_rule.cash_deadline,
                ),
                (f"{dealer} close-out settlement", agreement.close_out.settlement_time),
                (
                    f"{dealer} NAV-decline settlement",
                    agreement.termination.nav_decline_settlement_time,
                ),
            ]
        for label, time in times:
            if time != deadline.time:
                raise ValueError(
                    f"{label} at {time.isoformat()} differs from the cash deadline "
                    f"{deadline.time.isoformat()}"
                )
        return self

    @model_validator(mode="after")
    def _references_resolve(self) -> Self:
        line_ids = [line.line_id for line in self.treasuries] + [self.equity.line_id]
        if len(line_ids) != len(set(line_ids)):
            raise ValueError("line identifiers must be unique")
        dealer_ids = [agreement.dealer_id for agreement in self.agreements]
        if len(dealer_ids) != len(set(dealer_ids)):
            raise ValueError("dealer identifiers must be unique")
        trade_ids = [trade.trade_id for trade in self.trades]
        if len(trade_ids) != len(set(trade_ids)):
            raise ValueError("trade identifiers must be unique")
        for trade in self.trades:
            if trade.netting_set not in dealer_ids:
                raise ValueError(f"trade {trade.trade_id} references unknown dealer")
        for line in self.treasuries:
            if line.maturity <= self.time.as_of:
                raise ValueError(f"line {line.line_id} matures on or before as_of")
        for tranche in self.repo.tranches:
            if tranche.maturity is not None and (
                tranche.maturity.date <= self.time.as_of or tranche.maturity.day < 1
            ):
                raise ValueError(f"repo tranche {tranche.tranche_id} matures on or before as_of")
        cash_dealers = [posting.dealer_id for posting in self.cash_independent_amounts]
        if len(cash_dealers) != len(set(cash_dealers)):
            raise ValueError("at most one cash independent amount per dealer")
        if any(dealer not in dealer_ids for dealer in cash_dealers):
            raise ValueError("cash independent amount references unknown dealer")
        seen: set[tuple[str, Location, str | None]] = set()
        for entry in self.inventory:
            if entry.line_id not in line_ids:
                raise ValueError(f"inventory references unknown line {entry.line_id}")
            if entry.dealer_id is not None and entry.dealer_id not in dealer_ids:
                raise ValueError(f"inventory references unknown dealer {entry.dealer_id}")
            if entry.key in seen:
                raise ValueError(
                    f"duplicate inventory entry for {entry.line_id} at {entry.location.value}"
                )
            seen.add(entry.key)
        if self.standby.commitment_end <= self.time.as_of:
            raise ValueError("the standby commitment must end after as_of")
        fee = self.standby.fee_payment
        if fee.date <= self.time.as_of or fee.day < 1:
            raise ValueError("the first standby fee payment must fall after as_of")
        return self

    @model_validator(mode="after")
    def _trade_dates(self) -> Self:
        from marginbound.config.timegrid import add_business_days, adjust

        holidays = frozenset(self.time.holidays)
        last = self.time.last_grid_date
        for trade in self.trades:
            match trade:
                case EquityForward():
                    if trade.settlement_date <= self.time.as_of:
                        raise ValueError(f"trade {trade.trade_id} settles on or before as_of")
                    first_flow = trade.settlement_date
                case OvernightIndexSwap():
                    if trade.effective.date <= self.time.as_of:
                        raise ValueError(f"trade {trade.trade_id} is effective on or before as_of")
                    end = adjust(trade.first_period_end, trade.period_end_convention, holidays)
                    payment = adjust(end, trade.payment_convention, holidays)
                    first_flow = add_business_days(payment, trade.payment_lag_days, holidays)
            if first_flow <= last:
                raise ValueError(
                    f"trade {trade.trade_id} has a cash flow on {first_flow.isoformat()}, inside "
                    f"the horizon and close-out extension ending {last.isoformat()}"
                )
        return self

    @property
    def uncommitted_cap(self) -> float:
        """Lender cap on repo principal plus incremental borrowing (USD millions).

        The opening repo principal plus the headroom; the standby facility is outside it.
        """
        return self.repo.principal + self.uncommitted.cap_headroom

    @property
    def repo_secured_amount(self) -> float:
        """Principal and accrued interest secured by the repo pool at the as-of close.

        All repo tranches and incremental borrowing (USD millions).
        """
        accrued = sum(tranche.opening_accrued_interest for tranche in self.repo.tranches)
        return self.repo.principal + accrued + self.uncommitted.opening_drawn

    def agreement(self, dealer_id: str) -> DerivativesAgreement:
        """Agreement with a dealer."""
        for agreement in self.agreements:
            if agreement.dealer_id == dealer_id:
                return agreement
        raise KeyError(dealer_id)

    def cash_independent_amount(self, dealer_id: str) -> float:
        """Cash posted as independent amount for a dealer (USD millions)."""
        return sum(
            posting.amount
            for posting in self.cash_independent_amounts
            if posting.dealer_id == dealer_id
        )


# ---------------------------------------------------------------------------
# Funding regimes


class FundingRegime(_Model):
    """Lender and market behaviour from the regime onset day.

    Before the onset day every regime behaves as normal. The overnight rollover fraction is
    overnight_rollover_onset on the onset day and overnight_rollover_after on later days.
    Uncommitted availability applies from the onset day. Term renewal governs the term
    tranches whose renewal notice falls on or after the onset day; a tranche noticed earlier
    is renewed as in the normal regime. The repo haircut applies from
    haircut_effective_lag_days after the onset day. The liquidation cost and the equity
    daily sale limit apply from liquidation_lag_days after the onset day, that is on the
    onset day itself: a sale executed at the close of day t uses the level in force on day t.
    The independent-amount multiplier is notified ia_multiplier_notice_offset_days after the
    onset day and takes effect under the agreement's notice period.
    """

    name: Identifier
    overnight_rollover_onset: UnitRate
    overnight_rollover_after: UnitRate
    term_renewal: bool
    term_renewal_scope: Literal["renewal_notice_on_or_after_onset"]
    uncommitted_availability: UnitRate
    repo_haircut: Haircut
    haircut_effective_lag_days: BusinessDays
    liquidation_cost: CostLevel
    liquidation_lag_days: Literal[0]
    """Business days from onset to the change in liquidation cost and sale limit."""
    liquidation_level_day: Literal["execution_day"]
    """A sale uses the cost level and sale limit in force on its execution day."""
    ia_multiplier: Multiplier
    ia_multiplier_notice_offset_days: BusinessDays


class RegimeSet(_Model):
    """Named funding regimes sharing one onset day."""

    schema_version: Literal[2]
    onset_day: Annotated[int, Field(ge=1)]
    regimes: tuple[FundingRegime, ...] = Field(min_length=1)

    @field_validator("regimes")
    @classmethod
    def _unique_names(cls, value: tuple[FundingRegime, ...]) -> tuple[FundingRegime, ...]:
        names = [regime.name for regime in value]
        if len(names) != len(set(names)):
            raise ValueError("regime names must be unique")
        return value

    def regime(self, name: str) -> FundingRegime:
        """Regime by name."""
        for regime in self.regimes:
            if regime.name == name:
                return regime
        raise KeyError(name)


# ---------------------------------------------------------------------------
# Loading


def read_json_file(path: Path) -> object:
    """Parse a UTF-8 JSON file.

    Raises:
        ConfigError: If the file cannot be read or is not valid JSON.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc


def fund_config_json(config: FundConfig) -> str:
    """Canonical JSON text of a fund configuration, as written to preset files."""
    return json.dumps(config.model_dump(mode="json"), indent=2) + "\n"


def regime_set_json(regimes: RegimeSet) -> str:
    """Canonical JSON text of a funding-regime set, as written to preset files."""
    return json.dumps(regimes.model_dump(mode="json"), indent=2) + "\n"


def load_fund_config(path: Path) -> FundConfig:
    """Read and validate a fund configuration file."""
    data = read_json_file(path)
    try:
        return FundConfig.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"{path} does not satisfy the fund schema:\n{exc}") from exc


def load_regime_set(path: Path) -> RegimeSet:
    """Read and validate a funding-regime file."""
    data = read_json_file(path)
    try:
        return RegimeSet.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"{path} does not satisfy the regime schema:\n{exc}") from exc
