"""Configuration schema for the fund, its contracts and the funding regimes.

All monetary amounts are USD millions. Rates, spreads, haircuts and percentages are
decimals (0.05 means 5%). Clock times are New York local times. Day indices count
business days on the simulation grid: day 0 is the as-of date and day 1 is the first
simulated business day.
"""

from __future__ import annotations

import datetime as dt
import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION: Literal[1] = 1

UsdMillions = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
PositiveUsdMillions = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
UnitRate = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
Haircut = Annotated[float, Field(ge=0.0, lt=1.0, allow_inf_nan=False)]
Spread = Annotated[float, Field(ge=-0.05, le=0.20, allow_inf_nan=False)]
Identifier = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")]
BusinessDays = Annotated[int, Field(ge=0, le=260)]
DayIndex = Annotated[int, Field(ge=0)]


class ConfigError(ValueError):
    """Raised when a configuration file cannot be read or does not satisfy the schema."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class ForwardPosition(StrEnum):
    """Direction of the fund in an equity forward."""

    LONG = "long"
    SHORT = "short"


class SwapPosition(StrEnum):
    """Direction of the fund in an overnight-index swap."""

    PAY_FIXED = "pay_fixed"
    RECEIVE_FIXED = "receive_fixed"


class DurationBucket(StrEnum):
    """Swap duration bucket fixed at the as-of date for the independent-amount schedule."""

    BELOW_2Y = "below_2y"
    FROM_2Y_TO_5Y = "from_2y_to_5y"
    ABOVE_5Y = "above_5y"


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


class ScheduledDate(_Model):
    """A contractual date together with its stated business-day index on the grid."""

    date: dt.date
    day: DayIndex


# ---------------------------------------------------------------------------
# Time


class TimeSettings(_Model):
    """Simulation calendar.

    The holiday list is authoritative for the dates it covers; outside that range only
    weekends are treated as non-business days.
    """

    as_of: dt.date
    start: dt.date
    horizon_days: Annotated[int, Field(ge=1, le=260)]
    closeout_extension_days: BusinessDays
    holidays: tuple[dt.date, ...]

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
        holidays = set(self.holidays)

        def is_business_day(day: dt.date) -> bool:
            return day.weekday() < 5 and day not in holidays

        if not is_business_day(self.as_of):
            raise ValueError("as_of must be a business day")
        if self.start <= self.as_of or not is_business_day(self.start):
            raise ValueError("start must be a business day after as_of")
        probe = self.as_of + dt.timedelta(days=1)
        while probe < self.start:
            if is_business_day(probe):
                raise ValueError("start must be the first business day after as_of")
            probe += dt.timedelta(days=1)
        return self

    @property
    def grid_days(self) -> int:
        """Number of business days on the grid, including the close-out extension."""
        return self.horizon_days + self.closeout_extension_days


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
    opening_market_value: UsdMillions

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


# ---------------------------------------------------------------------------
# Trades


class EquityForward(_Model):
    """Cash-settled equity index forward struck at the as-of forward level."""

    instrument: Literal["equity_forward"] = "equity_forward"
    trade_id: Identifier
    netting_set: Identifier
    position: ForwardPosition
    notional: PositiveUsdMillions
    settlement_date: dt.date


class OvernightIndexSwap(_Model):
    """USD SOFR overnight-index swap struck at the as-of par rate."""

    instrument: Literal["overnight_index_swap"] = "overnight_index_swap"
    trade_id: Identifier
    netting_set: Identifier
    position: SwapPosition
    notional: PositiveUsdMillions
    effective: ScheduledDate
    maturity: dt.date
    """Unadjusted maturity; the payment date follows the roll convention and lag."""
    roll_convention: BusinessDayConvention
    payment_lag_days: BusinessDays
    fixed_frequency_months: Annotated[int, Field(ge=1, le=12)]
    float_frequency_months: Annotated[int, Field(ge=1, le=12)]
    day_count: DayCount
    duration_bucket: DurationBucket

    @model_validator(mode="after")
    def _maturity_after_effective(self) -> Self:
        if self.maturity <= self.effective.date:
            raise ValueError("maturity must be after the effective date")
        return self


Trade = Annotated[EquityForward | OvernightIndexSwap, Field(discriminator="instrument")]


# ---------------------------------------------------------------------------
# Derivatives agreements


class VariationMarginTerms(_Model):
    """Daily cash variation margin, both directions."""

    valuation_time: dt.time
    call_time: dt.time
    settlement_time: dt.time
    threshold: UsdMillions
    minimum_transfer_amount: UsdMillions
    rounding: PositiveUsdMillions
    eligible_collateral: Literal["usd_cash"]
    interest_spread: Spread
    """Spread over overnight SOFR paid on cash collateral."""
    interest_day_count: DayCount
    interest_payment_business_day: Annotated[int, Field(ge=1, le=23)]
    """Business day of the following month on which collateral interest is paid."""
    interest_payment: ScheduledDate
    """Interest payment date falling on the horizon, with its stated day index."""
    received_usable: bool
    same_cutoff_netting: bool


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
    """Valuation percentage for Treasuries with residual maturity below a bound."""

    max_residual_years: Annotated[int, Field(ge=1, le=50)]
    """Exclusive upper bound on residual maturity, in whole years from the test date."""
    percentage: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)]


class IndependentAmountTerms(_Model):
    """One-way contractual independent amount posted by the fund."""

    equity_forward_rate: UnitRate
    swap_rates: SwapIndependentAmountRates
    cash_valuation: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)]
    treasury_valuation: tuple[ValuationBucket, ...] = Field(min_length=1)
    """Buckets by increasing bound; a residual maturity at or beyond the last is ineligible."""
    segregated: bool
    """True when held by a third-party custodian and not reusable by the dealer."""
    test_time: dt.time
    call_threshold: UsdMillions
    delivery_deadline: dt.time
    release_lag_days: BusinessDays
    multiplier: Annotated[float, Field(ge=1.0, le=10.0, allow_inf_nan=False)]
    multiplier_notice_days: BusinessDays

    @field_validator("treasury_valuation")
    @classmethod
    def _increasing_buckets(cls, value: tuple[ValuationBucket, ...]) -> tuple[ValuationBucket, ...]:
        bounds = [bucket.max_residual_years for bucket in value]
        if bounds != sorted(set(bounds)):
            raise ValueError("treasury_valuation bounds must be strictly increasing")
        return value


class TerminationTerms(_Model):
    """Termination events attributable to the fund."""

    grace_period_days: BusinessDays
    nav_decline_enabled: bool
    nav_decline_fraction: Annotated[float, Field(gt=0.0, lt=1.0, allow_inf_nan=False)]
    """Termination when NAV at a close is at or below this fraction of opening NAV."""
    nav_decline_settlement_lag_days: BusinessDays


class CloseOutTerms(_Model):
    """Dealer default and close-out."""

    last_settled_valuation_lag_days: BusinessDays
    """Business days between the valuation reflected in the last settled margin and default."""
    margin_period_days: Annotated[int, Field(ge=1, le=60)]
    settlement_lag_days: BusinessDays
    settlement_time: dt.time
    recovery_rate: UnitRate
    ia_return_lag_days: BusinessDays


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
    """Repo with one lender against one Treasury collateral pool."""

    lender_id: Identifier
    tranches: tuple[RepoTranche, ...] = Field(min_length=1)
    haircut: Haircut
    """Haircut applied to every eligible line."""
    interest_day_count: DayCount
    rollover_notice_time: dt.time
    term_renewal_notice_days: BusinessDays
    renewal_term_days: Annotated[int, Field(ge=1, le=260)]
    coverage_test_time: dt.time
    call_threshold: UsdMillions
    securities_deadline: dt.time
    cash_deadline: dt.time
    excess_request_time: dt.time
    release_lag_days: BusinessDays
    maturity_deadline: dt.time
    dvp_unwind_allowed: bool
    coupon_pass_through: bool

    @field_validator("tranches")
    @classmethod
    def _unique_tranches(cls, value: tuple[RepoTranche, ...]) -> tuple[RepoTranche, ...]:
        ids = [tranche.tranche_id for tranche in value]
        if len(ids) != len(set(ids)):
            raise ValueError("tranche identifiers must be unique")
        return value

    @property
    def principal(self) -> float:
        """Total repo principal outstanding."""
        return sum(tranche.principal for tranche in self.tranches)


class UncommittedBorrowing(_Model):
    """Incremental overnight borrowing from the repo lender at the repo haircut."""

    lender_exposure_limit: UsdMillions
    """Cap on total lender exposure: repo principal plus incremental borrowing."""
    opening_drawn: UsdMillions
    request_time: dt.time
    settlement_time: dt.time


class StandbyFacility(_Model):
    """Committed secured standby facility. Bounded, priced and conditional."""

    limit: UsdMillions
    opening_drawn: UsdMillions
    treasury_haircut: Haircut
    equity_haircut: Haircut
    equity_max_share: UnitRate
    """Maximum share of the haircut-adjusted collateral value contributed by equities."""
    min_nav_fraction: UnitRate
    """Availability requires NAV at the latest close of at least this fraction of opening NAV."""
    request_time: dt.time
    settlement_time: dt.time
    repayment_lag_days: BusinessDays
    """Business days to repay in full after an availability condition fails."""
    repayment_time: dt.time
    commitment_fee_rate: UnitRate
    """Annual fee on the undrawn limit."""
    drawn_spread: Spread
    """Spread over overnight SOFR on drawn amounts."""
    day_count: DayCount
    fee_payment_business_day: Annotated[int, Field(ge=1, le=23)]
    """Business day of the month on which the commitment fee is paid."""
    fee_payment: ScheduledDate
    """Fee payment date falling on the horizon, with its stated day index."""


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
    """Sale decision, execution and settlement."""

    decision_time: dt.time
    execution_time: dt.time
    settlement_lag_days: BusinessDays
    cash_arrival_time: dt.time
    costs: SaleCostSchedule


class FailureTerms(_Model):
    """Liquidity failure and insolvency definitions."""

    stop_on_liquidity_failure: bool
    insolvency_nav_threshold: Annotated[float, Field(allow_inf_nan=False)]
    """Insolvency when NAV at a close is at or below this amount."""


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

    schema_version: Literal[1]
    name: Identifier
    time: TimeSettings
    opening_cash: UsdMillions
    treasuries: tuple[TreasuryLine, ...] = Field(min_length=1)
    equity: EquityHolding
    trades: tuple[Trade, ...]
    agreements: tuple[DerivativesAgreement, ...] = Field(min_length=1)
    repo: RepoTerms
    uncommitted: UncommittedBorrowing
    standby: StandbyFacility
    sales: SaleTerms
    failure: FailureTerms
    inventory: tuple[InventoryEntry, ...]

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
        return self

    def agreement(self, dealer_id: str) -> DerivativesAgreement:
        """Agreement with a dealer."""
        for agreement in self.agreements:
            if agreement.dealer_id == dealer_id:
                return agreement
        raise KeyError(dealer_id)


# ---------------------------------------------------------------------------
# Funding regimes


class FundingRegime(_Model):
    """Lender and market behaviour from the regime onset day.

    Before the onset day every regime behaves as normal. Haircut and multiplier changes are
    notified on the onset day and take effect under the notice terms of the contracts.
    """

    name: Identifier
    overnight_rollover_onset: UnitRate
    """Fraction of the overnight tranche rolled on the onset day."""
    overnight_rollover_after: UnitRate
    """Fraction rolled on each business day after the onset day."""
    term_renewal: bool
    uncommitted_availability: UnitRate
    repo_haircut: Haircut
    liquidation_cost: CostLevel
    ia_multiplier: Annotated[float, Field(ge=1.0, le=10.0, allow_inf_nan=False)]


class RegimeSet(_Model):
    """Named funding regimes sharing one onset day."""

    schema_version: Literal[1]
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


def _read_json(path: Path) -> object:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc


def load_fund_config(path: Path) -> FundConfig:
    """Read and validate a fund configuration file."""
    data = _read_json(path)
    try:
        return FundConfig.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"{path} does not satisfy the fund schema:\n{exc}") from exc


def load_regime_set(path: Path) -> RegimeSet:
    """Read and validate a funding-regime file."""
    data = _read_json(path)
    try:
        return RegimeSet.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"{path} does not satisfy the regime schema:\n{exc}") from exc
