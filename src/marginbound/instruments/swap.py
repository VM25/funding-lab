"""USD SOFR overnight-index swap: compounded overnight rate against a fixed rate.

Schedule: unadjusted dates every ``frequency_months`` from the effective date to the
maturity; each period end is adjusted by the period-end convention and each period runs
between adjusted dates. Payment falls ``payment_lag_days`` business days after the
adjusted period end. Both legs accrue ACT/360 between adjusted period dates.

Value at the close of ``t`` of the periods paid after ``t``, for a fixed payer:

* fixed leg ``N K sum alpha_i P_S(t, pay_i)``;
* floating coupon of a period not yet started
  ``N (P_S(t, start_i) / P_S(t, end_i) - 1) P_S(t, pay_i)``;
* of the current period ``N (A_t / P_S(t, end_i) - 1) P_S(t, pay_i)``, with ``A_t`` the
  compounded fixings over the nights from the period start up to but excluding ``t``;
* of a period ended and not yet paid ``N (A_end - 1) P_S(t, pay_i)``;
* ``V = PV_float - PV_fixed``; a fixed receiver has the opposite value.

Payment-lag convexity is ignored.

The fixed-leg modified duration that classifies the swap into its independent-amount
bucket is the annuity-style measure: the duration of the remaining fixed coupons alone,
without the notional. Rate sensitivities are obtained by full revaluation, never from that
duration.
"""

from __future__ import annotations

import calendar as month_calendar
import datetime as dt
import itertools
import math
from dataclasses import dataclass
from enum import StrEnum

from marginbound.config.schema import BusinessDayConvention, SwapPosition
from marginbound.instruments.context import (
    InstrumentError,
    ValuationContext,
    duration_of_flows,
    node_sensitivities,
)
from marginbound.market.calendar import BusinessCalendar
from marginbound.market.daycount import act_360


class ScheduleError(InstrumentError):
    """Raised for a swap schedule that cannot be generated as specified."""


def _add_months(day: dt.date, months: int) -> dt.date:
    month_index = day.year * 12 + day.month - 1 + months
    year, month = divmod(month_index, 12)
    month += 1
    return dt.date(year, month, min(day.day, month_calendar.monthrange(year, month)[1]))


def swap_sign(position: SwapPosition) -> float:
    """+1 for a fixed payer, -1 for a fixed receiver."""
    return 1.0 if position is SwapPosition.PAY_FIXED else -1.0


@dataclass(frozen=True, slots=True)
class SwapPeriod:
    """One accrual period of both legs.

    Attributes:
        start: Adjusted period start.
        end: Adjusted period end.
        payment: Payment date.
        accrual: ACT/360 year fraction from start to end.
    """

    start: dt.date
    end: dt.date
    payment: dt.date
    accrual: float


def swap_schedule(
    effective: dt.date,
    maturity: dt.date,
    calendar: BusinessCalendar,
    frequency_months: int = 12,
    period_end_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
    payment_lag_days: int = 2,
    payment_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
) -> tuple[SwapPeriod, ...]:
    """Accrual periods of a swap with a regular schedule generated forwards.

    Unadjusted dates are ``effective + k * frequency_months`` months. The effective date
    is adjusted by the period-end convention as the first start.

    Raises:
        ScheduleError: If the maturity is not on the regular schedule or a term is invalid.
    """
    if frequency_months < 1 or payment_lag_days < 0:
        raise ScheduleError("frequency must be positive and the payment lag non-negative")
    if maturity <= effective:
        raise ScheduleError("maturity must follow the effective date")
    unadjusted = [effective]
    k = 1
    while (date := _add_months(effective, k * frequency_months)) < maturity:
        unadjusted.append(date)
        k += 1
    if date != maturity:
        raise ScheduleError(
            f"maturity {maturity.isoformat()} is not on the {frequency_months}-month schedule "
            f"from {effective.isoformat()}"
        )
    unadjusted.append(maturity)
    adjusted = [calendar.adjust(d, period_end_convention) for d in unadjusted]
    periods: list[SwapPeriod] = []
    for start, end in itertools.pairwise(adjusted):
        if end <= start:
            raise ScheduleError("adjusted period dates must increase")
        payment = calendar.adjust(
            calendar.add_business_days(end, payment_lag_days), payment_convention
        )
        periods.append(SwapPeriod(start, end, payment, act_360(start, end)))
    return tuple(periods)


class SwapLeg(StrEnum):
    """Leg of a swap cash flow."""

    FIXED = "fixed"
    FLOATING = "floating"


@dataclass(frozen=True, slots=True)
class SwapCashFlow:
    """A swap payment on a date, received by the fund when positive, USD millions."""

    trade_id: str
    leg: SwapLeg
    period: SwapPeriod
    amount: float


@dataclass(frozen=True, slots=True)
class OvernightIndexSwap:
    """SOFR overnight-index swap in one netting set.

    Attributes:
        trade_id: Trade identifier.
        dealer: Netting set (dealer) identifier.
        position: Pays or receives fixed.
        notional: Notional, USD millions.
        fixed_rate: Fixed rate, ACT/360 decimal.
        periods: Accrual periods, shared by both legs.
    """

    trade_id: str
    dealer: str
    position: SwapPosition
    notional: float
    fixed_rate: float
    periods: tuple[SwapPeriod, ...]

    def __post_init__(self) -> None:
        if not (self.trade_id and self.dealer):
            raise InstrumentError("a swap needs a trade and a dealer identifier")
        if not (math.isfinite(self.notional) and self.notional > 0.0):
            raise InstrumentError("swap notional must be finite and positive")
        if not math.isfinite(self.fixed_rate):
            raise InstrumentError("swap fixed rate must be finite")
        if not self.periods:
            raise InstrumentError("a swap needs at least one period")
        for before, after in itertools.pairwise(self.periods):
            if after.start != before.end:
                raise InstrumentError("swap periods must be contiguous")

    @property
    def sign(self) -> float:
        """+1 fixed payer, -1 fixed receiver."""
        return swap_sign(self.position)

    @property
    def effective_date(self) -> dt.date:
        """Start of the first period."""
        return self.periods[0].start

    @property
    def final_payment_date(self) -> dt.date:
        """Payment date of the last period."""
        return self.periods[-1].payment

    def with_fixed_rate(self, fixed_rate: float) -> OvernightIndexSwap:
        """Copy with another fixed rate."""
        return OvernightIndexSwap(
            self.trade_id, self.dealer, self.position, self.notional, fixed_rate, self.periods
        )

    def reversed(self) -> OvernightIndexSwap:
        """The same swap with the opposite position."""
        opposite = (
            SwapPosition.RECEIVE_FIXED
            if self.position is SwapPosition.PAY_FIXED
            else SwapPosition.PAY_FIXED
        )
        return OvernightIndexSwap(
            self.trade_id, self.dealer, opposite, self.notional, self.fixed_rate, self.periods
        )

    def remaining_periods(self, context: ValuationContext) -> tuple[SwapPeriod, ...]:
        """Periods paid strictly after the valuation date."""
        return tuple(p for p in self.periods if p.payment > context.date)

    # Legs -----------------------------------------------------------------------------

    def annuity(self, context: ValuationContext) -> float:
        """``sum alpha_i P_S(t, pay_i)`` over remaining periods, years."""
        curve = context.sofr_curve()
        t = context.date
        return math.fsum(
            p.accrual * curve.discount_between(t, p.payment)
            for p in self.remaining_periods(context)
        )

    def fixed_leg_value(self, context: ValuationContext) -> float:
        """Present value of the fixed payments, USD millions, positive for a positive rate."""
        return self.notional * self.fixed_rate * self.annuity(context)

    def floating_coupon_value(self, period: SwapPeriod, context: ValuationContext) -> float:
        """Present value of one floating coupon paid after the valuation date, USD millions.

        Raises:
            InstrumentError: If the period is paid on or before the valuation date.
            FixingError: If a fixing needed for a started period is missing.
        """
        t = context.date
        if period.payment <= t:
            raise InstrumentError("the floating coupon is paid on or before the valuation date")
        curve = context.sofr_curve()
        pay = curve.discount_between(t, period.payment)
        if t < period.start:
            growth = curve.discount_between(t, period.start) / curve.discount_between(t, period.end)
        elif t < period.end:
            accrued = context.fixings.compound_factor(period.start, t, context.calendar)
            growth = accrued / curve.discount_between(t, period.end)
        else:
            growth = context.fixings.compound_factor(period.start, period.end, context.calendar)
        return self.notional * (growth - 1.0) * pay

    def floating_leg_value(self, context: ValuationContext) -> float:
        """Present value of the floating payments, USD millions."""
        return math.fsum(
            self.floating_coupon_value(p, context) for p in self.remaining_periods(context)
        )

    # Valuation ------------------------------------------------------------------------

    def value(self, context: ValuationContext) -> float:
        """Value to the fund at the close, USD millions."""
        if not self.remaining_periods(context):
            return 0.0
        return self.sign * (self.floating_leg_value(context) - self.fixed_leg_value(context))

    def par_rate(self, context: ValuationContext) -> float:
        """Fixed rate at which the swap has zero value at the close, ACT/360 decimal.

        Raises:
            InstrumentError: If no period remains.
        """
        annuity = self.annuity(context)
        if not annuity > 0.0:
            raise InstrumentError("par rate is undefined without a remaining period")
        return self.floating_leg_value(context) / (self.notional * annuity)

    def node_sensitivities(self, context: ValuationContext) -> tuple[float, ...]:
        """Value change, USD millions, for a 1 bp rise at each curve node.

        Each entry is a full revaluation of the swap with one Treasury node raised by one
        basis point, less the unshifted value.
        """
        return node_sensitivities(self.value, context)

    def fixed_leg_flows(self, context: ValuationContext) -> tuple[tuple[dt.date, float], ...]:
        """Fixed coupons ``N K alpha_i`` paid after the valuation date, by payment date,
        USD millions. No notional is exchanged."""
        return tuple(
            (p.payment, self.notional * self.fixed_rate * p.accrual)
            for p in self.remaining_periods(context)
        )

    def fixed_leg_modified_duration(self, context: ValuationContext) -> float:
        """Annuity-style modified duration in years of the fixed leg on the SOFR curve.

        The modified duration of the remaining fixed coupons alone, without the notional:
        ``-(1/A) dA/dy = sum m_i alpha_i P_S(t, pay_i) / sum alpha_i P_S(t, pay_i)`` under a
        parallel shift ``y`` of the continuously compounded SOFR zero curve, with ``A`` the
        annuity and ``m_i`` the curve time of each payment. The fixed rate cancels, so the
        measure is defined at any fixed rate, zero included.

        It classifies the swap into its independent-amount bucket only. The swap's rate
        sensitivity is :meth:`node_sensitivities`, obtained by full revaluation.

        Raises:
            InstrumentError: If no period remains.
        """
        weights = tuple((p.payment, p.accrual) for p in self.remaining_periods(context))
        if not weights:
            raise InstrumentError("fixed-leg duration is undefined without a remaining period")
        return duration_of_flows(context.sofr_curve(), context.date, weights)

    def cash_flows_on(self, day: dt.date, context: ValuationContext) -> tuple[SwapCashFlow, ...]:
        """Payments on the date, positive when received by the fund, USD millions.

        The floating amount ``N (A - 1)`` compounds the fixings over the whole period, so
        the context's fixings must cover it.
        """
        flows: list[SwapCashFlow] = []
        for period in self.periods:
            if period.payment != day:
                continue
            fixed = self.notional * self.fixed_rate * period.accrual
            growth = context.fixings.compound_factor(period.start, period.end, context.calendar)
            floating = self.notional * (growth - 1.0)
            flows.append(SwapCashFlow(self.trade_id, SwapLeg.FIXED, period, -self.sign * fixed))
            flows.append(
                SwapCashFlow(self.trade_id, SwapLeg.FLOATING, period, self.sign * floating)
            )
        return tuple(flows)
