"""Treasury note: semi-annual fixed coupons, valued on the Treasury zero curve.

Prices are per 100 face. Coupon dates are generated backwards from maturity in steps of
six months; when the maturity is the last day of its month every coupon date is a month
end. Each coupon is ``100 c / 2`` whatever the length of its period. A coupon or the
redemption falling on a non-business day is paid, and discounted, on the following
business day; the amount is not changed. The note is treated as having regular coupon
periods back to before any valuation date.

At the close of valuation date ``t``:

* dirty price ``= sum (100 c / 2) P_T(t, pay_i) + 100 P_T(t, pay_maturity)`` over
  payments strictly after ``t``;
* accrued interest ``= (100 c / 2) (t - previous coupon date) / (next - previous)``,
  ACT/ACT on unadjusted coupon dates;
* clean price ``= dirty - accrued``.
"""

from __future__ import annotations

import calendar as month_calendar
import datetime as dt
import math
from dataclasses import dataclass
from typing import Final

from marginbound.config.schema import BusinessDayConvention
from marginbound.instruments.context import (
    InstrumentError,
    ValuationContext,
    duration_of_flows,
    node_sensitivities,
)
from marginbound.market.calendar import BusinessCalendar
from marginbound.market.daycount import COUPONS_PER_YEAR, act_act_period_fraction

PRICE_BASIS: Final = 100.0
"""Face amount to which prices refer."""
COUPON_PERIOD_MONTHS: Final = 12 // COUPONS_PER_YEAR
"""Months between coupon dates."""
COUPON_ROUNDING_INCREMENT: Final = 0.00125
"""One eighth of one percent, decimal."""
_ROUNDING_GUARD: Final = 1e-9
"""Relative guard against a representation error just below a multiple of the increment."""


def _months_before(maturity: dt.date, months: int) -> dt.date:
    """Date ``months`` months before maturity, month-end preserving."""
    month_index = maturity.year * 12 + maturity.month - 1 - months
    year, month = divmod(month_index, 12)
    month += 1
    last = month_calendar.monthrange(year, month)[1]
    maturity_last = month_calendar.monthrange(maturity.year, maturity.month)[1]
    day = last if maturity.day == maturity_last else min(maturity.day, last)
    return dt.date(year, month, day)


def round_down_coupon(rate: float, increment: float = COUPON_ROUNDING_INCREMENT) -> float:
    """Coupon rate rounded down to a multiple of the increment, decimals.

    A rate within a relative 1e-9 of a multiple below it is treated as that multiple, so
    a rate equal to a multiple up to representation error is not rounded a step down.

    Raises:
        InstrumentError: If the increment is not positive or the rate is not finite.
    """
    if not (math.isfinite(rate) and increment > 0.0):
        raise InstrumentError("coupon rounding needs a finite rate and a positive increment")
    steps = rate / increment
    whole = math.floor(steps)
    if steps - whole > 1.0 - _ROUNDING_GUARD:
        whole += 1
    return round(whole * increment, 12)


@dataclass(frozen=True, slots=True)
class TreasuryNote:
    """A fixed-coupon Treasury note.

    Attributes:
        line_id: Security line identifier.
        maturity: Unadjusted maturity date, a coupon date.
        coupon_rate: Annual coupon rate, decimal; each coupon is ``100 c / 2`` per 100 face.
    """

    line_id: str
    maturity: dt.date
    coupon_rate: float

    def __post_init__(self) -> None:
        if not self.line_id:
            raise InstrumentError("a note needs a line identifier")
        if not (math.isfinite(self.coupon_rate) and self.coupon_rate >= 0.0):
            raise InstrumentError("coupon rate must be finite and non-negative")

    @property
    def coupon_amount(self) -> float:
        """Coupon per 100 face: ``100 c / 2``."""
        return PRICE_BASIS * self.coupon_rate / COUPONS_PER_YEAR

    def with_coupon_rate(self, coupon_rate: float) -> TreasuryNote:
        """Copy with another annual coupon rate."""
        return TreasuryNote(self.line_id, self.maturity, coupon_rate)

    # Schedule -------------------------------------------------------------------------

    def coupon_date(self, periods_before_maturity: int) -> dt.date:
        """Unadjusted coupon date k periods before maturity; k = 0 is the maturity."""
        if periods_before_maturity < 0:
            raise InstrumentError("coupon periods before maturity must be non-negative")
        return _months_before(self.maturity, periods_before_maturity * COUPON_PERIOD_MONTHS)

    def coupon_dates_after(self, day: dt.date) -> tuple[dt.date, ...]:
        """Unadjusted coupon dates strictly after the date, ascending, maturity last."""
        dates: list[dt.date] = []
        k = 0
        while (coupon := self.coupon_date(k)) > day:
            dates.append(coupon)
            k += 1
        return tuple(reversed(dates))

    def previous_coupon_date(self, day: dt.date) -> dt.date:
        """Latest unadjusted coupon date on or before the date.

        Raises:
            InstrumentError: If the date is on or after maturity.
        """
        if day >= self.maturity:
            raise InstrumentError(f"{self.line_id} has matured by {day.isoformat()}")
        k = 0
        while (coupon := self.coupon_date(k)) > day:
            k += 1
        return coupon

    def next_coupon_date(self, day: dt.date) -> dt.date:
        """Earliest unadjusted coupon date strictly after the date.

        Raises:
            InstrumentError: If the date is on or after maturity.
        """
        if day >= self.maturity:
            raise InstrumentError(f"{self.line_id} has matured by {day.isoformat()}")
        return self.coupon_dates_after(day)[0]

    @staticmethod
    def payment_date(coupon_date: dt.date, calendar: BusinessCalendar) -> dt.date:
        """Payment date of a coupon: the following business day if it is not one."""
        return calendar.adjust(coupon_date, BusinessDayConvention.FOLLOWING)

    def maturity_payment_date(self, calendar: BusinessCalendar) -> dt.date:
        """Payment date of the redemption and the final coupon."""
        return self.payment_date(self.maturity, calendar)

    def cash_flows(self, context: ValuationContext) -> tuple[tuple[dt.date, float], ...]:
        """Payments per 100 face strictly after the valuation date, by payment date.

        The final payment combines the last coupon and the redemption of 100.
        """
        t = context.date
        flows: list[tuple[dt.date, float]] = []
        for coupon in self.coupon_dates_after(t - dt.timedelta(days=7)):
            payment = self.payment_date(coupon, context.calendar)
            if payment <= t:
                continue
            amount = self.coupon_amount + (PRICE_BASIS if coupon == self.maturity else 0.0)
            flows.append((payment, amount))
        return tuple(flows)

    def coupon_on(self, day: dt.date, calendar: BusinessCalendar) -> float:
        """Coupon per 100 face paid on the date; zero if none is paid then."""
        return self.coupon_amount if self._coupon_paid_on(day, calendar) else 0.0

    def principal_on(self, day: dt.date, calendar: BusinessCalendar) -> float:
        """Redemption per 100 face paid on the date; zero if none is paid then."""
        return PRICE_BASIS if self.maturity_payment_date(calendar) == day else 0.0

    def _coupon_paid_on(self, day: dt.date, calendar: BusinessCalendar) -> bool:
        if day > self.maturity_payment_date(calendar):
            return False
        return any(
            self.payment_date(coupon, calendar) == day
            for coupon in self.coupon_dates_after(day - dt.timedelta(days=7))
            if coupon <= day
        )

    # Valuation ------------------------------------------------------------------------

    def _require_alive(self, context: ValuationContext) -> None:
        if context.date >= self.maturity_payment_date(context.calendar):
            raise InstrumentError(
                f"{self.line_id} pays out by {context.date.isoformat()}; no value remains"
            )

    def dirty_price(self, context: ValuationContext) -> float:
        """Dirty value per 100 face at the close of the valuation date."""
        self._require_alive(context)
        curve = context.treasury_curve()
        t = context.date
        return math.fsum(
            amount * curve.discount_between(t, payment)
            for payment, amount in self.cash_flows(context)
        )

    def accrued_interest(self, context: ValuationContext) -> float:
        """Accrued interest per 100 face, ACT/ACT within the unadjusted coupon period."""
        self._require_alive(context)
        t = context.date
        if t >= self.maturity:
            return 0.0
        start, end = self.previous_coupon_date(t), self.next_coupon_date(t)
        return self.coupon_amount * act_act_period_fraction(start, end, t)

    def clean_price(self, context: ValuationContext) -> float:
        """Clean price per 100 face: dirty price less accrued interest."""
        return self.dirty_price(context) - self.accrued_interest(context)

    def coupon_value(self, context: ValuationContext, payment_date: dt.date) -> float:
        """Value per 100 face at the close of the valuation date of the coupon paid on a date.

        ``(100 c / 2) P_T(t, payment date)``: the coupon receivable of a sale that settles
        on or after the payment date, at that close.

        Raises:
            InstrumentError: If no coupon is paid on the date or it precedes the valuation date.
        """
        if payment_date < context.date:
            raise InstrumentError("the coupon is paid before the valuation date")
        if not self._coupon_paid_on(payment_date, context.calendar):
            raise InstrumentError(f"{self.line_id} pays no coupon on {payment_date.isoformat()}")
        discount = context.treasury_curve().discount_between(context.date, payment_date)
        return self.coupon_amount * discount

    def ex_coupon_proceeds(self, context: ValuationContext, settlement_date: dt.date) -> float:
        """Proceeds per 100 face of a sale executed at the close and settling on a date.

        The dirty price less the value at the close of every coupon paid after the
        valuation date and on or before settlement.

        Raises:
            InstrumentError: If settlement precedes the valuation date or is on or after the
                maturity payment date.
        """
        if settlement_date < context.date:
            raise InstrumentError("settlement precedes the valuation date")
        if settlement_date >= self.maturity_payment_date(context.calendar):
            raise InstrumentError("settlement on or after the maturity payment date")
        curve = context.treasury_curve()
        t = context.date
        excluded = math.fsum(
            amount * curve.discount_between(t, payment)
            for payment, amount in self.cash_flows(context)
            if payment <= settlement_date
        )
        return self.dirty_price(context) - excluded

    def node_sensitivities(self, context: ValuationContext) -> tuple[float, ...]:
        """Change of the dirty price per 100 face for a 1 bp rise at each curve node."""
        return node_sensitivities(self.dirty_price, context)

    def modified_duration(self, context: ValuationContext) -> float:
        """Modified duration in years under a parallel shift of the Treasury zero curve.

        ``-(1/D) dD/dy`` for the dirty price ``D`` and continuously compounded zero rates.
        """
        self._require_alive(context)
        return duration_of_flows(context.treasury_curve(), context.date, self.cash_flows(context))


def par_coupon(line_id: str, maturity: dt.date, context: ValuationContext) -> float:
    """Annual coupon rate, decimal, at which the clean price at the valuation date is 100.

    Dirty and accrued are linear in the coupon, so
    ``c = (100 - 100 P_T(t, pay_maturity)) / (50 sum P_T(t, pay_i) - 50 f)``, with ``f``
    the elapsed share of the current coupon period.
    """
    unit = TreasuryNote(line_id, maturity, 1.0)
    zero = unit.with_coupon_rate(0.0)
    principal = zero.dirty_price(context)
    per_unit_coupon = unit.dirty_price(context) - principal - unit.accrued_interest(context)
    if not per_unit_coupon > 0.0:
        raise InstrumentError(
            "par coupon is undefined: coupon annuity less accrual is not positive"
        )
    return (PRICE_BASIS - principal) / per_unit_coupon
