"""Day-count fractions over calendar days.

Money-market interest accrues ACT/360, default intensity ACT/365 and curve time is
calendar days / 365. Treasury accrued interest is ACT/ACT within a semi-annual coupon
period: days accrued over days in the period.
"""

import datetime as dt
from typing import Final

MONEY_MARKET_DAYS: Final = 360.0
"""Denominator of ACT/360."""
CALENDAR_YEAR_DAYS: Final = 365.0
"""Denominator of ACT/365 and of curve time."""
COUPONS_PER_YEAR: Final = 2
"""Coupon frequency of a Treasury note."""


class DayCountError(ValueError):
    """Raised for an accrual date outside its period or a reversed period."""


def calendar_days(start: dt.date, end: dt.date) -> int:
    """Calendar days from start to end; negative when end precedes start."""
    return (end - start).days


def act_360(start: dt.date, end: dt.date) -> float:
    """ACT/360 year fraction from start to end."""
    return calendar_days(start, end) / MONEY_MARKET_DAYS


def act_365(start: dt.date, end: dt.date) -> float:
    """ACT/365 year fraction from start to end."""
    return calendar_days(start, end) / CALENDAR_YEAR_DAYS


def curve_time(valuation_date: dt.date, payment_date: dt.date) -> float:
    """Curve maturity in years of a payment: calendar days / 365.

    Raises:
        DayCountError: If the payment date precedes the valuation date.
    """
    if payment_date < valuation_date:
        raise DayCountError(
            f"payment {payment_date.isoformat()} precedes valuation {valuation_date.isoformat()}"
        )
    return act_365(valuation_date, payment_date)


def act_act_period_fraction(
    period_start: dt.date, period_end: dt.date, accrual_date: dt.date
) -> float:
    """Share of a coupon period elapsed at the accrual date: days accrued / days in period.

    Period dates are unadjusted coupon dates.

    Raises:
        DayCountError: If the period is empty or the accrual date lies outside it.
    """
    if period_end <= period_start:
        raise DayCountError("coupon period end must follow its start")
    if not period_start <= accrual_date <= period_end:
        raise DayCountError(
            f"accrual date {accrual_date.isoformat()} outside the period "
            f"{period_start.isoformat()}..{period_end.isoformat()}"
        )
    return calendar_days(period_start, accrual_date) / calendar_days(period_start, period_end)


def accrued_interest(
    annual_coupon_rate: float,
    face: float,
    period_start: dt.date,
    period_end: dt.date,
    accrual_date: dt.date,
) -> float:
    """ACT/ACT accrued interest of a semi-annual coupon, in the units of ``face``.

    ``face * annual_coupon_rate / 2 * days accrued / days in period``.
    """
    coupon = face * annual_coupon_rate / COUPONS_PER_YEAR
    return coupon * act_act_period_fraction(period_start, period_end, accrual_date)
