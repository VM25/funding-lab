"""Overnight-rate window and conversion."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from marginbound.calibration.asof import (
    AsOfError,
    continuous_rate,
    is_year_end_business_day,
    overnight_fixing_dates,
    overnight_rate,
)


def test_continuous_rate_hand_computed() -> None:
    """365 ln(1 + 0.036 / 360) = 365 * 9.99950003e-5 = 0.0364981751."""
    assert continuous_rate(0.036) == pytest.approx(365.0 * np.log1p(0.0001), rel=1e-15)
    assert continuous_rate(0.036) == pytest.approx(0.0364981751, abs=1e-10)
    assert continuous_rate(0.0) == 0.0


def test_year_end_business_day() -> None:
    assert is_year_end_business_day(date(2025, 12, 31))
    assert not is_year_end_business_day(date(2025, 12, 30))
    assert is_year_end_business_day(date(2021, 12, 31))
    assert not is_year_end_business_day(date(2022, 12, 31))  # a Saturday
    assert is_year_end_business_day(date(2022, 12, 30))


def test_window_skips_year_end_and_holidays() -> None:
    dates = overnight_fixing_dates(date(2026, 1, 6), 5)
    # 2026-01-01 is a holiday, 2025-12-31 the last business day of 2025.
    assert dates == (
        date(2025, 12, 29),
        date(2025, 12, 30),
        date(2026, 1, 2),
        date(2026, 1, 5),
        date(2026, 1, 6),
    )
    with pytest.raises(AsOfError):
        overnight_fixing_dates(date(2026, 1, 6), 0)


def test_median_of_even_count() -> None:
    dates = overnight_fixing_dates(date(2025, 12, 31), 4)
    assert dates == (date(2025, 12, 24), date(2025, 12, 26), date(2025, 12, 29), date(2025, 12, 30))
    sofr = pl.DataFrame({"date": list(dates), "rate": [0.04, 0.01, 0.03, 0.02]})
    rate = overnight_rate(sofr, date(2025, 12, 31), 4)
    assert rate.r_on == pytest.approx(0.025)
    assert rate.fixings == (0.04, 0.01, 0.03, 0.02)
    with pytest.raises(AsOfError):
        overnight_rate(sofr.head(3), date(2025, 12, 31), 4)
