"""Bill yield to continuously compounded zero-rate conversion."""

import math

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from marginbound.data.normalize import bill_zero_rate, bill_zero_rate_expr


def test_exact_value_for_four_percent_six_months() -> None:
    assert bill_zero_rate(0.04, 0.5) == math.log(1.02) / 0.5


def test_zero_yield_maps_to_zero_rate() -> None:
    assert bill_zero_rate(0.0, 0.25) == 0.0


def test_expression_matches_scalar_function() -> None:
    yields = [0.0, 0.0175, 0.04, 0.0563, -0.001]
    frame = pl.DataFrame({"y": yields}).select(bill_zero_rate_expr("y", 0.25).alias("z"))
    assert frame.get_column("z").to_list() == [bill_zero_rate(y, 0.25) for y in yields]


@pytest.mark.parametrize("maturity", [0.0, -0.25, 0.75])
def test_maturity_outside_bill_range_is_rejected(maturity: float) -> None:
    with pytest.raises(ValueError, match="maturity"):
        bill_zero_rate(0.04, maturity)
    with pytest.raises(ValueError, match="maturity"):
        bill_zero_rate_expr("y", maturity)


def test_yield_at_or_below_singularity_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        bill_zero_rate(-2.0, 0.5)


@st.composite
def _increasing_pair(draw: st.DrawFn) -> tuple[float, float, float]:
    maturity = draw(st.floats(min_value=0.01, max_value=0.5))
    lowest = (-1.0 + 1e-3) / maturity
    low = draw(st.floats(min_value=lowest, max_value=1.0))
    step = draw(st.floats(min_value=1e-9, max_value=1.0))
    return maturity, low, low + step


@given(_increasing_pair())
def test_zero_rate_strictly_increasing_in_yield(case: tuple[float, float, float]) -> None:
    """For y > -1/m the map y -> ln(1 + y m)/m is strictly increasing.

    The domain keeps ``1 + y m >= 1e-3`` and steps of at least 1e-9 so that the
    comparison is not dominated by floating-point rounding.
    """
    maturity, low, high = case
    assert bill_zero_rate(low, maturity) < bill_zero_rate(high, maturity)
