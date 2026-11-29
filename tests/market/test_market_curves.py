"""Zero curves, the synthetic SOFR spread and the SOFR curve."""

import datetime as dt
import itertools
import math

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from marginbound.market.curves import CurveError, SofrCurve, SofrSpread, ZeroCurve

NODES = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0)
RATES = (0.0365, 0.0356, 0.0351, 0.0347, 0.0352, 0.0371, 0.0394, 0.0426)


def curve() -> ZeroCurve:
    return ZeroCurve(NODES, RATES)


def test_zero_rate_at_nodes_and_between() -> None:
    c = curve()
    for m, z in zip(NODES, RATES, strict=True):
        assert c.zero_rate(m) == z
    assert c.zero_rate(1.5) == pytest.approx(0.0349, abs=1e-15)
    assert c.zero_rate(4.0) == pytest.approx(0.03615, abs=1e-15)
    assert c.zero_rate(0.375) == pytest.approx(0.03605, abs=1e-15)
    assert c.zero_rate(8.5) == pytest.approx(0.0410, abs=1e-15)


def test_flat_extrapolation() -> None:
    c = curve()
    assert c.zero_rate(0.0) == 0.0365
    assert c.zero_rate(0.1) == 0.0365
    assert c.zero_rate(10.0) == 0.0426
    assert c.zero_rate(30.0) == 0.0426


def test_discount_factors() -> None:
    c = curve()
    assert c.discount(0.0) == 1.0
    assert c.discount(1.0) == pytest.approx(math.exp(-0.0351), abs=1e-15)
    assert c.discount(1.5) == pytest.approx(math.exp(-0.0349 * 1.5), abs=1e-15)
    assert c.discount(1.0) == pytest.approx(0.9655088605, abs=1e-10)
    assert c.discount(20.0) == pytest.approx(math.exp(-0.0426 * 20.0), abs=1e-15)
    payment = c.discount_between(dt.date(2025, 12, 31), dt.date(2026, 12, 31))
    assert payment == c.discount(1.0)
    half = c.discount_between(dt.date(2025, 12, 31), dt.date(2026, 7, 2))
    assert half == pytest.approx(c.discount(183 / 365), abs=1e-15)


def test_invalid_curves_and_maturities() -> None:
    with pytest.raises(CurveError):
        ZeroCurve((), ())
    with pytest.raises(CurveError):
        ZeroCurve((1.0, 1.0), (0.01, 0.02))
    with pytest.raises(CurveError):
        ZeroCurve((0.0, 1.0), (0.01, 0.02))
    with pytest.raises(CurveError):
        ZeroCurve((1.0,), (0.01, 0.02))
    with pytest.raises(CurveError):
        ZeroCurve((1.0,), (math.nan,))
    with pytest.raises(CurveError):
        curve().zero_rate(-0.1)
    with pytest.raises(CurveError):
        curve().shifted((0.0,))


def test_shifted_copy() -> None:
    c = curve()
    changes = (0.001, 0.0, 0.0, 0.0, 0.0, -0.002, 0.0, 0.0)
    s = c.shifted(changes)
    assert s.maturities_years == NODES
    assert s.zero_rates[0] == pytest.approx(0.0375, abs=1e-15)
    assert s.zero_rates[5] == pytest.approx(0.0351, abs=1e-15)
    assert c.zero_rates == RATES
    assert c.parallel_shifted(0.01).zero_rate(4.0) == pytest.approx(0.04615, abs=1e-15)


def test_spread_shape() -> None:
    sp = SofrSpread(long_spread=-0.0025, short_spread=0.0008)
    assert sp.synthetic
    assert sp.spread(0.0) == 0.0008
    assert sp.spread(0.25) == 0.0008
    assert sp.spread(0.5) == pytest.approx(0.0008 + (-0.0033) / 3, abs=1e-15)
    assert sp.spread(0.625) == pytest.approx(0.0008 - 0.0033 / 2, abs=1e-15)
    assert sp.spread(1.0) == -0.0025
    assert sp.spread(7.0) == -0.0025
    assert sp.with_long_spread(0.0).spread(1.0) == 0.0
    assert sp.with_long_spread(0.0).spread(0.25) == 0.0008
    with pytest.raises(CurveError):
        SofrSpread(-0.0025, 0.0008, short_to_years=1.0, long_from_years=0.25)


def test_sofr_curve_values() -> None:
    sofr = SofrCurve(curve(), SofrSpread(-0.0025, 0.0008))
    assert sofr.zero_rate(0.25) == pytest.approx(0.0373, abs=1e-15)
    assert sofr.zero_rate(1.0) == pytest.approx(0.0326, abs=1e-15)
    assert sofr.zero_rate(5.0) == pytest.approx(0.0346, abs=1e-15)
    assert sofr.discount(5.0) == pytest.approx(math.exp(-0.0346 * 5.0), abs=1e-15)
    assert sofr.discount_between(dt.date(2025, 12, 31), dt.date(2026, 12, 31)) == (
        sofr.discount(1.0)
    )


def test_positive_zero_rates_alone_do_not_order_discount_factors() -> None:
    # A steep fall in the zero rate gives a negative forward rate on the segment.
    rates = [0.15, 0.0001, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
    assert not positive_forwards(rates)
    c = ZeroCurve(NODES, tuple(rates))
    assert c.discount(0.5) > c.discount(0.25)


def test_sofr_curve_requires_knots_on_nodes() -> None:
    with pytest.raises(CurveError, match="knot"):
        SofrCurve(ZeroCurve((0.5, 2.0), (0.03, 0.04)), SofrSpread(-0.0025, 0.0008))


def test_sofr_curve_is_piecewise_linear_on_the_nodes() -> None:
    sofr = SofrCurve(curve(), SofrSpread(-0.0025, 0.0008))
    equivalent = sofr.as_zero_curve()
    assert equivalent.maturities_years == NODES
    for a, b in itertools.pairwise(NODES):
        for w in (0.1, 0.25, 0.5, 0.9):
            m = a + w * (b - a)
            linear = (1 - w) * sofr.zero_rate(a) + w * sofr.zero_rate(b)
            assert sofr.zero_rate(m) == pytest.approx(linear, abs=1e-15)
            assert equivalent.zero_rate(m) == pytest.approx(sofr.zero_rate(m), abs=1e-15)
    for m in (0.0, 0.1, 12.0, 40.0):
        assert equivalent.zero_rate(m) == pytest.approx(sofr.zero_rate(m), abs=1e-15)


POSITIVE_RATES = st.tuples(
    st.floats(min_value=0.02, max_value=0.10, allow_nan=False),
    st.lists(st.floats(min_value=-0.002, max_value=0.002, allow_nan=False), min_size=8, max_size=8),
).map(lambda draw: [draw[0] + d for d in draw[1]])
MATURITY = st.floats(min_value=0.0, max_value=40.0, allow_nan=False)


def positive_forwards(rates: list[float]) -> bool:
    """True when ``d(z(m) m)/dm > 0`` on every segment of the linear interpolation."""
    for (a, za), (b, zb) in zip(
        zip(NODES, rates, strict=True), zip(NODES[1:], rates[1:], strict=True), strict=False
    ):
        slope = (zb - za) / (b - a)
        if za + slope * a <= 0.0 or zb + slope * b <= 0.0:
            return False
    return True


@given(POSITIVE_RATES, MATURITY, MATURITY)
def test_discount_decreasing_for_positive_rates(rates: list[float], m1: float, m2: float) -> None:
    assume(positive_forwards(rates))
    c = ZeroCurve(NODES, tuple(rates))
    lo, hi = sorted((m1, m2))
    if hi - lo > 1e-6:
        assert c.discount(hi) < c.discount(lo)


@given(
    st.lists(st.floats(min_value=-0.05, max_value=0.15, allow_nan=False), min_size=8, max_size=8),
    st.floats(min_value=-0.05, max_value=0.05, allow_nan=False),
    MATURITY,
)
def test_parallel_node_shift_shifts_every_zero_rate(
    rates: list[float], shift: float, m: float
) -> None:
    c = ZeroCurve(NODES, tuple(rates))
    shifted = c.shifted((shift,) * 8)
    assert shifted.zero_rate(m) == pytest.approx(c.zero_rate(m) + shift, abs=1e-14)
