"""Portfolio construction from the reference configuration and its inception checks."""

import dataclasses
import datetime as dt

import pytest
from instruments_testing import (
    as_of_state,
    calendar,
    reference_config,
    reference_context,
    reference_portfolio,
    reference_spread,
)

from marginbound.config.schema import DurationBucket
from marginbound.instruments.context import OvernightFixings
from marginbound.instruments.portfolio import PortfolioError, build_portfolio

D = dt.date


def test_reference_inception_report_passes() -> None:
    """Every check passes; each swap's annuity-style fixed-leg duration (fixed coupons
    alone) is 2.9533 years on the as-of SOFR curve, inside the 2-to-5-year bucket."""
    report = reference_portfolio().inception_report(reference_context())
    assert report.passed
    assert report.failures() == ()
    assert [c.item for c in report.derivative_values] == ["A-EQF", "B-EQF", "A-OIS", "B-OIS"]
    assert all(abs(c.value) <= 1e-10 for c in report.derivative_values)
    assert [c.item for c in report.line_values] == ["T2", "T5", "T10", "EQ"]
    assert all(abs(c.difference) <= 1e-9 for c in report.line_values)
    assert all(c.bucket is DurationBucket.FROM_2Y_TO_5Y for c in report.duration_buckets)
    assert [c.trade_id for c in report.duration_buckets] == ["A-OIS", "B-OIS"]
    assert all(c.duration_years == pytest.approx(2.9533, abs=1e-4) for c in report.duration_buckets)


def test_failed_bucket_is_reported() -> None:
    portfolio = reference_portfolio()
    other = dataclasses.replace(
        portfolio,
        swap_duration_buckets=dict.fromkeys(("A-OIS", "B-OIS"), DurationBucket.ABOVE_5Y),
    )
    report = other.inception_report(reference_context())
    assert not report.passed
    assert report.failures() == ("A-OIS", "B-OIS")


def test_reference_coupons_and_faces() -> None:
    """Coupons are the as-of par coupons rounded down to 1/8%; faces reproduce the
    configured dirty market values 30, 40 and 20."""
    portfolio = reference_portfolio()
    context = reference_context()
    coupons = {note.line_id: note.coupon_rate for note in portfolio.notes}
    assert coupons == {"T2": 0.035, "T5": 0.03625, "T10": 0.04125}
    for line_id, value in (("T2", 30.0), ("T5", 40.0), ("T10", 20.0), ("EQ", 40.0)):
        quantity = portfolio.opening_quantity(line_id)
        assert portfolio.line_value(line_id, quantity, context) == pytest.approx(value, abs=1e-12)
    note = portfolio.note("T5")
    assert portfolio.unit_value("T5", context) == pytest.approx(
        note.dirty_price(context) / 100, rel=1e-15
    )
    assert portfolio.opening_quantity("EQ") == pytest.approx(0.4, abs=1e-15)
    with pytest.raises(PortfolioError):
        portfolio.note("EQ")


def test_netting_sets_never_net_across_dealers() -> None:
    portfolio = reference_portfolio()
    assert portfolio.netting_sets == ("dealer_a", "dealer_b")
    assert [t.trade_id for t in portfolio.netting_set_trades("dealer_a")] == ["A-EQF", "A-OIS"]
    moved = reference_context().with_state(dataclasses.replace(as_of_state(), equity_index=110.0))
    a = portfolio.netting_set_value("dealer_a", moved)
    b = portfolio.netting_set_value("dealer_b", moved)
    assert a == pytest.approx(sum(t.value(moved) for t in portfolio.netting_set_trades("dealer_a")))
    assert a < b < 0.0
    with pytest.raises(PortfolioError):
        portfolio.netting_set_trades("dealer_c")


def test_scheduled_cash_flows() -> None:
    """Day 10 (2026-01-15): the 5-year note's coupon, 0.018125 per unit of face. No trade
    pays from day 1 to the end of the close-out extension (2026-03-02)."""
    portfolio = reference_portfolio()
    cal = calendar()
    flows = portfolio.security_cash_flows(D(2026, 1, 15), cal)
    assert [(f.line_id, f.kind) for f in flows] == [("T5", "coupon")]
    assert flows[0].amount_per_unit == pytest.approx(0.018125, abs=1e-15)
    assert portfolio.security_cash_flows(D(2026, 1, 14), cal) == ()
    assert not portfolio.has_trade_cash_flow_between(D(2026, 1, 2), D(2026, 3, 2))
    assert portfolio.has_trade_cash_flow_between(D(2026, 1, 2), D(2026, 4, 2))
    assert portfolio.trade_cash_flows(D(2026, 1, 15), reference_context()) == ()
    maturity = portfolio.security_cash_flows(D(2027, 12, 31), cal)
    assert {(f.kind, round(f.amount_per_unit, 12)) for f in maturity} == {
        ("coupon", 0.0175),
        ("principal", 1.0),
    }
    swap_pay = portfolio.swaps[0].periods[0]
    fixings = OvernightFixings.constant(0.03685, swap_pay.start, D(2027, 1, 4), cal)
    context = reference_context()
    context = dataclasses.replace(
        context,
        state=dataclasses.replace(context.state, date=swap_pay.payment),
        fixings=fixings,
    )
    kinds = [(f.trade_id, f.kind) for f in portfolio.trade_cash_flows(swap_pay.payment, context)]
    assert kinds == [
        ("A-OIS", "swap_fixed"),
        ("A-OIS", "swap_floating"),
        ("B-OIS", "swap_fixed"),
        ("B-OIS", "swap_floating"),
    ]


def test_build_rejects_inconsistent_state() -> None:
    config = reference_config()
    with pytest.raises(PortfolioError):
        build_portfolio(
            config,
            dataclasses.replace(as_of_state(), date=D(2026, 1, 2)),
            reference_spread(),
            calendar(),
        )
    with pytest.raises(PortfolioError):
        build_portfolio(
            config,
            dataclasses.replace(as_of_state(), equity_index=101.0),
            reference_spread(),
            calendar(),
        )
    with pytest.raises(PortfolioError):
        reference_portfolio().inception_report(
            reference_context().with_state(dataclasses.replace(as_of_state(), date=D(2026, 1, 2)))
        )
