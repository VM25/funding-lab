"""Treasury zero curve, synthetic SOFR spread and SOFR zero curve.

Zero rates are continuously compounded decimals, linear in maturity (years) between
nodes and flat outside them. The discount factor at maturity ``m`` is
``exp(-z(m) m)``; the maturity of a payment is calendar days / 365.

The SOFR zero rate is the Treasury zero rate plus a synthetic spread ``s(m)``: ``s_long``
for ``m >= long_from_years``, ``s_short`` for ``m <= short_to_years`` and linear in
between. It is not an observed swap curve.
"""

from __future__ import annotations

import datetime as dt
import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from marginbound.market.daycount import curve_time


class CurveError(ValueError):
    """Raised for an invalid curve, spread or maturity."""


def _require_maturity(maturity_years: float) -> None:
    if not math.isfinite(maturity_years) or maturity_years < 0.0:
        raise CurveError(f"maturity must be finite and non-negative, got {maturity_years}")


def _require_finite(values: Sequence[float], name: str) -> None:
    if not all(math.isfinite(v) for v in values):
        raise CurveError(f"{name} must be finite")


@dataclass(frozen=True, slots=True)
class ZeroCurve:
    """Continuously compounded zero curve on maturity nodes.

    Attributes:
        maturities_years: Node maturities, strictly increasing and positive, years.
        zero_rates: Zero rate at each node, continuously compounded decimals.
    """

    maturities_years: tuple[float, ...]
    zero_rates: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.maturities_years:
            raise CurveError("a curve needs at least one node")
        if len(self.maturities_years) != len(self.zero_rates):
            raise CurveError("one zero rate is needed per node maturity")
        _require_finite(self.maturities_years, "node maturities")
        _require_finite(self.zero_rates, "zero rates")
        if self.maturities_years[0] <= 0.0:
            raise CurveError("node maturities must be positive")
        if any(
            b <= a for a, b in zip(self.maturities_years, self.maturities_years[1:], strict=False)
        ):
            raise CurveError("node maturities must be strictly increasing")

    def zero_rate(self, maturity_years: float) -> float:
        """Zero rate at a maturity: linear between nodes, flat outside."""
        _require_maturity(maturity_years)
        nodes, rates = self.maturities_years, self.zero_rates
        if maturity_years <= nodes[0]:
            return rates[0]
        if maturity_years >= nodes[-1]:
            return rates[-1]
        i = bisect_right(nodes, maturity_years)
        m0, m1 = nodes[i - 1], nodes[i]
        weight = (maturity_years - m0) / (m1 - m0)
        return rates[i - 1] + weight * (rates[i] - rates[i - 1])

    def discount(self, maturity_years: float) -> float:
        """Discount factor ``exp(-z(m) m)``."""
        return math.exp(-self.zero_rate(maturity_years) * maturity_years)

    def discount_between(self, valuation_date: dt.date, payment_date: dt.date) -> float:
        """Discount factor of a payment, maturity = calendar days / 365."""
        return self.discount(curve_time(valuation_date, payment_date))

    def shifted(self, node_changes: Sequence[float]) -> ZeroCurve:
        """Copy with each node rate changed additively by the given decimal amounts."""
        if len(node_changes) != len(self.zero_rates):
            raise CurveError("one change is needed per node")
        _require_finite(node_changes, "node changes")
        return ZeroCurve(
            self.maturities_years,
            tuple(z + dz for z, dz in zip(self.zero_rates, node_changes, strict=True)),
        )

    def parallel_shifted(self, change: float) -> ZeroCurve:
        """Copy with every node rate changed by the same decimal amount."""
        return self.shifted((change,) * len(self.zero_rates))


@dataclass(frozen=True, slots=True)
class SofrSpread:
    """Synthetic SOFR-minus-Treasury zero spread, decimals.

    Attributes:
        long_spread: Spread for maturities of ``long_from_years`` and more.
        short_spread: Spread for maturities up to ``short_to_years``.
        short_to_years: Upper knot of the flat short segment, years.
        long_from_years: Lower knot of the flat long segment, years.
        synthetic: True: the spread is an assumption, not an observed curve.
    """

    long_spread: float
    short_spread: float
    short_to_years: float = 0.25
    long_from_years: float = 1.0
    synthetic: bool = True

    def __post_init__(self) -> None:
        _require_finite(
            (self.long_spread, self.short_spread, self.short_to_years, self.long_from_years),
            "spread terms",
        )
        if not 0.0 < self.short_to_years < self.long_from_years:
            raise CurveError("spread knots must satisfy 0 < short_to_years < long_from_years")

    def spread(self, maturity_years: float) -> float:
        """Spread at a maturity: flat outside the knots, linear between them."""
        _require_maturity(maturity_years)
        if maturity_years >= self.long_from_years:
            return self.long_spread
        if maturity_years <= self.short_to_years:
            return self.short_spread
        weight = (maturity_years - self.short_to_years) / (
            self.long_from_years - self.short_to_years
        )
        return self.short_spread + weight * (self.long_spread - self.short_spread)

    def with_long_spread(self, long_spread: float) -> SofrSpread:
        """Copy with another long spread; the short spread and knots are unchanged."""
        return SofrSpread(
            long_spread=long_spread,
            short_spread=self.short_spread,
            short_to_years=self.short_to_years,
            long_from_years=self.long_from_years,
            synthetic=self.synthetic,
        )


@dataclass(frozen=True, slots=True)
class SofrCurve:
    """SOFR zero curve: Treasury zero rate plus the synthetic spread.

    Both spread knots must be Treasury nodes, so the SOFR zero rate is piecewise linear
    on the Treasury nodes and flat outside them.
    """

    treasury: ZeroCurve
    spread: SofrSpread

    def __post_init__(self) -> None:
        nodes = self.treasury.maturities_years
        for knot in (self.spread.short_to_years, self.spread.long_from_years):
            if knot not in nodes:
                raise CurveError(f"spread knot {knot} is not a Treasury curve node")

    def zero_rate(self, maturity_years: float) -> float:
        """``z(m) + s(m)``, continuously compounded decimal."""
        return self.treasury.zero_rate(maturity_years) + self.spread.spread(maturity_years)

    def discount(self, maturity_years: float) -> float:
        """Discount factor ``exp(-(z(m) + s(m)) m)``."""
        return math.exp(-self.zero_rate(maturity_years) * maturity_years)

    def discount_between(self, valuation_date: dt.date, payment_date: dt.date) -> float:
        """Discount factor of a payment, maturity = calendar days / 365."""
        return self.discount(curve_time(valuation_date, payment_date))

    def as_zero_curve(self) -> ZeroCurve:
        """Equivalent zero curve on the Treasury nodes; equal at every maturity."""
        nodes = self.treasury.maturities_years
        return ZeroCurve(nodes, tuple(self.zero_rate(m) for m in nodes))
