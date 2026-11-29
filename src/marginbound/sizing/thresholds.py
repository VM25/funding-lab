"""Closed-form one-day move at which the next day's variation-margin call exceeds the
same-day resources.

Same-day resources on a day with no margin flow beforehand and a flat market:

- free cash;
- uncommitted borrowing: ``availability x (cap - repo principal outstanding)``, limited by
  free Treasuries at the repo haircut;
- the standby facility: its limit less the amount drawn, limited by the free collateral
  left after the uncommitted borrowing at the facility haircuts and equity share.

Before onset the terms are normal. From onset the onset day's overnight principal not
rolled is first paid from free cash, then uncommitted borrowing at the regime's
availability, then the standby facility; the resources are what remains, with the
regime's availability and haircut. When the onset day's payment itself cannot be met the
row records the unmet amount and the resources are zero.

The call on a one-day move is first order: ``sum_k max(-delta_k, 0) x move`` for the
direction in which a netting set pays. Equity moves are in percent of the index; rate
moves are in basis points of the 5-year node. A direction in which no netting set pays
has no threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from marginbound.sizing.model import FundingScenario
from marginbound.sizing.sensitivities import FloatArray, SizingBook

PERCENT: Final = 100.0
BEFORE_ONSET: Final = "before_onset"
FROM_ONSET: Final = "from_onset"


@dataclass(frozen=True, slots=True)
class Resources:
    """Same-day resources, USD millions."""

    free_cash: float
    uncommitted: float
    standby: float

    @property
    def total(self) -> float:
        """Sum of the three resources."""
        return self.free_cash + self.uncommitted + self.standby


@dataclass(frozen=True, slots=True)
class ThresholdRow:
    """Resources and threshold moves of one configuration, regime and timing.

    Attributes:
        config: Configuration name.
        book: ``reference`` or ``right_way_control``.
        regime: Funding regime name.
        timing: ``before_onset`` or ``from_onset``.
        resources: Same-day resources.
        onset_unmet: Unmet amount of the onset day's payment; zero when it is met.
        call_per_pct_equity_rise: Call per 1% rise of the equity index.
        call_per_pct_equity_fall: Call per 1% fall of the equity index.
        call_per_bp_rate_fall: Call per 1 bp fall of the 5-year node.
        call_per_bp_rate_rise: Call per 1 bp rise of the 5-year node.
        equity_rise_pct: One-day equity rise at which the call equals the resources.
        equity_fall_pct: One-day equity fall at which the call equals the resources.
        rate_fall_bp: One-day 5-year fall at which the call equals the resources.
        rate_rise_bp: One-day 5-year rise at which the call equals the resources.
    """

    config: str
    book: str
    regime: str
    timing: str
    resources: Resources
    onset_unmet: float
    call_per_pct_equity_rise: float
    call_per_pct_equity_fall: float
    call_per_bp_rate_fall: float
    call_per_bp_rate_rise: float
    equity_rise_pct: float | None
    equity_fall_pct: float | None
    rate_fall_bp: float | None
    rate_rise_bp: float | None


def _shortest_first(book: SizingBook) -> list[int]:
    return sorted(range(book.n_treasury), key=lambda i: (book.line_node_years[i], i))


def _pledge(book: SizingBook, free: FloatArray, value: float, unit: FloatArray) -> FloatArray:
    """Free quantities left after pledging ``value`` of collateral counted at ``unit``.

    Treasuries are pledged shortest first, then equity where ``unit`` counts it.
    """
    left = free.copy()
    remaining = value
    for line in (*_shortest_first(book), book.equity_index):
        if remaining <= 0.0 or unit[line] <= 0.0:
            continue
        taken = min(left[line], remaining / unit[line])
        left[line] -= taken
        remaining -= taken * unit[line]
    return left


def _uncommitted(
    book: SizingBook, free: FloatArray, availability: float, haircut: float, principal: float
) -> tuple[float, FloatArray]:
    """Uncommitted capacity and the free quantities left after pledging for it in full."""
    unit = np.zeros(book.n_lines)
    unit[: book.n_treasury] = 1.0 - haircut
    room = availability * max(book.uncommitted_cap - principal, 0.0)
    amount = min(room, float(np.sum(free * unit)))
    return amount, _pledge(book, free, amount, unit)


def _standby_unit(book: SizingBook) -> FloatArray:
    unit = np.full(book.n_lines, 1.0 - book.standby_treasury_haircut)
    unit[book.equity_index] = 1.0 - book.standby_equity_haircut
    return unit


def _standby(book: SizingBook, free: FloatArray, drawn: float) -> float:
    """Standby capacity: room under the limit, bounded by the collateral and equity share."""
    room = max(book.standby_limit - drawn, 0.0)
    unit = _standby_unit(book)
    treasury = float(np.sum(free[: book.n_treasury] * unit[: book.n_treasury]))
    equity = float(free[book.equity_index] * unit[book.equity_index])
    share = book.standby_equity_share
    by_share = treasury / (1.0 - share) if share < 1.0 else float("inf")
    return min(room, by_share, treasury + equity)


def _calls(book: SizingBook) -> tuple[float, float, float, float]:
    delta = book.equity_delta
    rate = book.rate_delta_per_bp
    return (
        float(np.sum(np.maximum(-delta, 0.0))) / PERCENT,
        float(np.sum(np.maximum(delta, 0.0))) / PERCENT,
        float(np.sum(np.maximum(rate, 0.0))),
        float(np.sum(np.maximum(-rate, 0.0))),
    )


def _move(resources: float, call_per_unit: float) -> float | None:
    return resources / call_per_unit if call_per_unit > 0.0 else None


def _row(
    book: SizingBook, regime: str, timing: str, resources: Resources, onset_unmet: float
) -> ThresholdRow:
    rise, fall, rate_fall, rate_rise = _calls(book)
    total = resources.total
    return ThresholdRow(
        config=book.name,
        book="right_way_control" if book.right_way_control else "reference",
        regime=regime,
        timing=timing,
        resources=resources,
        onset_unmet=onset_unmet,
        call_per_pct_equity_rise=rise,
        call_per_pct_equity_fall=fall,
        call_per_bp_rate_fall=rate_fall,
        call_per_bp_rate_rise=rate_rise,
        equity_rise_pct=_move(total, rise),
        equity_fall_pct=_move(total, fall),
        rate_fall_bp=_move(total, rate_fall),
        rate_rise_bp=_move(total, rate_rise),
    )


def thresholds(book: SizingBook, scenario: FundingScenario) -> tuple[ThresholdRow, ThresholdRow]:
    """Threshold rows before onset and from onset for a funding scenario."""
    principal = book.repo_principal
    uncommitted, left = _uncommitted(book, book.free, 1.0, book.repo_haircut, principal)
    before = Resources(
        free_cash=book.opening_cash,
        uncommitted=uncommitted,
        standby=_standby(book, left, book.standby_drawn),
    )

    outflow = (1.0 - scenario.overnight_rollover_onset) * book.overnight + (
        1.0 - scenario.uncommitted_availability
    ) * book.incremental
    cash_used = min(book.opening_cash, outflow)
    rest = outflow - cash_used
    onset_haircut = scenario.repo_haircut if scenario.haircut_lag_days == 0 else book.repo_haircut
    capacity, _ = _uncommitted(
        book, book.free, scenario.uncommitted_availability, onset_haircut, principal
    )
    borrowed = min(rest, capacity)
    rest -= borrowed
    unit = np.zeros(book.n_lines)
    unit[: book.n_treasury] = 1.0 - onset_haircut
    left = _pledge(book, book.free, borrowed, unit)
    drawn = min(rest, _standby(book, left, book.standby_drawn))
    rest -= drawn
    left = _pledge(book, left, drawn, _standby_unit(book))
    if rest > 0.0:
        after = Resources(free_cash=0.0, uncommitted=0.0, standby=0.0)
    else:
        after_uncommitted, after_left = _uncommitted(
            book,
            left,
            scenario.uncommitted_availability,
            scenario.repo_haircut,
            principal - outflow + borrowed,
        )
        after = Resources(
            free_cash=book.opening_cash - cash_used,
            uncommitted=after_uncommitted,
            standby=_standby(book, after_left, book.standby_drawn + drawn),
        )
    return (
        _row(book, scenario.name, BEFORE_ONSET, before, 0.0),
        _row(book, scenario.name, FROM_ONSET, after, max(rest, 0.0)),
    )
