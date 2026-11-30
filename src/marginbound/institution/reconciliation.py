"""Reconciliation of the institutional state against its marks and identities.

Every item is recomputed independently of the entries that produced the balances:

* the ledger identity ``NAV - equity``, the free-cash identity from inception and the
  balance floors;
* each security line: its ledger balance against the valued quantity times the dirty mark
  of the market state, less the coupons paid per unit since that close;
* each netting set: the derivative receivable against ``max(V, 0)`` and the payable against
  ``max(-V, 0)``, with ``V`` revalued from the instruments;
* inventory conservation of every line across locations, non-negative quantities and sold
  flags within their pools;
* free cash non-negative;
* the attribution since the previous reconciled day against the change in NAV.

Identities hold to 1e-9 (USD millions or line units); balances and quantities may not fall
below zero by more than 1e-12. A breach raises ReconciliationBreachError naming the first
failing item; it is never absorbed. NAV at or below the configured insolvency threshold sets
the insolvency flag of the state and is not a breach.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from marginbound.institution.accounts import (
    FREE_CASH,
    OPENING_EQUITY,
    Account,
    AccountType,
    AttributionCategory,
)
from marginbound.institution.inventory import CONSERVATION_TOLERANCE, QUANTITY_TOLERANCE
from marginbound.institution.ledger import NEGATIVE_TOLERANCE
from marginbound.institution.state import STATE_TOLERANCE, InstitutionError, InstitutionState
from marginbound.instruments.context import InstrumentError, ValuationContext
from marginbound.market.state import MarketState

BALANCE_FLOOR_TOLERANCE: Final = NEGATIVE_TOLERANCE
"""Largest permitted shortfall below zero of free cash, USD millions."""


class Comparison(StrEnum):
    """How a reconciliation item compares its measured value with the expected one."""

    EQUAL = "equal"
    """``|measured - expected| <= tolerance``."""
    AT_LEAST = "at_least"
    """``measured >= expected - tolerance``."""


@dataclass(frozen=True, slots=True)
class ReconciliationItem:
    """One reconciliation test.

    Attributes:
        name: Item, for example ``securities.T5`` or ``derivative_payable.dealer_a``.
        measured: Value measured on the state.
        expected: Value recomputed independently, or the floor of an at-least test.
        tolerance: Accepted difference.
        comparison: Equality or floor test.
    """

    name: str
    measured: float
    expected: float
    tolerance: float
    comparison: Comparison = Comparison.EQUAL

    @property
    def difference(self) -> float:
        """Measured less expected."""
        return self.measured - self.expected

    @property
    def passed(self) -> bool:
        """True when the test holds; a non-finite measurement never passes."""
        if not (math.isfinite(self.measured) and math.isfinite(self.expected)):
            return False
        if self.comparison is Comparison.EQUAL:
            return abs(self.difference) <= self.tolerance
        return self.measured >= self.expected - self.tolerance


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    """Result of a reconciliation. Amounts in USD millions.

    Attributes:
        day: Day reconciled: the latest day of the market state, the ledger and the
            inventory.
        date: Calendar date of the day.
        assets: Total assets less the contra-asset.
        liabilities: Total liabilities.
        nav: Net asset value.
        items: Every test, in evaluation order.
        attribution: Profit and loss by category since the previous reconciled day.
        nav_change: NAV less NAV at the previous reconciled day (opening equity when none).
        attribution_residual: ``sum(attribution) - nav_change``.
        insolvent: True when NAV is at or below the insolvency threshold.
    """

    day: int
    date: dt.date
    assets: float
    liabilities: float
    nav: float
    items: tuple[ReconciliationItem, ...]
    attribution: Mapping[AttributionCategory, float]
    nav_change: float
    attribution_residual: float
    insolvent: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "attribution", MappingProxyType(dict(self.attribution)))

    @property
    def passed(self) -> bool:
        """True when every item passes."""
        return all(item.passed for item in self.items)

    def failures(self) -> tuple[ReconciliationItem, ...]:
        """Failing items, in evaluation order."""
        return tuple(item for item in self.items if not item.passed)

    def item(self, name: str) -> ReconciliationItem:
        """Item by name.

        Raises:
            KeyError: If no item has the name.
        """
        for item in self.items:
            if item.name == name:
                return item
        raise KeyError(name)


class ReconciliationBreachError(InstitutionError):
    """Raised when a reconciliation item fails; names the first failing item."""

    def __init__(self, report: ReconciliationReport) -> None:
        failures = report.failures()
        first = failures[0]
        super().__init__(
            f"reconciliation breach on day {report.day} at {first.name}: measured "
            f"{first.measured:.15g}, expected {first.expected:.15g} "
            f"({first.comparison}, tolerance {first.tolerance:.1e}); "
            f"{len(failures)} failing item(s)"
        )
        self.item = first.name
        self.report = report


class MarkMismatchError(InstitutionError):
    """Raised when reconciliation is asked for a market state other than the last valued."""


class MarkValuationError(InstitutionError):
    """Raised when an instrument cannot be valued at the state's last mark.

    The market state passed is the last valued one, but the valuation context it implies
    cannot value every instrument, for example because an overnight fixing a started swap
    period compounds over is missing, or a note has paid out.
    """


def _reconciled_day(state: InstitutionState, market_state: MarketState) -> int:
    days = [market_state.day]
    ledger, inventory = state.ledger, state.inventory
    if ledger.entry_count:
        days.append(ledger.entries_from(ledger.entry_count - 1)[0].day)
    if inventory.record_count:
        days.append(inventory.records_from(inventory.record_count - 1)[0].day)
    return max(days)


def _ledger_items(state: InstitutionState) -> list[ReconciliationItem]:
    ledger = state.ledger
    reconciliation = ledger.reconcile()
    identity = ledger.cash_identity()
    negatives = ledger.negative_balances()
    lowest = min((balance for _, balance in negatives), default=0.0)
    return [
        ReconciliationItem(
            "ledger.identity", reconciliation.nav, reconciliation.equity, STATE_TOLERANCE
        ),
        ReconciliationItem("ledger.free_cash_identity", identity.residual, 0.0, STATE_TOLERANCE),
        ReconciliationItem(
            "ledger.balance_floors", lowest, 0.0, NEGATIVE_TOLERANCE, Comparison.AT_LEAST
        ),
    ]


def _security_items(state: InstitutionState, context: ValuationContext) -> list[ReconciliationItem]:
    items: list[ReconciliationItem] = []
    for line in state.portfolio.line_ids:
        mark = state.line_mark(line)
        unit = state.portfolio.unit_value(line, context) - mark.coupons_per_unit
        expected = state.inventory.valued(line) * unit
        measured = state.ledger.balance(Account(AccountType.SECURITIES, line))
        items.append(ReconciliationItem(f"securities.{line}", measured, expected, STATE_TOLERANCE))
    return items


def _derivative_items(
    state: InstitutionState, context: ValuationContext
) -> list[ReconciliationItem]:
    items: list[ReconciliationItem] = []
    for dealer in state.portfolio.netting_sets:
        value = state.portfolio.netting_set_value(dealer, context)
        receivable = state.ledger.balance(Account(AccountType.DERIVATIVE_RECEIVABLE, dealer))
        payable = state.ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer))
        items.extend(
            (
                ReconciliationItem(
                    f"derivative_receivable.{dealer}", receivable, max(value, 0.0), STATE_TOLERANCE
                ),
                ReconciliationItem(
                    f"derivative_payable.{dealer}", payable, max(-value, 0.0), STATE_TOLERANCE
                ),
            )
        )
    return items


def _inventory_items(state: InstitutionState) -> list[ReconciliationItem]:
    check = state.inventory.check()
    items = [
        ReconciliationItem(f"inventory.conservation.{line}", gap, 0.0, CONSERVATION_TOLERANCE)
        for line, gap in check.conservation_gaps.items()
    ]
    lowest = min((quantity for *_, quantity in check.negative), default=0.0)
    excess = max((over for *_, over in check.flag_excess), default=0.0)
    items.append(
        ReconciliationItem(
            "inventory.non_negative", lowest, 0.0, QUANTITY_TOLERANCE, Comparison.AT_LEAST
        )
    )
    items.append(
        ReconciliationItem(
            "inventory.sold_flags_within_pools",
            -excess,
            0.0,
            QUANTITY_TOLERANCE,
            Comparison.AT_LEAST,
        )
    )
    return items


def _attribution(
    state: InstitutionState, day: int, nav: float
) -> tuple[dict[AttributionCategory, float], float]:
    history = state.nav_history()
    earlier = [d for d in history if d < day]
    if earlier:
        base_day = max(earlier)
        base_nav = history[base_day]
    else:
        base_day = -1
        base_nav = state.ledger.balance(OPENING_EQUITY)
    parts: dict[AttributionCategory, list[float]] = {c: [] for c in AttributionCategory}
    for d in range(base_day + 1, day + 1):
        for category, amount in state.ledger.attribution(d).items():
            parts[category].append(amount)
    totals = {category: math.fsum(values) for category, values in parts.items()}
    return totals, nav - base_nav


def reconcile(state: InstitutionState, market_state: MarketState) -> ReconciliationReport:
    """Reconcile the state against the market state of its last valuation.

    The day reconciled is the latest day of the market state, the last ledger entry and the
    last inventory operation. On success the reconciled NAV and the insolvency test are
    recorded on the state.

    Raises:
        MarkMismatchError: If ``market_state`` is not the state's last valued market state.
        MarkValuationError: If an instrument cannot be valued at that market state with the
            fixings recorded on the state.
        ReconciliationBreachError: If any item fails; the error names the first failing
            item and carries the full report. Nothing is recorded on the state.
    """
    if market_state != state.market_state:
        raise MarkMismatchError(
            f"reconciliation needs the last valued market state "
            f"({state.market_state.date.isoformat()}), got {market_state.date.isoformat()}"
        )
    context = state.context()
    day = _reconciled_day(state, market_state)
    ledger = state.ledger
    nav = ledger.nav()
    try:
        security_items = _security_items(state, context)
        derivative_items = _derivative_items(state, context)
    except InstrumentError as error:
        raise MarkValuationError(f"instruments cannot be valued at the mark: {error}") from error
    attribution, nav_change = _attribution(state, day, nav)
    residual = math.fsum(attribution.values()) - nav_change
    items = [
        *_ledger_items(state),
        *security_items,
        *derivative_items,
        *_inventory_items(state),
        ReconciliationItem(
            "free_cash.non_negative",
            ledger.balance(FREE_CASH),
            0.0,
            BALANCE_FLOOR_TOLERANCE,
            Comparison.AT_LEAST,
        ),
        ReconciliationItem("attribution.residual", residual, 0.0, STATE_TOLERANCE),
    ]
    insolvent = nav <= state.configuration.failure.insolvency_nav_threshold
    report = ReconciliationReport(
        day=day,
        date=state.grid.date_of(day),
        assets=ledger.total_assets(),
        liabilities=ledger.total_liabilities(),
        nav=nav,
        items=tuple(items),
        attribution=attribution,
        nav_change=nav_change,
        attribution_residual=residual,
        insolvent=insolvent,
    )
    if not report.passed:
        raise ReconciliationBreachError(report)
    state.record_reconciliation(day, nav, insolvent)
    return report
