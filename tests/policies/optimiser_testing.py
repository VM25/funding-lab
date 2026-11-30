"""Hand-constructible planning inputs for the tests of the rolling-horizon program.

Reference state (``reference_inputs``): decision on day 2 (2026-01-05), five planning days
(days 2 to 6; calendar days to the next business day 1, 1, 1, 1, 3). Every note is priced
at 1.00 per unit and the equity at 100 per index unit; zero rates, so no interest or fee
accrues; normal liquidation costs (Treasuries 0.015%, equity 0.075%); no daily sale limit.

Quantities, line units (free; repo pool; standby pool; custodian A; custodian B):

* T2: 23.00; 0; 1.00; 3.75; 2.25
* T5: 15.00; 25.00; 0; 0; 0
* T10: 0; 20.00; 0; 0; 0
* EQ (index units): 0.40; 0; 0; 0; 0

Haircuts: repo 5% on every Treasury; standby 7% on Treasuries and 25% on equity, equity at
most half of the amount drawn; independent amount 2% on T2 and 4% on T5 and T10. Amount
secured: repo 40.00 (overnight 16.00 and two term tranches of 12.00, all rolled over the
plan), nothing drawn on the standby facility, independent amounts 3.60 (dealer A) and 2.10
(dealer B). Surpluses with no action: repo 2.75, standby 0.93, dealer A 0.075, dealer B
0.105; nothing is called. Free cash 10.00; one obligation, variation margin of 1.00 to
dealer A at today's cash deadline. Lender cap 60.00 with 20.00 of uncommitted capacity
today; standby limit 5.00, nothing drawn.

From this state each conversion can be proposed alone: a sale of a free security; a draw
against a free security (uncommitted borrowing against free Treasuries, or a standby draw
against free Treasuries or equity); a pledge with no draw; a substitution of repo
collateral. The ``with_*`` helpers return perturbed copies.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Final

from marginbound.institution.inventory import REPO_POOL, STANDBY_POOL, Location, custodian
from marginbound.policies.plantypes import (
    WINDOW_CLASSES,
    CouponFlow,
    InflowPosition,
    KnownInflow,
    KnownObligation,
    PlanningInputs,
)
from marginbound.simulation.obligations import ObligationKind

__all__ = [
    "CUSTODIAN_A",
    "CUSTODIAN_B",
    "DEALER_A",
    "DEALER_B",
    "EQUITY",
    "LENDER",
    "LOCATIONS",
    "REFERENCE_DAY",
    "SECURITIES",
    "TREASURIES",
    "reference_inputs",
    "replaced",
    "truncated",
    "with_called_deficit",
    "with_costs",
    "with_coupon",
    "with_equity_limit",
    "with_free",
    "with_haircut",
    "with_inflow",
    "with_margin",
    "with_obligation",
    "with_pledged",
    "with_price",
    "with_requirement",
]

DEALER_A: Final = "dealer_a"
DEALER_B: Final = "dealer_b"
LENDER: Final = "lender"
CUSTODIAN_A: Final = custodian(DEALER_A)
CUSTODIAN_B: Final = custodian(DEALER_B)
TREASURIES: Final = ("T2", "T5", "T10")
EQUITY: Final = "EQ"
SECURITIES: Final = (*TREASURIES, EQUITY)
LOCATIONS: Final = (REPO_POOL, STANDBY_POOL, CUSTODIAN_A, CUSTODIAN_B)
REFERENCE_DAY: Final = 2

_TREASURY_COST: Final = 0.00015
_EQUITY_COST: Final = 0.00075
_IA_HAIRCUTS: Final = {"T2": 0.02, "T5": 0.04, "T10": 0.04}


def _haircut(line: str, location: Location) -> float:
    if location == REPO_POOL:
        return 1.0 if line == EQUITY else 0.05
    if location == STANDBY_POOL:
        return 0.25 if line == EQUITY else 0.07
    return 1.0 if line == EQUITY else _IA_HAIRCUTS[line]


def reference_inputs() -> PlanningInputs:
    """The reference state of the module docstring."""
    n = 5
    prices = (1.0, 1.0, 1.0, 100.0)
    costs = (_TREASURY_COST, _TREASURY_COST, _TREASURY_COST, _EQUITY_COST)
    zeros = tuple(0.0 for _ in range(n))
    return PlanningInputs(
        day=REFERENCE_DAY,
        days=tuple(range(REFERENCE_DAY, REFERENCE_DAY + n)),
        calendar_days=(1, 1, 1, 1, 3),
        securities=SECURITIES,
        equity_line=EQUITY,
        locations=LOCATIONS,
        prices=prices,
        haircuts=tuple(
            tuple(tuple(_haircut(line, loc) for _ in range(n)) for loc in LOCATIONS)
            for line in SECURITIES
        ),
        eligible=tuple(
            tuple(_haircut(line, loc) < 1.0 for loc in LOCATIONS) for line in SECURITIES
        ),
        cash_valuation=(1.0, 1.0, 1.0, 1.0),
        equity_max_share=0.5,
        free_quantity=(23.0, 15.0, 0.0, 0.40),
        pledged_quantity=(
            (0.0, 1.0, 3.75, 2.25),
            (25.0, 0.0, 0.0, 0.0),
            (20.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
        ),
        becoming_free=tuple(zeros for _ in SECURITIES),
        release_lag=1,
        secured_requirement=(
            tuple(40.0 for _ in range(n)),
            zeros,
            tuple(3.60 for _ in range(n)),
            tuple(2.10 for _ in range(n)),
        ),
        cash_collateral=(0.0, 0.0, 0.0, 0.0),
        call_threshold=(0.10, 0.10, 0.10, 0.10),
        called=(False, False, False, False),
        existing_incremental=0.0,
        existing_standby=0.0,
        rollover=tuple(1.0 for _ in range(n)),
        availability=tuple(1.0 for _ in range(n)),
        overnight_principal=tuple(16.0 for _ in range(n)),
        tranche_principal_at_decision=tuple(40.0 for _ in range(n)),
        lender_cap=60.0,
        incremental_capacity_today=20.0,
        standby_in_force=True,
        standby_available=5.0,
        liquidation_cost=costs,
        sale_proceeds=tuple(
            tuple(p * (1.0 - c) for _ in range(n)) for p, c in zip(prices, costs, strict=True)
        ),
        unwind_proceeds=(
            *(
                tuple(p * (1.0 - c) for _ in range(n))
                for p, c in zip(prices[:-1], costs[:-1], strict=True)
            ),
            zeros,
        ),
        sale_cost=tuple(tuple(p * c for _ in range(n)) for p, c in zip(prices, costs, strict=True)),
        equity_sale_room_today=None,
        equity_daily_limit=None,
        unwind_allowed=True,
        substitution_allowed=True,
        unwind_due_classes=frozenset(WINDOW_CLASSES),
        obligations=(KnownObligation(ObligationKind.VARIATION_MARGIN, 0, 1.0, DEALER_A),),
        inflows=(),
        coupons=(),
        margin_outflow=zeros,
        margin_quantile=0.95,
        netting_credit=zeros,
        incremental_interest=zeros,
        standby_interest=zeros,
        commitment_fee_accrual=zeros,
        commitment_fee_reduction=tuple(zeros for _ in range(n)),
        opening_free_cash=10.0,
    )


def replaced(inputs: PlanningInputs, **changes: object) -> PlanningInputs:
    """A copy with the given fields replaced (validated again)."""
    return dataclasses.replace(inputs, **changes)  # type: ignore[arg-type]


def _set_vector(values: Sequence[float], k: int, value: float) -> tuple[float, ...]:
    items = list(values)
    items[k] = value
    return tuple(items)


def with_obligation(
    inputs: PlanningInputs,
    kind: ObligationKind,
    day: int,
    amount: float,
    counterparty: str = LENDER,
) -> PlanningInputs:
    """A copy with one more known obligation."""
    obligation = KnownObligation(kind, day, amount, counterparty)
    return replaced(inputs, obligations=(*inputs.obligations, obligation))


def with_inflow(
    inputs: PlanningInputs,
    position: InflowPosition,
    day: int,
    amount: float,
    source: str = "sale_settlement",
) -> PlanningInputs:
    """A copy with one more known inflow."""
    return replaced(inputs, inflows=(*inputs.inflows, KnownInflow(position, day, amount, source)))


def with_coupon(
    inputs: PlanningInputs,
    line: str,
    day: int,
    per_unit: float,
    forgone_through: int = -1,
) -> PlanningInputs:
    """A copy with a coupon paid on ``day`` on every unit held at the decision."""
    i = inputs.security_index(line)
    held = inputs.free_quantity[i] + sum(inputs.pledged_quantity[i])
    coupon = CouponFlow(line, day, per_unit, held, forgone_through)
    return replaced(inputs, coupons=(*inputs.coupons, coupon))


def with_free(inputs: PlanningInputs, line: str, quantity: float) -> PlanningInputs:
    """A copy with the free quantity of a line replaced."""
    i = inputs.security_index(line)
    return replaced(inputs, free_quantity=_set_vector(inputs.free_quantity, i, quantity))


def with_pledged(
    inputs: PlanningInputs, line: str, location: Location, quantity: float
) -> PlanningInputs:
    """A copy with the quantity of a line pledged at a location replaced."""
    i, j = inputs.security_index(line), inputs.location_index(location)
    rows = [list(row) for row in inputs.pledged_quantity]
    rows[i][j] = quantity
    return replaced(inputs, pledged_quantity=tuple(tuple(row) for row in rows))


def with_requirement(
    inputs: PlanningInputs, location: Location, amount: float, from_day: int = 0
) -> PlanningInputs:
    """A copy with the amount secured at a location set from ``from_day`` on."""
    j = inputs.location_index(location)
    rows = [list(row) for row in inputs.secured_requirement]
    for h in range(from_day, inputs.n):
        rows[j][h] = amount
    return replaced(inputs, secured_requirement=tuple(tuple(row) for row in rows))


def with_called_deficit(
    inputs: PlanningInputs, location: Location, deficit: float, *, called: bool = True
) -> PlanningInputs:
    """A copy with a day-0 deficit of exactly ``deficit`` at a location (the amount secured
    raised to make it), called or not."""
    j = inputs.location_index(location)
    surplus = inputs.existing_surplus(location, 0)
    rows = [list(row) for row in inputs.secured_requirement]
    rows[j][0] = rows[j][0] + surplus + deficit
    flags = list(inputs.called)
    flags[j] = called
    return replaced(
        inputs,
        secured_requirement=tuple(tuple(row) for row in rows),
        called=tuple(flags),
    )


def with_haircut(
    inputs: PlanningInputs, line: str, location: Location, haircut: float, from_day: int = 0
) -> PlanningInputs:
    """A copy with the haircut of a line at a location set from ``from_day`` on."""
    i, j = inputs.security_index(line), inputs.location_index(location)
    grid = [[list(per_day) for per_day in per_line] for per_line in inputs.haircuts]
    for h in range(from_day, inputs.n):
        grid[i][j][h] = haircut
    return replaced(
        inputs, haircuts=tuple(tuple(tuple(per_day) for per_day in per_line) for per_line in grid)
    )


def _priced(
    inputs: PlanningInputs, prices: tuple[float, ...], costs: tuple[float, ...]
) -> PlanningInputs:
    n = inputs.n
    proceeds = tuple(
        tuple(p * (1.0 - c) for _ in range(n)) for p, c in zip(prices, costs, strict=True)
    )
    return replaced(
        inputs,
        prices=prices,
        liquidation_cost=costs,
        sale_proceeds=proceeds,
        unwind_proceeds=(*proceeds[:-1], tuple(0.0 for _ in range(n))),
        sale_cost=tuple(tuple(p * c for _ in range(n)) for p, c in zip(prices, costs, strict=True)),
    )


def with_costs(inputs: PlanningInputs, treasury: float, equity: float) -> PlanningInputs:
    """A copy with the liquidation costs in force replaced and the sale proceeds and costs
    recomputed at the last close."""
    costs = (*(treasury for _ in inputs.treasuries), equity)
    return _priced(inputs, inputs.prices, costs)


def with_price(inputs: PlanningInputs, line: str, price: float) -> PlanningInputs:
    """A copy with the price of a line replaced and its sale proceeds and costs
    recomputed."""
    i = inputs.security_index(line)
    return _priced(inputs, _set_vector(inputs.prices, i, price), inputs.liquidation_cost)


def with_equity_limit(inputs: PlanningInputs, room_today: float, daily: float) -> PlanningInputs:
    """A copy with a daily equity sale limit in force."""
    return replaced(inputs, equity_sale_room_today=room_today, equity_daily_limit=daily)


def with_margin(inputs: PlanningInputs, outflows: Sequence[float]) -> PlanningInputs:
    """A copy with the margin forecast replaced (the day-0 entry must be zero)."""
    return replaced(inputs, margin_outflow=tuple(outflows))


def truncated(inputs: PlanningInputs, n: int) -> PlanningInputs:
    """A copy of the first ``n`` planning days, as at a decision ``n - 1`` days before the
    horizon."""

    def cut(values: Sequence[float]) -> tuple[float, ...]:
        return tuple(values)[:n]

    def cut_rows(rows: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
        return tuple(cut(row) for row in rows)

    return replaced(
        inputs,
        days=inputs.days[:n],
        calendar_days=inputs.calendar_days[:n],
        haircuts=tuple(cut_rows(per_line) for per_line in inputs.haircuts),
        becoming_free=cut_rows(inputs.becoming_free),
        secured_requirement=cut_rows(inputs.secured_requirement),
        rollover=cut(inputs.rollover),
        availability=cut(inputs.availability),
        overnight_principal=cut(inputs.overnight_principal),
        tranche_principal_at_decision=cut(inputs.tranche_principal_at_decision),
        sale_proceeds=cut_rows(inputs.sale_proceeds),
        unwind_proceeds=cut_rows(inputs.unwind_proceeds),
        sale_cost=cut_rows(inputs.sale_cost),
        obligations=tuple(o for o in inputs.obligations if o.day < n),
        inflows=tuple(i for i in inputs.inflows if i.day < n),
        coupons=tuple(c for c in inputs.coupons if c.day < n),
        margin_outflow=cut(inputs.margin_outflow),
        netting_credit=cut(inputs.netting_credit),
        incremental_interest=cut(inputs.incremental_interest),
        standby_interest=cut(inputs.standby_interest),
        commitment_fee_accrual=cut(inputs.commitment_fee_accrual),
        commitment_fee_reduction=tuple(cut(row) for row in inputs.commitment_fee_reduction[:n]),
    )
