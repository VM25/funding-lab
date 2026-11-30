"""Formulation of the rolling-horizon funding program.

``build_program`` turns ``PlanningInputs`` and the day-0 coverage modes into the linear
program solved by the lexicographic sequence of stages: the weighted unmet amounts of each
planning day in turn, the terminal liquidity buffer, the funding, fee and liquidation cost,
and the tie-break on the day-0 action variables. Variables, constraints and stage
objectives follow the declared names and order of ``plantypes``.

What the program decides, per planning day ``h``: pledges of free securities to each
location, the quantity held there, the free quantity, sales of free securities, unwinds and
substitutions of repo-pool Treasuries, cash delivered against a coverage deficit, new
uncommitted borrowing and new standby draws (with the balances they create), the equity
value counted in the standby pool, free cash after the securities window and after the
cash deadline, and the unmet amount of every cash obligation class and coverage
requirement. Voluntary prepayment and discretionary release of collateral are not
variables: they follow the post-decision rules common to every policy.

Event order within a planning day. Unwind and sale proceeds of the day before, coupons,
new borrowing and draws arrive at the securities window, where the secured-funding
payments are made (``window_cash``). The cash part of coverage deficits, variation margin
(the notified calls on day 0, the margin forecast after), close-out amounts, collateral
interest and the commitment fee are paid at the cash deadline (``deadline_payments``), and
receipts of the deadline are usable from the next day (``deadline_cash``). With same-cutoff
netting, dealer receipts of the deadline may fund the payments to dealers made at that
deadline, never the cash part of a coverage deficit or the commitment fee
(``deadline_own_cash``).

Coverage. At every location and day the collateral counted, at the day's haircuts, covers
the amount secured: the requirement given as data plus the incremental balance at the repo
pool and the standby balance at the standby pool. The only slack is the unmet part of a
coverage requirement, bounded by the deficit with no new action, so an existing deficit can
never grow. On day 0 that bound is exact. On a later day the plan's earlier actions change
the collateral counted while the bound does not, so on every such day with a deficit with
no new action the day's new borrowing or draw, and the units unwound the day before, are
covered by the collateral delivered that day (``new_funding``, with equity counted at most
its share of a draw); otherwise the plan could cure a deficit, borrow against the cure and
record the deficit again as unmet. At every feasible point new borrowing is therefore
covered by new collateral delivered with it or, where there is no deficit, by an existing
surplus.

Terminal buffer. Free securities that a sale on the last day but one could still turn into
cash within the plan count at that sale's net proceeds (``buffer_unit_value``): ``p (1 -
c)`` at the last close and today's liquidation cost, ex-coupon where a coupon paid within
the plan is already counted as cash.

Feasibility. Every program built here is feasible: taking no action, holding every
existing position, rolling balances at the availability fractions and leaving every
amount due unmet satisfies every row, except that a location to be cured
pledges free eligible Treasuries worth its deficit plus the cushion. ``build_program``
refuses inputs for which that point does not exist (a cure set the free Treasuries cannot
cover jointly, standby principal repaid beyond the amount drawn, or incremental borrowing
above the lender cap), so an infeasible solve is always a modelling or solver error.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Final

from marginbound.institution.inventory import REPO_POOL, STANDBY_POOL, Location
from marginbound.policies.plantypes import (
    COST_STAGE,
    CUSHION,
    DEADLINE_CLASSES,
    DRAW_LOCATIONS,
    LIQUIDITY_BUFFER_STAGE,
    TIE_BREAK_STAGE,
    UNMET_CAP_CLASSES,
    UNMET_CLASSES,
    WINDOW_CLASSES,
    DayZeroCoverage,
    InflowPosition,
    LinearProgram,
    ObjectiveSense,
    PlanningInputError,
    PlanningInputs,
    ProgramBuilder,
    ProgramError,
    RowSense,
    borrow_capacity_row,
    borrow_name,
    buffer_end_row,
    buffer_sale_limit_row,
    buffer_sellable_row,
    buffer_units_name,
    cash_deadline_name,
    cash_delivered_name,
    cash_window_name,
    constraint_names,
    cover_unmet_bound,
    coverage_class,
    coverage_rhs,
    coverage_row,
    day_zero_action_names,
    day_zero_blocked,
    day_zero_modes,
    deadline_cash_row,
    deadline_own_cash_row,
    deadline_payments_row,
    draw_name,
    equity_counted_name,
    equity_share_row,
    equity_value_row,
    free_name,
    held_name,
    incremental_balance_name,
    incremental_roll_row,
    inventory_row,
    location_row,
    new_funding_locations,
    new_funding_row,
    new_funding_share_imposed,
    new_funding_share_row,
    pledge_name,
    sell_name,
    standby_balance_name,
    standby_limit_row,
    standby_roll_row,
    substitute_in_name,
    substitute_out_name,
    substitution_row,
    tie_break_weights,
    unmet_cap_row,
    unmet_cover_name,
    unmet_name,
    unmet_stage,
    unmet_weight,
    unwind_acceptance_parts,
    unwind_acceptance_row,
    unwind_application_row,
    unwind_name,
    unwind_source_row,
    variable_names,
    window_cash_row,
)
from marginbound.simulation.obligations import ObligationKind

__all__ = [
    "FEASIBILITY_SLACK",
    "buffer_unit_value",
    "build_program",
    "due_amount",
    "jointly_curable",
]

NETTED: Final = frozenset(
    {
        ObligationKind.VARIATION_MARGIN,
        ObligationKind.CLOSE_OUT,
        ObligationKind.COLLATERAL_INTEREST,
    }
)
"""Cash-deadline classes owed to a dealer, which same-cutoff netting lets dealer receipts
fund; the other payments of the cash deadline are made from free cash alone."""

FEASIBILITY_SLACK: Final = 1e-9
"""Largest excess, USD millions, of standby principal repaid over the amount drawn, or of
incremental principal over the room under the lender cap, accepted as rounding in the
planning inputs; well inside the solver's feasibility tolerance."""

type Term = tuple[str, float]


def due_amount(inputs: PlanningInputs, kind: ObligationKind, h: int) -> float:
    """Known amount of a class due on planning day ``h`` as the program carries it: the
    known obligations of the class, raised by ``CUSHION`` on day 0 when positive.

    Raises:
        ProgramError: If the class has no unmet variable.
    """
    if kind not in UNMET_CLASSES:
        raise ProgramError(f"{kind} is not a cash class of the program")
    amount = inputs.obligation_amount(kind, h)
    if h == 0 and amount > 0.0:
        return amount + CUSHION
    return amount


def buffer_unit_value(inputs: PlanningInputs, i: int) -> float:
    """Value of one unit of line ``i`` in the terminal liquidity buffer: its net sale
    proceeds ``p (1 - c)`` at the last close and the liquidation cost in force today, for a
    sale that settles within the plan, that is decided on planning day ``n - 2``
    (``sale_proceeds[i][n - 2]``).

    The proceeds exclude coupons the seller retains. A coupon paid within the plan on a
    unit still held is already counted as cash in the securities window of its day, so the
    unit is valued ex-coupon and is not counted twice; the value is then ``(p - C)(1 - c)``
    and the stage-2 effect of a sale settling within the plan is at most ``c C`` per unit.
    With no coupon in the plan it is ``p (1 - c)`` exactly. For a one-day plan no security
    counts in the buffer and the value is ``p (1 - c)``.
    """
    if inputs.n >= 2:
        return inputs.sale_proceeds[i][inputs.n - 2]
    return inputs.prices[i] * (1.0 - inputs.liquidation_cost[i])


def jointly_curable(inputs: PlanningInputs, locations: Iterable[Location]) -> bool:
    """Whether free eligible Treasuries can cure today's deficit at every one of the
    locations at once, each with the cushion: value after haircut at least the deficit
    plus ``CUSHION`` at each location, every unit pledged to at most one of them.

    For one location this is ``PlanningInputs.curable``. For the two draw locations the
    largest value left for the second once the first is cured is found exactly by pledging
    to the first the lines with the highest ratio of value there to value at the second.

    Raises:
        PlanningInputError: If a location is not a draw location of the plan.
    """
    chosen = frozenset(locations)
    for location in chosen:
        if location not in DRAW_LOCATIONS or not inputs.has_location(location):
            raise PlanningInputError(f"{location.label()} is not a draw location of the plan")
    ordered = [loc for loc in inputs.locations if loc in chosen]
    if not ordered:
        return True
    if len(ordered) == 1:
        return inputs.curable(ordered[0])
    first, second = ordered
    a, b = inputs.location_index(first), inputs.location_index(second)
    need_first = inputs.topup_bound(first, 0) + CUSHION
    need_second = inputs.topup_bound(second, 0) + CUSHION
    lines: list[tuple[float, float, float]] = []
    for i in range(len(inputs.treasuries)):
        quantity = inputs.free_quantity[i]
        if quantity <= 0.0:
            continue
        value_first = _unit_value(inputs, i, a, 0)
        value_second = _unit_value(inputs, i, b, 0)
        if value_first > 0.0 or value_second > 0.0:
            lines.append((quantity, value_first, value_second))
    if math.fsum(q * v for q, v, _ in lines) < need_first:
        return False
    lines.sort(key=lambda line: -math.inf if line[2] == 0.0 else -line[1] / line[2])
    remaining = need_first
    left_for_second: list[float] = []
    for quantity, value_first, value_second in lines:
        left = quantity
        if remaining > 0.0 and value_first > 0.0:
            used = min(quantity, remaining / value_first)
            remaining -= used * value_first
            left = quantity - used
        left_for_second.append(left * value_second)
    return math.fsum(left_for_second) >= need_second


def build_program(
    inputs: PlanningInputs, modes: Mapping[Location, DayZeroCoverage] | None = None
) -> LinearProgram:
    """The rolling-horizon program of ``inputs`` with the given day-0 coverage modes
    (``day_zero_modes(inputs)`` when none are given).

    Raises:
        PlanningInputError: If the modes are not those of ``day_zero_modes`` for a set of
            cure candidates, if the locations to cure cannot be cured jointly, or if the
            inputs break a contractual invariant the program relies on for feasibility.
        ProgramError: If the program built does not have the declared names and order.
    """
    checked = day_zero_modes(inputs) if modes is None else _checked_modes(inputs, modes)
    _check_feasible(inputs, checked)
    program = _Formulation(inputs, checked).build()
    if program.variable_names != variable_names(inputs):
        raise ProgramError("variables are not in the declared order")
    if program.constraint_names != constraint_names(inputs):
        raise ProgramError("constraints are not in the declared order")
    return program


# Checks ---------------------------------------------------------------------------------


def _checked_modes(
    inputs: PlanningInputs, modes: Mapping[Location, DayZeroCoverage]
) -> Mapping[Location, DayZeroCoverage]:
    if set(modes) != set(inputs.locations):
        raise PlanningInputError("day-0 modes are given for exactly the locations of the plan")
    cure = [loc for loc in inputs.locations if modes[loc] is DayZeroCoverage.CURE]
    expected = day_zero_modes(inputs, cure)
    for location in inputs.locations:
        if modes[location] is not expected[location]:
            raise PlanningInputError(
                f"day-0 mode {modes[location]} at {location.label()} does not match the "
                f"inputs ({expected[location]})"
            )
    return expected


def _check_feasible(inputs: PlanningInputs, modes: Mapping[Location, DayZeroCoverage]) -> None:
    cure = [loc for loc in inputs.locations if modes[loc] is DayZeroCoverage.CURE]
    if cure and not jointly_curable(inputs, cure):
        raise PlanningInputError(
            "free eligible Treasuries cannot cure the deficits of "
            + " and ".join(loc.label() for loc in cure)
            + " together"
        )
    repaid = math.fsum(inputs.standby_repaid(h) for h in range(inputs.n))
    if repaid > inputs.existing_standby + FEASIBILITY_SLACK:
        raise PlanningInputError(
            f"standby principal repaid in the plan ({repaid!r}) exceeds the amount drawn "
            f"({inputs.existing_standby!r})"
        )
    for h in range(1, inputs.n):
        kappa = inputs.availability[h]
        room = max(inputs.lender_cap - inputs.tranche_principal_at_decision[h], 0.0)
        if kappa * inputs.incremental_runoff(h - 1) > kappa * room + FEASIBILITY_SLACK:
            raise PlanningInputError(
                f"incremental principal rolled on planning day {h} exceeds the room under "
                "the lender cap"
            )


def _unit_value(inputs: PlanningInputs, i: int, j: int, h: int) -> float:
    if not inputs.eligible[i][j]:
        return 0.0
    return inputs.prices[i] * (1.0 - inputs.haircuts[i][j][h])


# Formulation ----------------------------------------------------------------------------


class _Formulation:
    """Builds the program in declared order; one instance per program."""

    def __init__(self, inputs: PlanningInputs, modes: Mapping[Location, DayZeroCoverage]):
        self.inputs = inputs
        self.modes = modes
        self.n = inputs.n
        self.securities = inputs.securities
        self.treasury_count = len(inputs.treasuries)
        self.equity = len(inputs.securities) - 1
        self.locations = inputs.locations
        self.repo = inputs.location_index(REPO_POOL) if inputs.has_location(REPO_POOL) else None
        self.standby = (
            inputs.location_index(STANDBY_POOL) if inputs.has_location(STANDBY_POOL) else None
        )
        self.builder = ProgramBuilder()

    def build(self) -> LinearProgram:
        self._variables()
        for h in range(self.n):
            self._day_rows(h)
        self._buffer_rows()
        self._objectives()
        return self.builder.build()

    # Data -------------------------------------------------------------------------------

    def _due(self, kind: ObligationKind, h: int) -> float:
        return due_amount(self.inputs, kind, h)

    def _rolled_out(self, h: int) -> float:
        """Incremental principal not rolled on day ``h`` plus interest, per USD million
        outstanding after day ``h - 1``."""
        return 1.0 - self.inputs.availability[h] + self.inputs.incremental_interest[h - 1]

    def _value(self, i: int, j: int, h: int) -> float:
        return _unit_value(self.inputs, i, j, h)

    def _counts_securities(self, i: int, j: int) -> bool:
        """Whether line ``i`` counts directly in the coverage of location ``j``: eligible
        there, the equity line in the standby pool excepted (counted through
        ``equity_counted``)."""
        return self.inputs.eligible[i][j] and not (i == self.equity and j == self.standby)

    # Variables --------------------------------------------------------------------------

    def _upper_bounds(self) -> dict[str, float]:
        inputs, n = self.inputs, self.n
        upper: dict[str, float] = {}
        for h in range(n):
            for i, line in enumerate(self.securities):
                for j, location in enumerate(self.locations):
                    if not inputs.eligible[i][j]:
                        upper[pledge_name(line, location, h)] = 0.0
            sale_bound = inputs.equity_sale_bound(h)
            if sale_bound is not None:
                upper[sell_name(inputs.equity_line, h)] = sale_bound
            for line in inputs.treasuries:
                if not inputs.unwind_allowed or self.repo is None or h == n - 1:
                    upper[unwind_name(line, h)] = 0.0
                if not inputs.substitution_allowed or self.repo is None:
                    upper[substitute_in_name(line, h)] = 0.0
                    upper[substitute_out_name(line, h)] = 0.0
            if self.repo is None:
                upper[borrow_name(h)] = 0.0
            elif h == 0:
                upper[borrow_name(h)] = max(inputs.incremental_capacity_today - CUSHION, 0.0)
            if not inputs.standby_in_force or self.standby is None:
                upper[draw_name(h)] = 0.0
            elif h == 0:
                upper[draw_name(h)] = max(inputs.standby_available - CUSHION, 0.0)
            for kind in UNMET_CLASSES:
                if h == 0 or kind not in UNMET_CAP_CLASSES:
                    bound = self._due(kind, h)
                    if kind is ObligationKind.VARIATION_MARGIN:
                        bound += inputs.margin_outflow[h]
                    upper[unmet_name(kind, h)] = bound
            for location in self.locations:
                upper[unmet_cover_name(location, h)] = cover_unmet_bound(
                    inputs, location, h, self.modes[location]
                )
        if n == 1:
            for line in self.securities:
                upper[buffer_units_name(line)] = 0.0
        for name in day_zero_blocked(inputs, self.modes):
            upper[name] = 0.0
        return upper

    def _variables(self) -> None:
        upper = self._upper_bounds()
        for name in variable_names(self.inputs):
            self.builder.add_variable(name, 0.0, upper.get(name, math.inf))

    # Rows of one day --------------------------------------------------------------------

    def _add(self, name: str, terms: Iterable[Term], sense: RowSense, rhs: float) -> None:
        self.builder.add_constraint(name, terms, sense, rhs)

    def _day_rows(self, h: int) -> None:
        self._location_rows(h)
        self._inventory_rows(h)
        self._unwind_source_rows(h)
        self._substitution_row(h)
        self._equity_rows(h)
        self._balance_rows(h)
        if h >= 1:
            self._limit_rows(h)
        for j, location in enumerate(self.locations):
            self._coverage_row(j, location, h)
        for location in new_funding_locations(self.inputs, h):
            self._new_funding_row(location, h)
        if h == 0:
            self._unwind_acceptance_rows()
        self._cash_rows(h)
        if h >= 1:
            self._unmet_cap_rows(h)

    def _location_rows(self, h: int) -> None:
        inputs = self.inputs
        for i, line in enumerate(self.securities):
            for j, location in enumerate(self.locations):
                terms: list[Term] = [(held_name(line, location, h), 1.0)]
                if h >= 1:
                    terms.append((held_name(line, location, h - 1), -1.0))
                terms.append((pledge_name(line, location, h), -1.0))
                if j == self.repo and i < self.treasury_count:
                    terms.append((substitute_in_name(line, h), -1.0))
                    terms.append((substitute_out_name(line, h), 1.0))
                    terms.append((unwind_name(line, h), 1.0))
                rhs = inputs.pledged_quantity[i][j] if h == 0 else 0.0
                self._add(location_row(line, location, h), terms, RowSense.EQ, rhs)

    def _inventory_rows(self, h: int) -> None:
        inputs = self.inputs
        lag = inputs.release_lag
        for i, line in enumerate(self.securities):
            terms: list[Term] = [(free_name(line, h), 1.0)]
            if h >= 1:
                terms.append((free_name(line, h - 1), -1.0))
            terms.extend((pledge_name(line, location, h), 1.0) for location in self.locations)
            if i < self.treasury_count:
                terms.append((substitute_in_name(line, h), 1.0))
            terms.append((sell_name(line, h), 1.0))
            if i < self.treasury_count and h - lag >= 0:
                terms.append((substitute_out_name(line, h - lag), -1.0))
            rhs = inputs.becoming_free[i][h] + (inputs.free_quantity[i] if h == 0 else 0.0)
            self._add(inventory_row(line, h), terms, RowSense.EQ, rhs)

    def _unwind_source_rows(self, h: int) -> None:
        """Unwinds and substitutions out of a Treasury on day ``h`` taken from the repo-pool
        quantity held before the day's deliveries."""
        if self.repo is None:
            return
        j = self.repo
        for i, line in enumerate(self.inputs.treasuries):
            terms: list[Term] = [(unwind_name(line, h), 1.0), (substitute_out_name(line, h), 1.0)]
            rhs = 0.0
            if h == 0:
                rhs = self.inputs.pledged_quantity[i][j]
            else:
                terms.append((held_name(line, REPO_POOL, h - 1), -1.0))
            self._add(unwind_source_row(line, h), terms, RowSense.LE, rhs)

    def _substitution_row(self, h: int) -> None:
        terms: list[Term] = []
        if self.repo is not None:
            for i, line in enumerate(self.inputs.treasuries):
                value = self._value(i, self.repo, h)
                terms.append((substitute_out_name(line, h), value))
                terms.append((substitute_in_name(line, h), -value))
        self._add(substitution_row(h), terms, RowSense.LE, 0.0)

    def _equity_rows(self, h: int) -> None:
        inputs = self.inputs
        counted = equity_counted_name(h)
        value_terms: list[Term] = [(counted, 1.0)]
        sb = self.standby
        if sb is not None and inputs.eligible[self.equity][sb]:
            value_terms.append(
                (held_name(inputs.equity_line, STANDBY_POOL, h), -self._value(self.equity, sb, h))
            )
        self._add(equity_value_row(h), value_terms, RowSense.LE, 0.0)
        share_terms: list[Term] = [
            (counted, 1.0),
            (standby_balance_name(h), -inputs.equity_max_share),
        ]
        self._add(equity_share_row(h), share_terms, RowSense.LE, 0.0)

    def _balance_rows(self, h: int) -> None:
        inputs = self.inputs
        incremental: list[Term] = [(incremental_balance_name(h), 1.0)]
        if h >= 1:
            incremental.append((incremental_balance_name(h - 1), -inputs.availability[h]))
        incremental.append((borrow_name(h), -1.0))
        rhs = inputs.availability[0] * inputs.existing_incremental if h == 0 else 0.0
        self._add(incremental_roll_row(h), incremental, RowSense.EQ, rhs)
        standby: list[Term] = [(standby_balance_name(h), 1.0)]
        if h >= 1:
            standby.append((standby_balance_name(h - 1), -1.0))
        standby.append((draw_name(h), -1.0))
        drawn = inputs.existing_standby if h == 0 else 0.0
        self._add(standby_roll_row(h), standby, RowSense.EQ, drawn - inputs.standby_repaid(h))

    def _limit_rows(self, h: int) -> None:
        inputs = self.inputs
        kappa = inputs.availability[h]
        room = max(inputs.lender_cap - inputs.tranche_principal_at_decision[h], 0.0)
        capacity: list[Term] = [
            (borrow_name(h), 1.0),
            (incremental_balance_name(h - 1), kappa),
        ]
        self._add(borrow_capacity_row(h), capacity, RowSense.LE, kappa * room)
        draws: list[Term] = [(draw_name(s), 1.0) for s in range(h + 1)]
        self._add(standby_limit_row(h), draws, RowSense.LE, inputs.standby_available)
        application: list[Term] = [
            (unwind_name(line, h - 1), inputs.unwind_proceeds[i][h - 1])
            for i, line in enumerate(inputs.treasuries)
        ]
        scope = inputs.unwind_due_classes
        if ObligationKind.INCREMENTAL_BORROWING in scope:
            application.append((incremental_balance_name(h - 1), -self._rolled_out(h)))
        if ObligationKind.STANDBY_INTEREST in scope:
            application.append((standby_balance_name(h - 1), -inputs.standby_interest[h - 1]))
        self._add(unwind_application_row(h), application, RowSense.LE, inputs.lender_dues_data(h))

    def _coverage_row(self, j: int, location: Location, h: int) -> None:
        inputs = self.inputs
        terms: list[Term] = []
        for i, line in enumerate(self.securities):
            if not self._counts_securities(i, j):
                continue
            value = self._value(i, j, h)
            terms.append((held_name(line, location, h), value))
            if j == self.repo and i < self.treasury_count:
                terms.append((unwind_name(line, h), value))
        if j == self.standby:
            terms.append((equity_counted_name(h), 1.0))
        valuation = inputs.cash_valuation[j]
        terms.extend((cash_delivered_name(location, s), valuation) for s in range(h + 1))
        if j == self.repo:
            terms.append((incremental_balance_name(h), -1.0))
        if j == self.standby:
            terms.append((standby_balance_name(h), -1.0))
        terms.append((unmet_cover_name(location, h), 1.0))
        rhs = coverage_rhs(inputs, location, h, self.modes[location])
        self._add(coverage_row(location, h), terms, RowSense.GE, rhs)

    def _new_funding_row(self, location: Location, h: int) -> None:
        """New money of day ``h`` at a draw location with a deficit with no new action, and
        at the repo pool the units unwound the day before, valued at day ``h``, covered by
        the collateral delivered there on day ``h``: securities pledged (and at the repo
        pool substituted in, less substituted out) at the day's haircuts and cash delivered
        at its valuation. Equity pledged to the standby pool counts at most its share of
        the draw: at its value in ``new_funding`` and, in ``new_funding_share``, the part of
        the draw it may not cover is delivered in Treasuries or cash."""
        inputs = self.inputs
        j = inputs.location_index(location)
        new_money = borrow_name(h) if j == self.repo else draw_name(h)
        delivered: list[Term] = []
        equity: list[Term] = []
        for i, line in enumerate(self.securities):
            if not inputs.eligible[i][j]:
                continue
            value = self._value(i, j, h)
            if i == self.equity and j == self.standby:
                equity.append((pledge_name(line, location, h), -value))
                continue
            delivered.append((pledge_name(line, location, h), -value))
            if j == self.repo and i < self.treasury_count:
                delivered.append((substitute_in_name(line, h), -value))
                delivered.append((substitute_out_name(line, h), value))
                delivered.append((unwind_name(line, h - 1), value))
        delivered.append((cash_delivered_name(location, h), -inputs.cash_valuation[j]))
        terms: list[Term] = [(new_money, 1.0), *delivered, *equity]
        self._add(new_funding_row(location, h), terms, RowSense.LE, 0.0)
        if new_funding_share_imposed(inputs, location):
            share: list[Term] = [(new_money, 1.0 - inputs.equity_max_share), *delivered]
            self._add(new_funding_share_row(location, h), share, RowSense.LE, 0.0)

    def _unwind_acceptance_rows(self) -> None:
        """The acceptance test of today's unwinds, where it is imposed: at the haircuts of
        planning day 1, the pool after today's decisions (unwound securities removed), its
        cash collateral, the cash delivered and the unmet part of today's coverage, less
        the incremental balance and the interest accruing on today's new borrowing to the
        settlement day, covers the amount secured today with the interest accruing on the
        existing debt to the settlement day, less the reduction the net proceeds make: all
        of them, and at most ``unwind_credit``. The right-hand side carries the cushion
        where the test leaves room for it with no action."""
        inputs = self.inputs
        parts = unwind_acceptance_parts(inputs)
        if not parts or self.repo is None:
            return
        j, location = self.repo, REPO_POOL
        surplus = inputs.unwind_test_surplus()
        assert surplus is not None
        base: list[Term] = []
        for i, line in enumerate(inputs.treasuries):
            if self._counts_securities(i, j):
                base.append((held_name(line, location, 0), self._value(i, j, 1)))
        base.append((cash_delivered_name(location, 0), inputs.cash_valuation[j]))
        base.append((incremental_balance_name(0), -1.0))
        base.append((borrow_name(0), -inputs.incremental_interest[0]))
        base.append((unmet_cover_name(location, 0), 1.0))
        secured = math.fsum(
            (
                inputs.secured_requirement[j][0],
                inputs.unwind_accrual,
                -inputs.cash_valuation[j] * inputs.cash_collateral[j],
            )
        )
        for part in parts:
            if part == "proceeds":
                terms = [
                    *base,
                    *(
                        (unwind_name(line, 0), inputs.unwind_proceeds[i][0])
                        for i, line in enumerate(inputs.treasuries)
                    ),
                ]
                rhs = secured + min(CUSHION, surplus)
            else:
                terms = list(base)
                credit = inputs.unwind_credit
                rhs = secured - credit + min(CUSHION, surplus + credit)
            self._add(unwind_acceptance_row(part), terms, RowSense.GE, rhs)

    def _cash_rows(self, h: int) -> None:
        inputs = self.inputs
        window: list[Term] = [(cash_window_name(h), 1.0)]
        if h >= 1:
            window.append((cash_deadline_name(h - 1), -1.0))
            window.extend(
                (sell_name(line, h - 1), -inputs.sale_proceeds[i][h - 1])
                for i, line in enumerate(self.securities)
            )
            window.extend(
                (unwind_name(line, h - 1), -inputs.unwind_proceeds[i][h - 1])
                for i, line in enumerate(inputs.treasuries)
            )
        window.append((borrow_name(h), -1.0))
        window.append((draw_name(h), -1.0))
        if h >= 1:
            window.append((incremental_balance_name(h - 1), self._rolled_out(h)))
            window.append((standby_balance_name(h - 1), inputs.standby_interest[h - 1]))
        coupon_cash: list[float] = []
        for coupon in inputs.coupons:
            if coupon.day != h:
                continue
            coupon_cash.append(coupon.per_unit * coupon.entitled_units)
            for s in range(coupon.forgone_through + 1):
                window.append((sell_name(coupon.line, s), coupon.per_unit))
                window.append((unwind_name(coupon.line, s), coupon.per_unit))
        window.extend((unmet_name(kind, h), -1.0) for kind in WINDOW_CLASSES)
        window_rhs = math.fsum(
            (
                inputs.opening_free_cash if h == 0 else 0.0,
                inputs.inflow_amount(InflowPosition.SECURITIES_WINDOW, h),
                *coupon_cash,
                *(-self._due(kind, h) for kind in WINDOW_CLASSES),
            )
        )
        self._add(window_cash_row(h), window, RowSense.EQ, window_rhs)

        reduction = inputs.commitment_fee_reduction[h]
        deadline_due = math.fsum(self._due(kind, h) for kind in DEADLINE_CLASSES)
        payments: list[Term] = [(cash_window_name(h), 1.0)]
        payments.extend((cash_delivered_name(location, h), -1.0) for location in self.locations)
        payments.extend((draw_name(s), reduction[s]) for s in range(self.n))
        payments.extend((unmet_name(kind, h), 1.0) for kind in DEADLINE_CLASSES)
        payments_rhs = math.fsum(
            (deadline_due, inputs.margin_outflow[h], -inputs.netting_credit[h])
        )
        self._add(deadline_payments_row(h), payments, RowSense.GE, payments_rhs)
        if inputs.netting_credit[h] > 0.0:
            own: list[Term] = [(cash_window_name(h), 1.0)]
            own.extend((cash_delivered_name(location, h), -1.0) for location in self.locations)
            own.extend((draw_name(s), reduction[s]) for s in range(self.n))
            own.extend(
                (unmet_name(kind, h), 1.0) for kind in DEADLINE_CLASSES if kind not in NETTED
            )
            own_rhs = math.fsum(
                self._due(kind, h) for kind in DEADLINE_CLASSES if kind not in NETTED
            )
            self._add(deadline_own_cash_row(h), own, RowSense.GE, own_rhs)

        deadline: list[Term] = [(cash_deadline_name(h), 1.0), (cash_window_name(h), -1.0)]
        deadline.extend((cash_delivered_name(location, h), 1.0) for location in self.locations)
        deadline.extend((draw_name(s), -reduction[s]) for s in range(self.n))
        deadline.extend((unmet_name(kind, h), -1.0) for kind in DEADLINE_CLASSES)
        deadline_rhs = math.fsum(
            (
                -deadline_due,
                -inputs.margin_outflow[h],
                inputs.inflow_amount(InflowPosition.CASH_DEADLINE, h),
            )
        )
        self._add(deadline_cash_row(h), deadline, RowSense.EQ, deadline_rhs)

    def _unmet_cap_rows(self, h: int) -> None:
        inputs = self.inputs
        for kind in UNMET_CAP_CLASSES:
            terms: list[Term] = [(unmet_name(kind, h), 1.0)]
            rhs = 0.0
            if kind is ObligationKind.INCREMENTAL_BORROWING:
                terms.append((incremental_balance_name(h - 1), -self._rolled_out(h)))
            elif kind is ObligationKind.STANDBY_INTEREST:
                terms.append((standby_balance_name(h - 1), -inputs.standby_interest[h - 1]))
            else:
                reduction = inputs.commitment_fee_reduction[h]
                terms.extend((draw_name(s), reduction[s]) for s in range(self.n))
                rhs = inputs.obligation_amount(kind, h)
            self._add(unmet_cap_row(kind, h), terms, RowSense.LE, rhs)

    # Rows of the plan -------------------------------------------------------------------

    def _buffer_rows(self) -> None:
        inputs, n = self.inputs, self.n
        for line in self.securities:
            terms: list[Term] = [(buffer_units_name(line), 1.0), (free_name(line, n - 1), -1.0)]
            self._add(buffer_end_row(line), terms, RowSense.LE, 0.0)
        if n < 2:
            return
        for line in self.securities:
            terms = [(buffer_units_name(line), 1.0), (free_name(line, n - 2), -1.0)]
            self._add(buffer_sellable_row(line), terms, RowSense.LE, 0.0)
        if inputs.equity_daily_limit is None:
            return
        line = inputs.equity_line
        limit_terms: list[Term] = [(buffer_units_name(line), 1.0)]
        limit_terms.extend((sell_name(line, s), 1.0) for s in range(n - 1))
        bounds = [inputs.equity_sale_bound(s) for s in range(n - 1)]
        room = math.fsum(b for b in bounds if b is not None)
        self._add(buffer_sale_limit_row(line), limit_terms, RowSense.LE, room)

    # Objectives -------------------------------------------------------------------------

    def _objectives(self) -> None:
        inputs, n, builder = self.inputs, self.n, self.builder
        for h in range(n):
            unmet: list[Term] = [
                (unmet_name(kind, h), unmet_weight(kind)) for kind in UNMET_CLASSES
            ]
            unmet.extend(
                (unmet_cover_name(location, h), unmet_weight(coverage_class(location)))
                for location in self.locations
            )
            builder.add_objective(unmet_stage(h), ObjectiveSense.MINIMISE, unmet)
        buffer: list[Term] = [(cash_deadline_name(n - 1), 1.0)]
        buffer.extend(
            (buffer_units_name(line), buffer_unit_value(inputs, i))
            for i, line in enumerate(self.securities)
        )
        builder.add_objective(LIQUIDITY_BUFFER_STAGE, ObjectiveSense.MAXIMISE, buffer)
        builder.add_objective(COST_STAGE, ObjectiveSense.MINIMISE, self._cost_terms())
        names = day_zero_action_names(inputs)
        weights = tie_break_weights(names)
        builder.add_objective(
            TIE_BREAK_STAGE, ObjectiveSense.MINIMISE, [(name, weights[name]) for name in names]
        )

    def _cost_terms(self) -> Sequence[Term]:
        inputs = self.inputs
        terms: list[Term] = []
        for h in range(self.n):
            terms.append((incremental_balance_name(h), inputs.incremental_interest[h]))
            terms.append(
                (
                    standby_balance_name(h),
                    inputs.standby_interest[h] - inputs.commitment_fee_accrual[h],
                )
            )
            terms.extend(
                (sell_name(line, h), inputs.sale_cost[i][h])
                for i, line in enumerate(self.securities)
            )
            terms.extend(
                (unwind_name(line, h), inputs.sale_cost[i][h])
                for i, line in enumerate(inputs.treasuries)
            )
        return terms
